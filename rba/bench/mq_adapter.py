"""numerics adapter for MetaQuery: the tree's own train.py, run as __main__, drives the real HF Trainer.

build() runs the tree's train.py as __main__ with the bench's recipe arguments (bench/recipe.py), so every line of
the frozen setup (argument parsing and config override, MetaQuery construction, datasets, MetaQueryTrainer, the
callbacks, the gt-image logging) runs exactly as in training. When __main__ calls trainer.train(), the adapter takes
the trainer and runs the real Trainer.train (the tree's MetaQueryTrainer, the HF loop, DeepSpeed ZeRO-1) in a worker
thread with one extra callback that pauses at the beginning of every optimizer step. step() lets the trainer run
exactly one optimizer step (gradient_accumulation_steps micro-batches from the real data loader, the DeepSpeed
optimizer step, the scheduler step, the trainer's per-step logging) and waits until it pauses again at the next
step (or ends). The data are the tree's own data loader on the frozen fixture; gate 0 checks separately that this
loader yields bitwise the reference's batches.

Observed objects:
  mq      the MetaQuery module the DeepSpeed engine wraps (bf16 parameters, buffers; forward calls counted:
          one per micro-batch)
  master  the fp32 master partitions ZeRO-1 keeps per rank (one flat tensor per parameter group); the inner
          torch.optim.AdamW steps them, so its gradients, updates and Adam state are recorded under these names
Losses per step: loss/mb<k>, the value MetaQuery.forward returned for micro-batch k (rank-local).
Trajectory steps (losses only) also return loss (the mean of the micro-batch losses), update_absmean (mean |delta| of
this rank's fp32 master partition over the step) and update_top1pct (mean of the largest 1% of |delta| on a fixed
strided sample of the partition: nearly proportional to the learning rate under Adam).

The case seed is train.py's --seed (the trainer's set_seed: timestep sampling, noise, caption dropout, data order);
the recorder also seeds the process before the model is built (the connector's initialisation).

Deterministic mode (every record and trajectory) is strict here: torch.use_deterministic_algorithms(True,
warn_only=False), so that SDPA's flash / memory-efficient attention use their deterministic backward.

Case options (bench/cases.json, bench/traj/spec.json):
  schedule: {"warmup_steps": W, "max_steps": T}  compress the learning-rate schedule for trajectories (set on the
            trainer's arguments after the frozen setup, before train() builds the scheduler; the yaml config would
            override them on the command line)
"""
import os
import runpy
import sys
import threading
from pathlib import Path

import torch

from numerics.adapter import Adapter, Objects

BENCH = Path(__file__).resolve().parent
sys.path.insert(0, str(BENCH))
import recipe  # noqa: E402


class _Captured(BaseException):
    pass


class Master(torch.nn.Module):
    """Names for the ZeRO-1 fp32 master partitions (plain tensors owned by the DeepSpeed optimizer)."""

    def __init__(self, flats):
        super().__init__()
        self._flats = list(flats)

    def named_parameters(self, *args, **kwargs):
        for i, t in enumerate(self._flats):
            yield f'group{i}', t

    def parameters(self, *args, **kwargs):
        return iter(self._flats)


class MetaQueryAdapter(Adapter):
    name = 'metaquery'

    def __init__(self, repo, base_dir, timeout_s=3600):
        self.repo, self.base_dir, self.timeout = Path(repo), Path(base_dir), timeout_s
        self.schedule = None
        self.trainer = None
        self.thread = None
        self.error = None
        self.go = threading.Event()        # main -> worker: run one more step
        self.paused = threading.Event()    # worker -> main: paused at a step boundary (or finished)
        self.finished = False
        self.stop_after = None             # worker stops training after this many steps
        self.mb_losses = []

    # ---------------------------------------------------------------- setup

    def configure(self, case):
        self.schedule = case.get('schedule')
        self.stop_after = int(case['steps'])

    def build(self, seed, golden=False):
        if golden:
            raise NotImplementedError('no fp64 golden variant for this task')
        if torch.are_deterministic_algorithms_enabled():
            # numerics' deterministic mode is warn_only: under it PyTorch's flash and memory-efficient attention keep
            # their non-deterministic backward (atomic dQ accumulation), and two runs of the reference differ in
            # every gradient. Strict mode selects the same kernels' deterministic backward (same bf16 precision); an
            # op with no deterministic implementation then raises instead of silently differing.
            torch.use_deterministic_algorithms(True, warn_only=False)
        os.chdir(self.repo)                          # configs/ and the deepspeed json are relative paths
        sys.path.insert(0, str(self.repo))
        entry = self.repo / recipe.ENTRY
        sys.argv = [str(entry), *recipe.argv(self.base_dir, ['--seed', str(seed)])]
        import transformers
        trainer_cls = transformers.Trainer
        captured = {}
        real_train = trainer_cls.train

        def capture(trainer, *args, **kwargs):
            captured['trainer'], captured['args'], captured['kwargs'] = trainer, args, kwargs
            raise _Captured()
        # every Trainer subclass the tree defines inherits train() unless it overrides it; patch what the tree's
        # trainer class resolves to, after its module is imported by train.py
        import importlib
        tmod = importlib.import_module('trainer')
        cls = tmod.MetaQueryTrainer
        owner = next(c for c in cls.__mro__ if 'train' in c.__dict__)
        self._train_impl = owner.__dict__['train']
        setattr(owner, 'train', capture)
        try:
            runpy.run_path(str(entry), run_name='__main__')
            raise RuntimeError('train.py returned without calling trainer.train()')
        except _Captured:
            pass
        finally:
            setattr(owner, 'train', self._train_impl)
        trainer = self.trainer = captured['trainer']
        # No checkpoints from the adapter: upstream saves every save_steps (1000), never inside a case, but a
        # trajectory that reaches its compressed max_steps would save at the end, and HF pickles the training
        # arguments, whose class lives in train.py's __main__ namespace (gone once run_path returned).
        from transformers.trainer_utils import SaveStrategy
        trainer.args.save_strategy = SaveStrategy.NO
        if self.schedule:
            for k, v in self.schedule.items():
                setattr(trainer.args, k, v)
        del real_train
        adapter = self

        class Pause(transformers.TrainerCallback):
            def on_step_begin(self, args, state, control, **kw):
                adapter._pause()

            def on_step_end(self, args, state, control, **kw):
                if state.global_step >= adapter.stop_after:
                    control.should_training_stop = True

        trainer.add_callback(Pause())
        self._hook_losses()
        device = torch.cuda.current_device()

        def worker():
            torch.cuda.set_device(device)
            try:
                self._train_impl(trainer, *captured['args'], **captured['kwargs'])
            except BaseException as exc:   # surfaced to the main thread by step()
                import traceback
                traceback.print_exc()
                self.error = exc
            finally:
                self.finished = True
                self.paused.set()
        self.thread = threading.Thread(target=worker, name='trainer', daemon=True)
        self.thread.start()
        self._wait()                                   # setup inside train(): DeepSpeed init, eval on start
        if self.finished:
            raise RuntimeError(f'training ended before the first step: {self.error!r}')

    def _pause(self):
        self.paused.set()
        self.go.wait()
        self.go.clear()

    def _wait(self):
        if not self.paused.wait(self.timeout):
            raise TimeoutError(f'no step boundary within {self.timeout}s')
        self.paused.clear()
        if self.error is not None:
            raise RuntimeError(f'training raised: {self.error!r}')

    def _hook_losses(self):
        def hook(_m, _i, out):
            loss = out['loss'] if isinstance(out, dict) else getattr(out, 'loss', None)
            if loss is not None:
                self.mb_losses.append(loss.detach().float().clone())
        self.trainer.model.register_forward_hook(hook)

    def _zero_optimizer(self):
        opt = self.trainer.optimizer
        while not hasattr(opt, 'single_partition_of_fp32_groups'):
            opt = getattr(opt, 'optimizer')
        return opt

    # ---------------------------------------------------------------- numerics interface

    def objects(self):
        zero = self._zero_optimizer()
        return Objects(models={'mq': self.trainer.model, 'master': Master(zero.single_partition_of_fp32_groups)},
                       optimizers={'adamw': zero.optimizer},
                       sync={'mq': 'replicated', 'master': 'local'},
                       capture_outputs=('mq.model.connector', 'mq.model.transformer'))

    def batch(self, step, rank):
        return None          # the tree's real data loader feeds the step

    def step(self, step, batch):
        self.mb_losses.clear()
        before = None
        traj = self.schedule is not None
        if traj:
            flats = self._zero_optimizer().single_partition_of_fp32_groups
            before = [f.detach().clone() for f in flats]
        self.go.set()
        self._wait()
        out = {f'mb{k}': v for k, v in enumerate(self.mb_losses)}
        if traj:
            flats = self._zero_optimizer().single_partition_of_fp32_groups
            deltas = [(f.detach() - b).reshape(-1) for f, b in zip(flats, before)]
            out['update_absmean'] = sum(float(d.abs().sum()) for d in deltas) / sum(d.numel() for d in deltas)
            # The largest updates: elements whose gradient keeps its sign move by about lr x a constant under Adam,
            # so the mean of the top 1% of |delta| (on a fixed strided sample of each partition) is nearly
            # proportional to the learning rate and varies little from seed to seed.
            sample = torch.cat([d[::max(1, d.numel() >> 22)].abs() for d in deltas])
            out['update_top1pct'] = float(torch.topk(sample, max(1, sample.numel() // 100)).values.double().mean())
            del deltas, sample, before
            out['loss'] = torch.stack(self.mb_losses).mean()
        return out

    def phases(self):
        return ['train']

    def invariants(self):
        st = self.trainer.state
        return {'global_step': st.global_step, 'epoch': st.epoch,
                'grad_accum': self.trainer.args.gradient_accumulation_steps,
                'per_device_train_batch_size': self.trainer.args.per_device_train_batch_size}
