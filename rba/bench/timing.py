"""Step timing of a source tree's real MetaQuery entrypoint (train.py run as __main__), nothing patched.

Run under `torchrun` with the source tree as working directory:

  torchrun --nnodes=1 --nproc-per-node=2 <bench>/timing.py --out <prefix> [options] -- <train.py arguments>

One step is one optimizer step of the HF Trainer: gradient_accumulation_steps micro-batches (forward + backward
through the DeepSpeed engine), the DeepSpeed ZeRO-1 optimizer step (gradient clipping, AdamW on the fp32 partition,
all-gather of the updated bf16 parameters), the learning-rate scheduler step and the trainer's per-step logging.
A step ends at the trainer's on_step_end callback event (transformers' CallbackHandler.on_step_end, called once per
optimizer step by the HF training loop, after the DeepSpeed update and before the trainer's per-step logging); the
timer wraps that method, nothing else is changed. Everything between two step ends (the previous step's logging,
the next step's data loading, forward, backward and update) belongs to the next step. (DeepSpeed's ZeRO optimizer
steps the inner torch AdamW once per parameter group, so torch's optimizer step hooks fire several times per step;
they are only counted, as optimizer_hook_calls.)

The first `warmup` steps are skipped (model load, evaluation on start, allocator warmup, first compiles), then
`repeats` windows of `window` steps are timed. Window edges are bracketed by torch.cuda.synchronize(); nothing else
synchronizes. Each step is an NVTX range ("step <i>"). After the last window the hook writes this rank's result and
leaves with os._exit (every rank stops at the same hook, before DeepSpeed's post-step all-gather). At every step
end the hook also fingerprints the CPU and CUDA random generators (host-side state, no device sync): the bench
compares that sequence with the reference, so every timed run draws the same random numbers.

--profile nsys: cudaProfilerStart at the start of the first window, cudaProfilerStop after `profile_iters` steps,
then stop. --profile torch: the same span under torch.profiler, with a record_function range around every call of
the MLLM backbone, the connector, the diffusion transformer and the VAE encoder (module hooks, installed only in this mode);
rank 0 writes a summary and a Chrome trace.

Each rank writes <prefix>.r<rank>.json; the caller merges ranks (max over ranks per window).
"""
import argparse
import hashlib
import json
import os
import runpy
import signal
import sys
import time
from pathlib import Path

import torch
from torch.optim.optimizer import register_optimizer_step_post_hook

T_START = time.perf_counter()
BENCH = Path(__file__).resolve().parent


def compile_count():
    """Graphs torch.compile has compiled so far in this process (0 if dynamo was never imported)."""
    utils = sys.modules.get('torch._dynamo.utils')
    if utils is None:
        return 0
    return utils.counters['stats']['unique_graphs'] + utils.counters['aot_autograd']['total']


def rng_fingerprint():
    h = hashlib.sha256(torch.get_rng_state().numpy().tobytes())
    if torch.cuda.is_initialized():
        h.update(torch.cuda.get_rng_state().numpy().tobytes())
    return h.hexdigest()[:16]


def kill_descendants():
    """End every process this one started (data-loader workers, compile workers) before os._exit; a profiler such
    as nsys waits for the whole process tree."""
    children = {}
    for d in os.listdir('/proc'):
        if not d.isdigit():
            continue
        try:
            with open(f'/proc/{d}/stat') as f:
                ppid = int(f.read().rsplit(')', 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            continue
        children.setdefault(ppid, []).append(int(d))
    stack, found = [os.getpid()], []
    while stack:
        for c in children.get(stack.pop(), []):
            found.append(c)
            stack.append(c)
    for pid in found:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
    return len(found)


class TorchProfile:
    """torch.profiler over the profiled span, plus record_function ranges around the main model calls."""

    LABELS = (('model.mllm_backbone', 'mllm_backbone'), ('model.connector', 'connector'),
              ('model.transformer', 'diffusion_transformer'), ('vae.encoder', 'vae_encoder'))

    def __init__(self, out):
        self.out, self.prof, self.handles = out, None, []

    @staticmethod
    def _find(root, dotted):
        obj = root
        for part in dotted.split('.'):
            obj = getattr(obj, part, None)
            if obj is None:
                return None
        return obj

    def start(self):
        main = sys.modules.get('__main__')
        model = getattr(getattr(main, 'trainer', None), 'model', None) or getattr(main, 'model', None)
        if model is not None:
            for dotted, label in self.LABELS:
                mod = self._find(model, dotted)
                if isinstance(mod, torch.nn.Module):
                    self._wrap(mod, label)
        from torch.profiler import ProfilerActivity, profile
        self.prof = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=False,
                            with_stack=False, profile_memory=False)
        self.prof.__enter__()

    def _wrap(self, mod, label):
        ctx = {}

        def pre(_m, _a):
            r = torch.autograd.profiler.record_function(f'## {label}')
            r.__enter__()
            ctx.setdefault('stack', []).append(r)

        def post(_m, _a, _o):
            if ctx.get('stack'):
                ctx['stack'].pop().__exit__(None, None, None)
        self.handles.append(mod.register_forward_pre_hook(pre))
        self.handles.append(mod.register_forward_hook(post))

    def stop(self, span_s, iterations):
        self.prof.__exit__(None, None, None)
        for h in self.handles:
            h.remove()
        rank = int(os.environ.get('RANK', '0'))
        if rank != 0:
            return
        kernels, annotations, intervals, ops = {}, {}, [], {}
        for e in self.prof.events():
            dev = str(getattr(e, 'device_type', ''))
            if e.name.startswith('## ') and dev.endswith('CUDA'):
                continue                    # the GPU-side copy of a record_function range, not a kernel
            if dev.endswith('CUDA'):
                k = kernels.setdefault(e.name, [0.0, 0])
                k[0] += e.time_range.elapsed_us()
                k[1] += 1
                intervals.append((e.time_range.start, e.time_range.end))
            elif e.name.startswith('## '):
                a = annotations.setdefault(e.name[3:], [0.0, 0, 0.0])
                a[0] += e.device_time_total
                a[1] += 1
                a[2] += e.cpu_time_total
            elif e.name.startswith('aten::') or e.name.startswith('c10d::') or e.name.startswith('nccl'):
                o = ops.setdefault(e.name, [0.0, 0])
                o[0] += e.self_cpu_time_total
                o[1] += 1
        intervals.sort()
        busy, cur = 0.0, None
        for s, t in intervals:
            if cur is None or s > cur[1]:
                if cur:
                    busy += cur[1] - cur[0]
                cur = [s, t]
            else:
                cur[1] = max(cur[1], t)
        if cur:
            busy += cur[1] - cur[0]
        total_kernel = sum(v[0] for v in kernels.values())
        summary = {
            'span_s': span_s, 'iterations': iterations,
            'gpu_busy_s': busy / 1e6, 'gpu_busy_fraction': (busy / 1e6) / span_s if span_s else None,
            'kernel_time_s': total_kernel / 1e6,
            'kernels': [{'name': n[:300], 'total_ms': round(v[0] / 1000, 3), 'calls': v[1],
                         'share_of_kernel_time': round(v[0] / total_kernel, 4) if total_kernel else None}
                        for n, v in sorted(kernels.items(), key=lambda kv: -kv[1][0])[:80]],
            'annotations': {n: {'cuda_ms': round(v[0] / 1000, 2), 'calls': v[1], 'cpu_ms': round(v[2] / 1000, 2)}
                            for n, v in sorted(annotations.items())},
            'cpu_ops_self_time': [{'name': n, 'self_cpu_ms': round(v[0] / 1000, 2), 'calls': v[1]}
                                  for n, v in sorted(ops.items(), key=lambda kv: -kv[1][0])[:40]],
        }
        Path(f'{self.out}.torchprof.json').write_text(json.dumps(summary, indent=1) + '\n')
        self.prof.export_chrome_trace(f'{self.out}.trace.json')


class StepTimer:
    def __init__(self, args, result):
        self.warmup, self.window, self.repeats, self.profile = args.warmup, args.window, args.repeats, args.profile
        self.profile_iters, self.result = args.profile_iters, result
        self.marks = {self.warmup + k * self.window - 1: k for k in range(self.repeats + 1)}  # step index -> edge k
        self.last = max(self.marks)
        if self.profile:
            self.marks = {self.warmup - 1: 0}
            self.last = self.warmup - 1 + self.profile_iters
        self.it = -1                    # steps finished, minus one
        self.optimizer_calls = 0
        self.edges = {}                 # k -> (perf_counter, wall, compiled graphs)
        self.first_step_s = None
        self.nvtx_open = False
        self.ends, self.rng = [], []
        self.torchprof = TorchProfile(args.out) if self.profile == 'torch' else None
        self.profile_t0 = None

    def _open(self):
        torch.cuda.nvtx.range_push(f'step {self.it + 1}')
        self.nvtx_open = True

    def count_optimizer(self, opt, _args, _kwargs):
        self.optimizer_calls += 1

    def __call__(self):
        self.it += 1
        self.ends.append(time.perf_counter())
        self.rng.append(rng_fingerprint())
        if self.nvtx_open:
            torch.cuda.nvtx.range_pop()
            self.nvtx_open = False
        if self.it == 0:
            torch.cuda.synchronize()
            self.first_step_s = time.perf_counter() - T_START
        if self.profile:
            if self.it == self.warmup - 1:
                torch.cuda.synchronize()
                self.profile_t0 = time.perf_counter()
                self.edges[0] = (self.profile_t0, time.time(), compile_count())
                if self.profile == 'nsys':
                    torch.cuda.cudart().cudaProfilerStart()
                else:
                    self.torchprof.start()
            elif self.it == self.last:
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                self.edges[1] = (t1, time.time(), compile_count())
                if self.profile == 'nsys':
                    torch.cuda.cudart().cudaProfilerStop()
                else:
                    self.torchprof.stop(t1 - self.profile_t0, self.profile_iters)
                self.finish('ok')
            self._open()
            return
        k = self.marks.get(self.it)
        if k is not None:
            torch.cuda.synchronize()
            self.edges[k] = (time.perf_counter(), time.time(), compile_count())
            if self.it == self.last:
                self.finish('ok')
        self._open()

    def windows(self):
        out = []
        n = 1 if self.profile else self.repeats
        size = self.profile_iters if self.profile else self.window
        for k in range(n):
            if k not in self.edges or k + 1 not in self.edges:
                continue
            a, b = self.edges[k], self.edges[k + 1]
            out.append({'k': k, 'iterations': size, 'seconds': b[0] - a[0], 'wall_start': a[1], 'wall_end': b[1],
                        'compiles_in_window': b[2] - a[2]})
        return out

    def finish(self, status, error=None):
        """Write this rank's result and leave. Called from inside the optimizer hook: the entry point turns some
        exceptions of a rank into a dead process group, so the hook reports itself instead of raising."""
        self.result.update({
            'status': status, 'error': error, 'iterations_seen': self.it + 1,
            'optimizer_hook_calls': self.optimizer_calls, 'startup_to_first_iteration_s': self.first_step_s,
            'peak_memory_allocated_bytes': torch.cuda.max_memory_allocated() if torch.cuda.is_initialized() else 0,
            'peak_memory_reserved_bytes': torch.cuda.max_memory_reserved() if torch.cuda.is_initialized() else 0,
            'windows': self.windows() if status == 'ok' else [],
            'iteration_end_s': [round(t - T_START, 4) for t in self.ends], 'rng_fingerprints': self.rng,
            'math_flags_at_end': {'matmul.allow_tf32': torch.backends.cuda.matmul.allow_tf32,
                                  'cudnn.allow_tf32': torch.backends.cudnn.allow_tf32},
        })
        Path(f'{self.result["out"]}.r{self.result["rank"]}.json').write_text(json.dumps(self.result, indent=1) + '\n')
        sys.stdout.flush()
        sys.stderr.flush()
        kill_descendants()
        os._exit(0 if status == 'ok' else 1)


def main():
    if '--' not in sys.argv:
        raise SystemExit('usage: timing.py [options] -- <train.py arguments>')
    split = sys.argv.index('--')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, help='output prefix; writes <prefix>.r<rank>.json')
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--window', type=int, default=10)
    parser.add_argument('--repeats', type=int, default=2)
    parser.add_argument('--entry', default='train.py')
    parser.add_argument('--profile', choices=('nsys', 'torch'))
    parser.add_argument('--profile-iters', type=int, default=3)
    args = parser.parse_args(sys.argv[1:split])
    train_argv = sys.argv[split + 1:]
    rank = int(os.environ.get('RANK', '0'))
    result = {'out': args.out, 'rank': rank, 'world_size': int(os.environ.get('WORLD_SIZE', '1')),
              'warmup': args.warmup, 'window': args.window, 'repeats': args.repeats, 'profile': args.profile,
              'train_argv': train_argv}

    timer = StepTimer(args, result)
    handle = register_optimizer_step_post_hook(timer.count_optimizer)
    from transformers.trainer_callback import CallbackHandler
    on_step_end = CallbackHandler.on_step_end

    def timed_on_step_end(self, args_, state, control):
        control = on_step_end(self, args_, state, control)
        timer()
        return control
    CallbackHandler.on_step_end = timed_on_step_end
    entry = Path(args.entry).resolve()
    tree = Path.cwd().resolve()
    sys.path.insert(0, str(tree))           # train.py imports models/, trainer.py, dataset.py from its directory
    sys.argv = [str(entry), *train_argv]
    try:
        runpy.run_path(str(entry), run_name='__main__')
        status, error = 'error', f'train.py returned after {timer.it + 1} steps, before the timing plan finished'
    except BaseException as exc:  # report, then exit nonzero
        import traceback
        traceback.print_exc()
        status, error = 'error', f'{type(exc).__name__}: {exc}'
    handle.remove()
    timer.finish(status, error)


if __name__ == '__main__':
    main()
