"""Gate 0 data check: the tree's own training data loader on the frozen fixture, bitwise.

Run under `torchrun` (the recipe's world size) with the source tree as working directory:

  torchrun --nproc-per-node=2 <bench>/loader_probe.py --out <prefix> --batches N -- <train.py arguments>

Runs the tree's train.py as __main__ up to its trainer.train() call (the frozen setup: arguments, model, datasets,
MetaQueryTrainer), then takes the trainer's training data loader (Trainer.get_train_dataloader, as train() does) and
hashes the first N micro-batches of this rank: every key, dtype, shape and byte. Also hashes the evaluation inputs
and the first fixture items of the training dataset. Each rank writes <prefix>.r<rank>.json.
"""
import argparse
import hashlib
import json
import os
import runpy
import sys
from pathlib import Path

import torch


class _Captured(BaseException):
    pass


def digest(obj, h=None):
    top = h is None
    h = h or hashlib.sha256()
    if isinstance(obj, torch.Tensor):
        t = obj.detach().cpu().contiguous()
        h.update(f'T{t.dtype}{tuple(t.shape)}'.encode())
        h.update(t.view(-1).view(torch.uint8).numpy().tobytes() if t.numel() else b'')
    elif isinstance(obj, dict):
        h.update(b'D')
        for k in sorted(obj):
            h.update(repr(k).encode())
            digest(obj[k], h)
    elif isinstance(obj, (list, tuple)):
        h.update(f'L{len(obj)}'.encode())
        for x in obj:
            digest(x, h)
    elif hasattr(obj, 'tobytes') and hasattr(obj, 'size') and hasattr(obj, 'mode'):     # PIL image
        h.update(f'I{obj.mode}{obj.size}'.encode() + obj.tobytes())
    else:
        h.update(repr(obj).encode())
    return h.hexdigest() if top else h


def main():
    split = sys.argv.index('--')
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    p.add_argument('--batches', type=int, default=8)
    p.add_argument('--entry', default='train.py')
    a = p.parse_args(sys.argv[1:split])
    tree = Path.cwd().resolve()
    sys.path.insert(0, str(tree))
    import importlib
    tmod = importlib.import_module('trainer')
    owner = next(c for c in tmod.MetaQueryTrainer.__mro__ if 'train' in c.__dict__)
    real = owner.__dict__['train']
    captured = {}

    def capture(trainer, *args, **kwargs):
        captured['trainer'] = trainer
        raise _Captured()
    owner.train = capture
    entry = (tree / a.entry).resolve()
    sys.argv = [str(entry), *sys.argv[split + 1:]]
    try:
        runpy.run_path(str(entry), run_name='__main__')
        raise SystemExit('train.py returned without calling trainer.train()')
    except _Captured:
        pass
    finally:
        owner.train = real
    trainer = captured['trainer']
    rank = int(os.environ.get('RANK', '0'))
    ds = trainer.train_dataset
    out = {'rank': rank, 'dataset_length': len(ds),
           'items': {str(i): digest(ds[i]) for i in sorted({0, 1, 2, 1000 % len(ds), len(ds) // 2, len(ds) - 1})},
           'eval_inputs': [digest(trainer.eval_dataset[i]) for i in range(len(trainer.eval_dataset))],
           'batches': []}
    dl = trainer.get_train_dataloader()
    it = iter(dl)
    for _ in range(a.batches):
        out['batches'].append(digest(next(it)))
    Path(f'{a.out}.r{rank}.json').write_text(json.dumps(out, indent=1) + '\n')
    sys.stdout.flush()
    os._exit(0)


if __name__ == '__main__':
    main()
