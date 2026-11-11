"""Load the prepared cache exactly as train.py does (offline), from a writable mirror like the bench's."""
import os, shutil, sys, tempfile
from pathlib import Path
os.environ['HF_DATASETS_OFFLINE'] = '1'
os.environ['HF_HUB_OFFLINE'] = '1'
import datasets
src = Path(os.environ['ASSETS']) / 'data' / 'cache'
with tempfile.TemporaryDirectory() as tmp:
    dst = Path(tmp) / '.cache'
    for d in [src, *sorted(p for p in src.rglob('*') if p.is_dir())]:
        (dst / d.relative_to(src)).mkdir(parents=True, exist_ok=True)
    for f in src.rglob('*'):
        if f.is_file():
            t = dst / f.relative_to(src)
            t.symlink_to(f) if f.suffix == '.arrow' else shutil.copyfile(f, t)
    ds = datasets.load_dataset('pixparse/cc12m-wds', cache_dir=str(dst), split='train', num_proc=12)
    print(ds, ds.features)
    print(ds[0]['txt'][:100], ds[0]['__key__'])
