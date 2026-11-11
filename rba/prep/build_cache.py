"""Prepare the offline dataset cache the bench links into every run's base_dir/.cache.

train.py calls load_dataset("pixparse/cc12m-wds", cache_dir=<base_dir>/.cache, split="train"). Offline,
`datasets` 2.21 resolves a Hub id it cannot reach through its cache: <cache_dir>/pixparse___cc12m-wds/<config>/
<version>/<hash>/ with the Arrow files and dataset_info.json. This builds that directory from the fixture shards
with the same packaged webdataset builder the Hub path uses, at $ASSETS/data/cache.
"""
import glob
import os
import shutil
import sys
from pathlib import Path

import datasets

A = Path(os.environ['ASSETS'])
src = A / 'data' / 'cc12m-wds'
work = A / 'data' / 'cache-build'
dst = A / 'data' / 'cache'
if dst.exists():
    sys.exit(f'{dst} exists; remove it first')
files = sorted(glob.glob(str(src / 'cc12m-train-*.tar')))
ds = datasets.load_dataset('webdataset', data_files={'train': files}, split='train', cache_dir=str(work), num_proc=16)
print(ds)
built = [Path(p) for p in glob.glob(str(work / 'webdataset' / '*' / '*' / '*')) if Path(p, 'dataset_info.json').exists()]
assert len(built) == 1, built
b = built[0]
version, h = b.parent.name, b.name
target = dst / 'pixparse___cc12m-wds' / 'default' / version / h
target.parent.mkdir(parents=True)
shutil.move(str(b), str(target))
shutil.rmtree(work)
for f in target.rglob('*.lock'):
    f.unlink()
print('built', target, sum(f.stat().st_size for f in target.rglob('*')) / 2**30, 'GiB')
# The offline Hub path names the Arrow files after the dataset (cc12m-wds-train-*), the local build after the builder
for f in target.glob('webdataset-*.arrow'):
    f.rename(f.with_name('cc12m-wds-' + f.name[len('webdataset-'):]))
