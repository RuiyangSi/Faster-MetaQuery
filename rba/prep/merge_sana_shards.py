"""Sana-1.6B's transformer is published in two safetensors shards. diffusers (0.34-0.35) asks the Hub for the repo's
file list whenever it loads a sharded checkpoint by repo id, even in offline mode, unless the caller passes
local_files_only (upstream's from_pretrained calls do not). This writes the same tensors (same names, dtypes, values,
metadata format "pt") into one diffusion_pytorch_model.safetensors in the task's HF cache snapshot and removes the
shard index there, so the upstream call loads offline. The original shard blobs stay in blobs/."""
import json, os
from pathlib import Path
from safetensors.torch import load_file, save_file
snap = next((Path(os.environ['ASSETS']) / 'hf/hub/models--Efficient-Large-Model--Sana_1600M_512px_diffusers/snapshots').iterdir())
t = snap / 'transformer'
idx = t / 'diffusion_pytorch_model.safetensors.index.json'
shards = sorted(set(json.loads(idx.read_text())['weight_map'].values()))
merged = {}
for s in shards:
    merged.update(load_file(str(t / s)))
out = t / 'diffusion_pytorch_model.safetensors'
save_file(merged, str(out), metadata={'format': 'pt'})
for s in shards:
    (t / s).unlink()          # snapshot symlinks only
idx.unlink()
check = load_file(str(out))
print(len(check), 'tensors', sum(v.numel() for v in check.values()) / 1e9, 'B params ->', out)
