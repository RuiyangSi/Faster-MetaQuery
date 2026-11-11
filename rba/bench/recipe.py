"""The frozen workload: upstream's MetaQuery-B text-to-image pretraining recipe (README "Training" command,
configs/llavaov0p5_sana.yaml), with only the 2-GPU change.

Upstream: `OMP_NUM_THREADS=12 torchrun --nproc-per-node=8 train.py --run_name test --config_file
llavaov0p5_sana.yaml --base_dir /path/to/metaquery` on one 8-GPU node: frozen LLaVA-OneVision-0.5B (only the new
MetaQuery token embeddings train), 256 MetaQueries, a 24-layer Qwen2 connector and Sana-1.6B (512 px, flow
matching) trained with the HF Trainer + DeepSpeed ZeRO-1, bf16 (fp32 master weights and AdamW state), TF32 on,
gradient checkpointing, 64 images per GPU, global batch 512, AdamW lr 1e-4 (5000 warmup steps, cosine to 1e-5),
cc12m.

Here: 2 GPUs, everything per GPU as upstream (64 images, 512 px, the same precision, ZeRO-1); the global batch of
512 is kept with --gradient_accumulation_steps 4 (upstream: 1 on 8 GPUs). The run name is not `test` (upstream's
`test` selects the first 10000 samples; the fixture is already a subset). Data: the first 16 shards of
pixparse/cc12m-wds (80,656 image-text pairs), loaded through the same `load_dataset("pixparse/cc12m-wds")` call
from a prepared offline cache (bench: data_cache()).
"""

ENTRY = 'train.py'
WORLD_SIZE = 2
PER_GPU_BATCH = 64
GRAD_ACCUM = 4
CONFIG = 'llavaov0p5_sana.yaml'
RUN_NAME = 'rba'


def argv(base_dir, extra=()):
    """train.py arguments. base_dir: a fresh scratch directory per run; its .cache (the upstream default data_dir)
    holds the dataset cache, output/ and logs/ go there too."""
    return ['--run_name', RUN_NAME, '--config_file', CONFIG, '--base_dir', str(base_dir),
            '--gradient_accumulation_steps', str(GRAD_ACCUM), *extra]
