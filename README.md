# Faster-MetaQuery

Faster training for [MetaQuery](https://github.com/facebookresearch/metaquery), optimized with
[ResearchBoost-Agent](https://github.com/DAGroup-PKU/ResearchBoost-Agent). The workload is MetaQuery-B text-to-image
pretraining: a frozen LLaVA-OneVision-0.5B, a 24-layer connector and Sana-1.6B. The task and its judge were frozen
first. A Claude Code `/goal` session (Claude Opus 5.5) then profiled the training step, changed one hotspot per round,
timed and checked each change with the frozen judge, and logged every round, including the ones that failed.

**2.62× faster optimizer steps on upstream's `llavaov0p5_sana` recipe, statistically equivalent to the original under
the frozen judge.** The recipe, data, precision and random stream are unchanged.

| Implementation | Time per optimizer step ↓ | Speedup ↑ |
|---|---:|---:|
| Original (`a44e6e2`), run A / run B | 4.8245 / 4.8275 s | 1.00× |
| **Faster-MetaQuery** (`ca3bcae`) | **1.8434 s** | **2.62×** |

Measured by the judge's final check on 2 × NVIDIA B300 (Blackwell, sm_103). The workload is upstream's README training
command with `configs/llavaov0p5_sana.yaml`: 64 images of 512 × 512 per GPU, gradient accumulation 4 (global batch
512, as upstream on 8 GPUs), DeepSpeed ZeRO-1, bf16 with TF32. Original A → Faster-MetaQuery → original B ran as
independent `torchrun` processes with cold compile caches, each with 5 warm-up steps and then two windows of 10 steps.
Software: PyTorch 2.9.1 (CUDA 13.0), Triton 3.5.1, transformers 4.49.0, DeepSpeed 0.17.1, diffusers 0.35.2.

## Quick start

Upstream's instructions apply ([README.upstream.md](README.upstream.md)). The speedups are on by default and need no
new dependency:

```bash
OMP_NUM_THREADS=12 torchrun --nproc-per-node=8 train.py \
    --run_name test \
    --config_file llavaov0p5_sana.yaml \
    --base_dir /path/to/metaquery
```

- **PyTorch version.** Measured with PyTorch 2.9.1. Upstream pins PyTorch 2.3, which has no kernels for this GPU. The
  code checks for features newer than 2.3 and keeps the original path without them (selective checkpointing needs
  2.4 or later, for example). It has not been run on PyTorch 2.3.
- **sm_103 (B300) GPUs.** Triton 3.5.1's bundled ptxas (CUDA 12.8) cannot assemble for sm_103a. Point Triton at
  a CUDA 13 ptxas, for example `export TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas`. Without it, compilation fails
  and the code runs eagerly: correct, but slower.
- **Switches.** `compile_vae_encoder` (`MetaQueryConfig`) and `compile_blocks` (`MLLMInContextConfig`) default to
  `True`. `train.py` was kept unchanged, so they are not command-line arguments; pass `False` when building the config
  to get upstream's eager modules. When compilation fails, or Triton is missing, the code runs eagerly with plain
  checkpointing, as upstream does.
- **Memory.** At 64 images per GPU, peak allocated memory rises from 51.0 to 65.9 GiB per GPU, because selective
  checkpointing keeps GEMM and attention outputs. That still fits an 80 GB GPU.
- **Startup.** Cold compilation adds about two minutes before the first step: 298 s to the first step against 158–170 s
  for the original in the final check.

## What changed

The original step was memory-bound. In its profile, copies and dtype casts took 46% of the GPU time and GEMMs 18%; the
frozen VAE encoder alone took 38%, mostly in a channel RMSNorm computed as strided fp32 elementwise kernels and in
layout transposes around each convolution.

Twelve commits on top of `a44e6e2` change four files: `models/compile_utils.py` (new), `models/model.py`,
`models/metaquery.py` and `trainer.py`. `train.py` and the configs are unchanged. Each commit message gives the
change, how it was checked and its timing. Each row below was timed alone on top of the previous one with the judge's
`time` command.

| Commit | Change | Numerics | s / step | Speedup |
|---|---|---|---:|---:|
| `20c2789` | `torch.compile` the frozen DC-AE VAE encoder | N1 | 3.709 | 1.30× |
| `f3558a8` | Sana blocks: compile `checkpoint(block, ...)` as a whole; graph-safe RNG off for the compiled calls | N1 | 3.077 | 1.57× |
| `99019f5` | Connector layers through the compiled checkpoint | N1 | 2.624 | 1.84× |
| `38de078` | MLLM decoder layers through the compiled checkpoint | N1 | 2.255 | 2.14× |
| `0a13c0f` | Image batch: pinned non-blocking copy, cast to bf16 on the GPU | N0 | 2.264 | within noise |
| `2d73ab1` | Flow-matching sigma lookup on the device (no host sync per sample) | N0 | 2.248 | 2.15× |
| `d5e5a9f` | Selective activation checkpointing: keep GEMM and attention outputs | N1 | 2.045 | 2.36× |
| `df693e3` | cuDNN attention for Sana and the connector (fixed shapes) | N1 | 1.980 | 2.44× |
| `693e0f7` | MLLM text prompts: left padding rotated to the end, no mask, causal flash attention | N1 | 1.907 | 2.54× |
| `165915e` | MetaQuery tokens gathered without host syncs | N0 | 1.899 | within noise |
| `1617072` | Inductor coordinate-descent tuning of the generated kernels | N1 | ~1.852 | ~2.61× |
| `ca3bcae` | Eager fallback: selective checkpointing and the cuDNN preference only on the compiled path | N0 | 1.854 | 2.61× |

N0 is bitwise identical to the previous commit; N1 is statistically equivalent. The baseline for this table is the
frozen reference timing, 4.834 s per step. One of three timing runs of `1617072` included late compiles in its first
window (1.978 s per step), which is why its row is approximate.

- **Regional compilation: 2.58 s of the 2.98 s saved.** The VAE encoder and every activation-checkpointed layer run
  through `torch.compile`: 20 Sana blocks, 24 connector layers and 24 MLLM decoder layers. Inductor fuses the
  elementwise and normalization chains and chooses the convolution layouts. The checkpoint call is compiled as a
  whole: non-reentrant checkpointing recomputes with dynamo disabled, so compiling only the layer would leave the
  recomputation eager. PyTorch's graph-safe RNG functionalization (default since 2.6) is turned off for these calls,
  so they draw the same random numbers as the original. The layer module itself, not its bound `__call__`, is
  passed, so the layers of each model share one compiled graph instead of recompiling per layer.
- **Selective activation checkpointing: 0.20 s.** GEMM and attention outputs are saved; elementwise ops, norms and
  convolutions are recomputed. Saving convolution outputs as well reached 1.949 s per step but needed 83.4 GiB per
  GPU, so it was not kept.
- **Attention: 0.14 s.** cuDNN fused attention runs the fixed-shape layers: Sana's cross-attention, whose padding mask
  had sent it to the memory-efficient kernels, and the connector. For text-only prompts the MLLM's left
  padding is rotated to the end while each token keeps its original position id. Every real token then attends to
  exactly the tokens it did before, but through plain causal flash attention without a mask.
- **Kernel tuning: about 0.05 s.** Several Inductor reductions ran at 0.7–2 TB/s against 6.4 TB/s measured on this
  GPU. Coordinate-descent tuning searches neighbouring launch configurations when each kernel is compiled. It is off
  under deterministic algorithms.
- **Host syncs: within noise.** These commits are bitwise identical to their parents. The step was already 93%
  GPU-busy, so removing syncs barely moved it.

Tried and not kept: `channels_last` for the VAE (superseded by compilation), Triton kernels for Sana's depthwise 3 × 3
convolutions (slower than cuDNN in context), CUDA graphs and Inductor's `cpp_wrapper` (both fail with SDPA inside a
checkpoint), cuDNN attention for the MLLM (it builds a new plan for each prompt length and was slower), and
`max_autotune_pointwise` on top of the tuning (no gain). [rba/WORK_LOG.md](rba/WORK_LOG.md) has every round.

## Validation

**Frozen judge.** The judge in [rba/](rba) was built, tested and frozen before the optimizing agent started; the agent
could read it but not change it. [rba/judge.sha256](rba/judge.sha256) lists the SHA-256 of its 49 files. The
evaluator hash reported by each check, `5ab6e15e…`, is the same in the last acceptance runs before launch and in all
three final checks.

**Gate 0, structure.** `train.py` equals the original apart from imports, and the recipe and precision settings are
unchanged. The training data loader yields bitwise identical micro-batches on both ranks (the first 8 are compared), and the CPU
and CUDA random generators match the original's at every step end of every timed run.

**Gate 1, benefit.** 2.6181× against a bar of 1.02×. The two original runs differ by 0.06%.

**Gate 2, bitwise.** Not bitwise identical, as expected from compiled kernels: 24 of 100 recorded tensors match bit
for bit. The verdict therefore comes from gate 3.

**Gate 3, statistical.** One 200-step training trajectory from the first frozen seed (compressed schedule: 20
warm-up steps), compared at seven endpoints. σ is the original's seed-to-seed standard deviation over six seeds,
frozen before any candidate was seen. Every endpoint is within 3σ:

| Endpoint | Steps | Faster − original | In σ |
|---|---|---:|---:|
| Loss, early | 40–80 | −2.85e-4 | −0.32 |
| Loss, late | 150–200 | −3.26e-4 | −0.36 |
| Mean parameter update, mid | 100–120 | +1.97e-8 | +0.09 |
| Mean parameter update, late | 180–200 | −5.46e-9 | −0.09 |
| Top-1% parameter update, first step | 1–2 | −3.49e-8 | −1.81 |
| Top-1% parameter update, mid | 100–120 | +6.39e-8 | +0.32 |
| Top-1% parameter update, late | 180–200 | −3.08e-8 | −0.37 |

Before launch, known-bad changes showed that the gates fire: a 2% higher learning rate fails gate 2 and gate 3
(+5.9σ), logit-normal timestep sampling fails gate 3 (−44σ), a detached connector fails gate 3 (+3.3σ), a higher
caption dropout fails gate 0, and a mathematically equivalent rewrite passes (within 0.4σ). See
[rba/prep/README.md](rba/prep/README.md).

**What the gates do not cover.** The correctness gates run with deterministic algorithms. In that mode PyTorch does
not select cuDNN attention, and the code skips coordinate-descent tuning, so these two changes (about 0.11 s per step)
are in the timing but were not exercised by gate 3. cuDNN attention was compared separately with an fp64 reference:
its output error equals the original kernels' (2.2e-3) and its gradient error is smaller (2.4e-3 against 2.9e-3). The
tuning only changes kernel launch configurations, which can change the order of reductions; it was not checked
separately. No training run longer than the 200-step trajectory was made, and image quality was not evaluated.

## Why it stopped at 2.62×

The agent estimated a floor of about 1.47 s per step (3.3×) on this GPU, from an nsys profile of the final version
(1,746 ms of kernels per step). Memory-bound kernels are bounded by the bytes Inductor reports for them at the measured
6.4 TB/s; GEMMs and convolutions are taken at the speed the libraries reach on these shapes.

| Work | Now (ms) | Floor (ms) | Remaining |
|---|---:|---:|---|
| cuBLAS GEMMs and VAE convolutions (~1.28 PFLOP per step) | 874 | 874 | at library speed |
| Inductor kernels, training graphs | 339 | 270 | 69 ms, spread over kernel classes of under 1% each |
| Inductor kernels, VAE | 120 | 123 | at the bytes floor |
| cuDNN convolutions, mostly Sana's depthwise 3 × 3 | 174 | ~90 | Triton replacements were slower in context |
| Attention | 99 | ~50 | |
| NCCL all-reduce at the accumulation boundary | 19–64 | 0 | overlappable in principle |
| Other kernels: gradient accumulation, copies, norms | 61 | ~45 | |
| Adam | 16 | 16 | |
| GPU idle: launch gaps between ~22k kernels, trainer syncs | ~110 | 0 | |

The remaining 0.38 s is spread over these items; the agent attempted each one worth more than about 3% of the step, or
recorded why it could not be changed within the task's rules ([rba/WORK_LOG.md](rba/WORK_LOG.md), "Step-time floor
estimate").

## Reproduce

[rba/README.md](rba/README.md) lists the judge, the records it was measured with and how to rerun it. To time a source
tree the way the judge does, run the timing wrapper from the tree's directory with the same environment and data:

```bash
OMP_NUM_THREADS=12 torchrun --nproc-per-node=2 /path/to/Faster-MetaQuery/rba/bench/timing.py \
    --out /tmp/timing --warmup 5 --window 10 --repeats 2 -- \
    --run_name rba --config_file llavaov0p5_sana.yaml --base_dir /tmp/metaquery-run --gradient_accumulation_steps 4
```

It runs the real `train.py` unchanged, marks step ends at the trainer's `on_step_end` callback and writes
`/tmp/timing.r<rank>.json` with the per-window times.

## Agent optimization history

One Claude Code thread on claw-orchestrator ran in three goal sessions. Each ended with the harness's own final check.

| Session | Goal | Rounds | Final check | Commits |
|---|---|---|---|---:|
| 1 | reach the 2.0× target (minimum 1.3×) | 1–6 | 2.1348× | 4 |
| 2 | continue to the upper bound | 7–13 | 2.5429× | 10 |
| 2b | after the supervisor's review: model the elementwise floor by bytes and bandwidth | 14–15 | 2.6181× | 12 |

The first final check of session 2b was invalid: one window of the first original run was disturbed (3.6% slower than
the other run), so the check refused to compare. The rerun was clean. [rba/GOAL.md](rba/GOAL.md) is the brief the agent worked from, with the supervisor's review at the
top; [rba/GOAL_LINE.txt](rba/GOAL_LINE.txt) is the goal line of the last session.

## Upstream MetaQuery documentation

See [README.upstream.md](README.upstream.md).

## License

MetaQuery is released under [CC BY-NC 4.0](LICENSE), and this repository keeps that license. The changes from upstream
are the twelve commits above, this README, [README.upstream.md](README.upstream.md) (upstream's README, unchanged) and
[rba/](rba). The branch `upstream-pr` holds the twelve commits alone. `rba/numerics/` is an unmodified copy of
ResearchBoost-Agent's equivalence component, which each task's judge copies and freezes.
