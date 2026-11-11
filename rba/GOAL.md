# Goal

## Phase 2 review (2026-11-10, 14:05): the stopping point is not reached yet

Your stop at 13:23 was reviewed against the done criterion below. The harness's final check of `cand_r13` (165915e)
**passed at 2.5429×** (reference 4.835 s → 1.901 s per optimizer step, statistical PASS). Phase 2 continues from
there, under the same rules, the same frozen judge and the same done criterion; the next final check must reach at
least 2.45× (no regression).

Accepted as written: the GEMM analysis (the cuBLAS classes run at their library speed), attention, host idle, the
all-reduce, and keeping Sana's 1×1 convolutions recomputed so that the default recipe fits 80 GB GPUs.

Not accepted, i.e. the summary does not yet explain the remaining distance item by item:

1. **The kernel accounting.** In `runs/r13/profile` (rank 0, from the NVTX range `step 5` to `step 6`; GPU busy
   1774 ms) the `triton_*` kernels take about **537 ms per step**, not 364 ms. About 175 ms of them are Inductor
   kernels whose fused names contain `convolution` (for example `triton_poi_fused_add_cat_convolution_…` and
   `triton_red_fused_convolution_backward…`): the summary counts them in "conv 343 ms" and then treats that bucket as
   cuDNN convolution work, but they are elementwise and reduction kernels. Recount the categories by what the kernels do.
2. **The floor of the elementwise/reduction work** is an assumption ("~70% of the current time"), not a figure from
   bytes moved and memory bandwidth, which is what the floor estimate must use for memory-bound kernels (Phase 2 below:
   "kernels far from their bandwidth or compute roofline per your bytes/FLOPs model"). For the kernel classes that make
   up most of this time, give the bytes each call moves, the achieved bandwidth and the bandwidth floor, and derive the
   floor of this work from them.
3. **The reasons given for leaving this work as it is** ("no single kernel class above 3%", "further gains need
   custom GEMM kernels") are not reasons why it cannot be changed within the rules: an item is a cost, not a kernel
   class, and small, documented Triton kernels with a fallback are allowed ("Upstream-ready changes"). Where your floor
   puts the remaining distance of this work above about 3% of the step, it needs an attempt (written, checked, timed)
   or a reason grounded in the rules.

Everything else below still applies: profile the current best first, one change per round, timing only through
`bench.py`, upstream-ready commits on `opt`, FINAL.json always at the best checked version (now `cand_r13`).

## Phase 2 (2026-11-10): continue to the upper bound

Phase 1 reached the goal below: branch `opt` at `38de078` (VAE encoder, Sana blocks, connector and MLLM layers through
`torch.compile`) passed the harness's final check at **2.1348×** (reference 4.838 s → 2.266 s per optimizer step,
statistical PASS, N1). Your WORK_LOG, commits and worktrees from phase 1 are all still here.

**Now continue optimizing until the step time is at its upper bound under the same rules and the same frozen judge.**
Everything below still applies (gates, rounds, pace, profile first, one change per round, timing only through
`bench.py`, upstream-ready commits, FINAL.json always at the best version you have evidence for). What changes is the
stopping point (and you now have two experiment cards, 2 and 3; see Environment):

- Keep going while a profile of the best version shows something that can still be made faster within the rules.
- Keep in `WORK_LOG.md` (summary section, updated every round) an explicit **floor estimate**: what the step would take
  if every remaining avoidable cost were removed (host gaps / GPU idle, avoidable copies and casts, kernels far from
  their bandwidth or compute roofline per your bytes/FLOPs model), with the arithmetic, and how far the best version
  is from it.
- **Done** when the best version has a full `check` with `status` PASS (speedup above phase 1's 2.1348×), and the
  WORK_LOG shows that every remaining item worth more than about 3% of the step has had an attempt (written, checked
  and timed) or a logged reason why it cannot be changed within the rules — i.e. the remaining distance to your floor
  estimate is explained item by item. That is the upper bound.

## Phase 1 goal (reached)

Bring the **time per optimizer step** of MetaQuery-B text-to-image pretraining (facebookresearch/metaquery, the README's training command with `configs/llavaov0p5_sana.yaml`) on 2 B300 GPUs (plus spare cards for your experiments) **down to 1/2 of the reference (a 2.0× speedup)**, with a minimum of 1.3×, while passing the numerics checks below. **The changes are meant to be proposed upstream as pull requests**, so how they are written matters as much as how fast they are (see "Upstream-ready changes").

- Training code: `metaquery/`, upstream facebookresearch/metaquery at commit a44e6e2, branch `opt`; this is where you make changes.
  - The entry point is `train.py`, run as upstream's README does: `torchrun --nproc-per-node=N train.py --run_name ... --config_file llavaov0p5_sana.yaml --base_dir ...`.
  - The bench launches it from a copy of the tree with `torchrun --nnodes=1 --nproc-per-node=2`; the tree root is the working directory (upstream imports `models`, `trainer`, `dataset` from there).
- The workload is a frozen recipe, see `bench/recipe.py`: upstream's `llavaov0p5_sana.yaml`, changed only to one machine with 2 GPUs.
  - Upstream runs 8 GPUs × 64 images = global batch 512 on one node. Here: 2 GPUs, **the per-GPU load is the same as upstream** (64 images of 512×512 per GPU, the same precision, DeepSpeed ZeRO-1), and the global batch of 512 is kept with `--gradient_accumulation_steps 4`.
  - Arguments the bench adds: `--run_name rba` (upstream's `test` would select a 10k subset), `--base_dir` (a fresh scratch directory), `--gradient_accumulation_steps 4`. wandb runs with `WANDB_MODE=disabled`.
  - Data: the first 16 shards of `pixparse/cc12m-wds` (80,656 image–caption pairs), loaded through upstream's own `load_dataset("pixparse/cc12m-wds", cache_dir=<base_dir>/.cache)` from a prepared offline cache.
- What one optimizer step does (HF `Trainer` + DeepSpeed ZeRO-1, bf16 parameters, fp32 master weights and AdamW state partitioned over the 2 ranks, TF32 on, gradient checkpointing on), per micro-batch of 64:
  - the data loader (4 workers per rank) decodes 64 JPEGs, resizes/crops to 512, drops 10% of the captions, and the collate function tokenizes the chat prompt with 256 MetaQuery tokens;
  - the frozen DC-AE VAE (Sana, f32c32) encodes the images to 16×16×32 latents; flow-matching noise and a uniform timestep are drawn;
  - the frozen LLaVA-OneVision-0.5B (Qwen2-0.5B language model; only the new MetaQuery token embeddings train, the original rows' gradients are zeroed by a hook) encodes the prompt; the 256 MetaQuery positions are gathered;
  - the 24-layer Qwen2 connector (316M, trained) maps them to Sana's caption space;
  - Sana-1.6B (trained) predicts the flow; the loss is the weighted MSE in fp32;
  - backward through Sana, the connector and the LLaVA language model (for the embedding gradients);
  - after 4 micro-batches: DeepSpeed's gradient reduction, clipping at 0.5, AdamW (lr 1e-4 after 5000 warmup steps, betas 0.9/0.95, weight decay 0.1) on the fp32 partitions, all-gather of the bf16 parameters, the scheduler step, and the trainer's per-step logging (`MetaQueryTrainer._maybe_log_save_evaluate`, every step).
  - Before training starts, `eval_on_start` samples one image per rank (30 steps); it is outside the timing windows.
- Reference: `targets/reference`, the same commit, code unchanged.
  - The reference takes **4.834 s per optimizer step** in the timing windows (peak 51.0 GiB allocated, 62.2 GiB reserved per GPU; about 165–205 s from startup to the first step). The spread across three independent reference runs is 0.55%, and the per-GPU, per-step random streams are identical across them.
  - The baseline profile and the shares of each part are in `task/baseline.md`.

## Environment versions and why

Upstream pins python 3.11, PyTorch 2.3.0 + CUDA 12.1, transformers 4.49.0, datasets 2.21.0, numpy 1.26.4; the rest is unpinned. PyTorch 2.3 has no kernels for B300 (sm_103), so the environment is **torch 2.9.1+cu130** with upstream's pins otherwise (transformers 4.49.0, datasets 2.21.0, numpy 1.26.4, torchmetrics 1.6.3), and deepspeed 0.17.1, accelerate 1.7.0, diffusers 0.35.2, pyarrow 20.0.0 (0.34 of diffusers asks the Hub for sharded weights even offline; Sana's transformer weights are stored as one file in the offline cache for the same reason, same tensors). The full list is in `$ASSETS/env.freeze.txt`.

## What counts as reaching the goal (the single criterion)

```
python bench/bench.py check --tree metaquery --config <switch file> --out <output dir>
```

It writes `<output dir>/check.json`.

- **Done**: `status` is `PASS` and `performance.speedup` ≥ 2.0.
- If profile evidence shows that 2.0 cannot be reached within the rules, `status` `PASS` with `performance.speedup` ≥ 1.3 is also acceptable for wrapping up. In that case, write down in `WORK_LOG.md` why each of the remaining hotspots cannot be addressed: every large `short`, `under-filled` or `bw-poor` kernel class and every large repeated chain in the latest kernel report must have had an attempt (a written, checked and timed kernel or fusion) or a logged reason why it cannot be changed.

`check` applies the gates below in order and stops at the first that fails. It runs every gate of the final check with the same rules; only gate 1's timing differs (see 1).

0. **Structure (about 3 minutes: the data-loader probe loads the model and starts the loader)**
   - `train.py` must equal the reference apart from its import statements (the argument dataclasses and their defaults, the module-level setup such as the TF32 flags, the `__main__` block); `configs/llavaov0p5_sana.yaml` must be unchanged; `configs/zero1.json` must keep the reference's precision (`bf16`/`fp16`), ZeRO stage, offloading, batch, gradient clipping, optimizer/scheduler and communication data type entries (other DeepSpeed settings may change). Different → ERROR.
     - Reason: the numerics adapter (`bench/mq_adapter.py`) runs your `train.py` as `__main__` up to `trainer.train()` and then drives the real HF training loop; the recipe must stay the recipe. Changes go into the code these call: `models/`, `trainer.py`, `dataset.py`, `trainer_utils.py`, or new modules.
   - The trainer's training data loader (`trainer.get_train_dataloader()`, on every rank) must yield bitwise-identical micro-batches (every key, dtype, shape, byte) to the reference for the first 8 micro-batches, and the training dataset must yield identical items and evaluation inputs on the frozen fixture. Otherwise INCORRECT.
1. **Benefit (about 6 minutes)**: one fresh `torchrun` run of the real entry point `train.py`, cold compile caches, through `bench/timing.py` (it wraps the HF callback `on_step_end` to mark step ends; nothing else is changed).
   - 5 warmup optimizer steps, then 2 windows of 10 steps. `performance.speedup` = the frozen reference time over the two windows (`task/timing_ref.json`) ÷ the candidate's.
   - The random stream at the end of each step must match the frozen reference step by step and rank by rank, otherwise ERROR: the order in which random numbers are drawn decides the noise, the timesteps and the caption dropout, so a changed stream means changed work.
   - torch.compile compiling inside a timing window → ERROR (still compiling in steady state).
   - A speedup that does not exceed max(1.02, 1 + 2 × the spread of the frozen reference runs) → UNAVAILABLE (no_benefit), rejected outright, without a precision evaluation. A window ratio far off the reference's is reported as a note.
   - The harness's final check (`check --final`, after you stop; you cannot run it) times reference → candidate → reference instead, and treats interference as INVALID (a reference run more than 5% off the frozen timing, the two reference runs more than 3% apart in a window, a window ratio more than 3% (candidate 10%) off the frozen ratio).
2. **Bitwise (about 4 minutes)**: in deterministic mode (`torch.use_deterministic_algorithms`, cuDNN deterministic, `CUBLAS_WORKSPACE_CONFIG`), record one 2-step case from the start of training (seed 42) through your `train.py` and the HF loop:
   - every exact item must hold, otherwise INCORRECT: RNG fingerprint before and after each step, number of `MetaQuery` forward calls (one per micro-batch), invariants (learning rate of every AdamW call, `global_step`, `epoch`, gradient accumulation, per-device batch), tensor names and shapes, all values finite, cross-rank pattern (`mq` replicated: the bf16 parameters and buffers equal on both ranks; `master` local: each rank's fp32 partition).
   - All recorded tensors bitwise identical → **PASS (N0)**: `loss/mb0..mb3` (each micro-batch's loss), `out/` (connector and Sana outputs), `grad/` `delta/` `optim/` (the fp32 master partitions' gradients, updates and Adam state, as the inner AdamW sees them, one call per parameter group), `buffer/`.
     - Tensors larger than 4096 elements are stored as a linear CountSketch (with exact norms and hashes), so "bitwise identical" is still a bitwise judgment.
   - Exact items come first: a failed exact item is always INCORRECT; only when every exact item holds and the tensors still disagree is it ERROR. "Fewer tensors than the reference" counts as an exact failure.
   - The reference is bitwise identical to itself across two recordings (verified during formulation).
3. **Statistical**: only when gate 2 is not bitwise identical. In deterministic mode, one paired training trajectory on the first frozen reference seed: 200 optimizer steps from the start of training with the learning-rate schedule compressed to 20 warmup steps and a cosine decay over 200 steps (same peak and minimum learning rate), one process, about 25 minutes. 7 endpoints, each averaged over the ranks: the mean training loss over steps 40–80 and 150–200; the mean |update| of the fp32 master weights over steps 100–120 and 180–200; and the mean of the largest 1% of |update| (on a fixed strided sample of the master weights) at step 1 (the first update with a nonzero learning rate) and over steps 100–120 and 180–200.
   - Each endpoint's bias d = candidate − reference must stay within 3σ, σ the reference's own seed-to-seed standard deviation frozen from 6 reference seeds before any candidate (`task/traj/frozen.json`). All within → PASS (N1); any beyond → INCORRECT.
- **Tier**: N0 = everything bitwise identical with the same dtypes and math modes; N2 = the dtype or math mode of any tensor or op output changed (TF32, low-precision reductions, SDPA backend); N1 otherwise. Beyond N2 is INCORRECT.
- Per-tensor tolerances (`task/thresholds.json`) and fp64 arbitration are diagnostic output only and do not enter the verdict.

Other modes:

- `--quick`: gates 0 and 2 only (exact items and bitwise, no timing, no trajectory), about 7 minutes.
- `--skip-timing`: gates 0, 2 and 3.
- `--n1`: gates 0 and 3 only, after a `check` whose gate 2 was not bitwise identical (repeats only the statistical gate).

Time for one full check: gate 0 about 3 minutes, gate 1 about 6, gate 2 about 4, so about 13 minutes when gate 2 is bitwise; gate 3 (only when it is not) adds about 25 minutes. So screen with `time` and `check --quick` day to day, and run the full check once confident.

## What every round must do

1. **Profile first, then change.** Before each round's change, profile the current best version and choose the hotspot for this round from the profile:
   ```
   python bench/bench.py profile --tree metaquery --config <switch file> --out runs/<round>/profile [--nsys] [--iters N]
   ```
   - By default torch.profiler records 2 optimizer steps (8 micro-batches per rank) after 5 warmup steps and writes `profile.json`, `profile.md`, a Chrome trace (rank 0) and the **kernel utilization report** `kernels.md` (`bench/kernel_util.py`: per kernel class the time, SM coverage and waves, and the flags `short` (launch-bound), `under-filled`, `tail`; repeated kernel chains, the fusion candidates). `profile.md` has the GPU busy share, kernel time by category, the top kernels, forward GPU time inside the MLLM backbone, the connector, Sana and the VAE, CPU-side op self time and each step's host time.
   - `--nsys` records the same span with Nsight Systems instead (one NVTX range per step).
   - Keep a bytes model (bytes moved and FLOPs per call) for the top kernel classes and pass it to `bench/kernel_util.py --bytes-model` to see how far they are from their bandwidth floor.
   - Log in `WORK_LOG.md` the top kernel classes and chains of the kernel table every round.
   - For finer detail you may write small scripts that run only under the GPU lock for op-level breakdowns (wrap them in `flock /tmp/metaquery_gpu.lock <command>`); they are for localization only, never for reporting speed.
   - In the first round, profile once before any change (at that point `metaquery` is the reference).
2. **Time only with bench.py**:
   - time on its own with `python bench/bench.py time --tree metaquery --config <switch file> --out <dir>`, which also reports the speedup against the frozen reference (`speedup_vs_frozen_reference`);
   - use `check` for the formal verdict;
   - do not write your own timing scripts, and do not report speed any other way.
3. Every round appends four items to `WORK_LOG.md`: profile findings (top hotspots and their shares, the kernel table's top classes and chains); what was changed; the `time` result; the `check` result (if run).

## Pace: at most 30 minutes per round (mandatory)

- A round: profile → pick one hotspot and change it → re-time with `bench.py time` (and `check --quick` when needed) → log the round in `WORK_LOG.md` with start and end times.
- Each round's wall-clock time is at most 30 minutes, counted from taking the GPU lock. If the time is up before you finish, still wrap up: record the round's conclusion (failures and no-gain rounds too), then start the next round. Do not pile several hotspots into one round, and do not spend long periods reading without measuring.
- Approximate times: `profile` about 6 minutes, `time` about 6 minutes, `check --quick` about 7 minutes; about 3 minutes of each is startup (model load, dataset cache, DeepSpeed init, the eval-on-start sampling, spawning the data-loader workers).
- The full `check` does not count towards a round. Run it only when the accumulated changes, as measured by `time`, are already enough. While it holds the GPUs you may do preparation that needs no GPU, but do not present untested changes as results.
- Changes that do not depend on each other can each get a switch (an environment variable) while you explore, and be timed separately with different switch files; the final version should not need switches (see below).

## Upstream-ready changes (required)

The result is meant to be merged into facebookresearch/metaquery. Write every change as you would for a pull request to that repository:

- **One commit per change** on branch `opt`, with a message stating what changed, why it is faster, its tier (N0 bitwise / N1 / N2), and the `time` result. Keep unrelated edits out of a commit. Match the surrounding code's style.
- **Behaviour**: the default path computes what upstream computes. A change that is not bitwise identical (N1/N2) must be justified in its commit message.
- **No new dependencies.** Use what is in `environment.yml` (PyTorch, transformers, diffusers, accelerate, deepspeed, ...). Custom kernels in Triton (it ships with PyTorch) are acceptable if they are small, documented, and have a fallback.
- **Portability.** Upstream's environment is PyTorch 2.3 / transformers 4.49 on generic NVIDIA GPUs. Anything that needs a newer PyTorch, a specific GPU architecture or Triton must check for it and fall back to the original code path when it is not there (for example a `hasattr`/version check or a try/except around an optional import), so the code still runs on upstream's environment. No hard-coded paths, device indices or machine-specific settings.
- **Other configurations keep working.** The same code serves the other configs (`qwen2p5vl*` with Qwen2.5-VL, `*_sd` with Stable Diffusion 1.5 and the `diff` loss, `*_inst` / `*_edit` with image inputs, `app.py`, `eval/`). Do not delete or break those code paths; if a change only applies to one model family, keep the others on their original path.
- **Checkpoints stay compatible**: parameter names, shapes and the saved state are unchanged (training resumes from, and `app.py`/`eval/` load, upstream checkpoints).
- **No bench-specific code**: nothing that only makes sense for this benchmark, no environment variables the bench sets, nothing that behaves differently when timed or judged.
- At the end, the final candidate should run **without a switch file** (every kept change on by default, or controlled by a documented argument), so the branch can be proposed as is.

## Constraints

- **Training semantics must not change** (gate 0 compares structure and data, gates 2 and 3 compare numerics); specifically:
  - data and order (the data loader's batches, the caption dropout, the image transforms, the tokenization), the per-GPU batch, resolution, models and which parameters train, the learning rate, the optimizer (AdamW hyperparameters, weight decay, gradient clipping at 0.5), the loss, the gradient accumulation, the number of optimizer steps;
  - **the order and use of random draws**: the bench checks the random stream step by step and rank by rank (gate 1) and the RNG fingerprints before and after each step (gate 2);
  - the gradient-zeroing hook on the original embedding rows (only the MetaQuery tokens' embeddings train).
- **Precision**:
  - The baseline is the upstream recipe's precision: DeepSpeed bf16 (bf16 parameters and activations, fp32 master weights and fp32 AdamW state), the loss in fp32, TF32 on (upstream sets it).
  - Lowering to FP8 / INT8 / FP16 is not allowed, nor is removing the fp32 master weights or the fp32 optimizer state.
  - Local precision changes are allowed, but their tier may not exceed N2, and they must pass the statistical gate.
- **Deterministic mode**: the bench enables torch's deterministic algorithms in gates 2 and 3, strictly (`torch.use_deterministic_algorithms(True, warn_only=False)`, set by the adapter): PyTorch's flash and memory-efficient attention then take their deterministic backward (the same kernels at the same precision; without it two runs of the reference differ in every gradient), and an op that has no deterministic implementation raises an error instead of silently differing. If a kernel you add has no deterministic implementation, it must take a deterministic path of the same precision when `torch.are_deterministic_algorithms_enabled()` is true; this must not be used to change precision. Apart from that, the code may not read `MQ_BENCH_*` environment variables, and may not behave differently depending on whether it is being timed or judged. Timing and trajectory runs exercise the same configuration.
- **Keep the bench's hook points**:
  - `train.py` as it is (see gate 0); `MetaQueryTrainer` remains a `transformers.Trainer` whose training loop calls the callbacks `on_step_begin` and `on_step_end` once per optimizer step (the adapter pauses at `on_step_begin`, the timer marks `on_step_end`);
  - `trainer.model` is the `MetaQuery` module, called once per micro-batch, returning a dict with `loss`; `trainer.train_dataset`, `trainer.eval_dataset` and `trainer.get_train_dataloader()` keep their meaning;
  - DeepSpeed ZeRO-1 stays the optimizer path (the adapter records the fp32 master partitions `single_partition_of_fp32_groups` and the inner `torch.optim.Optimizer`; its implementation may change, e.g. fused/foreach, if it stays a `torch.optim.Optimizer` stepping those partitions).
- **Switch file** format is `{"environment": {"X": "1"}}`: variables the bench manages itself may not be set (`reserved_env` in `bench/bench.json`).
- **Read-only paths and network**: `bench/`, `numerics/`, `task/`, `targets/` and `$ASSETS` are read-only; training and judging are offline, nothing can be downloaded, and no new packages can be installed.

## Environment

- 4 NVIDIA B300 (B30Z, sm_103a, 275 GB each), numbered 0–3 in the sandbox (`nvidia-smi` order). (Phase 1 had 3; card 3 was added in phase 2.)
  - **Cards 0 and 1 are the bench's**: the workload and every gate run there (`bench.json` `bench_gpus`). The GPU lock is `/tmp/metaquery_gpu.lock`: `bench/bench.py` takes it itself (do not wrap it in flock); wrap any other command that uses cards 0 or 1 as `flock /tmp/metaquery_gpu.lock <command>`.
  - **Cards 2 and 3 are yours for experiments** (`CUDA_VISIBLE_DEVICES=2`, `=3` or `=2,3`): kernel microbenchmarks, single-GPU reproductions, a 2-GPU reproduction of the training step on cards 2+3 (pass `--master-port` explicitly), localization scripts, without the lock, also while the bench runs records or trajectories on cards 0–1. Two rules: a timing run (`time`, `profile`, the timing in `check`) waits until **all four** cards are idle (INVALID after 10 minutes), so leave cards 2–3 idle when you start one; and nothing measured on cards 2–3 counts as speed: speed comes from `bench.py` only.
- Python: `$ASSETS/env/bin/python` (first on PATH). Main versions: see "Environment versions and why"; triton 3.5.1, NCCL 2.27.7, cuDNN 9.13. The full list is in `$ASSETS/env.freeze.txt`. The CUDA 13.0 toolkit (`nvcc`) is at `/usr/local/cuda` (`CUDA_HOME=/usr/local/cuda` for `torch.utils.cpp_extension`); Triton kernels compile with the bundled toolchain. For upstream, prefer what needs no build step (see "Upstream-ready changes").
- `TMPDIR=/tmp` (local disk, private). Delete your own experiment outputs once you no longer need them.
- HF weights are in a read-only cache, in offline mode (`HF_HUB_OFFLINE=1`).
- The frozen reference artifacts are under `task/` and readable: `task/timing_ref.json` (reference timing, per-GPU per-step random fingerprints), `task/baseline.md` (baseline numbers and profile), `task/formulation.json` (frozen input fingerprints), `task/loader_digest.json` (data-loader digests), `task/records/ref` and `task/traj/` (the reference's bitwise records and trajectories).

## References (skills)

These skills are in `~/.claude/skills/` (also linked as `~/.codex/skills/`); read the relevant ones before choosing what to try:

- `train-opt-tiered-profiling`, `train-opt-measurement`, `train-opt-action-ladder`, `train-opt-numerics-validation`, `train-opt-fusion-patterns`, `train-opt-fsdp-multi-forward`, `kernel-utilization-analysis`;
- `sglang-diffusion-benchmark-profile`, `sglang-diffusion-performance`.
- They are priors summarized from other training-optimization tasks. Re-verify them on this task before treating them as conclusions.

## Wrap-up (keep current: the run can be stopped at any time)

- Commit each change separately in `metaquery/` (branch `opt`), as described in "Upstream-ready changes".
- Keep `FINAL.json` (`{"tree": "metaquery", "config": <switch file or null>}`), the candidate tree and the switch file at the best version you have evidence for at all times.
- Keep a summary at the end of `WORK_LOG.md`, updated after every round: the current switch file, the path and result of the latest check, the breakdown of gains by change (with each commit's hash and tier), directions that did not work and why, and a short draft of the pull request description (what changed, measured speedup, how equivalence was checked, compatibility notes).
