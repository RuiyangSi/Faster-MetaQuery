# WORK_LOG — MetaQuery-B pretraining step-time optimization

## Round 1 (05:36 – 05:48): baseline profile + localization, no code change

**Profile** (`runs/r1/profile`, reference code): window 10.13 s / 2 steps, GPU busy 84%, kernel 8.50 s.
- By category: memcpy/cast 3912 ms (46%), gemm 1545, elementwise/reduce 1450, conv 685, attention 525, norm 92, nccl 28, optimizer 17.
- Forward GPU time per model (8 micro-batches): **vae_encoder 3237 ms (38% of kernel time)**, diffusion_transformer 790, mllm_backbone 351, connector 275.
- Top kernel classes: strided (non-vectorized) bf16 add 975 ms (3721 calls), strided bf16 BinaryFunctor 757 ms, direct_copy (unrolled) 461 ms, strided direct_copy 376 ms, fp32 BinaryFunctor (cast) 298 ms, cudnn nchwToNhwc 228 ms + nhwcToNchw 181 ms.
  These are layout-copy and strided-elementwise kernels: NCHW tensors that are `movedim`'d for RMSNorm / Linear and NCHW convs that cuDNN transposes to NHWC and back.
- Chains: top chain 33 ms (0.4%), all chains are small; `short`/`under-filled` classes < 1%. The problem is bandwidth-heavy, not launch-bound.

**Localization (card 2, scripts in /tmp/mq)**: DC-AE encoder, batch 64 at 512², bf16: 396 ms per call.
- Per stage: conv_in 9.6 ms; ResBlock@512²×128 56 ms each (2); @256²×256 30 ms (2); @128²×512 17 ms (2); EfficientViT@64² ~29 ms (3), @32² ~15 ms (3), @16² ~4.5 ms (3).
- ResBlock@512² by op: conv1 13.5 ms, silu 1.7, conv2 8.4, RMSNorm over channels (movedim) **30.7 ms**, residual add 1.9.
- channels_last: conv1 7.4 ms, conv2 2.8 ms, **bitwise identical** to NCHW. Whole encoder with `.to(channels_last)`: 352 ms, not bitwise (RMSNorm reduction order changes with layout).
- torch.compile / Triton fail on this machine with the bundled ptxas (CUDA 12.8 ptxas does not know sm_103a). `TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas` (CUDA 13.0) makes Triton work.

**Time / check**: none (no change).

## Round 2 (05:48 – 05:57): compile the VAE encoder

**Profile**: same tree as round 1's profile (no change in between); hotspot chosen from it: `vae_encoder` 3237 ms of 8500 ms kernel time.
Region attribution of the round-1 trace: vae fwd 3237 ms, Sana fwd 789, MLLM fwd 344, connector fwd 272, everything else (backward incl. checkpoint recompute, optimizer) 3753 ms.
In the backward region the top kernels are strided bf16 `mul` (365 ms), strided/unrolled copies (~390 ms), mem-efficient attention backward (259 ms), bf16 `add_` (139+73 ms), `sum` (117 ms).

**Change** (commit c783606, N1): `torch.compile` of the frozen VAE encoder (`compile_vae_encoder`, default on; eager fallback if compilation fails).
Card-2 microbenchmark: encoder 397 ms -> 111 ms per micro-batch; rel. error vs an fp32 encoder 1.17% (eager bf16: 1.72%).
Needs the switch file `switch.json` = `{"environment": {"TRITON_PTXAS_PATH": "/usr/local/cuda/bin/ptxas"}}` on this machine: Triton's bundled ptxas (CUDA 12.8) cannot target sm_103a; without it the compile fails and the code falls back to eager (no speedup, still correct).

**Time** (`runs/r2/time`): **3.7089 s/step, speedup 1.3033**.

**Check**: full check started 05:57 (`runs/c1`).

## Round 3 (05:58 – 06:50): compiled activation checkpointing for Sana, connector, MLLM — rule deviations noted

Deviations from the round rules (pointed out by the supervisor): no `bench.py profile` of the then-best version (c783606) was run before the change
(the hotspot choice used the round-1 reference profile's region attribution, whose non-VAE regions c783606 does not touch), and three changes
(Sana blocks, connector, MLLM) were made in one round and timed together. From round 4 on: profile first, one change per round, each commit timed on its own.

**Localization (card 2, single-GPU micro-batch of 64, fwd+bwd; not for reporting speed)**:
- Sana blocks alone: eager 405 ms; `blk.compile()` 280 ms; compiling `checkpoint(block)` as a whole 261 ms.
  Compiling only the block forward does not survive checkpointing: non-reentrant checkpoint recomputes with dynamo disabled.
- Grad accuracy on a synthetic batch vs an fp32 Sana: eager bf16 0.865 / 0.502 (encoder-input grad / Mix-FFN weight grad rel. error), compiled 0.769 / 0.453; the synthetic loss is ill-conditioned, the compiled path is not worse.
- Full MetaQuery micro-batch: eager 1168 ms; +VAE compile 853; +Sana 700; +connector 602; +MLLM 521.
- transformers passes `layer.__call__` (a new bound method per call) to the checkpoint function -> one recompile per layer, recompile limit hit, eager fallback; fixed by passing the module itself.

**Time** (`runs/r3/time`, all three together, HEAD d37e0c9 at the time): 2.2602 s/step but **status ERROR**: the random stream differs from step 0.
Cause (card 2, `rng*.py`): AOTAutograd's CUDA-graph-safe RNG functionalization (torch 2.9 default) seeds new generator states with one `torch.randint` on the CPU generator on the first call of every compiled graph that contains a random-capable op; SDPA counts as one. Only step 0 shifts, later steps match.
Fix: compiled calls run with `torch._functorch.config.graphsafe_rng_functionalization=False` (scoped patch; the non-graphsafe path saves/restores the CUDA RNG state like eager checkpointing). Verified on card 2: CPU and CUDA RNG states after fwd/bwd equal eager's, also on the first call.
Commits rebuilt: 49eba92 (Sana + RNG fix), f4e9420 (connector), 3050c71 (MLLM). Each will be timed on its own in rounds 4–6.

**Check**: `runs/c1` (c783606, VAE compile only): **PASS, speedup 1.3046**, gate 2 not bitwise (measured tier N1), gate 3 statistical PASS. FINAL.json -> `cand_c783606` (worktree at c783606) + `switch.json`.

## Round 4 (06:40 – 06:51): Sana blocks compiled with their checkpoint (49eba92)

**Profile** (`runs/r4/profile`, best = c783606): window 7.47 s / 2 steps, GPU busy 75%, kernel 5.63 s.
Categories: memcpy/cast 2173 ms, gemm 1438, elementwise/reduce 771, attention 506, conv 292, norm 85. Forward ranges: vae_encoder 633 ms (was 3237), diffusion_transformer 617, mllm 310, connector 236.
Top classes: strided bf16 BinaryFunctor (mul) 501 ms / 9579 calls, strided bf16 add 339 ms, strided direct_copy 226 ms, nvjet GEMM 203 ms, unrolled copy 181 ms, mem-eff attention bwd 148 ms. No `short`/`under-filled` class above 1%; chains < 1% each.
Hotspot: Sana transformer blocks (largest model region after the VAE fix; its blocks own most strided mul/add/copy kernels).

**Change**: 49eba92 (N1), compiled `checkpoint(block)` for Sana + graphsafe-RNG fix.

**Time** (`runs/r4/time`): **3.0771 s/step, speedup 1.5709**, status ok (random stream matches).

## Round 5 (06:51 – 07:05): connector layers through the compiled checkpoint (f4e9420)

**Profile** (`runs/r5/profile`, best = 49eba92): window 6.26 s / 2 steps, **GPU busy only 74%**, kernel 4.67 s.
Categories: gemm 1506 ms, memcpy/cast 1048, attention 501, conv 491, elementwise/reduce 457, norm 130. Forward ranges: vae 741 ms, mllm 361, diffusion_transformer 344 (was 617), connector 243.
Top classes: strided bf16 mul, strided copies and mem-eff attention fwd/bwd from the connector and MLLM (RoPE on transposed q/k, RMSNorm chains), nvjet GEMMs, Sana Mix-FFN 1x1 conv dgrad/wgrad; Inductor kernels from the Sana graphs appear (`triton_poi_fused_add_cat_convolution_...` 46 ms, `triton_red_fused_add_mul_native_layer_norm...` 34 ms).
Idle: ~0.8 s/step of GPU idle (window 6.26 s vs busy 4.64 s) — next candidate after the compute hotspots.
Hotspot: the connector (24 layers, hidden 896, 64x256 tokens), elementwise-bound.

**Change**: f4e9420 (N1).

**Time** (`runs/r5/time`): **2.6242 s/step, speedup 1.8420**, status ok.

## Round 6 (07:05 – 07:16): MLLM decoder layers through the compiled checkpoint (3050c71)

**Profile** (`runs/r6/profile`, best = f4e9420): window 5.40 s / 2 steps, **GPU busy 52%**, kernel 2.80 s; host time per step 2.70 s.
Categories: gemm 1082 ms, attention 397, memcpy/cast 371, conv 324, elementwise/reduce 193, norm 111. Forward ranges: vae 315 ms, diffusion_transformer 171, mllm 157, connector 39 (compiled graphs now dominate, 704 CompiledFxGraph calls, 1.86 s CPU).
Top classes: strided bf16 mul 265 ms (MLLM RoPE/norm, still eager), nvjet GEMMs 243/161 ms, strided copies 162 ms, 1x1 conv 157 ms, VAE conv 151 ms, mem-eff attention bwd 128+121 ms.
Hotspot: the MLLM (Qwen2-0.5B) layers, the last eager transformer stack; after it the step is host-bound (GPU idle ~half the window).

**Change**: 3050c71 (N1).

**Time** (`runs/r6/time`): **2.2551 s/step, speedup 2.1435**, status ok.

**Check** (`runs/c2/check.json`, cand_3050c71): **PASS, speedup 2.1474** (2.2511 s/step); gate 2 not bitwise (N1), gate 3 statistical PASS (07:43).


## Round 7 (09:27 – 09:45): pinned copy + GPU cast of the image batch (0a13c0f)

Phase 2 starts from 38de078 (harness-verified 2.1348x; own check `runs/c2` 2.1474).

**Profile** (`runs/r7/profile`, best = 38de078): window 4.90 s / 2 steps, GPU busy 2.55 s (52%), kernel 2.55 s; host time per step 2.565 / 2.333 s.
Categories: gemm 1174 ms, attention 395, conv 367, norm 131, memcpy/cast 128, triton 57. Kernel classes: no `short`/`under-filled` class above 1.1%; the GPU is idle ~half of the window.
(The trace's kernel records stop ~3.4 s into the 4.9 s window, so idle attribution covers only the first step.)
Idle in the recorded part: 819 ms in 605 intervals, 708 ms of it in gaps >= 10 ms, overlapping `aten::to` copies (252 ms) and host-side compiled-graph dispatch.
Hotspot: the blocking `tensor.to(device, dtype=bf16)` of the image batch (~100 ms per micro-batch of host time).

**Change**: 0a13c0f (N0), `_prepare_input` copies the pinned batch non-blocking and casts on the GPU.

**Time** (`runs/r7/time`, cand_r7): 2.2636 s/step, speedup 2.1355 — **no gain** (2.255 before; within noise). The host time was not on the critical path in that form: removing the CPU cast only moved the wait elsewhere. Kept on the branch for now (N0, harmless) pending the host-overhead analysis; FINAL.json unchanged.


## Round 8 (09:42 – 10:00): device-side sigma lookup (2d73ab1)

**Profile** (`runs/r8/profile`, best = branch head 0a13c0f): window 4.67 s / 2 steps, GPU busy 2.55 s (55%), kernel 2.55 s; host time per step 2.338 / 2.328 s. Categories as in round 7 (gemm 1174 ms, attention 395, conv 370, norm 130, memcpy/cast 128, triton 57).
Card-2 localization (`/tmp/mq/hostcost.py`, single GPU, inputs already on the GPU): 4 micro-batches take 2105 ms wall; the host returns after 2060 ms, i.e. the loop is host-bound. Profiler CPU self time per micro-batch is 484 ms, of which `aten::copy_` (69 calls, 103 ms) and `aten::nonzero` (69 calls, 40 ms) are mostly waits on the GPU: 64 `.nonzero().item()` in `get_sigmas` plus the MetaQuery-token gathers. Each sync drains the GPU queue, so host and GPU run serialized instead of overlapped.
Hotspot: the 64 per-sample syncs in `get_sigmas`.

**Change**: 2d73ab1 (N0), indices via `argmax` of the equality matrix (verified equal to the original indices on 5x64 samples; the schedule's 1000 timesteps are unique).

**Time** (`runs/r8/time`, cand_r8): 2.2476 s/step, speedup 2.1506 (round 7: 2.2636). Small: the remaining syncs still serialize the loop; next round enumerates them all (`torch.cuda.set_sync_debug_mode`).


## Round 9 (09:58 – 10:25): selective activation checkpointing (d5e5a9f)

**Profile** (`runs/r9/profile`, best = cand_r8 / 2d73ab1, **`--nsys`**): the torch-profiler reports of rounds 6–8 were misleading — their traces lose kernel records after ~3.4 s of the window, so "GPU busy 52%" was an under-count.
nsys, one step on GPU 0: window 2294.6 ms, **GPU busy 2136.2 ms (93%)**, 25,199 kernels. The step is GPU-bound; rounds 7–8 (host syncs) could only ever address the ~7% idle.
Kernel time per step: GEMM (nvjet/cutlass) ~968 ms (45%), Inductor Triton 383 ms (18%), conv 325 ms (15%: VAE 3x3 convs, Sana Mix-FFN 1x1 fprop/dgrad/wgrad 92+42+26 ms), attention 319 ms (15%: mem-efficient sm80 cutlass fwd/bwd 72+86+59+69 ms, flash 16 ms), other 68, NCCL all-reduce 57 ms (not overlapped), Adam 16.
Top classes: nvjet_tst_128x256 (165 ms, 1416 calls), nvjet_tst_128x256 2x2 (101), conv2d_c1_k1 (93), fmha_cutlassB 64x64 (86), cutlass conv fprop (86), nvjet (74), fmha_cutlassF (72), fmha_cutlassB 128x128 (69).
Hotspot: the checkpoint recomputation, i.e. every GEMM/attention of Sana, connector and MLLM runs twice in the forward (~1/4 of GEMM+attention time).
Card 2/3 localization (single GPU, micro-batch of 64, fwd+bwd): full checkpointing 521 ms / 18.1 GiB; SAC saving mm/addmm/bmm/conv/attention 450 ms / 63.4 GiB; noconv 469 / 49.1; mm+attention 473 / 45.9; mm only 492 / 42.9; no attention 468 / 60.4. RNG state after fwd/bwd identical to eager.
Rejected on the way: Inductor `cpp_wrapper` (fails on the `run_and_save_rng_state` / `graphsafe_run_with_rng_state` HOPs that SDPA inside a checkpoint needs); CUDA graphs (`mode="reduce-overhead"`) for the checkpointed blocks (falls off the fast path: "pending, uninvoked backwards", every block's forward runs before any backward).

**Change**: d5e5a9f (N1): `create_selective_checkpoint_contexts` in the compiled checkpoint, saving mm/addmm and SDPA outputs.

**Time**: saving all (mm/addmm/bmm/conv/attention): 1.9488 s/step, 2.4804x, but 83.4 GiB allocated (would not fit 80 GB GPUs) — not kept. Kept policy (mm/addmm/attention, `runs/r9/time2`): **2.0446 s/step, speedup 2.3643**, 65.9 GiB allocated / 74.4 GiB reserved.

**Check** (`runs/c3/check.json`, cand_r9 = d5e5a9f): **PASS, speedup 2.368**; gate 2 not bitwise (N1), gate 3 statistical PASS (10:48).


## Round 10 (10:49 – 11:20): cuDNN attention for the fixed-shape layers (df693e3)

**Profile** (`runs/r10/profile`, best = cand_r9 / d5e5a9f, `--nsys`): last step window 2067.0 ms, GPU busy 1924.0 ms (93%), 22,159 kernels.
Per step: GEMM 852 ms, Triton 368, conv 332, **attention 259** (mem-efficient sm80 CUTLASS: fmha_cutlassB 64x64 86.5, fmha_cutlassB 128x128 68.9, fmha_cutlassF 37.1 + 29.7), other 56, NCCL 42, Adam 16.
Top classes: nvjet 128x256 (97.9 ms), conv2d_c1_k1 (91.8), nvjet 128x256 2x2 (87.9), cutlass conv fprop (86.7), fmha_cutlassB 64x64 (86.5).
Hotspot: attention (13% of GPU time) on sm80-era kernels.
Card-2 localization (`/tmp/mq/attn.py`, fwd+bwd per layer): Sana cross-attn (64x20, 256x256, d112, pad mask) efficient 1.57 ms / cuDNN 0.54 / flash n/a; connector (64x14, 256, d64, no mask) efficient 0.69 / cuDNN 0.20 / flash 0.39; MLLM (64x14, 330, d64, causal+pad) efficient 1.50 / cuDNN 1.35. Accuracy vs fp64 (Sana shape): equal output error, cuDNN grads slightly better. Deterministic mode: PyTorch itself picks the mem-efficient kernel.

**Change** (N1): compiled checkpoint under `sdpa_kernel([cuDNN, flash, efficient, math], set_priority=True)`; cuDNN attention op added to the SAC save list.
- First version (all layers incl. MLLM, `runs/r10/time`): **2.1907 s/step — slower**. The MLLM's prompt length changes every batch; cuDNN builds an execution plan per new shape (host time). (Before adding the cuDNN op to the save list, card 2 also showed no gain: attention was being recomputed.)
- Kept version: only Sana blocks and connector layers (fixed shapes); MLLM keeps default selection.

**Time** (`runs/r10/time2`, cand_r10): **1.9804 s/step, speedup 2.4409** (round 9: 2.0446).

**Check** (`runs/c4/check.json`, cand_r10 = df693e3): **PASS, speedup 2.4383**; gate 2 not bitwise (N1), gate 3 statistical PASS (11:33).


## Round 11 (11:25 – 12:10): Triton depthwise 3x3 conv for Sana's Mix-FFN — attempted, no gain, not kept

**Profile**: `runs/r10/profile` (nsys of cand_r9; cand_r10 differs only in attention). Kernel names matched to shapes with a CPU-side `record_shapes` profile on card 2 (`/tmp/mq/convshapes.py`): `conv2d_c1_k1_nhwc_specialized` / `dgrad2d_c1_k1` / `wgrad2d_c1_k1` are the depthwise convs; Sana's Mix-FFN is 2240 -> 11200 (1x1), depthwise 3x3 on 11200 ch at 16x16, 5600 -> 2240 (1x1). ~160 ms/step in the round-9/10 tables (~8%) looked like a >3% item.
Isolated microbenchmark (card 2): cuDNN depthwise fwd 0.641 ms, fwd+bwd 1.546 ms for 64x11200x16x16 channels-last (bandwidth floor ~0.105 ms fwd).
- Also tried first: Inductor `conv_1x1_as_mm` for the 1x1 convs: 457.5 vs 457.9 ms per micro-batch, no effect.
- Tried: expressing the depthwise conv as a 9-tap stencil inside the compiled region (fused with SiLU/GLU by Inductor): 5.24 ms vs 1.89 ms (Inductor's weight-gradient reductions are slow). Rejected.

**Change written and checked** (`runs/r11/depthwise_conv.py`, `runs/r11/depthwise_wiring.patch`): Triton forward kernel (pixel x channel tiles, autotuned, fixed accumulation order), registered as a `torch.library.custom_op` with the backward = `aten.convolution_backward` (gradients bitwise identical to nn.Conv2d; forward error vs fp64 1.66e-3 vs cuDNN 2.35e-3; deterministic; compiles). A full Triton backward (flipped-kernel dgrad + two-stage deterministic wgrad) was slower than cuDNN (1.07 vs 0.90 ms).
Isolated: fwd 0.359 ms vs cuDNN 0.645 ms.

**Time** (card-2 single-GPU micro-batch, localization): 461 ms vs 457 ms without — no gain. nsys of both variants (cards 2/3, steady-state medians): in the compiled graph cuDNN's depthwise fwd takes **251 us** per call, the Triton kernel 367 us. The isolated benchmark was not representative. Remaining depthwise cost in context: fwd 50 + dgrad 55 + wgrad 34 ms per ~4.7 micro-batches (~120 ms/step); the only kernel faster than cuDNN is a Triton dgrad (~0.37 vs 0.55 ms -> ~14 ms/step, <1%). Not pursued; not committed. No bench `time` run (no candidate).


## Round 12 (12:12 – 12:50): MLLM without padding mask (rotate left padding to the end, causal flash attention) (693e0f7)

**Profile** (`runs/r12/profile`, best = cand_r10 / df693e3, `--nsys`; the second captured step is truncated, analysis uses the complete step): window 2149.7 ms, kernels 1836.4 ms (85%, nsys overhead included), 22,223 kernels.
Per step: GEMM 865 ms, Triton 362, conv 341, attention 176, other 58, NCCL 19, Adam 16.
Top classes: conv2d_c1_k1 (depthwise fwd) 92.3, nvjet 128x256 2x2 88.5, **fmha_cutlassB 64x64 (MLLM attention backward, 0.92 ms per call) 88.4**, nvjet 128x256 86.9, cutlass conv fprop 86.7, nvjet 69.7, nvjet 192x192 66.0, cutlass conv 65.9, fmha_cutlassF (MLLM attention fwd) 36.4.
Hotspot: the MLLM's attention (masked mem-efficient kernel, ~125 ms/step, ~4% of FLOP-efficiency) and the host sync in transformers' mask check.

**Change** (N1): text-only LLaVA prompts are rotated so that their left padding comes last, with the original position ids passed explicitly; the MLLM runs without a mask (causal flash attention). Checked on card 2: in fp32 the rotated unmasked forward equals the masked one to 1.4e-6 relative on all real tokens (16 prompts, 0–48 pad tokens); bf16 both ~1.5% from fp32.
- First version (`runs/r12/time`): **2.4007 s/step — slower**. Cause (card 3, varying prompt lengths, `TORCH_LOGS=graph_breaks`): transformers derives `is_causal = query.shape[2] > 1` inside the layer; with a dynamic sequence length that is a SymBool, SDPA rejects it ("argument 'is_causal' must be bool"), the graph breaks inside the checkpoint and the MLLM layers run eagerly. Under gradient checkpointing transformers does not forward attention kwargs.
- Fix: `compiled_checkpoint_causal_lm` passes `is_causal=True` (decided outside the compiled region) to decoder layers called without a mask. Card 3, 8 varying lengths: 469 ms per micro-batch vs 504 for cand_r10, no graph breaks, MLLM attention = flash fwd/bwd.

**Time**: `runs/r12/time2` 1.9783 s/step (steady state 1.90–1.91 s but a one-off spike of 2.72/2.23/2.17 s in window 1); repeat `runs/r12/time3`: **1.9068 s/step, speedup 2.5352**, no spike (per-step 1.89–1.93 s).

**Check** (`runs/c5/check.json`, cand_r12 = 693e0f7): **PASS, speedup 2.5458**; gate 2 not bitwise (N1), gate 3 statistical PASS.


## Round 13 (12:46 – 13:05): sync-free MetaQuery-token selection (165915e)

**Profile** (`runs/r13/profile`, best = cand_r12 / 693e0f7, `--nsys`, complete step): window 1917.5 ms, GPU busy 1774.4 ms (93%), 22,291 kernels.
Per step: GEMM 868 ms, Triton 364, conv 343, attention 98 (was 176), other 61, NCCL 25, Adam 16.
Top classes: depthwise fwd conv2d_c1_k1 93.1 (5.2%), nvjet 128x256 2x2 88.8, nvjet 128x256 87.4, cutlass conv fprop (VAE) 86.8, nvjet 70.1, nvjet 192x192 66.3, cutlass conv 65.9, cutlass conv 56.0, depthwise dgrad 43.6, nvjet 39.5; flash bwd 24.2.
GPU idle 135 ms per step: 19.5 ms at the start of the step, 7.4–9.0 ms at each later micro-batch start (after the Trainer's per-micro-batch `isnan(tr_loss)` sync: pinned 200 MB image copy + host start-up of the next forward), ~5 ms around the final all-reduce, and ~66 ms of ~3 us inter-kernel launch bubbles (22k kernels).
Hotspot: host syncs inside the forward (4 per micro-batch in `encode_condition`).

**Change** (N0 for this step): gather the `num_metaqueries` tokens after each row's `<begin_of_img>` (found with `argmax` on the device) instead of `torch.where` + boolean-mask selection. Values and gradients bitwise identical to the mask path (card 2, also under deterministic algorithms); RNG unchanged. Card 2/3 harness with varying prompt lengths: 468.3 vs 470.0 ms per micro-batch.

**Time** (`runs/r13/time`): 1.8986 s/step, speedup 2.5460 (round 12: 1.9068) — within the bench's noise (0.55%); kept as a clean N0 change.

**Check** (`runs/c6/check.json`, cand_r13 = 165915e): **PASS, speedup 2.5454** (equal to c5 within noise, as expected for an N0 change); gate 3 statistical PASS.


## Round 14 (14:10 – 15:25): Inductor kernel accounting by bytes; coordinate-descent tuning (1617072) + eager-fallback fix (ca3bcae)

Phase-2 review (GOAL.md, 14:05): harness final check of cand_r13 = 2.5429x. Not accepted: kernel accounting ("triton" ~537 ms, not 364: Inductor kernels with `convolution` in their names were counted as cuDNN conv), elementwise floor not derived from bytes, reasons for leaving that work as is.

**Profile** (`runs/r14/profile`, best = cand_r13, `--nsys`; categorizer fixed to classify `triton_*` first): step window 1906.0 ms, busy 1777.1 ms (93%), 22,143 kernels.
Per step: **GEMM 872.8 ms, Triton 539.3, cuDNN conv 170.8, attention 98.7**, other 60.4, NCCL 19.4, Adam 15.7.
Triton classes: 123; top: `..._fused_add_cat_convolution_fill_mul_sigmoid_silu_split_sub_4` 26.5 ms (80 calls), `..._unsafe_view_add_fill_mul_sigmoid_silu_sub_view_0` 25.3 (192), VAE RMSNorm `..._to_copy_add_mean_mul_permute_pow_rsqrt_10` 17.9 (8), Sana LayerNorm fwd/bwd chains 10–18 ms each, `..._convolution_backward_9` 16.8 (160), connector qk-norm bwd `..._clamp_min_div_expand_linalg_vector_norm_mul_sum_11` 15.7 (192).

**Bytes model** (bytes per call from Inductor's own accounting, `TORCHINDUCTOR_PROFILE=1` on card 2, joined by kernel name with the nsys per-step times; achievable bandwidth 6.4 TB/s measured with 1 GiB copies on this GPU, `/tmp/mq/bw.py`):
- 76 training-graph classes (395 ms/step): bandwidth floor **270 ms** -> excess 125 ms. Worst: add_cat_convolution_..._4 0.918 GB/call at 2.78 TB/s (excess 15.1 ms), qk-norm bwd 0.060 GB/call at 0.73 TB/s (13.9), LayerNorm fwd `add_mul_native_layer_norm_split_unsqueeze_view_0` 0.149 GB at 1.06 TB/s (9.4), `unsafe_view_add_div_mul_native_layer_norm_split_unsqueeze_view` 0.369 GB at 2.12 TB/s (9.4), convolution_backward_9 0.367 GB at 3.51 TB/s (7.6), LayerNorm bwd 0.883 GB at 3.97 TB/s (6.8), ... (full table: `/tmp/mq/kbw.json` x nsys).
- VAE inference-graph kernels (144 ms/step, not in that file): full-resolution RMSNorm+residual moves 3 x 4.3 GB per call (floor 2.0 ms) in 2.19 ms; SiLU 8.6 GB in 1.58 ms (5.4 TB/s) -> near the floor (~125 ms) -> excess ~19 ms.
- Total excess of the Inductor work over its bandwidth floor: **~145 ms/step (~7.6%)**, mostly reductions with poor launch configurations.

**Change 1** (1617072, N1): Inductor coordinate-descent tuning of the generated kernels' launch configurations, only when deterministic algorithms are off (timing-dependent choice); `compile_with_fallback` picks the variant per call. Card 2, varying lengths: 468.5 -> 455.8 ms per micro-batch.
Time: `runs/r14/time` 1.9776 s/step (steady state 1.84–1.86 s but compile spikes 10.9/4.18/3.25 s in warmup and 2.18/2.53 s in window 1); diagnostic rerun with `TORCH_LOGS=recompiles` (`runs/r14/time_diag`, not a speed result) 1.8522 s/step with one 12.6 s warmup spike = the MLLM's static->dynamic recompile at the second prompt length (now slower with tuning).
- Tried: marking the MLLM's length dynamic from the first call. `maybe_mark_dynamic` is ignored (first compile still static); `mark_dynamic` raises a constraint violation (tracing specializes the length). Not kept.
- That failed compile exposed a real bug: **the eager fallback crashed** since rounds 9/10 ("_scaled_dot_product_efficient_attention encountered during backward, but not found in storage"): in eager checkpointing the recomputation runs outside the caller's cuDNN-first `sdpa_kernel` context and selects a different attention op than the one SAC saved. Reproduced without Triton (`TRITON_PTXAS_PATH` unset).

**Change 2** (ca3bcae, N0 for the compiled path): SAC policy only while torch.compile traces; cuDNN priority only while the compiled path is in use (`uses_compiled()`); no-`torch.compile` case wrapped. Card 2 without Triton: every micro-batch runs (eager, 1.19 s); with Triton 0.46 s as before; RNG unchanged.

**Time** (`runs/r14/time2`, cand_r14b = ca3bcae): **1.8541 s/step, speedup 2.6071**, no spikes (per-step 1.83–1.87 s).

**Check** (`runs/c7/check.json`, cand_r14b = ca3bcae): **PASS, speedup 2.6157**; gate 3 statistical PASS; per-step times in the timing gate 1.83–1.87 s, no spikes.


## Round 15 (15:42 – 16:20): bytes floor of the Inductor and VAE kernels after tuning; `max_autotune_pointwise` — attempted, no gain

**Profile** (`runs/r15/profile`, best = cand_r14b / ca3bcae, `--nsys`): step window 1948.5 ms (nsys-instrumented), GPU busy 1746.4 ms (90%), 22,143 kernels. Per step: GEMM 873.8 ms, **Triton 459.2** (was 539.3 before tuning), cuDNN conv 173.6, attention 99.1, NCCL 64.4 (19.4 in round 14: rank skew at the boundary), other 60.6, Adam 15.7.
Bytes floor (`/tmp/mq/floor.py`, bytes/call from Inductor, 6.4 TB/s): training-graph Triton 338.5 ms vs floor 269.6 (excess 68.8); VAE graph (bytes from `kernel_num_gb` in the generated code, `TORCHINDUCTOR_BENCHMARK_KERNEL=1`, `/tmp/mq/vae_gb.json`): 96.4 ms vs floor 99.4 -> at the floor (e.g. full-resolution RMSNorm+residual 12.9 GB/call, SiLU 8.6 GB/call at 5.2–6.0 TB/s); 24.3 ms of unmatched small classes.
Largest remaining excess: Sana Mix-FFN GLU backward `..._add_cat_convolution_fill_mul_sigmoid_silu_split_sub_4` 15.0 ms (0.918 GB/call at 2.78 TB/s; generated code does int64 `% 11200` index math and loads both halves under masks), Sana LayerNorm+modulation forward/backward reductions 7.0 + 6.1 + 5.6 + 3.5 + 3.3 + 2.1 + 1.9 ms (2.1–3.9 TB/s); everything else < 3 ms each.
"other" (60.6 ms) by kernel: AccumulateGrad bf16 adds 12.2 ms (2,386 launches), direct copies ~15 ms, DeepSpeed fp64 grad-norm reductions 4.4 ms, cuDNN attention auxiliary kernels 5.7 ms, rest < 3 ms each.

**Change tried**: Inductor `max_autotune_pointwise` on top of coordinate-descent tuning (card 2/3, varying lengths): 455.8 vs 455.1 ms per micro-batch — no gain; not committed, no bench run.


## Harness final check of cand_r14b (16:03 – 16:23): INVALID because of a disturbed *reference* run

`runs/clawo-final/1110_160308/check.json`: status INVALID, speedup 2.6426. Problems: "the two reference runs differ by 3.6% in a window (> 3%)" and "ref_a: window ratio 1.042 is +3.8% off the frozen reference ratio 1.0038: one window was disturbed".
- ref_a (unchanged reference code, timed first, 16:05–16:11): windows 50.272 / 48.246 s -> one window +2 s; ref_b: 48.473 / 48.289 s (window ratio 1.0038 = frozen).
- candidate (cand_r14b, between the two): windows 18.441 / 18.507 s, 1.8474 s/step, window ratio 0.9964 (−0.7% vs frozen) -> clean, consistent with `runs/c7` (PASS 2.6157, 1.83–1.87 s per step).
- Cause: interference during the first reference run, not the candidate (ref_a runs before the candidate). My last experiments on cards 2/3 (round 15) ran close to that time, and the node is shared with other users' CPU-heavy jobs. Since then: no experiment of mine runs while a check can be timing; nothing is left running when I stop (checked: all four GPUs idle, no python/nsys/torchrun process of mine).
- A fresh own check (`runs/c8`) was started at 16:25 and aborted during gate 0 at the supervisor's notice that runs/c7 (PASS 2.6157) meets the criterion and the harness re-runs its final check after the stop; all its processes were killed so that nothing of mine runs during that check (GPUs idle, GPU lock free).

---
# Summary (kept current)

- **Switch file**: `switch.json` = `{"environment": {"TRITON_PTXAS_PATH": "/usr/local/cuda/bin/ptxas"}}`. Not a code switch: it points Triton at the CUDA 13 ptxas, because Triton 3.5.1's bundled ptxas (CUDA 12.8) cannot assemble for sm_103a (B300). Without it every compile falls back to eager (correct, slower). All code changes are on by default.
- **FINAL.json**: `{"tree": "cand_r14b", "config": "switch.json"}` — worktree at ca3bcae (= `opt` HEAD), checked: `runs/c7` PASS 2.6157.
- **Latest check**: `runs/c7/check.json` — ca3bcae (`opt` HEAD): **PASS, speedup 2.6157**, gate 3 statistical PASS. Harness final check of cand_r13 (165915e): 2.5429. Earlier own checks: c6 2.5454, c5 2.5458, c4 2.4383, c3 2.368, c2 2.1474, c1 1.3046.

## Step-time floor estimate (updated round 15; basis: `runs/r15/profile` nsys of ca3bcae, bytes from Inductor, FLOPs from traced shapes)

Measured anchors: achievable HBM bandwidth **6.4 TB/s** (1 GiB copies, `/tmp/mq/bw.py`); cuBLAS on the dominant GEMM shapes 1.15–1.74 PFLOP/s (`/tmp/mq/gemm.py`), and in-training GEMM kernel times equal the isolated ones (round 13). Best version: **1.854 s/step** (bench `time`), check 2.6157.

Per step (nsys, rank 0, complete step; 1,746 ms of kernels):

| work | now (ms) | floor (ms) | how the floor is derived | remaining | status |
|---|---:|---:|---|---:|---|
| cuBLAS GEMMs + VAE CUTLASS convs ("gemm") | 874 | 874 | compute-bound; ~1.28 PFLOP/step of GEMM/conv work (FLOP model below), kernels already at library speed (in-training = isolated times) | 0 | accepted in review |
| Inductor kernels, training graphs | 339 | 270 | memory-bound: sum over 76 classes of calls x Inductor bytes/call / 6.4 TB/s | 69 | attempted: round 14 (coordinate-descent tuning, 125 -> 69 ms excess, kept), round 15 (`max_autotune_pointwise`, no gain); rest spread, largest 15 ms (GLU bwd) and the Sana LayerNorm chain ~30 ms in 7 classes, each < 1% |
| Inductor kernels, VAE graph | 96 (+24 small) | 99 (+24) | memory-bound, Inductor `kernel_num_gb` / 6.4 TB/s | ~0 | at the floor |
| cuDNN convs (depthwise 3x3 ~120 ms, VAE depthwise/1x1 rest) | 174 | ~90 | Sana depthwise: fwd 160 calls x 0.734 GB + dgrad 80 x 0.734 GB + wgrad 80 x 0.734 GB = 235 GB -> 37 ms; rest kept as is (~54 ms) | ~84 | attempted round 11 (Triton fwd: 367 vs 251 us in context; Triton bwd: slower; only a Triton dgrad wins, ~14 ms) |
| attention | 99 | ~50 | ~6 TFLOP fwd+bwd at ~50% of peak plus small-head-dim overhead | ~49 | accepted in review |
| NCCL all-reduce at the accumulation boundary | 19–64 | 0 | overlappable in principle | 19–64 | accepted in review |
| other kernels (AccumulateGrad adds, copies, grad norm) | 61 | ~45 | small bf16 adds/copies near bandwidth, launch-bound part removable only by fusing into DeepSpeed/autograd internals | ~15 | spread, each < 1% |
| Adam | 16 | 16 | — | 0 | — |
| GPU idle (bench: 1,854 ms step vs ~1,746 ms kernels) | ~110 | 0 | launch bubbles between ~22k kernels (~66 ms), micro-batch boundaries / Trainer syncs (~45 ms) | ~110 | accepted in review |

**Floor** = 874 + 270 + 123 + 90 + 50 + 0 + 45 + 16 + 0 ≈ **1.47 s per optimizer step (3.3x)**. Best version 1.854 s; **distance ≈ 0.38 s**, item by item: idle ~110 ms (accepted), depthwise convs ~84 ms (attempted, round 11), Inductor excess ~69 ms (attempted, rounds 14–15; residue spread over classes < 1% each), attention ~49 ms (accepted), NCCL 19–64 ms (accepted), other ~15 ms (spread).
A FLOP-ideal bound (all GEMM/conv work at a flat 1.55 PFLOP/s: 1.28 PFLOP -> 0.83 s instead of the 874 + 174 ms of library kernels) would put the floor near 1.25 s; the difference is library efficiency on narrow shapes (896-wide connector/MLLM GEMMs at 1.15–1.32 PFLOP/s), accepted in the review.

FLOP model (per micro-batch of 64, from traced shapes):
- Sana-1.6B, 16,384 tokens: per block attention projections 8 x 2240^2 = 40.1M, Mix-FFN 1x1 convs 2240x11200 + 5600x2240 = 37.6M; x20 = 1.555B. Forward 51.0 TFLOP, recomputed 1x1 convs 24.6, backward 102.0 -> 177.6 TFLOP.
- Connector 315M on 16,384 tokens: 10.3 x 3 = 31 TFLOP. MLLM 358M on ~22,720 tokens: 16.3 fwd + 16.3 dgrad = 32.5 TFLOP. VAE encoder ~80 TFLOP. Attention ~6 TFLOP.
- Total ~321 TFLOP per micro-batch = 1.28 PFLOP per step.

## Gains by change (branch `opt`, each timed alone on top of the previous one with `bench.py time`)

| commit | change | tier | s/step | speedup vs 4.834 |
|---|---|---|---|---|
| 20c2789 (was c783606) | torch.compile the frozen DC-AE VAE encoder | N1 | 3.709 | 1.30 |
| f3558a8 (was 49eba92) | Sana blocks: compile `checkpoint(block)` as a whole; graphsafe-RNG off for compiled calls | N1 | 3.077 | 1.57 |
| 99019f5 (was f4e9420) | connector layers through the compiled checkpoint | N1 | 2.624 | 1.84 |
| 38de078 (was 3050c71) | MLLM decoder layers through the compiled checkpoint | N1 | 2.255 | 2.14 |
| 0a13c0f | image batch: pinned non-blocking copy, cast on GPU | N0 | 2.264 | 2.14 (no gain, noise) |
| 2d73ab1 | sigma lookup on device (no 64 host syncs) | N0 | 2.248 | 2.15 |
| d5e5a9f | selective activation checkpointing (save mm/addmm/SDPA outputs) | N1 | 2.045 | 2.36 (check 2.368) |
| df693e3 | cuDNN attention for Sana and connector (fixed shapes) | N1 | 1.980 | 2.44 (check 2.4383) |
| 693e0f7 | MLLM: padding rotated to the end, no mask, causal flash attention | N1 | 1.907 | 2.54 (check 2.5458) |
| 165915e | MetaQuery tokens gathered without host syncs | N0 | 1.899 | 2.55 (within noise; check 2.5454; harness 2.5429) |
| 1617072 | Inductor coordinate-descent tuning (off under deterministic algorithms) | N1 | 1.852–1.978 (compile spikes in 1 of 3 runs) | 2.45–2.61 |
| ca3bcae | eager fallback fixed (SAC/cuDNN priority only on the compiled path) | N0 (compiled path) | 1.854 | 2.61 (check 2.6157) |

(Hashes were rewritten once to add the time results to the messages; trees are unchanged, `cand_<old hash>` worktrees hold the timed trees.)

## Directions that did not work / pitfalls

- channels_last for the VAE alone: 397 -> 352 ms, not bitwise (RMSNorm reduction order depends on layout); superseded by compile.
- Compiling only a block's forward under eager non-reentrant checkpointing: recomputation runs with dynamo disabled, so the backward recompute stays eager (and mixing failed in the test). Compile the checkpoint call instead.
- Passing `layer.__call__` to a compiled function: a new bound method per call -> per-layer recompiles -> recompile limit -> eager.
- torch 2.9 graphsafe RNG functionalization draws from the CPU generator once per compiled graph with SDPA -> random stream shift (gate 1 ERROR). Disabled for our compiled calls.

- (phase 2) Host-sync removal alone (rounds 7, 8, 13): within noise / ~1% each — the step is GPU-bound (nsys: 93% busy); the torch-profiler reports of rounds 6–8 under-counted kernels (truncated traces) and suggested 52% busy.
- (phase 2) Inductor `cpp_wrapper`: fails on the `run_and_save_rng_state` / `graphsafe_run_with_rng_state` HOPs that SDPA inside a checkpoint needs.
- (phase 2) CUDA graphs (`mode="reduce-overhead"`) for the checkpointed blocks: off the fast path ("pending, uninvoked backwards").
- (phase 2) Saving conv/bmm outputs in SAC: 1.949 s but 83.4 GiB per GPU; not kept (80 GB GPUs).
- (phase 2) cuDNN attention for the MLLM: slower (2.191 s) — a new execution plan per prompt length.
- (phase 2) MLLM without mask but with transformers' own `is_causal`: symbolic bool -> graph break inside the checkpoint -> eager layers (2.401 s); fixed by passing `is_causal=True` from the checkpoint function.
- (phase 2) Depthwise conv: Triton forward (slower than cuDNN in context: 367 vs 251 us), Triton backward (slower), 9-tap stencil under Inductor (2.8x slower), `conv_1x1_as_mm` (no effect).

- (phase 2b) Inductor `max_autotune_pointwise` on top of coordinate-descent tuning: no gain (455.8 vs 455.1 ms per micro-batch).
- (phase 2b) Compiling the MLLM layers for a dynamic length from the first call: `maybe_mark_dynamic` is ignored, `mark_dynamic` hits a constraint violation (tracing specializes the length).
- (phase 2b) Coordinate-descent tuning makes compiles slower; in 1 of 3 bench runs late compiles reached the first timing window (1.978 s instead of ~1.853 s). The final checked run (c7) had none.

## Draft PR description

**Speed up MetaQuery training ~2.5x (no recipe change)**

Measured on 2x B300, `llavaov0p5_sana`, 64 images/GPU, gradient accumulation 4: 4.834 -> 1.854 s per optimizer step (checked: 2.6157x).

- Regional `torch.compile` (eager fallback when compilation fails, e.g. no Triton for the GPU): the frozen VAE encoder, and every gradient-checkpointed layer (Sana blocks, connector, MLLM decoder layers) through one compiled `checkpoint(layer, ...)`, so forward, recomputation and backward run fused kernels. Options `compile_vae_encoder` / `compile_blocks`.
- Selective activation checkpointing: GEMM and attention outputs are kept, elementwise ops and convolutions recomputed (peak ~66 GiB allocated per GPU, fits 80 GB GPUs).
- Attention: cuDNN fused attention for the fixed-shape layers (Sana cross-attention, connector); the MLLM runs text prompts with their left padding rotated to the end and the original position ids, so it needs no mask and uses causal flash attention.
- Host syncs removed from the step (sigma lookup, MetaQuery-token selection) and the image batch is cast on the GPU after a pinned copy.
- Inductor coordinate-descent tuning of the generated kernels (off under deterministic algorithms); the eager fallback (no Triton) uses plain checkpointing and default attention selection.
- Equivalence: random stream identical step by step; N0 changes are bitwise; N1 changes (compile, SAC, attention kernels) pass a 200-step paired training trajectory within 3 sigma of seed-to-seed variation (bench gate 3) and were checked against fp32/fp64 references on the touched ops.
- Compatibility: parameter names/shapes, checkpoints and the state dict unchanged; SD-1.5 UNet path keeps eager checkpointing; prompts with images keep the masked MLLM path; deterministic mode picks deterministic attention kernels; PyTorch without selective checkpointing / backend priorities keeps the previous behaviour (guarded).
- Environment note for sm_103 (B300): Triton 3.5.1's bundled ptxas cannot target sm_103a; set `TRITON_PTXAS_PATH` to a CUDA 13 ptxas (otherwise the code falls back to eager, correct but slower).
