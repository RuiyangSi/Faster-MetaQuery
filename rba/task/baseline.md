# Baseline (reference, upstream a44e6e2, unchanged)

Frozen recipe `bench/recipe.py` on GPUs 0-1 (2 × B300): 64 images per GPU, gradient accumulation 4 (global batch 512), DeepSpeed ZeRO-1 bf16, TF32 on, gradient checkpointing.

## Timing (`bench.py baseline`, three independent runs, frozen in `task/timing_ref.json`)

| run | window 1 (10 steps) s | window 2 (10 steps) s | s / optimizer step | startup to first step s | process wall s |
|---|---|---|---|---|---|
| ref_a | 48.272 | 48.162 | 4.8217 | 163.5 | 286.1 |
| ref_b | 48.486 | 48.152 | 4.8319 | 197.9 | 320.7 |
| ref_c | 48.538 | 48.425 | 4.8482 | 205.0 | 328.6 |

- Frozen reference: **4.8339 s per optimizer step** (96.678 s for the 20 timed steps); spread of the three runs 0.55%; window ratio 1.0038.
- So `check` needs a speedup above max(1.02, 1 + 2 × 0.0055) = 1.0200.
- Per-step times are between 4.72 and 5.10 s in every run; the random-number stream is identical across the runs.
- Peak memory per GPU: 51.0 GiB allocated, 62.15 GiB reserved (of 275 GB).
- Startup (model load, dataset cache, DeepSpeed init, eval-on-start sampling, spawning the 4 data-loader workers per rank) is about 165–205 s; it is outside the timing windows.

## Profile (`bench.py profile`, 2 optimizer steps after 5 warmup steps, rank 0; instrumented)

- Window 10.28 s for 2 steps; GPU busy 8.53 s (83%); kernel time 8.62 s.

### Kernel time by category (ms, 2 steps)

| category | ms | share of kernel time |
|---|---|---|
| memcpy/cast | 3912.1 | 47% |
| gemm | 1546.2 | 18% |
| elementwise/reduce | 1439.3 | 17% |
| conv | 685.3 | 8% |
| attention | 525.2 | 6% |
| nccl | 156.4 | 2% |
| norm | 91.6 | 1% |
| optimizer | 16.5 | 0% |

### GPU time inside the forward of each model (ms, 2 steps = 8 micro-batches; backward and recomputation are outside these ranges)

| call | GPU ms | calls |
|---|---|---|
| connector | 274.97 | 8 |
| diffusion_transformer | 790.13 | 8 |
| mllm_backbone | 351.52 | 8 |
| vae_encoder | 3237.03 | 8 |

### Top kernels (ms over the 2 steps)

| ms | calls | share | kernel |
|---|---|---|---|
| 974.807 | 3721 | 0.113 | `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl_nocast<at::native::CUDAFunctor_add<c10::BFloat16` |
| 757.522 | 10357 | 0.0878 | `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<c10::BFloat16, ` |
| 461.296 | 3439 | 0.0535 | `void at::native::unrolled_elementwise_kernel<at::native::direct_copy_kernel_cuda(at::TensorIteratorBase&)::{lambda()#3}:` |
| 376.25 | 6072 | 0.0436 | `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl_nocast<at::native::direct_copy_kernel_cuda(at::T` |
| 297.768 | 270 | 0.0345 | `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl<at::native::BinaryFunctor<float, float, float, a` |
| 288.754 | 1507 | 0.0335 | `void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_impl_nocast<at::native::direct_copy_kernel_cuda(at::T` |
| 227.882 | 256 | 0.0264 | `void cudnn::engines_precompiled::nchwToNhwcKernel<__nv_bfloat16, __nv_bfloat16, float, false, true, (cudnnKernelDataType` |
| 226.579 | 2022 | 0.0263 | `nvjet_tst_128x256_64x6_2x1_2cta_v_bz_TNT` |
| 203.587 | 9938 | 0.0236 | `void at::native::vectorized_elementwise_kernel<4, at::native::CUDAFunctor_add<c10::BFloat16>, std::array<char*, 3ul> >(i` |
| 181.076 | 128 | 0.021 | `void cudnn::engines_precompiled::nhwcToNchwKernel<__nv_bfloat16, __nv_bfloat16, float, true, false, (cudnnKernelDataType` |
| 174.631 | 1101 | 0.0202 | `void at::native::vectorized_elementwise_kernel<4, at::native::(anonymous namespace)::silu_kernel(at::TensorIteratorBase&` |
| 171.359 | 72 | 0.0199 | `cutlass3x_sm100_tensorop_s64x256x16_conv3d_fprop_weight_stationary_nq_2d_tiled_bf16_bf16_f32_void_bf16_void_t1xr3xs3_64x` |
| 171.091 | 1048 | 0.0198 | `nvjet_tst_128x256_64x6_2x2_2cta_h_bz_TNT` |
| 158.541 | 424 | 0.0184 | `conv2d_c1_k1_nhwc_specialized` |
| 147.657 | 166 | 0.0171 | `fmha_cutlassB_bf16_aligned_64x64_k64_sm80(PyTorchMemEffAttention::AttentionBackwardKernel<cutlass::arch::Sm80, cutlass::` |
| 142.424 | 2398 | 0.0165 | `void at::native::vectorized_elementwise_kernel<4, at::native::BinaryFunctor<c10::BFloat16, c10::BFloat16, c10::BFloat16,` |
| 137.583 | 284 | 0.016 | `void at::native::(anonymous namespace)::CatArrayBatchedCopy_alignedK_contig<at::native::(anonymous namespace)::OpaqueTyp` |
| 130.099 | 2210 | 0.0151 | `void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<float, float, f` |
| 128.301 | 96 | 0.0149 | `cutlass3x_sm100_tensorop_s256x256x16implicit_gemm_fprop_bf16_bf16_f32_void_bf16_f32_256x256x64_dyn_cga_ndhwc_ndhwc_ndhwc` |
| 124.589 | 3147 | 0.0144 | `void at::native::vectorized_elementwise_kernel<4, at::native::bfloat16_copy_kernel_cuda(at::TensorIteratorBase&)::{lambd` |

Re-create the full report with `python bench/bench.py profile --tree targets/reference --out <dir>` (the kernel utilization report `kernels.md` comes with it).

## Numerics

- The reference recorded twice in deterministic mode (strict `torch.use_deterministic_algorithms`) is bitwise identical (100 of 100 recorded tensors; `task/records/ref`, `task/records/ref2`).
- Deterministic-mode step time is about 6.0 s (the deterministic attention backward), versus 4.8 s timed.
