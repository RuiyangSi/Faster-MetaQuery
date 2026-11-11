#!/bin/bash
# Python environment for MetaQuery at $ASSETS/env.
# Upstream (environment.yml) pins python 3.11, pytorch 2.3.0 + CUDA 12.1, transformers[deepspeed] 4.49.0,
# datasets 2.21.0, numpy 1.26.4, torchmetrics 1.6.3; everything else is unpinned. torch 2.3 has no kernels for
# B300 (sm_103), so torch is 2.9.1+cu130 (its sm_100 code runs on sm_103). The unpinned packages are pinned here
# to releases from the code's time (mid-2025) so the environment can be rebuilt; diffusers is 0.35.2 because
# 0.34 queries the Hub for sharded weights even offline (Sana-1.6B is sharded). gradio / bitsandbytes / evaluate
# (demo and eval only, not imported by train.py) are left out.
set -euo pipefail
: "${ASSETS:?}"
CONDA=${CONDA:-conda}
UV=${UV:-/usr/local/bin/uv}
export UV_LINK_MODE=copy
E=$ASSETS/env
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
# torch's CUDA wheels: the cu130 index points at pypi.nvidia.com, which this host reaches only through a slow
# tunnel; the same versions are on PyPI, so install them from there first (torch 2.9.1+cu130's Requires-Dist).
"$UV" pip install --python "$E/bin/python" nvidia-cuda-nvrtc==13.0.48 nvidia-cuda-runtime==13.0.48 \
  nvidia-cuda-cupti==13.0.48 nvidia-cudnn-cu13==9.13.0.50 nvidia-cublas==13.0.0.19 nvidia-cufft==12.0.0.15 \
  nvidia-curand==10.4.0.35 nvidia-cusolver==12.0.3.29 nvidia-cusparse==12.6.2.49 nvidia-cusparselt-cu13==0.8.0 \
  nvidia-nccl-cu13==2.27.7 nvidia-nvshmem-cu13==3.3.24 nvidia-nvtx==13.0.39 nvidia-nvjitlink==13.0.39 \
  nvidia-cufile==1.15.0.42 triton==3.5.1
# uv's own download of the 584 MB torch wheel stalls on this host; curl fetches it at ~90 MB/s.
W=$ASSETS/wheels; mkdir -p "$W"
for f in torch-2.9.1%2Bcu130-cp311-cp311-manylinux_2_28_x86_64.whl torchvision-0.24.1%2Bcu130-cp311-cp311-manylinux_2_28_x86_64.whl; do
  [ -s "$W/${f//%2B/+}" ] || curl -fL --retry 3 -o "$W/${f//%2B/+}" "https://download.pytorch.org/whl/cu130/$f"
done
"$UV" pip install --python "$E/bin/python" "$W"/torch-2.9.1+cu130-*.whl "$W"/torchvision-0.24.1+cu130-*.whl
"$UV" pip install --python "$E/bin/python" \
  'transformers[deepspeed]==4.49.0' deepspeed==0.17.1 accelerate==1.7.0 diffusers==0.35.2 \
  'torchmetrics[image]==1.6.3' datasets==2.21.0 numpy==1.26.4 pyarrow==20.0.0 wandb==0.20.1 pycocotools tabulate piq \
  sentencepiece pyyaml ninja
"$E/bin/python" - <<'PY'
import torch, transformers, diffusers, datasets, deepspeed, accelerate
print(torch.__version__, torch.version.cuda, transformers.__version__, diffusers.__version__,
      datasets.__version__, deepspeed.__version__, accelerate.__version__)
PY
"$E/bin/pip" freeze > "$ASSETS/env.freeze.txt"
echo INSTALL-DONE
