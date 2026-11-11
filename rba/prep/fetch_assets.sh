#!/bin/bash
# Public weights (pinned revisions) into $ASSETS/hf (HF cache layout, so the upstream ids load offline)
# and the first $NSHARDS cc12m-wds shards into $ASSETS/data/cc12m-wds.
set -euo pipefail
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY   # HF was reachable directly on the original machine
: "${ASSETS:?}"; NSHARDS=${NSHARDS:-16}
CC12M_REV=${CC12M_REV:-$(curl -s https://huggingface.co/api/datasets/pixparse/cc12m-wds | python3 -c "import json,sys;print(json.load(sys.stdin)['sha'])")}
echo "cc12m-wds revision $CC12M_REV"
HF=${HF_BIN:-hf}
export HF_HOME=$ASSETS/hf HF_HUB_DISABLE_XET=1 HF_ENDPOINT=${HF_ENDPOINT:-https://huggingface.co}
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY   # HF was reachable directly on the original machine
"$HF" download llava-hf/llava-onevision-qwen2-0.5b-ov-hf --revision 74dd0bf867a4cda7950c17663794267c60cf4b40 \
  --exclude 'onnx/*' --exclude '*.png'
"$HF" download Efficient-Large-Model/Sana_1600M_512px_diffusers --revision 3cd2e03a6210b8acc4390e8ffcd76e6e3b899e57 \
  --include 'model_index.json' --include 'scheduler/*' --include 'transformer/config.json' \
  --include 'transformer/diffusion_pytorch_model-*' --include 'transformer/diffusion_pytorch_model.safetensors.index.json' \
  --include 'vae/config.json' --include 'vae/diffusion_pytorch_model.safetensors'
mkdir -p "$ASSETS/data/cc12m-wds"
files=(_info.json README.md); for i in $(seq 0 $((NSHARDS-1))); do files+=("$(printf 'cc12m-train-%04d.tar' $i)"); done
"$HF" download pixparse/cc12m-wds "${files[@]}" --repo-type dataset --revision "$CC12M_REV" --local-dir "$ASSETS/data/cc12m-wds"
(cd "$ASSETS/data/cc12m-wds" && ls cc12m-train-*.tar | xargs sha256sum > SHA256SUMS)
echo FETCH-DONE
# Downloads by commit do not write refs/main; the code loads the ids at the default revision offline.
for r in models--llava-hf--llava-onevision-qwen2-0.5b-ov-hf:74dd0bf867a4cda7950c17663794267c60cf4b40 \
         models--Efficient-Large-Model--Sana_1600M_512px_diffusers:3cd2e03a6210b8acc4390e8ffcd76e6e3b899e57; do
  d=$HF_HOME/hub/${r%%:*}; mkdir -p "$d/refs"; printf '%s' "${r##*:}" > "$d/refs/main"
done
