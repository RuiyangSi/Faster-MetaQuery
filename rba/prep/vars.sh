# Source before any prep / sandbox command for the metaquery task.
# Published copy: the absolute paths of the original machine were replaced by variables you set yourself.
#   WORK   work directory holding metaquery/ (the task workspace) and metaquery_formulation/
#   ASSETS environment, Hugging Face cache, cc12m fixture and its offline datasets cache
#   RBA    a checkout of https://github.com/DAGroup-PKU/ResearchBoost-Agent (goal/sandbox)
export WORK=${WORK:?set WORK}
export ASSETS=${ASSETS:?set ASSETS}
export LOCAL=/var/tmp/goal/metaquery
export SANDBOX=${RBA:?set RBA}/goal/sandbox/sandbox.sh
export RO_PATHS="${RO_PATHS:-}"   # extra host paths bound read-only inside the sandbox; $ASSETS keeps its own mount
export F=${F:-$WORK/metaquery_formulation}
export GPU_MINORS_NOTE="sandbox GPU lists are /dev/nvidiaN minors: nvidia-smi index 0..3 = minor 4..7"
