#!/bin/bash
# Run a formulation command inside the task sandbox with PREP=1 (bench/, task/, numerics/, targets/ writable), in the
# background under a waiting parent (goal/sandbox/background.sh), logging to $WORK/metaquery/logs/f_<name>.log.
#   usage: sb.sh <name> <command...>        GPUS: /dev/nvidiaN minors (default "4 5" = nvidia-smi 0 and 1)
name=$1; shift
. "$(dirname "$0")/vars.sh"
PREP=1 RO_PATHS="$RO_PATHS" ASSETS="$ASSETS" LOCAL="$LOCAL" \
  "$RBA/goal/sandbox/background.sh" "$WORK/metaquery/logs/f_$name.log" \
  metaquery "${GPUS:-4 5}" bash -c "$*; echo SB_EXIT=\$?"
