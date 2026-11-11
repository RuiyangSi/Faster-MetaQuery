#!/bin/bash
# Exit once at least two GPUs have been idle (< 1 GiB used, < 5% util) for 10 minutes in a row; print them.
need=${NEED:-2}; hold=${HOLD_S:-600}; since=
while true; do
  idle=$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits |
         awk -F', ' '$2 < 1024 && $3 < 5 {printf "%s ", $1}')
  n=$(echo $idle | wc -w)
  if [ "$n" -ge "$need" ]; then
    [ -z "$since" ] && since=$(date +%s)
    if [ $(( $(date +%s) - since )) -ge $hold ]; then echo "IDLE: $idle at $(date)"; exit 0; fi
  else
    since=
  fi
  sleep 30
done
