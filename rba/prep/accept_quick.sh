#!/bin/bash
# The acceptance cases that need no timing, on a second sandbox (cards 2+3, its own /tmp and GPU lock) while the
# trajectories run on cards 0+1. detach_connector's gate 3 waits for task/traj/frozen.json (phase 1) and is scored
# again against the final sigma after phase 2.
set -uo pipefail
cd ${WORK:?}/metaquery/ws
A=/tmp/accept_trees
mkdir -p runs/accept
python "$(cd "$(dirname "$0")" && pwd)/make_accept.py" targets/reference $A setup_main caption_dropout timestep_sampling lr_102 detach_connector | tail -5
rm -rf $A/unmodified && cp -r targets/reference $A/unmodified && rm -rf $A/unmodified/.git
echo "=== numerics self-test $(date +%T)"
PYTHONPATH=. python -m numerics selftest --ref task/records/ref --variant task/records/ref2 \
  --thresholds task/thresholds.json --out runs/accept/selftest.json 2>&1 | tail -1
check() { echo "=== $1 $3 $(date +%T)"; python bench/bench.py check --tree $2 --out runs/accept/$1 $3 2>&1 | tail -1; }
check unmodified_quick $A/unmodified --quick
check setup_main $A/setup_main --quick
check caption_dropout $A/caption_dropout --quick
check timestep_sampling $A/timestep_sampling --quick
check lr_102_quick $A/lr_102 --quick
until [ -f task/traj/frozen.json ]; do sleep 60; done
check detach_connector $A/detach_connector --skip-timing
echo "=== accept_quick done $(date +%T)"
