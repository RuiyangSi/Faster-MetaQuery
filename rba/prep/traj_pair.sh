#!/bin/bash
# Reference trajectories and the statistical-gate acceptance, split over two card pairs (two sandboxes with their own
# /tmp and GPU lock).   ROLE=A: seeds 1-3, then freezes sigma from all 6 seeds, then check --n1 lr_102 and
# check --skip-timing detach_connector.   ROLE=B: seeds 4-6, then (after the freeze) check --n1 noisy_reorder and
# check --quick lr_102.
set -uo pipefail
cd ${WORK:?}/metaquery/ws
seeds() { [ "$ROLE" = A ] && echo 1,2,3 || echo 4,5,6; }
echo "=== $ROLE reference seeds $(seeds) $(date +%T)"
python bench/bench.py record --tree targets/reference --out task/traj/ref --traj-seeds $(seeds) 2>&1 | tail -1
n6() { ls task/traj/ref/traj_s*.r1.json 2>/dev/null | wc -l; }
until [ "$(n6)" -ge 6 ]; do sleep 30; done
if [ "$ROLE" = A ]; then
  rm -f task/traj/ref/*.log
  python -m numerics traj-freeze --ref task/traj/ref --spec bench/traj/spec.json --k 3 --out task/traj/frozen.json.tmp \
    && mv task/traj/frozen.json.tmp task/traj/frozen.json
  python - <<'PY'
import json
fr = json.load(open('task/traj/frozen.json'))
print('seeds', fr['reference_seeds'])
for n, e in fr['endpoints'].items():
    print(f"{n:12s} mean {e['reference_mean']:.6g}  sigma {e['sigma_seed']:.3g}  ({e['sigma_seed'] / abs(e['reference_mean']):.3%})")
PY
else
  until [ -f task/traj/frozen.json ] && python -c "import json,sys; sys.exit(0 if len(json.load(open('task/traj/frozen.json'))['reference_seeds']) == 6 else 1)"; do sleep 30; done
fi
A=/tmp/accept_trees
python "$(dirname "$0")/make_accept.py" targets/reference $A lr_102 noisy_reorder detach_connector | tail -3
mkdir -p runs/accept
check() { echo "=== $ROLE $1 $3 $(date +%T)"; python bench/bench.py check --tree $2 --out runs/accept/$1 $3 2>&1 | tail -1; }
if [ "$ROLE" = A ]; then
  check lr_102_n1 $A/lr_102 --n1
  check detach_connector $A/detach_connector --skip-timing
else
  check noisy_reorder_n1 $A/noisy_reorder --n1
  check lr_102_quick $A/lr_102 --quick
fi
echo "=== $ROLE done $(date +%T)"
