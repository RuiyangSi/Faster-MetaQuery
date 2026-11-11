#!/bin/bash
# Statistical-gate power check before the full freeze: reference trajectories on seeds 1-3, a provisional sigma
# (task/traj/frozen.json, refrozen later from 6 seeds), then check --n1 on the control arm (lr x 1.02: must be
# INCORRECT) and on a math-equivalent rewrite (must PASS).   sb.sh traj1 bash .../traj_phase1.sh
set -uo pipefail
cd ${WORK:?}/metaquery/ws
echo "=== reference seeds 1-3 $(date +%T)"
python bench/bench.py record --tree targets/reference --out task/traj/ref --traj-seeds ${SEEDS:-1,2,3} 2>&1 | tail -1
python -m numerics traj-freeze --ref task/traj/ref --spec bench/traj/spec.json --k 3 --out task/traj/frozen.json
python - <<'PY'
import json
fr = json.load(open('task/traj/frozen.json'))
for n, e in fr['endpoints'].items():
    print(f"{n:14s} mean {e['reference_mean']:.6g}  sigma {e['sigma_seed']:.3g}  ({e['sigma_seed'] / abs(e['reference_mean']):.3%})")
print({s: {k: round(v, 6) for k, v in vals.items()} for s, vals in fr['reference_values'].items()})
PY
A=/tmp/accept_trees
python "$(dirname "$0")/make_accept.py" targets/reference $A lr_102 noisy_reorder | tail -2
for t in lr_102 noisy_reorder; do
  echo "=== check --n1 $t $(date +%T)"
  python bench/bench.py check --tree $A/$t --n1 --out runs/accept_pre/$t 2>&1 | tail -1
  python - "$t" <<'PY'
import json, sys
d = json.load(open(f'runs/accept_pre/{sys.argv[1]}/check.json'))
tr = (d.get('correctness') or {}).get('trajectory') or {}
print(d['status'], {n: round(e['mean_in_sigma'], 2) for n, e in (tr.get('endpoints') or {}).items()})
PY
done
echo "=== phase1 done $(date +%T)"
