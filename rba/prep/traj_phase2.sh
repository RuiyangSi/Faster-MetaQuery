#!/bin/bash
# Reference seeds 4-6, the final sigma from all 6 seeds (task/traj/frozen.json), and the phase-1 candidate
# trajectories (lr x 1.02, the math-equivalent rewrite) scored again against it with the gate-3 rule (bound, 3 sigma).
#   sb.sh traj2 bash .../traj_phase2.sh
set -uo pipefail
cd ${WORK:?}/metaquery/ws
echo "=== reference seeds 4-6 $(date +%T)"
python bench/bench.py record --tree targets/reference --out task/traj/ref --traj-seeds ${SEEDS:-4,5,6} 2>&1 | tail -1
rm -f task/traj/ref/*.log
python -m numerics traj-freeze --ref task/traj/ref --spec bench/traj/spec.json --k 3 --out task/traj/frozen.json
python - <<'PY'
import json
fr = json.load(open('task/traj/frozen.json'))
print('seeds', fr['reference_seeds'])
for n, e in fr['endpoints'].items():
    print(f"{n:14s} mean {e['reference_mean']:.6g}  sigma {e['sigma_seed']:.3g}  ({e['sigma_seed'] / abs(e['reference_mean']):.3%})")
PY
mkdir -p runs/accept
for t in lr_102 noisy_reorder; do
  python -m numerics traj-compare --frozen task/traj/frozen.json --cand runs/accept_pre/$t/trajectory --sigma-k 3 \
    --out runs/accept/${t}_n1_final_sigma.json
done
echo "=== phase2 done $(date +%T)"
