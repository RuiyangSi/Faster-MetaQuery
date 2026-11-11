#!/bin/bash
# Final trajectory design (CPU): utop_first (step 1) replaces utop_peak, sigma refrozen from the 6 recorded reference
# seeds, and the acceptance trajectories (lr x 1.02, the math-equivalent rewrite, detach_connector) scored against it
# with the gate-3 rule.
set -euo pipefail
cd ${WORK:?}/metaquery/ws
python - <<'PY'
import json
s = json.load(open('bench/traj/spec.json'))
s['endpoints'] = [e for e in s['endpoints'] if e['name'] != 'utop_peak']
if not any(e['name'] == 'utop_first' for e in s['endpoints']):
    s['endpoints'].insert(4, {'name': 'utop_first', 'loss': 'update_top1pct', 'steps': [1, 2]})
open('bench/traj/spec.json', 'w').write(json.dumps(s, indent=1) + '\n')
print([e['name'] for e in s['endpoints']])
PY
python -m numerics traj-freeze --ref task/traj/ref --spec bench/traj/spec.json --k 3 --out task/traj/frozen.json
for t in lr_102_n1 noisy_reorder_n1 detach_connector; do
  [ -d runs/accept/$t/trajectory ] || { echo "no trajectory for $t"; continue; }
  python -m numerics traj-compare --frozen task/traj/frozen.json --cand runs/accept/$t/trajectory --sigma-k 3 \
    --out runs/accept/${t}_final_sigma.json || true
done
