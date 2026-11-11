#!/bin/bash
# Record the reference trajectories for the frozen seeds (one process each) and freeze sigma per endpoint.
# Run inside the sandbox with PREP=1: sb.sh traj bash /path/to/freeze_traj.sh
set -euo pipefail
cd ${WORK:?}/metaquery/ws
SEEDS=${SEEDS:-1,2,3,4,5,6}
python bench/bench.py record --tree targets/reference --out task/traj/ref --traj-seeds $SEEDS
python -m numerics traj-freeze --ref task/traj/ref --spec bench/traj/spec.json --k 3 --out task/traj/frozen.json
python - <<'PY'
import json
fr = json.load(open('task/traj/frozen.json'))
print(json.dumps({'seeds': fr['reference_seeds'],
                  'endpoints': {n: {'mean': e['reference_mean'], 'sigma': e['sigma_seed'],
                                    'sigma_rel': e['sigma_seed'] / abs(e['reference_mean'])}
                                for n, e in fr['endpoints'].items()}}, indent=1))
PY
echo TRAJ_FROZEN
