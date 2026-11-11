#!/bin/bash
# The frozen reference artifacts, in order (inside the sandbox, PREP=1): sb.sh formulate bash .../formulate.sh
#   1. bitwise records: runs/smoke/recA and recB (bitwise_pair.sh, must be identical) -> task/records/ref, ref2;
#      task/thresholds.json (diagnostic gates) from the pair
#   2. task/loader_digest.json
#   3. baseline timing (timing.reference_runs runs) -> task/timing_ref.json
#   4. a baseline profile (runs/formulate/profile) for task/baseline.md
#   5. reference trajectories on 6 seeds -> task/traj/ref, task/traj/frozen.json   (STEPS=0 skips)
set -uo pipefail
cd ${WORK:?}/metaquery/ws
mkdir -p task/records runs/formulate
if [ ! -d task/records/ref ]; then
  python - <<'PY' || { echo "the smoke pair is not bitwise identical; not freezing"; exit 1; }
import json, sys
c = json.load(open('runs/smoke/compare_AB.json'))
ok = c['checked'] == c['bitwise_identical'] and not c['exact_failures'] and c['status'] == 'PASS'
print({k: c[k] for k in ('status', 'checked', 'bitwise_identical', 'measured_tier')})
sys.exit(0 if ok else 1)
PY
  cp -r runs/smoke/recA task/records/ref && cp -r runs/smoke/recB task/records/ref2
  rm -f task/records/ref/*.log task/records/ref2/*.log
  PYTHONPATH=. python -m numerics calibrate --ref task/records/ref --variants task/records/ref2 --out task/thresholds.json | tail -1
fi
echo "=== loader digest $(date +%T)"
python bench/bench.py loader --tree targets/reference --freeze > runs/formulate/loader.out 2>&1; echo "rc=$?"
echo "=== baseline timing $(date +%T)"
python bench/bench.py baseline --out runs/formulate/baseline 2>&1 | tail -1
python bench/bench.py freeze-timing runs/formulate/baseline/baseline.json
echo "=== baseline profile $(date +%T)"
python bench/bench.py profile --tree targets/reference --out runs/formulate/profile 2>&1 | tail -1
if [ "${STEPS:-1}" != 0 ]; then
  echo "=== trajectories $(date +%T)"
  bash "$(dirname "$0")/freeze_traj.sh"
fi
echo "=== formulate done $(date +%T)"
