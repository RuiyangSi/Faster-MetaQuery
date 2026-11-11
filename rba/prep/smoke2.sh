#!/bin/bash
# After the strict-determinism and no-save fixes: the trajectory path (3 steps), then the bitwise pair.
set -uo pipefail
cd ${WORK:?}/metaquery/ws
cp bench/traj/spec.json /tmp/spec.json.orig
python - <<'PY'
import json
s = json.load(open('bench/traj/spec.json'))
s['case'] = {"steps": 3, "phase": "train", "schedule": {"warmup_steps": 1, "max_steps": 3}}
s['endpoints'] = [{"name": "loss", "loss": "loss", "steps": [1, 3]}, {"name": "upd", "loss": "update_absmean", "steps": [1, 3]}]
json.dump(s, open('bench/traj/spec.json', 'w'), indent=1)
PY
rm -rf runs/smoke/traj
echo "=== trajectory $(date +%T)"; python bench/bench.py record --tree targets/reference --out runs/smoke/traj --traj-seeds 1 2>&1 | tail -1
cp /tmp/spec.json.orig bench/traj/spec.json
cat runs/smoke/traj/traj_s1.r0.json 2>/dev/null | python -c 'import json,sys; m=json.load(sys.stdin); print([s["losses"] for s in m["steps"]])'
OUT=runs/smoke bash "$(dirname "$0")/bitwise_pair.sh"
