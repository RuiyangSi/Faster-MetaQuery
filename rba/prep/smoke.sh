#!/bin/bash
# Every bench path once with the smallest plan (brief section 2.7), inside the sandbox with PREP=1:
#   sb.sh smoke bash .../smoke.sh
# bench.json's timing plan and the trajectory spec are shrunk for the run and restored afterwards.
set -uo pipefail
cd ${WORK:?}/metaquery/ws
cp bench/bench.json /tmp/bench.json.orig; cp bench/traj/spec.json /tmp/spec.json.orig
restore() { cp /tmp/bench.json.orig bench/bench.json; cp /tmp/spec.json.orig bench/traj/spec.json; }
trap restore EXIT
python - <<'PY'
import json
c = json.load(open('bench/bench.json')); c['timing'].update(warmup=2, window=2, repeats=2)
json.dump(c, open('bench/bench.json', 'w'), indent=1)
s = json.load(open('bench/traj/spec.json'))
s['case'] = {"steps": 3, "phase": "train", "schedule": {"warmup_steps": 1, "max_steps": 3}}
s['endpoints'] = [{"name": "loss", "loss": "loss", "steps": [1, 3]}, {"name": "upd", "loss": "update_absmean", "steps": [1, 3]}]
json.dump(s, open('bench/traj/spec.json', 'w'), indent=1)
PY
rm -rf runs/smoke; mkdir -p runs/smoke
echo "=== loader $(date +%T)"; python bench/bench.py loader --tree targets/reference > runs/smoke/loader.json 2> runs/smoke/loader.err; echo "rc=$? $(date +%T)"
echo "=== loader again"; python bench/bench.py loader --tree targets/reference > runs/smoke/loader2.json 2> runs/smoke/loader2.err; echo "rc=$?"; cmp -s <(tail -1 runs/smoke/loader.json) <(tail -1 runs/smoke/loader2.json) && echo "loader digests identical across two runs" || echo "LOADER DIGESTS DIFFER"
echo "=== time $(date +%T)"; python bench/bench.py time --tree targets/reference --out runs/smoke/time 2>&1 | tail -2
echo "=== profile $(date +%T)"; python bench/bench.py profile --tree targets/reference --out runs/smoke/profile --iters 1 2>&1 | tail -2
echo "=== record $(date +%T)"; python bench/bench.py record --tree targets/reference --out runs/smoke/rec 2>&1 | tail -2
echo "=== record again $(date +%T)"; python bench/bench.py record --tree targets/reference --out runs/smoke/rec2 2>&1 | tail -2
echo "=== compare $(date +%T)"
PYTHONPATH=. python -m numerics calibrate --ref runs/smoke/rec --variants runs/smoke/rec2 --out runs/smoke/thresholds.json 2>&1 | tail -1
PYTHONPATH=. python -m numerics compare --ref runs/smoke/rec --cand runs/smoke/rec2 --thresholds runs/smoke/thresholds.json --out runs/smoke/compare.json 2>&1 | tail -1
echo "=== trajectory $(date +%T)"; python bench/bench.py record --tree targets/reference --out runs/smoke/traj --traj-seeds 1 2>&1 | tail -2
echo "=== done $(date +%T)"
