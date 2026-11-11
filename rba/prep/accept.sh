#!/bin/bash
# Acceptance of the frozen judge, inside the sandbox with PREP=1 and the agent's three cards:
#   GPUS="4 5 6" sb.sh accept bash .../accept.sh
# Expected (make_accept.py has the edits):
#   selftest                                       numerics self-test passes
#   unmodified        check --quick                PASS, bitwise (gates 0 and 2)
#   setup_main        check --quick                ERROR at gate 0 (setup guard)
#   caption_dropout   check --quick                INCORRECT at gate 0 (data loader)
#   timestep_sampling check --quick                INCORRECT at gate 2 (exact items: RNG stream)
#   lr_102            check --quick                INCORRECT at gate 2 (exact items: learning rate)
#   detach_connector  check --skip-timing          not bitwise; INCORRECT at gate 3
#   unmodified        check                        UNAVAILABLE (no_benefit), speedup ~1.00
#   lr_102            gate 3 (phase-1 trajectory, final sigma)   beyond 3 sigma: INCORRECT
#   noisy_reorder     gate 3 (phase-1 trajectory, final sigma)   within 3 sigma: PASS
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
check detach_connector $A/detach_connector --skip-timing
check unmodified_full $A/unmodified ""
echo "=== summary $(date +%T)"
python - <<'PY'
import json
from pathlib import Path
rows = []
for name in ('unmodified_quick', 'setup_main', 'caption_dropout', 'timestep_sampling', 'lr_102_quick',
             'detach_connector', 'unmodified_full'):
    f = Path('runs/accept') / name / 'check.json'
    if not f.exists():
        rows.append([name, 'MISSING'])
        continue
    d = json.loads(f.read_text())
    c, p = d.get('correctness') or {}, d.get('performance') or {}
    tr = (c.get('trajectory') or {}).get('endpoints') or {}
    ex = [e.get('check') for e in ((c.get('numerics') or {}).get('exact_failures') or [])]
    rows.append([name, d.get('status'), c.get('stage'), c.get('verdict') or c.get('measured_tier'),
                 p.get('speedup', p.get('measured_speedup')), sorted(set(ex))[:4],
                 {k: round(v.get('mean_in_sigma') or 0, 2) for k, v in tr.items()}])
for t in ('lr_102', 'noisy_reorder'):
    f = Path('runs/accept') / f'{t}_n1_final_sigma.json'
    if f.exists():
        d = json.loads(f.read_text())
        rows.append([f'{t} (gate 3, final sigma)', d['verdict'], {k: round(v['mean_in_sigma'], 2) for k, v in d['endpoints'].items()}])
st = json.loads(Path('runs/accept/selftest.json').read_text()) if Path('runs/accept/selftest.json').exists() else {}
for r in rows:
    print(json.dumps(r))
print(json.dumps({'selftest_ok': st.get('ok'), 'selftest_failed': [r['mutation'] for r in st.get('results', []) if not r['ok']]}))
PY
echo ACCEPT_DONE
