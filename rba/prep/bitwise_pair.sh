#!/bin/bash
# Record the reference twice (bench cases, deterministic mode) and compare: the reference must be bitwise identical
# to itself. OUT (default runs/smoke) names where the two recordings go.  sb.sh bitwise bash .../bitwise_pair.sh
set -uo pipefail
cd ${WORK:?}/metaquery/ws
O=${OUT:-runs/smoke}
rm -rf $O/recA $O/recB; mkdir -p $O
echo "=== record A $(date +%T)"; python bench/bench.py record --tree targets/reference --out $O/recA 2>&1 | tail -1
echo "=== record B $(date +%T)"; python bench/bench.py record --tree targets/reference --out $O/recB 2>&1 | tail -1
PYTHONPATH=. python -m numerics calibrate --ref $O/recA --variants $O/recB --out $O/thresholds_AB.json 2>&1 | tail -1
PYTHONPATH=. python -m numerics compare --ref $O/recA --cand $O/recB --thresholds $O/thresholds_AB.json --out $O/compare_AB.json 2>&1 | tail -1
echo "=== done $(date +%T)"
