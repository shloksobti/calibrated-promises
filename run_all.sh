#!/usr/bin/env bash
# Reproduce every result, table and figure (about 10 minutes on a laptop).
# Data: put JSTdatasetR6.dta in data/raw/ (https://www.macrohistory.net/database/) and FRED CSVs in data/raw/fred/
#   SPASTT01INM661N.csv, INDCPIALLMINMEI.csv  (https://fred.stlouisfed.org/graph/fredgraph.csv?id=<ID>)
set -euo pipefail
PY=${PY:-python3}
for e in e1_theory_sim e2_history e3_assets e3b_tau e4_optimizer e5_behaviour e6_india figures tables; do
  echo "== $e"; $PY experiments/$e.py > results/${e}_stdout.txt
done
tectonic -X compile paper/main.tex
