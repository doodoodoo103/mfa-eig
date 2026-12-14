#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"

python data/prepare_data.py --strict-checksums
python data/prepare_paul15.py
for s in 0 1 2 3 4; do
  for d in CUBE IndianPines PaviaU Salinas Isolet Paul15 lung TOX_171 ALLAML Prostate_GE GLIOMA Paul15nolib Thyroid; do
    python experiments/bench.py $d $s; done
  for d in HeartCleveland Thyroid; do python experiments/bench.py $d $s mix; done
done
T3="CUBE IndianPines PaviaU Salinas Isolet Paul15 lung ALLAML Prostate_GE"
for s in 0 1 2; do for d in $T3; do
  for e in mdiag fullcov oracle gdfs dime eddi dc; do python experiments/$e.py $d $s; done
done; done
for s in 0 1 2 3 4; do for d in CUBE IndianPines PaviaU Salinas Isolet lung TOX_171 ALLAML Prostate_GE GLIOMA Paul15; do
  python experiments/mc.py $d $s; done; done
for L in 3 4 5; do for dl in 1.5 2.5 4.0; do for s in 0 1 2; do python experiments/tree.py $L $dl $s; done; done; done
for s in 0 1 2; do
  for r in 0.0 0.15 0.3 0.45 0.6 0.75 0.9; do python experiments/corr.py $r $s 10; done
  for mm in 5 20; do for r in 0.0 0.3 0.6 0.9; do python experiments/corr.py $r $s $mm; done; done
done
python analysis/aggregate.py
python analysis/figures.py
