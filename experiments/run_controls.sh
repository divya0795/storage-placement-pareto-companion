#!/bin/sh
# Search-budget controls for RQ2 (run after run_all_benchmarks.sh and analyze.py):
#  budget   unseeded NSGA-II, SPEA2 and MOEA/D given at least the evaluations a seeded run spends in
#           total, rule family (150(K+1)(K+2)/2: 48,750 at K = 24, 712,950 at K = 96) plus its own
#           20,000. They run 78,500 and 875,540, 14-19% more: these totals were set when 180 per-tier
#           choices met the floor, before the burst-repair fix removed HDD 3-rep g=2;
#  extremes NSGA-II+X and SPEA2+X, seeded with the four greedy placements and the feasible
#           uniform placements (every class on one option) instead of the rule family.
# 30 seeds each. Scored by controls.py against the reference fronts, which include these runs
# when analyze.py runs with REF_CONTROLS (rescore_with_controls.sh); new_share is measured against
# the front of the main runs alone (reference_front_main.npy).
set -e
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=${PY:-python3}
for inst in alibaba-K24 tencent-K24; do
  $PY run_benchmark.py ../data/instances/$inst.json ../results/raw_controls/$inst-budget --seeds 30 --evals 78500 --workers ${WORKERS:-10} --algos NSGA-II,SPEA2,MOEA/D
done
for inst in alibaba-K96 tencent-K96; do
  $PY run_benchmark.py ../data/instances/$inst.json ../results/raw_controls/$inst-budget --seeds 30 --evals 875540 --workers ${WORKERS:-10} --algos NSGA-II,SPEA2,MOEA/D
done
for inst in alibaba-K24 tencent-K24 alibaba-K96 tencent-K96; do
  $PY run_benchmark.py ../data/instances/$inst.json ../results/raw_controls/$inst-extremes --seeds 30 --evals 20000 --workers ${WORKERS:-10} --algos NSGA-II+X,SPEA2+X
done
