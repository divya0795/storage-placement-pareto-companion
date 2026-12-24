#!/bin/sh
# Main comparison: 9 algorithms (5, 3 seeded, and the seeded local-search control LS+S) x 30 seeds on each instance; existing runs are skipped.
set -e
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=${PY:-python3}
for inst in alibaba-K4 tencent-K4; do
  $PY run_benchmark.py ../data/instances/$inst.json ../results/raw/$inst --seeds 30 --evals 2000 --workers ${WORKERS:-10}
done
for inst in alibaba-K24 tencent-K24 alibaba-K96 tencent-K96; do
  $PY run_benchmark.py ../data/instances/$inst.json ../results/raw/$inst --seeds 30 --evals 20000 --workers ${WORKERS:-10}
done
