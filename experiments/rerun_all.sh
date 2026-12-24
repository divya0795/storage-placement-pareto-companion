#!/bin/sh
# Regenerate every result in the paper from scratch, in dependency order.
#
#   cd companion/experiments
#   PY=/path/to/venv/bin/python WORKERS=10 ./rerun_all.sh 2>&1 | tee ../results/rerun_all.log
#
# Deletes the existing benchmark runs first (run_benchmark.py skips runs that exist, so stale
# runs from an older model would otherwise be kept). Each step writes into ../results/ and
# logs to ../results/summary/<step>.log; the script stops at the first failing step.
#
# Wall times on a 10-core Apple-silicon laptop (WORKERS=10), measured 2026-12-22:
#   benchmark 20 min, analyze 27 min, front_anatomy 2 h 30 min (4-D) — the 3-D pass is similar;
#   the remaining steps were not timed in that run.
set -e
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
ulimit -n 8192 2>/dev/null || ulimit -n 4096 2>/dev/null || true   # many run files open at once
PY=${PY:-python3}
W=${WORKERS:-10}
export PY WORKERS=$W
O=../results/summary
mkdir -p $O
step() { echo "== $1 $(date)"; }

step clean
rm -f ../results/raw/*/*.npz ../results/raw/*/*.npy
rm -rf ../results/raw_controls

step benchmark;      ./run_all_benchmarks.sh > ../results/benchmark.log 2>&1
step analyze;        $PY analyze.py ../results/raw $O > $O/analyze.log 2>&1
step anatomy;        $PY front_anatomy.py ../results/raw $O > $O/front_anatomy.log 2>&1
step anatomy-3obj;   $PY front_anatomy.py ../results/raw $O 3obj > $O/front_anatomy_3obj.log 2>&1
step three-objective; $PY three_objective.py ../results/raw $O > $O/three_objective.log 2>&1
step controls;       ./run_controls.sh > ../results/controls.log 2>&1
                     $PY controls.py ../results/raw ../results/raw_controls $O > $O/controls.log 2>&1
step targets;        $PY operator_targets.py ../results/raw ../results/raw_controls $O > $O/operator_targets.log 2>&1
step held-out;       $PY held_out.py ../results/raw $O > $O/held_out.log 2>&1
step sensitivity;    $PY sensitivity.py $O NSGA-II+S,SPEA2+S,MOEA/D+S $W > $O/sensitivity.log 2>&1
step drift;          $PY drift.py ../results/raw $O $W > $O/drift.log 2>&1
                     $PY drift_knee.py ../results/raw $O > $O/drift_knee.log 2>&1
step ablation;       $PY ablation.py $O > $O/ablation.log 2>&1
step stripe;         $PY sim_stripe.py $O 30 400 fixed > $O/sim_stripe_x30_fixed.log 2>&1
                     $PY sim_stripe.py $O 30 400 exp > $O/sim_stripe_x30_exp.log 2>&1
step durability;     $PY sim_durability.py $O 30 200 fixed > $O/sim_durability_x30_fixed.log 2>&1
                     $PY sim_durability.py $O 30 2000 fixed '3-rep:2' > $O/sim_durability_long_3-repg2.log 2>&1
for o in 'RS(6,3):1' '3-rep:1' 'RS(10,4):1' 'LRC(12,2,2):1'; do
  n=$(echo "$o" | sed 's/[(]//; s/[)]//; s/,/-/g; s/:/g/')
  $PY sim_durability.py $O 30 2000 fixed "$o" 2000000 1000 > $O/sim_durability_long_$n.log 2>&1
done
step latency;        $PY sim_latency.py ../results/raw $O > $O/sim_latency.log 2>&1
for h in 18 98; do
  $PY sim_latency.py ../results/raw $O request $h > $O/sim_latency_request_h$h.log 2>&1
  $PY sim_latency.py ../results/raw $O poisson $h > $O/sim_latency_poisson_h$h.log 2>&1
done
$PY sim_latency.py ../results/raw $O extent 18 16 2 knee,min-cost,min-repair > $O/sim_latency_h18_d16_r2.log 2>&1
step figures-tables; $PY make_figures.py $O > $O/make_figures.log 2>&1
                     $PY make_tables.py $O > $O/make_tables.log 2>&1
step chain-check;    (cd .. && $PY experiments/check_chain.py) > $O/check_chain.log 2>&1
step rescore;       CORES=$W PY=$PY ./rescore_with_controls.sh
step DONE
