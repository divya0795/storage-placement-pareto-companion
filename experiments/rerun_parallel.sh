#!/bin/sh
# Same steps and outputs as rerun_all.sh, scheduled for a many-core machine: the benchmark runs
# on every core, then five independent groups run side by side.
#
#   cd companion/experiments
#   PY=/path/to/venv/bin/python CORES=18 ./rerun_parallel.sh 2>&1 | tee ../results/rerun_parallel.log
#
#   A  analyze -> front_anatomy (4-D and 3-D, side by side) -> three_objective -> held_out
#   B  run_controls -> (after A's analyze) controls.py -> operator_targets
#   C  sensitivity -> drift -> drift_knee -> ablation
#   D  sim_stripe (fixed, exp) -> sim_durability (base and long runs)    [numba threads]
#   E  sim_latency (all seven variants)
#   then make_figures, make_tables, check_chain.
# A step's failure is recorded in ../results/summary/FAILED and stops its group; the script
# exits non-zero if any group failed.
set -e
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
ulimit -n 8192 2>/dev/null || ulimit -n 4096 2>/dev/null || true   # many run files open at once
PY=${PY:-python3}
C=${CORES:-$(sysctl -n hw.ncpu 2>/dev/null || nproc)}
O=../results/summary
mkdir -p $O
rm -f $O/FAILED $O/.analyze_done
export PY
step() { echo "== $1 $(date)"; }
fail() { echo "$1" >> $O/FAILED; echo "!! FAILED $1 $(date)"; exit 1; }
# share of the cores per group after the benchmark. A and E finish early and C within about an
# hour; the matched-budget controls (B) and the durability simulations (D) are the long poles,
# so they get the most (oversubscribed: the short groups' cores pass to them as they finish).
WA=$(( C / 3 )); WB=$(( C / 2 )); WC=$(( C / 3 )); WD=$(( C / 3 ))
[ $WA -lt 1 ] && WA=1; [ $WB -lt 1 ] && WB=1; [ $WC -lt 1 ] && WC=1; [ $WD -lt 1 ] && WD=1

if [ "${SKIP_CLEAN:-0}" = 1 ]; then
  step "resume (existing benchmark runs kept; run_benchmark.py skips them)"
  rm -rf ../results/raw_controls
else
  step clean
  rm -f ../results/raw/*/*.npz ../results/raw/*/*.npy
  rm -rf ../results/raw_controls
fi

step "benchmark (workers $C)"
WORKERS=$C ./run_all_benchmarks.sh > ../results/benchmark.log 2>&1 || fail benchmark

groupA() {
  step A:analyze
  WORKERS=$WA $PY analyze.py ../results/raw $O > $O/analyze.log 2>&1 || fail analyze
  touch $O/.analyze_done
  step A:anatomy
  WORKERS=$WA $PY front_anatomy.py ../results/raw $O > $O/front_anatomy.log 2>&1 &
  p1=$!
  WORKERS=$WA $PY front_anatomy.py ../results/raw $O 3obj > $O/front_anatomy_3obj.log 2>&1 &
  p2=$!
  wait $p1 || fail front_anatomy
  wait $p2 || fail front_anatomy_3obj
  step A:three-objective
  $PY three_objective.py ../results/raw $O > $O/three_objective.log 2>&1 || fail three_objective
  step A:held-out
  $PY held_out.py ../results/raw $O > $O/held_out.log 2>&1 || fail held_out
  step A:done
}
groupB() {
  step B:run_controls
  WORKERS=$WB ./run_controls.sh > ../results/controls.log 2>&1 || fail run_controls
  while [ ! -f $O/.analyze_done ]; do [ -f $O/FAILED ] && fail "controls (analyze failed)"; sleep 30; done
  step B:controls
  $PY controls.py ../results/raw ../results/raw_controls $O > $O/controls.log 2>&1 || fail controls
  $PY operator_targets.py ../results/raw ../results/raw_controls $O > $O/operator_targets.log 2>&1 || fail operator_targets
  step B:done
}
groupC() {
  step C:sensitivity
  $PY sensitivity.py $O NSGA-II+S,SPEA2+S,MOEA/D+S $WC > $O/sensitivity.log 2>&1 || fail sensitivity
  step C:drift
  $PY drift.py ../results/raw $O $WC > $O/drift.log 2>&1 || fail drift
  $PY drift_knee.py ../results/raw $O > $O/drift_knee.log 2>&1 || fail drift_knee
  step C:ablation
  $PY ablation.py $O > $O/ablation.log 2>&1 || fail ablation
  step C:done
}
groupD() {
  export NUMBA_NUM_THREADS=$WD
  step D:stripe
  $PY sim_stripe.py $O 30 400 fixed > $O/sim_stripe_x30_fixed.log 2>&1 || fail sim_stripe_fixed
  $PY sim_stripe.py $O 30 400 exp > $O/sim_stripe_x30_exp.log 2>&1 || fail sim_stripe_exp
  step D:durability
  $PY sim_durability.py $O 30 200 fixed > $O/sim_durability_x30_fixed.log 2>&1 || fail sim_durability
  $PY sim_durability.py $O 30 2000 fixed '3-rep:2' > $O/sim_durability_long_3-repg2.log 2>&1 || fail sim_durability_3rep2
  for o in 'RS(6,3):1' '3-rep:1' 'RS(10,4):1' 'LRC(12,2,2):1'; do
    n=$(echo "$o" | sed 's/[(]//; s/[)]//; s/,/-/g; s/:/g/')
    $PY sim_durability.py $O 30 2000 fixed "$o" 2000000 1000 > $O/sim_durability_long_$n.log 2>&1 || fail "sim_durability_$n"
  done
  step D:done
}
groupE() {
  step E:latency
  $PY sim_latency.py ../results/raw $O > $O/sim_latency.log 2>&1 || fail sim_latency
  for h in 18 98; do
    $PY sim_latency.py ../results/raw $O request $h > $O/sim_latency_request_h$h.log 2>&1 || fail "sim_latency_request_$h"
    $PY sim_latency.py ../results/raw $O poisson $h > $O/sim_latency_poisson_h$h.log 2>&1 || fail "sim_latency_poisson_$h"
  done
  $PY sim_latency.py ../results/raw $O extent 18 16 2 knee,min-cost,min-repair > $O/sim_latency_h18_d16_r2.log 2>&1 || fail sim_latency_d16
  step E:done
}

set +e
groupA & a=$!; groupB & b=$!; groupC & c=$!; groupD & d=$!; groupE & e=$!
wait $a; wait $b; wait $c; wait $d; wait $e
set -e
if [ -f $O/FAILED ]; then echo "failed steps:"; cat $O/FAILED; exit 1; fi

step figures-tables
$PY make_figures.py $O > $O/make_figures.log 2>&1
$PY make_tables.py $O > $O/make_tables.log 2>&1
step chain-check
(cd .. && $PY experiments/check_chain.py) > $O/check_chain.log 2>&1
rm -f $O/.analyze_done
step rescore
CORES=$C PY=$PY ./rescore_with_controls.sh
step DONE
