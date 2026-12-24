#!/bin/sh
# Review R2.3/R2.4: rebuild the K = 24 / K = 96 reference fronts as the union of EVERY run the
# paper reports (main benchmark, greedy, rule family AND the search-budget controls of
# run_controls.sh), re-score everything that depends on those fronts, regenerate the tables and
# figures, and finally (alone) time the rule family against SPEA2+S and matched MOEA/D. Run after rerun_all.sh / rerun_parallel.sh (needs
# results/raw and results/raw_controls). Steps are fast (minutes on 18 cores) and idempotent.
#   CORES=18 PY=python ./rescore_with_controls.sh
set -e
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=${PY:-python3}
W=${CORES:-10}
O=../results/summary
export REF_CONTROLS=../results/raw_controls
[ -d "$REF_CONTROLS/alibaba-K24-budget" ] || { echo "no control runs in $REF_CONTROLS" >&2; exit 1; }
step() { echo "== rescore:$1 $(date)"; }
step analyze;        WORKERS=$W $PY analyze.py ../results/raw $O > $O/analyze.log 2>&1
step composition;    $PY ref_composition.py ../results/raw ../results/raw_controls $O > $O/ref_composition.log 2>&1
step anatomy
# each pass holds up to ~3 GB per K = 96 worker; three workers per pass keeps both under ~20 GB
WORKERS=${ANATOMY_WORKERS:-3} $PY front_anatomy.py ../results/raw $O > $O/front_anatomy.log 2>&1 &
p1=$!
WORKERS=${ANATOMY_WORKERS:-3} $PY front_anatomy.py ../results/raw $O 3obj > $O/front_anatomy_3obj.log 2>&1 &
p2=$!
wait $p1; wait $p2
step three-objective; $PY three_objective.py ../results/raw $O > $O/three_objective.log 2>&1
step held-out;       $PY held_out.py ../results/raw $O > $O/held_out.log 2>&1
step controls;       $PY controls.py ../results/raw ../results/raw_controls $O > $O/controls.log 2>&1
step targets;        $PY operator_targets.py ../results/raw ../results/raw_controls $O > $O/operator_targets.log 2>&1
step tables;         $PY make_tables.py $O > $O/make_tables.log 2>&1
step figures;        $PY make_figures.py $O > $O/make_figures.log 2>&1
# last and alone, so the wall-clock comparison is made on an otherwise idle machine
step time-rules;     $PY time_rules.py ../results/raw $O 3 > $O/rules_timing.log 2>&1
step done
