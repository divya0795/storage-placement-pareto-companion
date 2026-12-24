# Companion archive: Pareto Fronts for Storage Placement

Code, derived data and every run behind the paper *Pareto Fronts for Storage Placement:
Multi-Objective Evolutionary Search over Tier, Redundancy Scheme and Rack Spread*
(D. Chukkapalli; submitted to the Vietnam Journal of Computer Science).

**Deposit.** Archived on Zenodo under the concept DOI
[10.5281/zenodo.25614455](https://doi.org/10.5281/zenodo.25614455) (always resolves to the latest version; v1.0.0:
[10.5281/zenodo.25614456](https://doi.org/10.5281/zenodo.25614456)). Source mirror at <https://github.com/divya0795/storage-placement-pareto-companion>.

Code is MIT-licensed and data CC BY 4.0 (see `LICENSE`). Cite via `CITATION.cff`.

## Layout

| Path | Contents |
|---|---|
| `model/params.json` | every model parameter, each with its source or marked as an assumption |
| `model/markov.py` | durability CTMC per option (symmetry-reduced, rack bursts, rack-unit repair) |
| `model/options.py` | the 36-option menu (tier x scheme x chunks-per-rack g) with loss probabilities |
| `model/evaluate.py` | vectorised objectives (cost, latency, loss, repair traffic) and the repair operator |
| `data_prep/` | trace download, per-extent extraction, class/instance construction, Backblaze AFRs |
| `data/backblaze_model_afr*.csv` | failures and drive-days per model (and per quarter), Q1 2024 to Q3 2026 |
| `data/instances/` | the optimisation instances (K = 4, 24, 96; drift weeks 2-4) and class members |
| `experiments/` | algorithms, baselines, benchmark driver, analysis, drift, sensitivity, simulators, figures |
| `results/raw/<instance>/` | one `.npz` per run (front objectives `F`, genomes `X`, seconds) plus greedy and normalisation bounds; `reference_front.npy` (the exact front at K = 4; at K = 24 and 96 the non-dominated union of every run, the control runs included, plus the greedy placements and the rule family) and, at K = 24 and 96 only, `reference_front_main.npy` (the same union without the control runs) |
| `results/raw_controls/<instance>-budget/`, `<instance>-extremes/` | the K = 24 and 96 control runs, matched-budget (NSGA-II, SPEA2, MOEA/D) and extremes-seeded (NSGA-II+X, SPEA2+X), one `.npz` per run |
| `results/summary/` | every CSV/JSON the paper's tables and figures are read from; `tex/` holds the generated figures and table bodies |

## Environment

Python 3.12 with the pinned packages:

```text
python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
```

## Quick checks (seconds)

The reduced durability chain, in both repair forms (per-chunk and the rack-unit form the model
uses), against a brute-force chain over every set of lost chunks, for every HDD option:

```console
$ python experiments/check_chain.py
3-rep       g=1  per-chunk 1.106902e-07 1.106902e-07  rack-unit 1.106902e-07 1.106902e-07 /stripe-year
3-rep       g=2  per-chunk 6.513023e-05 6.513023e-05  rack-unit 1.064473e-04 1.064473e-04 /stripe-year
RS(6,3)     g=1  per-chunk 9.579409e-07 9.579409e-07  rack-unit 9.579409e-07 9.579409e-07 /stripe-year
RS(6,3)     g=2  per-chunk 1.794708e-03 1.794708e-03  rack-unit 3.532512e-03 3.532512e-03 /stripe-year
RS(6,3)     g=3  per-chunk 6.081527e-03 6.081527e-03  rack-unit 7.426661e-03 7.426661e-03 /stripe-year
RS(10,4)    g=1  per-chunk 2.235169e-07 2.235169e-07  rack-unit 2.235169e-07 2.235169e-07 /stripe-year
RS(10,4)    g=2  per-chunk 2.174735e-04 2.174735e-04  rack-unit 3.691206e-04 3.691206e-04 /stripe-year
RS(10,4)    g=3  per-chunk 6.181565e-03 6.181565e-03  rack-unit 9.765925e-03 9.765925e-03 /stripe-year
RS(10,4)    g=4  per-chunk 1.652022e-02 1.652022e-02  rack-unit 2.144763e-02 2.144763e-02 /stripe-year
LRC(12,2,2) g=1  per-chunk 1.363333e-05 1.363333e-05  rack-unit 1.363333e-05 1.363333e-05 /stripe-year
LRC(12,2,2) g=2  per-chunk 8.438883e-03 8.438883e-03  rack-unit 1.639876e-02 1.639876e-02 /stripe-year
LRC(12,2,2) g=3  per-chunk 2.266209e-02 2.266209e-02  rack-unit 2.858612e-02 2.858612e-02 /stripe-year
reduced and brute-force chains agree within 1e-6 relative: True
```

## Reproducing the paper (hours; 12-core workstation)

Data preparation (needs network access; the traces are public):

```text
# in a working folder outside the archive:
python <companion>/data_prep/list_trace_keys.py   # -> traces/s3_listing.json
python <companion>/data_prep/fetch_traces.py      # 100 volumes per trace (seed 4002) -> traces/<name>/
python <companion>/data_prep/extract_extents.py traces/alibaba alibaba_extents.parquet
python <companion>/data_prep/extract_extents.py traces/tencent tencent_extents.parquet
python <companion>/data_prep/extract_hours.py traces/alibaba 1577808000 alibaba_hours.npz 18 90 98 130 144
# back in the archive:
python data_prep/make_instances.py alibaba_extents.parquet data/instances alibaba 300
python data_prep/make_instances.py tencent_extents.parquet data/instances tencent 385
python data_prep/backblaze_afr.py <zip_dir> data/backblaze_model_afr.csv
```

Experiments (run from `experiments/`; each writes into `../results/`). `rerun_all.sh` runs
every step below in order, after deleting the old benchmark runs. It then ends with
`rescore_with_controls.sh`, which rebuilds the K = 24 / K = 96 reference fronts with the control
archives included, rescores every result that depends on them, regenerates the tables and
figures, and finally times the rule family (`time_rules.py` -> `rules_timing.csv`).
`version_shift.py` (review R2.9) is not run, because it needs the pre-fix version (commit
e4e9ee18; see its docstring):

```text
PY=python WORKERS=10 ./rerun_all.sh 2>&1 | tee ../results/rerun_all.log   # everything below
PY=python ./run_all_benchmarks.sh                       # RQ1-RQ2: 9 algorithms (5 + 3 seeded + LS+S) x 30 seeds x 6 instances,
                                                        #   plus rules.npz (rule family) and greedy.npz per instance
python analyze.py ../results/raw ../results/summary     # HV, IGD+, statistics -> runs.csv, stats.csv
python front_anatomy.py ../results/raw ../results/summary   # RQ3 -> anatomy.csv, greedy.csv, front_*.csv
python front_anatomy.py ../results/raw ../results/summary 3obj   # RQ3 on the (cost, loss, repair) front -> *_3obj.csv
python three_objective.py ../results/raw ../results/summary  # RQ3 -> three_objective*.csv (fronts without latency)
PY=python ./run_controls.sh                              # RQ2 controls: unseeded at matched budget, extremes-seeded (+X)
python controls.py ../results/raw ../results/raw_controls ../results/summary          # -> controls.csv
python operator_targets.py ../results/raw ../results/raw_controls ../results/summary  # RQ2 -> operator_targets.csv ($ at loss targets)
python held_out.py ../results/raw ../results/summary    # RQ4 -> held_out*.csv (greedy comparison re-scored on weeks 2-4)
python sensitivity.py ../results/summary               # RQ4: 27 variants x 2 instances, NSGA-II+S/SPEA2+S/MOEA/D+S
                                                        #   x 10 seeds + rule family -> sensitivity.csv
python drift.py ../results/raw ../results/summary 4     # RQ4 -> drift.csv (HV ratio, additive epsilon, knee re-scored)
python drift_knee.py ../results/raw ../results/summary  # RQ4 -> drift_knee.csv (week-1 knee: flash share, drives per week)
python sim_stripe.py ../results/summary 30 400 fixed    # RQ5 durability, fixed repair durations
python sim_stripe.py ../results/summary 30 400 exp      # RQ5 durability, exponential repair
python sim_durability.py ../results/summary 30 200 fixed  # RQ5 cluster-level durability simulation
python sim_durability.py ../results/summary 30 2000 fixed '3-rep:2'     # 10x longer run of one option
python sim_durability.py ../results/summary 30 2000 fixed 'RS(6,3):1' 2000000 1000
                                                        #   low-rate option run to 1,000 expected losses
                                                        #   (also 3-rep:1, RS(10,4):1, LRC(12,2,2):1)
python ablation.py ../results/summary                  # RQ3 ablation of the option menu (K = 4, exact)
python sim_latency.py ../results/raw ../results/summary # RQ5 trace-driven latency simulation (extent mode)
python sim_latency.py ../results/raw ../results/summary request 18   # even-load diagnostic, one hour
python sim_latency.py ../results/raw ../results/summary poisson 18   # Poisson-arrival check, one hour
python sim_latency.py ../results/raw ../results/summary extent 18 16 2 knee,min-cost,min-repair  # 16 drives per tier, 2 hash seeds, 3 members
python make_figures.py ../results/summary               # pgfplots figures pasted into body.tex
python make_tables.py ../results/summary                # table bodies pasted into body.tex
CORES=10 PY=python ./rescore_with_controls.sh           # R2.3: rebuild the K = 24 / 96 reference fronts as the union with the
                                                        #   control archives (REF_CONTROLS=../results/raw_controls; the main-run
                                                        #   front is kept as reference_front_main.npy) and rerun analyze,
                                                        #   front_anatomy (4-D and 3obj), three_objective, held_out, controls,
                                                        #   operator_targets, tables and figures, then time_rules.py
python time_rules.py ../results/raw ../results/summary 3   # R2.4 -> rules_timing.csv: rule family, SPEA2+S and matched MOEA/D
                                                        #   wall time (run alone on an idle machine)
python version_shift.py <old companion> ../results/raw ../results/summary   # R2.9 -> version_shift.csv,
                                                        #   version_shift_usage.csv (old companion = commit e4e9ee18,
                                                        #   extracted as in the script header; not run by rerun_all.sh)
```

`claims-to-experiments.md` maps every number in the paper to the script and file it comes from.

`sim_latency.py` reads the hourly per-extent request records produced by
`data_prep/extract_hours.py` (set `IDEA4002_DERIVED` to their folder).

## Data sources

- Alibaba 2020 cloud block-storage trace and Tencent CBS trace, per-volume oracleGeneral files from
  the libCacheSim dataset bucket (`s3://cache-datasets/cache_dataset_oracleGeneral/2020_alibabaBlock/`
  and `.../2020_tencentBlock/`). The sampled volumes are listed in `data/sample_manifest.json`.
- Backblaze Drive Stats quarterly data sets, Q1 2024 to Q3 2026
  (https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data).
