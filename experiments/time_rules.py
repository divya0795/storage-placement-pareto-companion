"""Wall-clock cost of the rule family (review R2.4).

Seeded runs (+S) and the timing column of the controls table exclude the evaluations that build
the rule-family front: one placement per combination of floor-meeting per-tier choices (6 x 5 x 5
= 150 under the current model) and (nf, nc) split, 150(K+1)(K+2)/2 placements (48,750 at K = 24,
712,950 at K = 96). This
script times rule_family() on each realistic instance, single-threaded, REPEATS times, so an
end-to-end seeded run time (rule family plus the run's own seconds) can be reported. It also
checks that the front it builds equals the stored results/raw/<instance>/rules.npz. So that the
comparison is made under one load, it then times, in the same process, seed 1 of SPEA2+S (20,000
evaluations, seeded from the stored rule front) and seed 1 of unseeded MOEA/D at the matched
budget the controls were run with (78,500 evaluations at K = 24, 875,540 at K = 96; see
run_controls.sh). Run it alone on an idle machine.

Usage: python time_rules.py <results/raw> <results/summary> [REPEATS=3]
Output: <results/summary>/rules_timing.csv (rule-family seconds; spea2s_seconds, moead_matched_seconds;
        end_to_end_ratio = moead_matched_seconds / (rule seconds_median + spea2s_seconds))
"""
import os, sys, time
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'model'))
sys.path.insert(0, HERE)
from run_benchmark import load_model  # noqa: E402
from baselines import rule_family, TIERS  # noqa: E402
from algorithms import run  # noqa: E402

CONTROL_BUDGET = {24: 78500, 96: 875540}  # the --evals of run_controls.sh


def n_rule_evals(model):
    """Placements rule_family() evaluates: per-tier floor-meeting choices x (nf, nc) splits."""
    per = [sum(1 for o in model.opts if o.tier == TIERS[t] and model.feasible_option[o.idx])
           for t in range(3)]
    return per[0] * per[1] * per[2] * (model.K + 1) * (model.K + 2) // 2


INSTANCES = os.environ.get('TIME_INSTANCES', 'alibaba-K24,tencent-K24,alibaba-K96,tencent-K96').split(',')

if __name__ == '__main__':
    raw, out = sys.argv[1], sys.argv[2]
    reps = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    inst_dir = os.path.join(HERE, '..', 'data', 'instances')
    params = os.path.join(HERE, '..', 'model', 'params.json')
    rows = []
    for name in INSTANCES:
        model, _ = load_model(os.path.join(inst_dir, name + '.json'), params)
        K = model.K
        secs = []
        for r in range(reps):
            t0 = time.perf_counter()
            F, O = rule_family(model)
            secs.append(time.perf_counter() - t0)
        stored = np.load(os.path.join(raw, name, 'rules.npz'))['F']
        same = bool(len(F) == len(stored) and np.allclose(np.unique(F, axis=0), np.unique(stored, axis=0)))
        nz = np.load(os.path.join(raw, name, 'norm.npz'))
        lo, hi = nz['lo'], nz['hi']
        R = np.load(os.path.join(raw, name, 'rules.npz'))
        t0 = time.perf_counter()
        rs = run('SPEA2+S', model, 1, 20000, lo, hi, seeds=(R['F'], model.encode(R['O'])))
        t_s = time.perf_counter() - t0
        budget = CONTROL_BUDGET[K]
        t0 = time.perf_counter()
        rm = run('MOEA/D', model, 1, budget, lo, hi)
        t_m = time.perf_counter() - t0
        med = float(np.median(secs))
        rows.append(dict(instance=name, K=K, evaluations=n_rule_evals(model),
                         rule_front=len(F), matches_stored=same, repeats=reps,
                         seconds_median=med, seconds_min=float(min(secs)),
                         seconds_max=float(max(secs)),
                         spea2s_seconds=t_s, spea2s_evals=int(rs['n_evals']),
                         moead_matched_seconds=t_m, moead_matched_evals=int(rm['n_evals']),
                         end_to_end_ratio=t_m / (med + t_s), run_only_ratio=t_m / t_s))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(out, 'rules_timing.csv'), index=False)
