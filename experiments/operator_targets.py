"""Search's added value in dollars (RQ2): the cheapest placement that meets an operator target.

Targets: annual byte-weighted loss at most 10^-11, 10^-12, 10^-13 and 10^-14, each read two
ways: loss alone ('loss'), and loss with repair traffic within 20% of the least repair any
reference-front member reaches at that loss ('loss+repair'; more durable placements need more
repair traffic, so one fixed repair cap would leave the deep targets unmet). For each target and
K = 24 / K = 96 instance, the cheapest member that meets it in: the reference front; the
rule-family front; the union of the unseeded searches at 20,000 evaluations (NSGA-II, SPEA2,
MOEA/D, MOPSO, WS-GA, 30 seeds each); the union of the matched-budget unseeded runs
(run_controls.sh); and the union of the seeded searches (+S). Also the median over seeds of the
cheapest qualifying member of a single SPEA2+S run and of a single unseeded NSGA-II run.

Usage: python operator_targets.py <results/raw> <results/raw_controls> <results/summary>
"""
import glob, os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from algorithms import ALGOS, SEEDED  # noqa: E402

INSTANCES = ['alibaba-K24', 'tencent-K24', 'alibaba-K96', 'tencent-K96']
TARGETS = [-11, -12, -13, -14]


def runs(d, algos):
    return [np.load(f)['F'] for a in algos for f in sorted(glob.glob(os.path.join(d, f"{a.replace('/', '')}_*.npz")))]


def cheapest(F, t, rmax):
    ok = (F[:, 2] <= t) & (F[:, 3] <= rmax)
    return float(F[ok, 0].min()) if ok.any() else np.nan


if __name__ == '__main__':
    raw, rawc, out = sys.argv[1:4]
    rows = []
    for inst in INSTANCES:
        d = os.path.join(raw, inst)
        ref = np.load(os.path.join(d, 'reference_front.npy'))
        sets = {'reference': ref, 'rules': np.load(os.path.join(d, 'rules.npz'))['F'],
                'unseeded': np.vstack(runs(d, ALGOS)),
                'seeded': np.vstack(runs(d, SEEDED))}
        b = runs(os.path.join(rawc, f'{inst}-budget'), ['NSGA-II', 'SPEA2', 'MOEA/D'])
        if b:
            sets['unseeded_matched_budget'] = np.vstack(b)
        single = {'SPEA2+S_run': runs(d, ['SPEA2+S']), 'NSGA-II_run': runs(d, ['NSGA-II'])}
        for t in TARGETS:
          okr = ref[:, 2] <= t
          for kind in ('loss', 'loss+repair'):
            rmax = np.inf if kind == 'loss' or not okr.any() else 1.2 * float(ref[okr, 3].min())
            rec = dict(instance=inst, log10_loss_max=t, target=kind, repair_max_tb=rmax)
            for k, F in sets.items():
                rec[k] = cheapest(F, t, rmax)
            for k, Fs in single.items():
                v = np.array([cheapest(F, t, rmax) for F in Fs])
                rec[k + '_median'] = float(np.nanmedian(v)) if np.isfinite(v).any() else np.nan
                rec[k + '_met_share'] = float(np.isfinite(v).mean())
            rows.append(rec)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, 'operator_targets.csv'), index=False)
    pd.set_option('display.width', 240)
    print(df.round(1).to_string())
