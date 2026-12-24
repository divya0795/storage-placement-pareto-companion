"""Ablation of the decision dimensions on the enumerable K = 4 instances.

Every placement of 36^4 is evaluated once; the feasible ones (durability floor and flash cap,
no repair) are kept with their options. Each variant restricts the option menu (for example
g = 1 only, or one redundancy scheme for all data) and takes the exact Pareto front of the
placements that use only allowed options. Its hypervolume is reported as a share of the full
exact front's, both normalised by the full front's ideal and nadir points with reference point
1.1, as in the benchmark (analyze.py). A share below 100% is what removing that freedom costs.

Usage: python ablation.py <results/summary>
"""
import json, os, sys
import numpy as np
import pandas as pd
from pymoo.indicators.hv import HV

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'model'))
sys.path.insert(0, HERE)
from run_benchmark import load_model  # noqa: E402
from baselines import nd_filter  # noqa: E402
from options import TIERS  # noqa: E402

VARIANTS = {
    'full menu': lambda o: True,
    'g = 1 only (no rack spread)': lambda o: o.g == 1,
    '3-rep only': lambda o: o.scheme == '3-rep',
    'RS(6,3) only': lambda o: o.scheme == 'RS(6,3)',
    'RS(10,4) only': lambda o: o.scheme == 'RS(10,4)',
    'LRC(12,2,2) only': lambda o: o.scheme == 'LRC(12,2,2)',
    'no flash': lambda o: o.tier != 'flash',
    'no cold tier': lambda o: o.tier != 'cold',
    'HDD only': lambda o: o.tier == 'hdd',
}


def feasible_placements(model, chunk=200000):
    K, n_opt = model.K, len(model.opts)
    total = n_opt ** K
    Fs, Os = [], []
    for s in range(0, total, chunk):
        idx = np.arange(s, min(total, s + chunk))
        O = np.stack([(idx // n_opt ** j) % n_opt for j in range(K)], 1)
        F, CV, _ = model.evaluate_options(O)
        ok = CV <= 0
        Fs.append(F[ok]); Os.append(O[ok])
    return np.vstack(Fs), np.vstack(Os)


if __name__ == '__main__':
    out = sys.argv[1]
    params = os.path.join(HERE, '..', 'model', 'params.json')
    rows = []
    for inst in ('alibaba-K4', 'tencent-K4'):
        model, _ = load_model(os.path.join(HERE, '..', 'data', 'instances', inst + '.json'), params)
        F, O = feasible_placements(model)
        full = F[nd_filter(F)]
        ideal, nadir = full.min(0), full.max(0)
        span = np.where(nadir > ideal, nadir - ideal, 1.0)
        hv = HV(ref_point=np.full(4, 1.1))
        hv_full = float(hv((full - ideal) / span))
        for name, allow in VARIANTS.items():
            ok_opt = np.array([bool(allow(o)) for o in model.opts])
            sel = ok_opt[O].all(1)
            if not sel.any():
                rows.append(dict(instance=inst, variant=name, feasible=0, front=0, hv_pct=0.0))
                continue
            Fv = F[sel]
            fr = Fv[nd_filter(Fv)]
            h = float(hv(np.clip((fr - ideal) / span, None, 1.1)))
            rows.append(dict(instance=inst, variant=name, feasible=int(sel.sum()), front=len(fr),
                             hv_pct=100 * h / hv_full, min_cost=float(fr[:, 0].min()),
                             min_latency=float(fr[:, 1].min()), min_loss=float(fr[:, 2].min()),
                             min_repair=float(fr[:, 3].min())))
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(out, 'ablation.csv'), index=False)
