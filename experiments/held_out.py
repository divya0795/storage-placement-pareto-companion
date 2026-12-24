"""Out-of-sample re-scoring of the greedy comparison (Table 'greedy', alibaba-K24).

Classes, the reference front and the greedy placements are all built on week 1. Weeks 2-4
re-measure each class's request rate and size for the same extents
(data/instances/alibaba-K24-week{2,3,4}.json). For each greedy placement this script takes the
cheapest week-1 reference-front member that dominates it and the cheapest dominating
rule-family placement (as front_anatomy.py does), re-scores all three on each later week, and
reports the held-out cost saving and whether the dominance survives. It also re-scores the
whole week-1 rule-family front and the whole week-1 reference front and reports, per week, the
cheapest feasible member of each. Only alibaba-K24 has later weeks.

Usage: python held_out.py <results/raw> <results/summary>
"""
import os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'model'))
sys.path.insert(0, HERE)
from run_benchmark import load_model  # noqa: E402
from front_anatomy import reference  # noqa: E402

BASE = 'alibaba-K24'


def dominates(a, b):
    return bool(np.all(a <= b) and np.any(a < b))


if __name__ == '__main__':
    raw, out = sys.argv[1], sys.argv[2]
    inst_dir = os.path.join(HERE, '..', 'data', 'instances')
    params = os.path.join(HERE, '..', 'model', 'params.json')
    m1, F, O = reference(BASE, raw, inst_dir, params)
    G = np.load(os.path.join(raw, BASE, 'greedy.npz'))
    R = np.load(os.path.join(raw, BASE, 'rules.npz'))
    RF, RO = R['F'], R['O']
    picks = []
    for gi, s in enumerate(G['schemes']):
        gF = G['F'][gi]
        dom = np.all(F <= gF, 1) & np.any(F < gF, 1)
        j = np.where(dom)[0][np.argmin(F[dom, 0])] if dom.any() else None
        rdom = np.all(RF <= gF, 1) & np.any(RF < gF, 1)
        r = np.where(rdom)[0][np.argmin(RF[rdom, 0])] if rdom.any() else None
        picks.append((str(s), G['O'][gi], None if j is None else O[j], None if r is None else RO[r]))
    rows, frows = [], []
    for w in (1, 2, 3, 4):
        name = BASE if w == 1 else f'{BASE}-week{w}'
        mw, _ = load_model(os.path.join(inst_dir, name + '.json'), params)
        score = lambda o: mw.evaluate_options(np.asarray(o)[None])
        for s, gO, fO, rO in picks:
            gF, gCV, _ = score(gO)
            rec = dict(week=w, scheme=s, greedy_cost=gF[0, 0], greedy_feasible=bool(gCV[0] <= 0),
                       greedy_log10_loss=gF[0, 2])
            for tag, o in (('front', fO), ('rules', rO)):
                if o is None:
                    continue
                f, cv, _ = score(o)
                rec.update({f'{tag}_cost': f[0, 0], f'{tag}_feasible': bool(cv[0] <= 0),
                            f'{tag}_saving_pct': 100 * (1 - f[0, 0] / gF[0, 0]),
                            f'{tag}_dominates': dominates(f[0], gF[0]),
                            f'{tag}_cheaper_and_no_less_durable': bool(f[0, 0] < gF[0, 0] and f[0, 2] <= gF[0, 2])})
            rows.append(rec)
        for tag, OO in (('reference', O), ('rules', RO)):
            f, cv, _ = mw.evaluate_options(np.asarray(OO))
            ok = cv <= 0
            frows.append(dict(week=w, front=tag, members=len(OO), feasible_share=float(ok.mean()),
                              min_cost=float(f[ok, 0].min()) if ok.any() else np.nan))
    df = pd.DataFrame(rows); fr = pd.DataFrame(frows)
    df.to_csv(os.path.join(out, 'held_out.csv'), index=False)
    fr.to_csv(os.path.join(out, 'held_out_fronts.csv'), index=False)
    pd.set_option('display.width', 220)
    print(df.round(3).to_string()); print(fr.round(3).to_string())
