"""Why the deployed knee costs more on later weeks (RQ4 drift, mechanism).

Rebuilds the week-1 front and its knee exactly as drift.py does (archives of benchmark
seeds 1-10 of NSGA-II+S, SPEA2+S and MOEA/D+S plus the week-1 rule family, alibaba-K24), then
re-scores that one placement on each week and reports the share of the week's requests that
land on its flash classes and the drives it needs per tier.

Writes drift_knee.csv: week, knee cost, flash request share, flash / HDD / cold drive counts.

Usage: python drift_knee.py <results/raw> <results/summary>
"""
import os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'model'))
sys.path.insert(0, HERE)
from run_benchmark import load_model  # noqa: E402
from baselines import nd_filter  # noqa: E402

if __name__ == '__main__':
    raw, out = sys.argv[1], sys.argv[2]
    algos = ['NSGA-II+S', 'SPEA2+S', 'MOEA/D+S']
    inst_dir = os.path.join(HERE, '..', 'data', 'instances')
    params = os.path.join(HERE, '..', 'model', 'params.json')
    base = 'alibaba-K24'
    m1, _ = load_model(os.path.join(inst_dir, base + '.json'), params)
    Xs = [np.load(os.path.join(raw, base, f"{a.replace('/', '')}_{s:02d}.npz"))['X'] for a in algos for s in range(1, 11)]
    Xs.append(m1.encode(np.load(os.path.join(raw, base, 'rules.npz'))['O']))
    X1 = np.unique(np.vstack(Xs), axis=0)
    F1, CV1, _ = m1.evaluate(X1)
    keep = nd_filter(F1[CV1 <= 0])
    X1, F1 = X1[CV1 <= 0][keep], F1[CV1 <= 0][keep]
    k1 = int(np.argmin(np.linalg.norm((F1 - F1.min(0)) / np.maximum(F1.max(0) - F1.min(0), 1e-12), axis=1)))
    x = X1[k1:k1 + 1]
    flash = m1.o_tier[m1.decode(x)[0]] == 0                  # the knee's flash classes (fixed)
    rows = []
    for w in (1, 2, 3, 4):
        name = base if w == 1 else f'{base}-week{w}'
        mw, iw = load_model(os.path.join(inst_dir, name + '.json'), params)
        F, CV, N = mw.evaluate(x)
        acc = np.asarray(iw['acc'], float)
        rows.append(dict(week=w, knee_cost=float(F[0, 0]), flash_request_share=float(acc[flash].sum() / acc.sum()),
                         drives_flash=int(N[0, 0]), drives_hdd=int(N[0, 1]), drives_cold=int(N[0, 2])))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(out, 'drift_knee.csv'), index=False)
