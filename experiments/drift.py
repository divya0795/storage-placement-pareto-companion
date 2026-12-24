"""Drift test: does last week's front stay useful this week?

Classes are fixed on week 1 (alibaba-K24); weeks 2-4 re-measure each class's request rate
and request size for the same extents. The week-1 front (non-dominated union of the archives
of benchmark seeds 1-10 of NSGA-II+S, SPEA2+S and MOEA/D+S and of the week-1 rule-family front)
is re-scored on each later week and compared with a front re-optimized on that week the same
way (the three seeded algorithms with seeds 101-110, seeded from that week's rule family, and
that week's rule-family front). Week 1 itself is re-optimized the same way as a control: its hv_ratio measures the
seed-to-seed noise of the comparison. Reported per week:
  feasible      share of week-1 placements still within the drive caps
  nondominated  share of re-scored week-1 placements not dominated by the re-optimized front
  hv_ratio      HV(re-scored week-1 front) / HV(re-optimized front), normalized by the
                re-optimized front's ideal and nadir
  eps_add       additive epsilon indicator in the normalized space: the smallest e such that
                every re-optimized member is weakly dominated by some re-scored week-1 member
                shifted by e in every objective (0 = as good as the re-optimized front)
  rate_corr     Spearman correlation of class request rates, week 1 vs week w
  knee1_*       the week-1 knee (the member an operator would have deployed) re-scored on week w
  kneew_*       the knee of week w's re-optimized front

Usage: python drift.py <results/raw> <results/summary> [workers]
"""
import json, os, sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from pymoo.indicators.hv import HV

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'model'))
sys.path.insert(0, HERE)
from run_benchmark import load_model, bounds  # noqa: E402
from algorithms import run, ALGOS  # noqa: E402
from baselines import rule_family  # noqa: E402
from baselines import nd_filter  # noqa: E402
import glob  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

def reopt(job):
    name, a, seed = job
    inst_dir = os.path.join(HERE, '..', 'data', 'instances')
    m, _ = load_model(os.path.join(inst_dir, name + '.json'), os.path.join(HERE, '..', 'model', 'params.json'))
    lo, hi = bounds(m)
    RF, RO = rule_family(m)
    r = run(a, m, seed, 20000, lo, hi, seeds=(RF, m.encode(RO)))
    return r['F']


if __name__ == '__main__':
    raw, out = sys.argv[1], sys.argv[2]
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    algos = ['NSGA-II+S', 'SPEA2+S', 'MOEA/D+S']
    OBJ = ['cost', 'latency', 'loss', 'repair']
    inst_dir = os.path.join(HERE, '..', 'data', 'instances')
    params = os.path.join(HERE, '..', 'model', 'params.json')
    base = 'alibaba-K24'
    m1, i1 = load_model(os.path.join(inst_dir, base + '.json'), params)
    Xs = [np.load(os.path.join(raw, base, f"{a.replace('/', '')}_{s:02d}.npz"))['X'] for a in algos for s in range(1, 11)]
    Xs.append(m1.encode(np.load(os.path.join(raw, base, 'rules.npz'))['O']))
    X1 = np.unique(np.vstack(Xs), axis=0)
    F1, CV1, _ = m1.evaluate(X1)
    keep = nd_filter(F1[CV1 <= 0])
    X1 = X1[CV1 <= 0][keep]
    F1 = F1[CV1 <= 0][keep]
    knee = lambda F: int(np.argmin(np.linalg.norm((F - F.min(0)) / np.maximum(F.max(0) - F.min(0), 1e-12), axis=1)))
    k1 = knee(F1)                                   # the operator's week-1 choice
    rows = []
    for w in (1, 2, 3, 4):
        name = base if w == 1 else f'{base}-week{w}'
        mw, iw = load_model(os.path.join(inst_dir, name + '.json'), params)
        lo, hi = bounds(mw)
        jobs = [(name, a, 100 + s) for a in algos for s in range(1, 11)]
        with ProcessPoolExecutor(max_workers=workers) as ex:
            Fr = list(ex.map(reopt, jobs))
        U = np.unique(np.vstack(Fr + [rule_family(mw)[0]]), axis=0)
        ref = U[nd_filter(U)]
        Fw, CVw, _ = mw.evaluate(X1)
        feas = CVw <= 0
        Ff = Fw[feas]
        dom = np.array([(np.all(ref <= f, 1) & np.any(ref < f, 1)).any() for f in Ff])
        ideal, nadir = ref.min(0), ref.max(0)
        span = np.where(nadir > ideal, nadir - ideal, 1.0)
        hv = HV(ref_point=np.full(4, 1.1))
        hv_old = hv((Ff - ideal) / span) if len(Ff) else 0.0
        hv_new = hv((ref - ideal) / span)
        rc = spearmanr(i1['acc'], iw['acc']).statistic
        A, Rn = (Ff - ideal) / span, (ref - ideal) / span
        eps = float(np.max(np.min(np.max(A[None, :, :] - Rn[:, None, :], axis=2), axis=1))) if len(Ff) else np.inf
        kn = ref[knee(ref)]
        ko = Fw[k1] if feas[k1] else np.full(4, np.nan)
        knee_cols = {f'knee1_{n}': float(ko[j]) for j, n in enumerate(OBJ)}
        knee_cols.update({f'kneew_{n}': float(kn[j]) for j, n in enumerate(OBJ)})
        rows.append(dict(week=w, week1_front=len(X1), feasible=float(feas.mean()), **knee_cols,
                         nondominated=float((~dom).mean()) if len(Ff) else 0.0,
                         hv_ratio=float(hv_old / hv_new), eps_add=eps, rate_corr=float(rc),
                         reopt_front=len(ref), total_rate_ratio=float(sum(iw['acc']) / sum(i1['acc']))))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(out, 'drift.csv'), index=False)
