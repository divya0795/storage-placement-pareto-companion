"""Robustness check without the latency objective (RQ3, review round 2, N1).

Latency is a lower bound that does not rank placements (RQ5), so this script asks which
results survive if it is dropped. For each instance it projects the reference front, the
rule-family front and every run's archive onto (cost, loss, repair), keeps the non-dominated
points, and reports:
  three_objective.csv       per instance: 4-D reference size, 3-D front size, share of 4-D
                            members that stay non-dominated in 3-D, the 3-D knee (cost, loss,
                            repair, whether it is a rule placement), and the rule family's HV
                            as a share of the 3-D reference HV
  three_objective_algos.csv per instance and algorithm: median archive HV as a share of the
                            3-D reference HV (normalised by the 3-D front's ideal and nadir,
                            reference point 1.1, as in the main comparison)

A point non-dominated in 3-D is also non-dominated in 4-D (up to latency ties), so the 3-D
front is the 3-D filter of the 4-D reference front.

Usage: python three_objective.py <results/raw> <results/summary>
"""
import glob, os, sys
import numpy as np
import pandas as pd
from pymoo.indicators.hv import HV

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'model'))
sys.path.insert(0, HERE)
from baselines import nd_filter  # noqa: E402
from algorithms import ALGOS, SEEDED  # noqa: E402
from baselines import control_run_files  # noqa: E402

KEEP = [0, 2, 3]          # cost, log10 loss, repair
INSTANCES = ['alibaba-K4', 'tencent-K4', 'alibaba-K24', 'tencent-K24', 'alibaba-K96', 'tencent-K96']


def nd3(F):
    F = np.unique(F[:, KEEP], axis=0)
    return F[nd_filter(F)]


def hv_share(F, lo, span, ref_hv):
    if len(F) == 0:
        return 0.0
    return float(HV(ref_point=np.full(3, 1.1))((F - lo) / span) / ref_hv)


if __name__ == '__main__':
    raw, out = sys.argv[1], sys.argv[2]
    rows, arows = [], []
    for name in INSTANCES:
        f = pd.read_csv(os.path.join(out, f'front_{name}.csv'))
        F4 = f.iloc[:, :4].values
        keep = nd_filter(F4[:, KEEP])
        F3, rule3 = F4[keep][:, KEEP], f.from_rules.values[keep].astype(bool)
        gg3 = f.bytes_g_gt1.values[keep]
        F3u, inv = np.unique(F3, axis=0, return_inverse=True)
        inv = inv.ravel()
        # a 3-D point counts as a rule placement if any 4-D member projecting onto it is one,
        # and as having g > 1 bytes if all of them do
        rule3u = np.zeros(len(F3u), bool); np.logical_or.at(rule3u, inv, rule3)
        g3u = np.ones(len(F3u), bool); np.logical_and.at(g3u, inv, gg3 > 1e-12)
        rule3 = rule3u
        lo, hi = F3u.min(0), F3u.max(0)
        span = np.where(hi > lo, hi - lo, 1.0)
        ref_hv = HV(ref_point=np.full(3, 1.1))((F3u - lo) / span)
        k = int(np.argmin(np.linalg.norm((F3u - lo) / span, axis=1)))
        RF = nd3(np.load(os.path.join(raw, name, 'rules.npz'))['F'])
        rows.append(dict(instance=name, front_4d=len(F4), front_3d=len(F3u),
                         share_4d_kept=float(len(keep) / len(F4)),
                         rules_share_3d=float(rule3.mean()), g_gt1_members_3d=float(g3u.mean()),
                         knee3_cost=F3u[k, 0], knee3_loss=F3u[k, 1], knee3_repair=F3u[k, 2],
                         knee3_is_rule=bool(rule3[k]), rules_hv3=hv_share(RF, lo, span, ref_hv)))
        for a in ALGOS + SEEDED:
            hs = [hv_share(nd3(np.load(p)['F']), lo, span, ref_hv)
                  for p in sorted(glob.glob(os.path.join(raw, name, f"{a.replace('/', '')}_[0-9]*.npz")))]
            arows.append(dict(instance=name, algo=a, runs=len(hs), hv3_median=float(np.median(hs))))
        groups = {}
        for p in control_run_files(raw, name):          # REF_CONTROLS set: score the controls too
            kind = os.path.basename(os.path.dirname(p)).rsplit('-', 1)[1]
            algo = os.path.basename(p).rsplit('_', 1)[0].replace('MOEAD', 'MOEA/D')
            groups.setdefault(f'{algo}, {kind}', []).append(p)
        for label, ps in sorted(groups.items()):
            hs = [hv_share(nd3(np.load(p)['F']), lo, span, ref_hv) for p in ps]
            arows.append(dict(instance=name, algo=label, runs=len(hs), hv3_median=float(np.median(hs))))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(out, 'three_objective.csv'), index=False)
    A = pd.DataFrame(arows)
    A.to_csv(os.path.join(out, 'three_objective_algos.csv'), index=False)
    print(A.pivot(index='algo', columns='instance', values='hv3_median').mul(100).round(1).to_string())
