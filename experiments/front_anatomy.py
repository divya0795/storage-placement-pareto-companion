"""Anatomy of the reference fronts (RQ3).

For each instance the reference front is rebuilt with its placements: the exact front for
K = 4 (exhaustive enumeration), otherwise the non-dominated feasible union of every
benchmark run (archives and final populations, seeded variants included), the greedy
placements and the rule-family front, plus the search-budget controls when REF_CONTROLS is set
(as in analyze.py). Reported:
  anatomy.csv   per instance and per front member type (all members averaged, and the
                members minimizing each objective, and the knee = member nearest the ideal
                point after ideal/nadir normalization): byte-weighted share of data on each
                tier, each scheme, and each g; plus each greedy placement's shares
  greedy.csv    per instance and greedy scheme: objectives, and the cheapest reference-front
                member that dominates it (if any) with its savings per objective
                and the cheapest member of the rule-family front that dominates it
  front_<inst>.csv  objective vectors of the reference front plus the share of bytes with g > 1
                and whether the member is also a rule-family placement, for plotting
  front_vs_rules.csv  per instance: share of reference-front members that a rule produces,
                and how the others differ (more than one scheme per tier; g > 1)

With a third argument '3obj' the same tables are built on the (cost, loss, repair) front:
the reference front is filtered to its members non-dominated in those three objectives (one
member per 3-D point), the knee is taken in those three, and every file gets the suffix _3obj.
Latency is still reported for each member, as a diagnostic.

Usage: python front_anatomy.py <results/raw> <results/summary> [3obj]
"""
import glob, json, os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'model'))
sys.path.insert(0, HERE)
from run_benchmark import load_model  # noqa: E402
from baselines import nd_filter, exhaustive, control_run_files  # noqa: E402
from algorithms import ALGOS, SEEDED  # noqa: E402
from options import TIERS, SCHEMES  # noqa: E402

OBJ = ['cost_usd_month', 'latency_ms', 'log10_loss', 'repair_tb_year']


def shares(model, O):
    """Byte-weighted shares (tier, scheme, g) for one placement O (K,)."""
    B = model.bytes / model.bytes.sum()
    out = {}
    for t, name in enumerate(TIERS):
        out[f'tier_{name}'] = float(B[model.o_tier[O] == t].sum())
    sch = np.array([model.opts[o].scheme for o in O])
    for s in SCHEMES:
        out[f'scheme_{s[0]}'] = float(B[sch == s[0]].sum())
    g = np.array([model.opts[o].g for o in O])
    for gg in (1, 2, 3, 4):
        out[f'g{gg}'] = float(B[g == gg].sum())
    return out


def shares_all(model, O):
    """Vectorized shares() for placements O (N, K): dict of (N,) arrays, same keys."""
    O = np.asarray(O)
    B = model.bytes / model.bytes.sum()
    names = [s[0] for s in SCHEMES]
    sch = np.array([names.index(o.scheme) for o in model.opts])[O]
    g = np.array([o.g for o in model.opts])[O]
    tier = model.o_tier[O]
    out = {}
    for t, name in enumerate(TIERS):
        out[f'tier_{name}'] = ((tier == t) * B).sum(1)
    for i, sname in enumerate(names):
        out[f'scheme_{sname}'] = ((sch == i) * B).sum(1)
    for gg in (1, 2, 3, 4):
        out[f'g{gg}'] = ((g == gg) * B).sum(1)
    return out


def matches_any(F, R, block=2000):
    """Row i of F equals some row of R (rtol 1e-9), in blocks to bound memory."""
    hit = np.zeros(len(F), bool)
    for i in range(0, len(F), block):
        hit[i:i + block] = np.isclose(F[i:i + block, None, :], R[None, :, :], rtol=1e-9, atol=1e-12).all(2).any(1)
    return hit


def reference(name, raw, inst_dir, params, batch_rows=100_000):
    """Reference front with its placements. Candidates (every run's X and X_pop, the rule-family
    and feasible greedy placements) are re-evaluated in batches and merged into a running
    non-dominated set, so memory stays bounded when the control runs are included. Among
    candidates with equal objective vectors the lexicographically smallest genome is kept, the
    same choice as evaluating the whole union at once."""
    model, _ = load_model(os.path.join(inst_dir, name + '.json'), params)
    if name.endswith('K4'):
        F, O, _, _ = exhaustive(model)
        return model, F, O
    files = sorted(f for a in ALGOS + SEEDED
                   for f in glob.glob(os.path.join(raw, name, f"{a.replace('/', '')}_*.npz")))
    files += control_run_files(raw, name)
    G = np.load(os.path.join(raw, name, 'greedy.npz'))
    extra = [model.encode(np.load(os.path.join(raw, name, 'rules.npz'))['O']),
             model.encode(G['O'][G['CV'] <= 0])]
    keepF = np.empty((0, 4)); keepX = None

    def merge(X):
        nonlocal keepF, keepX
        X = np.unique(X, axis=0)
        F, CV, _ = model.evaluate(X)
        X, F = X[CV <= 0], F[CV <= 0]
        if keepX is not None:
            X, F = np.vstack([keepX, X]), np.vstack([keepF, F])
        order = np.lexsort(tuple(X.T[::-1]) + tuple(F.T[::-1]))    # by F, then by genome
        X, F = X[order], F[order]
        first = np.ones(len(F), bool)
        first[1:] = np.any(F[1:] != F[:-1], axis=1)
        X, F = X[first], F[first]
        k = nd_filter(F)
        keepX, keepF = X[k], F[k]

    buf, rows = [], 0
    for X in extra + [np.load(f)[k] for f in files for k in ('X', 'X_pop')]:
        if len(X):
            buf.append(X); rows += len(X)
        if rows >= batch_rows:
            merge(np.vstack(buf)); buf, rows = [], 0
    if buf:
        merge(np.vstack(buf))
    order = np.lexsort(tuple(keepF.T[::-1]))                          # same row order as np.unique(F)
    return model, keepF[order], model.decode(keepX[order])


def do_instance(args):
    name, raw, out, inst_dir, params, three = args
    KEEP = [0, 2, 3] if three else [0, 1, 2, 3]
    sfx = '_3obj' if three else ''
    rows, grows = [], []
    model, F, O = reference(name, raw, inst_dir, params)
    if three:
        k = nd_filter(F[:, KEEP])
        F, O = F[k], O[k]
        _, idx = np.unique(F[:, KEEP], axis=0, return_index=True)
        F, O = F[idx], O[idx]
    ideal, nadir = F.min(0), F.max(0)
    span = np.where(nadir > ideal, nadir - ideal, 1.0)
    Nf = ((F - ideal) / span)[:, KEEP]
    SA = shares_all(model, O)
    picks = {'mean_over_front': None, 'knee': int(np.argmin(np.linalg.norm(Nf, axis=1)))}
    for j, o in enumerate(OBJ):
        picks[f'min_{o}'] = int(np.argmin(F[:, j]))
    for label, i in picks.items():
        if i is None:
            S = {k: float(v.mean()) for k, v in SA.items()}
            Fi = dict(zip(OBJ, F.mean(0)))
        else:
            S = shares(model, O[i]); Fi = dict(zip(OBJ, F[i]))
        rows.append(dict(instance=name, member=label, front_size=len(F), **Fi, **S))
    G = np.load(os.path.join(raw, name, 'greedy.npz'))
    RF = np.load(os.path.join(raw, name, 'rules.npz'))['F']
    for gi, s in enumerate(G['schemes']):
        gF, gO = G['F'][gi], G['O'][gi]
        rows.append(dict(instance=name, member=f'greedy_{s}', front_size=len(F),
                         **dict(zip(OBJ, gF)), **shares(model, gO)))
        dom = np.all(F <= gF, 1) & np.any(F < gF, 1)
        rec = dict(instance=name, scheme=str(s), **{f'greedy_{o}': v for o, v in zip(OBJ, gF)},
                   dominated=bool(dom.any()), n_dominating=int(dom.sum()))
        if dom.any():
            j = np.where(dom)[0][np.argmin(F[dom, 0])]
            rec.update({f'dom_{o}': v for o, v in zip(OBJ, F[j])})
            rec.update(dict(cost_saving_pct=100 * (1 - F[j, 0] / gF[0]),
                            repair_saving_pct=100 * (1 - F[j, 3] / gF[3]) if gF[3] > 0 else 0.0,
                            loss_orders=float(gF[2] - F[j, 2]),
                            latency_saving_pct=100 * (1 - F[j, 1] / gF[1])))
        rdom = np.all(RF <= gF, 1) & np.any(RF < gF, 1)
        rec['rules_dominated'] = bool(rdom.any())
        if rdom.any():
            j = np.where(rdom)[0][np.argmin(RF[rdom, 0])]
            rec['rules_cost_saving_pct'] = 100 * (1 - RF[j, 0] / gF[0])
        grows.append(rec)
    g_gt1 = SA['g2'] + SA['g3'] + SA['g4']
    from_rule = matches_any(F, RF)
    tier = model.o_tier[O]
    red = O % 12
    mixed = np.zeros(len(O), bool)
    for t in range(3):
        m = tier == t
        hi = np.where(m, red, -1).max(1)
        lo = np.where(m, red, 99).min(1)
        mixed |= m.any(1) & (hi > lo)
    vs_row = (dict(instance=name, front=len(F), from_rules=float(from_rule.mean()),
                        other_mixed_scheme=float(mixed[~from_rule].mean()) if (~from_rule).any() else np.nan,
                        other_g_gt1=float((g_gt1[~from_rule] > 1e-12).mean()) if (~from_rule).any() else np.nan,
                        other_mixed_or_g_gt1=float((mixed | (g_gt1 > 1e-12))[~from_rule].mean())
                        if (~from_rule).any() else np.nan))
    pd.DataFrame(np.column_stack([F, g_gt1, from_rule]), columns=OBJ + ['bytes_g_gt1', 'from_rules']).to_csv(
        os.path.join(out, f'front_{name}{sfx}.csv'), index=False)
    print(name, 'front', len(F), flush=True)
    return rows, grows, vs_row


if __name__ == '__main__':
    raw, out = sys.argv[1], sys.argv[2]
    three = len(sys.argv) > 3 and sys.argv[3] == '3obj'
    KEEP = [0, 2, 3] if three else [0, 1, 2, 3]
    sfx = '_3obj' if three else ''
    inst_dir = os.path.join(HERE, '..', 'data', 'instances')
    params = os.path.join(HERE, '..', 'model', 'params.json')
    names = [n for n in ['alibaba-K4', 'tencent-K4', 'alibaba-K24', 'tencent-K24', 'alibaba-K96', 'tencent-K96']
             if os.path.isdir(os.path.join(raw, n))]
    from concurrent.futures import ProcessPoolExecutor
    workers = int(os.environ.get('WORKERS', '6'))
    rows, grows, vs_rows = [], [], []
    jobs = [(n, raw, out, inst_dir, params, three) for n in names]
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as ex:
        for r, g, v in ex.map(do_instance, jobs):
            rows += r; grows += g; vs_rows.append(v)
    pd.DataFrame(rows).to_csv(os.path.join(out, f'anatomy{sfx}.csv'), index=False)
    pd.DataFrame(grows).to_csv(os.path.join(out, f'greedy{sfx}.csv'), index=False)
    pd.DataFrame(vs_rows).to_csv(os.path.join(out, f'front_vs_rules{sfx}.csv'), index=False)
    pd.set_option('display.width', 250)
    print(pd.DataFrame(grows).round(3).to_string())
