"""Quality indicators and statistics over the benchmark runs.

For each instance: the reference front is the exact Pareto front where one exists
(K = 4, exhaustive enumeration), otherwise the non-dominated union of every run's archive and
final population, of every algorithm (seeded variants included), the greedy placements and
the rule-family front; with REF_CONTROLS set (see baselines.control_run_files) the
archives and final populations of the search-budget controls are added, and the front without
them is kept as reference_front_main.npy. A run is scored on its archive (every feasible non-dominated placement
it evaluated); hv_pop and igdp_pop score its final population instead. Objectives are normalized by the reference front's ideal and nadir;
hypervolume (HV) uses reference point 1.1 in every objective; IGD+ is measured against
the reference front. Statistics: Kruskal-Wallis across algorithms, then two-sided
Mann-Whitney U tests of the best algorithm (highest median HV) against each other one,
Holm-corrected, with the Vargha-Delaney A12 effect size; the same for IGD+ (lowest median
best). gap_cost and gap_loss: how far a run's cheapest and most durable members are from the
reference front's ideal, as a share of the reference range.

Usage: python analyze.py <results/raw> <results/summary>
"""
import glob, json, os, sys
import numpy as np
import pandas as pd
from scipy.stats import kruskal, mannwhitneyu
from pymoo.indicators.hv import HV

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'model'))
sys.path.insert(0, HERE)
from baselines import nd_filter, exhaustive, control_run_files, ChunkedIGDPlus as IGDPlus  # noqa: E402
from run_benchmark import load_model  # noqa: E402

from algorithms import ALGOS as BASE_ALGOS, SEEDED  # noqa: E402
ALGOS = BASE_ALGOS + SEEDED


def a12(x, y):
    """Vargha-Delaney A12: probability that a value from x exceeds one from y."""
    x, y = np.asarray(x), np.asarray(y)
    gt = (x[:, None] > y[None, :]).sum()
    eq = (x[:, None] == y[None, :]).sum()
    return (gt + 0.5 * eq) / (len(x) * len(y))


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


_W = {}


def _init(ideal, span, ref, exact, GF):
    _W.update(ideal=ideal, span=span, exact=exact, GF=GF,
              hv=HV(ref_point=np.full(4, 1.1)), igd=IGDPlus((ref - ideal) / span))


def _score(job):
    """Indicators for one run file (worker side of analyse_instance)."""
    inst_name, a, s, path = job
    ideal, span, exact, hv, igd = _W['ideal'], _W['span'], _W['exact'], _W['hv'], _W['igd']
    norm = lambda F: (F - ideal) / span
    r = np.load(path)
    F, Fp = r['F'], r['F_pop']
    row = dict(instance=inst_name, algo=a, seed=s, n_front=len(F), n_pop_front=len(Fp),
               n_evals=int(r['n_evals']), seconds=float(r['seconds']),
               hv=round(float(hv(norm(F))), 10) if len(F) else 0.0,
               igdp=float(igd(norm(F))) if len(F) else np.nan,
               hv_pop=round(float(hv(norm(Fp))), 10) if len(Fp) else 0.0,
               igdp_pop=float(igd(norm(Fp))) if len(Fp) else np.nan,
               gap_cost=float((F[:, 0].min() - ideal[0]) / span[0]) if len(F) else np.nan,
               gap_loss=float((F[:, 2].min() - ideal[2]) / span[2]) if len(F) else np.nan)
    if exact is not None:
        # share of the exact front recovered (objective vectors equal to 1e-9 relative)
        hit = np.isclose(F[:, None, :], exact[None, :, :], rtol=1e-9, atol=1e-12).all(2).any(0)
        row['exact_recovered'] = float(hit.mean())
    # does this run's front dominate each greedy placement?
    for gi, gF in enumerate(_W['GF']):
        row[f'dom_greedy_{gi}'] = bool((np.all(F <= gF, 1) & np.any(F < gF, 1)).any())
    return row


def run_files(d):
    return {a: sorted(glob.glob(os.path.join(d, f"{a.replace('/', '')}_*.npz"))) for a in ALGOS}


def load_runs(d):
    runs = {}
    for a in ALGOS:
        fs = sorted(glob.glob(os.path.join(d, f"{a.replace('/', '')}_*.npz")))
        runs[a] = []
        for f in fs:
            with np.load(f) as z:            # read eagerly and close: 1,620 files would
                runs[a].append(dict(z))      # exhaust a low open-file limit
    return runs


def analyse_instance(inst_name, raw_dir, inst_dir, params):
    d = os.path.join(raw_dir, inst_name)
    runs = load_runs(d)
    G = np.load(os.path.join(d, 'greedy.npz'))
    Rl = np.load(os.path.join(d, 'rules.npz'))
    allF = [r[k] for a in ALGOS for r in runs[a] for k in ('F', 'F_pop') if len(r[k])]
    exact = None
    if inst_name.endswith('K4'):
        model, _ = load_model(os.path.join(inst_dir, inst_name + '.json'), params)
        exact, _, n_total, n_feas = exhaustive(model)
        ref = exact
    else:
        U = np.unique(np.vstack(allF + [G['F'][G['CV'] <= 0], Rl['F']]), axis=0)
        ref = U[nd_filter(U)]
        ref_main = ref
        cF = []
        for f in control_run_files(raw_dir, inst_name):
            with np.load(f) as z:
                cF += [z[k] for k in ('F', 'F_pop') if len(z[k])]
        if cF:
            U = np.unique(np.vstack([ref] + cF), axis=0)
            ref = U[nd_filter(U)]
    ideal, nadir = ref.min(0), ref.max(0)
    span = np.where(nadir > ideal, nadir - ideal, 1.0)
    norm = lambda F: (F - ideal) / span
    hv = HV(ref_point=np.full(4, 1.1))
    igd = IGDPlus(norm(ref))
    from concurrent.futures import ProcessPoolExecutor
    files = run_files(d)
    jobs = [(inst_name, a, s, f) for a in ALGOS for s, f in enumerate(files[a], 1)]
    workers = int(os.environ.get('WORKERS', '1'))
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init,
                                 initargs=(ideal, span, ref, exact, G['F'])) as ex:
            rows = list(ex.map(_score, jobs, chunksize=4))
    else:
        _init(ideal, span, ref, exact, G['F'])
        rows = [_score(j) for j in jobs]
    df = pd.DataFrame(rows)
    hv_ref = float(hv(norm(ref)))
    greedy_hv = float(hv(norm(G['F'][G['CV'] <= 0])))
    rules_hv = float(hv(norm(Rl['F'])))
    gdom = [int((np.all(ref <= gF, 1) & np.any(ref < gF, 1)).sum()) for gF in G['F']]
    rdom = [int((np.all(Rl['F'] <= gF, 1) & np.any(Rl['F'] < gF, 1)).sum()) for gF in G['F']]
    meta = dict(instance=inst_name, ref_size=len(ref), hv_ref=hv_ref, greedy_hv=greedy_hv,
                rules_hv=rules_hv, rules_front=len(Rl['F']),
                rules_igdp=float(igd(norm(Rl['F']))),
                rules_gap_cost=float((Rl['F'][:, 0].min() - ideal[0]) / span[0]),
                rules_gap_loss=float((Rl['F'][:, 2].min() - ideal[2]) / span[2]),
                greedy_dominated_by_ref=gdom, greedy_dominated_by_rules=rdom,
                ideal=ideal.tolist(), nadir=nadir.tolist(),
                greedy_F=G['F'].tolist(), greedy_schemes=G['schemes'].tolist())
    if exact is not None:
        meta.update(exact_front=len(exact), placements_total=n_total, placements_feasible=n_feas)
    else:
        main_set = set(map(tuple, ref_main.tolist()))
        meta.update(ref_main_size=len(ref_main),
                    ref_from_controls_share=float(np.mean([tuple(r) not in main_set for r in ref.tolist()])))
        np.save(os.path.join(d, 'reference_front_main.npy'), ref_main)
    np.save(os.path.join(d, 'reference_front.npy'), ref)
    return df, meta


def stats(df):
    out = []
    for inst, g in df.groupby('instance', sort=False):
        med = g.groupby('algo')['hv'].median()
        best = med.idxmax()
        H = kruskal(*[g[g.algo == a]['hv'] for a in ALGOS])
        others = [a for a in ALGOS if a != best]
        def mw(x, y):
            if np.array_equal(np.sort(x.to_numpy()), np.sort(y.to_numpy())):
                return 1.0                       # identical samples
            return mannwhitneyu(x, y, alternative='two-sided').pvalue
        ps = [mw(g[g.algo == best]['hv'], g[g.algo == a]['hv']) for a in others]
        adj = holm(ps)
        imed = g.groupby('algo')['igdp'].median()
        ibest = imed.idxmin()
        iothers = [a for a in ALGOS if a != ibest]
        iadj = holm([mw(g[g.algo == ibest]['igdp'], g[g.algo == a]['igdp']) for a in iothers])
        for a in ALGOS:
            x = g[g.algo == a]
            rec = dict(instance=inst, algo=a, hv_median=x.hv.median(),
                       hv_q1=x.hv.quantile(0.25), hv_q3=x.hv.quantile(0.75),
                       igdp_median=x.igdp.median(), front_median=x.n_front.median(),
                       seconds_median=x.seconds.median(), best=a == best,
                       kw_H=H.statistic, kw_p=H.pvalue)
            if a != best:
                i = others.index(a)
                rec.update(p_holm=adj[i], a12_best_vs=a12(g[g.algo == best]['hv'], x.hv))
            rec.update(igd_best=a == ibest, hv_pop_median=x.hv_pop.median(), igdp_pop_median=x.igdp_pop.median(),
                       gap_cost_median=x.gap_cost.median(), gap_loss_median=x.gap_loss.median(),
                       evals_median=x.n_evals.median())
            if a != ibest:
                rec.update(p_holm_igd=iadj[iothers.index(a)], a12_igd_best_vs=a12(x.igdp, g[g.algo == ibest]['igdp']))
            if 'exact_recovered' in x:
                rec['exact_recovered_median'] = x.exact_recovered.median()
            for c in [c for c in x.columns if c.startswith('dom_greedy_')]:
                rec[c + '_share'] = float(x[c].astype(bool).mean())
            out.append(rec)
    return pd.DataFrame(out)


if __name__ == '__main__':
    raw, out = sys.argv[1], sys.argv[2]
    inst_dir = os.path.join(HERE, '..', 'data', 'instances')
    params = os.path.join(HERE, '..', 'model', 'params.json')
    os.makedirs(out, exist_ok=True)
    names = [n for n in ['alibaba-K4', 'tencent-K4', 'alibaba-K24', 'tencent-K24', 'alibaba-K96', 'tencent-K96']
             if os.path.isdir(os.path.join(raw, n))]
    dfs, metas = [], []
    for n in names:
        df, meta = analyse_instance(n, raw, inst_dir, params)
        dfs.append(df); metas.append(meta)
        print(n, 'reference front', meta['ref_size'], flush=True)
    df = pd.concat(dfs)
    df.to_csv(os.path.join(out, 'runs.csv'), index=False)
    S = stats(df)
    S.to_csv(os.path.join(out, 'stats.csv'), index=False)
    with open(os.path.join(out, 'instances_meta.json'), 'w') as f:
        json.dump(metas, f, indent=1)
    pd.set_option('display.width', 200)
    print(S[['instance', 'algo', 'hv_median', 'hv_q1', 'hv_q3', 'igdp_median', 'front_median',
             'seconds_median', 'p_holm', 'a12_best_vs']].round(4).to_string())
