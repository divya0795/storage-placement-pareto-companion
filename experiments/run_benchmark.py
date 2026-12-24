"""Run every algorithm on one instance over many seeds.

Usage: python run_benchmark.py <instance.json> <out_dir> [--seeds 30] [--evals 20000]
       [--workers 10] [--params ../model/params.json]
Seeds run from 1 to --seeds. Writes <out_dir>/<algo>_<seed>.npz (archive F, X; final
population F_pop, X_pop; n_evals; seconds), norm.npz (normalization bounds from 2,000 seeded
random repaired placements, shared by every run of MOEA/D and WS-GA), greedy.npz (four
fixed-scheme greedy placements) and rules.npz (the rule-family front, which also seeds the
'+S' algorithms).
"""
import argparse, json, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'model'))
sys.path.insert(0, HERE)
from options import load_params, SCHEMES  # noqa: E402
from evaluate import Model  # noqa: E402


def load_model(inst_path, params_path):
    with open(inst_path) as f:
        inst = json.load(f)
    return Model(inst, load_params(params_path)), inst


def bounds(model, seed=0, n=2000):
    rng = np.random.default_rng(seed)
    K = model.K
    X = np.hstack([rng.integers(0, 3, (n, K)), rng.integers(0, 12, (n, K))])
    F, CV, _ = model.evaluate(model.repair(X))
    F = F[CV <= 0]
    return F.min(0), F.max(0)


def job(args):
    algo, seed, inst_path, params_path, n_eval, out_dir, lo, hi = args
    from algorithms import run
    out = os.path.join(out_dir, f"{algo.replace('/', '')}_{seed:02d}.npz")
    if os.path.exists(out):
        return out
    model, _ = load_model(inst_path, params_path)
    seeds = None
    if algo.endswith('+S'):
        R = np.load(os.path.join(out_dir, 'rules.npz'))
        seeds = (R['F'], model.encode(R['O']))
    elif algo.endswith('+X'):
        R = np.load(os.path.join(out_dir, 'extremes.npz'))
        seeds = (R['F'], model.encode(R['O']))
    r = run(algo, model, seed, n_eval, lo, hi, seeds=seeds)
    np.savez_compressed(out, **r)
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('instance'); ap.add_argument('out_dir')
    ap.add_argument('--seeds', type=int, default=30)
    ap.add_argument('--evals', type=int, default=20000)
    ap.add_argument('--workers', type=int, default=10)
    ap.add_argument('--algos', default='NSGA-II,MOEA/D,SPEA2,MOPSO,WS-GA,NSGA-II+S,SPEA2+S,MOEA/D+S,LS+S')
    ap.add_argument('--params', default=os.path.join(HERE, '..', 'model', 'params.json'))
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    model, inst = load_model(a.instance, a.params)
    lo, hi = bounds(model)
    np.savez(os.path.join(a.out_dir, 'norm.npz'), lo=lo, hi=hi)
    from baselines import greedy, rule_family, extremes
    if any(al.endswith('+S') for al in a.algos.split(',')) or not os.path.exists(os.path.join(a.out_dir, 'rules.npz')):
        RF, RO = rule_family(model)
        np.savez(os.path.join(a.out_dir, 'rules.npz'), F=RF, O=RO)
    XF, XO = extremes(model)
    np.savez(os.path.join(a.out_dir, 'extremes.npz'), F=XF, O=XO)
    G = [greedy(model, s[0]) for s in SCHEMES]
    np.savez(os.path.join(a.out_dir, 'greedy.npz'), F=np.array([g[0] for g in G]),
             O=np.array([g[1] for g in G]), CV=np.array([g[2] for g in G]),
             schemes=np.array([s[0] for s in SCHEMES]))
    jobs = [(al, s, a.instance, a.params, a.evals, a.out_dir, lo, hi)
            for s in range(1, a.seeds + 1) for al in a.algos.split(',')]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for i, r in enumerate(ex.map(job, jobs)):
            if (i + 1) % 25 == 0:
                print(f'{i + 1}/{len(jobs)}', flush=True)
    print('done', a.instance, len(jobs), 'runs')
