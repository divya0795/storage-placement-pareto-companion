"""One-at-a-time sensitivity of the front's composition to the stated assumptions.

For each variant of params.json (or of the flash cap), each algorithm in `algos` runs 10
seeds on alibaba-K24 and tencent-K24; the union of the runs' archives and the rule-family
front (baselines.rule_family, recomputed under the variant) is reduced to its non-dominated
set. Reported per variant: front size; the
byte-weighted share of data on each tier, scheme and g, averaged over front members; the
same shares at the knee (the member nearest the ideal point after normalization); and the
extreme value of each objective along the front.

Usage: python sensitivity.py <results/summary> [algos, comma-separated] [workers]
Default algos: NSGA-II+S,SPEA2+S,MOEA/D+S.
"""
import copy, json, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'model'))
sys.path.insert(0, HERE)
from options import load_params, TIERS, SCHEMES  # noqa: E402

VARIANTS = {
    'base': {},
    'burst=0': {'rack_bursts_per_year': 0.0},
    'burst=0.001': {'rack_bursts_per_year': 0.001},
    'burst=0.05': {'rack_bursts_per_year': 0.05},
    'writes=0': {'write_fraction': 0.0},
    'writes=0.75': {'write_fraction': 0.75},
    'flash price x0.5': {('tiers', 'flash', 'usd_per_tb'): 30},
    'flash price x2': {('tiers', 'flash', 'usd_per_tb'): 120},
    'HDD price x0.5': {('tiers', 'hdd', 'usd_per_tb'): 7.5},
    'HDD price x1.5': {('tiers', 'hdd', 'usd_per_tb'): 22.5},
    'cold price x0.5': {('tiers', 'cold', 'usd_per_tb'): 6.5},
    'cold price x1.5': {('tiers', 'cold', 'usd_per_tb'): 19.5},
    'flash cap 5%': {'flash_frac': 0.05},
    'flash cap 20%': {'flash_frac': 0.20},
    'rho_max 0.5': {'rho_max': 0.5},
    'rho_max 0.85': {'rho_max': 0.85},
    'SSD AFR x4': {('tiers', 'flash', 'afr'): 0.0108},
    'cold AFR 0.62%': {('tiers', 'cold', 'afr'): 0.0062},
    'repair bw x0.25': {'repair_bw_cross_gb_s': 0.25, 'repair_bw_intra_gb_s': 1.0},
    'repair bw x4': {'repair_bw_cross_gb_s': 4.0, 'repair_bw_intra_gb_s': 16.0},
    'floor=1e-11': {'durability_floor': 1e-11},
    'floor=1e-9': {'durability_floor': 1e-9},
    'floor=1e-5': {'durability_floor': 1e-5},
    'outages 10/yr, 4 h': {'rack_outages_per_year': 10.0, 'rack_outage_mean_hours': 4.0},
    'density x0.1': {'acc_scale': 0.1},
    'density x0.01': {'acc_scale': 0.01},
    'sealed-extent writes': {'write_model': 'sealed'},
}
INSTANCES = ['alibaba-K24', 'tencent-K24']


def variant_params(changes):
    P = copy.deepcopy(load_params())
    for k, v in changes.items():
        if k in ('flash_frac', 'acc_scale'):
            continue
        if isinstance(k, tuple):
            d = P
            for kk in k[:-1]:
                d = d[kk]
            d[k[-1]] = v
        else:
            P[k] = v
    return P


def variant_model(inst_name, name):
    from evaluate import Model
    inst = json.load(open(os.path.join(HERE, '..', 'data', 'instances', inst_name + '.json')))
    ch = VARIANTS[name]
    if 'flash_frac' in ch:
        # same rule as data_prep/make_instances.py: flash holds <= frac of logical bytes
        inst = dict(inst, max_drives=[int(np.ceil(ch['flash_frac'] * sum(inst['bytes_tb']) / (0.85 * 7.68)))]
                    + list(inst['max_drives'][1:]))
    if 'acc_scale' in ch:
        # capacity-bound regimes (object or archive storage): every class's request rate
        # scaled, bytes unchanged
        inst = dict(inst, acc=[a * ch['acc_scale'] for a in inst['acc']])
    return Model(inst, variant_params(ch))


def one(args):
    inst_name, name, algo, seed = args
    from algorithms import run
    from run_benchmark import bounds
    from baselines import rule_family
    model = variant_model(inst_name, name)
    lo, hi = bounds(model)
    seeds = None
    if algo.endswith('+S'):
        RF, RO = rule_family(model)
        seeds = (RF, model.encode(RO))
    r = run(algo, model, seed, 20000, lo, hi, seeds=seeds)
    return inst_name, name, r['F'], r['X']


def composition(model, O):
    b = model.bytes / model.bytes.sum()
    tier = model.o_tier[O]
    sch = np.array([[model.opts[o].scheme for o in row] for row in O])
    g = np.array([[model.opts[o].g for o in row] for row in O])
    out = {}
    for t, tn in enumerate(TIERS):
        out[f'tier:{tn}'] = ((tier == t) * b).sum(1)
    for s in [x[0] for x in SCHEMES]:
        out[f'scheme:{s}'] = ((sch == s) * b).sum(1)
    for gg in (1, 2, 3, 4):
        out[f'g={gg}'] = ((g == gg) * b).sum(1)
    return out


if __name__ == '__main__':
    out = sys.argv[1]
    algos = (sys.argv[2] if len(sys.argv) > 2 else 'NSGA-II+S,SPEA2+S,MOEA/D+S').split(',')
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    from baselines import nd_filter, rule_family
    jobs = [(i, n, a, s) for i in INSTANCES for n in VARIANTS for a in algos for s in range(1, 11)]
    res = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for inst_name, name, F, X in ex.map(one, jobs, chunksize=4):
            res.setdefault((inst_name, name), []).append(X)
    rows = []
    for inst_name in INSTANCES:
        for name in VARIANTS:
            model = variant_model(inst_name, name)
            RF, RO = rule_family(model)
            X = np.unique(np.vstack([x for x in res[(inst_name, name)] if len(x)] + [model.encode(RO)]), axis=0)
            F, CV, _ = model.evaluate(X)
            X, F = X[CV <= 0], F[CV <= 0]
            k = nd_filter(F)
            X, F = X[k], F[k]
            O = model.decode(X)
            comp = composition(model, O)
            Fn = (F - F.min(0)) / np.maximum(F.max(0) - F.min(0), 1e-12)
            knee = int(np.argmin(np.linalg.norm(Fn, axis=1)))
            row = dict(instance=inst_name, variant=name, front=len(F),
                       min_cost=F[:, 0].min(), max_cost=F[:, 0].max(),
                       min_latency=F[:, 1].min(), min_loss_log10=F[:, 2].min(), max_loss_log10=F[:, 2].max(),
                       min_repair=F[:, 3].min(),
                       knee_cost=F[knee, 0], knee_latency=F[knee, 1], knee_loss_log10=F[knee, 2],
                       knee_repair=F[knee, 3])
            for kk, v in comp.items():
                row[f'front_{kk}'] = float(v.mean())
                row[f'knee_{kk}'] = float(v[knee])
            gt1 = 1 - comp['g=1']
            row['members_with_g_gt1'] = float((gt1 > 1e-12).mean())
            rows.append(row)
            print(inst_name, name, len(F), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, 'sensitivity.csv'), index=False)
