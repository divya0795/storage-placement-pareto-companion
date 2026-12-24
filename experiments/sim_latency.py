"""Trace-driven check of the analytic latency model.

For front members of alibaba-K24 the drives per tier are fixed by the model's week-1
provisioning (read path only, write_fraction = 0). Each sampled hour of the real trace is
then replayed through those drives:
  * the instance replicates the sampled population `scale` times; each (copy, extent) pair
    is hashed to one drive, so a drive receives Binomial(scale, 1/N) copies of each extent,
    each copy shifted circularly by a random offset within the hour;
  * requests carry their real sizes; whole-second timestamps are spread uniformly within
    the second;
  * a drive is a FIFO queue with q servers (16 for flash, 1 for HDD and cold); service time
    = t0 * Exp(1) + size / bandwidth, the same mean as the analytic model;
  * up to 8 drives per tier are simulated; the tier mean is the request-weighted mean over
    them, and tiers are combined by their share of the hour's requests.
The analytic value is recomputed for the same hour (that hour's class rates and sizes, the
same fixed drives), so the comparison isolates the queueing assumptions (Poisson arrivals,
M/M/q, even load across drives).

Three modes separate those assumptions:
  extent   (default) as above: every copy of an extent lives on one drive, and its requests
           keep their timing within the hour (hot extents load one drive);
  request  each request copy goes to a drive independently, with the same per-(extent, copy)
           time shift, so timing within the hour is kept but load spreads evenly;
  poisson  the same requests and sizes, each copy to an independent drive at a uniformly random
           time in the hour (Poisson arrivals): a check of the simulator against the formula.

Front members are picked from the non-dominated union of every saved archive (all
algorithms, seeded variants included) and the rule family.

Usage: python sim_latency.py <results/raw> <results/summary> [extent|request|poisson] [hours]
                             [max_drives] [reps] [members]
hours: optional comma-separated subset of HOURS (e.g. 18,98), or 'all'.
max_drives: drives simulated per tier (default 8). reps: independent simulation seeds
(4002, 4003, ...; default 1); member choice does not depend on it. members: optional
comma-separated subset of the member names (e.g. knee,min-cost).
Writes sim_latency.csv (extent, all hours, 8 drives, 1 rep) or
sim_latency_<mode>[_h<hours>][_d<max_drives>][_r<reps>].csv.
"""
import glob, json, os, sys
import numpy as np
import pandas as pd
from numba import njit

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'model'))
sys.path.insert(0, HERE)
from evaluate import Model, erlang_c  # noqa: E402
from options import load_params  # noqa: E402
from baselines import nd_filter  # noqa: E402
from algorithms import ALGOS, SEEDED  # noqa: E402

DERIVED = os.environ.get('IDEA4002_DERIVED', os.path.expanduser('~/idea4002-work/derived'))
HOURS = [18, 90, 98, 130, 144]


@njit(cache=True)
def fifo_q(arr, svc, q):
    free = np.zeros(q)
    total = 0.0
    for i in range(arr.shape[0]):
        j = 0
        for s in range(1, q):
            if free[s] < free[j]:
                j = s
        st = arr[i] if arr[i] > free[j] else free[j]
        fin = st + svc[i]
        free[j] = fin
        total += fin - arr[i]
    return total


def analytic_fixed(model, O, N):
    """Mean latency (ms) of placement O with drives N held fixed (read path)."""
    O = O[None, :]
    _, agg, tier, S, deg, h = model.drives(O)
    Wq = np.zeros(3)
    for t in range(3):
        L_t, busy_t = agg[t]
        if N[t] == 0 or L_t[0] == 0:
            continue
        Sbar = busy_t[0] / L_t[0]
        a = busy_t[0] / N[t]
        q = int(model.q[t])
        if a >= q:
            Wq[t] = np.inf
            continue
        Wq[t] = erlang_c(q, np.array([a]))[0] * Sbar / (q * (1 - a / q))
    read = (1 - deg) * S + deg * S * model.o_Hh[O]
    lat = read + Wq[tier]
    return float(1e3 * (model.acc[None, :] * lat).sum() / model.acc.sum())


def simulate(model, O, N, req_cls, req_t, req_sz, req_ext, scale, rng, max_drives=8, mode='extent'):
    tier_of_cls = model.o_tier[O]
    P = model.P
    tiers = ['flash', 'hdd', 'cold']
    tot_lat, tot_n = {}, {}
    for t in range(3):
        if N[t] == 0:
            continue
        sel = tier_of_cls[req_cls] == t
        if not sel.any():
            continue
        T = P['tiers'][tiers[t]]
        ext_t = req_ext[sel]; tt = req_t[sel]; sz = req_sz[sel]
        uext, inv = np.unique(ext_t, return_inverse=True)
        lat_sum, n_sum = 0.0, 0
        for d in range(int(min(N[t], max_drives))):
            if mode == 'extent':
                copies = rng.binomial(int(scale), 1.0 / N[t], size=len(uext))
                c = copies[inv]
            else:
                c = rng.binomial(int(scale), 1.0 / N[t], size=len(tt))
            if c.sum() == 0:
                continue
            idx = np.repeat(np.arange(len(tt)), c)
            if mode == 'extent':
                # copy number k of request i: shift per (extent, copy)
                first = np.cumsum(c) - c
                k = np.arange(len(idx)) - np.repeat(first, c)
                shift_tab = rng.random((len(uext), int(copies.max()) + 1)) * 3600.0
                arr = (tt[idx] + rng.random(len(idx)) + shift_tab[inv[idx], k]) % 3600.0
            elif mode == 'request':
                # a random global copy id per selected copy; the shift is shared by (extent, copy)
                k = rng.integers(0, int(scale), len(idx))
                key = inv[idx].astype(np.int64) * int(scale) + k
                ukey, kinv = np.unique(key, return_inverse=True)
                arr = (tt[idx] + rng.random(len(idx)) + rng.random(len(ukey))[kinv] * 3600.0) % 3600.0
            else:
                arr = rng.random(len(idx)) * 3600.0
            o = np.argsort(arr, kind='stable')
            arr = arr[o]
            svc = (T['t0_ms'] / 1e3) * rng.exponential(1.0, len(arr)) + sz[idx][o] / (T['bw_mb_s'] * 1e6)
            lat_sum += fifo_q(arr, svc, int(T['parallelism']))
            n_sum += len(arr)
        tot_lat[t], tot_n[t] = lat_sum, n_sum
    share = {t: (tier_of_cls[req_cls] == t).mean() for t in tot_lat}
    mean = sum(share[t] * tot_lat[t] / tot_n[t] for t in tot_lat if tot_n[t] > 0)
    return 1e3 * mean


def pick_members(model, raw, base, rng, n_random=3):
    Xs = [np.load(f)['X'] for a in ALGOS + SEEDED
          for f in glob.glob(os.path.join(raw, base, f"{a.replace('/', '')}_[0-9]*.npz"))]
    Xs.append(model.encode(np.load(os.path.join(raw, base, 'rules.npz'))['O']))
    X = np.unique(np.vstack(Xs), axis=0)
    F, CV, _ = model.evaluate(X)
    X, F = X[CV <= 0], F[CV <= 0]
    k = nd_filter(F)
    X, F = X[k], F[k]
    Fn = (F - F.min(0)) / np.maximum(F.max(0) - F.min(0), 1e-12)
    picks = {f'min-{n}': int(np.argmin(F[:, j])) for j, n in enumerate(['cost', 'latency', 'loss', 'repair'])}
    picks['knee'] = int(np.argmin(np.linalg.norm(Fn, axis=1)))
    for i, j in enumerate(rng.choice(len(X), n_random, replace=False)):
        picks[f'random-{i + 1}'] = int(j)
    return {k: model.decode(X[v:v + 1])[0] for k, v in picks.items()}


if __name__ == '__main__':
    raw, out = sys.argv[1], sys.argv[2]
    mode = sys.argv[3] if len(sys.argv) > 3 else 'extent'
    hours = [int(x) for x in sys.argv[4].split(',')] if len(sys.argv) > 4 and sys.argv[4] != 'all' else HOURS
    max_drives = int(sys.argv[5]) if len(sys.argv) > 5 else 8
    reps = int(sys.argv[6]) if len(sys.argv) > 6 else 1
    only = sys.argv[7].split(',') if len(sys.argv) > 7 else None
    base = 'alibaba-K24'
    inst = json.load(open(os.path.join(HERE, '..', 'data', 'instances', base + '.json')))
    P = load_params(); P['write_fraction'] = 0.0
    model = Model(inst, P)
    rng = np.random.default_rng(4002)
    members = pick_members(model, raw, base, rng)
    if only:
        members = {k: v for k, v in members.items() if k in only}
    ext = pd.read_parquet(os.path.join(DERIVED, 'alibaba_extents.parquet'), columns=['extent', 'req', 'req_bytes'])
    mem = np.load(os.path.join(HERE, '..', 'data', 'instances', base + '_members.npz'))
    cls_of_row = np.empty(len(ext), int)
    for c in range(model.K):
        cls_of_row[mem[f'arr_{c}']] = c
    keys = ext['extent'].to_numpy(np.uint64).astype(np.int64)
    order = np.argsort(keys); skeys = keys[order]
    H = np.load(os.path.join(DERIVED, 'alibaba_hours.npz'))
    rows = []
    for h in hours:
        R = H[f'h{h}']
        pos = np.searchsorted(skeys, R[:, 1])
        ok = (pos < len(skeys)) & (skeys[np.minimum(pos, len(skeys) - 1)] == R[:, 1])
        R = R[ok]; rc = cls_of_row[order[pos[ok]]]
        cnt = np.bincount(rc, minlength=model.K).astype(float)
        szs = np.bincount(rc, weights=R[:, 2], minlength=model.K)
        acc_h = cnt / 3600.0 * inst['scale']
        io_h = np.where(cnt > 0, szs / np.maximum(cnt, 1), inst['io_bytes'])
        mh = Model(dict(inst, acc=acc_h.tolist(), io_bytes=io_h.tolist()), P)
        for name, O in members.items():
            N, _, _, _, _, _ = model.drives(O[None, :])
            N = N[0]
            a_week = float(model.evaluate_options(O[None, :])[0][0, 1])
            a_hour = analytic_fixed(mh, O, N)
            for rep in range(reps):
                srng = rng if reps == 1 else np.random.default_rng(4002 + rep)
                s_hour = simulate(model, O, N, rc, R[:, 0].astype(float), R[:, 2].astype(float), R[:, 1],
                                  inst['scale'], srng, max_drives=max_drives, mode=mode)
                rows.append(dict(mode=mode, hour=h, member=name, rep=rep, max_drives=max_drives,
                                 drives_flash=N[0], drives_hdd=N[1], drives_cold=N[2],
                                 analytic_week_ms=a_week, analytic_hour_ms=a_hour, sim_hour_ms=s_hour,
                                 rel_err=(a_hour - s_hour) / s_hour))
                print(rows[-1], flush=True)
    fn = 'sim_latency' + ('' if mode == 'extent' else f'_{mode}')
    fn += '' if hours == HOURS else '_h' + '-'.join(map(str, hours))
    fn += '' if max_drives == 8 else f'_d{max_drives}'
    fn += '' if reps == 1 else f'_r{reps}'
    fn += '' if not only else '_' + '-'.join(only)
    fn += '.csv'
    pd.DataFrame(rows).to_csv(os.path.join(out, fn), index=False)
