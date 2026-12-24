"""Stripe-level Monte Carlo check of the CTMC durability model.

Each replica is one stripe, simulated alone: chunk c sits in rack c // g; every intact chunk
fails at rate lam; every rack holding an intact chunk bursts at rate beta and loses all its
chunks; every lost chunk is rebuilt after a fixed time (dist = fixed) or an exponential time
(dist = exp) with the option's mean repair time, all in parallel. When more than m chunks
are lost at once the stripe is lost; it is then restored intact, the renewal the chain uses.
Replicas are independent, so the Poisson interval on the loss count is valid (unlike the
cluster simulation in sim_durability.py, whose losses arrive in correlated clusters).

With exponential per-chunk repair this is the base chain itself, so agreement checks the
chain's code; with fixed repair durations it is compared with the rack-unit chain the model
uses (markov.py), and with the base chain to show the error that form removes.

Usage: python sim_stripe.py <results/summary> [inflate] [target_losses] [fixed|exp]
"""
import math, os, sys, time
import numpy as np
import pandas as pd
from numba import njit, prange

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'model'))
from options import load_params, build_options  # noqa: E402
from markov import mttdl_hours, HOURS_PER_YEAR  # noqa: E402

INF = 1e300


@njit(cache=True)
def _one(seed, n, g, m, lam, beta, rep, rep_rack, fixed, T):
    np.random.seed(seed)
    R = (n + g - 1) // g
    fail = np.empty(n); done = np.full(n, INF); burst = np.empty(R)
    for c in range(n):
        fail[c] = np.random.exponential(1.0 / lam)
    for r in range(R):
        burst[r] = np.random.exponential(1.0 / beta) if beta > 0 else INF
    lost = 0; losses = 0; t = 0.0
    while True:
        # next event
        tf = INF; cf = -1
        for c in range(n):
            if done[c] == INF and fail[c] < tf:
                tf = fail[c]; cf = c
        tr = INF; cr = -1
        for c in range(n):
            if done[c] < tr:
                tr = done[c]; cr = c
        tb = INF; rb = -1
        for r in range(R):
            if burst[r] < tb:
                tb = burst[r]; rb = r
        t = min(tf, tr, tb)
        if t > T:
            break
        if t == tr:                                   # repair completes
            r0 = cr // g; lo_c = r0 * g; hi_c = min(n, lo_c + g)
            whole = hi_c - lo_c > 1
            for c in range(lo_c, hi_c):
                if done[c] == INF:
                    whole = False
            done[cr] = INF; lost -= 1
            fail[cr] = t + np.random.exponential(1.0 / lam)
            if whole and not fixed:                   # the rack has a helper again: the other
                for c in range(lo_c, hi_c):           # lost chunks continue at the in-rack rate
                    if done[c] < INF:                 # (memoryless redraw)
                        done[c] = t + np.random.exponential(rep)
            continue
        if t == tf:
            d = rep if fixed else np.random.exponential(rep)
            done[cf] = t + d; lost += 1
            r0 = cf // g; lo_c = r0 * g; hi_c = min(n, lo_c + g)
            whole = hi_c - lo_c > 1
            for c in range(lo_c, hi_c):
                if done[c] == INF:
                    whole = False
            if whole and not fixed:                   # the whole rack is now lost: no in-rack
                for c in range(lo_c, hi_c):           # helper, every chunk at the cross-rack rate
                    done[c] = t + np.random.exponential(rep_rack)
        else:                                         # burst of rack rb: no in-rack helper left
            burst[rb] = t + np.random.exponential(1.0 / beta)
            lo_c = rb * g; hi_c = min(n, rb * g + g)
            for c in range(lo_c, hi_c):
                if done[c] == INF:
                    lost += 1
                if hi_c - lo_c > 1:
                    d = rep_rack if fixed else np.random.exponential(rep_rack)
                    if fixed:
                        if done[c] == INF:
                            done[c] = t + d
                    else:
                        done[c] = t + d
                elif done[c] == INF:
                    d = rep if fixed else np.random.exponential(rep)
                    done[c] = t + d
        if lost > m:                                  # data loss: restore the stripe intact
            losses += 1
            lost = 0
            for c in range(n):
                done[c] = INF
                fail[c] = t + np.random.exponential(1.0 / lam)
    return losses


@njit(parallel=True, cache=True)
def _many(seeds, n, g, m, lam, beta, rep, rep_rack, fixed, T):
    out = np.zeros(len(seeds), np.int64)
    for i in prange(len(seeds)):
        out[i] = _one(seeds[i], n, g, m, lam, beta, rep, rep_rack, fixed, T)
    return out


if __name__ == '__main__':
    out = sys.argv[1]
    inflate = float(sys.argv[2]) if len(sys.argv) > 2 else 30.0
    target = int(sys.argv[3]) if len(sys.argv) > 3 else 400
    dist = sys.argv[4] if len(sys.argv) > 4 else 'fixed'
    P = load_params()
    lam_h = P['tiers']['hdd']['afr'] * inflate / HOURS_PER_YEAR
    beta_h = P['rack_bursts_per_year'] * inflate / HOURS_PER_YEAR
    rows = []
    for o in build_options(P):
        if o.tier != 'hdd':
            continue
        mu, mu_r = 1.0 / o.repair_hours, 1.0 / o.rack_repair_hours
        base = HOURS_PER_YEAR / float(mttdl_hours(o.n, o.k, o.g, lam_h, mu, beta_h, parallel=True, m=o.m,
                                                  mu_rack=mu_r))
        unit = HOURS_PER_YEAR / float(mttdl_hours(o.n, o.k, o.g, lam_h, mu, beta_h, parallel=True, m=o.m,
                                                  rack_unit=True, mu_rack=mu_r))
        rate = base
        reps = 4096
        yrs = min(max(target / (rate * reps), 50.0), 2.0e6)    # years per replica
        t0 = time.time()
        L = int(_many(np.arange(reps, dtype=np.int64) + 4002 * 7919, o.n, o.g, o.m, lam_h, beta_h,
                      o.repair_hours, o.rack_repair_hours, dist == 'fixed', yrs * HOURS_PER_YEAR).sum())
        sy = reps * yrs
        r = L / sy
        lo, hi = ((max(L - 1.96 * math.sqrt(L), 0) / sy, (L + 1.96 * math.sqrt(L)) / sy) if L else (0.0, 3.0 / sy))
        rows.append(dict(scheme=o.scheme, g=o.g, repair_dist=dist, inflate=inflate, repair_h=o.repair_hours, rack_repair_h=o.rack_repair_hours,
                         sim_losses=L, stripe_years=sy, sim_rate=r, sim_lo=lo, sim_hi=hi, ctmc_base=base,
                         ctmc_unit=unit, ratio_base=base / r if L else np.nan,
                         ratio_unit=unit / r if L else np.nan,
                         unit_in_ci=bool(lo <= unit <= hi), base_in_ci=bool(lo <= base <= hi), secs=round(time.time() - t0, 1)))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(out, f'sim_stripe_x{int(inflate)}_{dist}.csv'), index=False)
