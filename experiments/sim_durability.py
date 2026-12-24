"""Cluster-level Monte Carlo check of the CTMC durability model.

A cluster of 16 racks x 24 drives holds S stripes of one option (n, k, g): each stripe
picks ceil(n/g) distinct racks at random and puts at most g chunks in each, on distinct
drives. Drives fail independently (Exp, rate lam); each rack suffers bursts (rate beta) in
which every drive in the rack fails at once. A failed drive's chunks are rebuilt after a
fixed time equal to the option's repair time, or (dist = exp) an exponential time with that
mean, as the chain assumes; all failed drives are repaired in parallel, each independently. A stripe-loss event is counted when a stripe's number of
simultaneously failed chunks rises above m; the stripe then counts as lost (no further losses
are counted for it) until all its chunks are rebuilt, the renewal the chain assumes. Losses of
different stripes are correlated (they share racks), so the confidence interval is by batch
means over 20 equal time blocks, not Poisson. Transient rack outages are not simulated (their
effect on MTTDL is below 0.33% at the default parameters, so the chain omits them too).

Failure rates are inflated (`inflate` times the Backblaze AFR and the burst rate) so that
losses occur often enough to count. The observed loss rate per stripe-year is compared with
1/MTTDL of the chain at the same inflated rates (no rack outages), for sequential repair
(the paper's conservative model) and parallel repair (what the simulator does).

Usage: python sim_durability.py <results/summary> [inflate] [years] [fixed|exp] [only] [cap] [target]
only: optional comma-separated options to run, as scheme:g (e.g. 3-rep:2,RS(6,3):1); the
      output is then sim_durability_x<inflate>_<dist>_<tag>.csv with tag = the options.
cap:  longest simulated time in years for a low-rate option (default 20000).
target: expected losses (by the chain) that a low-rate option is run to reach (default 100).
"""
import heapq, math, os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'model'))
from options import load_params, SCHEMES  # noqa: E402
from markov import mttdl_hours, HOURS_PER_YEAR  # noqa: E402

RACKS, PER_RACK = 16, 24


def place(rng, S, n, g):
    nr = math.ceil(n / g)
    chunks = np.empty((S, n), int)
    for s in range(S):
        racks = rng.choice(RACKS, nr, replace=False)
        sizes = [g] * (n // g) + ([n % g] if n % g else [])
        col = 0
        for r, sz in zip(racks, sizes):
            d = rng.choice(PER_RACK, sz, replace=False)
            chunks[s, col:col + sz] = r * PER_RACK + d
            col += sz
    return chunks


def simulate(rng, n, k, g, lam_h, beta_h, rep_h, S, years, m, dist='fixed', rack_rep_h=None):
    rack_rep_h = rep_h if rack_rep_h is None else rack_rep_h
    chunks = place(rng, S, n, g)
    D = RACKS * PER_RACK
    on_drive = [[] for _ in range(D)]
    for s in range(S):
        for d in chunks[s]:
            on_drive[d].append(s)
    on_drive = [np.array(v, int) for v in on_drive]
    count = np.zeros(S, int)
    dead = np.zeros(S, bool)
    T_total = years * HOURS_PER_YEAR
    NB = 20
    batch = np.zeros(NB)
    failed = np.zeros(D, bool)
    epoch = np.zeros(D, int)          # invalidates a drive's pending failure clock
    T = years * HOURS_PER_YEAR
    ev = []
    for d in range(D):
        heapq.heappush(ev, (rng.exponential(1 / lam_h), 0, d, 0))
    for r in range(RACKS):
        if beta_h > 0:
            heapq.heappush(ev, (rng.exponential(1 / beta_h), 1, r, 0))
    losses = 0
    while ev:
        t, kind, x, ep = heapq.heappop(ev)
        if t > T:
            break
        if kind == 2:                         # repair of drive x completes; fresh failure clock
            failed[x] = False
            st = on_drive[x]
            count[st] -= 1
            dead[st[count[st] == 0]] = False
            heapq.heappush(ev, (t + rng.exponential(1 / lam_h), 0, x, epoch[x]))
            continue
        if kind == 0 and ep != epoch[x]:
            continue                          # stale clock of a drive that failed another way
        drives = [x] if kind == 0 else list(range(x * PER_RACK, (x + 1) * PER_RACK))
        if kind == 1:
            heapq.heappush(ev, (t + rng.exponential(1 / beta_h), 1, x, 0))
        for d in drives:
            if failed[d]:
                continue
            failed[d] = True
            epoch[d] += 1
            st = on_drive[d]
            before = count[st]
            count[st] += 1
            hit = st[(before == m) & ~dead[st]]
            dead[hit] = True
            losses += len(hit)
            batch[min(int(t / T_total * NB), NB - 1)] += len(hit)
            base_h = rack_rep_h if kind == 1 else rep_h   # a burst leaves no in-rack helper
            dur = base_h if dist == 'fixed' else rng.exponential(base_h)
            heapq.heappush(ev, (t + dur, 2, d, 0))
    return losses, S * years, batch


if __name__ == '__main__':
    out = sys.argv[1]
    inflate = float(sys.argv[2]) if len(sys.argv) > 2 else 30.0
    years = float(sys.argv[3]) if len(sys.argv) > 3 else 200.0
    dist = sys.argv[4] if len(sys.argv) > 4 else 'fixed'     # repair durations: fixed | exp
    import re
    only = re.split(r',(?![^()]*\))', sys.argv[5]) if len(sys.argv) > 5 and sys.argv[5] else None
    cap = float(sys.argv[6]) if len(sys.argv) > 6 else 20000.0
    target = float(sys.argv[7]) if len(sys.argv) > 7 else 100.0
    P = load_params()
    from options import build_options
    opts = [o for o in build_options(P) if o.tier == 'hdd']
    if only:
        opts = [o for o in opts if f'{o.scheme}:{o.g}' in only]
    afr = P['tiers']['hdd']['afr'] * inflate
    beta = P['rack_bursts_per_year'] * inflate
    lam_h, beta_h = afr / HOURS_PER_YEAR, beta / HOURS_PER_YEAR
    rows = []
    rng = np.random.default_rng(4002)
    for o in opts:
        mu, mu_r = 1.0 / o.repair_hours, 1.0 / o.rack_repair_hours
        seq = mttdl_hours(o.n, o.k, o.g, lam_h, mu, beta_h, parallel=False, m=o.m)
        par = mttdl_hours(o.n, o.k, o.g, lam_h, mu, beta_h, parallel=True, m=o.m,
                          rack_unit=(dist == 'fixed'), mu_rack=mu_r)
        rate_seq = HOURS_PER_YEAR / float(seq)
        rate_par = HOURS_PER_YEAR / float(par)
        S = 20000
        exp_losses = rate_par * S * years
        yrs = years if exp_losses >= target else min(years * target / max(exp_losses, 1e-9), cap)
        L, sy, batch = simulate(rng, o.n, o.k, o.g, lam_h, beta_h, o.repair_hours, S, yrs, o.m, dist,
                                rack_rep_h=o.rack_repair_hours)
        rate_sim = L / sy
        bm = batch / (sy / len(batch))
        half = 2.093 * bm.std(ddof=1) / math.sqrt(len(bm))      # t_{0.975,19}
        lo, hi = (max(rate_sim - half, 0.0), rate_sim + half) if L else (0.0, 3.0 / sy)
        n_events = int((batch > 0).sum())
        rows.append(dict(scheme=o.scheme, g=o.g, nonzero_batches=n_events, repair_dist=dist, inflate=inflate, repair_h=o.repair_hours, sim_losses=L, stripe_years=sy,
                         sim_rate=rate_sim, sim_lo=lo, sim_hi=hi, ctmc_parallel=rate_par, ctmc_sequential=rate_seq,
                         ratio_par=rate_par / rate_sim if L else np.nan,
                         ratio_seq=rate_seq / rate_sim if L else np.nan))
        print(rows[-1], flush=True)
    tag = '' if not only else '_' + '_'.join(x.replace('(', '').replace(')', '').replace(',', '-').replace(':', 'g')
                                              for x in only)
    pd.DataFrame(rows).to_csv(os.path.join(out, f'sim_durability_x{int(inflate)}_{dist}{tag}.csv'), index=False)
