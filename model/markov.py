"""Continuous-time Markov chain (CTMC) durability model for one stripe.

A stripe has n chunks and survives m permanent losses: m = n - k for replication and
Reed-Solomon, and the guaranteed m = 3 for LRC(12,2,2), which survives any three losses
(and some patterns of four, which we do not credit). Its chunks sit in R = ceil(n / g)
racks: n // g "full" racks hold g chunks each and, when g does not divide n, one partial
rack holds n mod g.

State: how many chunks are lost in each rack, reduced by symmetry to
  (a_0, ..., a_g)  number of full racks with j chunks lost, and
  l_p              chunks lost in the partial rack.
Total lost i = sum_j j * a_j + l_p; i > m is data loss (absorbing).

Transitions (rates per hour):
  drive failure      each readable chunk fails at lam: a full rack with j lost contributes
                     a_j * (g - j) * lam, the partial rack (c_p - l_p) * lam; one more loss.
  rack burst         each rack holding a readable chunk suffers a correlated burst at rate
                     beta (power or enclosure event) that loses all its readable chunks.
  repair             parallel (default): every lost chunk is rebuilt at rate mu, so the total
                     repair rate is i * mu; sequential: one rebuild at a time, total rate mu.
                     The chunk rebuilt is uniform among the lost ones.
                     rack_unit (default in the placement model): a rack that has lost all
                     its g > 1 chunks is rebuilt as one unit at rate mu. Chunks lost together
                     in a burst and rebuilt with equal, fixed durations come back together;
                     per-chunk exponential repair would return the first after 1/(g mu) and
                     underestimates loss by up to 2x at g >= 2 against a fixed-duration
                     simulation (experiments/sim_stripe.py); the unit form matches it within
                     the 95% interval for all twelve schemes.
Transient rack outages (racks unreadable but intact) do not enter the chain: at the default
2 outages per rack-year of mean 1 h they change MTTDL by at most 0.33% (measured with an
earlier version of this chain that modelled repair stalls); they enter only the
degraded-read fraction.

The chain is solved for the mean time to data loss (MTTDL) from the all-intact state with
mpmath at 60 digits, because loss rates near 1e-20 per hour are below double-precision
resolution relative to repair rates of order 1. Annual loss probability
P = 1 - exp(-8766 h / MTTDL), the quasi-stationary approximation, accurate when repair
times (hours) are tiny relative to MTTDL.
"""
import mpmath as mp

mp.mp.dps = 60
HOURS_PER_YEAR = 8766.0


def _states(n, g, m):
    R_f, c_p = n // g, n % g
    out = []

    def rec(j, left, acc):
        if j == g:
            a = acc + [left]
            for lp in range(c_p + 1):
                lost = sum(jj * x for jj, x in enumerate(a)) + lp
                if lost <= m:
                    out.append((tuple(a), lp))
            return
        for x in range(left + 1):
            rec(j + 1, left - x, acc + [x])
    rec(0, R_f, [])
    return out, c_p


def mttdl_hours(n, k, g, lam, mu, beta=0.0, parallel=True, m=None, rack_unit=False, mu_rack=None):
    """MTTDL in hours. lam: per-drive failure rate /h; mu: per-chunk repair rate /h;
    beta: per-rack burst rate /h; m: losses tolerated (default n - k); rack_unit: a rack
    whose chunks are all lost (g > 1) is rebuilt as one unit at rate mu, the way a burst's
    chunks, failed together and rebuilt with equal fixed durations, return together.
    mu_rack: repair rate of a chunk whose whole rack is lost (no in-rack helper left);
    defaults to mu. Used in the parallel forms; the sequential form uses mu throughout."""
    m = n - k if m is None else m
    states, c_p = _states(n, g, m)
    idx = {s: i for i, s in enumerate(states)}
    N = len(states)
    Q = mp.zeros(N, N)
    lam, mu, beta = mp.mpf(lam), mp.mpf(mu), mp.mpf(beta)
    mu_r = mu if mu_rack is None else mp.mpf(mu_rack)

    def lost_of(a, lp):
        return sum(j * x for j, x in enumerate(a)) + lp

    def add(src, dst, rate):
        s = idx[src]
        Q[s, s] -= rate
        if lost_of(*dst) <= m:
            Q[s, idx[dst]] += rate

    for (a, lp) in states:
        s = (a, lp)
        i = lost_of(a, lp)
        for j in range(g):                       # full racks with j < g lost
            if a[j] == 0:
                continue
            na = list(a); na[j] -= 1; na[j + 1] += 1
            add(s, (tuple(na), lp), a[j] * (g - j) * lam)     # drive failure
            if beta > 0:
                nb = list(a); nb[j] -= 1; nb[g] += 1
                add(s, (tuple(nb), lp), a[j] * beta)           # burst
        if lp < c_p:
            add(s, (a, lp + 1), (c_p - lp) * lam)
            if beta > 0:
                add(s, (a, c_p), beta)
        if i >= 1 and rack_unit and parallel and g > 1:
            for j in range(1, g):
                if a[j]:
                    na = list(a); na[j] -= 1; na[j - 1] += 1
                    add(s, (tuple(na), lp), a[j] * j * mu)
            if a[g]:
                na = list(a); na[g] -= 1; na[0] += 1
                add(s, (tuple(na), lp), a[g] * mu_r)
            if lp > 0:
                if lp == c_p and c_p > 1:
                    add(s, (a, 0), mu_r)
                else:
                    add(s, (a, lp - 1), lp * mu)
        elif i >= 1 and parallel:
            for j in range(1, g + 1):
                if a[j] == 0:
                    continue
                na = list(a); na[j] -= 1; na[j - 1] += 1
                rate = mu_r if (j == g and g > 1) else mu
                add(s, (tuple(na), lp), a[j] * j * rate)
            if lp > 0:
                rate = mu_r if (lp == c_p and c_p > 1) else mu
                add(s, (a, lp - 1), lp * rate)
        elif i >= 1:
            total = i * mu if parallel else mu
            for j in range(1, g + 1):
                if a[j] == 0:
                    continue
                na = list(a); na[j] -= 1; na[j - 1] += 1
                add(s, (tuple(na), lp), total * mp.mpf(a[j] * j) / i)
            if lp > 0:
                add(s, (a, lp - 1), total * mp.mpf(lp) / i)
    start = idx[(tuple([n // g] + [0] * g), 0)]
    tau = mp.lu_solve(-Q, mp.matrix([1] * N))
    return tau[start]


def annual_loss_probability(n, k, g, lam, mu, beta=0.0, m=None, parallel=True, rack_unit=True, mu_rack=None):
    T = mttdl_hours(n, k, g, lam, mu, beta, parallel=parallel, m=m, rack_unit=rack_unit, mu_rack=mu_rack)
    return float(-mp.expm1(-mp.mpf(HOURS_PER_YEAR) / T)), float(T)


def degraded_fraction(lam, rho, nu, mu):
    """Long-run fraction of time a given chunk is unreadable: its drive failed and awaits
    repair, or its rack is in a transient outage (alternating renewal approximations)."""
    p_drive = lam / (lam + mu)
    p_rack = rho / (rho + nu)
    return 1.0 - (1.0 - p_drive) * (1.0 - p_rack)
