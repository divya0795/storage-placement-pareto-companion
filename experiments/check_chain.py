"""Cross-check of the symmetry-reduced durability chain (model/markov.py) against a
brute-force chain whose state is the set of lost chunks, for every HDD option (LRC included)
at 30x the measured failure and burst rates, in both repair forms:
  per-chunk  every lost chunk is rebuilt independently at rate mu;
  rack-unit  the form the model uses: a rack whose g > 1 chunks are all lost (likewise the
             partial last rack, if it holds more than one chunk) returns as one unit at rate
             mu_rack (no in-rack helper is left, so all h helpers are read across racks); any
             other lost chunk is rebuilt alone at rate mu.
In the per-chunk form a chunk in a fully lost rack is rebuilt at mu_rack, the others at mu.
States with more than m lost chunks are absorbing (data loss), so the brute-force chain has
sum_{i<=m} C(n, i) transient states.

Usage: python experiments/check_chain.py
"""
import os, sys
import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'model'))
from markov import mttdl_hours, HOURS_PER_YEAR  # noqa: E402
from options import load_params, build_options  # noqa: E402


def brute(n, g, m, lam, mu, beta, rack_unit=False, mu_rack=None):
    mu_rack = mu if mu_rack is None else mu_rack
    rack = [c // g for c in range(n)]
    R = max(rack) + 1
    masks = [sum(1 << c for c in range(n) if rack[c] == r) for r in range(R)]
    states = [s for s in range(1 << n) if bin(s).count('1') <= m]
    idx = {s: i for i, s in enumerate(states)}
    Q = lil_matrix((len(states), len(states)))

    def add(a, b, r):
        Q[idx[a], idx[a]] -= r
        if b in idx:
            Q[idx[a], idx[b]] += r
    for s in states:
        for c in range(n):
            if not s >> c & 1:
                add(s, s | 1 << c, lam)
        for mask in masks:
            lost = s & mask
            whole = lost == mask and bin(mask).count('1') > 1   # no in-rack helper left
            if rack_unit and whole:
                add(s, s & ~mask, mu_rack)                  # whole rack returns together
            else:
                for c in range(n):
                    if lost >> c & 1:
                        add(s, s & ~(1 << c), mu_rack if whole else mu)
            if lost != mask:
                add(s, s | mask, beta)
    return spsolve(-Q.tocsr(), np.ones(len(states)))[idx[0]]


if __name__ == '__main__':
    P = load_params()
    lam = P['tiers']['hdd']['afr'] * 30 / HOURS_PER_YEAR
    beta = P['rack_bursts_per_year'] * 30 / HOURS_PER_YEAR
    worst = 0.0
    for o in build_options(P):
        if o.tier != 'hdd':
            continue
        out = []
        for unit in (False, True):
            a = float(mttdl_hours(o.n, o.k, o.g, lam, 1 / o.repair_hours, beta, parallel=True, m=o.m,
                                  rack_unit=unit, mu_rack=1 / o.rack_repair_hours))
            b = brute(o.n, o.g, o.m, lam, 1 / o.repair_hours, beta, rack_unit=unit,
                      mu_rack=1 / o.rack_repair_hours)
            worst = max(worst, abs(a / b - 1))
            out.append(f'{HOURS_PER_YEAR / a:.6e} {HOURS_PER_YEAR / b:.6e}')
        print(f'{o.scheme:11s} g={o.g}  per-chunk {out[0]}  rack-unit {out[1]} /stripe-year')
    print(f'reduced and brute-force chains agree within 1e-6 relative: {worst < 1e-6}')
