"""Vectorized evaluation of placements, plus the feasibility repair operator.

A placement assigns each data class c one option o_c = tier * 12 + red, where red indexes
the 12 (scheme, g) pairs of options.SCHEMES / G_CHOICES. The genome holds two integer genes
per class: [tier_0..tier_{K-1}, red_0..red_{K-1}].

Objectives (all minimized):
  f1 cost      USD per month for the drives provisioned on each tier. A tier buys enough
               drives for capacity, for IOPS at utilization rho_max, and at least one drive
               per chunk of the widest stripe it hosts.
  f2 latency   mean request latency in ms: device service time plus M/M/q queueing at the
               drive, plus the degraded-read penalty of erasure-coded reads.
  f3 loss      log10 of the expected fraction of data lost per year (CTMC per option).
  f4 repair    cross-rack repair traffic in TB per year (drive failures + rack bursts).
"""
import math
import numpy as np
from options import TIERS, build_options, load_params

N_RED = 12


def erlang_c(q, a):
    """Erlang-C waiting probability for q servers at offered load a (vectorized in a)."""
    a = np.asarray(a, dtype=float)
    out = np.zeros_like(a)
    ok = a < q
    if not ok.any():
        return np.where(a >= q, 1.0, 0.0)
    aa = a[ok]
    # sum_{j<q} a^j / j!  computed stably
    term = np.ones_like(aa)
    s = np.ones_like(aa)
    for j in range(1, q):
        term = term * aa / j
        s = s + term
    last = term * aa / q              # a^q / q!
    rho = aa / q
    pq = last / (1.0 - rho)
    out[ok] = pq / (s + pq)
    out[~ok] = 1.0
    return out


def harmonic(h):
    return np.array([sum(1.0 / i for i in range(1, int(x) + 1)) for x in np.atleast_1d(h)])


class Model:
    def __init__(self, inst, P=None, options=None):
        """inst: dict with arrays bytes_tb (K,), acc (K,) requests/s, io_bytes (K,)."""
        self.P = P or load_params()
        self.opts = options or build_options(self.P)
        P = self.P
        self.K = len(inst['bytes_tb'])
        self.bytes = np.asarray(inst['bytes_tb'], float)
        self.acc = np.asarray(inst['acc'], float)
        self.io = np.asarray(inst['io_bytes'], float)
        self.density = self.acc / self.bytes           # requests/s per logical TB
        o = self.opts
        self.o_tier = np.array([TIERS.index(x.tier) for x in o])
        self.o_ovh = np.array([x.overhead for x in o])
        self.o_wios = np.array([x.write_ios for x in o])
        self.o_h = np.array([x.helpers for x in o])
        self.o_Hh = harmonic(self.o_h)
        self.o_xd = np.array([x.x_drive for x in o])
        self.o_xr = np.array([x.x_rack for x in o])
        self.o_p = np.array([x.p_loss_year for x in o])
        self.o_deg = np.array([x.degraded for x in o])
        self.o_n = np.array([x.n for x in o])
        T = [P['tiers'][t] for t in TIERS]
        self.D = np.array([t['drive_tb'] for t in T])
        self.q = np.array([t['parallelism'] for t in T])
        self.afr = np.array([t['afr'] for t in T])
        hours = 730.0
        self.drive_month = np.array([
            (t['usd_per_tb'] * t['drive_tb'] / P['amortization_months']
             + t['watts'] * hours / 1000.0 * P['usd_per_kwh'] * P['pue']) * t['infra_multiplier'] for t in T])
        # service time (s) of one device I/O for class c on tier t: (3, K)
        self.S = np.array([t['t0_ms'] / 1e3 + self.io / (t['bw_mb_s'] * 1e6) for t in T])
        self.w = P['write_fraction']
        self.beta = P['rack_bursts_per_year']
        self.fill = P['fill_fraction']
        self.rho_max = P['rho_max']
        self.floor = P['durability_floor']
        caps = inst.get('max_drives')
        self.cap = np.array([np.inf if (caps is None or caps[i] is None) else caps[i] for i in range(3)], float)
        self._build_fix_map()

    # ---------- repair helpers ----------
    def _build_fix_map(self):
        """For each option violating the durability floor, the replacement in the same tier:
        same scheme with the largest g that meets the floor, else the feasible option with
        the smallest overhead (ties: smallest cross-rack traffic)."""
        fix = np.arange(len(self.opts))
        for o in self.opts:
            if o.p_loss_year <= self.floor:
                continue
            same = [x for x in self.opts if x.tier == o.tier and x.scheme == o.scheme
                    and x.g < o.g and x.p_loss_year <= self.floor]
            if same:
                fix[o.idx] = max(same, key=lambda x: x.g).idx
            else:
                cand = [x for x in self.opts if x.tier == o.tier and x.p_loss_year <= self.floor]
                fix[o.idx] = min(cand, key=lambda x: (x.overhead, x.x_drive)).idx
        self.fix = fix
        self.feasible_option = self.o_p <= self.floor

    def decode(self, X):
        X = np.asarray(X, dtype=int)
        tier = X[:, :self.K]
        red = X[:, self.K:]
        return tier * N_RED + red

    def encode(self, O):
        return np.hstack([O // N_RED, O % N_RED])

    def drives(self, O):
        """Drives per tier (P, 3) and per-tier aggregates used by evaluate()."""
        Pn = O.shape[0]
        tier = self.o_tier[O]                                   # (P, K)
        raw = self.bytes[None, :] * self.o_ovh[O]               # TB raw per class
        deg = self.o_deg[O]
        h = self.o_h[O]
        dev_io = self.acc[None, :] * ((1 - self.w) * (1 + deg * (h - 1)) + self.w * self.o_wios[O])
        S = self.S[tier, np.arange(self.K)[None, :]]            # (P, K)
        N = np.zeros((Pn, 3))
        agg = {}
        for t in range(3):
            m = tier == t
            raw_t = (raw * m).sum(1)
            L_t = (dev_io * m).sum(1)
            busy_t = (dev_io * S * m).sum(1)
            nmin = np.where(m, self.o_n[O], 0).max(1)
            n_cap = np.ceil(raw_t / (self.fill * self.D[t]) - 1e-9)
            n_io = np.ceil(busy_t / (self.rho_max * self.q[t]) - 1e-9)
            used = m.any(1)
            N[:, t] = np.where(used, np.maximum(np.maximum(n_cap, n_io), nmin), 0)
            agg[t] = (L_t, busy_t)
        return N, agg, tier, S, deg, h

    def evaluate_options(self, O):
        O = np.asarray(O, dtype=int)
        N, agg, tier, S, deg, h = self.drives(O)
        f1 = (N * self.drive_month[None, :]).sum(1)
        Wq = np.zeros((O.shape[0], 3))
        for t in range(3):
            L_t, busy_t = agg[t]
            with np.errstate(divide='ignore', invalid='ignore'):
                Sbar = np.where(L_t > 0, busy_t / np.maximum(L_t, 1e-300), 0.0)
                a = np.where(N[:, t] > 0, busy_t / np.maximum(N[:, t], 1), 0.0)   # offered load per drive
                q = int(self.q[t])
                C = erlang_c(q, a)
                Wq[:, t] = np.where(a > 0, C * Sbar / (q * (1 - a / q)), 0.0)
        Hh = self.o_Hh[O]
        read = (1 - deg) * S + deg * S * Hh
        lat = (1 - self.w) * read + self.w * S + Wq[np.arange(O.shape[0])[:, None], tier]
        f2 = 1e3 * (self.acc[None, :] * lat).sum(1) / self.acc.sum()
        loss = (self.bytes[None, :] * self.o_p[O]).sum(1) / self.bytes.sum()
        f3 = np.log10(np.maximum(loss, 1e-300))
        raw = self.bytes[None, :] * self.o_ovh[O]
        f4 = (raw * (self.afr[tier] * self.o_xd[O] + self.beta * self.o_xr[O])).sum(1)
        F = np.stack([f1, f2, f3, f4], 1)
        over = np.maximum(N - self.cap[None, :], 0).sum(1)
        floor_viol = (~self.feasible_option[O]).sum(1)
        CV = over + floor_viol
        return F, CV, N

    def evaluate(self, X):
        return self.evaluate_options(self.decode(X))

    def repair_options(self, O):
        """Lamarckian repair: enforce the durability floor, then move the coldest classes
        out of any tier whose drive count exceeds its cap (flash -> hdd -> cold)."""
        O = self.fix[np.asarray(O, dtype=int)].copy()
        if np.all(np.isinf(self.cap)):
            return O
        for p in range(O.shape[0]):
            for _ in range(4 * self.K):
                N, _, _, _, _, _ = self.drives(O[p:p + 1])
                over = np.where(N[0] > self.cap)[0]
                if len(over) == 0:
                    break
                t = over[0]
                if t == 2:
                    break   # cold has no colder tier; leave infeasible (CV > 0)
                cls = np.where(self.o_tier[O[p]] == t)[0]
                c = cls[np.argmin(self.density[cls])]
                red = O[p, c] % N_RED
                O[p, c] = self.fix[(t + 1) * N_RED + red]
        return O

    def repair(self, X):
        return self.encode(self.repair_options(self.decode(X)))
