"""The per-class option menu: tier x redundancy scheme x chunks-per-rack (g).

Each option is precomputed once: storage overhead, device I/Os per write, helpers read
for a single-chunk repair, cross-rack bytes per rebuilt byte, repair time, annual stripe
loss probability (CTMC, markov.py) and degraded-read fraction.
"""
import json, math, os
from dataclasses import dataclass, asdict
from markov import annual_loss_probability, degraded_fraction, HOURS_PER_YEAR

HERE = os.path.dirname(os.path.abspath(__file__))
TIERS = ['flash', 'hdd', 'cold']

# name, n, k, tolerance m used by the chain, helpers for a single-chunk repair,
# device I/Os per small logical write (read-modify-write for codes)
SCHEMES = [
    ('3-rep',      3,  1, 2, 1, 3),
    ('RS(6,3)',    9,  6, 3, 6, 8),     # 2 * (1 data + 3 parity)
    ('RS(10,4)',  14, 10, 4, 10, 10),   # 2 * (1 + 4)
    ('LRC(12,2,2)', 16, 12, 3, 6, 8),   # tolerates any 3 losses; single repair reads its local group of 6
]
G_CHOICES = {'3-rep': [1, 2], 'RS(6,3)': [1, 2, 3], 'RS(10,4)': [1, 2, 3, 4], 'LRC(12,2,2)': [1, 2, 3]}
# a rack may hold at most m chunks (g <= m), so one rack outage never loses data
# outright; 12 redundancy choices per tier, 36 options per class.


@dataclass
class Option:
    idx: int
    tier: str
    scheme: str
    n: int
    k: int
    m: int
    g: int
    overhead: float        # raw bytes per logical byte
    write_ios: int         # device I/Os per logical small write
    helpers: int           # chunks read to rebuild one lost chunk
    x_drive: float         # cross-rack bytes per rebuilt byte after a drive failure
    x_rack: float          # cross-rack bytes per rebuilt byte after a long rack outage
    repair_hours: float    # detection + transfer time for one failed drive's data
    p_loss_year: float     # annual stripe-loss probability
    mttdl_hours: float
    degraded: float        # fraction of time a chunk is unreadable
    rack_count: int
    rack_repair_hours: float = 0.0   # detection + transfer time when a whole rack's chunks are lost
                                     # (burst): all h helpers are read across racks


def load_params(path=None):
    with open(path or os.path.join(HERE, 'params.json')) as f:
        return json.load(f)


def build_options(P):
    opts = []
    rho = P['rack_outages_per_year'] / HOURS_PER_YEAR
    nu = 1.0 / P['rack_outage_mean_hours']
    beta = P['rack_bursts_per_year'] / HOURS_PER_YEAR
    for tier in TIERS:
        T = P['tiers'][tier]
        lam = T['afr'] / HOURS_PER_YEAR
        data_tb = P['fill_fraction'] * T['drive_tb']
        for name, n, k, m, h, wios in SCHEMES:
            if P.get('write_model', 'rmw') == 'sealed' and name != '3-rep':
                # sealed-extent variant: writes land in a 3-way replicated log and are
                # encoded later in sequential passes over sealed extents, left out of the
                # per-request I/O count
                wios = 3
            for g in G_CHOICES[name]:
                local = min(g - 1, h)
                x = h - local
                # transfer time: cross-rack part at the cross budget, in-rack part at intra budget
                xfer_h = data_tb * 1e3 * (x / P['repair_bw_cross_gb_s'] + local / P['repair_bw_intra_gb_s']) / 3600.0
                rep_h = P['detect_timeout_hours'] + xfer_h
                mu = 1.0 / rep_h
                # a rack whose chunks are all lost (a burst) has no in-rack helper left:
                # its chunks are rebuilt from h helpers in other racks
                rack_h = P['detect_timeout_hours'] + data_tb * 1e3 * h / P['repair_bw_cross_gb_s'] / 3600.0
                p, ttl = annual_loss_probability(n, k, g, lam, mu, beta, m=m,
                                                 parallel=P.get('repair_parallel', True),
                                                 rack_unit=P.get('repair_rack_unit', True),
                                                 mu_rack=1.0 / rack_h)
                opts.append(Option(len(opts), tier, name, n, k, m, g, n / k, wios, h, float(x), float(h),
                                   rep_h, p, ttl, degraded_fraction(lam, rho, nu, mu),
                                   math.ceil(n / g), rack_h))
    return opts


if __name__ == '__main__':
    P = load_params()
    for o in build_options(P):
        print(f"{o.idx:2d} {o.tier:5s} {o.scheme:11s} g={o.g} ovh={o.overhead:.2f} x={o.x_drive:4.1f} "
              f"rep={o.repair_hours:6.2f}h P={o.p_loss_year:.3e} deg={o.degraded:.2e} racks={o.rack_count}")
