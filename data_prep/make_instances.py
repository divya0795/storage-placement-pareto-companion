"""Group trace extents into data classes and write optimization instances.

Classes: extents are split by mean request size (small < 32 KiB, large >= 32 KiB), then each
size group is cut into Q equal-byte bins by access rate in the training window, so an
instance has K = 2Q classes. The small K = 4 instance instead cuts each size group into its
hottest 10% of bytes and the remaining 90%. Per class: logical bytes, request rate, access-weighted mean
request size, and the member extents (kept for the drift test and the simulator).

The sampled volumes form the cluster's whole data set; `scale` replicates the population
(same per-byte rates) to reach a cluster-sized footprint. Tier drive caps are fractions of
the logical footprint: flash may hold at most `flash_frac` of the logical bytes at overhead
1; HDD (optional `hdd_frac`, uncapped by default) and cold are bought as needed. The block
workloads are I/O-bound (tens of requests/s per TB), so a capacity-sized HDD cap would leave
HDD unusable and turn the cold pool into a stand-in for it.

Usage: python make_instances.py <extents.parquet> <out_dir> <name> [scale]
"""
import json, os, sys
import numpy as np
import pandas as pd

EXTENT_BYTES = 64 * 2 ** 20
SMALL_IO = 32 * 1024


def day_cols(df):
    return [c for c in df.columns if c.startswith('d') and c[1:].isdigit()]


def class_stats(df, members, days, scale):
    cols = [f'd{d:02d}' for d in days]
    secs = len(days) * 86400.0
    cnt = df[cols].sum(axis=1).to_numpy(float)
    io_all = (df['req_bytes'] / df['req']).to_numpy(float)
    out = []
    for m in members:
        c = cnt[m]
        w = c if c.sum() > 0 else np.ones_like(c)
        out.append(dict(bytes_tb=len(m) * EXTENT_BYTES / 1e12 * scale,
                        acc=c.sum() / secs * scale,
                        io_bytes=float((io_all[m] * w).sum() / w.sum())))
    return out


def build(df, Q, train_days, rng_seed=4002, edges=None):
    """edges: optional cumulative-byte fractions for unequal bins (e.g. [0.9] puts the
    hottest 10% of bytes of each size group in its own class)."""
    cols = [f'd{d:02d}' for d in train_days]
    rate = df[cols].sum(axis=1).to_numpy(float)
    io = (df['req_bytes'] / df['req']).to_numpy(float)
    small = io < SMALL_IO
    rng = np.random.default_rng(rng_seed)
    tie = rng.random(len(df))                 # random tie-break among equal rates
    members, labels = [], []
    for gname, gmask in (('small', small), ('large', ~small)):
        idx = np.where(gmask)[0]
        order = idx[np.lexsort((tie[idx], rate[idx]))]
        if edges is None:
            cuts = np.array_split(order, Q)
        else:
            pos = [int(round(e * len(order))) for e in edges]
            cuts = np.split(order, pos)
        for q, m in enumerate(cuts):
            members.append(np.sort(m)); labels.append(f'{gname}-q{q:02d}')
    return members, labels


def write_instance(df, members, labels, days, scale, name, out_dir, flash_frac=0.10, hdd_frac=None):
    st = class_stats(df, members, days, scale)
    total = sum(s['bytes_tb'] for s in st)
    inst = dict(name=name, labels=labels, days=list(days), scale=scale,
                bytes_tb=[s['bytes_tb'] for s in st], acc=[s['acc'] for s in st],
                io_bytes=[s['io_bytes'] for s in st],
                max_drives=[int(np.ceil(flash_frac * total / (0.85 * 7.68))),
                            None if hdd_frac is None else int(np.ceil(hdd_frac * total / (0.85 * 20.0))),
                            None],
                caps_note=(f'flash holds <= {flash_frac:.0%} of logical bytes at overhead 1; '
                           + ('HDD and cold uncapped' if hdd_frac is None else
                              f'HDD <= {hdd_frac:.0%}; cold uncapped')))
    with open(os.path.join(out_dir, name + '.json'), 'w') as f:
        json.dump(inst, f, indent=1)
    return inst


if __name__ == '__main__':
    src, out_dir, wl = sys.argv[1], sys.argv[2], sys.argv[3]
    scale = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
    os.makedirs(out_dir, exist_ok=True)
    df = pd.read_parquet(src)
    train = list(range(0, 7))
    for Q in (2, 12, 48):
        # the small (exactly solvable) instance separates the hottest 10% of bytes
        members, labels = build(df, Q, train, edges=[0.9] if Q == 2 else None)
        name = f'{wl}-K{2 * Q}'
        inst = write_instance(df, members, labels, train, scale, name, out_dir)
        np.savez_compressed(os.path.join(out_dir, name + '_members.npz'), *members)
        print(name, 'logical TB', round(sum(inst['bytes_tb']), 1), 'req/s', round(sum(inst['acc']), 1),
              'caps', inst['max_drives'])
    if wl == 'alibaba':
        # drift: classes fixed on week 1, statistics re-measured on weeks 2-4
        for Q in (12,):
            members, labels = build(df, Q, train)
            for w, days in ((2, range(7, 14)), (3, range(14, 21)), (4, range(21, 28))):
                write_instance(df, members, labels, list(days), scale, f'{wl}-K{2 * Q}-week{w}', out_dir)
        print('drift instances written')
