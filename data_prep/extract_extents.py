"""Per-extent daily access counts from libCacheSim oracleGeneral block traces.

oracleGeneral record (24 bytes, little endian): uint32 timestamp (s), uint64 obj_id,
uint32 obj_size (bytes), int64 next_access_vtime. For the Alibaba and Tencent block
traces obj_id is a byte offset carrying a per-volume prefix in its high bits, so
obj_id >> 26 identifies a 64 MiB extent uniquely within the trace. The format has no
read/write flag; every request counts as one access.

Usage: python extract_extents.py <trace_dir> <out.parquet> [n_workers]
Output columns: volume, extent, n_days day-count columns d00..dNN, req, req_bytes.
"""
import glob, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import zstandard

DT = np.dtype([('t', '<u4'), ('id', '<u8'), ('sz', '<u4'), ('nx', '<i8')])
EXTENT_SHIFT = 26          # 64 MiB
CHUNK = DT.itemsize * 4_000_000


def first_ts(path):
    with open(path, 'rb') as f:
        r = zstandard.ZstdDecompressor().stream_reader(f)
        return int(np.frombuffer(r.read(DT.itemsize), dtype=DT)['t'][0])


def one(args):
    path, t0, n_days = args
    keys, days, szs = [], [], []
    with open(path, 'rb') as f:
        r = zstandard.ZstdDecompressor().stream_reader(f)
        buf = b''
        while True:
            b = r.read(CHUNK)
            if not b:
                break
            buf += b
            n = len(buf) // DT.itemsize
            a = np.frombuffer(buf[:n * DT.itemsize], dtype=DT)
            buf = buf[n * DT.itemsize:]
            d = ((a['t'].astype(np.int64) - t0) // 86400).clip(0, n_days - 1)
            keys.append(a['id'] >> EXTENT_SHIFT)
            days.append(d.astype(np.int16))
            szs.append(a['sz'].astype(np.int64))
    k = np.concatenate(keys); d = np.concatenate(days); s = np.concatenate(szs)
    uk, inv = np.unique(k, return_inverse=True)
    cnt = np.zeros((len(uk), n_days), np.uint32)
    np.add.at(cnt, (inv, d), 1)
    byt = np.bincount(inv, weights=s, minlength=len(uk))
    vol = os.path.basename(path).split('.')[0]
    df = pd.DataFrame(cnt, columns=[f'd{i:02d}' for i in range(n_days)])
    df.insert(0, 'extent', uk.astype(np.uint64))
    df.insert(0, 'volume', vol)
    df['req'] = cnt.sum(1).astype(np.int64)
    df['req_bytes'] = byt.astype(np.int64)
    return df, int(len(k)), int(k.min() >> 14) if len(k) else -1


if __name__ == '__main__':
    tdir, out = sys.argv[1], sys.argv[2]
    nw = int(sys.argv[3]) if len(sys.argv) > 3 else 4
    files = sorted(glob.glob(os.path.join(tdir, '*.zst')))
    t0 = min(first_ts(p) for p in files)
    # both traces begin at local midnight (UTC+8): Alibaba 2020-01-01, Tencent 2018-10-01
    # day span from a scan of first/last timestamps is costly; use the published spans
    n_days = 31 if 'alibaba' in tdir else 10
    with ProcessPoolExecutor(max_workers=nw) as ex:
        res = list(ex.map(one, [(p, t0, n_days) for p in files]))
    df = pd.concat([r[0] for r in res], ignore_index=True)
    df.attrs['t0'] = t0
    df.to_parquet(out)
    print(f'files={len(files)} requests={sum(r[1] for r in res)} extents={len(df)} t0={t0} n_days={n_days}')
    print('extents with requests on each day:', (df[[c for c in df.columns if c.startswith("d")]] > 0).sum().tolist())
