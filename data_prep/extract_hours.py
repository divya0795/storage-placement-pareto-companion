"""Per-request records (time, extent, size) for selected hours of a trace.

Hours are counted from the trace start t0 (local midnight). Timestamps in oracleGeneral
are whole seconds; the simulator spreads requests uniformly within each second.

Usage: python extract_hours.py <trace_dir> <t0> <out.npz> <hour> [<hour> ...]
Also stores the request count of every hour of the trace ('hourly').
"""
import glob, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import zstandard

DT = np.dtype([('t', '<u4'), ('id', '<u8'), ('sz', '<u4'), ('nx', '<i8')])
CHUNK = DT.itemsize * 4_000_000


def one(args):
    path, t0, hours = args
    lo = np.array([t0 + 3600 * h for h in hours]); hi = lo + 3600
    out = {h: [] for h in hours}
    hourly = np.zeros(31 * 24, np.int64)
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
            t = a['t'].astype(np.int64)
            hourly += np.bincount(((t - t0) // 3600).clip(0, len(hourly) - 1), minlength=len(hourly))
            for h, l, u in zip(hours, lo, hi):
                m = (t >= l) & (t < u)
                if m.any():
                    out[h].append(np.stack([t[m] - l, (a['id'][m] >> 26).astype(np.int64),
                                            a['sz'][m].astype(np.int64)], 1))
    res = {h: (np.vstack(v) if v else np.empty((0, 3), np.int64)) for h, v in out.items()}
    res['hourly'] = hourly
    return res


if __name__ == '__main__':
    tdir, t0, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    hours = [int(h) for h in sys.argv[4:]]
    files = sorted(glob.glob(os.path.join(tdir, '*.zst')))
    with ProcessPoolExecutor(max_workers=6) as ex:
        parts = list(ex.map(one, [(p, t0, hours) for p in files]))
    res = {f'h{h}': np.vstack([p[h] for p in parts]) for h in hours}
    res['hourly'] = sum(p['hourly'] for p in parts)
    np.savez_compressed(out, **res)
    print({k: len(v) for k, v in res.items() if k != 'hourly'})
    wk = res['hourly'][:168]
    print('week-1 busiest hour', int(wk.argmax()), int(wk.max()), 'median', int(np.median(wk)))
