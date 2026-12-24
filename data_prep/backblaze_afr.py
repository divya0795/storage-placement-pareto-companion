"""Annualized failure rates (AFR) from the raw Backblaze Drive Stats daily files.

AFR = failures / (drive_days / 365), the formula Backblaze itself uses.
Input: the quarterly zips (data_Q?_YYYY.zip) downloaded from
https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data
Usage: python backblaze_afr.py <zip_dir> <out_csv>
Output: one row per model with drive_days, failures, capacity_bytes, is_ssd.
"""
import sys, zipfile, glob, os
from concurrent.futures import ProcessPoolExecutor
import pandas as pd

SSD_TOKENS = ('SSD', 'CT250MX500', 'DELLBOSS', 'MZ7', 'MTFDD', 'WDS', 'SSDSC', 'ZA250', 'ZA500', 'ZA2000', 'ZA960')

def one_zip(path):
    rows = []
    with zipfile.ZipFile(path) as z:
        for name in sorted(n for n in z.namelist() if n.endswith('.csv') and '__MACOSX' not in n):
            with z.open(name) as f:
                d = pd.read_csv(f, usecols=['model', 'capacity_bytes', 'failure'])
            g = d.groupby('model').agg(drive_days=('failure', 'size'), failures=('failure', 'sum'),
                                        capacity_bytes=('capacity_bytes', 'max'))
            rows.append(g)
    out = pd.concat(rows).groupby(level=0).agg(drive_days=('drive_days', 'sum'), failures=('failures', 'sum'),
                                               capacity_bytes=('capacity_bytes', 'max'))
    out['zip'] = os.path.basename(path)
    print('done', path, flush=True)
    return out

if __name__ == '__main__':
    zdir, out_csv = sys.argv[1], sys.argv[2]
    zips = sorted(glob.glob(os.path.join(zdir, 'data_Q*_20*.zip')))
    with ProcessPoolExecutor(max_workers=6) as ex:
        parts = list(ex.map(one_zip, zips))
    per_zip = pd.concat(parts)
    per_zip.to_csv(out_csv.replace('.csv', '_by_quarter.csv'))
    m = per_zip.groupby(level=0).agg(drive_days=('drive_days', 'sum'), failures=('failures', 'sum'),
                                     capacity_bytes=('capacity_bytes', 'max'))
    m['is_ssd'] = [any(t in s.upper() for t in SSD_TOKENS) for s in m.index]
    m['afr_pct'] = 100 * m.failures / (m.drive_days / 365.0)
    m.sort_values('drive_days', ascending=False).to_csv(out_csv)
    print('quarters:', [os.path.basename(z) for z in zips])
