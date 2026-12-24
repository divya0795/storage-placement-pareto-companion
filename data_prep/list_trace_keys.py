"""List the per-volume oracleGeneral files of the 2020 Alibaba and Tencent block traces in
the public libCacheSim bucket (s3://cache-datasets) and their sizes.

Usage (from a working folder): python list_trace_keys.py   -> traces/s3_listing.json
"""
import sys, urllib.request, urllib.parse, re, json
def list_prefix(prefix):
    out=[]; tok=None
    while True:
        q={'list-type':'2','prefix':prefix,'max-keys':'1000'}
        if tok: q['continuation-token']=tok
        url='https://cache-datasets.s3.amazonaws.com/?'+urllib.parse.urlencode(q)
        x=urllib.request.urlopen(url,timeout=60).read().decode()
        for k,s in re.findall(r'<Key>([^<]*)</Key>.*?<Size>(\d+)</Size>', x):
            out.append((k,int(s)))
        m=re.search(r'<NextContinuationToken>([^<]*)</NextContinuationToken>',x)
        if not m: break
        tok=m.group(1)
    return out
res={}
for p in ['cache_dataset_oracleGeneral/2020_alibabaBlock/','cache_dataset_oracleGeneral/2020_tencentBlock/']:
    res[p]=list_prefix(p)
    print(p,len(res[p]))
json.dump(res,open('traces/s3_listing.json','w'),indent=0)
