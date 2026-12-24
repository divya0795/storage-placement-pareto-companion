"""Sample 100 volumes per trace (seed 4002) among files of at most 500 MB, write
traces/sample_manifest.json (a copy is in data/sample_manifest.json) and download them.

Usage (from the same working folder, after list_trace_keys.py): python fetch_traces.py
"""
import json, random, os, urllib.request, sys
r=json.load(open('traces/s3_listing.json'))
CAP=500e6; N=100
manifest={}
for p,name in [('cache_dataset_oracleGeneral/2020_alibabaBlock/','alibaba'),('cache_dataset_oracleGeneral/2020_tencentBlock/','tencent')]:
    files=[(k,s) for k,s in r[p] if k.endswith('.zst')]
    elig=[(k,s) for k,s in files if s<=CAP]
    rng=random.Random(4002)
    pick=sorted(rng.sample(elig,N))
    manifest[name]={'population':len(files),'excluded_over_cap':len(files)-len(elig),'cap_bytes':CAP,'seed':4002,
                    'picked':[{'key':k,'bytes':s} for k,s in pick],'total_bytes':sum(s for k,s in pick)}
    print(name,len(files),'excluded',len(files)-len(elig),'download MB',sum(s for k,s in pick)/1e6)
json.dump(manifest,open('traces/sample_manifest.json','w'),indent=1)
for name,m in manifest.items():
    d=f'traces/{name}'; os.makedirs(d,exist_ok=True)
    for e in m['picked']:
        fn=os.path.join(d,os.path.basename(e['key']))
        if os.path.exists(fn) and os.path.getsize(fn)==e['bytes']: continue
        urllib.request.urlretrieve('https://cache-datasets.s3.amazonaws.com/'+e['key'],fn)
    print('done',name,flush=True)
