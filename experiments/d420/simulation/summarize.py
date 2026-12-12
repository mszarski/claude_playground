from pathlib import Path
import statistics,json
a=Path("serial.log")
if a.exists():
 for row in a.read_text().splitlines():
    if row.startswith("SUMMARY"):
        _,name,data=row.split(' ',2)
        d=json.loads(data)
        print(name)
        for variant,v in d["medians"].items():print(variant,{k:round(q,4) for k,q in v.items()})
        print('speedup',round(d['speedup'],3))
    if row.startswith("BENCH_PASS"):print(row)
samples=set()
for name in ("base","tile_noise"):
 p=Path(f"{name}.noise.jsonl")
 if not p.exists(): continue
 d=[json.loads(l) for l in p.read_text().splitlines()]
 samples.update(x["samples_sha256"] for x in d)
 med=lambda f:round(statistics.median(f(j) for j in d),4)
 print(name,len(d),"wall",med(lambda j:j['wall']),"noise",med(lambda j:j['timings']['pings'][0]['stages']['noise']),"adc",med(lambda j:j['timings']['pings'][0]['stages']['adc']),"rss_MiB",med(lambda j:j['peak_rss_kb']/1024))
print(samples)
assert len(samples)<=1
