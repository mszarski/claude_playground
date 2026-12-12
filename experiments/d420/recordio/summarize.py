import statistics as st, pathlib as p
def summarize(path, flag, metrics):
    print(path)
    data={}
    for line in p.Path(path).read_text().splitlines():
        f=line.split()
        data.setdefault(f[0],[[],[]])[int(f[flag])].append([0]+list(map(float,f[1:])))
    for name,r in data.items():
        if not all(r): continue
        items=[]
        for i in metrics:
            a,b=[st.median(x[i] for x in v) for v in r]
            items.append(f'{a*1000:.2f}/{b*1000:.2f}ms {a/b:.2f}x' if i!=8 else f'file size {(b/a-1)*100:+.2f}%')
        print(name,*items)
summarize('runs.log',4,[5,6,7,8])
for path in ['read.log','sweep.log','rawread.log']:
    if p.Path(path).exists(): summarize(path,2,[3])
