"""Independent, read-only host simulator benchmark for a built Sonar Playground checkout.
Usage from repository root: PYTHONPATH=python python /path/sim_bench.py
Optionally pass --cache-so /path/to/second/_gpusonar*.so to exercise the FFT comparison too.
"""
import argparse, gc, hashlib, importlib.util, json, os, resource, statistics, subprocess, sys, time
from pathlib import Path

def run_child(variant,scene,pings,cache_so):
    os.environ["GPUSONAR_SIM_TIMINGS"]="1"
    if variant == "cached_fft":
        spec = importlib.util.spec_from_file_location("gpusonar._gpusonar", cache_so)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name]=mod
        spec.loader.exec_module(mod)
    import numpy as np
    import gpusonar as gs
    from gpusonar.sim import receiver
    from gpusonar.sim.simulator import run_scenario
    if variant=="cached_fft":
        assert Path(gs.core.__file__).resolve()==Path(cache_so).resolve()
    reference=receiver.quantise
    used=0
    def tiled(x,bits,full_scale):
        nonlocal used
        if not (x.dtype==np.float32 and x.flags.c_contiguous and type(full_scale) is float and
                1e-25 < full_scale < 1e25 and type(bits) is int and 1 <= bits <= 24):
            return reference(x,bits,full_scale)
        used+=1
        step=full_scale/2.0**(bits-1)
        lo,hi=-(2**(bits-1)), 2**(bits-1)-1
        out=np.empty_like(x)
        dst,src=out.ravel(),x.ravel()
        for i in range(0,src.size,65536):
            a=dst[i:i+65536]
            np.divide(src[i:i+65536],step,out=a)
            np.rint(a,out=a)
            np.clip(a,lo,hi,out=a)
            np.multiply(a,step,out=a)
        return out,step
    if variant=="tiled_adc":
        rng=np.random.default_rng(123)
        for b in (1,8,12,16,20,24):
            for fs in (1.,2.5,0.019):
                d=fs/2**(b-1)
                x=(rng.standard_normal((3,65537))*fs).astype("f4")
                x[0,:12]=[-np.inf,-fs,-1.5*d,-d,-.5*d,-0.,0.,.5*d,d,1.5*d,fs,np.inf]
                src=x.copy()
                y,s=reference(x,b,fs)
                z,t=tiled(x,b,fs)
                assert s==t and y.tobytes()==z.tobytes() and x.tobytes()==src.tobytes()
        del x,y,z,src
        receiver.quantise=tiled
        used=0
    rows=[]
    for idx in range(pings+1):
        gc.collect()
        gs.core.sim_reverb_profile(True)
        start=time.perf_counter()
        sim=run_scenario(scene,overrides={"pings":{"count":1}},engine="cpp")
        elapsed=time.perf_counter()-start
        record=sim.records[0]
        s=record.samples
        assert gs.validate(record).ok and len(sim.records)==1
        a=s.array
        sample_hash=hashlib.sha256(a).hexdigest()
        ping=sim.timings["pings"][0]
        p=gs.core.sim_reverb_profile(True)
        rows.append(dict(variant=variant,scene=scene,wall=elapsed,ping=ping["wall_s"],
            adc=ping["stages"].get("adc",0),transform=p["transform"],finish=p["finish"],
            steer=p["steer"],shape=list(a.shape),dtype=str(a.dtype),storage=str(s.storage),
            scale=s.storage_scale,hash=sample_hash,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
        del sim,record,s,a
    if variant=="tiled_adc": assert used==pings+1
    print("CHILD "+json.dumps(rows),flush=True)

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--cache-so")
    ap.add_argument("--child",nargs=2)
    ap.add_argument("--pings",type=int,default=2)
    ap.add_argument("--rounds",type=int,default=2)
    ap.add_argument("--only",choices=("adc","fft","both"),default="adc")
    args=ap.parse_args()
    if args.child:
        run_child(*args.child,args.pings,args.cache_so)
        sys.exit(0)
    assert args.pings>0 and args.rounds>0 and __debug__
    scenarios=[]
    if args.only!="fft": scenarios+=[("tiled_adc",s) for s in ("point_grid_flank_32","point_grid_fls_300k")]
    if args.only!="adc":
        assert args.cache_so and Path(args.cache_so).is_file()
        scenarios+=[("cached_fft",s) for s in ("fls_120k_cluttered_seabed","fls_120k_thermocline_iso")]
    t0=time.perf_counter()
    for candidate,scene in scenarios:
        ref=None
        results={"base":[],candidate:[]}
        for i in range(args.rounds):
            order=list(results)
            if i%2:order.reverse()
            for v in order:
                cmd=[sys.executable,"-B",str(Path(__file__).resolve()),"--child",v,scene,"--pings",str(args.pings)]
                if args.cache_so:cmd+=["--cache-so",args.cache_so]
                txt=subprocess.check_output(cmd,text=True)
                rows=json.loads(next(l[6:] for l in txt.splitlines() if l.startswith("CHILD ")))
                for r in rows:
                    key=[r[k] for k in ("shape","dtype","storage","scale","hash")]
                    if ref is None:ref=key
                    assert key==ref,(scene,v,key,ref)
                print("RUN",scene,v,i,json.dumps(rows),flush=True)
                results[v].extend(rows[1:])
        medians={v:{k:statistics.median(r[k] for r in rows) for k in ("wall","ping","adc","transform","finish","steer","peak_kib")} for v,rows in results.items()}
        print("SUMMARY",scene,json.dumps(dict(medians=medians,speedup=medians["base"]["wall"]/medians[candidate]["wall"],samples=ref,runs_per_variant=len(results[candidate]))),flush=True)
    print("BENCH_PASS wall_seconds",time.perf_counter()-t0,flush=True)
