import gpusonar as gs
from gpusonar.sim.simulator import run_scenario
import resource, json, hashlib, time, sys, os
for scene in sys.argv[1:]:
    start = time.perf_counter()
    result=run_scenario(scene,overrides={'pings':{'count':1}},engine='cpp')
    wall = time.perf_counter()-start
    arr=result.records[0].samples.array
    print(json.dumps({'scene':scene, 'timings':result.timings,'reverb':gs.core.sim_reverb_profile(True),'shape':arr.shape,'samples_sha256':hashlib.sha256(arr).hexdigest(),'peak_rss_kb':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'wall':wall}))
    del arr,result
