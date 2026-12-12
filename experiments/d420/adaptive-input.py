from gpusonar.sim.simulator import run_scenario
import numpy as np,hashlib
s=run_scenario('flank_12km_ocean_front',overrides={'pings':{'count':1}}).records[0].environment.section
x=np.array([*s.range,*s.depth,*s.speed])
print('input',x.size,hashlib.sha256(x.tobytes()).hexdigest(),flush=True)
assert x.size==64066
x.tofile('/w/allwater.bin')
