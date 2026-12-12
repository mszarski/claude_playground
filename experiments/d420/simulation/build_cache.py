import subprocess as sp,shlex,sys
from pathlib import Path
root=Path.cwd()
build=(root/'../perf-build').resolve()
ninja=(root/'../host/bin/ninja').resolve()
lines=sp.check_output([str(ninja),'-t','commands','_gpusonar'],cwd=build,text=True).splitlines()
objects=[]
for stem in ('fft','conv_seabed','passive_stream'):
 cmd=shlex.split(next(x for x in lines if x.endswith('/src/'+stem+'.cpp') and ' -c ' in x))
 obj=str(root/(stem+'.o'))
 args=cmd[:cmd.index('-MD')] + ['-DPOCKETFFT_CACHE_SIZE=4','-o',obj,'-c',cmd[-1]]
 print('compiling',stem,flush=True)
 sp.run(args,check=True)
 objects.append(obj)
link=shlex.split(lines[-1].split(' && ')[1])
out=link.index('-o')+1
module=root/Path(link[out]).name
link[out]=str(module)
link=[a.replace('-flto=auto','-flto=2') if not a.startswith('libs/') and not a.startswith('python/') else str(build/a) for a in link if not a.startswith('-Wl,--dependency-file=')]
print('linking',module,flush=True)
link[1:1]=objects
sp.run(link,check=True)
