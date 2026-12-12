import sys, importlib.util, runpy
from pathlib import Path
ext=next(Path('/workspace/d420-perf/python/gpusonar').glob('_gpusonar*.so'))
spec=importlib.util.spec_from_file_location('gpusonar._gpusonar',ext)
obj=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=obj
spec.loader.exec_module(obj)
if sys.argv[1]=='direct':
 d=runpy.run_path('tests/python/test_receiver_blocks.py')
 for name,f in d.items():
    if name.startswith('test_'):
        print(name,flush=True)
        f()
 print('direct checks passed')
else:
 sys.argv=sys.argv[1:]
 runpy.run_path(sys.argv[0],run_name='__main__')
