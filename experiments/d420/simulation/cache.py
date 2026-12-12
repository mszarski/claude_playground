from pathlib import Path
import sys, importlib.util, runpy
if sys.argv[1]=='cache':
    spec=importlib.util.spec_from_file_location('gpusonar._gpusonar', next(Path.cwd().glob('_gpusonar*.so')))
    mod=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=mod
    spec.loader.exec_module(mod)
import gpusonar as gs
print(gs.core.__file__,file=sys.stderr)
sys.argv=sys.argv[1:]
runpy.run_path('bench.py',run_name='__main__')
