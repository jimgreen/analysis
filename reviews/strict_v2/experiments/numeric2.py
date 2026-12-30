from diag import *
from run import run
def trace(frame,event,arg):
 if event=='return' and frame.f_code.co_name=='_step' and arg is not None and not np.isfinite(arg[0]).all():
    print([(k,np.nanmax(abs(v))) for k,v in frame.f_locals.items() if k in ['step','refined','defect','sol','lam','target','scale']],'factor' in frame.f_locals,flush=True)
 if False:
    print(frame.f_lineno,arg[:2],list(frame.f_locals)[-8:],flush=True)
 return trace if frame.f_code.co_name in ('_step','solve_terminal') else None
sys.settrace(trace)
print(run(('gas_net/schutterwald_gas_2559/scenarios/sc1_heavy_load/model.meas_2',2559)))

