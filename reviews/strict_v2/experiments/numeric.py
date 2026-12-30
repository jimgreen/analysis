from diag import *
from run import run
def trace(frame,event,arg):
 if event=='exception' and frame.f_code.co_name=='_step':
    print(frame.f_lineno,arg[:2],list(frame.f_locals)[-8:],flush=True)
 return trace if frame.f_code.co_name in ('_step','solve_terminal') else None
sys.settrace(trace)
print(run(('gas_net/schutterwald_gas_2559/scenarios/sc1_heavy_load/model.meas_2',2559)))
