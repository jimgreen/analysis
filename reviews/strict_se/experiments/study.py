from base_probe import *
from secore.se_strict import _problem, solve_terminal
import secore.se_strict as st
for path in sys.argv[1:]:
    se,r=model(path)
    f,j,z,w,e,l,u=_problem(se,r,True)
    print('equality rows',e.sum(),len(e))
    steps=[]
    def trace(frame,event,arg):
        if frame.f_code.co_name=='solve_terminal' and event=='line' and frame.f_lineno==next_line:
            a=frame.f_locals
            steps.append((a['k'],a['correction'],a['last'],a['damping'],.5*w@(a['residual']**2)))
        return trace if frame.f_code.co_name=='solve_terminal' else None
    next_line=next(i for i,k in enumerate(open(st.__file__,encoding='utf8'),1) if 'if correction <=' in k)
    sys.settrace(trace)
    fit=solve_terminal(r.x,f,j,z,w,e,l,u,1e-8,80,nonlinear=True,curved=True)
    sys.settrace(None)
    print(steps[:6],steps[::15],steps[-3:])
    print('result',fit.reason,fit.correction,fit.equality)
