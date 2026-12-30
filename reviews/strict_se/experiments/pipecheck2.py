from base_probe import *
from secore.se_strict import _problem,_step,_pipe_retraction,solve_terminal
for path in sys.argv[1:]:
 se,r=model(path)
 f,j,z,w,e,l,u=p=_problem(se,r,True)
 fit=solve_terminal(r.x,*p,1e-8,200-r.iterations,nonlinear=True,curved=True,retract=_pipe_retraction(se,r.measurement_table,j(r.x),l,u))
 x=fit.x;h=j(x);b=z-f(x);dx,dual=_step(h,b,w,e,x,l,u)
 print(path,fit.steps,fit.correction,fit.last_update, .5*w@(b*b))
 for i in np.argsort(-abs(dx))[:4]:
    print(i,x[i],dx[i],[(t,round(float(h[n,i]),9),round(float(b[n]),9),float(w[n])) for n in h[:,i].nonzero()[0] for t in [r.measurement_table.meas_type[n]]][:8])

