from base_probe import *
from secore.se_strict import _problem, _step
for path in sys.argv[1:]:
    se,r=model(path)
    m=se.multi_energy_estimate_result is not None
    est=se if m else se._delegate() or se
    f,j,z,w,e,l,u=_problem(est,r,m)
    x=r.x.copy()
    h=j(x); b=z-f(x);dx,dual=_step(h,b,w,e,x,l,u)
    print(path,'eq/dual',np.max(abs(b[e]),initial=0),dual,'gn',np.max(abs(dx)),np.max(abs(h@dx)))
    print('z delta',np.max(abs(f(x)-r.z_est)), 'H diff', np.max(abs(h-r.H)))
    for k,v in se.fluid_estimators.items():
        sl=se.fluid_state_slices[k]
        print(k,[(v.state_labels[i],round(float(x[sl][i]),5),round(float(dx[sl][i]),6)) for i in np.argsort(-abs(dx[sl]))[:2]], 'ties',len(v._dead_end_zero_injection_ties()[0]))
    for i in np.argsort(-abs(dx))[:2]:
        print(i,[(t,float(h[n,i]),float(b[n]),float(w[n])) for n in h[:,i].nonzero()[0] for t in [r.measurement_table.meas_type[n]]][:10])
    print([(k,getattr(v,"_cur_solve_iter",None),v._mixed_active(),getattr(v,"_frozen_restore_mask",None) is None) for k,v in se.fluid_estimators.items()])
    for fac in (1e-7,):
        b2=z-f(np.clip(x+fac*dx,l,u))
        print(fac, 'soft',(w[~e]@(b2[~e]**2-b[~e]**2))/2,'eq',np.max(abs(b2[e]),initial=0),'deriv err',np.max(abs((b-b2)/fac-h@dx)))
