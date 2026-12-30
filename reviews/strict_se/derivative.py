from base_probe import *
from secore.se_strict import _problem
for path in sys.argv[1:]:
 se,r=model(path)
 f,j,z,w,e,l,u=p=_problem(se,r,True)
 x=r.x.copy();h=j(x).toarray(); b=z-f(x);t=r.measurement_table
 for eps in [1e-5,1e-7]:
    delta=eps*np.maximum(1,abs(x))
    g=np.column_stack([(f(x+a)-f(x-a))/(2*d) for a,d in zip(np.diag(delta),delta)])
    err=abs(g-h)/(1+abs(h)+abs(g))
    print(path,eps,err.max(),np.sum(err>1e-4))
    for i,k in list(zip(*np.where(err>1e-4)))[:6]:
        print(i,k,t.meas_type[i],x[k],b[i],w[i],g[i,k],h[i,k])
