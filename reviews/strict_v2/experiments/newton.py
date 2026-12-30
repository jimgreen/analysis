from diag import *
from scipy.sparse.linalg import LinearOperator,gmres
def newton(x,h,b,w,e,l,u,j):
    reuse=[]
    dx,dual=st._step(h,b,w,e,x,l,u,reuse=reuse)
    # Test prototype only: extract the scaled factor and multipliers from the closure.
    import inspect
    v=inspect.getclosurevars(reuse[0]).nonlocals
    free=v['free'];scale=v['scale'];solve=v['solve']
    rhs=np.r_[np.asarray(v['a'].T@(np.sqrt(w[~e])*b[~e]))[free],b[e][v['use']]/v['norm'][v['use']]]
    lam=solve(rhs)[free.sum():]/v['norm'][v['use']]
    wr=w*(b-h@dx)
    wr[e]=0;wr[np.flatnonzero(e)[v['use']]]=-lam
    def op(d):
        eps=2e-5/max(abs(d))
        a1=j(x+eps*d).T@wr
        a2=j(x-eps*d).T@wr
        g=(a1-a2)/ (2*eps)
        y=np.zeros_like(d)
        y[free]=solve(np.r_[(scale*g)[free],np.zeros(len(lam))])[:free.sum()]
        return d-scale*y
    step,info=gmres(LinearOperator((len(x),len(x)),matvec=op,dtype=float),dx,rtol=1e-5,restart=15,maxiter=1)
    return dx,step,dual,info
def attempt(path):
 se,r=model(path)
 multi=se.multi_energy_estimate_result is not None
 est=se if multi else se._delegate() or se
 f,j,z,w,e,l,u=st._problem(est,r,multi)
 x=r.x.copy()
 print(path,r.iterations,r.objective,flush=True)
 for i in range(16):
    b=z-f(x);h=j(x).copy()
    dx,d,dual,info=newton(x,h,b,w,e,l,u,j)
    val=lambda b:.5*np.where(e,0,w)@(b*b)+(1+1.2*dual)*abs(b[e]).sum()
    if i<7 or i==15:print(i,max(abs(dx)),max(abs(d)),info,val(b),flush=True)
    if max(abs(dx))<1e-8:break
    for k in range(21):
        y=np.clip(x+(0.5**k)*d,l,u)
        if val(z-f(y))<=val(b)+1e-10 or max(abs(d))<1e-5:break
    x=y
if __name__=='__main__':
 for p in sys.argv[1:]:attempt(p)
