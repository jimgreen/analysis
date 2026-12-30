import sys, csv, collections
from pathlib import Path
out=Path(__file__).resolve().parent
old=out.parent/'strict_se'
sys.path.insert(0,str(old))
from base_probe import model, np
from secore import se_strict as st
a=list(csv.DictReader(open(old/'audit.csv',encoding='utf-8-sig')))
def compare(path):
 se,r=model(path)
 multi=se.multi_energy_estimate_result is not None
 est=se if multi else se._delegate() or se
 p=st._problem(est,r,multi)
 f,j,z,w,e,l,u=p
 print(path,r.iterations,r.objective,'eq',sum(e),flush=True)
 for curved,nonlinear in [(True,True),(True,False),(False,True)]:
    t=st.solve_terminal(r.x,*p,1e-8,200-r.iterations,nonlinear=nonlinear,curved=curved)
    res=z-f(t.x);h=j(t.x)
    dx,dual=st._step(h,res,w,e,t.x,l,u)
    i=np.argmax(abs(dx))
    print(curved,nonlinear,t.reason,t.steps,'corr',round(t.correction,11),'last',t.last_update,'dual',dual,'J',.5*w@(res**2),'eq',t.equality,'top',i,t.x[i],dx[i],flush=True)
if __name__=='__main__':
 for path in sys.argv[1:]:compare(path)
