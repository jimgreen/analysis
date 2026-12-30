from diag import *
from run import run
import concurrent.futures as cf, json
def trace(path):
 se,r=model(path)
 p=st._problem(se,r,True)
 f,j,z,w,e,l,u=p
 ret=st._pipe_retraction(se,r.measurement_table,j(r.x),l,u)
 vals=[]
 orig=st._step
 def capture(*args,**kwargs):
    step,dual=orig(*args,**kwargs)
    if len(args)==7:
        b=args[1]
        vals.append([float(max(abs(step))),float(max(abs(b[e]),default=0.)),float(.5*w@(b*b))])
    return step,dual
 st._step=capture
 try:
    budget=200-r.iterations
    fit=st.solve_terminal(r.x,*p,1e-8,budget,nonlinear=True,curved=True,retract=ret,restart_after=min(64,budget//2))
    return dict(path=path,reason=fit.reason,vals=vals)
 finally:st._step=orig
if __name__=='__main__':
 s={p.strip() for p in open('thermal.txt')}
 b={x['path']:x for x in map(json.loads,open('../strict_se/final.jsonl')) if x['path'] in s}
 jobs=[x['path'] for x in map(json.loads,open('fluid.jsonl')) if x['path'] in s and x['ok']!=b[x['path']]['ok']]
 with cf.ProcessPoolExecutor(6) as pool,open(out/'window.log','w') as f:
    for fut in cf.as_completed([pool.submit(trace,j) for j in jobs]):
        print(json.dumps(fut.result(),default=float),file=f,flush=True)
