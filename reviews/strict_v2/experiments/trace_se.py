from diag import *
import inspect
def probe(path):
    se,r=model(path)
    p=st._problem(se,r,True)
    f,j,z,w,e,l,u=p
    ret=st._pipe_retraction(se,r.measurement_table,j(r.x),l,u)
    for enable in [False, True]:
        vals=[]
        orig=st._step
        def capture(*args,**kwargs):
            step,dual=orig(*args,**kwargs)
            if len(args)==7:
                b=args[1]
                vals.append((max(abs(step)),max(abs(b[e]),default=0.),.5*w@(b*b)))
            return step,dual
        st._step=capture
        fit=st.solve_terminal(r.x,*p,1e-8,200-r.iterations,nonlinear=True,curved=True,retract=ret,newton=enable)
        st._step=orig
        print(path,enable,r.iterations,fit.reason,fit.steps,[(round(float(d),6),round(float(h),8),round(float(c),7)) for d,h,c in vals[:6]+vals[10::30]],flush=True)
for path in sys.argv[1:]:probe(path)
