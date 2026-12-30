"""Check the one-coordinate optimum of unconstrained generator states, including actual WLS cost."""
import inspect
import sys
from scan import ROOT, HybridStateEstimator
from test_round65_v17_19_math_and_speed import _strict_params
from model.meas_model import measurement_from_table_row
import numpy as np

def probe(case,sc,num,trace=False, steps=45):
    folder = ROOT/"ac_grid"/case/"scenarios"/sc
    a = HybridStateEstimator(folder/"model.e",folder/f"model.meas_{num}",
                             parameters=_strict_params(60).with_overrides(max_iter=steps))
    e = a._delegate()
    src, start = inspect.getsourcelines(e.estimate)
    checks = {i for i,line in enumerate(src,start) if line.strip() == "converged = True"}
    def watch(frame,event,arg):
        if frame.f_code is not e.estimate.__code__:
            return None
        if event=="line" and frame.f_lineno in checks:
            print("stop",frame.f_lineno,{k:v for k,v in frame.f_locals.items() if k in (
                "iteration","objective","max_correction","practically_converged","damped_kkt_stagnation_ok",
                "cur_rhs_inf","step_damping","used_frozen_step","force_lm_damping","prev_rms_correction",
                "va_max_correction","objective_change","weak_valley_converged","aux_ok_bk")})
        return watch
    old = sys.gettrace()
    if trace:
        sys.settrace(watch)
    try:
        r = e.estimate()
    finally:
        sys.settrace(old)
    H = r.H
    t = r.measurement_table
    diag = H.power(2).T @ t.weight
    grad = H.T @ (t.weight*r.residual)
    state = np.arange(e.base_gen_p,e.base_gen_q)
    i = state[np.argmax(np.abs(grad[state])/np.maximum(diag[state],1))]
    step = grad[i]/diag[i]
    y = r.x.copy()
    y[i] += step
    residual = t.value - e.evaluate(y)
    cost = 0.5*np.dot(residual*t.weight, residual)
    col = H.getcol(i).tocoo()
    print(case,steps,"converged",r.converged,r.iterations,r.max_correction,"initial cost",r.objective,"new cost",cost)
    print("state",e.state_labels[i],"initial",r.x[i],"delta",step,"reduction",r.objective-cost,
          "predicted",0.5*grad[i]*step,"error",abs(cost-r.objective+0.5*grad[i]*step))
    for row in col.row:
        print(measurement_from_table_row(t,row),r.residual[row],residual[row])
    if case == 'activsg10k':
        # The voltage floor is a kink. Check one-sided derivatives as well as the symmetric one.
        d = np.random.default_rng(72).uniform(-1,1,len(y))
        row = np.flatnonzero(t.idx==86194)[0]
        h = 1.e-7
        print("V min",min(r.x[e.n_angle:e.base_switch_re]),"analytic",(H@d)[row],
              "forward",(e.evaluate(r.x+h*d)[row]-r.z_est[row])/h,
              "backward",(r.z_est[row]-e.evaluate(r.x-h*d)[row])/h)
    return r, step, cost

if __name__ == "__main__":
    for label,mode,n in [("case13659_pegase","sc2_light_reverse",3), ("activsg10k","sc4_boundary_shift",4)]:
        probe(label,mode,n,trace=True,steps=200)
