from baseline import *
original=st.certify_terminal
def probe(est,result,**kw):
 print('seed',est.tol,est.max_iter,result.iterations,result.total_iterations,flush=True)
 if est.tol==1e-8:
    est.max_iter=300
 return original(est,result,**kw)
st.certify_terminal=probe
p='ac_grid/case13659_pegase/scenarios/sc3_n1_contingency/model.meas_2'
s=HybridStateEstimator if False else __import__('secore.hybrid_se',fromlist=['HybridStateEstimator']).HybridStateEstimator
m=base/p
se=s(e_file=m.with_name('model.e'),meas_file=m,parameters=params.with_overrides(strict_terminal=True,tol=1e-8,flat_start=True,max_iter=200,max_remove=30,enable_measurement_prefilter=True))
(se._delegate() or se)._strict_terminal_tol=1e-5
se.run(remove_bad_data=False,verbose=False)
r=se.estimate_result;print(r.strict_reason,r.iterations,r.strict_step,r.strict_eq)
