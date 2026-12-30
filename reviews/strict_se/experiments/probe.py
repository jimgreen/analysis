import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"se_full"))
from check import *
from scipy.sparse.linalg import spsolve
import collections
def model(path):
    m=base/path
    p=params.with_overrides(strict_terminal=True,flat_start=True,max_iter=200,tol=1e-8,max_remove=100,enable_measurement_prefilter=True)
    se=HybridStateEstimator(e_file=m.with_name('model.e'),meas_file=m,parameters=p)
    se.run(remove_bad_data=int(m.name[-1])>=(4 if 'scenarios' in m.parts else 5),verbose=False)
    raw=se.multi_energy_estimate_result or se.estimate_result
    return se,raw
if __name__=='__main__':
 for path in ['ac_grid/ieee9_wscc/model.meas_5','dc_grid/dc_cigre_b4_full/model.meas_1','water_net/anytown_22/scenarios/sc1_heavy_load/model.meas_4','heat_net/dhn_3g_ls_22/model.meas_2','acdc_grid/veragrid_10bus_hvdc/model.meas_5','gas_net/gaslib_40/scenarios/sc3_n1_contingency/model.meas_4','ies_egh/egh_e300_g135_h225_660/scenarios/sc3_n1_contingency/model.meas_3']:
    se,r=model(path); t=r.measurement_table
    print(path,r.strict_reason,r.strict_step,r.iterations,r.max_correction,r.objective,r.projection_eq_error, type(r.measurements),type(r.measurement_plan_tables))
    continue
    if se.multi_energy_estimate_result:
        a=se._multi_energy_measurement_table
        print(a.idx[:6],a.idx[-6:],t.idx[-6:],len(set(a.idx)));rows=np.searchsorted(a.idx,t.idx)
        print('index',np.array_equal(a.idx,np.arange(1,len(a.idx)+1)),np.array_equal(a.meas_type_code[rows],t.meas_type_code), 'table',np.max(abs(t.value-r.z_est-r.residual)))
        h=se._multi_energy_jacobian_sparse(r.x)[rows];z=se._evaluate_multi_energy(r.x)[rows]
    else:
        e=se._delegate() or se
        h=e.jacobian_sparse(r.x,r.measurement_plan_tables);z=e.evaluate(r.x,r.measurement_plan_tables)
    w=t.weight
    print('H',h.shape,'delta z',np.max(abs(r.z_est-z)),'Hdiff',np.max(abs(h-r.H)) if r.H is not None else None,'J',.5*w@((t.value-z)**2))
    print('terms',[(k,round(w[t.meas_type==k].max(),5),np.max(abs(r.residual[t.meas_type==k])).round(6)) for k in set(t.meas_type) if w[t.meas_type==k].max()>=1e4])
    print('GN',np.max(abs(spsolve(h.T@h.multiply(w[:,None]),h.T@(w*(t.value-z))))))
