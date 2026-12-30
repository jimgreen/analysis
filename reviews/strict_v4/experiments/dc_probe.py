from baseline import *
from secore.dc_se import DCStateEstimator
orig=DCStateEstimator.estimate
def estimate(self,*args,**kw):
    print('start',self.max_iter,kw.get('_max_iter_cap'),getattr(self,'_in_ac_pseudo_homotopy',False),flush=True)
    r=orig(self,*args,**kw)
    print('end',self.max_iter,kw.get('_max_iter_cap'),r.iterations,r.converged,flush=True)
    return r
DCStateEstimator.estimate=estimate
print(run(('dc_grid/dc_activsg500/scenarios/sc4_boundary_shift/model.meas_4',500)))

