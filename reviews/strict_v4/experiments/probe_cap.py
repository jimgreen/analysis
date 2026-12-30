from baseline import *
from secore.ac_se import ACStateEstimator
orig=ACStateEstimator.estimate
def estimate(self,*args,**kw):
    print('start',self.max_iter,kw.get('_max_iter_cap'),getattr(self,'_in_ac_pseudo_homotopy',False),flush=True)
    r=orig(self,*args,**kw)
    print('end',self.max_iter,kw.get('_max_iter_cap'),r.iterations,r.converged,flush=True)
    return r
ACStateEstimator.estimate=estimate
print(run(('ac_grid/activsg10k/scenarios/sc1_heavy_load/model.meas_2',10000)))
