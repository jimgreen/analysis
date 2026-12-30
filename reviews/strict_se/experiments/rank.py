from base_probe import *
from secore.se_strict import _problem
from scipy.sparse.csgraph import structural_rank as rank,maximum_bipartite_matching
for path in sys.argv[1:]:
 se,r=model(path)
 multi=se.multi_energy_estimate_result is not None
 f,j,z,w,e,l,u=_problem(se if multi else se._delegate() or se,r,multi)
 h=j(r.x).copy().tocsr();h.eliminate_zeros()
 c=h[e];t=r.measurement_table
 print(path,h.shape,rank(h),c.shape,rank(c),collections.Counter(t.meas_type[e]),vars(t).keys() if hasattr(t,'__dict__') else dir(t)[:15])
 print('empty',sum(c.getnnz(axis=1)==0),'matching misses',np.where(maximum_bipartite_matching(c,perm_type='column')<0)[0][:12])
 print('empty cols',np.where(maximum_bipartite_matching(h,perm_type='row')<0)[0][:10])
 print('row sums',np.max(abs(np.asarray(c.sum(axis=0)))),collections.Counter(c.getnnz(axis=0)).most_common(6))
