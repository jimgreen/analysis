"""Structural rank bound for the retained measurement plan without fill-in pseudo rows."""
from base_probe import *
from model.meas_model import MEAS_TYPE_CODES, measurement_table_status_code, MEAS_STATUS_PSEUDO
from scipy.sparse.csgraph import structural_rank
physical = set("P_BALANCE Q_BALANCE FLOW_BALANCE P_LOSS_BALANCE TS_BALANCE TR_BALANCE H_BALANCE PIPE_LAW REG_LAW ENERGY_BALANCE T1_CONTROL COUPLING_STATE_PRIOR".split())
for path in sys.argv[1:]:
    se,r = model(path)
    est = se._delegate() or se
    from secore.se_strict import _problem
    h = _problem(est,r,False)[1](r.x).tocsr()
    t = r.measurement_table
    fill = (measurement_table_status_code(t)==MEAS_STATUS_PSEUDO) & ~np.isin(t.meas_type_code, [MEAS_TYPE_CODES[k] for k in physical if k in MEAS_TYPE_CODES])
    # Retain even stored zeros, an optimistic structural rank bound.
    active = t.valid & (t.weight>0)
    a = h[active & ~fill]
    rank = structural_rank(a)
    print(path,h.shape,'physical+real',a.shape,'pseudo',sum(active & fill),'rank',rank,'deficit',h.shape[1]-rank)

