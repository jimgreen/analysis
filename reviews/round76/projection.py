"""Record terminal projection without changing its inputs, outputs or the convergence decision."""
from unittest.mock import patch
import numpy as np
import secore.ac_se as ac
import secore.hybrid_electric_se as hybrid
from scan import record, ROOT, HybridStateEstimator, maxabs
from test_round65_v17_19_math_and_speed import _strict_params


def examine(path,num):
    calc = HybridStateEstimator(path,path.with_suffix(f".meas_{num}"),parameters=_strict_params(60))
    e = calc._delegate() or calc
    mod = ac if e is not calc else hybrid
    original = mod.run_equilibrated_alm_manifold_projection
    trace = []
    def capture(x,z,res,w,eq,*args,**kw):
        info = (x.copy(),res.copy(),eq.copy(),float(kw["tol_eq"]))
        ret = original(x,z,res,w,eq,*args,**kw)
        if ret[3]:
            trace.append((*info,ret[0].copy(),float(ret[4])))
        return ret
    with patch.object(mod,"run_equilibrated_alm_manifold_projection",capture):
        r = e.estimate()
    result = dict(meas=num,converged=bool(r.converged),iterations=int(r.iterations),calls=len(trace),
                  cost=r.objective,correction=r.max_correction)
    match = [row for row in trace if np.array_equal(row[4],r.x)]
    if not match:
        return result
    x0,res0,eq,tol,x,report = match[-1]
    t = r.measurement_table
    w = t.weight
    H = r.H
    grad = H.T @ (w*r.residual)
    diag = H.power(2).T @ w
    free = np.zeros(len(x),dtype=bool)
    a = calc._ac_sub_estimator if e is calc else e
    free[a.base_gen_p:a.base_gen_q] = True
    free[np.unique(H[eq].indices)] = False
    free &= diag>0
    idx = np.flatnonzero(free)
    result.update(free_gen_count=len(idx), eq_count=len(eq), eq_before=maxabs(res0[eq]),
                  eq_after=maxabs(r.residual[eq]), eq_tolerance=tol, eq_reported=report,
                  pre_cost=0.5*np.dot(w*res0,res0), last_update=maxabs(x-x0))
    if not idx.size:
        return result
    i = idx[np.argmax((grad[idx]**2)/diag[idx])]
    step = grad[i]/diag[i]
    y = x.copy()
    y[i] += step
    res = t.value-e.evaluate(y)
    cost = 0.5*np.dot(w*res,res)
    eq_change = maxabs(res[eq]-r.residual[eq])
    predicted = 0.5*step*grad[i]
    # Assert both the coordinate quadratic and invariance of the selected equality constraints.
    assert eq_change < 1e-10
    assert abs(r.objective-cost-predicted) < 1e-7*max(1,r.objective)
    # Only generator P and its bus balance have nonzero partials for this free column.
    g0 = H.getcol(i).T @ (w*res0)
    result.update(state=str(a.state_labels[i]),row_idx=[int(t.idx[j]) for j in H.getcol(i).nonzero()[0]],
                  eq_change=eq_change,step_before=float(g0[0]/diag[i]),step=step,drop=r.objective-cost)
    # A second, simultaneous check uses only columns with disjoint row support.
    # Verify the actual objective and the full residual vector on the hard rows.
    block = H[:, idx].tocsr()
    block.eliminate_zeros()
    if np.diff(block.indptr).max(initial=0) <= 1:
        y = x.copy()
        steps = grad[idx] / diag[idx]
        y[idx] += steps
        residual = t.value - e.evaluate(y)
        drop = r.objective - 0.5 * np.dot(w * residual, residual)
        assert maxabs(residual[eq] - r.residual[eq]) < 1e-10
        assert abs(drop - 0.5 * np.dot(steps, grad[idx])) < 1e-7 * max(1, r.objective)
        result.update(joint_drop=drop, joint_step_max=maxabs(steps),
                      joint_gt_0p01=int(np.count_nonzero(np.abs(steps) > 0.01)))
    return result


if __name__=="__main__":
    for case,sc,num in [
        ("ac_grid/case13659_pegase","sc2_light_reverse",3),
        ("acdc_grid/case3120sp_acdc","sc1_heavy_load",1),
        ("acdc_grid/case3120sp_acdc","sc4_boundary_shift",4),
        ("ac_grid/case3375wp_polish","sc4_boundary_shift",4),
        ("ac_grid/activsg10k","sc4_boundary_shift",4),
        ("ac_grid/case19402_goc","sc4_boundary_shift",4),
        ("ac_grid/case13659_pegase","sc4_boundary_shift",4),
    ]:
        record(ROOT/case/"scenarios"/sc,examine,num)
