"""Large electrical SE checks. Use the repository's round 65 strict defaults and a 45-step limit."""
from scan import ROOT, record, maxabs, HybridStateEstimator
from test_round65_v17_19_math_and_speed import _strict_params
from model.meas_model import MEAS_TYPE_NAMES, TableBackedMeasurementList
import numpy as np

CASES = (
    "dc_grid/dc_pegase2869", "acdc_grid/case3120sp_acdc", "ac_grid/case3375wp_polish",
    "ac_grid/activsg10k", "ac_grid/case19402_goc", "ac_grid/case13659_pegase",
)
SC = ("sc1_heavy_load", "sc2_light_reverse", "sc3_n1_contingency", "sc4_boundary_shift")


def evaluate_case(path, num, remove=False):
    a = HybridStateEstimator(path, path.with_suffix(f".meas_{num}"),
                             parameters=_strict_params(60).with_overrides(max_iter=45))
    if remove:
        a.run(remove_bad_data=True, result_mode="array")
        r = a.estimate_result
    else:
        r = a.estimate()
    x = r.x
    t = r.measurement_table
    m = TableBackedMeasurementList(t, normalized=True) if remove else None
    rng = np.random.default_rng(72)
    d = rng.uniform(-1, 1, x.size)
    z = a.evaluate(x, m)
    H = a.jacobian_sparse(x, m)
    hd = H @ d
    w = t.weight
    diag = np.asarray(H.power(2).T @ w)
    grad = np.asarray(H.T @ (w * r.residual))
    zerr = maxabs(z - r.z_est)
    herr = maxabs(hd - r.H @ d)
    assert np.isfinite(x).all() and np.isfinite(z).all() and np.isfinite(r.H.data).all()
    obj = float(0.5 * np.dot(w * r.residual, r.residual))
    data = dict(converged=bool(r.converged), n=int(x.size), m=int(t.idx.size), iter=int(r.iterations),
                rank=int(r.observability.rank), obs_m=int(r.observability.measurement_count),
                correction=float(r.max_correction), cost=float(r.objective),
                obj_rel=abs(obj-r.objective)/max(1,obj), z_error=zerr,
                residual_error=maxabs(t.value-z-r.residual), H_error=herr,
                scaled_gradient=maxabs(grad/np.maximum(1,diag)), min_diagonal=float(np.min(diag)),
                zero_columns=int(np.count_nonzero(diag == 0)), removed=len(getattr(a,"removed_bad_data",[])))
    # Current magnitudes at zero may not be differentiable. Keep these out of the smooth-row statistic.
    codes = t.meas_type_code
    smooth = np.ones(len(codes), dtype=bool)
    for code in np.unique(codes):
        if MEAS_TYPE_NAMES[int(code)].startswith("I"):
            smooth[codes == code] = False
    errs = []
    for h in (1e-6, 1e-7):
        dp = (a.evaluate(x+h*d, m)-a.evaluate(x-h*d, m))/(2*h)
        errs.append(np.abs(dp-hd)/(1+np.abs(hd)))
    error = np.minimum(*errs)
    data["fd_smooth"] = maxabs(error[smooth])
    data["fd_current"] = maxabs(error[~smooth])
    data["fd_row"] = int(t.idx[np.argmax(error*smooth)])
    if r.gain is not None:
        expected = H.T @ (w * hd)
        data["gain_rel"] = maxabs(r.gain @ d - expected)/max(1,maxabs(expected))
    return data


def run(path, num, remove=False):
    if not (path / f"model.meas_{num}").is_file():
        record(path, lambda p: dict(meas=num, bdr=remove, status="missing"))
    else:
        record(path, lambda p: dict(meas=num, bdr=remove, **evaluate_case(p,num,remove)))


if __name__ == "__main__":
    for name in CASES:
        run(ROOT / name, 1)
    for name in CASES:
        for k, sc in enumerate(SC):
            run(ROOT / name / "scenarios" / sc, (1,3,1,4)[k])
    for name in CASES[:3]:
        run(ROOT / name / "scenarios" / SC[0], 2)
