"""Selected marginal intervals and final weights in the local SE benchmark cases."""
from time import perf_counter
import json
import numpy as np

from se_scan import CASES, ROOT, _strict_params, HybridStateEstimator
from secore.se_uncertainty import estimate_uncertainty


if __name__ == "__main__":
    for case in CASES:
        path = ROOT / case / "model.e"
        estimator = HybridStateEstimator(path, path.with_suffix(".meas_1"),
                                          parameters=_strict_params(60).with_overrides(max_iter=45))
        result = estimator.estimate()
        n = result.x.size
        idx = [0, n//4, n//2, 3*n//4, n-1]
        start = perf_counter()
        r = estimate_uncertainty(result, states=idx)
        seconds = perf_counter()-start
        assert r.rank == n and np.isfinite(r.std_error).all(), (case, r.status)
        print(json.dumps(dict(case=case, states=n, measurements=len(result.residual),
                              method=r.method, status=r.status, rank=r.rank, dof=r.dof,
                              pseudo_count=r.pseudo_count, noise_scale=r.noise_scale,
                              response=r.response, relative_response=r.relative_response,
                              indices=idx, estimates=result.x[idx].tolist(),
                              std_error=r.std_error.tolist(), lower=r.lower.tolist(),
                              upper=r.upper.tolist(), half_width=r.half_width.tolist(), seconds=seconds,
                              dominant_indices=(np.argsort(-np.abs(r.direction))[:5].tolist()
                                                if r.direction is not None else []))), flush=True)
