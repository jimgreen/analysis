"""Refit generated examples and selected states on unchanged benchmark networks."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from se_scan import CASES, ROOT, HybridStateEstimator, _strict_params
from secore.se_reliability import review_estimate
from test_se_consistency import SE_PARAMS, _generate_ac_case, _generate_dc_case, _generate_hybrid_case


def check(case, result, scale):
    x = result.x.copy()
    w = result.measurement_table.weight.copy()
    n = x.size
    ids = [0, n//4, n//2, 3*n//4, n-1] if n > 256 else np.arange(n)
    start = perf_counter()
    r = review_estimate(result, noise_scale=1., pseudo_scale=scale, states=ids)
    elapsed = perf_counter()-start
    np.testing.assert_array_equal(result.x, x)
    np.testing.assert_array_equal(result.measurement_table.weight, w)
    fit = r.fit
    assert fit.status == "ok" and fit.uncertainty.rank == n and fit.x is not None
    if scale == 1.:
        assert max(abs(fit.x-x)) < 1.e-7
    assert r.data_rank == n-int(case in ("dc", "hybrid"))
    diff = max(abs(fit.x-x)) if fit.x is not None else None
    shift = max(abs(r.pseudo_shift)) if np.isfinite(r.pseudo_shift).all() else None
    print(json.dumps(dict(case=case, states=n, measured=len(result.residual),
                          scale=scale, pseudo_count=r.pseudo_count, data_rank=r.data_rank,
                          data_status=r.without_pseudo.status, status=fit.status,
                          rank=fit.uncertainty.rank, method=fit.uncertainty.method,
                          change=diff, shift=shift, reduction=max(r.pseudo_variance_reduction),
                          seconds=elapsed)), flush=True)


if __name__ == "__main__":
    with TemporaryDirectory() as d:
        for case, gen in [("ac", _generate_ac_case), ("dc", _generate_dc_case),
                          ("hybrid", lambda n, f: _generate_hybrid_case(n, n, f))]:
            result = HybridStateEstimator(*gen(4, Path(d)), parameters=SE_PARAMS).estimate()
            for k in (1., 10.):
                check(case, result, k)
    for case in CASES:
        path = ROOT / case / "model.e"
        result = HybridStateEstimator(path, path.with_suffix(".meas_1"),
                    parameters=_strict_params(60).with_overrides(max_iter=45)).estimate()
        check(case, result, 1.)
