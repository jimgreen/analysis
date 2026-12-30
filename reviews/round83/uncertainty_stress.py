"""Verify linked-block marginals against an independent 3-column recursion."""
import json
from time import perf_counter
import numpy as np

from secore.se_math import NormalEquationSolver, observability_rank_details, refine_weighted_step
from secore.se_uncertainty import linearized_uncertainty
from test_round82_boundary_transfer_noise import noisy_design


def reference_std(n, eps, sigma):
    # Before mixing the states, each independent block has this covariance.
    g = np.sqrt([2., 4., 1., 8.])[:, None] * np.array(
        [[1.,2.,0.], [0.,3.,1.], [1.,5.,1.+eps], [1.,5.,1.-eps]])
    left = np.linalg.pinv(g)
    inverse = np.array([[1.,0.,0.], [-.125,1.,0.], [.125**2,-.125,1.]])
    root = inverse @ left
    inside = np.sum(root**2, axis=1)
    propagated = (.125*inverse[:, 0])**2
    previous = 0.
    variance = np.empty((n, 3))
    for j in range(n):
        variance[j] = inside + previous*propagated
        previous = variance[j, 2]
    return sigma*np.sqrt(variance.ravel())


def check(n, eps):
    sigma = 1.e-4
    h, w, y, truth = noisy_design(n, eps, sigma)
    raw, _ = NormalEquationSolver().solve(h.T @ h.multiply(w[:, None]), h.T @ (w*y),
                                          return_factor_diag=False)
    x = refine_weighted_step(h, w, y, raw)
    rank, missing, *_ = observability_rank_details(h, len(x))
    start = perf_counter()
    r = linearized_uncertainty(h, w, x, noise_scale=sigma)
    dt = perf_counter()-start
    expected = reference_std(n, eps, sigma)
    error = np.max(np.abs(r.std_error/expected-1.))
    assert rank == r.rank == len(x) and missing == 0
    assert error < 3.e-4
    assert not r.within_precision(.01).any()
    if eps <= 1.e-8:
        assert r.status == "weak"
    print(json.dumps(dict(states=len(x), rows=h.shape[0], eps=eps, noise_scale=sigma,
                          rank=rank, method=r.method, status=r.status, response=r.response,
                          relative_response=r.relative_response, std_min=min(r.std_error),
                          std_max=max(r.std_error), max_std_relative_error=error,
                          max_half_width=max(r.half_width), accepted_step=x is not raw,
                          state_error=max(abs(x-truth)), seconds=dt)), flush=True)


if __name__ == "__main__":
    for n in (1, 256, 1024, 10000):
        for eps in (1.e-6, 1.e-8, 1.e-10):
            check(n, eps)
