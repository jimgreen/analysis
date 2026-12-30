"""Separate precision, systematic offsets and the influence of priors."""
import json
from time import perf_counter

import numpy as np
from scipy.sparse import eye
from scipy.sparse.linalg import spsolve

from secore.se_reliability import review_linearized
from test_round82_boundary_transfer_noise import noisy_design


def noise_model():
    rng = np.random.default_rng(84)
    for rho in (0., .5, .9, .99):
        c = np.array([[1., rho], [rho, 1.]])
        samples = rng.standard_normal((20000, 2)) @ np.linalg.cholesky(c).T
        average = samples.mean(axis=1)
        for model, corr in [("independent", ()), ("correlated", [([0, 1], c)])]:
            fit = review_linearized(np.ones((2, 1)), np.ones(2), [0.], [1., 1.],
                                    noise_scale=1., correlations=corr).fit
            std = fit.uncertainty.std_error[0]
            width = fit.uncertainty.half_width[0]
            coverage = np.mean(abs(average) <= width)
            if model == "correlated":
                assert abs(std-np.sqrt((1.+rho)/2.)) < 1.e-12 and abs(coverage-.95) < .01
            print(json.dumps(dict(model=model, rho=rho, samples=len(samples), std_error=std,
                                  half_width=width, coverage=coverage)), flush=True)


def weak_case(n):
    sigma, eps, tau = 1.e-4, 1.e-10, .05
    h, w, y, t = noisy_design(n, eps, sigma)
    # Deliberately choose both an informative prior and a misspecified prior.
    for label, mean in [("free", None), ("near", [.45, -.18, .30]), ("zero", [0., 0., 0.])]:
        opts = {} if mean is None else dict(prior_mean=np.tile(mean, n), prior_std=tau)
        start = perf_counter()
        report = review_linearized(h, w, np.zeros_like(t), y, noise_scale=sigma, **opts)
        elapsed = perf_counter()-start
        fit = report.fit
        assert fit.x is not None and report.data_rank == len(t)
        u = fit.uncertainty
        ref_error = None
        if mean is not None:
            # Only the regularized normal matrix has adequate precision here.
            alpha = (sigma/tau)**2
            g = h.T @ h.multiply(w[:, None]) + alpha*eye(len(t), format="csc")
            ref = spsolve(g, h.T @ (w*y) + alpha*opts["prior_mean"])
            ref_error = max(abs(fit.x-ref))
            assert ref_error < 1.e-7
        delta = abs(fit.x-t)
        assert report.data_only.status == "weak"
        if label == "near":
            assert not np.any(delta > u.half_width)
        if label == "zero":
            assert np.all(delta > u.half_width)
        print(json.dumps(dict(model=label, states=len(t), eps=eps, noise=sigma,
                              data_rank=report.data_rank, prior_count=report.prior_count,
                              status=fit.status, method=u.method, max_state_error=max(delta),
                              data_only_error=max(abs(report.data_only.x-t)),
                              prior_variance_reduction_min=min(report.prior_variance_reduction),
                              max_half_width=max(u.half_width), outside=int(sum(delta>u.half_width)),
                              reference_error=ref_error, seconds=elapsed)), flush=True)


if __name__ == "__main__":
    noise_model()
    for count in (1, 256, 10000):
        weak_case(count)
