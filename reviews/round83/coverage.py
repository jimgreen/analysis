"""Empirical marginal coverage for independent normal noise and a fixed Jacobian."""
import json
import numpy as np

from secore.se_uncertainty import linearized_uncertainty
from test_round82_boundary_transfer_noise import noisy_design


def run(eps, rng, samples=20000):
    # Replicate each block to give five residual degrees of freedom.
    h, w, _, truth = noisy_design(1, eps, 0.)
    a = np.tile(h.toarray(), (2, 1))
    w = np.tile(w, 2)
    sigma = 1e-4
    noise = sigma*rng.standard_normal((len(w), samples))/np.sqrt(w[:, None])
    weighted = np.sqrt(w[:, None])*a
    # Solve all simulated experiments by an independent thin QR.
    q, r = np.linalg.qr(weighted, mode="reduced")
    error = np.linalg.solve(r, q.T @ (np.sqrt(w[:, None])*noise))
    residual = noise-a @ error
    known = linearized_uncertainty(a, w, truth, noise_scale=sigma)
    fit = linearized_uncertainty(a, w, truth, residual=residual[:, 0])
    # Only the fitted scale changes when the design and weights are fixed.
    scales = np.linalg.norm(np.sqrt(w[:, None])*residual, axis=0)/np.sqrt(5.)
    fitted_width = (fit.half_width/fit.noise_scale)[:, None]*scales
    for name, width in (("known", known.half_width[:, None]), ("fitted", fitted_width)):
        hit = np.mean(np.abs(error) <= width, axis=1)
        for i, value in enumerate(hit):
            print(json.dumps(dict(eps=eps, samples=samples, mode=name, column=i,
                                  nominal=.95, coverage=value, std=known.std_error[i],
                                  empirical_std=np.std(error[i], ddof=1))))
        assert np.max(abs(hit-.95)) < .01


if __name__ == "__main__":
    rng = np.random.default_rng(83)
    for delta in (1.e-3, 1.e-6, 1.e-8, 1.e-10):
        run(delta, rng)
