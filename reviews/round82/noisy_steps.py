"""Orthogonal noise in linked blocks and independent Gaussian noise with a decimal reference."""
from decimal import Decimal, localcontext
import json
import numpy as np
from secore.se_math import NormalEquationSolver, refine_weighted_step
from test_round82_boundary_transfer_noise import noisy_design


def reference(h, w, y):
    """Solve the small weighted problem from its actual binary inputs at 60 digits."""
    with localcontext() as ctx:
        ctx.prec = 60
        rows = [[Decimal(float(x)) for x in row] for row in h.toarray()]
        weights = [Decimal(float(x)) for x in w]
        cols = list(zip(*rows))
        rhs = [Decimal(float(x)) for x in y]
        g = [[sum(x*z*v for x, z, v in zip(a, b, weights)) for b in cols+[rhs]] for a in cols]
        for k in range(len(g)):
            j = max(range(k, len(g)), key=lambda i: abs(g[i][k]))
            g[k], g[j] = g[j], g[k]
            g[k] = [x/g[k][k] for x in g[k]]
            for i in range(len(g)):
                if i != k:
                    g[i] = [x-g[i][k]*u for x, u in zip(g[i], g[k])]
        return np.array([float(row[-1]) for row in g])


def solve(h, w, y):
    raw, _ = NormalEquationSolver().solve(h.T @ h.multiply(w[:, None]), h.T @ (w*y),
                                           return_factor_diag=False)
    new = refine_weighted_step(h, w, y, raw)
    return raw, new


def orthogonal():
    for n in (1, 1024, 10_000):
        for eps in (1e-6, 1e-8, 1e-10):
            for noise in (1e-5, 1e-4, 1e-3):
                h, w, y, known = noisy_design(n, eps, noise)
                raw, new = solve(h, w, y)
                previous = np.linalg.norm(np.sqrt(w)*(y-h@raw))
                current = np.linalg.norm(np.sqrt(w)*(y-h@new))
                assert current <= previous
                yield dict(kind="orthogonal", states=h.shape[1], eps=eps, noise=noise,
                           accepted=int(new is not raw), before=max(abs(raw-known)),
                           after=max(abs(new-known)), relative_decrease=1.-current/previous)


def gaussian():
    rng = np.random.default_rng(82)
    for eps in (1e-6, 1e-8, 1e-10):
        h, w, y, truth = noisy_design(1, eps, 0.)
        for sigma in (1e-11, 1e-9, 1e-7):
            samples = []
            for _ in range(64):
                observed = y + sigma*rng.standard_normal(w.size)/np.sqrt(w)
                target = reference(h, w, observed)
                raw, new = solve(h, w, observed)
                samples.append((new is not raw, max(abs(raw-target)), max(abs(new-target)),
                                max(abs(target-truth)), max(abs(new-truth))))
            hit, before, after, displacement, error = np.array(samples).T
            yield dict(kind="gaussian", states=3, eps=eps, noise=sigma, accepted=int(hit.sum()),
                       count=len(hit), before=np.median(before), after=np.median(after),
                       reference_shift=np.median(displacement), truth_error=np.median(error),
                       worse=int(sum(after > before)))


if __name__ == "__main__":
    for scan in (orthogonal, gaussian):
        for record in scan():
            print(json.dumps(record), flush=True)
