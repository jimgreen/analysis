"""Measure normal-equation error before and after checking the weighted design."""
import json
from time import perf_counter

import numpy as np
from scipy.sparse import csr_matrix, diags, eye, kron

from secore.se_math import NormalEquationSolver, refine_weighted_step


def check(n, eps, overlap):
    if overlap:
        block = csr_matrix([[1., 2., 0.], [0., 3., 1.], [1., 5., 1.+eps], [1., 5., 1.-eps]])
        h = (kron(eye(n), block, format="csr")
             @ (eye(3*n) + diags([.125], [-1], shape=(3*n, 3*n)))).tocsr()
        expected = np.tile([.5, -.2, .33], n)
    else:
        block = csr_matrix([[1., 1.], [1., 1.+eps], [1., 1.-eps]])
        h = kron(eye(n), block, format="csr")
        expected = np.tile([.5, -.4], n)

    r = h @ expected
    step, _ = NormalEquationSolver().solve(h.T @ h, h.T @ r, return_factor_diag=False)
    start = perf_counter()
    fixed = refine_weighted_step(h, np.ones(r.size), r, step)
    seconds = perf_counter() - start
    row = dict(rows=h.shape[0], states=h.shape[1], nnz=h.nnz, overlap=overlap, eps=eps,
               before=max(abs(step-expected)), after=max(abs(fixed-expected)),
               residual_before=max(abs(h@step-r)), residual_after=max(abs(h@fixed-r)),
               accepted=fixed is not step, seconds=seconds)
    print(json.dumps(row), flush=True)
    assert np.linalg.norm(h@fixed-r) <= np.linalg.norm(h@step-r)
    assert row['after'] < {1e-6: 1e-7, 1e-8: 5e-7, 1e-10: 2e-5}[eps]


if __name__ == "__main__":
    for repeat in (1, 1024, 10000):
        for overlap in (False, True):
            for eps in (1e-6, 1e-8, 1e-10):
                check(repeat, eps, overlap)
