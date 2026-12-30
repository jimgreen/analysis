"""Independently verify ranks after row/column shuffles and local precision."""
import json
from time import perf_counter

import numpy as np
from scipy.sparse.csgraph import reverse_cuthill_mckee

from secore.se_math import observability_rank_details
from secore.se_uncertainty import linearized_uncertainty
from test_round82_boundary_transfer_noise import noisy_design
from test_round84_correlated_and_sparse_rank import mesh, scrambled


def check(family, size, eps):
    if family == "chain":
        h, w, _, t = noisy_design(size, eps, 1.e-4)
    else:
        h = mesh(size, eps)
    a, p, rows = scrambled(h)
    n = a.shape[1]
    expected = n if eps else n-size
    start = perf_counter()
    rank, missing, *_ = observability_rank_details(a, n)
    elapsed = perf_counter()-start
    q = reverse_cuthill_mckee((a.T @ a).tocsr(), symmetric_mode=True)
    permuted = a[:, q]
    permuted.sort_indices()
    span = max(permuted.indices[permuted.indptr[1:]-1]-permuted.indices[permuted.indptr[:-1]])
    result = dict(family=family, states=n, rows=a.shape[0], eps=eps, span_after_rcm=int(span),
                  expected=expected, rank=rank, missing=missing, seconds=elapsed)
    if family == "chain" and eps:
        ref = linearized_uncertainty(h, w, t, noise_scale=1.e-4)
        moved = linearized_uncertainty(a, w[rows], t[p], noise_scale=1.e-4)
        error = float(max(abs(moved.std_error/ref.std_error[p]-1.)))
        result.update(max_std_relative_error=error, method=moved.method)
        assert moved.status == "weak" and moved.rank == n and error < 1.e-4, result
    print(json.dumps(result), flush=True)
    assert expected == rank and missing == n-expected, result


if __name__ == "__main__":
    for n in (1024, 10000):
        for eps in (1.e-8, 1.e-10, 0.):
            check("chain", n, eps)
    for n in (512, 15000):
        for eps in (1.e-8, 1.e-10, 0.):
            check("mesh", n, eps)
