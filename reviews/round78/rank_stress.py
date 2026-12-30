"""Check analytically known ranks on large networks and independent small random blocks."""
import time

import numpy as np
from scipy.sparse import block_diag, csr_matrix, eye, hstack, vstack

from secore.se_math import observability_rank_details


def verify(h, expected):
    start = time.perf_counter()
    rank, deficit, _, weak = observability_rank_details(h, h.shape[1])
    assert (rank, deficit) == (expected, h.shape[1] - expected), (rank, deficit, expected)
    assert (not weak) == (deficit == 0)
    return time.perf_counter() - start


def main():
    rng = np.random.default_rng(78)
    for _ in range(200):
        n = int(rng.integers(3, 50))
        m = int(rng.integers(2, 2*n))
        k = int(rng.integers(1, min(m, n)+1))
        h = rng.integers(-8, 9, size=(m, k)) @ rng.integers(-8, 9, size=(k, n))
        expected = np.linalg.matrix_rank(h)
        verify(csr_matrix(h), expected)
        verify(csr_matrix(h * 10.0**rng.uniform(-8, 8, size=(m, 1))), expected)
    print("200 small integer matrices and 200 row-scaled copies passed")
    n = 5000
    triple = np.array([[1., 2., 0.], [0., 3., 1.], [1., 5., 1.]])
    blocks = block_diag([triple]*n, format="csr")
    for column, extra_rank in (([1., 1., 1.], 1), ([1., 2., 3.], 0)):
        h = hstack((blocks, np.tile(column, n)[:, None]), format="csr")
        for measured in (False, True):
            a = vstack((h, eye(1, 3*n+1, k=3*n)), format="csr") if measured else h
            expected = 2*n + max(int(measured), extra_rank)
            elapsed = verify(a, expected)
            print(column, measured, a.shape, expected, a.shape[1]-expected, round(elapsed, 3))


if __name__ == "__main__":
    main()
