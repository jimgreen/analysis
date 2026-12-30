"""Rank and nullity known analytically, including connected rings with overlapping states."""
import json
import time

import numpy as np
from scipy.sparse import csr_matrix, eye, hstack, kron
from secore.se_math import observability_rank_details


def check(n, mode):
    base = csr_matrix([[1., 2., 0.], [0., 3., 1.], [1., 5., 1.]])
    h = kron(eye(n), base, format="csr")
    expected = 2*n
    if mode == "overlap":
        idx = np.arange(3*n)
        p = csr_matrix((np.ones(3*n), (idx, np.roll(idx, -1))), shape=h.shape)
        unit = eye(3*n, format="csr")
        h = ((unit + .5*p) @ h @ (unit - .25*p.T)).tocsr()
    elif mode == "ring":
        change = csr_matrix((np.ones(n), (np.arange(0, 3*n, 3), np.roll(np.arange(1, 3*n, 3), 1))),
                            shape=h.shape)
        h = h + change @ h
    else:
        column = [1., 1., 1.] if mode == "independent" else [1., 2., 3.]
        h = hstack((h, np.tile(column, n)[:, None]), format="csr")
        expected += int(mode == "independent")
    start = time.perf_counter()
    rank, missing, _, weak = observability_rank_details(h, h.shape[1])
    elapsed = time.perf_counter() - start
    print(json.dumps(dict(mode=mode, rows=h.shape[0], cols=h.shape[1], nnz=h.nnz, expected_rank=expected,
                          rank=rank, missing=missing, weak=len(weak), seconds=elapsed)))
    assert rank == expected and missing == h.shape[1]-expected
    assert len(set(i for i, _ in weak)) >= missing


if __name__ == "__main__":
    for size in (34_000, 100_000):
        for variant in ("independent", "dependent", "ring", "overlap"):
            check(size, variant)
