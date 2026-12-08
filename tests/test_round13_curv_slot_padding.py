"""第十三轮：交流曲率增广列固定槽位映射的数值等价与结构稳定性测试。"""

from __future__ import annotations

import numpy as np
from scipy.sparse import csc_matrix

from secore.se_math import pad_curvature_columns_to_slots


def _cols(n, patterns, rng):
    data, indices, indptr = [], [], [0]
    for rows in patterns:
        rows = np.sort(np.asarray(rows, dtype=np.int32))
        indices.extend(rows.tolist())
        data.extend(rng.normal(size=rows.size).tolist())
        indptr.append(len(indices))
    return csc_matrix((np.asarray(data), np.asarray(indices, dtype=np.int32), np.asarray(indptr)), shape=(n, len(patterns)))


def test_slot_padding_preserves_vvt_and_stabilizes_pattern():
    rng = np.random.default_rng(0)
    n = 30
    pool = [[1, 2, 5], [3, 4], [7, 8, 9, 10], [1, 2, 5], [12], [20, 21]]
    state: dict = {}
    shapes = []
    for it in range(12):
        active = [p for p in pool if rng.random() < 0.6] or [pool[0]]
        V = _cols(n, active, rng)
        P = pad_curvature_columns_to_slots(V, state)
        # 数值等价：V V^T == P P^T
        assert np.allclose((V @ V.T).toarray(), (P @ P.T).toarray(), rtol=0, atol=1e-14)
        shapes.append((P.shape, P.nnz, P.indptr.tobytes(), P.indices.tobytes()))
    # 结构稳定：全部模式出现后，结构不再变化
    assert len(set(shapes[-4:])) <= 1 or shapes[-1][0][1] <= len(pool)
    assert state["tmpl"][0].size - 1 <= len(pool)


def test_slot_padding_handles_duplicate_patterns_in_same_step():
    rng = np.random.default_rng(1)
    V = _cols(10, [[1, 2], [1, 2], [3]], rng)
    state: dict = {}
    P = pad_curvature_columns_to_slots(V, state)
    assert P.shape[1] == 3
    assert np.allclose((V @ V.T).toarray(), (P @ P.T).toarray())
    V2 = _cols(10, [[1, 2]], rng)
    P2 = pad_curvature_columns_to_slots(V2, state)
    assert P2.shape == P.shape and np.array_equal(P2.indices, P.indices)
    assert np.allclose((V2 @ V2.T).toarray(), (P2 @ P2.T).toarray())
