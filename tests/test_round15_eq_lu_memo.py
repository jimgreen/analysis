"""第十五轮：均衡 SuperLU 构建起步档位记忆与原序列逐位一致。"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from secore import se_math


def _ill_gain(n=60, seed=0):
    rng = np.random.default_rng(seed)
    A = sp.random(n, 3 * n, density=0.05, random_state=rng, format="csr")
    w = np.ones(3 * n)
    w[: n // 3] = 1e12  # 大权约束行
    G = (A.multiply(np.sqrt(w)[None, :]) @ A.multiply(np.sqrt(w)[None, :]).T).tocsc()
    G = G + sp.diags(np.full(n, 1e-12))
    return G.tocsc()


def test_memo_factor_matches_full_sequence(monkeypatch):
    G = _ill_gain()
    b = np.arange(G.shape[0], dtype=np.float64) + 1.0
    monkeypatch.setenv("SE_EQ_LU_MEMO", "0")
    se_math._EQ_LU_MEMO.clear(); se_math._EQ_LU_MEMO_COUNT.clear()
    ref = se_math.build_equilibrated_superlu_factor(G)
    assert ref is not None
    x_ref = ref(b)
    monkeypatch.setenv("SE_EQ_LU_MEMO", "1")
    se_math._EQ_LU_MEMO.clear(); se_math._EQ_LU_MEMO_COUNT.clear()
    for _ in range(5):  # 首次建立记忆，其后从记忆档起步
        f = se_math.build_equilibrated_superlu_factor(G)
        assert f is not None
        assert np.array_equal(f(b), x_ref)
