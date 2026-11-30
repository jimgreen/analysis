"""第十七轮跨五档数量级（8 ~ 80,000 节点，50 例）三维代码完善专项回归单元测试。"""

from __future__ import annotations

import inspect
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import csr_matrix, diags, random as sp_random

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from secore.ac_se import ACStateEstimator
from secore.dc_se import DCStateEstimator
from secore.hybrid_se import HybridStateEstimator
from secore.se_math import (
    build_equilibrated_superlu_factor,
)


def test_public_estimate_signatures_consistent():
    """三大状态估计器 estimate 公共签名严格一致（含默认迭代上限由参数文件控制，不在签名中硬编码）。"""

    def _public(fn):
        return [(n, p.kind, p.default) for n, p in inspect.signature(fn).parameters.items() if not n.startswith("_")]

    assert _public(ACStateEstimator.estimate) == _public(DCStateEstimator.estimate) == _public(HybridStateEstimator.estimate)


def test_equilibrated_superlu_factor_on_ill_scaled_gain():
    """对角跨度 1e26 的病态 SPD 增益：直接 SuperLU 奇异，均衡后因子求解与精确解一致。"""
    rng = np.random.default_rng(20261703)
    n = 300
    A = sp_random(900, n, density=0.01, random_state=7, format="csr") + csr_matrix((np.ones(n), (np.arange(n), np.arange(n))), shape=(900, n))
    G0 = (A.T @ A).tocsc() + diags(np.full(n, 1.0e-3), format="csc")
    scales = 10.0 ** rng.uniform(-1.0, 12.0, size=n)
    D = diags(scales, format="csc")
    G = (D @ G0 @ D).tocsc()
    fac = build_equilibrated_superlu_factor(G)
    assert fac is not None
    x_true = rng.normal(size=n) / scales
    b = G @ x_true
    x_sol = fac(b)
    assert np.allclose(scales * x_sol, scales * x_true, rtol=1.0e-6, atol=1.0e-8)
    B = np.column_stack([b, 2.0 * b])
    X = fac(B)
    assert np.allclose(scales[:, None] * X[:, 1:2], 2.0 * scales[:, None] * x_true[:, None], rtol=1.0e-6, atol=1.0e-8)


