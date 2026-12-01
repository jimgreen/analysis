"""第十九轮：牛顿前瞻残差与临界量测物理可行性（边界 KKT）证书回归测试。"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
from scipy.sparse import csr_matrix, random as sp_random

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from secore.se_math import (  # noqa: E402
    bound_infeasibility_certificate_rows,
    newton_lookahead_residual,
)


def _linear_problem(seed: int = 20261901):
    rng = np.random.default_rng(seed)
    m, n = 60, 12
    H = (sp_random(m, n, density=0.25, random_state=seed, format="csr") + csr_matrix(np.vstack([np.eye(n)] * 5)))
    w = rng.uniform(0.5, 50.0, size=m)
    x_true = rng.normal(size=n)
    z = H @ x_true + rng.normal(scale=0.05, size=m)
    G = (H.T @ (H.multiply(w[:, None]))).toarray()
    x_ls = np.linalg.solve(G, H.T @ (w * z))
    return H, w, z, x_ls


def test_lookahead_equals_stationary_residual_for_linear_model():
    """线性模型下，任意截断点的一步牛顿前瞻残差精确等于驻点残差。"""
    H, w, z, x_ls = _linear_problem()
    r_star = z - H @ x_ls
    x_k = x_ls + np.linspace(-0.8, 0.8, x_ls.size)
    r_k = z - H @ x_k
    r_t = newton_lookahead_residual(H, r_k, w)
    assert r_t is not None
    assert np.allclose(r_t, r_star, atol=1e-8)
    assert float(np.max(np.abs(r_k - r_star))) > 0.1


def test_lookahead_is_identity_at_stationary_point():
    """驻点处（H^T W r = 0）前瞻残差与原残差恒等，收敛结果的坏数据检验不受影响。"""
    H, w, z, x_ls = _linear_problem(7)
    r_star = z - H @ x_ls
    r_t = newton_lookahead_residual(H, r_star, w)
    assert r_t is not None
    assert np.allclose(r_t, r_star, atol=1e-9)


def test_bound_infeasibility_certificate_flags_sole_support_at_bound():
    """叶子势能贴住正性下界且由临界流量量测支撑时，该行获得强度 sqrt(w)|r| 的粗差证书；内点不报。"""
    H = csr_matrix(np.array([[1.0, -1.0, 0.0], [0.0, 1.0, -1.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]))
    r = np.array([5.0, 0.1, 0.0, 0.0])
    w = np.array([100.0, 100.0, 1.0, 1.0])
    lo = np.array([1e-12, 1e-12, 1e-12])
    hi = np.full(3, np.inf)
    x_at = np.array([1e-12, 5.0, 4.0])
    rows, strength = bound_infeasibility_certificate_rows(H, r, w, x_at, lo, hi, critical_mask=np.array([True, False, False, False]))
    assert 0 in rows
    assert np.isclose(strength[0], 10.0 * 5.0)
    x_int = np.array([3.0, 5.0, 4.0])
    rows2, strength2 = bound_infeasibility_certificate_rows(H, r, w, x_int, lo, hi, critical_mask=np.array([True, False, False, False]))
    assert rows2 == [] and float(np.max(strength2)) == 0.0


def test_bound_infeasibility_certificate_respects_protection_and_offset():
    """保护行（零注入 / 伪量测）不报；col_offset 正确映射多能联合雅可比中的流体切片。"""
    H = csr_matrix(np.array([[0.0, 0.0, 1.0, -1.0], [0.0, 0.0, 0.0, 1.0]]))
    r = np.array([2.0, 3.0])
    w = np.array([4.0, 9.0])
    x_slice = np.array([7.0, 1e-12])
    lo = np.array([1e-12, 1e-12])
    rows, strength = bound_infeasibility_certificate_rows(
        H, r, w, x_slice, lo, None, protected_mask=np.array([False, True]), col_offset=2
    )
    assert rows == [0]
    assert np.isclose(strength[0], 2.0 * 2.0)
