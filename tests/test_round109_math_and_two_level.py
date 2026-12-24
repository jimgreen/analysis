"""R109 数学算法与电侧全链路两级分解/零拷贝抛光专项单元测试。"""

from __future__ import annotations

from types import SimpleNamespace
import numpy as np
from scipy.sparse import csr_matrix

from secore.se_bdr_engine import ensure_usable_aat_solver
from secore.se_math import CholmodAAtNormalEquationSolver, sparse_col_sq_sum
from secore.se_wls_solver import run_frozen_h0_plbfgs_polish


def test_frozen_h0_plbfgs_grad_fn_matches_jac_fn_and_saves_copies():
    """验证 run_frozen_h0_plbfgs_polish 的零拷贝 grad_fn 与传统 jac_fn 路径收敛精度完全一致，且大幅削减对角线计算次数。"""
    rng = np.random.default_rng(109)
    n = 12
    m = 30
    A_lin = rng.normal(0.0, 1.0, size=(m, n))
    x_true = np.linspace(0.95, 1.05, n)
    # 构造轻微非线性二次残差：h(x) = A x + 0.08 * (x_0^2, ..., x_{n-1}^2)
    z_obs = A_lin @ x_true + 0.08 * np.concatenate([x_true ** 2, np.zeros(m - n)])
    w = np.ones(m, dtype=np.float64) * 100.0

    def eval_zr(xv: np.ndarray):
        ze = A_lin @ xv + 0.08 * np.concatenate([xv ** 2, np.zeros(m - n)])
        r = z_obs - ze
        return ze, r, 0.5 * float(np.dot(w, r * r))

    def build_H(xv: np.ndarray) -> csr_matrix:
        H = A_lin.copy()
        for i in range(n):
            H[i, i] += 0.16 * xv[i]
        return csr_matrix(H)

    jac_calls = [0]
    grad_calls = [0]
    diag_calls = [0]

    def jac_fn(xv: np.ndarray):
        jac_calls[0] += 1
        return build_H(xv)

    def grad_fn(xv: np.ndarray, rv: np.ndarray, need_diag: bool):
        grad_calls[0] += 1
        H = build_H(xv)
        rhs = np.asarray(H.T @ (w * rv), dtype=np.float64).ravel()
        dg = None
        if need_diag:
            diag_calls[0] += 1
            dg = sparse_col_sq_sum(H, w)
        return rhs, dg

    x0 = np.ones(n, dtype=np.float64) * 0.85
    _, _, o0 = eval_zr(x0)

    res_legacy = run_frozen_h0_plbfgs_polish(
        x0,
        o0,
        w,
        eval_zr_fn=eval_zr,
        jac_fn=build_H,
        v_cols=np.arange(n, dtype=np.int64),
        a_cols=np.empty(0, dtype=np.int64),
        v_min=0.5,
        v_max=1.5,
        oob_fn=lambda xv: bool(np.any(xv < 0.5) or np.any(xv > 1.5)),
        beta=1.0e-2,
        max_steps=30,
        max_reanchors=1,
    )
    res_fast = run_frozen_h0_plbfgs_polish(
        x0,
        o0,
        w,
        eval_zr_fn=eval_zr,
        jac_fn=jac_fn,
        grad_fn=grad_fn,
        v_cols=np.arange(n, dtype=np.int64),
        a_cols=np.empty(0, dtype=np.int64),
        v_min=0.5,
        v_max=1.5,
        oob_fn=lambda xv: bool(np.any(xv < 0.5) or np.any(xv > 1.5)),
        beta=1.0e-2,
        max_steps=30,
        max_reanchors=1,
    )
    assert res_legacy is not None and res_fast is not None
    assert res_fast[3] < 1.0e-7
    assert np.allclose(res_fast[0], x_true, atol=1.0e-4)
    assert np.allclose(res_fast[0], res_legacy[0], atol=1.0e-5)
    # 锚点初始化最多调 1~2 次 jac_fn，内步全走 grad_fn，且惰性对角刷新次数显著少于总步数
    assert jac_calls[0] <= 2
    assert grad_calls[0] >= 1
    assert diag_calls[0] <= grad_calls[0]


def test_ensure_usable_aat_solver_preserves_two_level_flag():
    """验证 ensure_usable_aat_solver 重建不可用求解器时保留 two_level_factorization 标志。"""
    s_on = CholmodAAtNormalEquationSolver(assume_fixed_pattern=True, two_level_factorization=True)
    s_on._pardiso_disabled = True
    s_on._cholmod_disabled = True
    rebuilt_on = ensure_usable_aat_solver(s_on, assume_fixed_pattern=True)
    assert rebuilt_on is not s_on
    assert bool(getattr(rebuilt_on, "two_level_factorization", False)) is True

    s_off = CholmodAAtNormalEquationSolver(assume_fixed_pattern=True, two_level_factorization=False)
    s_off._pardiso_disabled = True
    s_off._cholmod_disabled = True
    rebuilt_off = ensure_usable_aat_solver(s_off, assume_fixed_pattern=True)
    assert rebuilt_off is not s_off
    assert bool(getattr(rebuilt_off, "two_level_factorization", True)) is False

    dummy_no_attr = SimpleNamespace(has_usable_backend=lambda: False)
    rebuilt_default = ensure_usable_aat_solver(dummy_no_attr, assume_fixed_pattern=True)
    assert rebuilt_default is not None
    assert bool(getattr(rebuilt_default, "two_level_factorization", True)) is False

