"""第五轮：无阻尼 SPD 分解失败预判与 PARDISO 跳过数值分解的正确性测试。"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from secore import mkl_pardiso, se_math


@pytest.fixture(autouse=True)
def _enable_undamped_prediction(monkeypatch):
    """本文件验证预判机制本身，统一显式固定上限为 4，避免受环境变量 SE_UNDAMPED_FAIL_PREDICT_LIMIT 影响。"""
    monkeypatch.setattr(se_math.CholmodAAtNormalEquationSolver, "_UNDAMPED_FAIL_PREDICT_LIMIT", 4)


def _aat_pair(n: int = 40, m: int = 120, seed: int = 7):
    """构造同模式的正定 A 与第 0 行全零（A A^T 奇异）的 A_bad。"""
    A = sp.random(n, m, density=0.08, format="csc", random_state=seed)
    A = (A + sp.eye(n, m, format="csc")).tocsc()
    A_bad = A.copy()
    A_bad.data[A_bad.indices == 0] = 0.0
    return A, A_bad


@pytest.mark.skipif(se_math.CHOLMOD_ANALYZE_AAT is None, reason="CHOLMOD 不可用")
def test_undamped_failure_prediction_skips_and_reprobes(monkeypatch):
    A, A_bad = _aat_pair()
    rhs = np.random.default_rng(1).standard_normal(A.shape[0])
    solver = se_math.CholmodAAtNormalEquationSolver()
    calls = {"chol": 0}
    orig = se_math.CholmodAAtNormalEquationSolver._solve_sparse_cholmod_aat

    def spy(self, *a, **k):
        calls["chol"] += 1
        return orig(self, *a, **k)

    monkeypatch.setattr(se_math.CholmodAAtNormalEquationSolver, "_solve_sparse_cholmod_aat", spy)
    limit = se_math.CholmodAAtNormalEquationSolver._UNDAMPED_FAIL_PREDICT_LIMIT
    sol, _ = solver.solve(A_bad, rhs, damping=0.0, allow_slow_fallback=False, auto_scale=False)
    assert not np.all(np.isfinite(sol)) and calls["chol"] == 1
    assert solver._undamped_spd_fail_streak == 1
    # 预判期内不再真实分解，结果与真实失败一致（NaN + 失败标志）
    for _ in range(limit):
        sol, _ = solver.solve(A_bad, rhs, damping=0.0, allow_slow_fallback=False, auto_scale=False)
        assert not np.all(np.isfinite(sol))
        assert solver._last_spd_backend_failed is True
        assert solver.last_cholmod_factor is None
    assert calls["chol"] == 1
    # 达到上限后强制真实重试一次
    solver.solve(A_bad, rhs, damping=0.0, allow_slow_fallback=False, auto_scale=False)
    assert calls["chol"] == 2 and solver._undamped_spd_fail_streak == 2
    # 阻尼调用不受预判影响
    sol_d, _ = solver.solve(A, rhs, damping=1e-3, allow_slow_fallback=False, auto_scale=False)
    assert np.all(np.isfinite(sol_d))


@pytest.mark.skipif(se_math.CHOLMOD_ANALYZE_AAT is None, reason="CHOLMOD 不可用")
def test_undamped_prediction_resets_on_success_and_fallback_matches():
    A, A_bad = _aat_pair(seed=9)
    rhs = np.random.default_rng(2).standard_normal(A.shape[0])
    solver = se_math.CholmodAAtNormalEquationSolver()
    solver.solve(A_bad, rhs, damping=0.0, allow_slow_fallback=False, auto_scale=False)
    assert solver._undamped_spd_fail_streak == 1
    # 预判期内允许慢速回退时，结果与新建求解器真实失败后回退的结果逐位相同
    sol_pred, _ = solver.solve(A_bad, rhs, damping=0.0, allow_slow_fallback=True, auto_scale=False)
    sol_ref, _ = se_math.CholmodAAtNormalEquationSolver().solve(A_bad, rhs, damping=0.0, allow_slow_fallback=True, auto_scale=False)
    assert np.array_equal(sol_pred, sol_ref, equal_nan=True)
    # 预判期满后的真实成功会清零连续失败计数
    for _ in range(se_math.CholmodAAtNormalEquationSolver._UNDAMPED_FAIL_PREDICT_LIMIT):
        solver.solve(A, rhs, damping=0.0, allow_slow_fallback=False, auto_scale=False)
    sol_ok, _ = solver.solve(A, rhs, damping=0.0, allow_slow_fallback=False, auto_scale=False)
    assert np.all(np.isfinite(sol_ok))
    assert solver._undamped_spd_fail_streak == 0
    fresh, _ = se_math.CholmodAAtNormalEquationSolver().solve(A, rhs, damping=0.0, allow_slow_fallback=False, auto_scale=False)
    assert np.array_equal(sol_ok, fresh)


@pytest.mark.skipif(se_math.CHOLMOD_ANALYZE_AAT is None, reason="CHOLMOD 不可用")
def test_undamped_prediction_only_for_same_pattern():
    A, A_bad = _aat_pair(seed=11)
    rhs = np.random.default_rng(5).standard_normal(A.shape[0])
    solver = se_math.CholmodAAtNormalEquationSolver()
    solver.solve(A_bad, rhs, damping=0.0, allow_slow_fallback=False, auto_scale=False)
    assert solver._undamped_spd_fail_streak == 1
    # 不同稀疏模式的健康矩阵不做预判，仍走真实 CHOLMOD 并暴露有效因子
    A_other = sp.eye(A.shape[0], A.shape[1], format="csc") * 2.0
    sol, _ = solver.solve(A_other, rhs, damping=0.0, allow_slow_fallback=False, auto_scale=False)
    assert np.all(np.isfinite(sol))
    assert solver.last_cholmod_factor is not None
    assert solver._undamped_spd_fail_streak == 0


@pytest.mark.skipif(not mkl_pardiso.is_mkl_pardiso_available(), reason="MKL PARDISO 不可用")
def test_pardiso_assume_failure_skips_numeric_and_keeps_handle(monkeypatch):
    n = 60
    A = sp.random(n, 3 * n, density=0.05, format="csc", random_state=4)
    G = (A @ A.T + sp.eye(n) * 0.5).tocsr()
    U = sp.triu(G, format="csr")
    U.sort_indices()
    ia, ja, a = U.indptr.astype(np.int32), U.indices.astype(np.int32), U.data.astype(np.float64)
    b = np.random.default_rng(3).standard_normal(n)
    fac = mkl_pardiso.MKLPardisoFactor(n, ia, ja)
    fac.factorize_inplace(a)
    phases = []
    orig_call = mkl_pardiso.MKLPardisoFactor._call_pardiso

    def spy(self, phase_val, *args, **kw):
        phases.append(phase_val)
        return orig_call(self, phase_val, *args, **kw)

    monkeypatch.setattr(mkl_pardiso.MKLPardisoFactor, "_call_pardiso", spy)
    with pytest.raises(mkl_pardiso.MKLPardisoFactorizationError):
        fac.factorize_inplace(a, assume_failure=True)
    with pytest.raises(mkl_pardiso.MKLPardisoFactorizationError):
        fac.update_damping_and_factorize(0.0, assume_failure=True)
    assert 22 not in phases and -1 not in phases and 11 not in phases
    assert fac._factorized is False and fac._pt_dirty is False
    with pytest.raises(RuntimeError):
        fac.solve(b)
    # 随后的真实分解无需重做符号分析，且解与新建因子逐位相同
    fac.factorize_inplace(a)
    assert 11 not in phases
    x1 = fac.solve(b)
    fresh = mkl_pardiso.MKLPardisoFactor(n, ia, ja)
    fresh.factorize_inplace(a)
    assert np.array_equal(x1, fresh.solve(b))
