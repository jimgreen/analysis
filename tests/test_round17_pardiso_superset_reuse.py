"""第 17 轮：MKL PARDISO 原生子集超集装配、有界单调并集与盒约束求解器跨抖动复用单元测试。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import secore.mkl_pardiso as mp  # noqa: E402
import secore.se_math as sm  # noqa: E402


def _upper_dense_from_csr(n: int, ia: np.ndarray, ja: np.ndarray, a: np.ndarray) -> np.ndarray:
    """将 0-based 上三角 CSR 还原为完整对称稠密矩阵，用于严格数值比对。"""
    u = sp.csr_matrix((a, ja, ia), shape=(n, n)).toarray()
    return u + u.T - np.diag(np.diag(u))


def test_superset_reuse_env_parsing(monkeypatch):
    """环境变量 SE_PARDISO_SUPERSET_REUSE 缺省开启并正确解析开关值。"""
    monkeypatch.delenv("SE_PARDISO_SUPERSET_REUSE", raising=False)
    assert mp.pardiso_superset_reuse_enabled() is True
    for v in ("0", "false", "OFF", "no"):
        monkeypatch.setenv("SE_PARDISO_SUPERSET_REUSE", v)
        assert mp.pardiso_superset_reuse_enabled() is False
    for v in ("1", "true", "on", "yes"):
        monkeypatch.setenv("SE_PARDISO_SUPERSET_REUSE", v)
        assert mp.pardiso_superset_reuse_enabled() is True


def test_build_upper_csr_subset_reuse_and_monotonic_union(monkeypatch):
    """验证稀疏子集直接复用超集模式，以及新增越界项触发单调并集后旧模式不再重建，且数值严格精确。"""
    monkeypatch.setenv("SE_PARDISO_SUPERSET_REUSE", "1")
    rng = np.random.default_rng(2026)
    n, m = 80, 120
    A1 = (sp.random(n, m, density=0.06, random_state=rng, format="csc") + sp.eye(n, m, format="csc")).tocsc()
    beta = 1e-3

    # 1. 初次构建超集模式
    ia1, ja1, a1, pat1 = mp.build_upper_csr_from_aat(A1, damping=beta, cached_pattern=None)
    ref1 = (A1 @ A1.T).toarray() + beta * np.eye(n)
    np.testing.assert_allclose(_upper_dense_from_csr(n, ia1, ja1, a1), ref1, atol=1e-11, rtol=1e-11)

    # 2. 构造稀疏子集（删去若干非零元并更换数值）：必须零重建复用 pat1 且数值完全一致
    A_sub = A1.copy()
    keep_mask = np.arange(A_sub.nnz) % 5 != 0
    A_sub.data[~keep_mask] = 0.0
    A_sub.eliminate_zeros()
    A_sub.data = A_sub.data * 1.37
    ia2, ja2, a2, pat2 = mp.build_upper_csr_from_aat(A_sub, damping=beta, cached_pattern=pat1)
    assert pat2 is pat1
    ref_sub = (A_sub @ A_sub.T).toarray() + beta * np.eye(n)
    np.testing.assert_allclose(_upper_dense_from_csr(n, ia2, ja2, a2), ref_sub, atol=1e-11, rtol=1e-11)

    # 3. 引入新的越界耦合项（新增一列连接两个原先未耦合的行）：触发有界单调超集并集
    A_ext = A_sub.tolil()
    A_ext[0, m - 1] = 2.5
    A_ext[n - 1, m - 1] = -1.8
    A_ext = A_ext.tocsc()
    ia3, ja3, a3, pat3 = mp.build_upper_csr_from_aat(A_ext, damping=beta, cached_pattern=pat2)
    ref_ext = (A_ext @ A_ext.T).toarray() + beta * np.eye(n)
    np.testing.assert_allclose(_upper_dense_from_csr(n, ia3, ja3, a3), ref_ext, atol=1e-11, rtol=1e-11)

    # 4. 回到 A1（含被 A_sub 删掉的旧耦合位）：因 pat3 已做单调并集，必须直接复用 pat3 不再重建
    ia4, ja4, a4, pat4 = mp.build_upper_csr_from_aat(A1, damping=beta, cached_pattern=pat3)
    assert pat4 is pat3
    np.testing.assert_allclose(_upper_dense_from_csr(n, ia4, ja4, a4), ref1, atol=1e-11, rtol=1e-11)


@pytest.mark.skipif(not mp.is_mkl_pardiso_available(), reason="需要 MKL PARDISO")
def test_seed_pardiso_upper_pattern_and_box_pinned_reuse(monkeypatch):
    """验证大维盒约束求解器在 A_csc 微小 nnz 抖动时复用同一求解器实例且数值与关闭开关一致。"""
    n = 3050
    rng = np.random.default_rng(42)
    # 构造带三对角耦合的稀疏正定 A（每列 2 非零）
    rows = np.concatenate([np.arange(n), np.arange(n - 1), np.arange(1, n)])
    cols = np.concatenate([np.arange(n), np.arange(n, 2 * n - 1), np.arange(n, 2 * n - 1)])
    vals = np.concatenate([
        np.full(n, 2.0),
        rng.uniform(0.3, 0.8, size=n - 1),
        -rng.uniform(0.3, 0.8, size=n - 1),
    ])
    A_full = sp.csc_matrix((vals, (rows, cols)), shape=(n, 2 * n - 1))
    A_sub = A_full.copy()
    A_sub.data[n + 5] = 0.0
    A_sub.eliminate_zeros()

    rhs = rng.normal(size=n)
    pinned = np.array([0, 10, 100, 1500, n - 1], dtype=np.intp)

    # 先验证预种接口
    s_seed = sm.CholmodAAtNormalEquationSolver(assume_fixed_pattern=False, ordering_method="amd")
    assert s_seed.seed_pardiso_upper_pattern(A_full) is True
    s_seed._reset_pardiso()

    # 对比开关关闭 vs 开启
    monkeypatch.setenv("SE_PARDISO_SUPERSET_REUSE", "0")
    cache_off: dict = {}
    dx_off_1, ok_o1 = sm.solve_box_pinned_normal_equations(A_full, None, rhs, pinned, damping=1e-3, solver_cache=cache_off, auto_scale=False)
    dx_off_2, ok_o2 = sm.solve_box_pinned_normal_equations(A_sub, None, rhs, pinned, damping=1e-3, solver_cache=cache_off, auto_scale=False)
    assert ok_o1 and ok_o2
    if cache_off.get("solver") is not None:
        cache_off["solver"]._reset_pardiso()

    monkeypatch.setenv("SE_PARDISO_SUPERSET_REUSE", "1")
    cache_on: dict = {}
    dx_on_1, ok_n1 = sm.solve_box_pinned_normal_equations(A_full, None, rhs, pinned, damping=1e-3, solver_cache=cache_on, auto_scale=False)
    solver_1 = cache_on.get("solver")
    dx_on_2, ok_n2 = sm.solve_box_pinned_normal_equations(A_sub, None, rhs, pinned, damping=1e-3, solver_cache=cache_on, auto_scale=False)
    solver_2 = cache_on.get("solver")
    assert ok_n1 and ok_n2
    assert solver_1 is not None and solver_2 is solver_1
    np.testing.assert_allclose(dx_on_1, dx_off_1, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(dx_on_2, dx_off_2, atol=1e-10, rtol=1e-10)
    solver_2._reset_pardiso()


@pytest.mark.skipif(not mp.is_mkl_pardiso_available(), reason="需要 MKL PARDISO")
def test_seed_pardiso_upper_pattern_from_existing_pattern_no_rebuild(monkeypatch):
    """验证通过 upper_pattern 浅拷贝预种盒约束求解器时保留完整元数据且首步与微变步 0 重建。"""
    monkeypatch.setenv("SE_PARDISO_SUPERSET_REUSE", "1")
    n = 3050
    rng = np.random.default_rng(123)
    rows = np.concatenate([np.arange(n), np.arange(n - 1), np.arange(1, n)])
    cols = np.concatenate([np.arange(n), np.arange(n, 2 * n - 1), np.arange(n, 2 * n - 1)])
    vals = np.concatenate([
        np.full(n, 2.5),
        rng.uniform(0.2, 0.7, size=n - 1),
        -rng.uniform(0.2, 0.7, size=n - 1),
    ])
    A_full = sp.csc_matrix((vals, (rows, cols)), shape=(n, 2 * n - 1))
    A_sub = A_full.copy()
    A_sub.data[n + 3] = 0.0
    A_sub.eliminate_zeros()

    main_solver = sm.CholmodAAtNormalEquationSolver(assume_fixed_pattern=False, ordering_method="auto")
    pin_solver = sm.CholmodAAtNormalEquationSolver(assume_fixed_pattern=False, ordering_method="amd")
    try:
        assert main_solver.seed_pardiso_upper_pattern(A_full) is True
        seeded_pat = main_solver._pardiso_upper_pattern
        assert seeded_pat is not None and seeded_pat.get("shape") == (n, n)
        assert pin_solver.seed_pardiso_upper_pattern(upper_pattern=seeded_pat) is True
        pin_pat_before = pin_solver._pardiso_upper_pattern
        assert pin_pat_before is not seeded_pat
        assert pin_pat_before.get("shape") == (n, n)
        assert bool(pin_pat_before.get("has_full_diag", False)) is True

        rhs = rng.normal(size=n)
        pinned = np.array([0, 7, 500, n - 1], dtype=np.intp)
        cache = {"key": (None, n), "solver": pin_solver}
        dx1, ok1 = sm.solve_box_pinned_normal_equations(A_full, None, rhs, pinned, damping=1e-3, solver_cache=cache, auto_scale=False)
        dx2, ok2 = sm.solve_box_pinned_normal_equations(A_sub, None, rhs, pinned, damping=1e-3, solver_cache=cache, auto_scale=False)
        assert ok1 and ok2
        assert cache["solver"] is pin_solver
        # 必须全程复用预种模式对象，不发生缩小重建
        assert pin_solver._pardiso_upper_pattern is pin_pat_before
        assert np.all(np.isfinite(dx1)) and np.all(np.isfinite(dx2))
        assert np.all(dx1[pinned] == 0.0) and np.all(dx2[pinned] == 0.0)
    finally:
        main_solver._reset_pardiso()
        pin_solver._reset_pardiso()


@pytest.mark.skipif(not mp.is_mkl_pardiso_available(), reason="需要 MKL PARDISO")
def test_leverage_hybrid_superlu_avoids_duplicate_pardiso_retry(monkeypatch):
    """验证 _estimate_leverage_hybrid_superlu 在无阻尼 refresh 失败后不再重复调用 _solve_sparse_pardiso。"""
    n = max(int(getattr(sm, "_PARDISO_MIN_STATE_COUNT", 300)), 400)
    # 构造带零行奇异性的 H（最后 1 列全 0），使无阻尼 A·A^T 必然非正定失败
    rows = np.arange(n - 1, dtype=np.int32)
    cols = np.arange(n - 1, dtype=np.int32)
    H = sp.csr_matrix((np.ones(n - 1, dtype=np.float64), (rows, cols)), shape=(n - 1, n))
    w = np.ones(n - 1, dtype=np.float64)
    gain = (H.T @ H).tocsc()

    solve_calls = []
    orig_solve_p = sm.CholmodAAtNormalEquationSolver._solve_sparse_pardiso

    def _spy_solve_p(self, *a, **k):
        solve_calls.append(1)
        return orig_solve_p(self, *a, **k)

    monkeypatch.setattr(sm.CholmodAAtNormalEquationSolver, "_solve_sparse_pardiso", _spy_solve_p)
    sm._estimate_leverage_hybrid_superlu(H, gain, linear_factor=None, weights=w, n_projections=16)
    assert len(solve_calls) == 0


def test_fluid_and_multi_energy_superset_and_bdr_shared_cleanup(tmp_path: Path, monkeypatch):
    """验证 FluidStateEstimator.build_mixed_superset_jacobian 全正超集构造及多能 BDR 共享求解器清理与回滚防护。"""
    import inspect
    from secore.fluid_se import FluidStateEstimator
    from secore.multi_energy_se import MultiEnergyEstimatorMixin
    from tests.test_round18_9_to_90000_fixes import _steam5_case, LF_PARAMS, SE_BASE
    from model.steam_model import load_steam_network_from_e_file
    from model.meas_model import Measurement
    from lfcore.steam_lf import SteamPowerFlowCalc
    from secore.steam_se import SteamStateEstimator

    # 1. 验证流体 build_mixed_superset_jacobian 返回严格全正结构超集
    steam_e = _steam5_case(tmp_path)
    lf = SteamPowerFlowCalc(load_steam_network_from_e_file(str(steam_e)), parameters=LF_PARAMS)
    assert lf.run() == 0
    meas = [
        Measurement(i + 1, f"sp{i+1}", "SteamNode", f"sn{i+1}", "PRESSURE", 100.0, True, float(lf.pressure[i]))
        for i in range(5)
    ]
    for i, nm in enumerate(("sp12", "sp23", "sp34", "sp35")):
        meas.append(Measurement(10 + i, f"sq{i+1}", "SteamPipe", nm, "FLOW_FROM", 100.0, True, float(lf.edge_flow[i])))
    for i in range(5):
        meas.append(Measurement(20 + i, f"sh{i+1}", "SteamNode", f"sn{i+1}", "ENTHALPY", 4.0, True, float(lf.enthalpy[i])))
    est = SteamStateEstimator(
        load_steam_network_from_e_file(str(steam_e)),
        measurements=meas,
        parameters=SE_BASE,
        flat_start=True,
    )
    x0 = est.initial_state()
    H_sup = est.build_mixed_superset_jacobian(x0)
    H_cur = est.jacobian_sparse(x0)
    assert H_sup.shape == H_cur.shape
    assert H_sup.nnz >= H_cur.nnz
    if H_sup.nnz > 0:
        assert np.all(H_sup.data == 1.0)

    # 2. 验证多能 BDR 共享求解器生命周期管理与 _rollback_me_ra 脏快照防护源码契约
    src_bdr = inspect.getsource(MultiEnergyEstimatorMixin._estimate_multi_energy_with_bad_data_removal)
    assert "_bdr_shared_aat_holder" in src_bdr
    assert "_bdr_shared_pin_solver_cache" in src_bdr
    assert "_reset_pardiso" in src_bdr
    src_impl = inspect.getsource(MultiEnergyEstimatorMixin._estimate_multi_energy_with_bad_data_removal_impl)
    assert 'getattr(self, "_bdr_shared_aat_holder", None) is not None' in src_impl
    assert hasattr(MultiEnergyEstimatorMixin, "_build_multi_energy_superset_jacobian")
    assert hasattr(FluidStateEstimator, "build_mixed_superset_jacobian")


def test_pardiso_scaled_damp_env_parsing(monkeypatch):
    """环境变量 SE_PARDISO_SCALED_DAMP 缺省开启并正确解析开关值。"""
    monkeypatch.delenv("SE_PARDISO_SCALED_DAMP", raising=False)
    assert sm.pardiso_scaled_damp_enabled() is True
    for v in ("0", "false", "OFF", "no"):
        monkeypatch.setenv("SE_PARDISO_SCALED_DAMP", v)
        assert sm.pardiso_scaled_damp_enabled() is False
    for v in ("1", "true", "on", "yes"):
        monkeypatch.setenv("SE_PARDISO_SCALED_DAMP", v)
        assert sm.pardiso_scaled_damp_enabled() is True


@pytest.mark.skipif(not mp.is_mkl_pardiso_available(), reason="需要 MKL PARDISO")
def test_pardiso_scaled_damp_equivalence_and_key_isolation(monkeypatch):
    """验证约束感知列均衡阻尼步复用 PARDISO 句柄与关闭开关结果一致，且缩放键与未缩放键严格隔离。"""
    n = 3050
    rng = np.random.default_rng(77)
    # 构造带高权约束列（权重 1e4，平方刚度 1e8）与普通量测列（权重 1.0）的异构 A_csc
    m_meas = 2 * n - 1
    m_constr = 120
    rows_m = np.concatenate([np.arange(n), np.arange(n - 1), np.arange(1, n)])
    cols_m = np.concatenate([np.arange(n), np.arange(n, m_meas), np.arange(n, m_meas)])
    vals_m = np.concatenate([
        np.full(n, 2.0),
        rng.uniform(0.2, 0.6, size=n - 1),
        -rng.uniform(0.2, 0.6, size=n - 1),
    ])
    c_nodes = np.arange(m_constr, dtype=np.int32)
    rows_c = np.concatenate([c_nodes, c_nodes + 1])
    cols_c = np.concatenate([np.arange(m_meas, m_meas + m_constr), np.arange(m_meas, m_meas + m_constr)])
    vals_c = np.concatenate([np.full(m_constr, 1e4), np.full(m_constr, -1e4)])
    A = sp.csc_matrix(
        (np.concatenate([vals_m, vals_c]), (np.concatenate([rows_m, rows_c]), np.concatenate([cols_m, cols_c]))),
        shape=(n, m_meas + m_constr),
    )
    A._aat_assembly_version = 101
    cm = np.zeros(m_meas + m_constr, dtype=bool)
    cm[m_meas:] = True
    rhs = rng.normal(size=n)

    monkeypatch.setenv("SE_PARDISO_SCALED_DAMP", "0")
    s_off = sm.CholmodAAtNormalEquationSolver(assume_fixed_pattern=False, ordering_method="auto")
    try:
        sol_off_1, _ = s_off.solve(A, rhs, damping=1e-2, auto_scale=True, constraint_col_mask=cm)
        sol_off_2, _ = s_off.solve(A, rhs, damping=1e-1, auto_scale=True, constraint_col_mask=cm)
        sol_off_0, _ = s_off.solve(A, rhs, damping=0.0, auto_scale=True, constraint_col_mask=cm)
    finally:
        s_off._reset_pardiso()

    monkeypatch.setenv("SE_PARDISO_SCALED_DAMP", "1")
    s_on = sm.CholmodAAtNormalEquationSolver(assume_fixed_pattern=False, ordering_method="auto")
    try:
        sol_on_1, _ = s_on.solve(A, rhs, damping=1e-2, auto_scale=True, constraint_col_mask=cm)
        assert s_on._active_backend == "pardiso"
        assert s_on._last_factor_scaled is True
        assert s_on.last_cholmod_factor is None
        assert s_on.solve_with_cached_factor(rhs) is None
        assert isinstance(s_on._pardiso_last_a_key, tuple) and s_on._pardiso_last_a_key[0] == "scaled"
        pat_after_1 = s_on._pardiso_upper_pattern
        # 同 A 改阻尼直接命中缩放原位更新，不重建模式
        sol_on_2, _ = s_on.solve(A, rhs, damping=1e-1, auto_scale=True, constraint_col_mask=cm)
        assert s_on._pardiso_upper_pattern is pat_after_1
        # 切回未缩放无阻尼步：因缩放键与未缩放键隔离，必须正确重装未缩放矩阵并与参考解一致
        sol_on_0, _ = s_on.solve(A, rhs, damping=0.0, auto_scale=True, constraint_col_mask=cm)
        assert s_on._last_factor_scaled is False
        assert s_on._pardiso_upper_pattern is pat_after_1
        np.testing.assert_allclose(sol_on_1, sol_off_1, atol=1e-7, rtol=1e-7)
        np.testing.assert_allclose(sol_on_2, sol_off_2, atol=1e-7, rtol=1e-7)
        np.testing.assert_allclose(sol_on_0, sol_off_0, atol=1e-7, rtol=1e-7)
    finally:
        s_on._reset_pardiso()
