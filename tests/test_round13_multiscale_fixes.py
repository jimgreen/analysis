"""第十三轮跨规模（4 ~ 40,000 节点）三维重构专项回归单元测试。"""

from __future__ import annotations

from pathlib import Path
import inspect
import numpy as np
from scipy.sparse import csc_matrix, csr_matrix, diags

from algorithm_parameters import PowerFlowParameters, StateEstimationParameters
from lfcore.gas_lf import GasPowerFlowCalc
from model.gas_model import load_gas_network_from_e_file
from model.heat_model import load_heat_network_from_e_file
from model.meas_model import Measurement
from secore.heat_se import HeatStateEstimator
from secore.hybrid_se import HybridStateEstimator
from secore.se_math import (
    NormalEquationSolver,
    _jacobi_diagonal_leverage_bounds,
    compute_adaptive_bad_threshold,
    compute_normalized_residuals_for_bad_data,
    estimate_fast_jacobi_leverage,
    measurement_leverage,
)


def test_high_conductance_gas_lf_machine_cancellation_convergence(tmp_path: Path) -> None:
    """高导纳微压差环状可压缩气网在双精度 1-ULP 平方压力抵消底噪处应精确收敛而非线搜索死锁。"""
    lines = [
        "<GasMedium>",
        "@ density compressibility molar_mass temperature flow_factor",
        "# 0.78 0.96 0.017 288.15 1.0",
        "</GasMedium>",
        "<GasNode>",
        "@ idx name pressure pressure_min pressure_max run_stat",
        "# 1 gn_1 55.300 10.0 80.0 1",
        "# 2 gn_2 55.300 10.0 80.0 1",
        "# 3 gn_3 55.300 10.0 80.0 1",
        "# 4 gn_4 55.300 10.0 80.0 1",
        "</GasNode>",
        "<GasPipe>",
        "@ idx name i_node j_node conductance run_stat",
        "# 1 gp_1 1 2 2400.000 1",
        "# 2 gp_2 2 3 8500.000 1",
        "# 3 gp_3 1 3 2400.000 1",
        "# 4 gp_4 3 4 9200.000 1",
        "# 5 gp_5 2 4 9200.000 1",
        "</GasPipe>",
        "<GasSource>",
        "@ idx name node control_type pressure_set flow_set run_stat",
        "# 1 gsrc_1 1 PRESSURE 55.400 0.0 1",
        "</GasSource>",
        "<GasLoad>",
        "@ idx name node flow_set run_stat",
        "# 1 gld_1 2 0.0120 1",
        "# 2 gld_2 4 0.0150 1",
        "</GasLoad>",
    ]
    e_file = tmp_path / "high_cond_gas.e"
    e_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    lf_params = PowerFlowParameters(
        tol=1.0e-8,
        max_iter=50,
        min_voltage=0.2,
        divergence_threshold=1.0e8,
    )
    solver = GasPowerFlowCalc(load_gas_network_from_e_file(e_file), parameters=lf_params, tol=1.0e-8)
    rc = solver.run()
    assert rc == 0
    assert solver.converged
    p_vals = np.asarray([nd.pressure for nd in solver.network.nodes], dtype=np.float64)
    assert np.all(np.isfinite(p_vals))
    assert float(p_vals.min()) > 55.0 and float(p_vals.max()) <= 55.5


def test_jacobi_cauchy_schwarz_leverage_bound_exact_inequality() -> None:
    """验证无量纲杠杆率严格不等式 w_i * H_ii >= mu_dom[i] 恒成立，且树枝准临界测点被精确识别。"""
    rng = np.random.default_rng(20261130)
    n_state = 24
    rows_r, rows_c, rows_v, weights = [], [], [], []
    row_id = 0
    # 前 16 个状态构造冗余网状支路与母线测点
    for k in range(16):
        rows_r.append(row_id)
        rows_c.append(k)
        rows_v.append(1.0)
        weights.append(400.0)
        row_id += 1
    for _ in range(28):
        u, v = rng.choice(16, size=2, replace=False)
        rows_r.extend([row_id, row_id])
        rows_c.extend([int(u), int(v)])
        rows_v.extend([1.2, -1.2])
        weights.append(float(rng.choice([50.0, 200.0, 1000.0])))
        row_id += 1
    # 后 8 个状态构造“1条高权树枝真实测点 + 1条极弱伪量测(w=1e-4)”准临界结构
    quasi_crit_rows = []
    for k in range(16, n_state):
        quasi_crit_rows.append(row_id)
        rows_r.extend([row_id, row_id])
        rows_c.extend([k - 8, k])
        rows_v.extend([1.0, -1.0])
        weights.append(500.0)
        row_id += 1
        # 兜底弱先验伪量测
        rows_r.append(row_id)
        rows_c.append(k)
        rows_v.append(1.0)
        weights.append(1.0e-4)
        row_id += 1

    H = csr_matrix((rows_v, (rows_r, rows_c)), shape=(row_id, n_state), dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    G = (H.T @ diags(w) @ H).toarray()
    G_inv = np.linalg.inv(G)
    exact_lev = measurement_leverage(H, G_inv)
    exact_dimless = w * exact_lev

    mu_dom, _ = _jacobi_diagonal_leverage_bounds(H, w)
    assert np.all(exact_dimless + 1.0e-11 >= mu_dom)
    for r_qc in quasi_crit_rows:
        assert mu_dom[r_qc] > 0.999999

    fast_lev = estimate_fast_jacobi_leverage(H, w)
    assert fast_lev is not None
    _, crit_mask = compute_normalized_residuals_for_bad_data(np.ones(row_id) * 0.1, w, fast_lev)
    for r_qc in quasi_crit_rows:
        assert bool(crit_mask[r_qc])


def test_deattenuated_threshold_and_monotone_scale_memory() -> None:
    """伪零自由度原子剥离与多轮单调尺度记忆应防止阈值被树枝点稀释及逐轮剥洋葱坍缩。"""
    rng = np.random.default_rng(20261131)
    n_high = 180
    n_quasi_zero = 140
    m = n_high + n_quasi_zero
    # 真实背景噪声膨胀约 3.2 倍，混入 44% 准零插值点
    high_vals = np.abs(rng.normal(0.0, 3.2, size=n_high))
    zero_vals = rng.uniform(1.0e-4, 1.5e-2, size=n_quasi_zero)
    norm = np.concatenate([high_vals, zero_vals])
    w = np.full(m, 100.0, dtype=np.float64)
    grp = np.full(m, 52, dtype=np.int64)
    lev = np.concatenate([
        np.full(n_high, 0.35 / 100.0, dtype=np.float64),
        np.full(n_quasi_zero, 0.70 / 100.0, dtype=np.float64),
    ])

    mem: dict[int, float] = {}
    tau1, row_thr1 = compute_adaptive_bad_threshold(
        3.0,
        m,
        normalized=norm,
        weights=w,
        group_ids=grp,
        leverage=lev,
        bucket_scale_memory=mem,
        update_scale_memory=True,
        min_bucket_size=8,
    )
    assert row_thr1 is not None
    thr_round1 = float(row_thr1[0])
    # 未被 44% 伪零点稀释锁死在标量阈值 tau1(~3.74)，应合理膨胀至 > 8.5
    assert thr_round1 > max(8.5, 2.2 * tau1)

    # 模拟多轮误删掉高值尾部点后样本中位数下跌，单调记忆应守住 >= 0.92 * thr_round1
    shrunk_norm = norm.copy()
    shrunk_norm[:n_high] *= 0.45
    _, row_thr2 = compute_adaptive_bad_threshold(
        3.0,
        m,
        normalized=shrunk_norm,
        weights=w,
        group_ids=grp,
        leverage=lev,
        bucket_scale_memory=mem,
        update_scale_memory=True,
        min_bucket_size=8,
    )
    assert row_thr2 is not None
    assert float(row_thr2[0]) >= 0.919 * thr_round1


def test_subgaussian_uniform_voltage_envelope_unmasks_gross_errors() -> None:
    """有界均匀随机偏差下标幺电压桶应激活亚高斯紧致包络：零误报健康点且检出中等强粗差。"""
    rng = np.random.default_rng(20261132)
    n_clean = 920
    n_bad = 40
    m = n_clean + n_bad
    # 正常点均匀分布在 [0, 3.6]（p50 ~ 1.8, p75 ~ 2.7, p75/p50 ~ 1.50），强粗差落在 [7.8, 9.8]
    clean_v = rng.uniform(0.05, 3.60, size=n_clean)
    bad_v = rng.uniform(7.80, 9.80, size=n_bad)
    norm = np.concatenate([clean_v, bad_v])
    w = np.full(m, 400.0, dtype=np.float64)
    grp = np.full(m, 11, dtype=np.int64)
    lev = np.full(m, 0.20 / 400.0, dtype=np.float64)  # S_ii = 0.80

    _, row_thr = compute_adaptive_bad_threshold(
        3.0,
        5000,
        normalized=norm,
        weights=w,
        group_ids=grp,
        leverage=lev,
        min_bucket_size=12,
    )
    assert row_thr is not None
    thr_v = float(row_thr[0])
    # 高斯重尾公式原本会推高至 ~12.5 漏光全部 [7.8, 9.8] 粗差；亚高斯包络应落在 [5.8, 7.65] 区间
    assert 5.5 <= thr_v <= 7.65
    fp = int(np.count_nonzero(norm[:n_clean] > row_thr[:n_clean]))
    tp = int(np.count_nonzero(norm[n_clean:] > row_thr[n_clean:]))
    assert fp == 0
    assert tp == n_bad


def test_heat_se_supply_return_decoupling_and_terminal_fallback_safety(tmp_path: Path) -> None:
    """热网状态估计应将供水温度(组3)与回水温度(组6)解耦分桶，且不存在未定义 ~protected_mask。"""
    src_code = inspect.getsource(HeatStateEstimator._estimate_with_bad_data_removal_impl)
    assert "~protected_mask" not in src_code

    e_text = "\n".join(
        [
            "<HeatMedium>",
            "@ density heat_capacity ambient_temperature temperature flow_factor",
            "# 998.0 4.186 20.0 353.15 1.0",
            "</HeatMedium>",
            "<HeatNode>",
            "@ idx name pressure temperature supply_temperature return_temperature run_stat",
            "# 1 hn1 10.0 95.0 95.0 45.0 1",
            "# 2 hn2 8.5 94.0 94.0 45.0 1",
            "# 3 hn3 7.0 93.0 93.0 45.0 1",
            "</HeatNode>",
            "<HeatSource>",
            "@ idx name node supply_node return_node control_type pressure_set flow_set alpha flow_min flow_max supply_temperature run_stat",
            "# 1 hs1 1 - - PRESSURE 10.0 0.0 1.0 0.0 50.0 95.0 1",
            "</HeatSource>",
            "<HeatLoad>",
            "@ idx name node supply_node return_node mass_flow heat_power run_stat",
            "# 1 hl1 3 - - 1.5 50.0 1",
            "</HeatLoad>",
            "<HeatPipe>",
            "@ idx name i_node j_node conductance heat_loss run_stat",
            "# 1 hp1 1 2 15.0 1e-5 1",
            "# 2 hp2 2 3 15.0 1e-5 1",
            "</HeatPipe>",
        ]
    )
    e_file = tmp_path / "mini_heat_dual.e"
    e_file.write_text(e_text + "\n", encoding="utf-8")
    net = load_heat_network_from_e_file(e_file)
    meas = [
        Measurement(1, "m1", "HeatNode", "hn1", "PRESSURE", 100.0, True, 10.0, 0),
        Measurement(2, "m2", "HeatNode", "hn2", "PRESSURE", 100.0, True, 9.85, 0),
        Measurement(3, "m3", "HeatNode", "hn3", "PRESSURE", 100.0, True, 9.70, 0),
        Measurement(4, "m4", "HeatNode", "hn1", "T_SUPPLY", 25.0, True, 95.0, 0),
        Measurement(5, "m5", "HeatNode", "hn2", "T_SUPPLY", 25.0, True, 94.9, 0),
        Measurement(6, "m6", "HeatNode", "hn3", "T_RETURN", 25.0, True, 45.1, 0),
    ]
    se_params = StateEstimationParameters(
        tol=1e-5,
        max_iter=80,
        diff_step=1e-6,
        flat_start=True,
        bad_threshold=3.0,
        max_remove=None,
        targeted_pseudo_measurement_max=100,
        targeted_pseudo_measurement_redundancy_ratio=1.2,
        targeted_pseudo_measurement_step=1,
        voltage_floor=0.18,
        min_current_voltage=0.25,
        power_flow_tol=1e-6,
        power_flow_max_iter=50,
        power_flow_min_voltage=0.2,
    )
    est = HeatStateEstimator(net, measurements=meas, parameters=se_params, flat_start=True)
    rc = est.run(remove_bad_data=True)
    assert rc == 0
    grp_ids = getattr(est, "_last_fluid_group_ids", None)
    assert grp_ids is not None
    assert 3 in set(grp_ids.tolist())
    assert 6 in set(grp_ids.tolist())


def test_multi_energy_inexact_stop_decoupling_and_large_dual_kkt() -> None:
    """验证多能估计器显式解耦 _allow_bdr_inexact_stop，且超 5000 行等式约束稀疏对偶投影精确消元法向反力。"""
    sig = inspect.signature(HybridStateEstimator._estimate_multi_energy)
    assert "_allow_bdr_inexact_stop" in sig.parameters
    assert sig.parameters["_allow_bdr_inexact_stop"].default is False

    # 构造 5,200 行稀疏等式约束流形（超出原 5,000 行硬截断），验证稀疏正规对偶消元精确恢复切空间零梯度
    n_eq = 5200
    n_st = 5201
    rows_e = np.repeat(np.arange(n_eq, dtype=np.int32), 2)
    cols_e = np.empty(2 * n_eq, dtype=np.int32)
    cols_e[0::2] = np.arange(n_eq, dtype=np.int32)
    cols_e[1::2] = np.arange(1, n_eq + 1, dtype=np.int32)
    vals_e = np.tile(np.array([1.0, -1.0], dtype=np.float64), n_eq)
    H_eq_pu = csr_matrix((vals_e, (rows_e, cols_e)), shape=(n_eq, n_st))

    rng = np.random.default_rng(20261133)
    true_lam = rng.normal(0.0, 5.0, size=n_eq)
    # 纯法向反力梯度：g_neq = -H_eq^T * true_lam，在约束流形切空间上的真实 KKT 梯度应严格为 0
    rhs_pu_m = -np.asarray(H_eq_pu.T @ true_lam, dtype=np.float64).ravel()

    rhs_eq_dual = -np.asarray(H_eq_pu @ rhs_pu_m, dtype=np.float64).ravel()
    G_dual = (H_eq_pu @ H_eq_pu.T).tocsc()
    reg_dual = np.maximum(1.0e-9 * np.asarray(G_dual.diagonal(), dtype=np.float64), 1.0e-10)
    G_dual = G_dual + diags(reg_dual, format="csc")
    lam_star, _ = NormalEquationSolver(assume_fixed_pattern=False).solve(
        G_dual, rhs_eq_dual, return_factor_diag=False
    )
    kkt_residual = rhs_pu_m + np.asarray(H_eq_pu.T @ lam_star, dtype=np.float64).ravel()
    assert float(np.max(np.abs(rhs_pu_m))) > 5.0
    assert float(np.max(np.abs(kkt_residual))) < 1.0e-6
