"""第十二轮三维重构专项单元测试：
验证数学新原理（双端下界异方差学生化、有效支撑子空间 ALM 投影、奇三次 Hermite C^1 流量核）、
算法新方法（跨物理通道分层公平配额选批）及程序 Bug 修复的正确性与零回归性质。
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest
from scipy.sparse import csr_matrix

from algorithm_parameters import PowerFlowParameters, StateEstimationParameters
from lfcore.dc_lf import DCPowerFlowCalc
from lfcore.fluid_lf import FluidPowerFlowCalc
from model.meas_model import DEVICE_TYPE_DCPowerBalance
from secore.dc_se import DCStateEstimator
from model.fluid_model import (
    FluidEdge,
    FluidLoad,
    FluidMedium,
    FluidNetwork,
    FluidNode,
    FluidSource,
)
from secore.se_math import (
    compute_adaptive_bad_threshold,
    run_equilibrated_alm_manifold_projection,
    select_independent_bad_data_batch,
)


def test_passive_flow_cubic_hermite_c1_continuity() -> None:
    """奇三次 Hermite 平方根流量核在零压差与过渡边界处必须严格保持 C^1 连续与有限差分自洽。"""
    cond = np.array([12.5, 80.0, 350.0], dtype=np.float64)
    d0 = 1.0e-10
    # 边界左右极限 C^1 连续性与一阶泰勒展开自洽校验
    eps = 1.0e-15
    f_mid, df_mid = FluidPowerFlowCalc._passive_flow_and_derivative(cond, np.full(3, d0))
    f_left, df_left = FluidPowerFlowCalc._passive_flow_and_derivative(cond, np.full(3, d0 - eps))
    f_right, df_right = FluidPowerFlowCalc._passive_flow_and_derivative(cond, np.full(3, d0 + eps))
    assert np.allclose(f_right - f_left, 2.0 * eps * df_mid, rtol=1e-4, atol=1e-13)
    assert np.allclose(df_left, df_mid, rtol=1e-4, atol=1e-9)
    assert np.allclose(df_right, df_mid, rtol=1e-4, atol=1e-9)

    # 零压差邻域内解析导数与中心有限差分严格一致（消除原实现 100~10000 倍切线失配）
    test_deltas = np.array([-7.3e-11, -1.2e-13, 0.0, 4.5e-12, 8.9e-11], dtype=np.float64)
    h = 1.0e-15
    for c_val in cond.tolist():
        c_vec = np.full(test_deltas.size, c_val, dtype=np.float64)
        _, df_ana = FluidPowerFlowCalc._passive_flow_and_derivative(c_vec, test_deltas)
        f_p, _ = FluidPowerFlowCalc._passive_flow_and_derivative(c_vec, test_deltas + h, return_derivative=False)
        f_m, _ = FluidPowerFlowCalc._passive_flow_and_derivative(c_vec, test_deltas - h, return_derivative=False)
        df_fd = (f_p - f_m) / (2.0 * h)
        assert np.allclose(df_ana, df_fd, rtol=1e-5, atol=1e-6)


def test_bi_bounded_heteroscedastic_studentization_zero_masking() -> None:
    """同号双端下界异方差校准必须保护正常重载支路零误删，且对虚高/掉零/反号粗差保持零掩蔽。"""
    rng = np.random.default_rng(20261201)
    # 160 条轻载末梢支路 (~0.05) + 40 条重载主干支路 (~8.0)，统一叠加 18% 比例偏差
    n_light, n_heavy = 160, 40
    z_true = np.concatenate([
        rng.uniform(0.02, 0.08, size=n_light),
        rng.uniform(5.0, 12.0, size=n_heavy),
    ])
    rel_err = rng.uniform(-0.18, 0.18, size=z_true.size)
    z_meas = z_true * (1.0 + rel_err)
    z_est = z_true * (1.0 + 0.15 * rel_err)
    weights = np.full(z_true.size, 100.0, dtype=np.float64)
    groups = np.full(z_true.size, 12, dtype=np.int64)

    # 注入 3 类典型强粗差：
    # [0] 轻载支路虚高粗差 (0.04 -> 2.50)
    z_meas[0] = 2.50
    z_est[0] = 0.06
    # [1] 重载支路掉零粗差 (8.0 -> 0.02)
    z_true[n_light] = 8.50
    z_meas[n_light] = 0.02
    z_est[n_light] = 8.10
    # [2] 重载支路反号粗差 (+9.0 -> -9.0)
    z_true[n_light + 1] = 9.00
    z_meas[n_light + 1] = -9.00
    z_est[n_light + 1] = 8.60

    residual = z_meas - z_est
    normalized = np.sqrt(weights) * np.abs(residual)
    scalar_thr, per_row_thr = compute_adaptive_bad_threshold(
        3.0,
        z_true.size,
        normalized=normalized,
        weights=weights,
        residual=residual,
        group_ids=groups,
        z_values=z_meas,
        z_est=z_est,
        min_bucket_size=12,
    )
    assert per_row_thr is not None
    bad_hits = set(np.flatnonzero(normalized > per_row_thr).tolist())
    # 三类粗差全部检出（零掩蔽）
    assert {0, n_light, n_light + 1}.issubset(bad_hits)
    # 其余 38 条正常重载主干支路零误删
    clean_heavy = set(range(n_light + 2, n_light + n_heavy))
    assert len(bad_hits & clean_heavy) == 0

    # 纯小高斯噪声退化性校验：不触发异方差膨胀
    clean_small_res = rng.normal(0.0, 0.08, size=z_true.size) / np.sqrt(weights)
    clean_small_norm = np.sqrt(weights) * np.abs(clean_small_res)
    _, clean_row_thr = compute_adaptive_bad_threshold(
        3.0,
        z_true.size,
        normalized=clean_small_norm,
        weights=weights,
        residual=clean_small_res,
        group_ids=groups,
        z_values=z_true + clean_small_res,
        z_est=z_true,
        min_bucket_size=12,
    )
    assert clean_row_thr is None or np.allclose(clean_row_thr, scalar_thr)


def test_channel_stratified_fair_batch_selection() -> None:
    """跨物理通道分层公平选批不得因有名值通道巨幅孤峰封杀标幺电压/压力通道候选。"""
    # 20 个完全解耦对角测量行：前 10 行为蒸汽比焓通道(group=54, norm~500)，后 10 行为母线电压通道(group=11, norm~7.5)
    n_rows = 20
    H = csr_matrix(np.eye(n_rows, dtype=np.float64))
    cand_rows = list(range(12))
    # 候选 0..5 为蒸汽比焓巨幅残差，候选 6..11 为标幺电压显著粗差
    cand_norms = [620.0, 580.0, 540.0, 510.0, 490.0, 470.0, 8.5, 8.1, 7.8, 7.4, 7.1, 6.9]
    row_thr = np.full(n_rows, 3.5, dtype=np.float64)
    row_thr[:10] = 45.0  # 比焓通道自适应阈值较高
    groups = np.array([54] * 10 + [11] * 10, dtype=np.int64)

    sel = select_independent_bad_data_batch(
        H,
        cand_rows,
        cand_norms,
        3.5,
        min_batch_norm=4.5,
        max_batch=6,
        min_hops=2,
        row_thresholds=row_thr,
        group_ids=groups,
    )
    sel_groups = {int(groups[cand_rows[k]]) for k in sel}
    # 两个物理通道均公平获得批删配额
    assert 54 in sel_groups and 11 in sel_groups
    assert len(sel) == 6


def test_active_support_subspace_alm_ignores_orthogonal_micro_columns() -> None:
    """守恒流形 ALM 投影必须严格冻结与等式集正交的微流准奇异列，避免全局信赖域被缩死为 0。"""
    # 状态 0, 1 构成紧零注入约束 x0 - x1 = 0；状态 2, 3, 4 为正交盲区微流温度列 (导数 3e-7 -> diag ~ 1e-12 > 1e-14)
    H_dense = np.array(
        [
            [1.0, 0.0, 0.0, 0.0, 0.0],       # x0 实测
            [0.0, 1.0, 0.0, 0.0, 0.0],       # x1 实测
            [1.0, -1.0, 0.0, 0.0, 0.0],      # 紧零注入等式行 eq_row=2
            [0.0, 0.0, 3.0e-7, 0.0, 0.0],    # 正交微流列 2
            [0.0, 0.0, 0.0, 3.0e-7, 0.0],    # 正交微流列 3
            [0.0, 0.0, 0.0, 0.0, 3.0e-7],    # 正交微流列 4
        ],
        dtype=np.float64,
    )
    H_sp = csr_matrix(H_dense)
    z_target = np.array([1.05, 0.95, 0.0, 10.0, -8.0, 12.0], dtype=np.float64)
    w_base = np.array([100.0, 100.0, 1.0e4, 16.0, 16.0, 16.0], dtype=np.float64)
    x0 = np.array([1.04, 0.96, 75.0, 72.0, 68.0], dtype=np.float64)

    def _eval(xv: np.ndarray):
        ze = H_dense @ xv
        return ze, z_target - ze

    ze0, r0 = _eval(x0)
    x_p, _, r_p, did_upd, final_err = run_equilibrated_alm_manifold_projection(
        x0,
        ze0,
        r0,
        w_base,
        np.array([2], dtype=np.intp),
        evaluate_fn=_eval,
        jacobian_fn=lambda _x: H_sp,
        tol_eq=1.0e-8,
        gamma=1.0e4,
    )
    assert did_upd is True
    assert final_err < 1.0e-8
    assert abs(r_p[2]) < 1.0e-8
    # 正交微流列 2, 3, 4 严格保持零位移
    assert np.allclose(x_p[2:], x0[2:], atol=0.0, rtol=0.0)


def test_symmetric_loop_heat_load_flow_block_triangular_convergence() -> None:
    """含零压差对称环路的热网潮流应通过奇三次 C^1 核与分块三角消元精确收敛。"""
    net = FluidNetwork(
        prefix="Heat",
        potential_power=1,
        thermal=True,
        medium=FluidMedium(density=980.0, heat_capacity=4.184, ambient_temperature=10.0),
        nodes=[
            FluidNode(1, "hn_1", pressure=6.00, supply_temperature=90.0, return_temperature=50.0),
            FluidNode(2, "hn_2", pressure=5.50, supply_temperature=88.0, return_temperature=50.0),
            FluidNode(3, "hn_3", pressure=5.50, supply_temperature=88.0, return_temperature=50.0),
            FluidNode(4, "hn_4", pressure=5.00, supply_temperature=85.0, return_temperature=50.0),
        ],
        pipes=[
            FluidEdge(1, "hp_1", 1, 2, "pipe", conductance=10.0, heat_loss=0.002),
            FluidEdge(2, "hp_2", 1, 3, "pipe", conductance=10.0, heat_loss=0.002),
            FluidEdge(3, "hp_bridge", 2, 3, "pipe", conductance=25.0, heat_loss=0.001),
            FluidEdge(4, "hp_3", 2, 4, "pipe", conductance=10.0, heat_loss=0.002),
            FluidEdge(5, "hp_4", 3, 4, "pipe", conductance=10.0, heat_loss=0.002),
        ],
        sources=[
            FluidSource(1, "hsrc_1", node=1, control_type="PRESSURE", pressure_set=6.00, supply_temperature=95.0),
        ],
        loads=[
            FluidLoad(1, "hld_2", node=2, flow_set=5.0, heat_power=600.0),
            FluidLoad(2, "hld_3", node=3, flow_set=5.0, heat_power=600.0),
            FluidLoad(3, "hld_4", node=4, flow_set=10.0, heat_power=1200.0),
        ],
    )
    lf_params = PowerFlowParameters(tol=1.0e-6, max_iter=50, min_voltage=0.1, divergence_threshold=1.0e6)
    calc = FluidPowerFlowCalc(net, parameters=lf_params, result_mode="array")
    calc.prepare()
    rc = calc.run()
    assert rc == 0 and calc.converged
    assert calc.normF < calc.tol
    # 对称桥接管 hp_bridge 两端压差严格为 0，流量严格为 0
    assert abs(float(calc.edge_flow[2])) < 1.0e-12


def test_ultra_low_resistance_dc_tight_zi_stiffness_cap(tmp_path: Path) -> None:
    """超低阻直流母线在共存极端高精度参考测点时，紧零注入权重不得被 max_w 锁死为奇异刚度，且零注入精确闭合。"""
    dc_e = tmp_path / "dc_ultralow.e"
    dc_e.write_text(
        "\n".join(
            [
                "<Model>",
                "@ name p_base u_unit p_unit i_unit",
                "# dc_ultralow 100.0 kV MW kA",
                "</Model>",
                "<DCNode>",
                "@ idx name vbase v_init v_min v_max island run_stat",
                "# 1 d1 400.0 400.0 340.0 460.0 1 1",
                "# 2 d2 400.0 400.0 340.0 460.0 1 1",
                "# 3 d3 400.0 400.0 340.0 460.0 1 1",
                "</DCNode>",
                "<DCBranch>",
                "@ idx name i_node j_node r run_stat",
                "# 1 dbr12 1 2 0.0001 1",
                "# 2 dbr23 2 3 0.0001 1",
                "</DCBranch>",
                "<DCGenerator>",
                "@ idx name node control_type p_set v_set alpha run_stat",
                "# 1 dg1 1 V 0.0 402.0 1.0 1",
                "</DCGenerator>",
                "<DCLoad>",
                "@ idx name node pbase pv0 pv1 pv2 run_stat",
                "# 1 dld3 3 120.0 1.0 0.0 0.0 1",
                "</DCLoad>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    lf_params = PowerFlowParameters(tol=1.0e-9, max_iter=60, min_voltage=0.1, divergence_threshold=1.0e6)
    lf = DCPowerFlowCalc.from_file_fast(dc_e, parameters=lf_params, result_mode="full")
    lf.prepare()
    assert lf.run() == 0
    v_bus = lf.result["bus"]
    # 注入一个极端高权重 1.5e7 的电压测点与常规权重 100 的负荷/支路测点，节点 d2 为纯零注入超低阻母线
    dc_m = tmp_path / "dc_ultralow.meas"
    dc_m.write_text(
        "\n".join(
            [
                "<Measurement>",
                "@ idx name dev_type dev_name meas_type weight valid value status",
                f"# 1 m1 DCNode d1 V 15000000.0 1 {float(v_bus[0, 2]):.6f} 0",
                f"# 2 m2 DCNode d3 V 100.0 1 {float(v_bus[2, 2]):.6f} 0",
                "# 3 m3 DCLoad dld3 P_LOAD 100.0 1 120.0 0",
                "</Measurement>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    se_params = StateEstimationParameters(
        tol=1.0e-6,
        max_iter=50,
        diff_step=1.0e-6,
        flat_start=True,
        bad_threshold=3.5,
        max_remove=None,
        pseudo_measurement_weight_v=0.1,
        pseudo_measurement_weight_pq=0.01,
        targeted_pseudo_measurement_max=200,
        targeted_pseudo_measurement_redundancy_ratio=0.0,
        targeted_pseudo_measurement_step=10,
        voltage_floor=0.1,
        min_current_voltage=1.0e-3,
        power_flow_tol=1.0e-8,
        power_flow_max_iter=50,
        power_flow_min_voltage=0.1,
    )
    est = DCStateEstimator(dc_e, dc_m, parameters=se_params, flat_start=True)
    res, _ = est.estimate_with_bad_data_removal()
    assert res.converged
    tbl = res.measurement_table
    bal_rows = np.flatnonzero(np.asarray(tbl.device_type_code, dtype=np.int16) == int(DEVICE_TYPE_DCPowerBalance))
    assert bal_rows.size == 1
    # 紧零注入权重既满足 >= 1e5 紧约束识别下界，又未被 10*max_w=1.5e8 锁死在奇异高位
    w_bal = float(tbl.weight[bal_rows[0]])
    assert 1.0e5 <= w_bal < 1.0e7
    assert abs(float(res.residual[bal_rows[0]])) < 1.0e-6

