# -*- coding: utf-8 -*-
"""第 21 轮针对 R15~R18 历史问题集三维治本修复的回归单元测试。"""

import numpy as np
import pytest
from scipy.sparse import csc_matrix, csr_matrix, diags

import algorithm_parameters
from model.gas_model import load_gas_network_from_e_file
from model.steam_model import load_steam_network_from_e_file
from secore.gas_se import GasStateEstimator
from secore.se_math import (
    _solve_normal_equations_no_cholmod,
    newton_lookahead_residual,
)
from secore.steam_se import SteamStateEstimator

SE_PARAMS = algorithm_parameters.StateEstimationParameters(
    tol=1e-6,
    max_iter=60,
    diff_step=1e-6,
    flat_start=False,
    bad_threshold=3.0,
    max_remove=10,
    pseudo_measurement_weight_v=0.1,
    pseudo_measurement_weight_pq=0.01,
    targeted_pseudo_measurement_max=200,
    targeted_pseudo_measurement_redundancy_ratio=0.0,
    targeted_pseudo_measurement_step=10,
    voltage_floor=0.1,
    min_current_voltage=1e-3,
    power_flow_tol=1e-8,
    power_flow_max_iter=50,
    power_flow_min_voltage=0.1,
)


def test_no_cholmod_large_ill_conditioned_sparse_never_allocates_dense(monkeypatch):
    """验证 n > 2048 的极端跨量纲病态稀疏正规方程不触发 .toarray() 稠密分配，且对称均衡岭正则准确求解。"""
    n = 2400
    scales = np.where(np.arange(n) % 2 == 0, 1.0e10, 1.0e-10)
    main_diag = scales * scales * 4.0
    off_diag = -scales[:-1] * scales[1:]
    G = diags([off_diag, main_diag, off_diag], offsets=[-1, 0, 1], shape=(n, n), format="csc")
    x_true = np.linspace(-1.0, 1.0, n) / scales
    rhs = np.asarray(G @ x_true, dtype=np.float64)

    # 模拟初始未均衡 SuperLU 因极端主元跨度失败，强制验证均衡稀疏正则分支且严禁调用 .toarray()
    import secore.se_math as sm_mod

    orig_splu = sm_mod.SP_SPLU
    call_idx = [0]

    def guarded_splu(mat, *args, **kwargs):
        call_idx[0] += 1
        if call_idx[0] <= 2:
            raise RuntimeError("simulated unscaled SuperLU pivot failure")
        return orig_splu(mat, *args, **kwargs)

    monkeypatch.setattr(sm_mod, "SP_SPLU", guarded_splu)
    monkeypatch.setattr(
        sm_mod,
        "SP_SPSOLVE",
        lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("simulated spsolve failure")),
    )
    monkeypatch.setattr(
        csc_matrix,
        "toarray",
        lambda self, *a, **k: (_ for _ in ()).throw(AssertionError("Dense .toarray() must never be called for n > 2048")),
    )

    sol, fdiag = _solve_normal_equations_no_cholmod(G, rhs, return_factor_diag=True)
    assert sol.shape == (n,)
    assert np.all(np.isfinite(sol))
    assert fdiag is not None and np.all(np.isfinite(fdiag))
    rel_err = np.linalg.norm(G @ sol - rhs) / max(np.linalg.norm(rhs), 1.0e-30)
    assert rel_err < 1.0e-7

    # 全零奇异大矩阵亦不得调用 .toarray()，应安全返回 NaN 交由上层 LM 阻尼升级处理
    G_zero = csc_matrix((n, n), dtype=np.float64)
    monkeypatch.setattr(sm_mod, "SP_SPLU", lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("singular")))
    sol_z, _ = _solve_normal_equations_no_cholmod(G_zero, np.ones(n), return_factor_diag=False)
    assert sol_z.shape == (n,)
    assert np.all(np.isnan(sol_z))


def test_newton_lookahead_residual_preserves_gross_error_on_decoupled_column():
    """验证一步牛顿前瞻在 q≈0 局部脱耦列发生巨幅非物理线性跳跃时不抹零真实强粗差，同时剥离良态列暂态。"""
    # 列 0 为良态状态（暂态偏移 0.3，无粗差），列 1 为 q≈0 近似脱耦流量列（本构斜率 1e-8，挂有 -5000 巨型粗差）
    H_pu = csr_matrix(
        np.array(
            [
                [1.0, 0.0],
                [1.0, 0.0],
                [0.0, 1.0e-8],  # 近零切线退化本构行
                [0.0, 1.0],     # 巨型流量粗差行
            ],
            dtype=np.float64,
        )
    )
    weights = np.array([100.0, 100.0, 1.0e6, 1000.0], dtype=np.float64)
    residual = np.array([0.30, 0.32, 0.0, -5000.0], dtype=np.float64)

    r_la = newton_lookahead_residual(H_pu, residual, weights, max_step_pu=2.0)
    assert r_la is not None
    # 良态列 0 的 0.31 共模未收敛暂态被一步牛顿前瞻精确剥离至 ~0.01
    assert abs(r_la[0]) < 0.02 and abs(r_la[1]) < 0.02
    # 脱耦列 1 发生 |du_1| ~ 5000 >> 2.0 的越界外推，前瞻残差必须保留原巨型粗差而非抹成 0
    assert abs(r_la[3] - (-5000.0)) < 1.0e-9


def test_mixed_gas_mesh_near_zero_flow_gross_error_not_masked_as_critical(tmp_path):
    """验证对称燃气菱形环网中 q=0 横联管段上的巨型流量粗差不被伪高杠杆掩蔽，剔除后零注入精确闭合。"""
    e_file = tmp_path / "gas_bridge.e"
    m_file = tmp_path / "gas_bridge.meas"
    e_file.write_text(
        "\n".join(
            [
                "<GasMedium>",
                "@ density compressibility molar_mass temperature flow_factor",
                "# 0.8 1.0 0.018 288.15 1.0",
                "</GasMedium>",
                "<GasNode>",
                "@ idx name pressure run_stat",
                "# 1 gn1 60.0 1",
                "# 2 gn2 55.0 1",
                "# 3 gn3 55.0 1",
                "# 4 gn4 50.0 1",
                "</GasNode>",
                "<GasSource>",
                "@ idx name node control_type pressure_set flow_set alpha flow_min flow_max run_stat",
                "# 1 gs1 1 PRESSURE 60.0 0.0 1.0 0.0 2000.0 1",
                "</GasSource>",
                "<GasLoad>",
                "@ idx name node flow_set run_stat",
                "# 1 gl4 4 40.0 1",
                "</GasLoad>",
                "<GasPipe>",
                "@ idx name i_node j_node conductance run_stat",
                "# 1 gp12 1 2 10.0 1",
                "# 2 gp13 1 3 10.0 1",
                "# 3 gp23 2 3 10.0 1",
                "# 4 gp24 2 4 10.0 1",
                "# 5 gp34 3 4 10.0 1",
                "</GasPipe>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    # 对称工况：gn2 与 gn3 均严格零注入且等压，横联桥支路 gp23 真实流量恒为 0.0；在 gp23 注入 +650 巨型粗差
    p1 = 60.0
    # 每条臂流量 20.0，Δ(P^2) = (20/10)^2 = 4 => P2 = P3 = sqrt(3600 - 4)
    p2 = float(np.sqrt(p1 * p1 - 4.0))
    p4 = float(np.sqrt(p2 * p2 - 4.0))
    m_file.write_text(
        "\n".join(
            [
                "<Measurement>",
                "@ idx name dev_type dev_name meas_type weight valid value",
                f"# 1 m_p1 GasNode gn1 PRESSURE 10000.0 1 {p1:.8f}",
                f"# 2 m_p2 GasNode gn2 PRESSURE 2500.0 1 {p2:.8f}",
                f"# 3 m_p3 GasNode gn3 PRESSURE 2500.0 1 {p2:.8f}",
                f"# 4 m_p4 GasNode gn4 PRESSURE 2500.0 1 {p4:.8f}",
                "# 5 m_f12 GasPipe gp12 FLOW_FROM 1000.0 1 20.0",
                "# 6 m_f13 GasPipe gp13 FLOW_FROM 1000.0 1 20.0",
                "# 7 m_f24 GasPipe gp24 FLOW_FROM 1000.0 1 20.0",
                "# 8 m_f34 GasPipe gp34 FLOW_FROM 1000.0 1 20.0",
                "# 9 m_bad_bridge GasPipe gp23 FLOW_FROM 2500.0 1 650.0",
                "# 10 m_load4 GasLoad gl4 FLOW 1000.0 1 40.0",
                "</Measurement>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    est = GasStateEstimator(load_gas_network_from_e_file(str(e_file)), str(m_file), parameters=SE_PARAMS)
    rc = est.run(remove_bad_data=True, verbose=False)
    assert rc == 0 and est.result.converged
    removed_ids = {int(item.measurement.idx) for item in est.bad_data}
    assert removed_ids == {9}

    tbl = est.result.measurement_table
    from model.meas_type import MEAS_TYPE_FLOW_BALANCE

    fb_mask = (np.asarray(tbl.meas_type_code, dtype=np.int16) == MEAS_TYPE_FLOW_BALANCE) & np.asarray(tbl.valid, dtype=bool)
    assert np.any(fb_mask)
    assert float(np.max(np.abs(est.result.residual[fb_mask]))) < 1.0e-5


def test_steam_advective_chain_upstream_outlier_does_not_swamp_downstream(tmp_path):
    """验证串联蒸汽管网中上游源头比焓偏移触发级联候选时，有向对流局部新息过滤豁免下游健康测点。"""
    e_file = tmp_path / "steam_chain.e"
    m_file = tmp_path / "steam_chain.meas"
    p_true = [10.0]
    for _ in range(5):
        p_true.append(float(np.sqrt(p_true[-1] ** 2 - (1.0 / 2.0) ** 2)))
    nodes = [f"# {i} sn{i} {p_true[i - 1]:.8f} 2950.0 1" for i in range(1, 7)]
    pipes = [f"# {i} sp{i} {i} {i + 1} 2.0 0.0 1" for i in range(1, 6)]
    e_file.write_text(
        "\n".join(
            [
                "<SteamMedium>",
                "@ heat_capacity ambient_enthalpy feedwater_enthalpy reference_enthalpy reference_temperature",
                "# 2.1 2500.0 419.0 2800.0 200.0",
                "</SteamMedium>",
                "<SteamNode>",
                "@ idx name pressure enthalpy run_stat",
                *nodes,
                "</SteamNode>",
                "<SteamSource>",
                "@ idx name node control_type pressure_set flow_set enthalpy_set alpha flow_min flow_max run_stat",
                "# 1 ss1 1 PRESSURE 10.0 1.0 2950.0 1.0 0.0 50.0 1",
                "</SteamSource>",
                "<SteamLoad>",
                "@ idx name node flow_set condensate_enthalpy run_stat",
                "# 1 sl6 6 1.0 419.0 1",
                "</SteamLoad>",
                "<SteamPipe>",
                "@ idx name i_node j_node conductance heat_loss run_stat",
                *pipes,
                "</SteamPipe>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    meas_lines = [
        "<Measurement>",
        "@ idx name dev_type dev_name meas_type weight valid value",
    ]
    idx_m = 1
    for i in range(1, 7):
        meas_lines.append(f"# {idx_m} mp{i} SteamNode sn{i} PRESSURE 400.0 1 {p_true[i - 1]:.8f}")
        idx_m += 1
    for i in range(1, 6):
        meas_lines.append(f"# {idx_m} mf{i} SteamPipe sp{i} FLOW_FROM 100.0 1 1.0")
        idx_m += 1
    for i in range(1, 7):
        h_val = 3450.0 if i == 2 else 2950.0
        meas_lines.append(f"# {idx_m} mh{i} SteamNode sn{i} ENTHALPY 4.0 1 {h_val:.4f}")
        idx_m += 1
    meas_lines.append("</Measurement>")
    m_file.write_text("\n".join(meas_lines) + "\n", encoding="utf-8")

    est = SteamStateEstimator(load_steam_network_from_e_file(str(e_file)), str(m_file), parameters=SE_PARAMS)
    rc = est.run(remove_bad_data=True, verbose=False)
    assert rc == 0 and est.result.converged
    removed_ids = {int(item.measurement.idx) for item in est.bad_data}
    assert removed_ids == {13}


def test_multi_energy_block_separable_projection_preserves_coupling_and_closes_electric_zi(tmp_path):
    """验证多能终端块可分流形投影纳入跨能域耦合方程，在气网存在残差时仍能独立闭合电网零注入至 < 1e-5。"""
    from model.meas_type import DEVICE_TYPE_ACPowerBalance
    from secore.hybrid_se import HybridStateEstimator

    e_file = tmp_path / "me_proj.e"
    m_file = tmp_path / "me_proj.meas"
    e_file.write_text(
        "\n".join(
            [
                "<Model>",
                "@ p_base u_unit p_unit i_unit",
                "# 100.0 kV MW kA",
                "</Model>",
                "<ACNode>",
                "@ idx name vbase voltage angle isl run_stat",
                "# 1 ac1 110.0 110.0 0.0 1 1",
                "# 2 ac2 110.0 109.2 -0.4 1 1",
                "# 3 ac3 110.0 108.5 -0.8 1 1",
                "</ACNode>",
                "<ACBranch>",
                "@ idx name i_node j_node r x b run_stat",
                "# 1 br12 1 2 0.002 0.02 0.0 1",
                "# 2 br23 2 3 0.002 0.02 0.0 1",
                "</ACBranch>",
                "<ACGenerator>",
                "@ idx name node control_type p_set q_set v_set alpha run_stat",
                "# 1 g1 1 SLACK 0.0 0.0 110.0 1.0 1",
                "# 2 g3 3 PV 20.0 0.0 108.5 1.0 1",
                "</ACGenerator>",
                "<GasMedium>",
                "@ density compressibility molar_mass temperature flow_factor",
                "# 0.8 1.0 0.018 288.15 1.0",
                "</GasMedium>",
                "<GasNode>",
                "@ idx name pressure run_stat",
                "# 1 gn1 50.0 1",
                "# 2 gn2 48.0 1",
                "</GasNode>",
                "<GasSource>",
                "@ idx name node control_type pressure_set flow_set alpha flow_min flow_max run_stat",
                "# 1 gs1 1 PRESSURE 50.0 0.0 1.0 0.0 500.0 1",
                "</GasSource>",
                "<GasLoad>",
                "@ idx name node flow_set run_stat",
                "# 1 gl2 2 1.2 1",
                "</GasLoad>",
                "<GasPipe>",
                "@ idx name i_node j_node conductance run_stat",
                "# 1 gp12 1 2 50.0 1",
                "</GasPipe>",
                "<GasToElectric>",
                "@ idx name gas_load_name electric_gen_name control_type g2e_coeff run_stat",
                "# 1 g2e1 gl2 g3 P 16.666667 1",
                "</GasToElectric>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    # ac2 为纯联络零注入交流母线
    m_file.write_text(
        "\n".join(
            [
                "<Measurement>",
                "@ idx name dev_type dev_name meas_type weight valid value",
                "# 1 m1 ACNode ac1 V 400.0 1 110.0",
                "# 2 m2 ACNode ac2 V 400.0 1 109.2",
                "# 3 m3 ACNode ac3 V 400.0 1 108.5",
                "# 4 m4 ACBranch br12 P_FROM 100.0 1 -20.0",
                "# 5 m5 ACBranch br12 Q_FROM 100.0 1 0.5",
                "# 6 m6 ACBranch br23 P_TO 100.0 1 20.0",
                "# 7 m7 ACBranch br23 Q_TO 100.0 1 0.5",
                "# 8 m8 ACGenerator g3 P_GEN 100.0 1 20.0",
                "# 9 m9 ACGenerator g3 Q_GEN 100.0 1 0.0",
                "# 10 m10 GasNode gn1 PRESSURE 400.0 1 50.0",
                "# 11 m11 GasNode gn2 PRESSURE 400.0 1 49.985",
                "# 12 m12 GasPipe gp12 FLOW_FROM 100.0 1 1.2",
                "# 13 m13 GasLoad gl2 FLOW 100.0 1 1.2",
                "</Measurement>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    est = HybridStateEstimator(e_file=str(e_file), meas_file=str(m_file), parameters=SE_PARAMS)
    est.run(remove_bad_data=True, verbose=False)
    res = est.multi_energy_estimate_result
    assert res.converged

    # 人为扰动 ac2 相角以制造电侧零注入失配，并验证终端投影独立闭合电侧零注入且不破坏耦合方程
    rows = np.asarray(res.multi_energy_rows, dtype=np.int64)
    tbl = est._multi_energy_measurement_table
    dt = np.asarray(tbl.device_type_code, dtype=np.int16)[rows]
    w = np.asarray(est._multi_energy_weight[rows], dtype=np.float64)
    ac_zi = (dt == DEVICE_TYPE_ACPowerBalance) & (w >= 1.0e4)
    assert np.any(ac_zi)

    perturbed = res.x.copy()
    a_cols = np.asarray(est._multi_energy_angle_cols, dtype=np.int64)
    perturbed[a_cols[0]] += 0.02
    res.x = perturbed
    res.z_est = est._evaluate_multi_energy(perturbed)[rows]
    est._multi_energy_measurement_residual(res.z_est, measurement_rows=rows, out=res.residual)
    assert float(np.max(np.abs(res.residual[ac_zi]))) > 1.0e-2

    proj_res = est._apply_multi_energy_terminal_projection(res, rows)
    assert float(np.max(np.abs(proj_res.residual[ac_zi]))) < 1.0e-5


def test_heterogeneous_gas_passive_flow_scaling_closes_trunk_zi(tmp_path):
    """验证强异构管径燃气网逐支路本构特征流量标幺化可消除主干大口径管道的信赖域步幅压缩并精确闭合零注入。"""
    from model.gas_model import load_gas_network_from_e_file
    from model.meas_type import MEAS_TYPE_FLOW_BALANCE
    from secore.gas_se import GasStateEstimator

    e_file = tmp_path / "het_gas.e"
    m_file = tmp_path / "het_gas.meas"
    # 主干管 gp12/gp23 大管导 c=60.0（gn2 为纯联络零注入），同时配 4 个微小负荷支管 demand=0.2 使全局 f_base=1.0
    e_file.write_text(
        "\n".join(
            [
                "<GasMedium>",
                "@ density compressibility molar_mass temperature flow_factor",
                "# 0.8 1.0 0.018 288.15 1.0",
                "</GasMedium>",
                "<GasNode>",
                "@ idx name pressure run_stat",
                "# 1 gn1 60.0 1",
                "# 2 gn2 56.0 1",
                "# 3 gn3 52.0 1",
                "# 4 gn4 59.9 1",
                "# 5 gn5 59.9 1",
                "# 6 gn6 59.9 1",
                "# 7 gn7 59.9 1",
                "</GasNode>",
                "<GasSource>",
                "@ idx name node control_type pressure_set flow_set alpha flow_min flow_max run_stat",
                "# 1 gs1 1 PRESSURE 60.0 0.0 1.0 0.0 5000.0 1",
                "</GasSource>",
                "<GasLoad>",
                "@ idx name node flow_set run_stat",
                "# 1 gl3 3 900.0 1",
                "# 2 gl4 4 0.2 1",
                "# 3 gl5 5 0.2 1",
                "# 4 gl6 6 0.2 1",
                "# 5 gl7 7 0.2 1",
                "</GasLoad>",
                "<GasPipe>",
                "@ idx name i_node j_node conductance run_stat",
                "# 1 gp12 1 2 60.0 1",
                "# 2 gp23 2 3 60.0 1",
                "# 3 gp14 1 4 0.5 1",
                "# 4 gp15 1 5 0.5 1",
                "# 5 gp16 1 6 0.5 1",
                "# 6 gp17 1 7 0.5 1",
                "</GasPipe>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    # 精确稳态：pi_1 = 3600, q_trunk = 900 => delta_pi = (900/60)^2 = 225 => pi_2 = 3375, pi_3 = 3150
    p2 = float(np.sqrt(3375.0))
    p3 = float(np.sqrt(3150.0))
    p_leaf = float(np.sqrt(3600.0 - (0.2 / 0.5) ** 2))
    m_file.write_text(
        "\n".join(
            [
                "<Measurement>",
                "@ idx name dev_type dev_name meas_type weight valid value",
                "# 1 m1 GasNode gn1 PRESSURE 400.0 1 60.0",
                f"# 2 m2 GasNode gn2 PRESSURE 400.0 1 {p2:.8f}",
                f"# 3 m3 GasNode gn3 PRESSURE 400.0 1 {p3:.8f}",
                f"# 4 m4 GasNode gn4 PRESSURE 400.0 1 {p_leaf:.8f}",
                f"# 5 m5 GasNode gn5 PRESSURE 400.0 1 {p_leaf:.8f}",
                f"# 6 m6 GasNode gn6 PRESSURE 400.0 1 {p_leaf:.8f}",
                f"# 7 m7 GasNode gn7 PRESSURE 400.0 1 {p_leaf:.8f}",
                "# 8 m8 GasPipe gp12 FLOW_FROM 100.0 1 900.0",
                "# 9 m9 GasPipe gp12 FLOW_TO 100.0 1 2500.0",
                "# 10 m10 GasPipe gp23 FLOW_FROM 100.0 1 900.0",
                "</Measurement>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    est = GasStateEstimator(load_gas_network_from_e_file(str(e_file)), str(m_file), parameters=SE_PARAMS)
    rc = est.run(remove_bad_data=True, verbose=False)
    assert rc == 0 and est.result.converged
    assert est._pipe_flow_base() == pytest.approx(1.0)
    alm_scales = est.alm_projection_state_scales(est.result.x)
    assert float(alm_scales[est.base_passive_flow]) > 100.0
    tbl = est.result.measurement_table
    zi_mask = np.asarray(tbl.meas_type_code, dtype=np.int16) == MEAS_TYPE_FLOW_BALANCE
    assert np.any(zi_mask)
    assert float(np.max(np.abs(est.result.residual[zi_mask]))) < 1.0e-5

