# -*- coding: utf-8 -*-
"""第 9 轮全库深度审计与 egh_2013/sc2 收敛性根治定向回归测试。"""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.sparse import csc_matrix, csr_matrix, diags


def test_r28_wls_solver_invalidate_cached_factor_and_superlu_singular() -> None:
    """验证只读因子失效不抛 AttributeError，以及 SuperLU 对 200 维奇异阵准确判定缺秩。"""
    from secore.se_math import CholmodAAtNormalEquationSolver, _solve_normal_equations_no_cholmod

    solver = CholmodAAtNormalEquationSolver()
    # 确认 invalidate_cached_factor 可安全清除底层缓存而不触发只读 property AttributeError
    solver.invalidate_cached_factor()
    assert solver.last_linear_factor is None
    assert solver.last_cholmod_factor is None

    # 构造 200 维稀疏对称奇异正半定矩阵（第 199 行/列全零，rank=199 < 200）
    n = 200
    d = np.ones(n, dtype=np.float64)
    d[-1] = 0.0
    G = diags(d, format="csc")
    rhs = np.ones(n, dtype=np.float64)
    rhs[-1] = 0.0
    x, fdiag = _solve_normal_equations_no_cholmod(G, rhs, return_factor_diag=True)
    # 奇异阵触发正则化或相对主元剔除，严禁返回全正假对角线伪装满秩
    assert fdiag is None
    assert x is not None


def test_r28_versioned_factor_guard_and_nan_leverage_critical() -> None:
    """验证过期版本因子被 Woodbury 快路径拒用，且 NaN 杠杆率纳入临界掩码不按 7.07x 虚高放大。"""
    from secore.se_math import (
        VersionedCholmodFactor,
        compute_adaptive_bad_threshold,
        compute_normalized_residuals_for_bad_data,
        exact_leverage_for_candidate_rows,
        new_bdr_scale_memory,
    )

    class _DummyBase:
        def __call__(self, rhs):
            return rhs

        def cholesky_inplace(self, *_args, **_kwargs):
            return self

    vf = VersionedCholmodFactor(_DummyBase(), factorized=True)
    assert vf._numeric_version == 1 and vf._factorized is True
    vf.cholesky_inplace()
    assert vf._numeric_version == 3

    # 未分解或已关闭的 VersionedCholmodFactor 必须被 exact_leverage_for_candidate_rows 拒用（返回 None）
    H = csr_matrix(np.eye(4, dtype=np.float64))
    w = np.ones(4, dtype=np.float64)
    vf_bad = VersionedCholmodFactor(_DummyBase(), factorized=False)
    assert exact_leverage_for_candidate_rows(H, np.array([0, 1], dtype=np.int64), vf_bad) is None
    vf_closed = VersionedCholmodFactor(_DummyBase(), factorized=True)
    vf_closed._closed = True
    assert exact_leverage_for_candidate_rows(H, np.array([0, 1], dtype=np.int64), vf_closed) is None

    # NaN 杠杆必须归入 critical_mask（标准化残差归零），严禁落入 1/sqrt(0.02)=7.07 虚高分支
    r = np.array([10.0, 1.0, 1.0, 1.0], dtype=np.float64)
    lev_in = np.array([np.nan, 0.5, 0.5, 0.5], dtype=np.float64)
    nr, crit = compute_normalized_residuals_for_bad_data(r, w, lev_in)
    assert bool(crit[0]) is True
    assert float(nr[0]) == 0.0

    # 无离群点且未激活欠标定时，scale_memory 的 under_am / under_jm 不应被试算提前写污
    mem = new_bdr_scale_memory()
    clean_nr = np.linspace(0.1, 1.2, 40, dtype=np.float64)
    grp = np.ones(40, dtype=np.int16)
    _thr, _rt = compute_adaptive_bad_threshold(
        3.0,
        40,
        normalized=clean_nr,
        weights=np.ones(40, dtype=np.float64),
        group_ids=grp,
        bucket_scale_memory=mem,
        update_scale_memory=True,
    )
    assert len(mem.get("under_am", {})) == 0
    assert len(mem.get("under_jm", {})) == 0


def test_r28_protected_mask_includes_coupling_rows() -> None:
    """验证 measurement_table_bad_data_protected_mask 保护多能耦合合成行。"""
    from model.meas_model import (
        Measurement,
        MeasurementList,
        measurement_table_bad_data_protected_mask,
        measurement_table_from_measurements,
    )

    ml = MeasurementList(
        [
            Measurement(1, "m1", "ACNode", "bus_1", "V", 100.0, True, 1.0),
            Measurement(2, "m2", "AcE2Heat", "eh_1", "ENERGY_BALANCE", 1e6, True, 0.0),
            Measurement(3, "m3", "Gas2Hydro", "gh_1", "T1_CONTROL", 1e-7, True, 1.0),
            Measurement(4, "m4", "AcE2Heat", "eh_1", "COUPLING_STATE_PRIOR", 1e-7, True, 90.0),
        ]
    )
    tbl = measurement_table_from_measurements(ml)
    prot = measurement_table_bad_data_protected_mask(tbl)
    assert list(prot.tolist()) == [False, True, True, True]


def test_r28_multi_energy_local_obs_weak_states_truncation_and_controlled_branch_guard() -> None:
    """验证 _multi_energy_local_result 按 deficiency 截取弱列，既不因附带健康列拒豁免被动管段，也绝不豁免受控支路缺秩。"""
    from model.meas_model import EstimateResult, Measurement, MeasurementList, ObservabilityResult, measurement_table_from_measurements
    from secore.multi_energy_se import MultiEnergyEstimatorMixin

    class _DummyEst(MultiEnergyEstimatorMixin):
        pass

    dummy = _DummyEst()
    # 模拟流体子域：n_potential=4, 受控支路=[4, 6), 被动管段=[6, 10), 温度=[10, 10)
    fest = SimpleNamespace(
        n_potential=4,
        base_passive_flow=6,
        base_supply_temperature=10,
        state_count=10,
        network=SimpleNamespace(thermal=False, steam=False),
        _mixed_active=lambda: True,
    )
    dummy.fluid_estimators = {"gas": fest}
    dummy.fluid_state_slices = {"gas": slice(0, 10)}
    dummy.multi_energy_measurement_count = 10
    dummy._weighted_objective = lambda w, r: 0.5 * float(np.dot(w, r * r))

    ml = MeasurementList([Measurement(i + 1, f"m{i}", "GasNode", f"n{i}", "P", 1.0, True, 1.0) for i in range(10)])
    tbl = measurement_table_from_measurements(ml)

    # 场景 A：deficiency=1，真实缺秩列为被动管段列 7（sv=0），但 weak_states 附带了健康压头列 0（sv=0.45）
    # 修复后应精准截断附带健康列并豁免被动管段缺秩
    H_a = diags([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0], format="csr")
    gres_a = EstimateResult(
        converged=True,
        iterations=3,
        objective=0.0,
        max_correction=0.0,
        residual_inf=0.0,
        x=np.ones(10),
        z_est=np.ones(10),
        residual=np.zeros(10),
        H=H_a,
        gain=None,
        measurements=[],
        observability=ObservabilityResult(True, 10, 10, 10, 0, np.ones(10), []),
        measurement_table=tbl,
    )
    gres_a.multi_energy_rows = np.arange(10, dtype=np.int64)
    loc_a = dummy._multi_energy_local_result(gres_a, slice(0, 10), slice(0, 10), tbl)
    assert loc_a.observability.observable is True
    assert loc_a.converged is True

    # 场景 B：deficiency=1，真实缺秩列为受控支路流量列 4（位于 [n_potential, base_passive_flow)）
    # 修复后严禁豁免，必须如实报不可观测
    H_b = diags([1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0], format="csr")
    gres_b = EstimateResult(
        converged=True,
        iterations=3,
        objective=0.0,
        max_correction=0.0,
        residual_inf=0.0,
        x=np.ones(10),
        z_est=np.ones(10),
        residual=np.zeros(10),
        H=H_b,
        gain=None,
        measurements=[],
        observability=ObservabilityResult(True, 10, 10, 10, 0, np.ones(10), []),
        measurement_table=tbl,
    )
    gres_b.multi_energy_rows = np.arange(10, dtype=np.int64)
    loc_b = dummy._multi_energy_local_result(gres_b, slice(0, 10), slice(0, 10), tbl)
    assert loc_b.observability.observable is False
    assert loc_b.converged is False


def test_r28_primary_frequency_response_exact_piecewise_and_nan_safe() -> None:
    """验证多构网储能精确分段求根无 2-周期震荡频率崩塌，且 nadir_time_s 兼容 NaN、空白名回退。"""
    from simu.primary_frequency_response import (
        Disturbance,
        FrequencyResponseResult,
        GridFormingStorage,
        SystemFrequencyModel,
        simulate_primary_frequency_response,
    )

    # 构造原先无阻尼 Active-Set Newton 易 2-周期震荡的双高惯量构网储能场景
    sys_model = SystemFrequencyModel(f_nom_hz=50.0, s_base_mw=20.0, inertia_s=2.0, damping_mw_per_hz=1.0)
    st1 = GridFormingStorage(
        name="   ",
        discharge_limit_mw=4.0,
        charge_limit_mw=4.0,
        droop_mw_per_hz=10.0,
        inertia_mw_s_per_hz=40.0,
        response_time_s=0.05,
        energy_mwh=10.0,
        min_soc=0.1,
        initial_soc=0.5,
        max_soc=0.9,
        deadband_hz=0.0,
    )
    st2 = GridFormingStorage(
        name="bess_2",
        discharge_limit_mw=6.0,
        charge_limit_mw=6.0,
        droop_mw_per_hz=15.0,
        inertia_mw_s_per_hz=50.0,
        response_time_s=0.05,
        energy_mwh=10.0,
        min_soc=0.1,
        initial_soc=0.5,
        max_soc=0.9,
        deadband_hz=0.0,
    )
    res = simulate_primary_frequency_response(
        system=sys_model,
        disturbance=Disturbance(start_s=0.1, deficit_mw=5.0, end_s=None),
        duration_s=2.0,
        dt_s=0.02,
        storages=[st1, st2],
    )
    assert res.storage_unit_names[0] == "bess_1"
    assert all(math.isfinite(f) and f > 48.0 for f in res.frequency_hz)
    assert math.isfinite(res.nadir_hz) and math.isfinite(res.nadir_time_s)

    # 含 NaN 的结果访问 nadir_hz / nadir_time_s 不抛 ValueError
    nan_res = FrequencyResponseResult(
        time_s=[0.0, 0.1, 0.2],
        frequency_hz=[float("nan"), 49.5, 49.8],
        delta_frequency_hz=[float("nan"), -0.5, -0.2],
        diesel_power_mw=[0.0, 0.0, 0.0],
        storage_power_mw=[0.0, 0.0, 0.0],
        storage_soc=[0.5, 0.5, 0.5],
        power_deficit_mw=[0.0, 1.0, 1.0],
    )
    assert nan_res.nadir_hz == 49.5
    assert nan_res.nadir_time_s == 0.1


def test_r28_lm_fallback_pinned_voltage_projection_no_lockup() -> None:
    """验证 run_sparse_lm_fallback 中单个电压分量贴边外指时仅投影该分量而不全局 step_scale=0 锁死。"""
    from lfcore.solver_common import run_sparse_lm_fallback

    # 2 变量系统：x[0] 为贴边电压分量（初值已在 v_floor=0.5，牛顿方向指向负值）；x[1] 需从 0.0 收敛至 1.0
    def eval_res(xv):
        return np.array([xv[0] - 0.1, xv[1] - 1.0], dtype=np.float64)

    def eval_jac(_xv):
        return csc_matrix(np.eye(2, dtype=np.float64))

    _conv, x_out, _F, _nf, _it = run_sparse_lm_fallback(
        np.array([0.5, 0.0], dtype=np.float64),
        eval_residual=eval_res,
        eval_jacobian=eval_jac,
        tol=1e-6,
        max_iter=15,
        voltage_indices=np.array([0], dtype=np.int32),
        min_voltage=0.5,
    )
    # x[0] 被安全钳位在 >=0.5，但 x[1] 绝不被锁死在 0.0，必须向 1.0 推进收敛
    assert float(x_out[0]) >= 0.5 - 1e-12
    assert abs(float(x_out[1]) - 1.0) < 1e-4


def test_r28_ac_lf_rejects_duplicate_acac_ph_bus(tmp_path: Path) -> None:
    """验证同母线双 ACACConverter 均施加 PH 控制时被拒绝，防止构造严格奇异雅可比。"""
    from algorithm_parameters import PowerFlowParameters
    from lfcore.ac_lf import ACPowerFlowCalc
    from model.ac_array_model import build_ac_ppc_from_e_file

    e_txt = """<Model>
@ idx name p_base u_unit p_unit i_unit
# 1 dup_acac 1000 kV kW kA
</Model>
<ACNode>
@ idx name vbase voltage angle node_type run_stat
# 1 b1 10 10 0 3 1
# 2 b2 10 10 0 1 1
# 3 b3 10 10 0 1 1
</ACNode>
<ACBranch>
@ idx name i_node j_node r x b run_stat
# 1 br1 1 3 0.01 0.05 0 1
</ACBranch>
<ACGenerator>
@ idx name node control_type p_set q_set v_set run_stat
# 1 g1 1 Slack 0 0 10 1
</ACGenerator>
<ACLoad>
@ idx name node pbase pv0 pv1 pv2 qbase qv0 qv1 qv2 run_stat
# 1 l2 2 1 100 0 0 1 20 0 0 1
</ACLoad>
<ACACConverter>
@ idx name i_node j_node r1 r2 i_control_type j_control_type p_set i_q_set j_q_set i_v_set j_v_set run_stat
# 1 c1 1 2 0.001 0.001 NONE PH 0 0 0 10 10 1
# 2 c2 3 2 0.001 0.001 NONE PH 0 0 0 10 10 1
</ACACConverter>
"""
    p = tmp_path / "dup_acac_ph.e"
    p.write_text(e_txt, encoding="utf-8")
    ppc = build_ac_ppc_from_e_file(p)
    calc = ACPowerFlowCalc(
        ppc,
        parameters=PowerFlowParameters(tol=1e-6, max_iter=50, min_voltage=1e-6, divergence_threshold=1e6),
    )
    raised = False
    try:
        calc.prepare()
    except ValueError as exc:
        raised = "PH" in str(exc) or "重复" in str(exc)
    assert raised is True


def test_r28_steam_lf_kw_conversion(tmp_path: Path) -> None:
    """验证 SteamPowerFlowCalc 热功率已统一除以 3.6 折算为 kW。"""
    from algorithm_parameters import PowerFlowParameters
    from lfcore.steam_lf import SteamPowerFlowCalc
    from model.steam_model import load_steam_network_from_e_file

    steam_e = """<SteamNode>
@ idx name pressure enthalpy run_stat
# 1 sn1 1.0 2800.0 1
# 2 sn2 0.9 2750.0 1
</SteamNode>
<SteamSource>
@ idx name node control_type pressure_set enthalpy_set run_stat
# 1 ss1 1 P 1.0 2800.0 1
</SteamSource>
<SteamLoad>
@ idx name node flow_set condensate_enthalpy run_stat
# 1 sl1 2 3.6 400.0 1
</SteamLoad>
<SteamPipe>
@ idx name i_node j_node conductance heat_loss run_stat
# 1 sp1 1 2 50.0 0.0001 1
</SteamPipe>
"""
    sp = tmp_path / "steam_kw.e"
    sp.write_text(steam_e, encoding="utf-8")
    net = load_steam_network_from_e_file(sp)
    calc = SteamPowerFlowCalc(
        net,
        parameters=PowerFlowParameters(tol=1e-6, max_iter=50, min_voltage=1e-6, divergence_threshold=1e6),
        verbose=False,
    )
    assert calc.run(result_mode="full") == 0 and calc.converged
    arr_hp = np.asarray(calc.lf_result.arrays["source_heat_power"], dtype=np.float64)
    arr_h = np.asarray(calc.lf_result.arrays["source_enthalpy"], dtype=np.float64)
    expected_kw = calc.source_flow * (arr_h - float(net.medium.feedwater_enthalpy)) / 3.6
    assert np.allclose(arr_hp, expected_kw, rtol=1e-12, atol=1e-12)


def test_r28_meas_ppc_sync_without_matrix_and_efile_edge_cases(tmp_path: Path) -> None:
    """验证 sync_meas_ppc_from_measurement_table 无矩阵扩容同步、EBook 同名块合并、单引号转义及抽样类型推断。"""
    from efile_read import EBook, _infer_row_converters, _safe_float_cell
    from model.meas_array_model import build_meas_ppc_from_e_file, sync_meas_ppc_from_measurement_table
    from model.meas_model import Measurement, MeasurementList, measurement_table_from_measurements

    # 1) 含前置 // <Measurement> 注释与 valid=1.0 / true 的字节解析 + 无矩阵扩容同步
    meas_txt = """// <Measurement> commented out
<Measurement>
@ idx name dev_type dev_name meas_type weight valid value status
# 1 m1 ACNode bus_1 V 100 1.0 1.0 0
# 2 m2 ACNode bus_2 V 100 true 1.0 0
</Measurement>
"""
    mp = tmp_path / "m.meas"
    mp.write_text(meas_txt, encoding="utf-8")
    ppc = build_meas_ppc_from_e_file(mp, include_matrix=False)
    assert ppc["valid_array"].tolist() == [True, True]

    ml = MeasurementList(
        [
            Measurement(1, "m1", "ACNode", "bus_1", "V", 100.0, True, 1.0),
            Measurement(2, "m2", "ACNode", "bus_2", "V", 100.0, True, 1.0),
            Measurement(3, "m3", "ACBranch", "br_1", "P_FROM", 10.0, True, 0.5),
        ]
    )
    tbl = measurement_table_from_measurements(ml)
    sync_meas_ppc_from_measurement_table(ppc, tbl)
    assert int(ppc["idx_array"].size) == 3
    assert int(ppc["device_type_code_array"].size) == 3
    assert sum(int(v.size) for v in ppc["rows_by_device_type_code"].values()) == 3

    # 2) EBook 同名块合并 + 中间含单引号字段往返安全 + 抽样类型推断抗首行占位符
    e_dup = """<ACNode>
@ idx name
# 1 bus_a
</ACNode>
<ACNode>
@ idx name extra
# 2 bus_b 99
</ACNode>
"""
    ep = tmp_path / "dup_blk.e"
    ep.write_text(e_dup, encoding="utf-8")
    book = EBook(ep)
    assert len(book.data["ACNode"].data) == 2
    assert "extra" in book.data["ACNode"].header_list

    formatted = EBook._format_efile_cell("bus'1")
    assert "'" not in formatted[1:-1]

    convs = _infer_row_converters(["v"], [["TBD"], ["1.25"], ["2.50"]])
    assert convs[0] is _safe_float_cell


def test_r28_dcdc_j_ctrl_limits_scaling(tmp_path: Path) -> None:
    """验证 DCDCConverter j 侧控制时 v_min/v_max 与 i_min/i_max 按 j_node 基准标幺化。"""
    from model.dc_array_model import build_dc_ppc_from_e_file

    e_txt = """<Model>
@ idx name p_base u_unit p_unit i_unit
# 1 dcdc_j_lim 1000 kV kW kA
</Model>
<DCNode>
@ idx name vbase voltage node_type run_stat
# 1 d1 10 10 1 1
# 2 d2 2 2 0 1
</DCNode>
<DCDCConverter>
@ idx name i_node j_node r1 r2 i_control_type j_control_type p_set v_set i_set v_min v_max i_min i_max run_stat
# 1 cv1 1 2 0.001 0.001 NONE V 0 2.0 0 1.8 2.2 0 0 1
# 2 cv2 1 2 0.001 0.001 NONE I 0 0 0.5 0 0 -0.5 0.5 1
</DCDCConverter>
"""
    p = tmp_path / "dcdc_j_lim.e"
    p.write_text(e_txt, encoding="utf-8")
    ppc = build_dc_ppc_from_e_file(p)
    lim = ppc["_device_limits"]["dcdc"]
    # cv1 j 侧定压（j_node vbase=2 kV）：v_min=1.8 -> 0.9 pu, v_max=2.2 -> 1.1 pu
    assert abs(float(lim["v_min"][0]) - 0.9) < 1e-9
    assert abs(float(lim["v_max"][0]) - 1.1) < 1e-9
    # cv2 j 侧定流（j_node vbase=2 kV, p_base=1000 kW -> I_base = 1000/2/1000 = 0.5 kA）：i_max=0.5 kA -> 1.0 pu
    assert abs(float(lim["i_max"][1]) - 1.0) < 1e-9


def test_r28_hybrid_lf_dcac_writeback_and_fluid_se_bdr_idempotent(tmp_path: Path) -> None:
    """验证 HybridPowerFlowCalc DCACConverter 门面写回不污损输入且可读真实解，以及 FluidStateEstimator BDR 二次运行无状态污染。"""
    from algorithm_parameters import PowerFlowParameters, StateEstimationParameters
    from lfcore.hybrid_lf import HybridPowerFlowCalc, _read_lf_network_from_file
    from paths import model_file
    from secore.gas_se import GasStateEstimator
    from model.gas_model import load_gas_network_from_e_file

    lf_p = PowerFlowParameters(tol=1e-6, max_iter=50, min_voltage=1e-6, divergence_threshold=1e6)
    se_p = StateEstimationParameters(
        tol=1e-6,
        max_iter=50,
        diff_step=1e-6,
        flat_start=True,
        bad_threshold=3.0,
        max_remove=None,
        targeted_pseudo_measurement_max=2000,
        targeted_pseudo_measurement_redundancy_ratio=0.0,
        targeted_pseudo_measurement_step=10,
        voltage_floor=0.05,
        min_current_voltage=0.1,
        power_flow_tol=1e-6,
        power_flow_max_iter=50,
        power_flow_min_voltage=1e-6,
    )

    # 1) HybridPowerFlowCalc PPC 模式下 network.dcac_converters 可读非零真实解，且输入 ppc["dcac"] 保持不被原地改写
    acdc_path = model_file("acdc", "acdc_5_3.e")
    if acdc_path.exists():
        net = _read_lf_network_from_file(acdc_path)
        orig_dcac = net.ppc["dcac"].copy()
        calc = HybridPowerFlowCalc(net, parameters=lf_p, verbose=False, result_mode="full")
        assert calc.run() == 0 and calc.converged
        assert np.array_equal(net.ppc["dcac"], orig_dcac)
        convs = list(net.dcac_converters)
        assert len(convs) > 0
        assert any(abs(c.dc_p) > 1e-6 or abs(c.ac_p) > 1e-6 for c in convs)
        assert len(calc.lf_result.dcac.dcac_converters) > 0

    # 2) FluidStateEstimator 同实例连续两次 BDR 结果完全一致（无共享量测表原位污染）
    gas_e = model_file("gas", "gas_net_5.e")
    gas_m = model_file("gas", "gas_net_5.meas")
    if gas_e.exists() and gas_m.exists():
        est = GasStateEstimator(
            load_gas_network_from_e_file(gas_e),
            gas_m,
            parameters=se_p,
            flat_start=True,
        )
        est.prepare()
        # 注入 1 条强粗差再连跑两次
        tbl = est.active_measurements.table
        if tbl is not None and tbl.value.size > 0:
            tbl.value[0] = float(tbl.value[0]) + 50.0
        r1, b1 = est.estimate_with_bad_data_removal()
        r2, b2 = est.estimate_with_bad_data_removal()
        assert r1.converged and r2.converged
        assert len(b1) == len(b2)
        assert np.allclose(r1.x, r2.x, rtol=1e-9, atol=1e-9)


def test_r29_mad_collapse_nominal_safety_floor_prevents_fdr_avalanche() -> None:
    """验证 MAD 坍缩雪崩标称统计安全地板：高精度通道 |r_N|∈[0.02,0.35] 零误杀，>5% 整簇偏移不击穿地板。"""
    from secore.se_math import compute_adaptive_bad_threshold

    rng = np.random.default_rng(20261211)
    # 1) 80 条高精度通道正常测点（σ≈0.02），叠加 8 条 0.15~0.35 轻微非高斯重尾正常点（占比 10% > 5%）
    norm = np.concatenate([np.abs(rng.normal(0.0, 0.02, size=80)), np.linspace(0.15, 0.35, 8)])
    w = np.full(norm.size, 10.0, dtype=np.float64)
    grp = np.full(norm.size, 1, dtype=np.int16)
    z_v = np.ones(norm.size, dtype=np.float64)
    z_e = z_v - norm / np.sqrt(w)
    tau_s, rthr = compute_adaptive_bad_threshold(
        3.0,
        norm.size,
        normalized=norm,
        weights=w,
        group_ids=grp,
        z_values=z_v,
        z_est=z_e,
        residual=(z_v - z_e),
        converged=True,
    )
    eff_thr = rthr if rthr is not None else np.full(norm.size, tau_s, dtype=np.float64)
    # 所有 |r_N| <= 0.35 的点均必须严格位于门限以下（0 误杀）
    assert int(np.count_nonzero(norm > eff_thr)) == 0
    assert float(np.min(eff_thr)) >= 0.45 - 1e-12


def test_r29_high_noise_discrete_gross_outlier_anti_masking_cap() -> None:
    """验证高噪离散粗差反掩蔽封顶：少量极端粗差推高背景尺度时，封顶不将极端粗差自掩蔽。"""
    from secore.se_math import compute_adaptive_bad_threshold

    rng = np.random.default_rng(20261212)
    # 构造宽拖尾高噪通道（scale_raw > 12）并含 1 个 180σ 极端强粗差
    norm = np.concatenate([np.abs(rng.normal(0.0, 18.0, size=35)), np.array([180.0])])
    w = np.full(norm.size, 1.0, dtype=np.float64)
    grp = np.full(norm.size, 2, dtype=np.int16)
    tau_s, rthr = compute_adaptive_bad_threshold(
        3.0,
        norm.size,
        normalized=norm,
        weights=w,
        group_ids=grp,
        converged=True,
    )
    eff_thr = rthr if rthr is not None else np.full(norm.size, tau_s, dtype=np.float64)
    assert float(norm[-1]) > float(eff_thr[-1])


def test_r29_ac_dc_small_impedance_safe_screening_matches_lf() -> None:
    """验证 AC/DC 状态估计小阻抗安全归零与潮流引擎一致：短接两个独立定压母线的小阻抗支路保留真实阻抗。"""
    from lfcore.common import select_safe_zero_impedance_edges

    # 3 节点拓扑：bus0 (Slack/V定压), bus1 (PV/V定压), bus2 (PQ/自由)
    # 候选边0: bus0-bus1（连两个独立定压源 -> 必须拒绝归零，保留有限阻抗与损耗）
    # 候选边1: bus1-bus2（连定压源与自由节点 -> 允许安全归零）
    controlled = np.array([True, True, False], dtype=bool)
    accepted = select_safe_zero_impedance_edges(
        3,
        controlled,
        np.empty(0, dtype=np.int32),
        np.empty(0, dtype=np.int32),
        np.array([0, 1], dtype=np.int32),
        np.array([1, 2], dtype=np.int32),
        force_zero_mask=np.array([False, False], dtype=bool),
    )
    assert list(accepted.tolist()) == [False, True]

    # 若本机存在 case588_sdet/sc4_boundary_shift，端到端校验 SE 不再把 PV-PV 小阻抗线路焊死成开关
    c588 = Path(r"D:\codex\se_benchmarks\ac_grid\case588_sdet\scenarios\sc4_boundary_shift")
    if (c588 / "model.e").exists() and (c588 / "model.meas_1").exists():
        from algorithm_parameters import StateEstimationParameters
        from secore.hybrid_se import HybridStateEstimator

        se_p = StateEstimationParameters(
            tol=1e-8,
            max_iter=200,
            diff_step=1e-6,
            flat_start=True,
            bad_threshold=3.0,
            max_remove=None,
            targeted_pseudo_measurement_max=2000,
            targeted_pseudo_measurement_redundancy_ratio=0.0,
            targeted_pseudo_measurement_step=10,
            voltage_floor=0.05,
            min_current_voltage=0.1,
            power_flow_tol=1e-6,
            power_flow_max_iter=50,
            power_flow_min_voltage=1e-6,
        )
        est = HybridStateEstimator(c588 / "model.e", c588 / "model.meas_1", parameters=se_p, flat_start=True)
        est.prepare()
        est.run(result_mode="summary", remove_bad_data=True, verbose=False)
        assert est.estimate_result.converged
        # R86 长尾尺度不变异方差包络正确保留了约 37 条 960~1040 p.u.（0.2%~0.7% 正常比例噪声）完好重载表不再误杀，
        # 正常保留噪声贡献约 268（J/dof < 0.1），而 PV-PV 小阻抗误焊死故障会致目标爆炸至 > 1e4
        assert float(est.estimate_result.objective) < 500.0
        assert len(getattr(est, "removed_bad_data", ()) or ()) < 40


def test_r29_observability_result_transparency_fields() -> None:
    """验证 ObservabilityResult 新增数值缺秩、结构认证与伪量测配额超限透明化字段。"""
    from model.meas_model import ObservabilityResult, enrich_observability_transparency

    obs = ObservabilityResult(
        observable=True,
        rank=10,
        state_count=10,
        measurement_count=12,
        deficiency=0,
        singular_values=np.ones(10, dtype=np.float64),
        weak_states=[],
        numeric_deficiency=2,
        structural_certified=True,
    )
    enrich_observability_transparency(
        obs,
        pseudo_count=2001,
        pseudo_quota_max=2000,
    )
    assert obs.numeric_deficiency == 2
    assert obs.structural_certified is True
    assert obs.pseudo_quota_exceeded is True

