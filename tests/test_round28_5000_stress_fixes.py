# -*- coding: utf-8 -*-
"""第 28 轮（5,075 例全谱系双工况压测）7 项治本修复专项回归测试。

覆盖范围：
1. 热网离散最大值原理边界修正：供水温度施加 0°C 物理下界，独立回水温度保留宽下界以兼容强负荷抽热下的合法负回水潮流解；
2. 微型流体网（state_count < 16）与微型多能网（multi_energy_state_count < 16）移除 >=16 终轮恢复硬门槛，并补齐单域流体终轮 Huber IRLS 兜底；
3. 单域热网真实零流平衡点终轮非光滑迎风驻点正常收敛（不再被 is_zero_flow_locked_es 误否决）；
4. 交流终轮紧零注入流形投影：在低权平衡行与高权紧零注入行共存时专注闭合紧零注入，且 BDR 终轮即使 _alm_skipped=False 仍校验紧零注入残差；
5. 多能联合求解器：区分初始步长限幅 (_attempt==0) 与真实线搜索回溯 (_attempt>0) 防止高权 PIPE_LAW 过阻尼死锁、块下三角前向热力同步与终轮 Huber IRLS 不被曲率停滞误掐断。
"""
from __future__ import annotations

import inspect
from pathlib import Path
import numpy as np
import pytest

from algorithm_parameters import PowerFlowParameters, StateEstimationParameters
from lfcore.heat_lf import HeatPowerFlowCalc
from lfcore.hybrid_lf import HybridPowerFlowCalc
from model.heat_model import load_heat_network_from_e_file
from model.gas_model import load_gas_network_from_e_file
from secore.ac_se import ACStateEstimator
from secore.fluid_se import FluidStateEstimator
from secore.gas_se import GasStateEstimator
from secore.heat_se import HeatStateEstimator
from secore.hybrid_se import HybridStateEstimator


LF_PARAMS = PowerFlowParameters(tol=1e-8, max_iter=80, min_voltage=0.1, divergence_threshold=1e6)
SE_PARAMS = StateEstimationParameters(
    tol=1e-6,
    max_iter=200,
    diff_step=1e-6,
    flat_start=True,
    bad_threshold=3.5,
    max_remove=20,
    max_remove_per_round=5,
    pseudo_measurement_weight_v=0.1,
    pseudo_measurement_weight_pq=0.01,
    targeted_pseudo_measurement_max=200,
    targeted_pseudo_measurement_redundancy_ratio=0.0,
    targeted_pseudo_measurement_step=10,
    voltage_floor=0.1,
    min_current_voltage=1e-3,
    power_flow_tol=1e-8,
    power_flow_max_iter=80,
    power_flow_min_voltage=0.1,
)


def test_heat_state_bounds_separates_supply_and_return_lower_bound(tmp_path: Path):
    """验证热网 state_bounds 仅对供水施加 0°C 离散最大值原理下界，不截断强负荷抽热产生的合法负回水温度。"""
    # 3 节点双管热网：小流量高负荷导致负荷节点回水温度精确解约为 -15°C
    heat_e = tmp_path / "heat_neg_return.e"
    heat_e.write_text(
        "\n".join(
            [
                "<HeatMedium>",
                "@ density heat_capacity ambient_temperature reference_temperature flow_factor",
                "# 1000.0 4.186 10.0 20.0 1.0",
                "</HeatMedium>",
                "<HeatNode>",
                "@ idx name pressure supply_temperature return_temperature run_stat",
                "# 1 hn_1 10.0 90.0 50.0 1",
                "# 2 hn_2 9.8 85.0 45.0 1",
                "# 3 hn_3 9.6 80.0 40.0 1",
                "</HeatNode>",
                "<HeatSource>",
                "@ idx name node control_type pressure_set flow_set alpha flow_min flow_max supply_temperature_set return_temperature_set run_stat",
                "# 1 hsrc_1 1 PRESSURE 10.0 0.0 1.0 0.0 50.0 80.0 40.0 1",
                "</HeatSource>",
                "<HeatLoad>",
                "@ idx name node flow_set heat_power run_stat",
                "# 1 hld_2 2 0.2 10.0 1",
                "# 2 hld_3 3 0.2 78.0 1",
                "</HeatLoad>",
                "<HeatPipe>",
                "@ idx name i_node j_node conductance heat_loss run_stat",
                "# 1 hp_1 1 2 20.0 2e-5 1",
                "# 2 hp_2 2 3 20.0 2e-5 1",
                "</HeatPipe>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    lf_net = load_heat_network_from_e_file(str(heat_e))
    # 节点 3 施加高热负荷抽热（Q = 78.0, m = 0.2, cp = 4.186 -> 温降 93.2°C，使精确回水温度约为 -13.2°C）
    lf_net.loads[1].heat_power = 78.0
    lf = HeatPowerFlowCalc(lf_net, parameters=LF_PARAMS, result_mode="full")
    lf.prepare()
    rc = lf.run()
    assert rc == 0
    tr_lf = np.asarray(lf.return_temperature, dtype=np.float64)
    ts_lf = np.asarray(lf.supply_temperature, dtype=np.float64)
    p_lf = np.asarray(lf.pressure, dtype=np.float64)
    assert float(tr_lf[2]) < -5.0

    # 构造 100% 无噪全可观量测
    meas_lines = [
        "<Measurement>",
        "@ idx name dev_type dev_name meas_type weight valid value",
    ]
    mid = 1
    for i, nd in enumerate(lf.network.nodes):
        meas_lines.append(f"# {mid} m{mid} HeatNode {nd.name} PRESSURE 100.0 1 {p_lf[i]:.8f}")
        mid += 1
        meas_lines.append(f"# {mid} m{mid} HeatNode {nd.name} T_SUPPLY 16.0 1 {ts_lf[i]:.8f}")
        mid += 1
        meas_lines.append(f"# {mid} m{mid} HeatNode {nd.name} T_RETURN 16.0 1 {tr_lf[i]:.8f}")
        mid += 1
    for ep, pipe in enumerate(lf.network.pipes):
        f_val = float(lf.edge_flow[ep])
        meas_lines.append(f"# {mid} m{mid} HeatPipe {pipe.name} FLOW_FROM 25.0 1 {f_val:.8f}")
        mid += 1
    meas_lines.append("</Measurement>")
    heat_m = tmp_path / "heat_neg_return.meas"
    heat_m.write_text("\n".join(meas_lines) + "\n", encoding="utf-8")

    net = load_heat_network_from_e_file(str(heat_e))
    net.loads[1].heat_power = 78.0
    est = HeatStateEstimator(net, str(heat_m), parameters=SE_PARAMS, flat_start=True)
    est.prepare()
    est.analyze_observability(add_pseudo=True)

    # 断言 state_bounds 区分供水下界 (0.0) 与独立回水下界 (<= -40.0)
    lb, _ub = est.state_bounds()
    sup_cols = est.base_temperature + np.unique(net.supply_temperature_state_by_node)
    ret_cols = est.base_temperature + np.unique(net.return_temperature_state_by_node)
    pure_ret_cols = np.setdiff1d(ret_cols, sup_cols)
    assert np.all(lb[sup_cols] >= 0.0 - 1e-12)
    assert pure_ret_cols.size == len(net.nodes)
    assert np.all(lb[pure_ret_cols] <= -40.0 + 1e-12)

    # 断言无噪平启动精确收敛至含负回水温度的潮流真值且零误删
    res, removed = est.estimate_with_bad_data_removal()
    assert res.converged
    assert len(removed) == 0
    tr_se = np.array([nd.return_temperature for nd in est.network.nodes], dtype=np.float64)
    ts_se = np.array([nd.supply_temperature for nd in est.network.nodes], dtype=np.float64)
    assert float(np.max(np.abs(tr_se - tr_lf))) < 1e-3
    assert float(np.max(np.abs(ts_se - ts_lf))) < 1e-3


def test_tiny_gas_network_below_16_states_uses_terminal_recovery(tmp_path: Path):
    """验证状态数 < 16 的 3 节点微型气网不再被 state_count >= 16 硬门槛拦截，强粗差下仍可靠收敛。"""
    gas_e = tmp_path / "tiny_gas3.e"
    gas_e.write_text(
        "\n".join(
            [
                "<GasMedium>",
                "@ density compressibility molar_mass temperature flow_factor",
                "# 0.8 0.9 0.016 288.15 1.0",
                "</GasMedium>",
                "<GasNode>",
                "@ idx name pressure run_stat",
                "# 1 gn_1 5.0 1",
                "# 2 gn_2 4.8 1",
                "# 3 gn_3 4.6 1",
                "</GasNode>",
                "<GasSource>",
                "@ idx name node control_type pressure_set flow_set alpha flow_min flow_max run_stat",
                "# 1 gsrc_1 1 PRESSURE 5.0 0.0 1.0 0.0 100.0 1",
                "</GasSource>",
                "<GasLoad>",
                "@ idx name node flow_set run_stat",
                "# 1 gld_2 2 2.0 1",
                "# 2 gld_3 3 2.5 1",
                "</GasLoad>",
                "<GasPipe>",
                "@ idx name i_node j_node conductance run_stat",
                "# 1 gp_1 1 2 5.0 1",
                "# 2 gp_2 2 3 4.0 1",
                "</GasPipe>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    # 仅保留少量相互矛盾（含强粗差）的量测，迫使 BDR 保护临界量测并走入终轮恢复链
    gas_m = tmp_path / "tiny_gas3.meas"
    gas_m.write_text(
        "\n".join(
            [
                "<Measurement>",
                "@ idx name dev_type dev_name meas_type weight valid value",
                "# 1 m1 GasNode gn_1 PRESSURE 100.0 1 5.0",
                "# 2 m2 GasNode gn_2 PRESSURE 100.0 1 7.8",
                "# 3 m3 GasNode gn_3 PRESSURE 100.0 1 2.2",
                "# 4 m4 GasPipe gp_1 FLOW_FROM 25.0 1 12.0",
                "# 5 m5 GasPipe gp_2 FLOW_FROM 25.0 1 -6.0",
                "</Measurement>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    net = load_gas_network_from_e_file(str(gas_e))
    est = GasStateEstimator(net, str(gas_m), parameters=SE_PARAMS, flat_start=True)
    est.prepare()
    est.analyze_observability(add_pseudo=True)
    assert est.state_count < 16
    res, _removed = est.estimate_with_bad_data_removal()
    assert res.converged


def test_fluid_real_zero_flow_terminal_stationary_not_rejected(tmp_path: Path):
    """验证热网真实零流平衡点在终轮精算下优雅收敛，不再被零流锁死拦截器误否决。"""
    heat_e = tmp_path / "heat_zero_eq.e"
    heat_e.write_text(
        "\n".join(
            [
                "<HeatMedium>",
                "@ density heat_capacity ambient_temperature reference_temperature flow_factor",
                "# 1000.0 4.186 10.0 20.0 1.0",
                "</HeatMedium>",
                "<HeatNode>",
                "@ idx name pressure supply_temperature return_temperature run_stat",
                "# 1 hn_1 6.0 95.0 60.0 1",
                "# 2 hn_2 6.0 95.0 60.0 1",
                "# 3 hn_3 6.0 95.0 60.0 1",
                "</HeatNode>",
                "<HeatSource>",
                "@ idx name node control_type pressure_set flow_set alpha flow_min flow_max supply_temperature_set return_temperature_set run_stat",
                "# 1 hsrc_1 1 PRESSURE 6.0 0.0 1.0 0.0 50.0 95.0 60.0 1",
                "</HeatSource>",
                "<HeatLoad>",
                "@ idx name node flow_set heat_power run_stat",
                "# 1 hld_2 2 0.0 0.0 1",
                "</HeatLoad>",
                "<HeatPipe>",
                "@ idx name i_node j_node conductance heat_loss run_stat",
                "# 1 hp_1 1 2 15.0 2e-5 1",
                "# 2 hp_2 2 3 15.0 2e-5 1",
                "</HeatPipe>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    # 压力全部一致（真实零流），温度量测含较大相互冲突偏差
    heat_m = tmp_path / "heat_zero_eq.meas"
    heat_m.write_text(
        "\n".join(
            [
                "<Measurement>",
                "@ idx name dev_type dev_name meas_type weight valid value",
                "# 1 m1 HeatNode hn_1 PRESSURE 100.0 1 6.0",
                "# 2 m2 HeatNode hn_2 PRESSURE 100.0 1 6.0",
                "# 3 m3 HeatNode hn_3 PRESSURE 100.0 1 6.0",
                "# 4 m4 HeatNode hn_1 T_SUPPLY 16.0 1 112.0",
                "# 5 m5 HeatNode hn_2 T_SUPPLY 16.0 1 82.0",
                "# 6 m6 HeatNode hn_3 T_SUPPLY 16.0 1 106.0",
                "# 7 m7 HeatNode hn_1 T_RETURN 16.0 1 75.0",
                "# 8 m8 HeatNode hn_2 T_RETURN 16.0 1 52.0",
                "# 9 m9 HeatNode hn_3 T_RETURN 16.0 1 71.0",
                "</Measurement>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    net = load_heat_network_from_e_file(str(heat_e))
    est = HeatStateEstimator(net, str(heat_m), parameters=SE_PARAMS, flat_start=True)
    res, _removed = est.estimate_with_bad_data_removal()
    assert res.converged


def test_source_guards_tiny_me_and_ac_alm_and_huber_handoff():
    """结构化契约断言：确认 4 项核心程序 Bug 修复在源码中严格生效、防止未来重构回退。"""
    # 1. FluidStateEstimator 终轮不再以 state_count >= 16 拦截微型网，且包含 Huber IRLS 兜底
    f_bdr_src = inspect.getsource(FluidStateEstimator._estimate_with_bad_data_removal_impl)
    assert "not res.converged and self.state_count >= 16" not in f_bdr_src
    assert "_huber_irls_k=4.5" in f_bdr_src

    # 2. HybridStateEstimator 多能终轮与初轮均移除 multi_energy_state_count >= 16 硬编码门槛，
    #    且终轮 Huber IRLS 与割线终段不再传 _allow_curvature_stall_handoff 误掐断
    h_bdr_src = inspect.getsource(HybridStateEstimator._estimate_multi_energy_with_bad_data_removal_impl)
    assert "not result.converged and int(self.multi_energy_state_count) >= 16" not in h_bdr_src
    assert "int(self.multi_energy_state_count) >= 16 and remove_limit > 0" not in h_bdr_src
    assert "_allow_curvature_stall_handoff=(x0_hub_me is not None)" not in h_bdr_src
    assert (
        "_allow_curvature_stall_handoff=(2 if stg_me_i < 2 else False)" in h_bdr_src
        or "_allow_curvature_stall_handoff=(2 if stg_me_i < 2 else 3)" in h_bdr_src
        or "(2 if stg_me_i < 2 else 3)" in h_bdr_src
    )

    # 3. HybridStateEstimator 主循环区分真实线搜索回溯 ls_backtracked 与初始步长限幅，并含块下三角前向同步
    h_est_src = inspect.getsource(HybridStateEstimator._estimate_multi_energy)
    assert "ls_backtracked = bool(_attempt > 0)" in h_est_src
    assert "has_tbal_causal" in h_est_src

    # 4. ACStateEstimator 终轮流形投影专注闭合高权紧零注入（全尺度无 n_state 门控），且 _finalize_masked_result 主动校验残差
    ac_proj_src = inspect.getsource(ACStateEstimator._apply_ac_terminal_projection)
    assert "select_tight_equality_rows(" in ac_proj_src
    assert "self.n_state >= 10000" not in ac_proj_src
    ac_bdr_src = inspect.getsource(ACStateEstimator._estimate_with_bad_data_removal_impl)
    assert "t_zi_err > 5.0e-5" in ac_bdr_src
