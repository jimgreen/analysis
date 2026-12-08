# -*- coding: utf-8 -*-
"""第 29 轮（5,073 例双工况压测，含 R28 延续 73 例 + 5,000 例新随机样本）治本修复专项回归测试。

覆盖范围：
1. 流体与多能潮流热传输末步精确线性后代精修：消除水力压差条件数放宽收敛容差及极微流质量加权
   掩盖的真实温差（根治 U0033 / 原 R28 U3047 无噪热网误删）；
2. 交直流混联终轮 BDR 粗早停与 `_skip_terminal_alm` 解耦、终轮主动核验高权电紧零注入残差并补齐
   Huber IRLS (k=4.5) 兜底（根治 U1894 交直流唯一不收敛及唯一电紧零注入异常）；
3. 多能联合求解器：线搜索坍塌步防假 `stationary`、单向因果截断雅可比收敛前热平衡自洽性核验与
   完整精确解析雅可比释放（根治 U0055 / 原 R28 U4182 与 U3922）；
4. 多能平启动高速下降主干道延后紧零注入硬切防弯曲流形 Maratos 死锁、PIPE_LAW 过阻尼解锁门槛
   回归 `100.0`、`me_bdr_inexact_stopped` 严格限制于邻域小步（根治 U0022 / 原 R28 U0625）；
5. 全仓四大求解器（AC / Fluid / Hybrid / Multi-Energy）Anderson 二阶外推下限放宽至 `self.tol`
   及终轮割线第 3 段/温启 Huber 温和停滞移交（加速非零残差 `[tol, 10*tol]` 线性收口尾）。
"""
from __future__ import annotations

import inspect
import math
from pathlib import Path
import numpy as np

from algorithm_parameters import PowerFlowParameters, StateEstimationParameters
from lfcore.heat_lf import HeatPowerFlowCalc
from lfcore.hybrid_lf import HybridPowerFlowCalc
from model.heat_model import load_heat_network_from_e_file
from secore.ac_se import ACStateEstimator
from secore.fluid_se import FluidStateEstimator
from secore.heat_se import HeatStateEstimator
from secore.hybrid_se import HybridStateEstimator


LF_PARAMS = PowerFlowParameters(tol=1e-6, max_iter=80, min_voltage=0.1, divergence_threshold=1e6)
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
    power_flow_tol=1e-6,
    power_flow_max_iter=80,
    power_flow_min_voltage=0.1,
)


def test_micro_flow_heat_transport_exact_linear_polish_and_clean_se_zero_fp(tmp_path: Path):
    """极微流联络支路热网潮流经末步精确线性后代求解后温度精确服从指数热损，且无噪平启动 SE 零误删。"""
    heat_e = tmp_path / "micro_flow_heat.e"
    heat_e.write_text(
        "\n".join(
            [
                "<HeatMedium>",
                "@ density heat_capacity ambient_temperature reference_temperature flow_factor",
                "# 1000.0 4.186 20.0 20.0 1.0",
                "</HeatMedium>",
                "<HeatNode>",
                "@ idx name pressure supply_temperature return_temperature run_stat",
                "# 1 hn_1 10.659 88.98 55.0 1",
                "# 2 hn_2 10.659 88.98 55.0 1",
                "# 3 hn_3 10.659 88.98 55.0 1",
                "# 4 hn_4 10.659 88.98 55.0 1",
                "</HeatNode>",
                "<HeatSource>",
                "@ idx name node control_type pressure_set flow_set alpha flow_min flow_max supply_temperature_set return_temperature_set run_stat",
                "# 1 hsrc_1 1 PRESSURE 10.659 0.0 1.0 -10.0 50.0 88.98 55.0 1",
                "# 2 hsrc_2 2 FLOW 10.659 0.001742 1.0 0.0 50.0 69.2259 52.0 1",
                "# 3 hsrc_3 4 PRESSURE 10.659 0.0 1.0 0.0 50.0 88.98 55.0 1",
                "</HeatSource>",
                "<HeatLoad>",
                "@ idx name node flow_set heat_power run_stat",
                "# 1 hld_1 4 0.12 10.0 1",
                "</HeatLoad>",
                "<HeatPipe>",
                "@ idx name i_node j_node conductance heat_loss run_stat",
                "# 1 hnp_1 1 4 43.8423 2e-5 1",
                "# 2 hnp_2 1 2 19.4967 2e-5 1",
                "# 3 hnp_3 1 3 16.6129 2e-5 1",
                "# 4 hnp_4 2 3 15.0206 2e-5 1",
                "</HeatPipe>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    net = load_heat_network_from_e_file(str(heat_e))
    lf = HeatPowerFlowCalc(net, parameters=LF_PARAMS, result_mode="full")
    lf.prepare()
    assert lf.run() == 0
    assert lf.converged

    # 校验微流管 hnp_4 (hn_2 -> hn_3) 下游节点温度与解析指数热损精确一致
    fl_hnp4 = float(lf.edge_flow[3])
    assert 1e-5 < abs(fl_hnp4) < 5e-3
    t2 = float(lf.supply_temperature[1])
    t3 = float(lf.supply_temperature[2])
    t3_exact = 20.0 + (t2 - 20.0) * math.exp(-2e-5 / abs(fl_hnp4))
    assert abs(t3 - t3_exact) < 1e-8

    # 构造 100% 无噪量测并验证平启动 SE 零误删、精确还原潮流解
    meas_lines = [
        "<Measurement>",
        "@ idx name dev_type dev_name meas_type weight valid value",
    ]
    mid = 1
    for i, nd in enumerate(lf.network.nodes):
        meas_lines.append(f"# {mid} m{mid} HeatNode {nd.name} PRESSURE 200.0 1 {float(lf.pressure[i]):.10f}")
        mid += 1
        meas_lines.append(f"# {mid} m{mid} HeatNode {nd.name} T_SUPPLY 1000.0 1 {float(lf.supply_temperature[i]):.10f}")
        mid += 1
        meas_lines.append(f"# {mid} m{mid} HeatNode {nd.name} T_RETURN 1000.0 1 {float(lf.return_temperature[i]):.10f}")
        mid += 1
    for ep, pipe in enumerate(lf.network.pipes):
        meas_lines.append(f"# {mid} m{mid} HeatPipe {pipe.name} FLOW_FROM 2500.0 1 {float(lf.edge_flow[ep]):.10f}")
        mid += 1
    meas_lines.append("</Measurement>")
    meas_path = tmp_path / "micro_flow_heat.meas"
    meas_path.write_text("\n".join(meas_lines) + "\n", encoding="utf-8")

    se_net = load_heat_network_from_e_file(str(heat_e))
    est = HeatStateEstimator(se_net, meas_path, parameters=SE_PARAMS, flat_start=True)
    est.prepare()
    res, removed = est.estimate_with_bad_data_removal(threshold=3.5, max_remove=10, verbose=False)
    assert res.converged
    assert len(removed) == 0


def test_hybrid_lf_writeback_has_thermal_linear_polish():
    """验证多能潮流 HybridPowerFlowCalc._write_back 包含热/蒸汽传输精确线性后代精修逻辑。"""
    src = inspect.getsource(HybridPowerFlowCalc._write_back)
    assert "thermal_only_jacobian=True" in src
    assert "new_th_inf < old_th_inf" in src


def test_hybrid_se_terminal_exact_decoupled_and_huber_fallback_present():
    """验证交直流混联 estimate() 已将粗早停开关与 _skip_terminal_alm 解耦，且终轮具备主动零注入投影与 Huber IRLS 兜底。"""
    sig = inspect.signature(HybridStateEstimator.estimate)
    assert "_allow_bdr_coarse_stop" in sig.parameters

    est_src = inspect.getsource(HybridStateEstimator.estimate)
    assert "eff_bdr_coarse_stop" in est_src
    assert "in_hyb_coarse_phase = bool(eff_bdr_coarse_stop or coarse_lb_sq is not None)" in est_src

    proj_src = inspect.getsource(HybridStateEstimator._apply_hybrid_terminal_projection)
    assert "select_tight_equality_rows(" in proj_src
    assert "self.n_state >= 10000" not in proj_src
    assert "tol_eq=1.0e-6" in proj_src

    bdr_src = inspect.getsource(HybridStateEstimator._estimate_hybrid_with_bad_data_removal_impl)
    assert "_allow_bdr_coarse_stop=(not is_final_exact)" in bdr_src
    assert "need_hyb_alm" in bdr_src
    assert "huber_k=4.5" in bdr_src


def test_multi_energy_causal_release_maratos_guard_and_neighborhood_inexact_stop():
    """验证多能联合求解器假 stationary 防护、因果雅可比自洽释放、Maratos 软启延后与邻域早退门控。"""
    me_src = inspect.getsource(HybridStateEstimator._estimate_multi_energy)
    assert "_release_tbal_causal_if_inconsistent" in me_src
    assert "step_scale >= 0.1" in me_src
    assert "me_soft_fast_drop" in me_src
    assert "step_damping >= 100.0" in me_src
    assert "and iteration >= 8" in me_src
    assert "and scaled_correction <= 0.5" in me_src

    me_bdr_src = inspect.getsource(HybridStateEstimator._estimate_multi_energy_with_bad_data_removal_impl)
    assert "(2 if stg_me_i < 2 else 3)" in me_bdr_src
    assert "_allow_curvature_stall_handoff=(3 if hub_is_warm_with_fallback else False)" in me_bdr_src


def test_anderson_accelerator_lower_bound_relaxed_to_tol_across_all_solvers():
    """验证 AC / Fluid / Hybrid / Multi-Energy 四大求解器均已放宽 Anderson 外推下限至 self.tol。"""
    ac_src = inspect.getsource(ACStateEstimator.estimate)
    fluid_src = inspect.getsource(FluidStateEstimator.estimate)
    hyb_src = inspect.getsource(HybridStateEstimator.estimate)
    me_src = inspect.getsource(HybridStateEstimator._estimate_multi_energy)

    assert "and max_correction > self.tol" in ac_src
    assert "accepted_step >= 0.95 and max_correction > self.tol:" in fluid_src
    assert "and max_correction > self.tol" in hyb_src
    assert "and scaled_correction > self.tol" in me_src
