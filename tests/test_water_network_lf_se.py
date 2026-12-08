"""原生供水管网（Water）与电-水泵站耦合（AcE2Water）潮流及状态估计单元测试。"""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np

ANALYSIS_ROOT = Path(r"D:\qinling\modules\analysis")
for _p in (ANALYSIS_ROOT, ANALYSIS_ROOT / "model", ANALYSIS_ROOT / "lfcore", ANALYSIS_ROOT / "secore"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from algorithm_parameters import PowerFlowParameters, StateEstimationParameters
from lfcore.hybrid_lf import HybridPowerFlowCalc, _read_lf_network_from_file
from lfcore.water_lf import WaterPowerFlowCalc
from model.ac_array_model import BRANCH_COLS as AC_BRANCH_COLS, BUS_COLS as AC_BUS_COLS
from model.water_model import load_water_network_from_e_file
from secore.hybrid_se import HybridStateEstimator
from secore.water_se import WaterStateEstimator


def _lf_params() -> PowerFlowParameters:
    return PowerFlowParameters(tol=1e-8, max_iter=50, min_voltage=0.1, divergence_threshold=1e6)


def _se_params() -> StateEstimationParameters:
    return StateEstimationParameters(
        tol=1e-8,
        max_iter=50,
        diff_step=1e-6,
        flat_start=False,
        bad_threshold=3.0,
        max_remove=10,
        targeted_pseudo_measurement_max=20,
        targeted_pseudo_measurement_redundancy_ratio=0.0,
        targeted_pseudo_measurement_step=5,
        voltage_floor=0.1,
        min_current_voltage=0.1,
        power_flow_tol=1e-8,
        power_flow_max_iter=50,
        power_flow_min_voltage=0.1,
    )


WATER_ONLY_E = """<WaterMedium>
@ density heat_capacity flow_factor
# 998.0 4.186 1.0
</WaterMedium>

<WaterNode>
@ idx name pressure run_stat
# 1 wn_1 5.0 1
# 2 wn_2 4.8 1
# 3 wn_3 4.9 1
# 4 wn_4 4.5 1
</WaterNode>

<WaterSource>
@ idx name node control_type pressure_set flow_set alpha flow_min flow_max run_stat
# 1 ws_1 1 PRESSURE 5.0 0.0 1 0.0 50.0 1
</WaterSource>

<WaterLoad>
@ idx name node flow_set run_stat
# 1 wl_3 3 2.0 1
# 2 wl_4 4 1.5 1
</WaterLoad>

<WaterPipe>
@ idx name i_node j_node conductance run_stat
# 1 wp_1_2 1 2 8.0 1
# 2 wp_2_4 2 4 6.0 1
# 3 wp_3_4 3 4 5.0 1
</WaterPipe>

<WaterPump>
@ idx name i_node j_node control_type gain flow_set run_stat
# 1 wpump_1 2 3 GAIN 0.30 0.0 1
</WaterPump>
"""


AC_WATER_COUPLED_E = """<PowerBase>
@ p_base u_unit p_unit i_unit
# 100 kV MW kA
</PowerBase>

<ACNode>
@ idx name vbase voltage angle isl run_stat
# 1 bus_1 100 100 0.0 0 1
# 2 bus_2 100 99.5 -0.5 0 1
</ACNode>

<ACBranch>
@ idx name i_node j_node r x b run_stat
# 1 line_1_2 1 2 0.01 0.05 0.0 1
</ACBranch>

<ACGenerator>
@ idx name node control_type p_set q_set v_set alpha run_stat
# 1 gen_1 1 V 5.0 1.0 100.0 1 1
</ACGenerator>

<ACLoad>
@ idx name node pbase pv0 pv1 pv2 qbase qv0 qv1 qv2 run_stat
# 1 load_2 2 1 2.0 0.0 0.0 1 0.5 0.0 0.0 1
# 2 load_pump 2 1 1.0 0.0 0.0 1 0.2 0.0 0.0 1
</ACLoad>

<WaterMedium>
@ density heat_capacity flow_factor
# 998.0 4.186 1.0
</WaterMedium>

<WaterNode>
@ idx name pressure run_stat
# 1 wn_1 5.0 1
# 2 wn_2 4.8 1
# 3 wn_3 4.5 1
</WaterNode>

<WaterSource>
@ idx name node control_type pressure_set flow_set alpha flow_min flow_max run_stat
# 1 ws_ref 1 PRESSURE 5.0 0.0 1 0.0 50.0 1
# 2 ws_pump 2 FLOW 4.8 1.0 1 0.0 50.0 1
</WaterSource>

<WaterLoad>
@ idx name node flow_set run_stat
# 1 wl_3 3 2.5 1
</WaterLoad>

<WaterPipe>
@ idx name i_node j_node conductance run_stat
# 1 wp_1_2 1 2 8.0 1
# 2 wp_2_3 2 3 7.0 1
</WaterPipe>

<AcE2Water>
@ idx name idx_acload_t1 idx_watersource_t2 control_type e2w_coeff run_stat
# 1 e2w_pump 2 2 FLOW 0.001 1
</AcE2Water>
"""


def test_water_only_lf_and_se(tmp_path: Path):
    """验证原生纯供水管网（含 WaterPump）潮流与状态估计全流程收敛且精度准确。"""
    e_path = tmp_path / "water_only.e"
    e_path.write_text(WATER_ONLY_E, encoding="utf-8")

    # 1. 原生 WaterPowerFlowCalc
    net = load_water_network_from_e_file(e_path)
    assert net.prefix == "Water"
    assert net.potential_power == 1
    assert not net.thermal
    calc = WaterPowerFlowCalc(net, parameters=_lf_params())
    assert calc.run() == 0 and calc.converged

    # 2. 通过 HybridPowerFlowCalc 自动调度流体路由
    hcalc = HybridPowerFlowCalc(_read_lf_network_from_file(e_path), parameters=_lf_params())
    assert hcalc.run() == 0 and hcalc.converged
    w_res = hcalc.fluid_calcs["water"].lf_result
    p_true = np.asarray(w_res.arrays["node_pressure"], dtype=float)
    f_true = np.asarray(w_res.arrays["edge_flow"], dtype=float)

    # 3. 构造量测验证 WaterStateEstimator 与 HybridStateEstimator
    rows = []
    mid = 1
    for i, name in enumerate(net.node_name.tolist()):
        rows.append(f"# {mid} m_{mid} WaterNode {name} PRESSURE {p_true[i]:.8f} 1000.0 1")
        mid += 1
    for i, name in enumerate(net.edge_name.tolist()):
        dtype = "WaterPump" if str(net.edge_kind[i]) == "pump" else "WaterPipe"
        rows.append(f"# {mid} m_{mid} {dtype} {name} FLOW {f_true[i]:.8f} 100.0 1")
        mid += 1
    meas_path = tmp_path / "water_only.meas"
    meas_path.write_text(
        "<Measurement>\n@ idx name dev_type dev_name meas_type value weight valid\n"
        + "\n".join(rows)
        + "\n</Measurement>\n",
        encoding="utf-8",
    )

    se_params = _se_params()
    est = WaterStateEstimator(load_water_network_from_e_file(e_path), meas_path, parameters=se_params)
    rc_w = est.run(remove_bad_data=False)
    assert rc_w == 0 and est.result is not None and est.result.converged
    assert np.allclose(np.asarray(est.result.x[: est.n_potential], dtype=float), p_true, atol=1e-6)

    hest = HybridStateEstimator(e_path, meas_path, parameters=se_params)
    hest.run(remove_bad_data=False)
    assert hest.converged
    w_sl = hest.fluid_state_slices["water"]
    w_est = hest.fluid_estimators["water"]
    w_x = np.asarray(hest.multi_energy_estimate_result.x[w_sl], dtype=float)
    assert np.allclose(w_x[: w_est.n_potential], p_true, atol=1e-6)


def test_ac_water_coupled_lf_and_se(tmp_path: Path):
    """验证电-水泵站耦合（AcE2Water）联合潮流与多能状态估计收敛且能量平衡满足。"""
    e_path = tmp_path / "ac_water.e"
    e_path.write_text(AC_WATER_COUPLED_E, encoding="utf-8")

    hcalc = HybridPowerFlowCalc(_read_lf_network_from_file(e_path), parameters=_lf_params())
    assert hcalc.run() == 0 and hcalc.converged
    # e2w_coeff=0.001 (flow/kW), ws_pump flow=1.0 -> 对应电动水泵有功功率 1000 kW = 1.0 MW
    assert len(hcalc.energy_coupling_plans) == 1
    c_res = hcalc.lf_result.couplings[0]
    assert c_res.status == "balanced"
    assert abs(float(c_res.residual)) < 1e-8

    # 构造联合量测并跑多能状态估计
    ac_bus = hcalc.ac_calc.result["bus"]
    ac_br = hcalc.ac_calc.result["branch"]
    w_calc = hcalc.fluid_calcs["water"]
    w_net = w_calc.network
    p_true = np.asarray(w_calc.lf_result.arrays["node_pressure"], dtype=float)
    f_true = np.asarray(w_calc.lf_result.arrays["edge_flow"], dtype=float)

    rows = [
        f"# 1 m_1 ACNode bus_1 V {float(ac_bus[0, AC_BUS_COLS['voltage']]) * 100.0:.8f} 1000.0 1",
        f"# 2 m_2 ACNode bus_2 V {float(ac_bus[1, AC_BUS_COLS['voltage']]) * 100.0:.8f} 1000.0 1",
        f"# 3 m_3 ACBranch line_1_2 P_FROM {float(ac_br[0, AC_BRANCH_COLS['i_p']]) * 100.0:.8f} 100.0 1",
        f"# 4 m_4 ACBranch line_1_2 Q_FROM {float(ac_br[0, AC_BRANCH_COLS['i_q']]) * 100.0:.8f} 100.0 1",
        "# 5 m_5 ACLoad load_pump P_LOAD 1.00000000 100.0 1",
        "# 6 m_6 WaterSource ws_pump FLOW 1.00000000 100.0 1",
    ]
    mid = 7
    for i, name in enumerate(w_net.node_name.tolist()):
        rows.append(f"# {mid} m_{mid} WaterNode {name} PRESSURE {p_true[i]:.8f} 1000.0 1")
        mid += 1
    for i, name in enumerate(w_net.edge_name.tolist()):
        rows.append(f"# {mid} m_{mid} WaterPipe {name} FLOW {f_true[i]:.8f} 100.0 1")
        mid += 1

    meas_path = tmp_path / "ac_water.meas"
    meas_path.write_text(
        "<Measurement>\n@ idx name dev_type dev_name meas_type value weight valid\n"
        + "\n".join(rows)
        + "\n</Measurement>\n",
        encoding="utf-8",
    )

    hest = HybridStateEstimator(e_path, meas_path, parameters=_se_params())
    hest.run(remove_bad_data=False)
    assert hest.converged
    w_sl = hest.fluid_state_slices["water"]
    w_est = hest.fluid_estimators["water"]
    w_x = np.asarray(hest.multi_energy_estimate_result.x[w_sl], dtype=float)
    assert np.allclose(w_x[: w_est.n_potential], p_true, atol=1e-5)
