#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""交直流 LF/SE 小阻抗支路（|r|, |x| < 5e-4；直流 |r| < 5e-4）按零阻抗支路处理专项测试。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ANALYSIS_ROOT = Path(__file__).resolve().parents[1]
if str(ANALYSIS_ROOT) not in sys.path:
    sys.path.insert(0, str(ANALYSIS_ROOT))

from algorithm_parameters import DEFAULT_ZERO_IMPEDANCE_THRESHOLD, PowerFlowParameters, StateEstimationParameters
from lfcore.ac_lf import ACPowerFlowCalc
from lfcore.dc_lf import DCPowerFlowCalc
from model.ac_array_model import BRANCH_COLS as AC_BRANCH_COLS, BUS_COLS as AC_BUS_COLS, TRANSFORMER_COLS as AC_TR_COLS, build_ac_ppc_from_e_file
from model.dc_array_model import BRANCH_COLS as DC_BRANCH_COLS, BUS_COLS as DC_BUS_COLS, build_dc_ppc_from_e_file
from secore.ac_se import ACStateEstimator
from secore.dc_se import DCStateEstimator


def _make_lf_params(threshold: float = DEFAULT_ZERO_IMPEDANCE_THRESHOLD) -> PowerFlowParameters:
    return PowerFlowParameters(
        tol=1e-9,
        max_iter=50,
        min_voltage=0.1,
        divergence_threshold=1e6,
        zero_impedance_threshold=threshold,
    )


def _make_se_params(threshold: float = DEFAULT_ZERO_IMPEDANCE_THRESHOLD) -> StateEstimationParameters:
    return StateEstimationParameters(
        tol=1e-7,
        max_iter=60,
        diff_step=1e-6,
        flat_start=True,
        bad_threshold=3.5,
        max_remove=5,
        targeted_pseudo_measurement_max=20,
        targeted_pseudo_measurement_redundancy_ratio=0.0,
        targeted_pseudo_measurement_step=5,
        voltage_floor=0.1,
        min_current_voltage=0.1,
        power_flow_tol=1e-8,
        power_flow_max_iter=50,
        power_flow_min_voltage=0.1,
        zero_impedance_threshold=threshold,
    )


def _write_ac_small_z_case(tmp_path: Path) -> Path:
    """构造 5 节点交流测试系统：
    - line_1_2: 普通线路 (r=0.01, x=0.05, b=0.02)
    - line_2_3: 小阻抗带充电电容线路 (r=1e-4, x=2e-4, b=0.04) -> 应按零阻抗支路处理并保留 b/2
    - tx_3_4:   单位变比零移相小阻抗变压器 (r=5e-5, x=1.5e-4, k=1.0, shift=0.0) -> 应按零阻抗支路处理
    - tx_4_5:   非单位变比小阻抗变压器 (r=1e-4, x=2e-4, k=1.05, shift=0.0) -> 应保持普通变压器模型
    """
    e_text = """<!System=AC_SMALL_Z!>
<Model>
@ idx name p_base u_unit p_unit i_unit
# 1 AC_SMALL_Z 100.0 kV MW kA
</Model>

<ACNode>
@ idx name vbase voltage angle run_stat
# 1 bus_1 100.0 102.0 0.0 1
# 2 bus_2 100.0 100.0 0.0 1
# 3 bus_3 100.0 100.0 0.0 1
# 4 bus_4 100.0 100.0 0.0 1
# 5 bus_5 100.0 100.0 0.0 1
</ACNode>

<ACGenerator>
@ idx name node control_type p_set q_set v_set alpha run_stat
# 1 gen_1 1 V 0.0 0.0 102.0 1.0 1
</ACGenerator>

<ACLoad>
@ idx name node pbase qbase pv0 pv1 pv2 qv0 qv1 qv2 run_stat
# 1 load_3 3 40.0 15.0 1.0 0.0 0.0 1.0 0.0 0.0 1
# 2 load_5 5 55.0 20.0 1.0 0.0 0.0 1.0 0.0 0.0 1
</ACLoad>

<ACBranch>
@ idx name i_node j_node r x b run_stat
# 1 line_1_2 1 2 0.01 0.05 0.02 1
# 2 line_2_3 2 3 0.0001 0.0002 0.04 1
</ACBranch>

<ACTransformer>
@ idx name i_node j_node r x gt bt tap shift run_stat
# 1 tx_3_4 3 4 0.00005 0.00015 0.001 -0.002 1.0 0.0 1
# 2 tx_4_5 4 5 0.0002 0.0004 0.0 0.0 1.02 0.0 1
</ACTransformer>
"""
    path = tmp_path / "ac_small_z.e"
    path.write_text(e_text, encoding="utf-8")
    return path


def _write_dc_small_z_case(tmp_path: Path) -> Path:
    """构造 4 节点直流测试系统：
    - dcline_1_2: 普通电阻线路 (r=0.02)
    - dcline_2_3: 小电阻线路 (r=2e-4) -> 应按零阻抗支路处理
    - dcline_3_4: 零电阻线路 (r=0.0) -> 应按零阻抗支路处理
    """
    e_text = """<!System=DC_SMALL_Z!>
<Model>
@ idx name p_base u_unit p_unit i_unit
# 1 DC_SMALL_Z 100.0 kV MW kA
</Model>

<DCNode>
@ idx name vbase voltage run_stat
# 1 dcbus_1 100.0 102.0 1
# 2 dcbus_2 100.0 100.0 1
# 3 dcbus_3 100.0 100.0 1
# 4 dcbus_4 100.0 100.0 1
</DCNode>

<DCGenerator>
@ idx name node control_type p_set v_set i_set run_stat
# 1 dcgen_1 1 V 0.0 102.0 0.0 1
</DCGenerator>

<DCLoad>
@ idx name node pbase pv0 pv1 pv2 run_stat
# 1 dcload_3 3 35.0 1.0 0.0 0.0 1
# 2 dcload_4 4 45.0 1.0 0.0 0.0 1
</DCLoad>

<DCBranch>
@ idx name i_node j_node r run_stat
# 1 dcline_1_2 1 2 0.02 1
# 2 dcline_2_3 2 3 0.0002 1
# 3 dcline_3_4 3 4 0.0 1
</DCBranch>
"""
    path = tmp_path / "dc_small_z.e"
    path.write_text(e_text, encoding="utf-8")
    return path


def test_ac_lf_and_se_small_impedance_as_zero_branch(tmp_path: Path):
    """验证交流 LF 与 SE 将 <5e-4 线路及单位变比变压器按零阻抗处理，并保真充电/励磁导纳与解析雅可比。"""
    e_path = _write_ac_small_z_case(tmp_path)

    # 1. AC LF 验证
    ppc = build_ac_ppc_from_e_file(e_path)
    calc = ACPowerFlowCalc(ppc, parameters=_make_lf_params(5e-4))
    rc = calc.run()
    assert rc == 0 and calc.converged
    # line_2_3 (row 1) 与 tx_3_4 (row 0) 应转为零阻抗；tx_4_5 (tap=1.05) 应保持普通变压器
    assert calc._small_z_branch_rows.tolist() == [1]
    assert calc._small_z_transformer_rows.tolist() == [0]
    assert calc.ppc_branch_rows.tolist() == [0]
    assert calc.ppc_transformer_rows.tolist() == [1]

    bus_res = calc.result["bus"]
    br_res = calc.result["branch"]
    tr_res = calc.result["transformer"]

    # bus_2, bus_3, bus_4 通过两条零阻抗等效支路等电位
    assert np.isclose(bus_res[1, AC_BUS_COLS["voltage"]], bus_res[2, AC_BUS_COLS["voltage"]], atol=1e-9)
    assert np.isclose(bus_res[2, AC_BUS_COLS["voltage"]], bus_res[3, AC_BUS_COLS["voltage"]], atol=1e-9)
    assert np.isclose(bus_res[1, AC_BUS_COLS["angle"]], bus_res[2, AC_BUS_COLS["angle"]], atol=1e-9)
    assert np.isclose(bus_res[2, AC_BUS_COLS["angle"]], bus_res[3, AC_BUS_COLS["angle"]], atol=1e-9)
    # bus_4 与 bus_5 经 tap=1.02 变压器，电压幅值不等
    assert abs(bus_res[3, AC_BUS_COLS["voltage"]] - bus_res[4, AC_BUS_COLS["voltage"]]) > 1e-2

    # 校验小阻抗支路回填潮流严格满足 KCL：
    # line_2_3 (b=0.04) 无串联损耗，两端充电无功各为 -0.5*b*V^2，故 P_ij + P_ji = 0, Q_ij + Q_ji = -b*V^2
    v2 = bus_res[1, AC_BUS_COLS["voltage"]]
    assert np.isclose(br_res[1, AC_BRANCH_COLS["i_p"]] + br_res[1, AC_BRANCH_COLS["j_p"]], 0.0, atol=1e-9)
    assert np.isclose(
        br_res[1, AC_BRANCH_COLS["i_q"]] + br_res[1, AC_BRANCH_COLS["j_q"]],
        -0.04 * v2 * v2,
        atol=1e-9,
    )
    # 节点 2 功率平衡：line_1_2 的 j 端流出 + line_2_3 的 i 端流出 = 0
    assert np.isclose(br_res[0, AC_BRANCH_COLS["j_p"]] + br_res[1, AC_BRANCH_COLS["i_p"]], 0.0, atol=1e-9)
    assert np.isclose(br_res[0, AC_BRANCH_COLS["j_q"]] + br_res[1, AC_BRANCH_COLS["i_q"]], 0.0, atol=1e-9)
    # tx_3_4 含励磁导纳 gt=0.001, bt=-0.002，故 P_ij + P_ji = gt*V^2, Q_ij + Q_ji = -bt*V^2
    assert np.isclose(tr_res[0, AC_TR_COLS["i_p"]] + tr_res[0, AC_TR_COLS["j_p"]], 0.001 * v2 * v2, atol=1e-9)
    assert np.isclose(tr_res[0, AC_TR_COLS["i_q"]] + tr_res[0, AC_TR_COLS["j_q"]], 0.002 * v2 * v2, atol=1e-9)

    # 2. 基于 LF 真值构造含两端 P/Q/I/V 量测的 .meas 文件（有名值：kV / MW / kA），验证 AC SE 雅可比与估计精度
    v_base_kv = 100.0
    p_base_mw = 100.0
    i_base_ka = p_base_mw / (np.sqrt(3.0) * v_base_kv)
    meas_rows = []
    mid = 1

    def add_m(dtype: str, dname: str, mtype: str, val: float, w: float = 100.0):
        nonlocal mid
        meas_rows.append(f"# {mid} m_{mid} {dtype} {dname} {mtype} {val:.10f} {w} 1")
        mid += 1

    for i in range(5):
        add_m("ACNode", f"bus_{i + 1}", "V", float(bus_res[i, AC_BUS_COLS["voltage"]]) * v_base_kv, 400.0)
    for row_i, name in [(0, "line_1_2"), (1, "line_2_3")]:
        add_m("ACBranch", name, "P_FROM", float(br_res[row_i, AC_BRANCH_COLS["i_p"]]) * p_base_mw)
        add_m("ACBranch", name, "Q_FROM", float(br_res[row_i, AC_BRANCH_COLS["i_q"]]) * p_base_mw)
        add_m("ACBranch", name, "I_FROM", float(br_res[row_i, AC_BRANCH_COLS["i_c"]]) * i_base_ka)
        add_m("ACBranch", name, "P_TO", float(br_res[row_i, AC_BRANCH_COLS["j_p"]]) * p_base_mw)
        add_m("ACBranch", name, "Q_TO", float(br_res[row_i, AC_BRANCH_COLS["j_q"]]) * p_base_mw)
        add_m("ACBranch", name, "I_TO", float(br_res[row_i, AC_BRANCH_COLS["j_c"]]) * i_base_ka)
    for row_i, name in [(0, "tx_3_4"), (1, "tx_4_5")]:
        add_m("ACTransformer", name, "P_FROM", float(tr_res[row_i, AC_TR_COLS["i_p"]]) * p_base_mw)
        add_m("ACTransformer", name, "Q_FROM", float(tr_res[row_i, AC_TR_COLS["i_q"]]) * p_base_mw)
        add_m("ACTransformer", name, "I_FROM", float(tr_res[row_i, AC_TR_COLS["i_c"]]) * i_base_ka)
        add_m("ACTransformer", name, "P_TO", float(tr_res[row_i, AC_TR_COLS["j_p"]]) * p_base_mw)
        add_m("ACTransformer", name, "Q_TO", float(tr_res[row_i, AC_TR_COLS["j_q"]]) * p_base_mw)
        add_m("ACTransformer", name, "I_TO", float(tr_res[row_i, AC_TR_COLS["j_c"]]) * i_base_ka)

    meas_path = tmp_path / "ac_small_z.meas"
    meas_path.write_text(
        "<Measurement>\n@ idx name dev_type dev_name meas_type value weight valid\n"
        + "\n".join(meas_rows)
        + "\n</Measurement>\n",
        encoding="utf-8",
    )

    est = ACStateEstimator(e_file=e_path, meas_file=meas_path, parameters=_make_se_params(5e-4))
    assert est.n_switch_current == 2  # line_2_3 + tx_3_4

    # 解析雅可比 vs 中心有限差分校验（重点检验带 b!=0 与 gt+j*bt 的零阻抗支路端功率/电流幅值导数）
    rng = np.random.default_rng(42)
    x_probe = est.initial_state(flat=True) + rng.normal(0.0, 0.05, size=est.n_state)
    H_ana = est.jacobian_sparse(x_probe).toarray()
    eps = 1e-6
    H_fd = np.zeros_like(H_ana)
    for col in range(est.n_state):
        xp = x_probe.copy()
        xm = x_probe.copy()
        xp[col] += eps
        xm[col] -= eps
        H_fd[:, col] = (est.evaluate(xp) - est.evaluate(xm)) / (2.0 * eps)
    assert np.max(np.abs(H_ana - H_fd)) < 1e-5

    est.run()
    assert est.converged
    est.apply_state(est.estimate_result.x)
    se_bus = est._ac_ppc_dict()["bus"]
    se_br = est._ac_ppc_dict()["branch"]
    se_tr = est._ac_ppc_dict()["transformer"]
    assert np.allclose(se_bus[:, AC_BUS_COLS["voltage"]], bus_res[:, AC_BUS_COLS["voltage"]], atol=1e-5)
    assert np.allclose(se_br[:, AC_BRANCH_COLS["i_p"]], br_res[:, AC_BRANCH_COLS["i_p"]], atol=1e-5)
    assert np.allclose(se_br[:, AC_BRANCH_COLS["i_q"]], br_res[:, AC_BRANCH_COLS["i_q"]], atol=1e-5)
    assert np.allclose(se_br[:, AC_BRANCH_COLS["j_q"]], br_res[:, AC_BRANCH_COLS["j_q"]], atol=1e-5)
    assert np.allclose(se_tr[:, AC_TR_COLS["i_p"]], tr_res[:, AC_TR_COLS["i_p"]], atol=1e-5)
    assert np.allclose(se_tr[:, AC_TR_COLS["j_q"]], tr_res[:, AC_TR_COLS["j_q"]], atol=1e-5)


def test_dc_lf_and_se_small_impedance_as_zero_branch(tmp_path: Path):
    """验证直流 LF 与 SE 将 |r| < 5e-4（含 r=0）支路按零阻抗支路处理并精准回填。"""
    e_path = _write_dc_small_z_case(tmp_path)

    # 1. DC LF 验证
    ppc = build_dc_ppc_from_e_file(e_path)
    calc = DCPowerFlowCalc(ppc, parameters=_make_lf_params(5e-4))
    rc = calc.run()
    assert rc == 0 and calc.converged
    # dcline_1_2 保留在常规 G 矩阵，dcline_2_3 (r=2e-4) 与 dcline_3_4 (r=0) 进入零阻抗体系
    assert calc.branch_idx.tolist() == [0]
    assert int(np.count_nonzero(calc._zero_type_code == 3)) == 2

    bus_res = calc.result["bus"]
    br_res = calc.result["branch"]
    assert np.isclose(bus_res[1, DC_BUS_COLS["voltage"]], bus_res[2, DC_BUS_COLS["voltage"]], atol=1e-9)
    assert np.isclose(bus_res[2, DC_BUS_COLS["voltage"]], bus_res[3, DC_BUS_COLS["voltage"]], atol=1e-9)
    # 功率与电流守恒校验
    assert np.isclose(br_res[1, DC_BRANCH_COLS["i_p"]], 0.80, atol=1e-8)
    assert np.isclose(br_res[2, DC_BRANCH_COLS["i_p"]], 0.45, atol=1e-8)
    assert np.isclose(br_res[1, DC_BRANCH_COLS["i_p"]] + br_res[1, DC_BRANCH_COLS["j_p"]], 0.0, atol=1e-9)

    # 2. DC SE 验证（有名值：kV / MW / kA，vbase=100kV, pbase=100MW -> ibase=1kA）
    v_base_kv = 100.0
    p_base_mw = 100.0
    i_base_ka = p_base_mw / v_base_kv
    meas_rows = []
    mid = 1

    def add_m(dtype: str, dname: str, mtype: str, val: float, w: float = 100.0):
        nonlocal mid
        meas_rows.append(f"# {mid} m_{mid} {dtype} {dname} {mtype} {val:.10f} {w} 1")
        mid += 1

    for i in range(4):
        add_m("DCNode", f"dcbus_{i + 1}", "V", float(bus_res[i, DC_BUS_COLS["voltage"]]) * v_base_kv, 400.0)
    for row_i, name in [(0, "dcline_1_2"), (1, "dcline_2_3"), (2, "dcline_3_4")]:
        add_m("DCBranch", name, "P_FROM", float(br_res[row_i, DC_BRANCH_COLS["i_p"]]) * p_base_mw)
        add_m("DCBranch", name, "P_TO", float(br_res[row_i, DC_BRANCH_COLS["j_p"]]) * p_base_mw)
        add_m("DCBranch", name, "I_FROM", float(br_res[row_i, DC_BRANCH_COLS["current"]]) * i_base_ka)

    meas_path = tmp_path / "dc_small_z.meas"
    meas_path.write_text(
        "<Measurement>\n@ idx name dev_type dev_name meas_type value weight valid\n"
        + "\n".join(meas_rows)
        + "\n</Measurement>\n",
        encoding="utf-8",
    )

    est = DCStateEstimator(e_file=e_path, meas_file=meas_path, parameters=_make_se_params(5e-4))
    assert est.n_switch == 2

    # 解析雅可比 vs 中心有限差分
    rng = np.random.default_rng(7)
    x_probe = est.initial_state(flat=True) + rng.normal(0.0, 0.05, size=est.n_state)
    H_ana = est.jacobian_sparse(x_probe).toarray()
    eps = 1e-6
    H_fd = np.zeros_like(H_ana)
    for col in range(est.n_state):
        xp = x_probe.copy()
        xm = x_probe.copy()
        xp[col] += eps
        xm[col] -= eps
        H_fd[:, col] = (est.evaluate(xp) - est.evaluate(xm)) / (2.0 * eps)
    assert np.max(np.abs(H_ana - H_fd)) < 1e-6

    est.run()
    assert est.converged
    est.apply_state(est.estimate_result.x)
    se_bus = est._dc_ppc["bus"]
    se_br = est._dc_ppc["branch"]
    assert np.allclose(se_bus[:, DC_BUS_COLS["voltage"]], bus_res[:, DC_BUS_COLS["voltage"]], atol=1e-6)
    assert np.allclose(se_br[:, DC_BRANCH_COLS["i_p"]], br_res[:, DC_BRANCH_COLS["i_p"]], atol=1e-6)
    assert np.allclose(se_br[:, DC_BRANCH_COLS["current"]], br_res[:, DC_BRANCH_COLS["current"]], atol=1e-6)


def test_small_impedance_threshold_disable_and_bdr(tmp_path: Path):
    """验证 zero_impedance_threshold=0.0 可关闭小阻抗归零，且小阻抗支路上的坏数据可被 BDR 精准剔除。"""
    e_path = _write_ac_small_z_case(tmp_path)

    # 1. threshold=0.0 时 line_2_3 与 tx_3_4 均应保留为普通有限阻抗支路
    ppc0 = build_ac_ppc_from_e_file(e_path)
    calc0 = ACPowerFlowCalc(ppc0, parameters=_make_lf_params(0.0))
    assert calc0.run() == 0 and calc0.converged
    assert calc0._small_z_branch_rows.size == 0
    assert calc0._small_z_transformer_rows.size == 0
    assert calc0.ppc_branch_rows.tolist() == [0, 1]
    assert calc0.ppc_transformer_rows.tolist() == [0, 1]

    # 2. threshold=5e-4 下在 line_2_3 的 P_FROM 量测注入显著粗差，验证 BDR 精准剔除且估计恢复真值
    ppc = build_ac_ppc_from_e_file(e_path)
    calc = ACPowerFlowCalc(ppc, parameters=_make_lf_params(5e-4))
    assert calc.run() == 0 and calc.converged
    bus_res = calc.result["bus"]
    br_res = calc.result["branch"]
    tr_res = calc.result["transformer"]
    v_base_kv, p_base_mw = 100.0, 100.0
    i_base_ka = p_base_mw / (np.sqrt(3.0) * v_base_kv)

    meas_rows = []
    mid = 1

    def add_m(dtype: str, dname: str, mtype: str, val: float, w: float = 100.0):
        nonlocal mid
        meas_rows.append(f"# {mid} m_{mid} {dtype} {dname} {mtype} {val:.10f} {w} 1")
        mid += 1

    for i in range(5):
        add_m("ACNode", f"bus_{i + 1}", "V", float(bus_res[i, AC_BUS_COLS["voltage"]]) * v_base_kv, 400.0)
    for row_i, name in [(0, "line_1_2"), (1, "line_2_3")]:
        p_from_val = float(br_res[row_i, AC_BRANCH_COLS["i_p"]]) * p_base_mw
        if name == "line_2_3":
            # 在小阻抗支路 line_2_3 的 P_FROM 上注入 +50 MW 粗差
            p_from_val += 50.0
        add_m("ACBranch", name, "P_FROM", p_from_val)
        add_m("ACBranch", name, "Q_FROM", float(br_res[row_i, AC_BRANCH_COLS["i_q"]]) * p_base_mw)
        add_m("ACBranch", name, "I_FROM", float(br_res[row_i, AC_BRANCH_COLS["i_c"]]) * i_base_ka)
        add_m("ACBranch", name, "P_TO", float(br_res[row_i, AC_BRANCH_COLS["j_p"]]) * p_base_mw)
        add_m("ACBranch", name, "Q_TO", float(br_res[row_i, AC_BRANCH_COLS["j_q"]]) * p_base_mw)
        add_m("ACBranch", name, "I_TO", float(br_res[row_i, AC_BRANCH_COLS["j_c"]]) * i_base_ka)
    for row_i, name in [(0, "tx_3_4"), (1, "tx_4_5")]:
        add_m("ACTransformer", name, "P_FROM", float(tr_res[row_i, AC_TR_COLS["i_p"]]) * p_base_mw)
        add_m("ACTransformer", name, "Q_FROM", float(tr_res[row_i, AC_TR_COLS["i_q"]]) * p_base_mw)
        add_m("ACTransformer", name, "P_TO", float(tr_res[row_i, AC_TR_COLS["j_p"]]) * p_base_mw)
        add_m("ACTransformer", name, "Q_TO", float(tr_res[row_i, AC_TR_COLS["j_q"]]) * p_base_mw)

    meas_path = tmp_path / "ac_small_z_bad.meas"
    meas_path.write_text(
        "<Measurement>\n@ idx name dev_type dev_name meas_type value weight valid\n"
        + "\n".join(meas_rows)
        + "\n</Measurement>\n",
        encoding="utf-8",
    )

    est = ACStateEstimator(e_file=e_path, meas_file=meas_path, parameters=_make_se_params(5e-4))
    est.run(remove_bad_data=True)
    assert est.converged
    bad_targets = {
        (getattr(b.measurement, "dev_name", getattr(b.measurement, "device_name", "")), b.measurement.meas_type)
        for b in est.removed_bad_data
    }
    assert ("line_2_3", "P_FROM") in bad_targets
    est.apply_state(est.estimate_result.x)
    se_br = est._ac_ppc_dict()["branch"]
    assert np.isclose(se_br[1, AC_BRANCH_COLS["i_p"]], br_res[1, AC_BRANCH_COLS["i_p"]], atol=1e-4)


def test_aat_solver_constraint_aware_content_key_and_damping():
    """验证 CholmodAAtNormalEquationSolver._aat_content_key 在约束感知阻尼路径下正常复用且不抛出 AttributeError。"""
    from scipy.sparse import csc_matrix
    from secore.se_math import CholmodAAtNormalEquationSolver

    n = 12
    # 构造含常规量测列与高权约束列（权重跨度 > 1e6）的稀疏操作数 A_csc
    rows, cols, data = [], [], []
    col_id = 0
    for i in range(n):
        rows.append(i); cols.append(col_id); data.append(1.0); col_id += 1
    for i in range(n - 1):
        rows.extend([i, i + 1]); cols.extend([col_id, col_id]); data.extend([1.0, -1.0]); col_id += 1
    # 附加高权约束列（触发 use_constraint_aware = True）
    n_normal = col_id
    for i in range(0, n, 2):
        rows.append(i); cols.append(col_id); data.append(1.0e4); col_id += 1
    A_csc = csc_matrix((data, (rows, cols)), shape=(n, col_id))
    A_csc._aat_assembly_version = 1
    constraint_mask = np.zeros(col_id, dtype=bool)
    constraint_mask[n_normal:] = True

    rhs = np.linspace(1.0, 2.0, n, dtype=np.float64)
    solver = CholmodAAtNormalEquationSolver(assume_fixed_pattern=True)
    assert solver._aat_content_key(A_csc) == (id(A_csc), 1)

    sol0, _ = solver.solve(A_csc, rhs, damping=0.0)
    assert sol0.shape == (n,) and np.all(np.isfinite(sol0))

    # 同一装配版本下切入约束感知阻尼求解，不应抛出 AttributeError，且解满足正定正规方程
    sol_d, _ = solver.solve(A_csc, rhs, damping=0.1, constraint_col_mask=constraint_mask)
    assert sol_d.shape == (n,) and np.all(np.isfinite(sol_d))


def test_ac_se_unwrapped_large_initial_angle_folds_and_converges(tmp_path: Path):
    """验证 E-file 含展开超界初始相角（如 1176°）时，ACStateEstimator 自动 2π 主值折叠并顺利收敛。"""
    e_path = _write_ac_small_z_case(tmp_path)
    # 先用正常模型求潮流真值生成量测
    ppc = build_ac_ppc_from_e_file(e_path)
    calc = ACPowerFlowCalc(ppc, parameters=_make_lf_params(5e-4))
    assert calc.run() == 0 and calc.converged
    bus_res = calc.result["bus"]
    br_res = calc.result["branch"]
    tr_res = calc.result["transformer"]
    v_base_kv, p_base_mw = 100.0, 100.0
    meas_rows = []
    mid = 1

    def add_m(dtype: str, dname: str, mtype: str, val: float, w: float = 100.0):
        nonlocal mid
        meas_rows.append(f"# {mid} m_{mid} {dtype} {dname} {mtype} {val:.10f} {w} 1")
        mid += 1

    for i in range(5):
        add_m("ACNode", f"bus_{i + 1}", "V", float(bus_res[i, AC_BUS_COLS["voltage"]]) * v_base_kv, 400.0)
    for row_i, name in [(0, "line_1_2"), (1, "line_2_3")]:
        add_m("ACBranch", name, "P_FROM", float(br_res[row_i, AC_BRANCH_COLS["i_p"]]) * p_base_mw)
        add_m("ACBranch", name, "Q_FROM", float(br_res[row_i, AC_BRANCH_COLS["i_q"]]) * p_base_mw)
    for row_i, name in [(0, "tx_3_4"), (1, "tx_4_5")]:
        add_m("ACTransformer", name, "P_FROM", float(tr_res[row_i, AC_TR_COLS["i_p"]]) * p_base_mw)
        add_m("ACTransformer", name, "Q_FROM", float(tr_res[row_i, AC_TR_COLS["i_q"]]) * p_base_mw)

    meas_path = tmp_path / "ac_unwrapped.meas"
    meas_path.write_text(
        "<Measurement>\n@ idx name dev_type dev_name meas_type value weight valid\n"
        + "\n".join(meas_rows)
        + "\n</Measurement>\n",
        encoding="utf-8",
    )

    # 将 E-file 中 bus_1（参考母线）的初始相角改为展开大角度 1176.38°
    e_txt = e_path.read_text(encoding="utf-8").replace(
        "# 1 bus_1 100.0 102.0 0.0 1",
        "# 1 bus_1 100.0 102.0 1176.38498 1",
    )
    e_unwrapped = tmp_path / "ac_unwrapped.e"
    e_unwrapped.write_text(e_txt, encoding="utf-8")

    params = _make_se_params(5e-4).with_overrides(flat_start=False)
    est = ACStateEstimator(e_file=e_unwrapped, meas_file=meas_path, parameters=params)
    x0 = est.initial_state(flat=False)
    assert float(np.max(np.abs(x0[: est.n_angle]))) <= np.pi + 1e-12

    est.run(remove_bad_data=False)
    assert est.converged
    est.apply_state(est.estimate_result.x)
    se_bus = est._ac_ppc_dict()["bus"]
    assert np.allclose(se_bus[:, AC_BUS_COLS["voltage"]], bus_res[:, AC_BUS_COLS["voltage"]], atol=1e-5)


def test_ac_se_merge_active_plan_dict_handles_bool_flags():
    """验证 _merge_active_plan_dict 合并含标量 bool 标志位时不触发 zero-dimensional arrays cannot be concatenated。"""
    head = {
        "handled_mask": np.array([True, False], dtype=bool),
        "voltage_rows": np.array([0], dtype=np.int64),
        "power_rows": np.array([1], dtype=np.int64),
        "current_rows": np.array([], dtype=np.int64),
        "power_has_third": False,
        "current_has_third": False,
    }
    tail = {
        "handled_mask": np.array([True], dtype=bool),
        "voltage_rows": np.array([], dtype=np.int64),
        "power_rows": np.array([0], dtype=np.int64),
        "current_rows": np.array([], dtype=np.int64),
        "power_has_third": True,
        "current_has_third": False,
    }
    merged = ACStateEstimator._merge_active_plan_dict(
        head,
        tail,
        row_offset=2,
        row_keys=("voltage_rows", "power_rows", "current_rows"),
    )
    assert merged["power_has_third"] is True
    assert merged["current_has_third"] is False
    assert merged["power_rows"].tolist() == [1, 2]


def test_ac_se_parallel_zero_impedance_loop_rank_restored(tmp_path: Path):
    """验证并联无量测小阻抗闭环由 _add_zero_impedance_loop_rank_pseudo_measurements 自动保秩且稳定收敛。"""
    # 在 5 节点 AC 算例中给 bus_2->bus_3 增加一条并联小阻抗支路 line_2_3_b，且两条支路均不给任何直接功率量测
    e_base = _write_ac_small_z_case(tmp_path)
    e_txt = e_base.read_text(encoding="utf-8").replace(
        "# 2 line_2_3 2 3 0.0001 0.0002 0.04 1",
        "# 2 line_2_3 2 3 0.0001 0.0002 0.04 1\n# 3 line_2_3_b 2 3 0.00015 0.00025 0.01 1",
    )
    e_loop = tmp_path / "ac_parallel_small_z.e"
    e_loop.write_text(e_txt, encoding="utf-8")

    ppc = build_ac_ppc_from_e_file(e_loop)
    calc = ACPowerFlowCalc(ppc, parameters=_make_lf_params(5e-4))
    assert calc.run() == 0 and calc.converged
    bus_res = calc.result["bus"]
    br_res = calc.result["branch"]
    tr_res = calc.result["transformer"]
    v_base_kv, p_base_mw = 100.0, 100.0

    meas_rows = []
    mid = 1

    def add_m(dtype: str, dname: str, mtype: str, val: float, w: float = 100.0):
        nonlocal mid
        meas_rows.append(f"# {mid} m_{mid} {dtype} {dname} {mtype} {val:.10f} {w} 1")
        mid += 1

    for i in range(5):
        add_m("ACNode", f"bus_{i + 1}", "V", float(bus_res[i, AC_BUS_COLS["voltage"]]) * v_base_kv, 400.0)
    # 故意不给 line_2_3 和 line_2_3_b 任何直接支路量测，仅给常规线路 line_1_2 与变压器量测
    add_m("ACBranch", "line_1_2", "P_FROM", float(br_res[0, AC_BRANCH_COLS["i_p"]]) * p_base_mw)
    add_m("ACBranch", "line_1_2", "Q_FROM", float(br_res[0, AC_BRANCH_COLS["i_q"]]) * p_base_mw)
    add_m("ACBranch", "line_1_2", "P_TO", float(br_res[0, AC_BRANCH_COLS["j_p"]]) * p_base_mw)
    add_m("ACBranch", "line_1_2", "Q_TO", float(br_res[0, AC_BRANCH_COLS["j_q"]]) * p_base_mw)
    for row_i, name in [(0, "tx_3_4"), (1, "tx_4_5")]:
        add_m("ACTransformer", name, "P_FROM", float(tr_res[row_i, AC_TR_COLS["i_p"]]) * p_base_mw)
        add_m("ACTransformer", name, "Q_FROM", float(tr_res[row_i, AC_TR_COLS["i_q"]]) * p_base_mw)
        add_m("ACTransformer", name, "P_TO", float(tr_res[row_i, AC_TR_COLS["j_p"]]) * p_base_mw)
        add_m("ACTransformer", name, "Q_TO", float(tr_res[row_i, AC_TR_COLS["j_q"]]) * p_base_mw)

    meas_path = tmp_path / "ac_parallel_small_z.meas"
    meas_path.write_text(
        "<Measurement>\n@ idx name dev_type dev_name meas_type value weight valid\n"
        + "\n".join(meas_rows)
        + "\n</Measurement>\n",
        encoding="utf-8",
    )

    est = ACStateEstimator(e_file=e_loop, meas_file=meas_path, parameters=_make_se_params(5e-4))
    assert est.n_switch_current == 3  # line_2_3 + line_2_3_b + tx_3_4
    from model.meas_model import DEVICE_TYPE_CODES, MEAS_STATUS_PSEUDO, MEAS_TYPE_CODES

    tbl = est.active_measurements.table
    zloop_mask = (
        (np.asarray(tbl.status_code) == MEAS_STATUS_PSEUDO)
        & (np.asarray(tbl.device_type_code) == DEVICE_TYPE_CODES["ACBranch"])
        & (np.asarray(tbl.device_pos) == 2)
        & np.isin(np.asarray(tbl.meas_type_code), [MEAS_TYPE_CODES["P_FROM"], MEAS_TYPE_CODES["Q_FROM"]])
    )
    assert int(np.count_nonzero(zloop_mask)) == 2  # 闭环弦边 P_FROM + Q_FROM 各 1 条极弱保秩伪量测

    est.run(remove_bad_data=False)
    assert est.converged
    est.apply_state(est.estimate_result.x)
    se_bus = est._ac_ppc_dict()["bus"]
    assert np.allclose(se_bus[:, AC_BUS_COLS["voltage"]], bus_res[:, AC_BUS_COLS["voltage"]], atol=1e-5)


def test_power_flow_seed_state_is_physical_rejects_antiphase_and_multiturn(tmp_path: Path):
    """验证 _power_flow_seed_state_is_physical 拦截跨周期跳圈（|θ|>2π）与支路反相幽灵解（Δθ>120°）。"""
    e_path = _write_ac_small_z_case(tmp_path)
    ppc = build_ac_ppc_from_e_file(e_path)
    n_bus = int(ppc["bus"].shape[0])
    v_ok = np.ones(n_bus, dtype=np.float64)
    th_ok = np.linspace(0.0, -0.15, n_bus, dtype=np.float64)
    assert ACStateEstimator._power_flow_seed_state_is_physical(ppc, th_ok, v_ok, min_voltage=0.1)

    # 1. 跨周期跳圈（+5π = 900°）：应被拒绝
    th_multiturn = th_ok.copy()
    th_multiturn[1:] += 5.0 * np.pi
    assert not ACStateEstimator._power_flow_seed_state_is_physical(ppc, th_multiturn, v_ok, min_voltage=0.1)

    # 2. 相邻支路反相 170°（未超 2π 但超出 120° 稳定极限）：应被拒绝
    th_antiphase = th_ok.copy()
    th_antiphase[1:] = np.deg2rad(170.0)
    assert not ACStateEstimator._power_flow_seed_state_is_physical(ppc, th_antiphase, v_ok, min_voltage=0.1)


def test_solve_aat_with_lm_guard_accept_undamped_override():
    """验证 solve_aat_with_lm_guard 的 accept_undamped_fn 回调按需放行正定无阻尼方向或退回 LM 梯队。"""
    from scipy.sparse import csc_matrix
    from secore.se_math import CholmodAAtNormalEquationSolver
    from secore.se_wls_solver import solve_aat_with_lm_guard

    A = csc_matrix(np.eye(6, dtype=np.float64))
    rhs = np.array([2.0, 1.0, 0.5, -0.5, -1.0, -2.0], dtype=np.float64)
    solver = CholmodAAtNormalEquationSolver(assume_fixed_pattern=True)

    # 触发 needs_lm_guard_fn 但 accept_undamped_fn 返回 True -> 放行无阻尼方向
    dx_ok, _, damp_ok, solved_ok, spd_fail, used_lm = solve_aat_with_lm_guard(
        solver,
        A,
        rhs,
        step_damping=0.0,
        n_state=6,
        needs_lm_guard_fn=lambda dx, strict_step=True: float(np.max(np.abs(dx))) > 1.0,
        accept_undamped_fn=lambda dx: True,
    )
    assert solved_ok and not spd_fail and not used_lm and damp_ok == 0.0
    assert np.allclose(dx_ok, rhs, atol=1e-9)

    # accept_undamped_fn 返回 False -> 正常进入 LM 阻尼梯队
    dx_lm, _, damp_lm, solved_lm, _, used_lm2 = solve_aat_with_lm_guard(
        solver,
        A,
        rhs,
        step_damping=0.0,
        n_state=6,
        needs_lm_guard_fn=lambda dx, strict_step=True: float(np.max(np.abs(dx))) > 1.0,
        accept_undamped_fn=lambda dx: False,
    )
    assert solved_lm and used_lm2 and damp_lm > 0.0
    assert float(np.max(np.abs(dx_lm))) < float(np.max(np.abs(rhs)))


def test_default_zero_impedance_threshold_is_1e4(tmp_path: Path):
    """验证 LF/SE 标幺化零阻抗默认阈值为 1e-4：>= 1e-4 支路保持普通支路，5e-5 支路归为零阻抗支路。"""
    from lfcore.common import ac_small_impedance_branch_mask, dc_small_impedance_branch_mask

    assert DEFAULT_ZERO_IMPEDANCE_THRESHOLD == 1e-4
    lf_p = _make_lf_params()
    se_p = _make_se_params()
    assert lf_p.zero_impedance_threshold == 1e-4
    assert se_p.zero_impedance_threshold == 1e-4

    # 校验交/直流小阻抗判据在默认阈值 1e-4 下的边界行为
    ac_m = ac_small_impedance_branch_mask(
        np.array([5e-5, 1e-4, 0.0], dtype=np.float64),
        np.array([8e-5, 2e-4, 1e-4], dtype=np.float64),
        DEFAULT_ZERO_IMPEDANCE_THRESHOLD,
    )
    assert ac_m.tolist() == [True, False, False]

    dc_m = dc_small_impedance_branch_mask(
        np.array([5e-5, 1e-4, 2e-4, 0.0], dtype=np.float64),
        DEFAULT_ZERO_IMPEDANCE_THRESHOLD,
    )
    assert dc_m.tolist() == [True, False, False, True]

    # 校验默认参数下 _write_ac_small_z_case 中 r=1e-4,x=2e-4 线路不被归零（n_switch_current == 0）
    e_path = _write_ac_small_z_case(tmp_path)
    ppc = build_ac_ppc_from_e_file(e_path)
    calc = ACPowerFlowCalc(ppc, parameters=lf_p)
    assert calc.zero_impedance_threshold == 1e-4
    assert calc.run() == 0
    assert calc.converged
    assert int(getattr(calc, "n_zero_branch_eff", len(getattr(calc, "zero_branch_edges", ())))) == 0

