"""专项回归单测：验证 ACBranch / ACTransformer / ACThreeWindingTransformer / ACLoad / ACGenerator
电流量测（无符号有效值 >= 0）在 AC 与 Hybrid 状态估计全链路中的正确性、平滑性、
精确二阶曲率收敛性、平启动可观测性、预过滤与坏数据辨识。
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from algorithm_parameters import PowerFlowParameters, StateEstimationParameters
from lfcore.ac_lf import ACPowerFlowCalc
from lfcore.hybrid_lf import HybridPowerFlowCalc
from model.ac_array_model import (
    BRANCH_COLS,
    BUS_COLS,
    GEN_COLS,
    LOAD_COLS,
    THREE_WINDING_TRANSFORMER_COLS,
    TRANSFORMER_COLS,
    build_ac_ppc_from_e_file,
)
from model.dc_array_model import BRANCH_COLS as DC_BRANCH_COLS
from model.hybrid_array_model import build_hybrid_ppc_from_e_file
from model.meas_type import (
    MEAS_TYPE_I_FROM,
    MEAS_TYPE_I_GEN,
    MEAS_TYPE_I_LOAD,
    MEAS_TYPE_I_THIRD,
    MEAS_TYPE_I_TO,
)
from secore.ac_se import ACStateEstimator
from secore.hybrid_se import HybridStateEstimator
from secore.meas_prefilter import REASON_CURRENT_OUT_OF_RANGE


LF_PARAMS = PowerFlowParameters(tol=1e-10, max_iter=50, min_voltage=0.1, divergence_threshold=1e6)
SE_PARAMS = StateEstimationParameters(
    tol=1e-6,
    max_iter=80,
    diff_step=1e-6,
    flat_start=True,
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


def _build_5dev_ac_network_text(*, light_load: bool = False, zero_shunt_b: bool = False) -> str:
    """构造同时包含 ACBranch / ACTransformer / ACThreeWindingTransformer / ACLoad / ACGenerator 的 3 电压等级交流网。"""
    b_val = 0.0 if zero_shunt_b else 0.02
    lp1, lq1 = (0.001, 0.0005) if light_load else (40.0, 15.0)
    lp2, lq2 = (0.0002, 0.0001) if light_load else (25.0, 10.0)
    lp3, lq3 = (0.0, 0.0) if light_load else (15.0, 5.0)
    gp2 = 0.0005 if light_load else 30.0
    return f"""<Model>
@ p_base u_unit p_unit i_unit
# 100.0 kV MW kA
</Model>

<ACNode>
@ idx name vbase voltage angle isl run_stat
# 1 n1 220.0 220.0 0.0 1 1
# 2 n2 220.0 220.0 0.0 1 1
# 3 n3 110.0 110.0 0.0 1 1
# 4 n4 35.0 35.0 0.0 1 1
# 5 n5 110.0 110.0 0.0 1 1
</ACNode>

<ACBranch>
@ idx name i_node j_node r x b run_stat i_max
# 1 br1 1 2 0.01 0.08 {b_val} 1 5.0
# 2 br2 3 5 0.015 0.09 {b_val} 1 5.0
</ACBranch>

<ACTransformer>
@ idx name i_node j_node r x tap shift run_stat i_max
# 1 tr1 2 3 0.005 0.06 1.02 0.0 1 5.0
</ACTransformer>

<ACThreeWindingTransformer>
@ idx name i_node j_node k_node i_r i_x j_r j_x k_r k_x i_tap j_tap k_tap run_stat i_max
# 1 tr3 2 5 4 0.002 0.025 0.002 0.025 0.003 0.035 1.01 1.0 0.99 1 5.0
</ACThreeWindingTransformer>

<ACGenerator>
@ idx name node control_type p_set q_set v_set alpha p_min p_max q_min q_max run_stat
# 1 g1 1 SLACK 50.0 10.0 224.4 1.0 -50.0 200.0 -100.0 100.0 1
# 2 g2 3 PV {gp2} 5.0 111.1 1.0 -50.0 200.0 -100.0 100.0 1
</ACGenerator>

<ACLoad>
@ idx name node pbase pv0 pv1 pv2 qbase qv0 qv1 qv2 run_stat
# 1 ld1 3 {lp1} 1.0 0.0 0.0 {lq1} 1.0 0.0 0.0 1
# 2 ld2 4 {lp2} 1.0 0.0 0.0 {lq2} 1.0 0.0 0.0 1
# 3 ld3 5 {lp3} 1.0 0.0 0.0 {lq3} 1.0 0.0 0.0 1
</ACLoad>
"""


def _solve_ac_lf(e_path: Path):
    ppc = build_ac_ppc_from_e_file(str(e_path))
    lf = ACPowerFlowCalc(ppc, parameters=LF_PARAMS, keep_node_objects=False, verbose=False)
    lf.prepare()
    assert lf.run(result_mode="array") == 0
    res = lf.result if isinstance(getattr(lf, "result", None), dict) and lf.result else lf.ppc
    return ppc, res


def _build_ac_meas_rows_from_lf(
    ppc: dict,
    res: dict,
    *,
    include_pq: bool = True,
    include_v: bool = True,
    include_i: bool = True,
    overrides: dict | None = None,
    weight_v: float = 100.0,
    weight_pq: float = 100.0,
    weight_i: float = 100.0,
    start_id: int = 1,
) -> list[str]:
    """根据交流潮流结果生成物理单位量测行（kV / MW / Mvar / kA）。"""
    p_base = float(ppc["base"]["p_base"])
    bus = res["bus"]
    bus_id_to_row = {int(bus[r, BUS_COLS["idx"]]): r for r in range(bus.shape[0])}
    node_names = ppc["bus_name"]
    vbase_by_row = np.abs(bus[:, BUS_COLS["vbase"]])
    ibase_by_row = p_base / (np.sqrt(3.0) * vbase_by_row)

    rows: list[str] = []
    mid = int(start_id)

    def add(dt: str, dname: str, mt: str, w: float, val: float) -> None:
        nonlocal mid
        if overrides and (dt, dname, mt) in overrides:
            val = overrides[(dt, dname, mt)](val)
        rows.append(f"# {mid} m{mid} {dt} {dname} {mt} {w} 1 {val:.12g} 0")
        mid += 1

    if include_v:
        for r in range(bus.shape[0]):
            add("ACNode", node_names[r], "V", weight_v, float(bus[r, BUS_COLS["voltage"]] * vbase_by_row[r]))

    br = res["branch"]
    br_names = ppc["branch_name"]
    for r in range(br.shape[0]):
        ri = bus_id_to_row[int(br[r, BRANCH_COLS["i_node"]])]
        rj = bus_id_to_row[int(br[r, BRANCH_COLS["j_node"]])]
        if include_pq:
            add("ACBranch", br_names[r], "P_FROM", weight_pq, float(br[r, BRANCH_COLS["i_p"]] * p_base))
            add("ACBranch", br_names[r], "Q_FROM", weight_pq, float(br[r, BRANCH_COLS["i_q"]] * p_base))
            add("ACBranch", br_names[r], "P_TO", weight_pq, float(br[r, BRANCH_COLS["j_p"]] * p_base))
            add("ACBranch", br_names[r], "Q_TO", weight_pq, float(br[r, BRANCH_COLS["j_q"]] * p_base))
        if include_i:
            add("ACBranch", br_names[r], "I_FROM", weight_i, float(br[r, BRANCH_COLS["i_c"]] * ibase_by_row[ri]))
            add("ACBranch", br_names[r], "I_TO", weight_i, float(br[r, BRANCH_COLS["j_c"]] * ibase_by_row[rj]))

    tr = res["transformer"]
    tr_names = ppc["transformer_name"]
    for r in range(tr.shape[0]):
        ri = bus_id_to_row[int(tr[r, TRANSFORMER_COLS["i_node"]])]
        rj = bus_id_to_row[int(tr[r, TRANSFORMER_COLS["j_node"]])]
        if include_pq:
            add("ACTransformer", tr_names[r], "P_FROM", weight_pq, float(tr[r, TRANSFORMER_COLS["i_p"]] * p_base))
            add("ACTransformer", tr_names[r], "Q_FROM", weight_pq, float(tr[r, TRANSFORMER_COLS["i_q"]] * p_base))
            add("ACTransformer", tr_names[r], "P_TO", weight_pq, float(tr[r, TRANSFORMER_COLS["j_p"]] * p_base))
            add("ACTransformer", tr_names[r], "Q_TO", weight_pq, float(tr[r, TRANSFORMER_COLS["j_q"]] * p_base))
        if include_i:
            add("ACTransformer", tr_names[r], "I_FROM", weight_i, float(tr[r, TRANSFORMER_COLS["i_c"]] * ibase_by_row[ri]))
            add("ACTransformer", tr_names[r], "I_TO", weight_i, float(tr[r, TRANSFORMER_COLS["j_c"]] * ibase_by_row[rj]))

    tr3 = res["three_winding_transformer"]
    tr3_names = ppc["three_winding_transformer_name"]
    for r in range(tr3.shape[0]):
        ri = bus_id_to_row[int(tr3[r, THREE_WINDING_TRANSFORMER_COLS["i_node"]])]
        rj = bus_id_to_row[int(tr3[r, THREE_WINDING_TRANSFORMER_COLS["j_node"]])]
        rk = bus_id_to_row[int(tr3[r, THREE_WINDING_TRANSFORMER_COLS["k_node"]])]
        if include_pq:
            add("ACThreeWindingTransformer", tr3_names[r], "P_FROM", weight_pq, float(tr3[r, THREE_WINDING_TRANSFORMER_COLS["i_p"]] * p_base))
            add("ACThreeWindingTransformer", tr3_names[r], "Q_FROM", weight_pq, float(tr3[r, THREE_WINDING_TRANSFORMER_COLS["i_q"]] * p_base))
            add("ACThreeWindingTransformer", tr3_names[r], "P_TO", weight_pq, float(tr3[r, THREE_WINDING_TRANSFORMER_COLS["j_p"]] * p_base))
            add("ACThreeWindingTransformer", tr3_names[r], "Q_TO", weight_pq, float(tr3[r, THREE_WINDING_TRANSFORMER_COLS["j_q"]] * p_base))
            add("ACThreeWindingTransformer", tr3_names[r], "P_THIRD", weight_pq, float(tr3[r, THREE_WINDING_TRANSFORMER_COLS["k_p"]] * p_base))
            add("ACThreeWindingTransformer", tr3_names[r], "Q_THIRD", weight_pq, float(tr3[r, THREE_WINDING_TRANSFORMER_COLS["k_q"]] * p_base))
        if include_i:
            add("ACThreeWindingTransformer", tr3_names[r], "I_FROM", weight_i, float(tr3[r, THREE_WINDING_TRANSFORMER_COLS["i_c"]] * ibase_by_row[ri]))
            add("ACThreeWindingTransformer", tr3_names[r], "I_TO", weight_i, float(tr3[r, THREE_WINDING_TRANSFORMER_COLS["j_c"]] * ibase_by_row[rj]))
            add("ACThreeWindingTransformer", tr3_names[r], "I_THIRD", weight_i, float(tr3[r, THREE_WINDING_TRANSFORMER_COLS["k_c"]] * ibase_by_row[rk]))

    gen = res["gen"]
    gen_names = ppc["gen_name"]
    for r in range(gen.shape[0]):
        rn = bus_id_to_row[int(gen[r, GEN_COLS["node"]])]
        if include_pq:
            add("ACGenerator", gen_names[r], "P_GEN", weight_pq, float(gen[r, GEN_COLS["p"]] * p_base))
            add("ACGenerator", gen_names[r], "Q_GEN", weight_pq, float(gen[r, GEN_COLS["q"]] * p_base))
        if include_i:
            add("ACGenerator", gen_names[r], "I_GEN", weight_i, float(gen[r, GEN_COLS["current"]] * ibase_by_row[rn]))

    ld = res["load"]
    ld_names = ppc["load_name"]
    for r in range(ld.shape[0]):
        rn = bus_id_to_row[int(ld[r, LOAD_COLS["node"]])]
        if include_pq:
            add("ACLoad", ld_names[r], "P_LOAD", weight_pq, float(ld[r, LOAD_COLS["p"]] * p_base))
            add("ACLoad", ld_names[r], "Q_LOAD", weight_pq, float(ld[r, LOAD_COLS["q"]] * p_base))
        if include_i:
            add("ACLoad", ld_names[r], "I_LOAD", weight_i, float(ld[r, LOAD_COLS["current"]] * ibase_by_row[rn]))

    return rows


def _write_meas_file(path: Path, rows: list[str]) -> Path:
    text = "<Measurement>\n@ idx name dev_type dev_name meas_type weight valid value status\n" + "\n".join(rows) + "\n</Measurement>\n"
    path.write_text(text, encoding="utf-8")
    return path


def test_ac_5dev_current_truth_jacobian_and_flat_start(tmp_path: Path):
    """验证 5 类交流设备电流量测的潮流真值一致性、有限差分雅可比一致性及无噪平启动收敛精度。"""
    e_path = tmp_path / "ac_5dev.e"
    e_path.write_text(_build_5dev_ac_network_text(), encoding="utf-8")
    ppc, res_lf = _solve_ac_lf(e_path)
    m_path = _write_meas_file(tmp_path / "ac_5dev.meas", _build_ac_meas_rows_from_lf(ppc, res_lf))

    se = ACStateEstimator(str(e_path), str(m_path), parameters=SE_PARAMS, flat_start=True)
    se.prepare()
    tbl = se.active_measurement_table
    i_codes = (MEAS_TYPE_I_FROM, MEAS_TYPE_I_TO, MEAS_TYPE_I_THIRD, MEAS_TYPE_I_LOAD, MEAS_TYPE_I_GEN)
    i_rows = np.flatnonzero(np.isin(tbl.meas_type_code, i_codes))
    # br(2*2) + tr(1*2) + tr3(1*3) + gen(2) + load(3) = 14 条活跃交流电流量测
    assert int(i_rows.size) == 14
    assert np.all(tbl.value[i_rows] >= 0.0)

    obs = se.observability_analysis()
    assert obs.observable
    res = se.estimate()
    assert res.converged
    assert res.iterations <= 10
    assert float(np.max(np.abs(res.residual[i_rows]))) < 1e-6

    theta_se, v_se = se._unpack_state(res.x)
    v_lf = res_lf["bus"][:, BUS_COLS["voltage"]]
    a_lf_rad = res_lf["bus"][:, BUS_COLS["angle"]]
    theta_se_rel = theta_se - theta_se[0]
    a_lf_rel = a_lf_rad - a_lf_rad[0]
    assert float(np.max(np.abs(v_se - v_lf))) < 1e-6
    assert float(np.max(np.abs(theta_se_rel - a_lf_rel))) < 1e-6

    # 中心有限差分雅可比严格校验
    x_star = res.x.copy()
    H_ana = se.jacobian_sparse(x_star).toarray()
    eps = 1e-7
    H_num = np.zeros_like(H_ana)
    for j in range(se.n_state):
        xp = x_star.copy()
        xp[j] += eps
        xm = x_star.copy()
        xm[j] -= eps
        H_num[:, j] = (se.evaluate(xp) - se.evaluate(xm)) / (2.0 * eps)
    assert float(np.max(np.abs(H_ana[i_rows] - H_num[i_rows]))) < 1e-6


def test_ac_current_prefilter_rejects_negative_allows_zero(tmp_path: Path):
    """验证交流电流量测只取无符号有效值：任意负值 (< 0) 被预过滤拦截，0.0 合法放行。"""
    e_path = tmp_path / "ac_neg.e"
    e_path.write_text(_build_5dev_ac_network_text(), encoding="utf-8")
    ppc, res_lf = _solve_ac_lf(e_path)

    for bad_val in (-0.05, -1e-4, -1e-9):
        m_path = _write_meas_file(
            tmp_path / f"neg_{abs(bad_val)}.meas",
            _build_ac_meas_rows_from_lf(
                ppc,
                res_lf,
                overrides={
                    ("ACBranch", "br1", "I_FROM"): lambda _v, tv=bad_val: tv,
                    ("ACLoad", "ld1", "I_LOAD"): lambda _v, tv=bad_val: tv,
                },
            ),
        )
        se = ACStateEstimator(str(e_path), str(m_path), parameters=SE_PARAMS, flat_start=True)
        se.prepare()
        reasons = [str(r) for r in getattr(se, "_prefilter_reasons", ()) if r]
        assert reasons.count(REASON_CURRENT_OUT_OF_RANGE) == 2

    # 0.0 kA 合法放行
    m_zero = _write_meas_file(
        tmp_path / "zero_i.meas",
        _build_ac_meas_rows_from_lf(
            ppc,
            res_lf,
            overrides={("ACLoad", "ld3", "I_LOAD"): lambda _v: 0.0},
        ),
    )
    se_z = ACStateEstimator(str(e_path), str(m_zero), parameters=SE_PARAMS, flat_start=True)
    se_z.prepare()
    reasons_z = [str(r) for r in getattr(se_z, "_prefilter_reasons", ()) if r]
    assert REASON_CURRENT_OUT_OF_RANGE not in reasons_z


def test_ac_current_cone_tip_curvature_convergence(tmp_path: Path):
    """验证 5 类交流设备在轻载/高权负残差锥尖矛盾下，低电流平滑与精确二阶曲率修正可稳定快速收敛。"""
    e_norm = tmp_path / "ac_norm.e"
    e_norm.write_text(_build_5dev_ac_network_text(), encoding="utf-8")
    ppc_n, res_n = _solve_ac_lf(e_norm)

    e_light = tmp_path / "ac_light.e"
    e_light.write_text(_build_5dev_ac_network_text(light_load=True, zero_shunt_b=True), encoding="utf-8")
    ppc_l, res_l = _solve_ac_lf(e_light)

    # 1. 轻载 5 类综合高权负残差矛盾
    m1 = _write_meas_file(
        tmp_path / "cone1.meas",
        _build_ac_meas_rows_from_lf(
            ppc_l,
            res_l,
            overrides={
                ("ACBranch", "br1", "I_FROM"): lambda _v: 0.0001,
                ("ACTransformer", "tr1", "I_FROM"): lambda _v: 0.0001,
                ("ACThreeWindingTransformer", "tr3", "I_THIRD"): lambda _v: 0.0001,
                ("ACLoad", "ld1", "I_LOAD"): lambda _v: 0.00001,
                ("ACGenerator", "g2", "I_GEN"): lambda _v: 0.00001,
            },
            weight_v=10.0,
            weight_pq=10.0,
            weight_i=5000.0,
        ),
    )
    se1 = ACStateEstimator(str(e_light), str(m1), parameters=SE_PARAMS, flat_start=True)
    r1 = se1.estimate()
    assert r1.converged
    assert r1.iterations < 50

    # 2. 正常负载 + 高权极小 ACLoad / ACGenerator 电流矛盾（此前 100 次不收敛）
    m2 = _write_meas_file(
        tmp_path / "cone2.meas",
        _build_ac_meas_rows_from_lf(
            ppc_n,
            res_n,
            overrides={
                ("ACLoad", "ld1", "I_LOAD"): lambda _v: 0.0002,
                ("ACGenerator", "g2", "I_GEN"): lambda _v: 0.0002,
            },
            weight_v=50.0,
            weight_pq=5.0,
            weight_i=5000.0,
        ),
    )
    se2 = ACStateEstimator(str(e_norm), str(m2), parameters=SE_PARAMS, flat_start=True)
    r2 = se2.estimate()
    assert r2.converged
    assert r2.iterations < 50

    # 3. 正常负载 + 高权极小 ACBranch / ACTransformer / ACThreeWindingTransformer 电流矛盾（此前 74 次）
    m3 = _write_meas_file(
        tmp_path / "cone3.meas",
        _build_ac_meas_rows_from_lf(
            ppc_n,
            res_n,
            overrides={
                ("ACBranch", "br1", "I_FROM"): lambda _v: 0.0002,
                ("ACTransformer", "tr1", "I_FROM"): lambda _v: 0.0002,
                ("ACThreeWindingTransformer", "tr3", "I_FROM"): lambda _v: 0.0002,
            },
            weight_v=50.0,
            weight_pq=5.0,
            weight_i=5000.0,
        ),
    )
    se3 = ACStateEstimator(str(e_norm), str(m3), parameters=SE_PARAMS, flat_start=True)
    r3 = se3.estimate()
    assert r3.converged
    assert r3.iterations < 50


def test_ac_current_bad_data_rejection_and_zero_b_observability(tmp_path: Path):
    """验证零电纳纯 V+I 平启动可观测性防护与电流量测坏数据精准辨识剔除。"""
    e_path = tmp_path / "ac_zb.e"
    e_path.write_text(_build_5dev_ac_network_text(zero_shunt_b=True), encoding="utf-8")
    ppc, res_lf = _solve_ac_lf(e_path)

    # 1. 仅 V + 5 类 I 平启动：验证可观测性分析与求解均通过
    m_vi = _write_meas_file(
        tmp_path / "vi_only.meas",
        _build_ac_meas_rows_from_lf(ppc, res_lf, include_pq=False, include_v=True, include_i=True),
    )
    se_vi = ACStateEstimator(str(e_path), str(m_vi), parameters=SE_PARAMS, flat_start=True)
    se_vi.prepare()
    obs_vi = se_vi.observability_analysis()
    assert obs_vi.observable
    res_vi = se_vi.estimate()
    assert res_vi.converged

    # 2. 在全量测中给 ACThreeWindingTransformer.I_THIRD 与 ACLoad.I_LOAD 注入明显正粗差，验证 BDR 精准识别剔除
    m_bdr = _write_meas_file(
        tmp_path / "bdr_i.meas",
        _build_ac_meas_rows_from_lf(
            ppc,
            res_lf,
            overrides={
                ("ACThreeWindingTransformer", "tr3", "I_THIRD"): lambda v: v + 1.5,
                ("ACLoad", "ld1", "I_LOAD"): lambda v: v + 1.0,
            },
        ),
    )
    se_bdr = ACStateEstimator(str(e_path), str(m_bdr), parameters=SE_PARAMS, flat_start=True)
    res_bdr, removed_items = se_bdr.estimate_with_bad_data_removal()
    assert res_bdr.converged
    removed_pairs = {
        (str(item.measurement.device_name), str(item.measurement.meas_type))
        for item in removed_items
    }
    assert ("tr3", "I_THIRD") in removed_pairs
    assert ("ld1", "I_LOAD") in removed_pairs
    assert float(res_bdr.residual_inf) < 1e-4


def test_hybrid_se_enables_5dev_ac_current_measurements(tmp_path: Path):
    """验证交直流 HybridStateEstimator 完整启用 5 类交流设备电流量测且无噪平启动收敛一致。"""
    ac_body = _build_5dev_ac_network_text()
    hybrid_text = ac_body + """
<DCNode>
@ idx name vbase voltage isl run_stat
# 101 dn1 10.0 10.0 1 1
# 102 dn2 10.0 10.0 1 1
</DCNode>

<DCBranch>
@ idx name i_node j_node r run_stat
# 1 dbr1 101 102 0.02 1
</DCBranch>

<DCGenerator>
@ idx name node control_type p_set v_set i_set run_stat
# 1 dg1 101 V 0.0 10.1 0.0 1
</DCGenerator>

<DCLoad>
@ idx name node pbase pv0 pv1 pv2 run_stat
# 1 dld1 102 5.0 1.0 0.0 0.0 1
</DCLoad>

<DCACConverter>
@ idx name ac_node dc_node r1 r2 ac_control_type dc_control_type p_ac_set p_dc_set q_ac_set v_ac_set v_dc_set run_stat
# 1 conv1 5 101 0.005 0.005 PQ NONE 5.0 0.0 1.0 0.0 0.0 1
</DCACConverter>
"""
    e_path = tmp_path / "hyb_5dev.e"
    e_path.write_text(hybrid_text, encoding="utf-8")
    hnet, _hppc = build_hybrid_ppc_from_e_file(str(e_path))
    hlf = HybridPowerFlowCalc(hnet, parameters=LF_PARAMS, keep_node_objects=False, verbose=False)
    hlf.prepare()
    assert hlf.run(result_mode="array") == 0

    ac_ppc = hlf.ac_calc.ppc
    ac_res = hlf.ac_calc.result if isinstance(getattr(hlf.ac_calc, "result", None), dict) and hlf.ac_calc.result else ac_ppc
    dc_ppc = hlf.dc_calc.ppc
    dc_res = hlf.dc_calc.result if isinstance(getattr(hlf.dc_calc, "result", None), dict) and hlf.dc_calc.result else dc_ppc

    rows = _build_ac_meas_rows_from_lf(ac_ppc, ac_res, start_id=1)
    mid = len(rows) + 1
    p_base = float(ac_ppc["base"]["p_base"])
    dc_bus = dc_res["bus"]
    for r in range(dc_bus.shape[0]):
        vbase = abs(float(dc_bus[r, 1]))
        v_kv = float(dc_bus[r, 2]) * vbase
        rows.append(f"# {mid} m{mid} DCNode {dc_ppc['bus_name'][r]} V 100.0 1 {v_kv:.12g} 0")
        mid += 1
    dc_br = dc_res["branch"]
    for r in range(dc_br.shape[0]):
        rows.append(f"# {mid} m{mid} DCBranch {dc_ppc['branch_name'][r]} P_FROM 100.0 1 {float(dc_br[r, DC_BRANCH_COLS['i_p']]) * p_base:.12g} 0")
        mid += 1
        rows.append(f"# {mid} m{mid} DCBranch {dc_ppc['branch_name'][r]} P_TO 100.0 1 {float(dc_br[r, DC_BRANCH_COLS['j_p']]) * p_base:.12g} 0")
        mid += 1
    m_path = _write_meas_file(tmp_path / "hyb_5dev.meas", rows)

    hse = HybridStateEstimator(str(e_path), str(m_path), parameters=SE_PARAMS, flat_start=True)
    hse.prepare()
    tbl = hse.active_measurements.table
    i_codes = (MEAS_TYPE_I_FROM, MEAS_TYPE_I_TO, MEAS_TYPE_I_THIRD, MEAS_TYPE_I_LOAD, MEAS_TYPE_I_GEN)
    i_rows = np.flatnonzero(np.isin(tbl.meas_type_code, i_codes))
    assert int(i_rows.size) == 14
    res = hse.estimate()
    assert res.converged
    assert res.iterations <= 15
    assert float(np.max(np.abs(res.residual[i_rows]))) < 1e-5
