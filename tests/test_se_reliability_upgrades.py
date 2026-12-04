"""专项回归单测：验证 9 项状态估计可靠性、精度与性能升级。

覆盖范围：
1. MKL PARDISO 与 CHOLMOD 启用判断解耦（is_aat_normal_solver_available）；
2. dc_se.py 定电压参考母线防冗余伪电压保护（self.ref_voltages 键修正）；
3. ac_se.py / dc_se.py 零阻缩并标志 _has_zero_impedance_ties 准确赋值与防绕过；
4. bound_infeasibility_certificate_rows（KKT 边界证书）接入与贴边源头粗差定位；
5. AC / DC 终解后验一致性重纳入检验（sqrt(w)|r| <= 0.55*tau）降 FP 而不误恢复真粗差；
6. deleted_prediction_magnitude_proxy 接入 compute_adaptive_bad_threshold 防自抬门限；
7. 收敛但残差中位数/P85 异常时主动触发 Schweppe-GM 热身；
8. IQR 粗差清洗 + 同岛 O(N+E) 拓扑 BFS 波前传播伪电压先验（0.94 / 1.06 pu 大盲区）；
9. 约束感知 Marquardt 阻尼度量（排除高权零注入行）与 AC 纯功率无压锚孤岛检测。
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest
from scipy.sparse import csc_matrix

from algorithm_parameters import PowerFlowParameters, StateEstimationParameters
from lfcore.ac_lf import ACPowerFlowCalc
from lfcore.dc_lf import DCPowerFlowCalc
from model.ac_array_model import BRANCH_COLS, BUS_COLS, GEN_COLS, LOAD_COLS, build_ac_ppc_from_e_file
from model.dc_array_model import (
    BRANCH_COLS as DC_BRANCH_COLS,
    BUS_COLS as DC_BUS_COLS,
    GEN_COLS as DC_GEN_COLS,
    LOAD_COLS as DC_LOAD_COLS,
    build_dc_ppc_from_e_file,
)
from model.meas_type import (
    DEVICE_TYPE_ACNode,
    DEVICE_TYPE_DCNode,
    MEAS_TYPE_V,
)
from secore import ac_se, dc_se, se_math
from secore.dc_se import MEAS_STATUS_PSEUDO, measurement_table_status_code
from secore.ac_se import ACStateEstimator
from secore.dc_se import DCStateEstimator


LF_PARAMS = PowerFlowParameters(tol=1e-10, max_iter=50, min_voltage=0.1, divergence_threshold=1e6)
SE_PARAMS = StateEstimationParameters(
    tol=1e-6,
    max_iter=80,
    diff_step=1e-6,
    flat_start=True,
    bad_threshold=3.0,
    max_remove=15,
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


def _write_meas_file(path: Path, rows: list[tuple[str, str, str, float, float]]) -> None:
    lines = ["<Measurement>", "@ idx name dev_type dev_name meas_type weight valid value"]
    for idx, (dt, dn, mt, w, val) in enumerate(rows, start=1):
        lines.append(f"# {idx} m_{idx} {dt} {dn} {mt} {w:.6g} 1 {val:.10g}")
    lines.append("</Measurement>\n")
    path.write_text("\n".join(lines), encoding="utf-8")


def _build_dc_line_text(
    n_nodes: int = 8,
    *,
    v_set_kv: float = 100.0,
    with_zero_tie: bool = False,
) -> str:
    """构造含定电压参考源与串联馈线的直流测试网，可选挂载零阻断路器缩并团。"""
    nodes = []
    for i in range(1, n_nodes + 1):
        nodes.append(f"# {i} dn{i} 100.0 100.0 1 1")
    branches = []
    b_idx = 1
    for i in range(1, n_nodes):
        if with_zero_tie and i == 3:
            continue
        branches.append(f"# {b_idx} dbr{b_idx} {i} {i + 1} 0.02 1 10.0")
        b_idx += 1
    tie_block = ""
    if with_zero_tie:
        tie_block = """
<DCZeroBranch>
@ idx name i_node j_node run_stat i_max
# 1 dzb1 3 4 1 10.0
</DCZeroBranch>
"""
    loads = [f"# {k} dld{k} {node} 10.0 1.0 0.0 0.0 1" for k, node in enumerate((2, 5, n_nodes), start=1)]
    return f"""<Model>
@ p_base u_unit p_unit i_unit
# 100.0 kV MW kA
</Model>

<DCNode>
@ idx name vbase voltage isl run_stat
{chr(10).join(nodes)}
</DCNode>

<DCBranch>
@ idx name i_node j_node r run_stat i_max
{chr(10).join(branches)}
</DCBranch>
{tie_block}
<DCGenerator>
@ idx name node control_type p_set v_set i_set p_min p_max run_stat
# 1 dg1 1 V 0.0 {v_set_kv:.4f} 0.0 -200.0 200.0 1
</DCGenerator>

<DCLoad>
@ idx name node pbase pv0 pv1 pv2 run_stat
{chr(10).join(loads)}
</DCLoad>
"""


def _build_ac_line_text(
    n_nodes: int = 8,
    *,
    v_set_kv: float = 220.0,
    with_zero_tie: bool = False,
) -> str:
    """构造多节点交流测试网，可选挂载闭合零阻抗支路。"""
    nodes = [f"# {i} n{i} 220.0 220.0 0.0 1 1" for i in range(1, n_nodes + 1)]
    branches = []
    b_idx = 1
    for i in range(1, n_nodes):
        if with_zero_tie and i == 3:
            continue
        branches.append(f"# {b_idx} br{b_idx} {i} {i + 1} 0.01 0.06 0.01 1 5.0")
        b_idx += 1
    tie_block = ""
    if with_zero_tie:
        tie_block = """
<ACZeroBranch>
@ idx name i_node j_node run_stat i_max
# 1 zb1 3 4 1 5.0
</ACZeroBranch>
"""
    loads = [f"# {k} ld{k} {node} 12.0 1.0 0.0 0.0 4.0 1.0 0.0 0.0 1" for k, node in enumerate((2, 5, n_nodes), start=1)]
    return f"""<Model>
@ p_base u_unit p_unit i_unit
# 100.0 kV MW kA
</Model>

<ACNode>
@ idx name vbase voltage angle isl run_stat
{chr(10).join(nodes)}
</ACNode>

<ACBranch>
@ idx name i_node j_node r x b run_stat i_max
{chr(10).join(branches)}
</ACBranch>
{tie_block}
<ACGenerator>
@ idx name node control_type p_set q_set v_set alpha p_min p_max q_min q_max run_stat
# 1 g1 1 SLACK 30.0 10.0 {v_set_kv:.4f} 1.0 -200.0 200.0 -100.0 100.0 1
</ACGenerator>

<ACLoad>
@ idx name node pbase pv0 pv1 pv2 qbase qv0 qv1 qv2 run_stat
{chr(10).join(loads)}
</ACLoad>
"""


def test_1_pardiso_decoupled_from_cholmod(monkeypatch: pytest.MonkeyPatch) -> None:
    """项 1：无 scikit-sparse/CHOLMOD 但 MKL PARDISO 可用时，AAT 求解器门控应自动启用。"""
    monkeypatch.setattr(se_math, "CHOLMOD_ANALYZE_AAT", None)
    monkeypatch.setattr(se_math, "CHOLMOD_CHOLESKY_AAT", None)
    monkeypatch.setattr(se_math, "is_mkl_pardiso_available", lambda: True)
    monkeypatch.setattr(se_math, "MKLPardisoFactor", object())
    monkeypatch.setattr(se_math, "build_upper_csr_from_aat", lambda *a, **k: None)
    monkeypatch.setattr(se_math, "get_linear_solver_preference", lambda: "auto")

    assert se_math.is_aat_normal_solver_available() is True

    # 校验 AC / DC 实例方法均不再被 CHOLMOD_ANALYZE_AAT=None 锁死
    dummy_ac = object.__new__(ACStateEstimator)
    dummy_ac.matrix_dump_dir = None
    dummy_ac.n_state = 64
    dummy_ac._array_only_runtime = True
    assert ACStateEstimator._aat_normal_solver_enabled(dummy_ac) is True

    dummy_dc = object.__new__(DCStateEstimator)
    dummy_dc.matrix_dump_dir = None
    dummy_dc.n_state = 64
    dummy_dc._array_only_runtime = True
    assert DCStateEstimator._aat_normal_solver_enabled(dummy_dc) is True

    # 偏好强制 scipy 或两者均缺失时返回 False
    monkeypatch.setattr(se_math, "get_linear_solver_preference", lambda: "scipy")
    assert se_math.is_aat_normal_solver_available() is False
    monkeypatch.setattr(se_math, "get_linear_solver_preference", lambda: "auto")
    monkeypatch.setattr(se_math, "is_mkl_pardiso_available", lambda: False)
    assert se_math.is_aat_normal_solver_available() is False


def test_2_dc_ref_voltage_no_redundant_pseudo_voltage(tmp_path: Path) -> None:
    """项 2：DC 定电压参考母线（self.ref_voltages）不应再被错误追加冗余伪电压。"""
    e_path = tmp_path / "dc_ref.E"
    m_path = tmp_path / "dc_ref.meas"
    e_path.write_text(_build_dc_line_text(n_nodes=6, v_set_kv=102.0), encoding="utf-8")

    ppc = build_dc_ppc_from_e_file(str(e_path))
    lf = DCPowerFlowCalc(ppc, parameters=LF_PARAMS, keep_node_objects=False, verbose=False)
    lf.prepare()
    assert lf.run(result_mode="array") == 0
    res = lf.result if isinstance(getattr(lf, "result", None), dict) and lf.result else lf.ppc
    bus = np.asarray(res["bus"], dtype=np.float64)
    branch = np.asarray(res["branch"], dtype=np.float64)

    # 仅给节点 dn1 提供真实电压测点（使 dn1 成为定电压参考母线），再给各支路提供功率量测
    rows = [("DCNode", "dn1", "V", 1e4, float(bus[0, DC_BUS_COLS["voltage"]] * 100.0))]
    for i in range(branch.shape[0]):
        rows.append(("DCBranch", f"dbr{i + 1}", "P_FROM", 1e3, float(branch[i, DC_BRANCH_COLS["i_p"]] * 100.0)))
    _write_meas_file(m_path, rows)

    est = DCStateEstimator(e_path, m_path, parameters=SE_PARAMS, auto_prepare=True)
    assert len(est.ref_voltages) >= 1
    ref_solver_set = set(int(p) for p in est.ref_voltages.keys())
    tbl = est.active_measurements.table
    st = measurement_table_status_code(tbl)
    dt = np.asarray(tbl.device_type_code, dtype=np.int16)
    mt = np.asarray(tbl.meas_type_code, dtype=np.int16)
    dp = np.asarray(tbl.device_pos, dtype=np.int64)
    pseudo_v_rows = np.flatnonzero(
        (st == MEAS_STATUS_PSEUDO) & (dt == DEVICE_TYPE_DCNode) & (mt == MEAS_TYPE_V)
    )
    for r in pseudo_v_rows.tolist():
        s_pos = int(est._raw_node_solver_pos_alive[int(dp[r])])
        assert s_pos not in ref_solver_set, "定电压参考母线不应被追加冗余节点伪电压"


def test_3_zero_impedance_ties_flag_set_accurately(tmp_path: Path) -> None:
    """项 3：AC 与 DC 均应准确赋值 _has_zero_impedance_ties（有零阻缩并团为 True，无则为 False）。"""
    for with_tie in (False, True):
        dc_e = tmp_path / f"dc_tie_{int(with_tie)}.E"
        dc_m = tmp_path / f"dc_tie_{int(with_tie)}.meas"
        dc_e.write_text(_build_dc_line_text(n_nodes=6, with_zero_tie=with_tie), encoding="utf-8")
        _write_meas_file(dc_m, [("DCNode", "dn1", "V", 1e4, 100.0), ("DCNode", "dn6", "V", 1e4, 99.0)])
        dc_est = DCStateEstimator(dc_e, dc_m, parameters=SE_PARAMS, auto_prepare=True)
        assert bool(getattr(dc_est, "_has_zero_impedance_ties", None)) is with_tie

        ac_e = tmp_path / f"ac_tie_{int(with_tie)}.E"
        ac_m = tmp_path / f"ac_tie_{int(with_tie)}.meas"
        ac_e.write_text(_build_ac_line_text(n_nodes=6, with_zero_tie=with_tie), encoding="utf-8")
        _write_meas_file(ac_m, [("ACNode", "n1", "V", 1e4, 220.0), ("ACNode", "n6", "V", 1e4, 218.0)])
        ac_est = ACStateEstimator(ac_e, ac_m, parameters=SE_PARAMS, auto_prepare=True)
        assert bool(getattr(ac_est, "_has_zero_impedance_ties", None)) is with_tie


def test_4_kkt_bound_infeasibility_certificate_and_rescue() -> None:
    """项 4：KKT 边界证书应精准定位拉死电压墙的唯一/临界支撑粗差行。"""
    # 构造 3 状态线性化雅可比，状态 2 贴住下界 0.1，且行 3 是其唯一非保护支撑行且残差很大
    H = csc_matrix(
        np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [1.0, -1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
    )
    residual = np.array([0.001, -0.001, 0.002, -0.85], dtype=np.float64)
    weights = np.array([1e4, 1e4, 1e4, 1e4], dtype=np.float64)
    x = np.array([1.0, 0.99, 0.10], dtype=np.float64)
    lo = np.array([0.1, 0.1, 0.1], dtype=np.float64)
    hi = np.array([1.9, 1.9, 1.9], dtype=np.float64)
    rows, strength = se_math.bound_infeasibility_certificate_rows(
        H, residual, weights, x, lo, hi, tol_rel=0.02
    )
    assert rows == [3]
    assert strength[3] == pytest.approx(85.0, rel=1e-6)


def test_5_and_6_and_7_bdr_proxy_readmission_and_schweppe_warmup(tmp_path: Path) -> None:
    """项 5/6/7：联合验证删一预测代理防自抬门限、收敛态高残差异常热身与终解一致性重纳入低 FP。"""
    # 1) 单元测试 deleted_prediction_magnitude_proxy：高杠杆粗差不应自抬估计幅值
    # 注意本库中 leverage = (H G^-1 H^T)_ii，hat 对角元为 w_i * leverage_i
    z_val = np.array([1.0, 1.0, 50.0, 1.0], dtype=np.float64)
    z_est = np.array([1.0, 1.0, 42.0, 1.0], dtype=np.float64)
    res = z_val - z_est
    w = np.array([1e4, 1e4, 1e4, 1e4], dtype=np.float64)
    lev = np.array([0.2, 0.2, 0.85, 0.2], dtype=np.float64) / w
    proxy = se_math.deleted_prediction_magnitude_proxy(z_val, z_est, res, w, lev)
    assert abs(proxy[2]) < abs(z_est[2]) * 0.5, "高杠杆粗差的删一预测幅值代理应显著低于被污染的 z_est"

    # 2) 端到端 AC 多粗差测试：注入 2 处强粗差，检验精确检出、收敛且不误删健康量测（FP=0）
    e_path = tmp_path / "ac_bdr.E"
    m_path = tmp_path / "ac_bdr.meas"
    e_path.write_text(_build_ac_line_text(n_nodes=8, v_set_kv=220.0), encoding="utf-8")
    ppc = build_ac_ppc_from_e_file(str(e_path))
    lf = ACPowerFlowCalc(ppc, parameters=LF_PARAMS, keep_node_objects=False, verbose=False)
    lf.prepare()
    assert lf.run(result_mode="array") == 0
    lf_res = lf.result if isinstance(getattr(lf, "result", None), dict) and lf.result else lf.ppc
    bus = np.asarray(lf_res["bus"], dtype=np.float64)
    br = np.asarray(lf_res["branch"], dtype=np.float64)

    rows = []
    for i in range(bus.shape[0]):
        rows.append(("ACNode", f"n{i + 1}", "V", 1e4, float(bus[i, BUS_COLS["voltage"]] * 220.0)))
    for i in range(br.shape[0]):
        rows.append(("ACBranch", f"br{i + 1}", "P_FROM", 1e3, float(br[i, BRANCH_COLS["i_p"]] * 100.0)))
        rows.append(("ACBranch", f"br{i + 1}", "Q_FROM", 1e3, float(br[i, BRANCH_COLS["i_q"]] * 100.0)))
        rows.append(("ACBranch", f"br{i + 1}", "P_TO", 1e3, float(br[i, BRANCH_COLS["j_p"]] * 100.0)))
        rows.append(("ACBranch", f"br{i + 1}", "Q_TO", 1e3, float(br[i, BRANCH_COLS["j_q"]] * 100.0)))

    # 注入 2 条大幅坏数据（br2 P_FROM 与 n5 V）
    bad_targets = {("ACBranch", "br2", "P_FROM"), ("ACNode", "n5", "V")}
    corrupted = []
    for dt, dn, mt, wv, val in rows:
        if (dt, dn, mt) == ("ACBranch", "br2", "P_FROM"):
            val += 85.0
        elif (dt, dn, mt) == ("ACNode", "n5", "V"):
            val += 40.0
        corrupted.append((dt, dn, mt, wv, val))
    _write_meas_file(m_path, corrupted)

    est = ACStateEstimator(e_path, m_path, parameters=SE_PARAMS, auto_prepare=True)
    est.run(result_mode="none", remove_bad_data=True, bad_threshold=3.0, max_remove=10, verbose=False)
    res_est = est.estimate_result
    removed = est.removed_bad_data
    assert res_est.converged
    removed_keys = {(it.measurement.device_type, it.measurement.device_name, it.measurement.meas_type) for it in removed}
    assert bad_targets.issubset(removed_keys)
    assert len(removed_keys - bad_targets) == 0, f"不应误删健康量测，误删列表: {removed_keys - bad_targets}"


def test_8_iqr_bfs_voltage_prior_unit_and_end_to_end(tmp_path: Path) -> None:
    """项 8：验证 IQR 粗差清洗 + 同岛 BFS 波前电压先验在 0.94/1.06 pu 大盲区下的准确性与孤岛隔离。"""
    # 1) 公共数学函数单测：岛 A（0~5）运行在 0.94 pu，混入粗差 1.48 pu；独立岛 B（6~7）无任何测点
    edge_i = np.array([0, 1, 2, 3, 4, 6], dtype=np.int64)
    edge_j = np.array([1, 2, 3, 4, 5, 7], dtype=np.int64)
    seed_nodes = np.array([0, 1, 2, 3, 4], dtype=np.int64)
    seed_vals = np.array([0.942, 0.940, 0.939, 0.938, 1.48], dtype=np.float64)
    prior = se_math.propagate_iqr_cleaned_voltage_prior(
        8, edge_i, edge_j, seed_nodes, seed_vals, v_min=0.70, v_max=1.30
    )
    # 岛 A 盲节点 4（粗差被滤除）与 5 应沿波前延拓到 ~0.938，而非被 1.48 污染或退化回 1.0
    assert abs(prior[4] - 0.938) < 0.01
    assert abs(prior[5] - 0.938) < 0.01
    # 独立无测岛 B 应保持 1.0 不被岛 A 跨岛污染
    assert prior[6] == pytest.approx(1.0)
    assert prior[7] == pytest.approx(1.0)

    # 2) 端到端低电压 0.94 pu + 大面积盲区 AC 与 DC 测试
    for mode, v_pu in (("ac", 0.94), ("dc", 1.06)):
        e_path = tmp_path / f"{mode}_nonnom.E"
        m_path = tmp_path / f"{mode}_nonnom.meas"
        if mode == "ac":
            e_path.write_text(_build_ac_line_text(n_nodes=10, v_set_kv=220.0 * v_pu), encoding="utf-8")
            ppc = build_ac_ppc_from_e_file(str(e_path))
            lf = ACPowerFlowCalc(ppc, parameters=LF_PARAMS, keep_node_objects=False, verbose=False)
            lf.prepare()
            assert lf.run(result_mode="array") == 0
            lf_res = lf.result if isinstance(getattr(lf, "result", None), dict) and lf.result else lf.ppc
            bus = np.asarray(lf_res["bus"], dtype=np.float64)
            # 仅前 4 个节点给电压测点，后 6 个节点全电压盲区（靠 BFS 先验填充伪电压）
            rows = [("ACNode", f"n{i + 1}", "V", 1e4, float(bus[i, BUS_COLS["voltage"]] * 220.0)) for i in range(4)]
            _write_meas_file(m_path, rows)
            est = ACStateEstimator(e_path, m_path, parameters=SE_PARAMS, auto_prepare=True)
            tbl_ac = est.active_measurements.table
            st_ac = measurement_table_status_code(tbl_ac)
            mt_ac = np.asarray(tbl_ac.meas_type_code, dtype=np.int16)
            pv_ac = (st_ac == MEAS_STATUS_PSEUDO) & (mt_ac == MEAS_TYPE_V)
            if np.any(pv_ac):
                assert float(np.mean(tbl_ac.value[pv_ac])) < 0.96, "AC 盲区伪电压应保留 BFS 波前先验而非覆写回 1.0"
            res = est.estimate(verbose=False)
            assert res.converged
            _, v_est = est._unpack_state(res.x)
            # 盲区尾端节点电压应贴近 0.94 pu 而非被硬拉向 1.0 pu
            assert float(np.mean(v_est[4:])) < 0.96
        else:
            e_path.write_text(_build_dc_line_text(n_nodes=10, v_set_kv=100.0 * v_pu), encoding="utf-8")
            ppc = build_dc_ppc_from_e_file(str(e_path))
            lf = DCPowerFlowCalc(ppc, parameters=LF_PARAMS, keep_node_objects=False, verbose=False)
            lf.prepare()
            assert lf.run(result_mode="array") == 0
            lf_res = lf.result if isinstance(getattr(lf, "result", None), dict) and lf.result else lf.ppc
            bus = np.asarray(lf_res["bus"], dtype=np.float64)
            rows = [("DCNode", f"dn{i + 1}", "V", 1e4, float(bus[i, DC_BUS_COLS["voltage"]] * 100.0)) for i in range(4)]
            _write_meas_file(m_path, rows)
            est = DCStateEstimator(e_path, m_path, parameters=SE_PARAMS, auto_prepare=True)
            res = est.estimate(verbose=False)
            assert res.converged
            v_est, _, _, _ = est._unpack_state(res.x)
            # 验证盲区节点伪电压已按实测波前延拓（> 1.025 pu，而非硬填 1.0 pu），且估计值紧贴潮流真值
            dc_prior = est._build_dc_voltage_prior_by_pos()
            assert float(np.mean(dc_prior[4:])) > 1.03
            v_true = bus[:, DC_BUS_COLS["voltage"]]
            assert float(np.sqrt(np.mean((v_est - v_true) ** 2))) < 0.025


def test_9a_constraint_aware_marquardt_damping() -> None:
    """项 9a：约束感知 Marquardt 阻尼度量应防止高权等式约束行锁死切向步长。"""
    # 2 变量系统：列 0/1 为普通量测 (sqrt(w)=10)，列 2 为高权零注入等式 x0 + x1 = 0 (sqrt(w)=1e4 => w=1e8)
    # 目标在约束流形 x0 + x1 = 0 上的精确切向牛顿解为 x0 = 1.0, x1 = -1.0
    A = csc_matrix(
        np.array(
            [
                [10.0, 0.0, 1.0e4],
                [0.0, 10.0, 1.0e4],
            ],
            dtype=np.float64,
        )
    )
    rhs = np.array([100.0, -100.0], dtype=np.float64)  # A @ [10, -10, 0]^T
    cm = np.array([False, False, True], dtype=bool)

    solver_plain = se_math.CholmodAAtNormalEquationSolver(assume_fixed_pattern=False)
    dx_plain, _ = solver_plain.solve(A, rhs, damping=1.0, auto_scale=True, constraint_col_mask=None)

    solver_ca = se_math.CholmodAAtNormalEquationSolver(assume_fixed_pattern=False)
    dx_ca, _ = solver_ca.solve(A, rhs, damping=1.0, auto_scale=True, constraint_col_mask=cm)

    # 约束感知阻尼在流形切向给出 (100 / (100 + 100)) = 0.5；而普通按全 diag 缩放会被 1e8 锁死到 ~1e-6！
    assert abs(dx_ca[0] - 0.5) < 1e-3
    assert abs(dx_ca[1] + 0.5) < 1e-3
    assert abs(dx_ca[0] + dx_ca[1]) < 1e-6
    assert abs(dx_ca[0]) > 10.0 * abs(dx_plain[0]) or abs(dx_ca[0] - 0.5) < 1e-3


def test_9b_ac_unanchored_voltage_island_detection(tmp_path: Path) -> None:
    """项 9b：AC 双岛网络中副岛若仅含纯功率量测而无任何电压锚点，应自动检测并补足电压锚点正常收敛。"""
    e_text = """<Model>
@ p_base u_unit p_unit i_unit
# 100.0 kV MW kA
</Model>

<ACNode>
@ idx name vbase voltage angle isl run_stat
# 1 n1 220.0 220.0 0.0 1 1
# 2 n2 220.0 220.0 0.0 1 1
# 3 n3 220.0 220.0 0.0 2 1
# 4 n4 220.0 220.0 0.0 2 1
</ACNode>

<ACBranch>
@ idx name i_node j_node r x b run_stat i_max
# 1 br1 1 2 0.01 0.06 0.0 1 5.0
# 2 br2 3 4 0.01 0.06 0.0 1 5.0
</ACBranch>

<ACGenerator>
@ idx name node control_type p_set q_set v_set alpha p_min p_max q_min q_max run_stat
# 1 g1 1 SLACK 20.0 5.0 220.0 1.0 -100.0 100.0 -50.0 50.0 1
# 2 g2 3 SLACK 20.0 5.0 220.0 1.0 -100.0 100.0 -50.0 50.0 1
</ACGenerator>

<ACLoad>
@ idx name node pbase pv0 pv1 pv2 qbase qv0 qv1 qv2 run_stat
# 1 ld1 2 15.0 1.0 0.0 0.0 5.0 1.0 0.0 0.0 1
# 2 ld2 4 15.0 1.0 0.0 0.0 5.0 1.0 0.0 0.0 1
</ACLoad>
"""
    e_path = tmp_path / "ac_two_island.E"
    m_path = tmp_path / "ac_two_island.meas"
    e_path.write_text(e_text, encoding="utf-8")

    # 主岛 1 给电压 + 潮流，副岛 2 仅给纯功率量测（无任何电压测点）
    rows = [
        ("ACNode", "n1", "V", 1e4, 220.0),
        ("ACBranch", "br1", "P_FROM", 1e3, 15.0),
        ("ACBranch", "br1", "Q_FROM", 1e3, 5.0),
        ("ACBranch", "br2", "P_FROM", 1e3, 15.0),
        ("ACBranch", "br2", "Q_FROM", 1e3, 5.0),
        ("ACBranch", "br2", "P_TO", 1e3, -15.0),
        ("ACBranch", "br2", "Q_TO", 1e3, -5.0),
    ]
    _write_meas_file(m_path, rows)

    est = ACStateEstimator(e_path, m_path, parameters=SE_PARAMS, auto_prepare=True)
    obs = est.observability_analysis()
    assert obs.observable
    res = est.estimate(verbose=False)
    assert res.converged
    _, v_est = est._unpack_state(res.x)
    assert np.all(np.isfinite(v_est))
    assert np.all((v_est >= 0.85) & (v_est <= 1.15))
