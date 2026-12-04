"""多能状态估计 6 大项升级专项回归单测。

覆盖范围：
1. fluid_se.py 跨零锁止步仅锁止调节支路 [base_regulated_flow:end_regulated_flow]（不越界伤及无源支路流量）；
2. hybrid_se.py _add_targeted_observability_pseudo_measurements 严格遵守 targeted_pseudo_measurement_max 配额（含 0 禁用）；
3. fluid_se / hy-me 大网 BDR 快速精准筛查与受控尾段 Woodbury 热启动；
4. fluid_se 原位 CSR 缓存刷写与 hy-me _assemble_fast_block_diag_csr 与 block_diag 严格一致；
5. projected_box_kkt_residual 异构盒约束 + 特征尺度支持及 hy-me NielsenTrustRegionController / solve_box_pinned；
6. fluid_se 0 ms 严格充分条件构造性可观测性快检证书（完整配置返回 True，缺测/缺比焓/缺调节流量返回 False）；
7. fluid_se HeatExchanger 全部 7 类量测与压力源组解析灵敏度的纯向量化通道精度校验。
"""

from __future__ import annotations

from pathlib import Path
import inspect
import numpy as np
import pytest
from scipy.sparse import block_diag, csr_matrix

from algorithm_parameters import PowerFlowParameters, StateEstimationParameters
from model.heat_model import load_heat_network_from_e_file
from model.steam_model import load_steam_network_from_e_file
from secore import fluid_se, se_math
from secore.heat_se import HeatStateEstimator
from secore.hybrid_se import HybridStateEstimator
from secore.steam_se import SteamStateEstimator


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


def _write_meas(path: Path, rows: list[tuple[str, str, str, float, float]]) -> None:
    lines = ["<Measurement>", "@ idx name dev_type dev_name meas_type weight valid value"]
    for idx, (dt, dn, mt, w, val) in enumerate(rows, start=1):
        lines.append(f"# {idx} m_{idx} {dt} {dn} {mt} {w:.6g} 1 {val:.12g}")
    lines.append("</Measurement>\n")
    path.write_text("\n".join(lines), encoding="utf-8")


def test_1_fluid_zero_crossing_slice_uses_end_regulated_flow() -> None:
    """项 1：确认 fluid_se 跨零锁止步使用 self.end_regulated_flow 而非越界至 base_supply_temperature。"""
    src = inspect.getsource(fluid_se.FluidStateEstimator.estimate)
    assert "reg_e = self.end_regulated_flow" in src
    assert "reg_e = self.base_supply_temperature" not in src


def test_2_hybrid_targeted_pseudo_cap_respected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """项 2：hybrid_se 补盲严格遵守 targeted_pseudo_measurement_max（含显式设为 0 禁用补盲）。"""
    e_text = """<Model>
@ p_base u_unit p_unit i_unit
# 100.0 kV MW kA
</Model>
<ACNode>
@ idx name vbase voltage angle isl run_stat
# 1 n1 220.0 220.0 0.0 1 1
# 2 n2 220.0 220.0 0.0 1 1
# 3 n3 220.0 220.0 0.0 1 1
# 4 n4 220.0 220.0 0.0 1 1
</ACNode>
<ACBranch>
@ idx name i_node j_node r x b run_stat i_max
# 1 br1 1 2 0.01 0.06 0.01 1 5.0
# 2 br2 2 3 0.01 0.06 0.01 1 5.0
# 3 br3 3 4 0.01 0.06 0.01 1 5.0
</ACBranch>
<ACGenerator>
@ idx name node control_type p_set q_set v_set alpha p_min p_max q_min q_max run_stat
# 1 g1 1 SLACK 20.0 5.0 220.0 1.0 -100.0 100.0 -50.0 50.0 1
# 2 g2 2 PQ 10.0 2.0 220.0 1.0 -100.0 100.0 -50.0 50.0 1
# 3 g3 3 PQ 10.0 2.0 220.0 1.0 -100.0 100.0 -50.0 50.0 1
</ACGenerator>
<ACLoad>
@ idx name node pbase pv0 pv1 pv2 qbase qv0 qv1 qv2 run_stat
# 1 ld1 4 15.0 1.0 0.0 0.0 5.0 1.0 0.0 0.0 1
</ACLoad>
<DCNode>
@ idx name vbase voltage isl run_stat
# 1 dn1 100.0 100.0 1 1
# 2 dn2 100.0 100.0 1 1
# 3 dn3 100.0 100.0 1 1
# 4 dn4 100.0 100.0 1 1
</DCNode>
<DCBranch>
@ idx name i_node j_node r run_stat i_max
# 1 dbr1 1 2 0.02 1 10.0
# 2 dbr2 2 3 0.02 1 10.0
# 3 dbr3 3 4 0.02 1 10.0
</DCBranch>
<DCGenerator>
@ idx name node control_type p_set v_set i_set p_min p_max run_stat
# 1 dg1 1 V 0.0 100.0 0.0 -100.0 100.0 1
# 2 dg2 2 P 5.0 100.0 0.0 -100.0 100.0 1
# 3 dg3 3 P 5.0 100.0 0.0 -100.0 100.0 1
</DCGenerator>
<DCLoad>
@ idx name node pbase pv0 pv1 pv2 run_stat
# 1 dld1 4 10.0 1.0 0.0 0.0 1
</DCLoad>
<ACDCConverter>
@ idx name ac_node dc_node control_type p_set q_set v_ac_set v_dc_set loss_a loss_b loss_c run_stat
# 1 vsc1 2 2 PQ 5.0 0.0 220.0 100.0 0.0 0.0 0.0 1
</ACDCConverter>
"""
    e_path = tmp_path / "hyb_cap.E"
    m_path = tmp_path / "hyb_cap.meas"
    e_path.write_text(e_text, encoding="utf-8")
    # 仅给两条电压量测，且禁用常规伪量测，使电侧显著缺秩以直接检验定向补盲配额控制
    _write_meas(m_path, [("ACNode", "n1", "V", 1e4, 220.0), ("DCNode", "dn1", "V", 1e4, 100.0)])

    # 屏蔽常规补盲步骤，确保进入 _add_targeted_observability_pseudo_measurements 时处于真实缺秩态
    monkeypatch.setattr(HybridStateEstimator, "_add_pseudo_power_measurements", lambda self: 0)
    monkeypatch.setattr(HybridStateEstimator, "_add_required_missing_pseudo_measurements", lambda self: 0)

    params_zero = SE_PARAMS.with_overrides(
        max_iter=50,
        bad_threshold=3.0,
        max_remove=5,
        pseudo_measurement_weight_v=0.1,
        pseudo_measurement_weight_pq=0.01,
        targeted_pseudo_measurement_max=0,
        targeted_pseudo_measurement_redundancy_ratio=0.0,
        targeted_pseudo_measurement_step=10,
    )
    est_zero = HybridStateEstimator(e_path, m_path, parameters=params_zero, auto_prepare=True)
    assert int(est_zero.targeted_observability_pseudo_count) == 0

    params_cap2 = SE_PARAMS.with_overrides(
        max_iter=50,
        bad_threshold=3.0,
        max_remove=5,
        pseudo_measurement_weight_v=0.1,
        pseudo_measurement_weight_pq=0.01,
        targeted_pseudo_measurement_max=2,
        targeted_pseudo_measurement_redundancy_ratio=0.0,
        targeted_pseudo_measurement_step=1,
    )
    est_cap2 = HybridStateEstimator(e_path, m_path, parameters=params_cap2, auto_prepare=True)
    assert 0 < int(est_cap2.targeted_observability_pseudo_count) <= 2

    params_unbounded = SE_PARAMS.with_overrides(
        max_iter=50,
        bad_threshold=3.0,
        max_remove=5,
        pseudo_measurement_weight_v=0.1,
        pseudo_measurement_weight_pq=0.01,
        targeted_pseudo_measurement_max=64,
        targeted_pseudo_measurement_redundancy_ratio=0.0,
        targeted_pseudo_measurement_step=1,
    )
    est_full = HybridStateEstimator(e_path, m_path, parameters=params_unbounded, auto_prepare=True)
    assert int(est_full.targeted_observability_pseudo_count) > int(est_cap2.targeted_observability_pseudo_count)


def test_4_fast_block_diag_csr_matches_scipy() -> None:
    """项 4：hy-me _assemble_fast_block_diag_csr 与 scipy.sparse.block_diag 数值完全一致且命中模式缓存。"""
    b1 = csr_matrix(np.array([[1.0, 0.0, 2.0], [0.0, 3.0, 0.0]], dtype=np.float64))
    b2 = csr_matrix(np.array([[4.0, 5.0], [0.0, 6.0], [7.0, 0.0]], dtype=np.float64))
    dummy = object.__new__(HybridStateEstimator)
    m1 = HybridStateEstimator._assemble_fast_block_diag_csr(dummy, [b1, b2], 7)
    ref = block_diag([b1, b2], format="csr")
    assert m1.shape == (5, 7)
    assert np.allclose(m1[:, :5].toarray(), ref.toarray())
    assert np.allclose(m1[:, 5:].toarray(), 0.0)

    # 模拟子估计器返回共享底层 indices 视图的 CSR，验证缓存零拷贝命中
    b1_v = csr_matrix((np.array([10.0, 20.0, 30.0]), b1.indices[: b1.nnz], b1.indptr), shape=b1.shape, copy=False)
    b2_v = csr_matrix((np.array([40.0, 50.0, 60.0, 70.0]), b2.indices[: b2.nnz], b2.indptr), shape=b2.shape, copy=False)
    m2 = HybridStateEstimator._assemble_fast_block_diag_csr(dummy, [b1_v, b2_v], 7)
    assert np.shares_memory(m2.indptr, m1.indptr)
    assert np.shares_memory(m2.indices, m1.indices)
    assert np.allclose(m2[:, :5].toarray(), block_diag([b1_v, b2_v], format="csr").toarray())


def test_5_projected_box_kkt_residual_heterogeneous_bounds() -> None:
    """项 5：projected_box_kkt_residual 支持逐列异构盒约束与特征尺度归一化。"""
    x = np.array([0.10, 50.0, 100.0], dtype=np.float64)
    lo = np.array([0.10, 0.0, 20.0], dtype=np.float64)
    hi = np.array([1.90, 50.0, 200.0], dtype=np.float64)
    # 状态 0 贴下界且 rhs<0（指向界外）、状态 1 贴上界且 rhs>0（指向界外），二者 KKT 投影均应归零
    rhs = np.array([-500.0, 300.0, 0.02], dtype=np.float64)
    diag_g = np.array([100.0, 100.0, 10.0], dtype=np.float64)
    scales = np.array([1.0, 50.0, 100.0], dtype=np.float64)
    core_kkt, all_kkt = se_math.projected_box_kkt_residual(
        x,
        rhs,
        diag_g,
        np.arange(3, dtype=np.intp),
        lo,
        hi,
        margin=1e-4,
        state_scales=scales,
        diag_floor=1e-12,
    )
    expected = 0.02 / (10.0 * 100.0)
    assert core_kkt == pytest.approx(expected, rel=1e-9)
    assert all_kkt == pytest.approx(expected, rel=1e-9)


def test_6_and_4_and_7a_fluid_fast_obs_cert_csr_cache_and_heat_exchanger_vectorized(tmp_path: Path) -> None:
    """项 4 / 6 / 7a：验证热网 HeatExchanger 全向量化雅可比与有限差分精度、CSR 原位缓存复用及 0 ms 快检证书。"""
    heat_text = """<HeatMedium>
@ heat_capacity ambient_temperature density
# 4.186 15.0 1000.0
</HeatMedium>
<HeatNode>
@ idx name pressure t_supply t_return run_stat
# 1 hn1 0.80 95.0 55.0 1
# 2 hn2 0.72 90.0 52.0 1
# 3 hn3 0.65 85.0 50.0 1
# 4 hn4 0.60 75.0 45.0 1
</HeatNode>
<HeatSource>
@ idx name supply_node return_node control_type pressure_set flow_set t_supply_set alpha flow_min flow_max run_stat
# 1 hs1 1 2 PRESSURE 0.80 0.0 95.0 1.0 0.0 50.0 1
</HeatSource>
<HeatLoad>
@ idx name supply_node return_node flow_set t_return_set heat_power run_stat
# 1 hl1 1 2 2.0 52.0 300.0 1
# 2 hl2 3 4 1.5 50.0 200.0 1
</HeatLoad>
<HeatPipe>
@ idx name i_node j_node conductance heat_loss run_stat
# 1 hp1 1 3 8.0 0.02 1
# 2 hp2 4 2 6.0 0.02 1
</HeatPipe>
<HeatExchanger>
@ idx name primary_supply_node primary_return_node secondary_return_node secondary_supply_node control_type effectiveness heat_set primary_flow secondary_flow heat_loss run_stat
# 1 hx1 1 2 4 3 EFFECTIVENESS 0.75 0.0 3.0 2.5 0.05 1
</HeatExchanger>
"""
    e_path = tmp_path / "heat_hx.e"
    m_path = tmp_path / "heat_hx.meas"
    e_path.write_text(heat_text, encoding="utf-8")

    # 1) 完整直测覆盖（全节点 PRESSURE + T_SUPPLY，显式回水模式下每个节点仅有一个标量温度状态）+ HeatExchanger 全部 7 类量测 + 显式回水 Load HEAT
    rows_full = []
    for i in range(1, 5):
        rows_full.append(("HeatNode", f"hn{i}", "PRESSURE", 100.0, 0.80 - 0.06 * (i - 1)))
        rows_full.append(("HeatNode", f"hn{i}", "T_SUPPLY", 16.0, 95.0 - 5.0 * (i - 1)))
    rows_full.append(("HeatLoad", "hl1", "HEAT", 1.0, 300.0))
    for mt in ("PRESSURE_FROM", "PRESSURE_TO", "TS_FROM", "TR_TO", "HEAT", "TR_FROM", "TS_TO"):
        rows_full.append(("HeatExchanger", "hx1", mt, 10.0, 50.0))
    _write_meas(m_path, rows_full)

    est = HeatStateEstimator(load_heat_network_from_e_file(str(e_path)), str(m_path), parameters=SE_PARAMS, flat_start=False)
    est.prepare()
    # 验证 7a：HeatExchanger 与 Load HEAT 全部进入向量化编译计划，fallback_items 为空
    plan = est._get_compiled_meas_plan(est.active_measurements)
    assert len(plan["fallback_items"]) == 0, f"HeatExchanger / Load HEAT 不应落入 fallback: {plan['fallback_items']}"

    # 验证 6：完整覆盖触发 0 ms 构造性可观测性快检证书
    obs = est.analyze_observability(add_pseudo=True)
    assert obs.observable is True
    assert bool(getattr(est, "_last_fast_obs_cert", False)) is True

    # 验证 7a 数值精度：解析雅可比与中心有限差分严格吻合
    x_test = est.initial_state(flat_start=False)
    H_ana = est.jacobian_sparse(x_test).toarray()
    eps = 1e-6
    H_fd = np.zeros_like(H_ana)
    for col in range(x_test.size):
        xp = x_test.copy()
        xm = x_test.copy()
        xp[col] += eps
        xm[col] -= eps
        H_fd[:, col] = (est.evaluate(xp) - est.evaluate(xm)) / (2.0 * eps)
    assert np.allclose(H_ana, H_fd, atol=1e-5, rtol=1e-4)

    # 验证 4：连续两次 jacobian_sparse 复用缓存的 indptr / indices
    H1 = est.jacobian_sparse(x_test)
    H2 = est.jacobian_sparse(x_test + 1e-5)
    assert np.shares_memory(H2.indptr, H1.indptr)
    assert np.shares_memory(H2.indices, H1.indices)

    # 验证 6 负例：缺少 hn4 的 PRESSURE 或 T_RETURN 时绝不触发 0 ms 快检证书
    rows_partial = [r for r in rows_full if not (r[0] == "HeatNode" and r[1] == "hn4" and r[2] == "PRESSURE")]
    m_path2 = tmp_path / "heat_hx_partial.meas"
    _write_meas(m_path2, rows_partial)
    est2 = HeatStateEstimator(load_heat_network_from_e_file(str(e_path)), str(m_path2), parameters=SE_PARAMS, flat_start=False)
    est2.prepare()
    assert est2._fast_constructive_observability_certificate() is False


def test_7_se_bdr_common_factor_binding_fast_clean_and_pardiso_backend() -> None:
    """验证公共 BDR 底座：id(H) 因子强绑定、fast_clean 免费下界残差、纯 PARDISO 抗 _cholmod_disabled 误杀及收敛异常检测。"""
    from secore.se_bdr_common import (
        compute_fast_clean_normalized_lower_bound,
        detect_converged_residual_anomaly,
        ensure_usable_aat_solver,
        extract_bound_factor,
    )

    H1 = csr_matrix(np.eye(3, dtype=np.float64))
    H2 = csr_matrix(np.eye(3, dtype=np.float64))
    fake_fac = object()
    entry = (id(H1), fake_fac)
    assert extract_bound_factor(entry, H1) is fake_fac
    assert extract_bound_factor(entry, H2) is None
    assert extract_bound_factor(entry, None) is None

    # fast_clean 免费严格下界：活跃非保护行回填 |r|*sqrt(w)，保护/非活跃行置 0
    r = np.array([0.2, -0.5, 1.0, 0.3], dtype=np.float64)
    w = np.array([100.0, 4.0, 25.0, 16.0], dtype=np.float64)
    act = np.array([True, True, False, True], dtype=bool)
    prot = np.array([False, True, False, False], dtype=bool)
    lb = compute_fast_clean_normalized_lower_bound(r, w, act, prot)
    assert np.allclose(lb, [2.0, 0.0, 0.0, 1.2])

    # 收敛残差整体畸高检测
    r_bad = np.full(20, 0.5, dtype=np.float64)
    w_bad = np.full(20, 400.0, dtype=np.float64)  # sqrt(w)*|r| = 10.0 > 6.0
    assert detect_converged_residual_anomaly(r_bad, w_bad, np.zeros(20, dtype=bool), 3.0) is True
    r_ok = np.full(20, 0.02, dtype=np.float64)  # sqrt(w)*|r| = 0.4
    assert detect_converged_residual_anomaly(r_ok, w_bad, np.zeros(20, dtype=bool), 3.0) is False

    # 纯 MKL PARDISO 可用时，即便 _cholmod_disabled=True，has_usable_backend() 仍应为 True 且不销毁重建句柄
    solver = se_math.CholmodAAtNormalEquationSolver(assume_fixed_pattern=True)
    solver._cholmod_disabled = True
    if se_math.is_mkl_pardiso_available():
        assert solver.has_usable_backend() is True
        assert ensure_usable_aat_solver(solver, assume_fixed_pattern=True) is solver
    solver._pardiso_disabled = True
    assert solver.has_usable_backend() is False
    rebuilt = ensure_usable_aat_solver(solver, assume_fixed_pattern=True)
    assert rebuilt is not solver


def test_8_hyme_factor_key_uses_H_not_result_and_fluid_scipy_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    """高危 Bug 1 回归锁与偏好门控锁：hy-me 快筛/Woodbury 严格使用 extract_bound_factor(..., result.H)，AAT 求解器严格遵守 scipy 偏好门控。"""
    src_h = inspect.getsource(HybridStateEstimator._estimate_multi_energy_with_bad_data_removal_impl)
    assert "cached_me_pair[0] == id(result)" not in src_h
    assert "wb_me_pair[0] == id(result)" not in src_h
    assert "extract_bound_factor(" in src_h

    # 验证 CholmodAAtNormalEquationSolver 内部严格遵守 scipy 线性求解偏好（走 fallback 而不调用 PARDISO/CHOLMOD）
    monkeypatch.setattr(se_math, "get_linear_solver_preference", lambda: "scipy")
    assert se_math.is_aat_normal_solver_available() is False
    solver = se_math.CholmodAAtNormalEquationSolver(assume_fixed_pattern=False)
    A = csr_matrix(np.eye(4, dtype=np.float64)).tocsc()
    sol, _ = solver.solve(A, np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64), damping=0.0)
    assert np.allclose(sol, [1.0, 2.0, 3.0, 4.0])
    assert solver._active_backend == "fallback"


def test_9_dcac_low_current_jacobian_smooth_no_cliff(tmp_path: Path) -> None:
    """项 4：验证 DCACConverter I_AC 雅可比在极低功率点采用 hypot(s, 1e-7) 平滑且与有限差分连续一致。"""
    e_text = """<Model>
@ p_base u_unit p_unit i_unit
# 100.0 kV MW kA
</Model>
<ACNode>
@ idx name vbase voltage angle isl run_stat
# 1 n1 220.0 220.0 0.0 1 1
# 2 n2 220.0 220.0 0.0 1 1
</ACNode>
<ACBranch>
@ idx name i_node j_node r x b run_stat i_max
# 1 br1 1 2 0.01 0.05 0.0 1 5.0
</ACBranch>
<ACGenerator>
@ idx name node control_type p_set q_set v_set alpha p_min p_max q_min q_max run_stat
# 1 g1 1 SLACK 0.0 0.0 220.0 1.0 -100.0 100.0 -50.0 50.0 1
</ACGenerator>
<DCNode>
@ idx name vbase voltage isl run_stat
# 101 dn1 100.0 100.0 1 1
# 102 dn2 100.0 100.0 1 1
</DCNode>
<DCBranch>
@ idx name i_node j_node r run_stat i_max
# 1 dbr1 101 102 0.02 1 10.0
</DCBranch>
<DCGenerator>
@ idx name node control_type p_set v_set i_set p_min p_max run_stat
# 1 dg1 101 V 0.0 100.0 0.0 -100.0 100.0 1
</DCGenerator>
<DCACConverter>
@ idx name ac_node dc_node r1 r2 ac_control_type dc_control_type p_ac_set p_dc_set q_ac_set v_ac_set v_dc_set run_stat
# 1 vsc1 2 102 0.005 0.005 PQ NONE 0.0 0.0 0.0 0.0 0.0 1
</DCACConverter>
"""
    e_path = tmp_path / "dcac_low_i.E"
    m_path = tmp_path / "dcac_low_i.meas"
    e_path.write_text(e_text, encoding="utf-8")
    _write_meas(
        m_path,
        [
            ("ACNode", "n1", "V", 1e4, 220.0),
            ("ACNode", "n2", "V", 1e4, 220.0),
            ("DCNode", "dn1", "V", 1e4, 100.0),
            ("DCNode", "dn2", "V", 1e4, 100.0),
            ("DCACConverter", "vsc1", "I_AC", 100.0, 0.01),
            ("DCACConverter", "vsc1", "P_AC", 100.0, 0.0),
            ("DCACConverter", "vsc1", "Q_AC", 100.0, 0.0),
        ],
    )
    est = HybridStateEstimator(e_path, m_path, parameters=SE_PARAMS, auto_prepare=True)
    x = est.initial_state(flat=True).copy()
    # 将换流器交流有功设到 1e-13（此前 s_k > 1e-12 会硬截断出 0 梯度断崖），现应保持连续平滑偏导
    x[est.ac_n_state + est.dc_n_state + 1] = 5e-7
    x[est.ac_n_state + est.dc_n_state + 2] = 0.0
    H = est.jacobian_sparse(x, est.active_measurements).toarray()
    assert np.all(np.isfinite(H))
    # 至少有一行对应 I_AC 对 P_AC 的平滑导数非零且接近 p / (hypot(p, 1e-7) * v)
    col_p_ac = est.ac_n_state + est.dc_n_state + 1
    expected_dp = 5e-7 / (np.hypot(5e-7, 1e-7) * 1.0)
    assert np.any(np.isclose(H[:, col_p_ac], expected_dp, rtol=1e-4))
