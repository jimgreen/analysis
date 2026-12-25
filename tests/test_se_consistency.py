"""Interface consistency and accuracy tests for AC, DC, and Hybrid state estimators."""

from __future__ import annotations

import inspect
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pytest

import algorithm_parameters
from lfcore.ac_lf import ACPowerFlowCalc
from lfcore.dc_lf import DCPowerFlowCalc
from lfcore.hybrid_lf import HybridPowerFlowCalc
from model.ac_array_model import BRANCH_COLS as AC_BRANCH_COLS, build_ac_ppc_from_e_file
from model.dc_array_model import BRANCH_COLS as DC_BRANCH_COLS, build_dc_ppc_from_e_file
from secore.ac_se import ACStateEstimator
from secore.dc_se import DCStateEstimator
from secore.hybrid_se import HybridStateEstimator
from secore.se_math import (
    build_normal_equations,
    inverse_gain_for_bad_data,
    measurement_leverage,
    measurement_leverage_for_bad_data,
)
from secore.se_result import SEResult


LF_PARAMS = algorithm_parameters.PowerFlowParameters(
    tol=1e-8,
    max_iter=50,
    min_voltage=0.1,
    divergence_threshold=1e6,
)
SE_PARAMS = algorithm_parameters.StateEstimationParameters(
    tol=1e-6,
    max_iter=30,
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


def _generate_ac_case(n_bus: int, out_dir: Path, *, seed: int = 101, inject_bad: bool = False):
    rng = np.random.default_rng(seed)
    e_path = out_dir / f"ac_{n_bus}.e"
    m_path = out_dir / f"ac_{n_bus}.meas"
    side = int(np.ceil(np.sqrt(n_bus)))
    lines = [
        "<Model>",
        "@ p_base u_unit p_unit i_unit",
        "# 100.0 kV MW kA",
        "</Model>",
        "<ACNode>",
        "@ idx name vbase voltage angle isl run_stat",
    ]
    for i in range(1, n_bus + 1):
        lines.append(f"# {i} bus_{i} 110.0 110.0 0.0 1 1")
    lines.append("</ACNode>")
    edges = []
    for i in range(1, n_bus + 1):
        if (i - 1) % side + 1 < side and i + 1 <= n_bus:
            edges.append((i, i + 1))
        if i + side <= n_bus:
            edges.append((i, i + side))
    lines += ["<ACBranch>", "@ idx name i_node j_node r x b run_stat"]
    for idx, (u, v) in enumerate(edges, 1):
        lines.append(
            f"# {idx} br_{idx} {u} {v} {0.005 + 0.005 * rng.random():.6f} "
            f"{0.02 + 0.03 * rng.random():.6f} {0.005 + 0.01 * rng.random():.6f} 1"
        )
    lines += ["</ACBranch>", "<ACGenerator>", "@ idx name node control_type p_set q_set v_set alpha run_stat"]
    lines.append("# 1 gen_1 1 SLACK 0.0 0.0 112.0 1.0 1")
    lines += ["</ACGenerator>", "<ACLoad>", "@ idx name node pbase pv0 pv1 pv2 qbase qv0 qv1 qv2 run_stat"]
    l_idx = 0
    for node in range(2, n_bus + 1):
        if node % 3 != 0:
            l_idx += 1
            lines.append(f"# {l_idx} load_{l_idx} {node} 0.3 1.0 0.0 0.0 0.08 1.0 0.0 0.0 1")
    lines.append("</ACLoad>")
    e_path.write_text("\n".join(lines) + "\n", encoding="utf8")

    ppc = build_ac_ppc_from_e_file(e_path)
    calc = ACPowerFlowCalc(ppc, parameters=LF_PARAMS, keep_node_objects=False, verbose=False)
    calc.prepare()
    assert calc.run(result_mode="array") == 0
    bus_res, br_res = calc.result["bus"], calc.result["branch"]
    p_base = float(calc.ppc["base"]["p_base"])

    mlines = ["<Measurement>", "@ idx name dev_type dev_name meas_type weight valid value"]
    m_idx = 1
    for i in range(n_bus):
        err = 35.0 if (inject_bad and i == n_bus // 2) else 0.0
        mlines.append(f"# {m_idx} m_{m_idx} ACNode bus_{i + 1} V 100.0 1 {bus_res[i, 2] * bus_res[i, 1] + err:.6f}")
        m_idx += 1
    for i in range(br_res.shape[0]):
        for mtype, col in (
            ("P_FROM", AC_BRANCH_COLS["i_p"]), ("Q_FROM", AC_BRANCH_COLS["i_q"]),
            ("P_TO", AC_BRANCH_COLS["j_p"]), ("Q_TO", AC_BRANCH_COLS["j_q"]),
        ):
            mlines.append(f"# {m_idx} m_{m_idx} ACBranch br_{i + 1} {mtype} 25.0 1 {br_res[i, col] * p_base:.6f}")
            m_idx += 1
    mlines.append("</Measurement>")
    m_path.write_text("\n".join(mlines) + "\n", encoding="utf8")
    return e_path, m_path


def _generate_dc_case(n_bus: int, out_dir: Path, *, seed: int = 102, inject_bad: bool = False):
    rng = np.random.default_rng(seed)
    e_path = out_dir / f"dc_{n_bus}.e"
    m_path = out_dir / f"dc_{n_bus}.meas"
    side = int(np.ceil(np.sqrt(n_bus)))
    lines = [
        "<Model>",
        "@ p_base u_unit p_unit i_unit",
        "# 100.0 kV MW kA",
        "</Model>",
        "<DCNode>",
        "@ idx name vbase voltage isl run_stat",
    ]
    for i in range(1, n_bus + 1):
        lines.append(f"# {i} dcbus_{i} 100.0 100.0 1 1")
    lines.append("</DCNode>")
    edges = []
    for i in range(1, n_bus + 1):
        if (i - 1) % side + 1 < side and i + 1 <= n_bus:
            edges.append((i, i + 1))
        if i + side <= n_bus:
            edges.append((i, i + side))
    lines += ["<DCBranch>", "@ idx name i_node j_node r run_stat"]
    for idx, (u, v) in enumerate(edges, 1):
        lines.append(f"# {idx} dcbr_{idx} {u} {v} {0.01 + 0.02 * rng.random():.6f} 1")
    lines += ["</DCBranch>", "<DCGenerator>", "@ idx name node control_type p_set v_set run_stat"]
    lines.append("# 1 dcgen_1 1 V 0.0 102.0 1")
    lines += ["</DCGenerator>", "<DCLoad>", "@ idx name node pbase pv0 pv1 pv2 run_stat"]
    l_idx = 0
    for node in range(2, n_bus + 1):
        if node % 3 != 0:
            l_idx += 1
            lines.append(f"# {l_idx} dcload_{l_idx} {node} 0.2 1.0 0.0 0.0 1")
    lines.append("</DCLoad>")
    e_path.write_text("\n".join(lines) + "\n", encoding="utf8")

    ppc = build_dc_ppc_from_e_file(e_path)
    calc = DCPowerFlowCalc(ppc, parameters=LF_PARAMS, keep_node_objects=False, verbose=False)
    calc.prepare()
    assert calc.run(result_mode="array") == 0
    bus_res, br_res = calc.result["bus"], calc.result["branch"]
    p_base = float(calc.ppc["base"]["p_base"])

    mlines = ["<Measurement>", "@ idx name dev_type dev_name meas_type weight valid value"]
    m_idx = 1
    for i in range(n_bus):
        err = 35.0 if (inject_bad and i == n_bus // 2) else 0.0
        mlines.append(f"# {m_idx} m_{m_idx} DCNode dcbus_{i + 1} V 100.0 1 {bus_res[i, 2] * bus_res[i, 1] + err:.6f}")
        m_idx += 1
    for i in range(br_res.shape[0]):
        for mtype, col in (("P_FROM", DC_BRANCH_COLS["i_p"]), ("P_TO", DC_BRANCH_COLS["j_p"])):
            mlines.append(f"# {m_idx} m_{m_idx} DCBranch dcbr_{i + 1} {mtype} 25.0 1 {br_res[i, col] * p_base:.6f}")
            m_idx += 1
    mlines.append("</Measurement>")
    m_path.write_text("\n".join(mlines) + "\n", encoding="utf8")
    return e_path, m_path


def _generate_hybrid_case(n_ac: int, n_dc: int, out_dir: Path, *, inject_bad: bool = False):
    ac_e, _ = _generate_ac_case(n_ac, out_dir, seed=201)
    dc_e, _ = _generate_dc_case(n_dc, out_dir, seed=202)
    ac_text = ac_e.read_text(encoding="utf8")
    out_dc = []
    in_m = False
    for line in dc_e.read_text(encoding="utf8").splitlines():
        if line.startswith("<Model>"):
            in_m = True
        elif line.startswith("</Model>"):
            in_m = False
        elif not in_m:
            out_dc.append(line)
    conv_lines = [
        "<DCACConverter>",
        "@ idx name ac_node dc_node r1 r2 ac_control_type dc_control_type p_ac_set p_dc_set q_ac_set v_ac_set v_dc_set run_stat",
        f"# 1 dcac_1 {min(n_ac, 3)} {min(n_dc, 3)} 0.005 0.005 PQ NONE 0.5 0.0 0.1 0.0 0.0 1",
        "</DCACConverter>",
    ]
    hyb_e = out_dir / f"hyb_{n_ac}_{n_dc}.e"
    hyb_e.write_text(ac_text + "\n".join(out_dc) + "\n" + "\n".join(conv_lines) + "\n", encoding="utf8")

    hcalc = HybridPowerFlowCalc.from_file_fast(hyb_e, parameters=LF_PARAMS, verbose=False)
    hcalc.prepare()
    assert hcalc.run(result_mode="array") == 0
    ac_res, dc_res = hcalc.result["ac"], hcalc.result["dc"]
    p_base = float(hcalc.ac_calc.ppc["base"]["p_base"])

    mlines = ["<Measurement>", "@ idx name dev_type dev_name meas_type weight valid value"]
    m_idx = 1
    ab, abr = ac_res["bus"], ac_res["branch"]
    for i in range(n_ac):
        err = 35.0 if (inject_bad and i == n_ac // 2) else 0.0
        mlines.append(f"# {m_idx} m_{m_idx} ACNode bus_{i + 1} V 100.0 1 {ab[i, 2] * ab[i, 1] + err:.6f}")
        m_idx += 1
    for i in range(abr.shape[0]):
        for mtype, col in (
            ("P_FROM", AC_BRANCH_COLS["i_p"]), ("Q_FROM", AC_BRANCH_COLS["i_q"]),
            ("P_TO", AC_BRANCH_COLS["j_p"]), ("Q_TO", AC_BRANCH_COLS["j_q"]),
        ):
            mlines.append(f"# {m_idx} m_{m_idx} ACBranch br_{i + 1} {mtype} 25.0 1 {abr[i, col] * p_base:.6f}")
            m_idx += 1
    db, dbr = dc_res["bus"], dc_res["branch"]
    for i in range(n_dc):
        mlines.append(f"# {m_idx} m_{m_idx} DCNode dcbus_{i + 1} V 100.0 1 {db[i, 2] * db[i, 1]:.6f}")
        m_idx += 1
    for i in range(dbr.shape[0]):
        for mtype, col in (("P_FROM", DC_BRANCH_COLS["i_p"]), ("P_TO", DC_BRANCH_COLS["j_p"])):
            mlines.append(f"# {m_idx} m_{m_idx} DCBranch dcbr_{i + 1} {mtype} 25.0 1 {dbr[i, col] * p_base:.6f}")
            m_idx += 1
    mlines.append(f"# {m_idx} m_{m_idx} DCACConverter dcac_1 P_AC 25.0 1 0.5")
    m_idx += 1
    mlines.append(f"# {m_idx} m_{m_idx} DCACConverter dcac_1 Q_AC 25.0 1 0.1")
    mlines.append("</Measurement>")
    hyb_m = out_dir / f"hyb_{n_ac}_{n_dc}.meas"
    hyb_m.write_text("\n".join(mlines) + "\n", encoding="utf8")
    return hyb_e, hyb_m


def test_se_init_and_public_api_consistency():
    """ACStateEstimator, DCStateEstimator, and HybridStateEstimator must share identical core signatures."""
    classes = (ACStateEstimator, DCStateEstimator, HybridStateEstimator)
    init_params = [
        [(p.name, p.kind) for p in inspect.signature(cls.__init__).parameters.values()]
        for cls in classes
    ]
    assert init_params[0] == init_params[1] == init_params[2]

    shared_methods = (
        "prepare",
        "finalize_prepare",
        "run",
        "estimate",
        "observability_analysis",
        "identify_bad_data",
        "estimate_with_bad_data_removal",
        "build_se_result",
        "write_back",
        "apply_state",
        "initial_state",
        "evaluate",
        "jacobian",
        "jacobian_sparse",
        "install_measurement_runtime",
        "measurement_device_counts",
        "measurement_device_names",
        "materialize_measurements",
        "voltage_measurement_node_idx",
        "state_layout",
        "print_state",
    )
    for method_name in shared_methods:
        param_lists = []
        default_lists = []
        for cls in classes:
            assert hasattr(cls, method_name), f"{cls.__name__} missing {method_name}"
            sig = inspect.signature(getattr(cls, method_name))
            param_lists.append([(p.name, p.kind) for p in sig.parameters.values()])
            default_lists.append([(p.name, p.default) for p in sig.parameters.values()])
        assert param_lists[0] == param_lists[1] == param_lists[2], (
            f"Signature mismatch for {method_name}: {param_lists}"
        )
        assert default_lists[0] == default_lists[1] == default_lists[2], (
            f"Default value mismatch for {method_name}: {default_lists}"
        )

    for prop_name in ("state_labels", "state_meta"):
        for cls in classes:
            assert isinstance(getattr(cls, prop_name, None), property), (
                f"{cls.__name__} missing @property {prop_name}"
            )


@pytest.mark.parametrize("kind", ["ac", "dc", "hybrid"])
def test_se_modes_bad_data_and_apply_state_consistency(tmp_path: Path, kind: str):
    if kind == "ac":
        ef, mf = _generate_ac_case(16, tmp_path, inject_bad=True)
        cls = ACStateEstimator
    elif kind == "dc":
        ef, mf = _generate_dc_case(16, tmp_path, inject_bad=True)
        cls = DCStateEstimator
    else:
        ef, mf = _generate_hybrid_case(12, 8, tmp_path, inject_bad=True)
        cls = HybridStateEstimator

    for mode in ("none", "array", "summary", "full"):
        est = cls(
            e_file=ef,
            meas_file=mf,
            parameters=SE_PARAMS,
            flat_start=True,
            profile=True,
            auto_prepare=False,
        )
        assert est.diff_step == SE_PARAMS.diff_step
        assert list(est.state_labels) == []
        assert list(est.state_meta) == []
        est.prepare()
        assert len(est.state_labels) == est.n_state
        assert len(est.state_meta) == est.n_state
        se_res = est.run(result_mode=mode, skip_bad_data=False, verbose=False)
        assert est.estimate_result is not None and est.estimate_result.converged
        assert est.converged is True
        assert est.iterations == est.estimate_result.iterations and est.iterations >= 1
        assert len(est.bad_items) >= 1
        assert "bad_data.total" in est.profile_times
        assert est.normalized_residual.size == est.estimate_result.residual.size
        if mode == "full":
            J_dense = est.jacobian(est.estimate_result.x)
            J_sparse = est.jacobian_sparse(est.estimate_result.x).toarray()
            assert np.allclose(J_dense, J_sparse, rtol=1e-12, atol=1e-12)
            if kind == "hybrid":
                # 验证兼容设备视图按需懒加载可用
                assert not est._compatibility_device_views_ready
                assert len(est.ac_nodes) > 0 and len(est.dc_nodes) > 0
                assert "dcac_1" in est.dcac_by_name
                assert est._compatibility_device_views_ready
        counts = est.measurement_device_counts()
        assert isinstance(counts, dict) and len(counts) > 0
        names = est.measurement_device_names()
        assert isinstance(names, dict) and len(names) > 0
        est.apply_state(est.estimate_result.x)

        if mode in ("none", "array"):
            assert se_res is None
        else:
            assert isinstance(se_res, SEResult)
            assert se_res.statistics.converged
            assert se_res.statistics.bad_data_count == len(est.bad_items)
            if mode == "full":
                assert len(se_res.bad_data) == len(est.bad_items)
                assert len(se_res.normal_measurements) > 0


def test_sparse_selected_inversion_leverage_matches_dense_exact(tmp_path: Path):
    """Supernodal Takahashi selected inversion must match dense diag(H G^-1 H^T) to machine precision."""
    # n_bus = 350 -> n_state = 350 (> sparse_threshold=250, exercises sparse selected inversion)
    ef, mf = _generate_dc_case(350, tmp_path, inject_bad=True)
    est = DCStateEstimator(e_file=ef, meas_file=mf, parameters=SE_PARAMS, flat_start=True)
    res = est.estimate(verbose=False, final_diagnostics=True)
    tabs = est._active_measurement_plan_tables_ref()
    _z, w = est._measurement_vectors(tabs)
    H = est.jacobian_sparse(res.x, tabs)
    G, _ = build_normal_equations(H, res.residual, w)

    lev_sparse = measurement_leverage_for_bad_data(H, G, dense_state_limit=5000, sparse_threshold=100)
    G_inv_dense = inverse_gain_for_bad_data(G, dense_state_limit=5000)
    lev_dense = measurement_leverage(H, G_inv_dense)

    assert lev_sparse is not None
    assert np.allclose(lev_sparse, lev_dense, rtol=1e-10, atol=1e-11)
    assert measurement_leverage_for_bad_data(H, G, dense_state_limit=100) is None


@pytest.mark.parametrize("kind", ["ac", "dc", "hybrid"])
def test_se_bad_data_removal_end_to_end(tmp_path: Path, kind: str):
    """AC / DC / Hybrid SE 在平启动下均应正确完成端到端坏数据剔除。"""
    if kind == "ac":
        ef, mf = _generate_ac_case(16, tmp_path, inject_bad=True)
        cls = ACStateEstimator
    elif kind == "dc":
        ef, mf = _generate_dc_case(16, tmp_path, inject_bad=True)
        cls = DCStateEstimator
    else:
        ef, mf = _generate_hybrid_case(12, 8, tmp_path, inject_bad=True)
        cls = HybridStateEstimator

    est = cls(e_file=ef, meas_file=mf, parameters=SE_PARAMS, flat_start=True)
    se_res = est.run(result_mode="full", remove_bad_data=True, verbose=False)
    assert est.estimate_result is not None and est.estimate_result.converged
    assert len(est.removed_bad_data) >= 1
    assert len(est.bad_items) == 0
    assert isinstance(se_res, SEResult)
    assert se_res.statistics.bad_data_count == 0


def test_hybrid_selected_inversion_with_cholmod_backfill_matches_dense(tmp_path: Path):
    """交直流混合网络稀疏选择逆（含 CHOLMOD 因子缓存与缺失对回代）应与稠密求逆机器精度一致。"""
    from secore.se_math import CHOLMOD_CHOLESKY

    if CHOLMOD_CHOLESKY is None:
        pytest.skip("当前环境未安装 scikit-sparse CHOLMOD")

    ef, mf = _generate_hybrid_case(120, 80, tmp_path, inject_bad=True)
    est = HybridStateEstimator(e_file=ef, meas_file=mf, parameters=SE_PARAMS, flat_start=True)
    res = est.estimate(verbose=False, final_diagnostics=True)
    assert res.converged and res.H is not None
    H = res.H
    _z, w = est._measurement_vectors(est.active_measurements)
    G, _ = build_normal_equations(H, res.residual, w, dense_gain_limit=0)
    factor = CHOLMOD_CHOLESKY(G.tocsc())

    lev_sparse = measurement_leverage_for_bad_data(
        H,
        None,
        dense_state_limit=5000,
        sparse_threshold=10,
        cholmod_factor=factor,
    )
    G_inv_dense = inverse_gain_for_bad_data(G, dense_state_limit=5000)
    lev_dense = measurement_leverage(H, G_inv_dense)

    assert lev_sparse is not None
    assert np.allclose(lev_sparse, lev_dense, rtol=1e-10, atol=1e-11)


@pytest.mark.parametrize("kind", ["ac", "dc", "hybrid"])
def test_se_materialize_measurements_and_voltage_node_idx(tmp_path: Path, kind: str):
    """验证三大 SE 统一补齐的 materialize_measurements 与 voltage_measurement_node_idx 接口行为。"""
    from model.meas_model import MeasurementList
    from model.meas_type import DEVICE_TYPE_ACNode, DEVICE_TYPE_DCNode, MEAS_TYPE_V

    if kind == "ac":
        ef, mf = _generate_ac_case(10, tmp_path)
        cls = ACStateEstimator
    elif kind == "dc":
        ef, mf = _generate_dc_case(10, tmp_path)
        cls = DCStateEstimator
    else:
        ef, mf = _generate_hybrid_case(8, 6, tmp_path)
        cls = HybridStateEstimator

    est = cls(e_file=ef, meas_file=mf, parameters=SE_PARAMS, flat_start=True)
    mat = est.materialize_measurements()
    assert isinstance(mat, MeasurementList)
    assert len(mat) == len(est.active_measurements) > 0
    assert all(m.device_type and m.meas_type and m.device_name for m in mat[:10])

    if kind in ("ac", "hybrid"):
        ac_node = est.voltage_measurement_node_idx(DEVICE_TYPE_ACNode, 0, MEAS_TYPE_V)
        assert ac_node is not None and ac_node >= 1
    if kind in ("dc", "hybrid"):
        dc_node = est.voltage_measurement_node_idx(DEVICE_TYPE_DCNode, 0, MEAS_TYPE_V)
        assert dc_node is not None and dc_node >= 1


def test_multi_island_reference_selection_ac_and_dc(tmp_path: Path):
    """多岛 AC / DC 网络向量化参考节点选择应覆盖全部电气岛且能稳定求解。"""
    n_islands = 6
    ac_lines = [
        "<Model>",
        "@ p_base u_unit p_unit i_unit",
        "# 100.0 kV MW kA",
        "</Model>",
        "<ACNode>",
        "@ idx name vbase voltage angle isl run_stat",
    ]
    ac_br = ["<ACBranch>", "@ idx name i_node j_node r x b run_stat"]
    ac_gen = ["<ACGenerator>", "@ idx name node control_type p_set q_set v_set alpha run_stat"]
    ac_load = ["<ACLoad>", "@ idx name node pbase pv0 pv1 pv2 qbase qv0 qv1 qv2 run_stat"]
    ac_meas = ["<Measurement>", "@ idx name dev_type dev_name meas_type weight valid value"]
    m_id = 1
    for isl in range(n_islands):
        base = isl * 2 + 1
        ac_lines.append(f"# {base} bus_{base} 110.0 110.0 0.0 {isl + 1} 1")
        ac_lines.append(f"# {base + 1} bus_{base + 1} 110.0 110.0 0.0 {isl + 1} 1")
        ac_br.append(f"# {isl + 1} br_{isl + 1} {base} {base + 1} 0.01 0.05 0.0 1")
        ac_gen.append(f"# {isl + 1} gen_{isl + 1} {base} SLACK 0.0 0.0 110.0 1.0 1")
        ac_load.append(f"# {isl + 1} load_{isl + 1} {base + 1} 0.0 1.0 0.0 0.0 0.0 1.0 0.0 0.0 1")
        ac_meas.append(f"# {m_id} m_{m_id} ACNode bus_{base} V 100.0 1 110.0")
        m_id += 1
        ac_meas.append(f"# {m_id} m_{m_id} ACNode bus_{base + 1} V 100.0 1 110.0")
        m_id += 1
        ac_meas.append(f"# {m_id} m_{m_id} ACBranch br_{isl + 1} P_FROM 25.0 1 0.0")
        m_id += 1
        ac_meas.append(f"# {m_id} m_{m_id} ACBranch br_{isl + 1} Q_FROM 25.0 1 0.0")
        m_id += 1
    ac_lines.append("</ACNode>")
    ac_br.append("</ACBranch>")
    ac_gen.append("</ACGenerator>")
    ac_load.append("</ACLoad>")
    ac_meas.append("</Measurement>")
    ac_e = tmp_path / "ac_multi_isl.e"
    ac_m = tmp_path / "ac_multi_isl.meas"
    ac_e.write_text("\n".join(ac_lines + ac_br + ac_gen + ac_load) + "\n", encoding="utf8")
    ac_m.write_text("\n".join(ac_meas) + "\n", encoding="utf8")

    ac_est = ACStateEstimator(e_file=ac_e, meas_file=ac_m, parameters=SE_PARAMS, flat_start=True)
    assert len(ac_est.references) == n_islands
    ac_res = ac_est.estimate(verbose=False)
    assert ac_res.converged

    dc_lines = [
        "<Model>",
        "@ p_base u_unit p_unit i_unit",
        "# 100.0 kV MW kA",
        "</Model>",
        "<DCNode>",
        "@ idx name vbase voltage isl run_stat",
    ]
    dc_br = ["<DCBranch>", "@ idx name i_node j_node r run_stat"]
    dc_gen = ["<DCGenerator>", "@ idx name node control_type p_set v_set run_stat"]
    dc_load = ["<DCLoad>", "@ idx name node pbase pv0 pv1 pv2 run_stat"]
    dc_meas = ["<Measurement>", "@ idx name dev_type dev_name meas_type weight valid value"]
    m_id = 1
    for isl in range(n_islands):
        base = isl * 2 + 1
        dc_lines.append(f"# {base} dcbus_{base} 100.0 100.0 {isl + 1} 1")
        dc_lines.append(f"# {base + 1} dcbus_{base + 1} 100.0 100.0 {isl + 1} 1")
        dc_br.append(f"# {isl + 1} dcbr_{isl + 1} {base} {base + 1} 0.02 1")
        dc_gen.append(f"# {isl + 1} dcgen_{isl + 1} {base} V 0.0 100.0 1")
        dc_load.append(f"# {isl + 1} dcload_{isl + 1} {base + 1} 0.0 1.0 0.0 0.0 1")
        dc_meas.append(f"# {m_id} m_{m_id} DCNode dcbus_{base} V 100.0 1 100.0")
        m_id += 1
        dc_meas.append(f"# {m_id} m_{m_id} DCNode dcbus_{base + 1} V 100.0 1 100.0")
        m_id += 1
        dc_meas.append(f"# {m_id} m_{m_id} DCBranch dcbr_{isl + 1} P_FROM 25.0 1 0.0")
        m_id += 1
    dc_lines.append("</DCNode>")
    dc_br.append("</DCBranch>")
    dc_gen.append("</DCGenerator>")
    dc_load.append("</DCLoad>")
    dc_meas.append("</Measurement>")
    dc_e = tmp_path / "dc_multi_isl.e"
    dc_m = tmp_path / "dc_multi_isl.meas"
    dc_e.write_text("\n".join(dc_lines + dc_br + dc_gen + dc_load) + "\n", encoding="utf8")
    dc_m.write_text("\n".join(dc_meas) + "\n", encoding="utf8")

    dc_est = DCStateEstimator(e_file=dc_e, meas_file=dc_m, parameters=SE_PARAMS, flat_start=True)
    dc_res = dc_est.estimate(verbose=False)
    assert dc_res.converged


def test_multi_energy_context_electric_only_short_circuit():
    """纯电 E 文件行应触发多能上下文短路，避免无意义的对象物化；含流体表时正常构建。"""
    from model.multi_energy_model import build_multi_energy_context_from_rows

    electric_only_rows = {
        "Model": {"header_list": ["p_base", "u_unit", "p_unit", "i_unit"], "rows": [["100.0", "kV", "MW", "kA"]]},
        "ACNode": {
            "header_list": ["idx", "name", "vbase", "voltage", "angle", "isl", "run_stat"],
            "rows": [["1", "b1", "110.0", "110.0", "0.0", "1", "1"]],
        },
        "DCNode": {
            "header_list": ["idx", "name", "vbase", "voltage", "isl", "run_stat"],
            "rows": [["1", "d1", "100.0", "100.0", "1", "1"]],
        },
    }
    ctx_elec = build_multi_energy_context_from_rows(electric_only_rows, source="electric_only")
    assert not ctx_elec.fluid_networks
    assert not ctx_elec.couplings
    assert ctx_elec.total_fluid_nodes == 0
    assert ctx_elec.source == Path("electric_only")

    fluid_rows = {
        "Model": {"header_list": ["p_base", "u_unit", "p_unit", "i_unit"], "rows": [["100.0", "kV", "MW", "kA"]]},
        "HeatNode": {
            "header_list": ["idx", "name", "p", "t", "run_stat"],
            "rows": [["1", "h1", "0.5", "80.0", "1"]],
        },
    }
    ctx_fluid = build_multi_energy_context_from_rows(fluid_rows, source="with_heat")
    assert "heat" in ctx_fluid.fluid_networks
    assert ctx_fluid.total_fluid_nodes == 1


def test_sparse_jacobian_builder_fixed_pattern_add_many_fast_path():
    """验证 SparseJacobianBuilder 固定模式 add_many 恒等快路径及回退分支与动态构建完全等价。"""
    from secore.se_math import SparseJacobianBuilder, _normal_equation_structural_pattern

    rows_full = np.array([0, 1, 2, 3], dtype=np.int32)
    cols_full = np.array([0, 1, 2, 3], dtype=np.int32)
    rows_part = np.array([0, 1, 2, 3], dtype=np.int32)
    cols_part = np.array([1, -1, 3, 0], dtype=np.int32)
    mask_part = np.array([True, True, False, True], dtype=bool)
    mask_empty = np.array([False, False, False, False], dtype=bool)

    fixed = SparseJacobianBuilder((4, 4))
    fixed._assume_fixed_pattern = True

    for step in range(3):
        v1 = np.array([1.0 + step, 2.0 + step, 3.0 + step, 4.0 + step], dtype=np.float64)
        v2 = np.array([0.5 + step, 99.0, 88.0, -1.5 - step], dtype=np.float64)
        v3 = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float64)

        fixed.reset()
        fixed.add_many(rows_full, cols_full, v1)
        fixed.add_many(rows_part, cols_part, v2, mask_part)
        fixed.add_many(rows_full, cols_full, v3, mask_empty)
        H_fixed = fixed.to_csr()

        dyn = SparseJacobianBuilder((4, 4))
        dyn.add_many(rows_full, cols_full, v1)
        dyn.add_many(rows_part, cols_part, v2, mask_part)
        dyn.add_many(rows_full, cols_full, v3, mask_empty)
        H_dyn = dyn.to_csr()

        assert np.allclose(H_fixed.toarray(), H_dyn.toarray(), rtol=0.0, atol=0.0)
        pat_fixed = _normal_equation_structural_pattern(H_fixed, triangular="lower")
        pat_dyn = _normal_equation_structural_pattern(H_dyn.copy(), triangular="lower")
        assert np.array_equal(pat_fixed.indptr, pat_dyn.indptr)
        assert np.array_equal(pat_fixed.indices, pat_dyn.indices)

    # 动态替换新 mask 对象时应安全回退而不出错
    alt_mask = mask_part.copy()
    v1 = np.array([5.0, 6.0, 7.0, 8.0], dtype=np.float64)
    v2 = np.array([1.25, 0.0, 0.0, -2.5], dtype=np.float64)
    fixed.reset()
    fixed.add_many(rows_full, cols_full, v1)
    fixed.add_many(rows_part, cols_part, v2, alt_mask)
    fixed.add_many(rows_full, cols_full, v1, mask_empty)
    H_fallback = fixed.to_csr()
    dyn = SparseJacobianBuilder((4, 4))
    dyn.add_many(rows_full, cols_full, v1)
    dyn.add_many(rows_part, cols_part, v2, alt_mask)
    dyn.add_many(rows_full, cols_full, v1, mask_empty)
    assert np.allclose(H_fallback.toarray(), dyn.to_csr().toarray(), rtol=0.0, atol=0.0)


@pytest.mark.parametrize("kind", ["ac", "dc", "hybrid"])
def test_se_array_mode_bad_data_removal_with_blind_nodes_flat_start(tmp_path: Path, kind: str):
    """验证平启动 + 盲区缺测 + 大偏差坏数据在 array 模式下的可观测恢复、坏数据剔除及统一接口。"""
    if kind == "ac":
        ef, mf = _generate_ac_case(20, tmp_path, inject_bad=True)
        cls = ACStateEstimator
        blind_dev = "bus_19"
    elif kind == "dc":
        ef, mf = _generate_dc_case(20, tmp_path, inject_bad=True)
        cls = DCStateEstimator
        blind_dev = "dcbus_19"
    else:
        ef, mf = _generate_hybrid_case(12, 8, tmp_path, inject_bad=True)
        cls = HybridStateEstimator
        blind_dev = "acbus_11"

    # 将指定盲区节点的电压量测标记为不可用 (valid=0)，模拟局部量测缺失
    raw_lines = mf.read_text(encoding="utf8").splitlines()
    patched_lines = []
    for line in raw_lines:
        if line.startswith("# ") and f" {blind_dev} V " in line:
            parts = line.split()
            parts[6] = "0"
            line = " ".join(parts)
        patched_lines.append(line)
    mf.write_text("\n".join(patched_lines) + "\n", encoding="utf8")

    est = cls(
        e_file=ef,
        meas_file=mf,
        parameters=SE_PARAMS,
        flat_start=True,
        profile=True,
        auto_prepare=False,
    )
    est.prepare()
    # 验证三家统一提供 install_measurement_runtime 接口
    runtime = est.install_measurement_runtime(est.active_measurements)
    assert runtime is not None

    # 验证三家统一支持 result_mode='array' 与 remove_bad_data=True 组合
    se_res = est.run(result_mode="array", remove_bad_data=True, verbose=False)
    assert se_res is None
    assert est.se_result is None
    assert est.converged is True
    assert est.iterations >= 1
    assert est.observability_result is not None and est.observability_result.observable is True
    assert len(est.removed_bad_data) >= 1
    assert len(est.bad_items) == 0


def test_se_sparse_observability_woodbury_and_critical_protection():
    """验证稀疏二分图匹配可观测性诊断、临界量测保护及 Woodbury 秩 1 杠杆更新的数学精度。"""
    from scipy.sparse import csr_matrix
    from secore.se_math import (
        CHOLMOD_CHOLESKY,
        compute_normalized_residuals_for_bad_data,
        exact_leverage_for_candidate_rows,
        observability_rank_details,
        update_leverage_after_row_removal,
    )

    # 1. 构造 320 维稀疏雅可比（超过 dense_svd_limit=256）：
    #    - 第 100 列为零覆盖盲区；
    #    - 第 200 与 201 列仅共享一条量测行，导致结构缺秩 1 维；
    n = 320
    rows = []
    cols = []
    vals = []
    r_id = 0
    for c in range(n):
        if c in (100, 200, 201):
            continue
        rows.append(r_id)
        cols.append(c)
        vals.append(1.0)
        r_id += 1
    # 共享行覆盖 200 和 201 两列
    rows.extend([r_id, r_id])
    cols.extend([200, 201])
    vals.extend([1.0, -1.0])
    r_id += 1
    # 额外冗余行（覆盖其余列）确保 m >= n
    for c in range(0, 20):
        rows.append(r_id)
        cols.append(c)
        vals.append(0.5)
        r_id += 1
    H_def = csr_matrix((vals, (rows, cols)), shape=(r_id, n), dtype=np.float64)
    rank, deficiency, _sv, weak_states = observability_rank_details(H_def, n, dense_svd_limit=256)
    assert deficiency >= 2
    assert rank <= n - 2
    weak_cols = {col for col, _score in weak_states}
    assert 100 in weak_cols
    assert (200 in weak_cols) or (201 in weak_cols)

    # 2. 临界量测与伪量测归一化残差保护
    weights = np.array([10000.0, 10000.0, 1e-3, 10000.0], dtype=np.float64)
    R_diag = 1.0 / weights
    # 第 0 条为普通冗余坏数据；第 1 条为收敛噪声级临界量测；第 2 条为临界伪量测；第 3 条为普通正常量测
    leverage = np.array([0.4 * R_diag[0], R_diag[1], R_diag[2], 0.3 * R_diag[3]], dtype=np.float64)
    residual = np.array([0.15, 1e-7, 0.05, 1e-4], dtype=np.float64)
    is_pseudo = np.array([False, False, True, False], dtype=bool)
    norm, crit = compute_normalized_residuals_for_bad_data(residual, weights, leverage, is_pseudo=is_pseudo)
    assert crit.tolist() == [False, True, True, False]
    assert norm[0] > 10.0
    assert norm[1] == 0.0
    assert norm[2] == 0.0
    assert norm[3] < 1.0

    # 3. Woodbury 秩 1 杠杆传播 + 多右端精确回代与稠密求逆精确一致
    if CHOLMOD_CHOLESKY is not None:
        rng = np.random.default_rng(77)
        n_s = 60
        m_s = 140
        H_dense = np.zeros((m_s, n_s), dtype=np.float64)
        for i in range(n_s):
            H_dense[i, i] = 1.0
        for i in range(n_s, m_s):
            a, b = rng.choice(n_s, size=2, replace=False)
            H_dense[i, a] = float(rng.uniform(0.5, 2.0))
            H_dense[i, b] = float(rng.uniform(-2.0, -0.5))
        H_sp = csr_matrix(H_dense)
        w = rng.uniform(10.0, 1000.0, size=m_s)
        G_old, _ = build_normal_equations(H_sp, np.zeros(m_s), w, dense_gain_limit=0)
        fac_old = CHOLMOD_CHOLESKY(G_old.tocsc())
        lev_old = measurement_leverage(H_sp, inverse_gain_for_bad_data(G_old))

        remove_pos = 75
        lev_woodbury = update_leverage_after_row_removal(lev_old, H_sp, w, remove_pos, fac_old)
        keep = np.delete(np.arange(m_s), remove_pos)
        H_new = H_sp[keep]
        w_new = w[keep]
        G_new, _ = build_normal_equations(H_new, np.zeros(m_s - 1), w_new, dense_gain_limit=0)
        fac_new = CHOLMOD_CHOLESKY(G_new.tocsc())
        lev_new_exact = measurement_leverage(H_new, inverse_gain_for_bad_data(G_new))
        assert lev_woodbury is not None
        assert np.allclose(lev_woodbury, lev_new_exact, rtol=1e-10, atol=1e-11)

        cand = np.array([0, 15, 59, 90, 120], dtype=np.intp)
        lev_cand = exact_leverage_for_candidate_rows(H_new, cand, fac_new)
        assert lev_cand is not None
        assert np.allclose(lev_cand, lev_new_exact[cand], rtol=1e-10, atol=1e-11)

        # keep_shape=True 零权重掩码模式与物理删行模式逐项等价
        lev_woodbury_masked = update_leverage_after_row_removal(
            lev_old, H_sp, w, remove_pos, fac_old, keep_shape=True
        )
        assert lev_woodbury_masked is not None
        assert lev_woodbury_masked.size == m_s
        assert lev_woodbury_masked[remove_pos] == 0.0
        assert np.allclose(lev_woodbury_masked[keep], lev_new_exact, rtol=1e-10, atol=1e-11)


@pytest.mark.parametrize("kind", ["ac", "dc", "hybrid"])
def test_se_masked_weight_bad_data_matches_full_and_array_modes(tmp_path: Path, kind: str):
    """验证零权重掩码与自适应冻结因子在 array 与 full 模式下状态估计与坏数据剔除结果完全一致。"""
    if kind == "ac":
        ef, mf = _generate_ac_case(24, tmp_path, inject_bad=True)
        cls = ACStateEstimator
    elif kind == "dc":
        ef, mf = _generate_dc_case(24, tmp_path, inject_bad=True)
        cls = DCStateEstimator
    else:
        ef, mf = _generate_hybrid_case(16, 12, tmp_path, inject_bad=True)
        cls = HybridStateEstimator

    est_array = cls(e_file=ef, meas_file=mf, parameters=SE_PARAMS, flat_start=True)
    res_array = est_array.run(result_mode="array", remove_bad_data=True, verbose=False)
    est_full = cls(e_file=ef, meas_file=mf, parameters=SE_PARAMS, flat_start=True)
    res_full = est_full.run(result_mode="full", remove_bad_data=True, verbose=False)

    assert res_array is None
    assert isinstance(res_full, SEResult)
    assert est_array.converged is True and est_full.converged is True
    assert est_array.observability_result.observable is True
    assert est_full.observability_result.observable is True
    assert [int(b.measurement.idx) for b in est_array.removed_bad_data] == [
        int(b.measurement.idx) for b in est_full.removed_bad_data
    ]
    assert len(est_array.removed_bad_data) >= 1
    assert len(est_array.bad_items) == 0 and len(est_full.bad_items) == 0
    assert np.allclose(est_array.estimate_result.x, est_full.estimate_result.x, rtol=1e-7, atol=1e-7)
    assert est_array.estimate_result.residual.size == est_full.estimate_result.residual.size
    assert est_array.normalized_residual.size == est_full.normalized_residual.size


def test_se_independent_batch_selection_and_block_woodbury():
    """验证拓扑隔离批量坏数据选择与 Block Woodbury 秩 k 杠杆批量更新的精确性。"""
    from scipy.sparse import csr_matrix
    from secore.se_math import (
        CHOLMOD_CHOLESKY,
        select_independent_bad_data_batch,
        update_leverage_after_batch_removal,
    )

    # 1. 链式图 20 个状态，相邻状态有支路量测相连
    n = 20
    rows = []
    cols = []
    vals = []
    r_id = 0
    # 0..19: 节点电压量测
    for c in range(n):
        rows.append(r_id)
        cols.append(c)
        vals.append(1.0)
        r_id += 1
    # 20..38: 相邻支路量测 (c, c+1)
    for c in range(n - 1):
        rows.extend([r_id, r_id])
        cols.extend([c, c + 1])
        vals.extend([1.0, -1.0])
        r_id += 1
    H_chain = csr_matrix((vals, (rows, cols)), shape=(r_id, n), dtype=np.float64)

    # 候选：节点 0 (rn=20), 节点 1 (1跳冲突, rn=18), 节点 2 (2跳冲突, rn=17),
    #       节点 3 (3跳隔离, rn=16), 节点 10 (远距隔离, rn=15), 节点 16 (低置信度 rn=3.5 < 5.0)
    cand_rows = [0, 1, 2, 3, 10, 16]
    cand_norms = [20.0, 18.0, 17.0, 16.0, 15.0, 3.5]
    chosen = select_independent_bad_data_batch(
        H_chain,
        cand_rows,
        cand_norms,
        threshold=3.0,
        min_batch_norm=5.0,
        max_batch=16,
    )
    assert [cand_rows[i] for i in chosen] == [0, 3, 10]

    # 2. Block Woodbury 秩 k 杠杆批量更新与全矩阵重算精确一致
    if CHOLMOD_CHOLESKY is not None:
        rng = np.random.default_rng(123)
        n_s = 50
        m_s = 130
        H_dense = np.zeros((m_s, n_s), dtype=np.float64)
        for i in range(n_s):
            H_dense[i, i] = 1.0
        for i in range(n_s, m_s):
            a, b = rng.choice(n_s, size=2, replace=False)
            H_dense[i, a] = float(rng.uniform(0.5, 2.0))
            H_dense[i, b] = float(rng.uniform(-2.0, -0.5))
        H_sp = csr_matrix(H_dense)
        w = rng.uniform(10.0, 1000.0, size=m_s)
        G_old, _ = build_normal_equations(H_sp, np.zeros(m_s), w, dense_gain_limit=0)
        fac_old = CHOLMOD_CHOLESKY(G_old.tocsc())
        lev_old = measurement_leverage(H_sp, inverse_gain_for_bad_data(G_old))

        batch_remove = [55, 72, 91, 108, 121]
        lev_batch = update_leverage_after_batch_removal(lev_old, H_sp, w, batch_remove, fac_old, keep_shape=False)
        lev_batch_masked = update_leverage_after_batch_removal(lev_old, H_sp, w, batch_remove, fac_old, keep_shape=True)
        keep = np.ones(m_s, dtype=bool)
        keep[batch_remove] = False
        H_new = H_sp[keep]
        w_new = w[keep]
        G_new, _ = build_normal_equations(H_new, np.zeros(int(keep.sum())), w_new, dense_gain_limit=0)
        lev_exact = measurement_leverage(H_new, inverse_gain_for_bad_data(G_new))

        assert lev_batch is not None and lev_batch_masked is not None
        assert np.allclose(lev_batch, lev_exact, rtol=1e-10, atol=1e-11)
        assert np.all(lev_batch_masked[batch_remove] == 0.0)
        assert np.allclose(lev_batch_masked[keep], lev_exact, rtol=1e-10, atol=1e-11)


def test_se_initial_fast_bad_data_screening_exact_equivalence():
    """验证首轮精准筛查、w==1/u==2 超节点标量直算及宽行杠杆求解与全量精确解等价。"""
    from scipy.sparse import csr_matrix
    from secore.se_math import (
        CHOLMOD_CHOLESKY,
        _measurement_leverage_from_selected_inv,
        _supernodal_selected_inverse_from_cholmod,
        compute_normalized_residuals_for_bad_data,
        screen_initial_bad_data_fast,
    )

    if CHOLMOD_CHOLESKY is None:
        pytest.skip("CHOLMOD unavailable")

    # 构造 12x12 二维网格雅可比（产生大量 w==1, u==2 超节点）并附加 2 条宽行（nnz=20）
    nx, ny = 12, 12
    n_s = nx * ny
    rows, cols, vals = [], [], []
    r_id = 0
    for i in range(n_s):
        rows.append(r_id)
        cols.append(i)
        vals.append(1.0)
        r_id += 1
    for ix in range(nx):
        for iy in range(ny):
            u = ix * ny + iy
            if ix + 1 < nx:
                v = (ix + 1) * ny + iy
                rows.extend([r_id, r_id])
                cols.extend([u, v])
                vals.extend([1.0, -1.0])
                r_id += 1
            if iy + 1 < ny:
                v = ix * ny + (iy + 1)
                rows.extend([r_id, r_id])
                cols.extend([u, v])
                vals.extend([1.0, -1.0])
                r_id += 1
    # 附加 2 条宽行以覆盖 _measurement_leverage_from_selected_inv 的 big_rows CHOLMOD 直算路径
    for offset in (0, 30):
        for k in range(20):
            rows.append(r_id)
            cols.append(offset + k)
            vals.append(0.3 if k % 2 == 0 else -0.25)
        r_id += 1

    m_s = r_id
    H_sp = csr_matrix((vals, (rows, cols)), shape=(m_s, n_s), dtype=np.float64)
    rng = np.random.default_rng(2026)
    w = rng.uniform(50.0, 500.0, size=m_s)
    G, _ = build_normal_equations(H_sp, np.zeros(m_s), w, dense_gain_limit=0)
    fac = CHOLMOD_CHOLESKY(G.tocsc())

    # 1. 验证超节点选元求逆（含 w==1, u==2 标量直算）与宽行杠杆计算和稠密求逆精确一致
    Z_low, P = _supernodal_selected_inverse_from_cholmod(fac)
    assert Z_low is not None and P is not None
    G_inv_dense = np.linalg.inv(G.toarray())
    G_inv_perm = G_inv_dense[np.ix_(P, P)]
    z_coo = Z_low.tocoo()
    assert np.allclose(z_coo.data, G_inv_perm[z_coo.row, z_coo.col], rtol=1e-11, atol=1e-11)

    lev_sel = _measurement_leverage_from_selected_inv(H_sp, Z_low, P, cholmod_factor=fac)
    lev_dense = measurement_leverage(H_sp, G_inv_dense)
    assert lev_sel is not None
    assert np.allclose(lev_sel, lev_dense, rtol=1e-11, atol=1e-11)

    # 2. 验证 screen_initial_bad_data_fast：大偏差坏数据精确一致
    x_true = rng.normal(0.0, 0.1, size=n_s)
    z = H_sp @ x_true + rng.normal(0.0, 1e-4, size=m_s)
    bad_targets = [10, 65, 130, 210, 350]
    for b in bad_targets:
        z[b] += 2.5
    rhs = H_sp.T @ (w * z)
    x_est = np.asarray(fac(rhs), dtype=np.float64)
    res = z - (H_sp @ x_est)

    exact_norm_full, _ = compute_normalized_residuals_for_bad_data(res, w, lev_dense)
    status, hit_rows, hit_norms = screen_initial_bad_data_fast(
        res, H_sp, w, np.zeros(m_s, dtype=bool), fac, threshold=3.0
    )
    assert status == "candidates"
    assert hit_rows is not None and hit_norms is not None
    for b in bad_targets:
        assert b in set(hit_rows.tolist())
    assert np.allclose(hit_norms, exact_norm_full[hit_rows], rtol=1e-10, atol=1e-10)
    assert np.all(np.diff(hit_norms) <= 1e-12)

    # 3. 验证全干净极小残差触发 fast_clean 短路
    res_clean = np.full(m_s, 1e-10, dtype=np.float64)
    st_clean, rows_clean, _ = screen_initial_bad_data_fast(
        res_clean, H_sp, w, np.zeros(m_s, dtype=bool), fac, threshold=3.0
    )
    assert st_clean == "fast_clean"
    assert rows_clean is not None and rows_clean.size == 0

    # 4. 验证含中等噪声时：严格上界候选经精确回代认证干净（fast_clean）或回退 need_full，绝不误报候选
    res_mild = np.clip(rng.normal(0.0, 2.5e-2, size=m_s), -0.08, 0.08)
    st_mild, rows_mild, norms_mild = screen_initial_bad_data_fast(
        res_mild, H_sp, w, np.zeros(m_s, dtype=bool), fac, threshold=3.0
    )
    exact_norm_mild, _ = compute_normalized_residuals_for_bad_data(res_mild, w, lev_dense)
    assert float(np.max(exact_norm_mild)) <= 3.0
    assert st_mild in ("need_full", "fast_clean")
    if st_mild == "need_full":
        assert rows_mild is None and norms_mild is None
    else:
        assert rows_mild is not None and rows_mild.size == 0

    # 5. 验证零误差严格残差上界稀疏认证（少量行触发 ub>3.0，精确回代后全未超阈 -> verified_clean）
    from secore.se_math import _strict_upper_bound_bad_data_cert

    res_sparse = np.full(m_s, 1e-10, dtype=np.float64)
    res_sparse[:20] = 2e-2
    st_cert, rows_cert, ub_cert = _strict_upper_bound_bad_data_cert(
        res_sparse, H_sp, w, np.zeros(m_s, dtype=bool), fac, threshold=3.0
    )
    assert st_cert == "verified_clean"
    assert rows_cert is not None and rows_cert.size == 0
    assert ub_cert is not None and float(ub_cert.max()) <= 3.0


def test_se_large_blind_weak_limit_and_midround_lower_bound_screen():
    """验证大盲区 (>256) 一次性稀疏弱状态检出，以及中间轮大偏移下界精准筛查与终轮回退。"""
    from scipy.sparse import csr_matrix
    from secore.se_math import (
        CHOLMOD_CHOLESKY,
        compute_normalized_residuals_for_bad_data,
        observability_rank_details,
        screen_bad_data_after_removal,
    )

    # 1. 600 状态中 320 个完全盲态，应一次性返回全部 320 个弱状态（不再被 256 截断）
    n_obs_test = 600
    obs_cols = np.arange(0, 280, dtype=np.int32)
    H_blind = csr_matrix(
        (np.ones(obs_cols.size, dtype=np.float64), (np.arange(obs_cols.size), obs_cols)),
        shape=(obs_cols.size, n_obs_test),
    )
    G_blind = (H_blind.T @ H_blind).tocsc()
    rank, deficiency, _, weak_states = observability_rank_details(
        H_blind, n_obs_test, normal_matrix=G_blind, dense_svd_limit=256
    )
    assert rank == 280 and deficiency == 320
    assert len(weak_states) == 320
    assert {idx for idx, _ in weak_states} == set(range(280, 600))

    # 2. 中间轮在 prev_leverage=None 或大 state_delta_inf 下通过下界精确筛出大坏数据，清理后安全回退 need_full
    if CHOLMOD_CHOLESKY is None:
        pytest.skip("CHOLMOD unavailable")
    nx, ny = 12, 12
    n_s = nx * ny
    rows, cols, vals = [], [], []
    r_id = 0
    for i in range(n_s):
        rows.append(r_id)
        cols.append(i)
        vals.append(1.0)
        r_id += 1
    for ix in range(nx):
        for iy in range(ny):
            u = ix * ny + iy
            if ix + 1 < nx:
                rows.extend([r_id, r_id])
                cols.extend([u, (ix + 1) * ny + iy])
                vals.extend([1.0, -1.0])
                r_id += 1
            if iy + 1 < ny:
                rows.extend([r_id, r_id])
                cols.extend([u, ix * ny + (iy + 1)])
                vals.extend([1.0, -1.0])
                r_id += 1
    m_s = r_id
    H_sp = csr_matrix((vals, (rows, cols)), shape=(m_s, n_s), dtype=np.float64)
    rng = np.random.default_rng(2027)
    w = rng.uniform(100.0, 500.0, size=m_s)
    G, _ = build_normal_equations(H_sp, np.zeros(m_s), w, dense_gain_limit=0)
    fac = CHOLMOD_CHOLESKY(G.tocsc())
    lev_exact = measurement_leverage(H_sp, np.linalg.inv(G.toarray()))

    x_true = rng.normal(0.0, 0.1, size=n_s)
    z = H_sp @ x_true + rng.normal(0.0, 1e-4, size=m_s)
    bad_ids = [15, 90, 220, 340]
    for b in bad_ids:
        z[b] += 3.0
    x_est = np.asarray(fac(H_sp.T @ (w * z)), dtype=np.float64)
    res_bad = z - (H_sp @ x_est)
    norm_exact, _ = compute_normalized_residuals_for_bad_data(res_bad, w, lev_exact)

    # prev_leverage=None 且 state_delta_inf=1.0 > max_state_delta 时仍应通过下界筛出全部大坏数据
    st, prop_lev, hit_rows, hit_norms = screen_bad_data_after_removal(
        None,
        H_sp,
        w,
        [0, 1],
        fac,
        res_bad,
        H_sp,
        w,
        np.zeros(m_s, dtype=bool),
        fac,
        threshold=3.0,
        state_delta_inf=1.0,
        active_mask=np.ones(m_s, dtype=bool),
        keep_shape=True,
    )
    assert st == "candidates" and prop_lev is None
    assert hit_rows is not None and hit_norms is not None
    for b in bad_ids:
        assert b in set(hit_rows.tolist())
    assert np.allclose(hit_norms, norm_exact[hit_rows], rtol=1e-10, atol=1e-10)

    # 清除全部大坏数据后，仅余中等随机噪声时：须经精确认证为干净或严格回退 need_full，绝不误报候选
    res_clean_noisy = np.clip(rng.normal(0.0, 2.5e-2, size=m_s), -0.08, 0.08)
    st2, _, hit_rows2, _ = screen_bad_data_after_removal(
        None,
        H_sp,
        w,
        bad_ids,
        fac,
        res_clean_noisy,
        H_sp,
        w,
        np.zeros(m_s, dtype=bool),
        fac,
        threshold=3.0,
        state_delta_inf=1.0,
        active_mask=np.ones(m_s, dtype=bool),
        keep_shape=True,
    )
    assert st2 in ("need_full", "fast_clean", "verified_clean")
    assert hit_rows2 is None or hit_rows2.size == 0


def test_se_no_z22_selected_inverse_and_peak_priority_screening():
    """验证免 Z_22 超节点选元求逆（含宽超节点）与峰值优先坏数据采样的精确性与完整性。"""
    from scipy.sparse import csr_matrix
    from secore.se_math import (
        CHOLMOD_CHOLESKY,
        _measurement_leverage_from_selected_inv,
        _supernodal_selected_inverse_from_cholmod,
        compute_normalized_residuals_for_bad_data,
        screen_initial_bad_data_fast,
    )

    if CHOLMOD_CHOLESKY is None:
        pytest.skip("CHOLMOD unavailable")

    # 1. 构造 20x20 网格（含多列超节点）验证免 Z_22 选元求逆与稠密求逆精确一致
    nx, ny = 20, 20
    n_s = nx * ny
    rows, cols, vals = [], [], []
    r_id = 0
    for i in range(n_s):
        rows.append(r_id)
        cols.append(i)
        vals.append(1.0)
        r_id += 1
    for ix in range(nx):
        for iy in range(ny):
            u = ix * ny + iy
            if ix + 1 < nx:
                v = (ix + 1) * ny + iy
                # 每条支路配 4 条冗余量测以模拟 AC 支路连带陪跑效应
                for sign in (1.0, -1.0, 0.8, -0.8):
                    rows.extend([r_id, r_id])
                    cols.extend([u, v])
                    vals.extend([sign, -sign])
                    r_id += 1
            if iy + 1 < ny:
                v = ix * ny + (iy + 1)
                for sign in (1.0, -1.0):
                    rows.extend([r_id, r_id])
                    cols.extend([u, v])
                    vals.extend([sign, -sign])
                    r_id += 1
    m_s = r_id
    H_sp = csr_matrix((vals, (rows, cols)), shape=(m_s, n_s), dtype=np.float64)
    rng = np.random.default_rng(2028)
    w = rng.uniform(50.0, 300.0, size=m_s)
    G, _ = build_normal_equations(H_sp, np.zeros(m_s), w, dense_gain_limit=0)
    fac = CHOLMOD_CHOLESKY(G.tocsc())

    Z_low, P = _supernodal_selected_inverse_from_cholmod(fac)
    assert Z_low is not None and P is not None
    G_inv_dense = np.linalg.inv(G.toarray())
    G_inv_perm = G_inv_dense[np.ix_(P, P)]
    z_coo = Z_low.tocoo()
    assert np.allclose(z_coo.data, G_inv_perm[z_coo.row, z_coo.col], rtol=1e-11, atol=1e-11)

    lev_sel = _measurement_leverage_from_selected_inv(H_sp, Z_low, P, cholmod_factor=fac)
    lev_dense = measurement_leverage(H_sp, G_inv_dense)
    assert lev_sel is not None
    assert np.allclose(lev_sel, lev_dense, rtol=1e-11, atol=1e-11)

    # 2. 在 40 个分散节点注入强弱不一的大偏差坏数据，连带邻域使触发下界行数远超 max_candidates=90
    #    峰值优先采样应 100% 命中全部 40 个真坏数据，而非被最严重坏数据的陪跑支路挤掉
    bad_nodes = [ix * ny + iy for ix in range(1, nx - 1, 2) for iy in range(1, ny - 1, 4)][:40]
    x_true = rng.normal(0.0, 0.05, size=n_s)
    z = H_sp @ x_true + rng.normal(0.0, 1e-4, size=m_s)
    for k, b in enumerate(bad_nodes):
        # 故意拉大强弱梯度（2.0 ~ 20.0），若不按列去重则强坏数据的连带支路会挤掉弱坏数据
        z[b] += 20.0 if k < 15 else 2.5
    x_est = np.asarray(fac(H_sp.T @ (w * z)), dtype=np.float64)
    res = z - (H_sp @ x_est)
    norm_exact, _ = compute_normalized_residuals_for_bad_data(res, w, lev_dense)

    st, hit_rows, hit_norms = screen_initial_bad_data_fast(
        res, H_sp, w, np.zeros(m_s, dtype=bool), fac, threshold=3.0, max_candidates=90
    )
    assert st == "candidates" and hit_rows is not None and hit_norms is not None
    hit_set = set(hit_rows.tolist())
    for b in bad_nodes:
        assert b in hit_set
    assert np.allclose(hit_norms, norm_exact[hit_rows], rtol=1e-10, atol=1e-10)


def test_se_noisy_grid_woodbury_self_cert_no_spurious_fallback():
    """验证 2%-3% 强噪声大网格下 cand_floor 与 Block Woodbury 实测杠杆误差自检认证不误回退且零漏检。"""
    from scipy.sparse import csr_matrix
    from secore.se_math import (
        CHOLMOD_CHOLESKY,
        compute_normalized_residuals_for_bad_data,
        screen_bad_data_after_removal,
    )

    if CHOLMOD_CHOLESKY is None:
        pytest.skip("CHOLMOD unavailable")

    # 24x24 网格 (n_state=576 > 512)，覆盖大网自动自检认证路径
    nx, ny = 24, 24
    n_s = nx * ny
    rows, cols, vals = [], [], []
    r_id = 0
    for i in range(n_s):
        rows.append(r_id)
        cols.append(i)
        vals.append(1.0)
        r_id += 1
    for ix in range(nx):
        for iy in range(ny):
            u = ix * ny + iy
            if ix + 1 < nx:
                v = (ix + 1) * ny + iy
                for sign in (1.0, -1.0):
                    rows.extend([r_id, r_id])
                    cols.extend([u, v])
                    vals.extend([sign, -sign])
                    r_id += 1
            if iy + 1 < ny:
                v = ix * ny + (iy + 1)
                for sign in (1.0, -1.0):
                    rows.extend([r_id, r_id])
                    cols.extend([u, v])
                    vals.extend([sign, -sign])
                    r_id += 1
    m_s = r_id
    H_sp = csr_matrix((vals, (rows, cols)), shape=(m_s, n_s), dtype=np.float64)
    rng = np.random.default_rng(2029)
    sigma = 0.025
    w = np.full(m_s, 1.0 / (sigma * sigma), dtype=np.float64)
    x_true = rng.normal(0.0, 0.05, size=n_s)
    # 叠加全网 2%~3% 级截断噪声（确保超过 200 条正常量测落在 2.0~3.2 sigma，模拟带噪电网）
    noise = rng.normal(0.0, sigma * 0.9, size=m_s)
    noise = np.clip(noise, -2.5 * sigma, 2.5 * sigma)
    z = H_sp @ x_true + noise

    # 注入 1 条大坏数据 + 1 条远离它的中等坏数据
    bad_strong = 100
    bad_mild = 450
    z[bad_strong] += 12.0 * sigma
    z[bad_mild] += 6.0 * sigma

    G0, _ = build_normal_equations(H_sp, np.zeros(m_s), w, dense_gain_limit=0)
    fac0 = CHOLMOD_CHOLESKY(G0.tocsc())
    lev0 = measurement_leverage(H_sp, np.linalg.inv(G0.toarray()))

    # 1. 剔除 bad_strong 后，Block Woodbury 传播 + 0.85*thr 门限应直接精确命中 bad_mild，不因 2sigma 噪声误回退 need_full
    w1 = w.copy()
    w1[bad_strong] = 0.0
    mask1 = np.ones(m_s, dtype=bool)
    mask1[bad_strong] = False
    G1, _ = build_normal_equations(H_sp, np.zeros(m_s), w1, dense_gain_limit=0)
    fac1 = CHOLMOD_CHOLESKY(G1.tocsc())
    x1 = np.asarray(fac1(H_sp.T @ (w1 * z)), dtype=np.float64)
    res1 = z - (H_sp @ x1)
    lev1_exact = measurement_leverage(H_sp, np.linalg.inv(G1.toarray()))
    norm1_exact, _ = compute_normalized_residuals_for_bad_data(res1, w1, lev1_exact)

    st1, prop_lev1, hit_rows1, hit_norms1 = screen_bad_data_after_removal(
        lev0,
        H_sp,
        w,
        bad_strong,
        fac0,
        res1,
        H_sp,
        w1,
        np.zeros(m_s, dtype=bool),
        fac1,
        threshold=4.0,
        state_delta_inf=0.02,
        active_mask=mask1,
        keep_shape=True,
    )
    assert st1 == "candidates" and prop_lev1 is not None
    assert hit_rows1 is not None and bad_mild in set(hit_rows1.tolist())
    assert np.allclose(hit_norms1, norm1_exact[hit_rows1], rtol=1e-10, atol=1e-10)

    # 2. 再剔除 bad_mild 后，实测杠杆误差自检通过且无剩余坏数据，应直接返回 verified_clean（与全量精确判定一致）
    w2 = w1.copy()
    w2[bad_mild] = 0.0
    mask2 = mask1.copy()
    mask2[bad_mild] = False
    G2, _ = build_normal_equations(H_sp, np.zeros(m_s), w2, dense_gain_limit=0)
    fac2 = CHOLMOD_CHOLESKY(G2.tocsc())
    x2 = np.asarray(fac2(H_sp.T @ (w2 * z)), dtype=np.float64)
    res2 = z - (H_sp @ x2)
    lev2_exact = measurement_leverage(H_sp, np.linalg.inv(G2.toarray()))
    norm2_exact, _ = compute_normalized_residuals_for_bad_data(res2, w2, lev2_exact)
    norm2_exact[~mask2] = 0.0
    assert float(norm2_exact.max()) <= 4.0

    st2, prop_lev2, hit_rows2, norm2_out = screen_bad_data_after_removal(
        prop_lev1,
        H_sp,
        w1,
        bad_mild,
        fac1,
        res2,
        H_sp,
        w2,
        np.zeros(m_s, dtype=bool),
        fac2,
        threshold=4.0,
        state_delta_inf=0.01,
        active_mask=mask2,
        keep_shape=True,
    )
    assert st2 == "verified_clean" and prop_lev2 is not None
    assert hit_rows2 is not None and hit_rows2.size == 0
    assert norm2_out is not None and float(norm2_out[mask2].max()) <= 4.0

    # 3. 验证正定逆向批量 Woodbury（使用删除后 G_new 因子）与全矩阵重算在 1e-11 内精确一致
    from secore.se_math import update_leverage_after_batch_removal

    lev2_rev = update_leverage_after_batch_removal(
        lev0, H_sp, w, [bad_strong, bad_mild], fac2, keep_shape=True, factor_is_post_removal=True
    )
    assert lev2_rev is not None
    assert np.allclose(lev2_rev[mask2], lev2_exact[mask2], rtol=1e-10, atol=1e-11)


def test_se_woodbury_first_step_linear_solve_exact_and_singular_fallback():
    """验证 Exact Block Woodbury 删行后直接线性求解（单行/批量）与重构 G_new 等价，且临界量测安全回退 None。"""
    from scipy.sparse import csr_matrix
    from secore.se_math import CHOLMOD_CHOLESKY, solve_woodbury_after_row_removal

    if CHOLMOD_CHOLESKY is None:
        pytest.skip("CHOLMOD unavailable")

    rng = np.random.default_rng(2030)
    n_s = 60
    m_s = 160
    H_dense = np.zeros((m_s, n_s), dtype=np.float64)
    # 0..59: 节点量测，其中节点 0 仅由行 0 唯一观测（行 0 为临界量测）
    for i in range(n_s):
        H_dense[i, i] = 1.0
    for i in range(n_s, m_s):
        a, b = rng.choice(np.arange(1, n_s), size=2, replace=False)
        H_dense[i, a] = float(rng.uniform(0.5, 2.0))
        H_dense[i, b] = float(rng.uniform(-2.0, -0.5))
    H_sp = csr_matrix(H_dense)
    w = rng.uniform(20.0, 500.0, size=m_s)
    G_old, _ = build_normal_equations(H_sp, np.zeros(m_s), w, dense_gain_limit=0)
    fac_old = CHOLMOD_CHOLESKY(G_old.tocsc())
    rhs = rng.normal(0.0, 1.0, size=n_s)

    # 1. 单行剔除精确等价
    rem1 = [85]
    dx_wb1 = solve_woodbury_after_row_removal(H_sp, w, rem1, rhs, fac_old)
    w1 = w.copy()
    w1[rem1] = 0.0
    G1, _ = build_normal_equations(H_sp, np.zeros(m_s), w1, dense_gain_limit=0)
    dx_ex1 = np.linalg.solve(G1.toarray(), rhs)
    assert dx_wb1 is not None
    assert np.allclose(dx_wb1, dx_ex1, rtol=1e-12, atol=1e-12)

    # 2. 批量 10 行剔除精确等价
    rem10 = [62, 70, 79, 88, 95, 104, 118, 129, 141, 155]
    dx_wb10 = solve_woodbury_after_row_removal(H_sp, w, rem10, rhs, fac_old)
    w10 = w.copy()
    w10[rem10] = 0.0
    G10, _ = build_normal_equations(H_sp, np.zeros(m_s), w10, dense_gain_limit=0)
    dx_ex10 = np.linalg.solve(G10.toarray(), rhs)
    assert dx_wb10 is not None
    assert np.allclose(dx_wb10, dx_ex10, rtol=1e-11, atol=1e-11)

    # 3. 临界量测行 0（删除后系统失观）应安全返回 None 触发标准分解与失观保护
    assert solve_woodbury_after_row_removal(H_sp, w, [0], rhs, fac_old) is None
    assert solve_woodbury_after_row_removal(H_sp, w, [0, 85], rhs, fac_old) is None


def test_se_unanchored_voltage_island_and_cholmod_lm_damping(tmp_path: Path):
    """验证无电压锚定纯功率孤岛检测、CHOLMOD 原生 LM 阻尼不永久禁用及带噪 DC 孤岛平启动稳定收敛。"""
    from scipy.sparse import csc_matrix, csr_matrix
    from secore.se_math import (
        CHOLMOD_ANALYZE_AAT,
        CholmodAAtNormalEquationSolver,
        unanchored_voltage_island_state_indices,
    )

    # 1. 验证 unanchored_voltage_island_state_indices 精准识别无电压锚定孤岛
    # 分量 A: 节点 0-1-2（节点 0 有电压锚点）；分量 B: 节点 3-4-5（纯支路功率互连，无电压锚点）
    H_isl = csr_matrix(
        (
            [1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0],
            ([0, 1, 1, 2, 2, 3, 3, 4, 4], [0, 0, 1, 1, 2, 3, 4, 4, 5]),
        ),
        shape=(5, 6),
        dtype=np.float64,
    )
    unanch = unanchored_voltage_island_state_indices(H_isl, range(6), anchored_voltage_cols=[0])
    assert unanch == [3]

    # 2. 验证 CholmodAAtNormalEquationSolver 奇异时不永久禁用且原生 LM 阻尼正确
    if CHOLMOD_ANALYZE_AAT is not None:
        solver = CholmodAAtNormalEquationSolver(assume_fixed_pattern=False)
        A_sing = csc_matrix(np.array([[1.0, 0.0], [1.0, 0.0]], dtype=np.float64))
        rhs2 = np.array([1.0, 1.0], dtype=np.float64)
        # 无阻尼奇异回退但不永久拉黑 CHOLMOD
        _dx_fb, _ = solver.solve(A_sing, rhs2, damping=0.0)
        assert solver._cholmod_disabled is False
        # 原生 beta LM 阻尼求解精确匹配 (A A^T + beta I)^-1 rhs
        dx_lm, _ = solver.solve(A_sing, rhs2, damping=1e-2)
        expected_lm = np.linalg.solve(A_sing.toarray() @ A_sing.toarray().T + 1e-2 * np.eye(2), rhs2)
        assert np.allclose(dx_lm, expected_lm, rtol=1e-11, atol=1e-11)
        assert solver._cholmod_disabled is False
        # 紧接着健康矩阵仍正常走 CHOLMOD
        A_ok = csc_matrix(np.eye(2, dtype=np.float64))
        dx_ok, _ = solver.solve(A_ok, rhs2, damping=0.0)
        assert np.allclose(dx_ok, rhs2, rtol=1e-12, atol=1e-12)
        assert solver.last_cholmod_factor is not None

    # 3. 构造含 2x2 无电压锚定纯功率孤岛 + 反号噪声支路量测的 DC 算例，验证平启动稳定收敛于物理上支
    dc_e = tmp_path / "dc_unanchored_island.e"
    dc_m = tmp_path / "dc_unanchored_island.meas"
    dc_e.write_text(
        "\n".join(
            [
                "<Model>",
                "@ p_base u_unit p_unit i_unit",
                "# 100.0 kV MW kA",
                "</Model>",
                "<DCNode>",
                "@ idx name vbase voltage isl run_stat",
                "# 1 b1 400.0 400.0 1 1",
                "# 2 b2 400.0 400.0 1 1",
                "# 3 b3 400.0 400.0 1 1",
                "# 4 b4 400.0 400.0 1 1",
                "# 5 b5 400.0 400.0 1 1",
                "# 6 b6 400.0 400.0 1 1",
                "</DCNode>",
                "<DCBranch>",
                "@ idx name i_node j_node r run_stat",
                "# 1 br12 1 2 0.01 1",
                "# 2 br23 2 3 0.01 1",
                "# 3 br34 3 4 0.01 1",
                "# 4 br45 4 5 0.01 1",
                "# 5 br56 5 6 0.01 1",
                "# 6 br63 6 3 0.01 1",
                "</DCBranch>",
                "<DCGenerator>",
                "@ idx name node control_type p_set v_set droop_k run_stat",
                "# 1 g1 1 V 0.0 400.0 0.0 1",
                "</DCGenerator>",
                "<DCLoad>",
                "@ idx name node pbase pv0 pv1 pv2 run_stat",
                "# 1 l1 2 0.1 1.0 0.0 0.0 1",
                "</DCLoad>",
            ]
        )
        + "\n",
        encoding="utf8",
    )
    # 节点 1,2 有效；br23 缺测使 {3,4,5,6} 成为纯支路功率且带反号噪声的无电压锚定孤岛
    dc_m.write_text(
        "\n".join(
            [
                "<Measurement>",
                "@ idx name dev_type dev_name meas_type weight valid value",
                "# 1 m1 DCNode b1 V 1600.0 1 400.0",
                "# 2 m2 DCNode b2 V 1600.0 1 399.8",
                "# 3 m3 DCBranch br12 P_FROM 4000.0 1 0.1",
                "# 4 m4 DCBranch br34 P_FROM 4000.0 1 -0.6",
                "# 5 m5 DCBranch br34 P_TO 4000.0 1 0.75",
                "# 6 m6 DCBranch br45 P_FROM 4000.0 1 -0.5",
                "# 7 m7 DCBranch br56 P_FROM 4000.0 1 0.6",
                "# 8 m8 DCBranch br63 P_FROM 4000.0 1 -0.55",
                "# 9 m9 DCBranch br63 P_TO 4000.0 1 0.65",
                "</Measurement>",
            ]
        )
        + "\n",
        encoding="utf8",
    )
    est = DCStateEstimator(e_file=dc_e, meas_file=dc_m, parameters=SE_PARAMS, flat_start=True)
    res = est.estimate(verbose=False)
    assert res.converged is True
    assert float(res.x[: est.n_voltage].min()) > 0.8


def test_se_direct_strong_peaks_and_coarse_early_stop_equivalence(tmp_path: Path, monkeypatch):
    """验证强下界局部主导峰值免 CHOLMOD 回代、1 跳竞争对手强制精确回代及粗收敛早停终轮精确等价。"""
    from scipy.sparse import csr_matrix
    import secore.se_math as se_math_mod
    from secore.se_math import (
        CHOLMOD_CHOLESKY,
        compute_normalized_residuals_for_bad_data,
        screen_initial_bad_data_fast,
    )

    if CHOLMOD_CHOLESKY is None:
        pytest.skip("CHOLMOD unavailable")

    # 1. 构造 10x10 网格雅可比
    nx, ny = 10, 10
    n_s = nx * ny
    rows, cols, vals = [], [], []
    r_id = 0
    for i in range(n_s):
        rows.append(r_id)
        cols.append(i)
        vals.append(1.0)
        r_id += 1
    for ix in range(nx):
        for iy in range(ny):
            u = ix * ny + iy
            if ix + 1 < nx:
                v = (ix + 1) * ny + iy
                rows.extend([r_id, r_id])
                cols.extend([u, v])
                vals.extend([1.0, -1.0])
                r_id += 1
            if iy + 1 < ny:
                v = ix * ny + (iy + 1)
                rows.extend([r_id, r_id])
                cols.extend([u, v])
                vals.extend([1.0, -1.0])
                r_id += 1
    m_s = r_id
    H_sp = csr_matrix((vals, (rows, cols)), shape=(m_s, n_s), dtype=np.float64)
    w = np.full(m_s, 100.0, dtype=np.float64)
    G, _ = build_normal_equations(H_sp, np.zeros(m_s), w, dense_gain_limit=0)
    fac = CHOLMOD_CHOLESKY(G.tocsc())
    lev_dense = measurement_leverage(H_sp, np.linalg.inv(G.toarray()))

    # 监控 exact_leverage_for_candidate_rows 调用次数与入参
    call_records = []
    orig_exact_lev = se_math_mod.exact_leverage_for_candidate_rows

    def _spy_exact_lev(H_arg, cand_arg, fac_arg, *args, **kwargs):
        call_records.append(np.asarray(cand_arg, dtype=np.intp).copy())
        return orig_exact_lev(H_arg, cand_arg, fac_arg, *args, **kwargs)

    monkeypatch.setattr(se_math_mod, "exact_leverage_for_candidate_rows", _spy_exact_lev)

    # 场景 A：5 个彼此远离的孤立强峰值 + 1 条大残差伪量测 -> 直通强峰值统一经 1 次批量精确回代核验临界量测保护、伪量测被排除
    res_iso = np.full(m_s, 1e-4, dtype=np.float64)
    iso_rows = [0, 25, 55, 78, 99]
    for r in iso_rows:
        res_iso[r] = 2.0  # lb = 20.0 >= 8.0
    pseudo_row = 44
    res_iso[pseudo_row] = 5.0  # 伪量测即便下界 50 也应被排除
    is_pseudo = np.zeros(m_s, dtype=bool)
    is_pseudo[pseudo_row] = True

    st_a, rows_a, norms_a = screen_initial_bad_data_fast(
        res_iso,
        H_sp,
        w,
        is_pseudo,
        fac,
        threshold=4.0,
        skip_upper_cert=True,
        allow_direct_strong_peaks=True,
    )
    assert st_a == "candidates"
    assert len(call_records) == 1  # 直通强峰值合并为单次批量回代
    assert set(call_records[0].tolist()) == set(iso_rows)
    assert set(rows_a.tolist()) == set(iso_rows)
    assert pseudo_row not in set(rows_a.tolist())
    exact_a, _ = compute_normalized_residuals_for_bad_data(res_iso, w, lev_dense, is_pseudo=is_pseudo)
    # 核验后返回精确 r_N（不小于保守严格下界 8.0）
    assert np.allclose(norms_a, exact_a[rows_a], rtol=1e-10, atol=1e-10)
    assert np.all(norms_a >= 8.0)

    # 场景 B：相邻 1 跳竞争对手 (节点 11 与 12 共享支路，lb 接近 15.0 vs 14.0 -> 14 > 0.6*15)
    # 必须触发精确回代以精确比较二者 r_N；远处孤立强峰值 88 合并到同一次回代批次核验
    res_comp = np.full(m_s, 1e-4, dtype=np.float64)
    res_comp[11] = 1.5   # lb = 15.0
    res_comp[12] = 1.4   # lb = 14.0 > 0.6 * 15.0（1 跳竞争对手）
    res_comp[88] = 2.5   # lb = 25.0（远距孤立强峰值）
    call_records.clear()
    st_b, rows_b, norms_b = screen_initial_bad_data_fast(
        res_comp,
        H_sp,
        w,
        np.zeros(m_s, dtype=bool),
        fac,
        threshold=4.0,
        skip_upper_cert=True,
        allow_direct_strong_peaks=True,
    )
    assert st_b == "candidates"
    assert len(call_records) == 1
    queried_set = set(call_records[0].tolist())
    assert 11 in queried_set and 12 in queried_set
    assert 88 in queried_set  # 直通强峰值与竞争对并入同一次回代核验
    assert {11, 12, 88}.issubset(set(rows_b.tolist()))
    exact_b, _ = compute_normalized_residuals_for_bad_data(res_comp, w, lev_dense)
    norm_map_b = dict(zip(rows_b.tolist(), norms_b.tolist()))
    assert np.isclose(norm_map_b[11], exact_b[11], rtol=1e-10, atol=1e-10)
    assert np.isclose(norm_map_b[12], exact_b[12], rtol=1e-10, atol=1e-10)
    assert np.isclose(norm_map_b[88], exact_b[88], rtol=1e-10, atol=1e-10)

    # 2. 验证 AC estimate() 粗收敛早停机制：干净场景绝不误触发，多坏数据场景触发后精算与无粗停完全等价
    ac_e, ac_m = _generate_ac_case(18, tmp_path, seed=2031, inject_bad=False)
    ac_est = ACStateEstimator(e_file=ac_e, meas_file=ac_m, parameters=SE_PARAMS, flat_start=True)
    ac_est_ref = ACStateEstimator(e_file=ac_e, meas_file=ac_m, parameters=SE_PARAMS, flat_start=True)
    res_exact_ac = ac_est_ref.estimate(verbose=False)
    assert res_exact_ac.converged is True
    assert not getattr(res_exact_ac, "_coarse_stopped", False)
    res_clean_coarse = ac_est.estimate(verbose=False, _coarse_bad_data_threshold=4.0)
    assert res_clean_coarse.converged is True
    assert not getattr(res_clean_coarse, "_coarse_stopped", False)
    assert np.allclose(res_clean_coarse.x, res_exact_ac.x, rtol=1e-12, atol=1e-12)

    # 验证带 12 处大坏数据时，粗收敛早停在 iter>=3 安全停止，且热启动补精算与直接精算完全等价
    base_plan_tables = ac_est._active_measurement_plan_tables_ref()
    base_table = ac_est._common_measurement_plan_table(base_plan_tables).table
    orig_vals = base_table.value.copy()
    try:
        # 注入 12 条显性大坏数据
        step_stride = max(1, int(base_table.value.size) // 14)
        for k in range(12):
            idx_k = (k + 1) * step_stride
            if idx_k < base_table.value.size:
                base_table.value[idx_k] += 0.35
        res_bad_exact = ac_est.estimate(base_plan_tables, verbose=False)
        res_bad_coarse = ac_est.estimate(base_plan_tables, verbose=False, _coarse_bad_data_threshold=4.0)
        assert res_bad_exact.converged is True
        if getattr(res_bad_coarse, "_coarse_stopped", False):
            assert res_bad_coarse.iterations <= res_bad_exact.iterations
            res_bad_refined = ac_est.estimate(base_plan_tables, x0=res_bad_coarse.x, verbose=False)
            assert res_bad_refined.converged is True
            assert np.allclose(res_bad_refined.x, res_bad_exact.x, rtol=1e-6, atol=1e-6)
        else:
            assert res_bad_coarse.converged is True
            assert np.allclose(res_bad_coarse.x, res_bad_exact.x, rtol=1e-6, atol=1e-6)
    finally:
        base_table.value[:] = orig_vals


def test_se_cholesky_L_selected_inv_spmm_backfill_and_medium_skip(monkeypatch):
    """验证 factor.L() 超节点选元求逆、半矩阵 Z_sub SpMM 杠杆（含缺失补齐）及 >=32 强峰值跳过中等下界回代。"""
    from scipy.sparse import csc_matrix, csr_matrix
    import secore.se_math as se_math_mod
    from secore.se_math import (
        CHOLMOD_CHOLESKY,
        _measurement_leverage_from_selected_inv,
        _supernodal_selected_inverse_from_cholmod,
        screen_initial_bad_data_fast,
    )

    if CHOLMOD_CHOLESKY is None:
        pytest.skip("CHOLMOD unavailable")

    # 1. 构造 16x16 二维网格（256 状态），包含 4 元/8 元宽行与显式零元，验证 L() 选元求逆与 SpMM 杠杆精确性
    nx, ny = 16, 16
    n_s = nx * ny
    rows, cols, vals = [], [], []
    r_id = 0
    for i in range(n_s):
        rows.append(r_id)
        cols.append(i)
        vals.append(1.0)
        r_id += 1
    for ix in range(nx):
        for iy in range(ny):
            u = ix * ny + iy
            if ix + 1 < nx:
                v = (ix + 1) * ny + iy
                rows.extend([r_id, r_id])
                cols.extend([u, v])
                vals.extend([1.0, -1.0])
                r_id += 1
            if iy + 1 < ny:
                v = ix * ny + (iy + 1)
                rows.extend([r_id, r_id])
                cols.extend([u, v])
                vals.extend([1.0, -1.0])
                r_id += 1
    # 附加 8 元星形功率平衡行（含显式 0.0 项测试）
    for ix in range(1, nx - 1, 2):
        for iy in range(1, ny - 1, 2):
            c = ix * ny + iy
            nbrs = [c, c - 1, c + 1, c - ny, c + ny, c - ny - 1, c + ny + 1]
            for k, col_id in enumerate(nbrs):
                rows.append(r_id)
                cols.append(col_id)
                vals.append(0.0 if k == len(nbrs) - 1 else (1.5 if k == 0 else -0.3))
            r_id += 1
    m_s = r_id
    H_sp = csr_matrix((vals, (rows, cols)), shape=(m_s, n_s), dtype=np.float64)
    rng = np.random.default_rng(2032)
    w = rng.uniform(50.0, 400.0, size=m_s)
    G, _ = build_normal_equations(H_sp, np.zeros(m_s), w, dense_gain_limit=0)
    fac = CHOLMOD_CHOLESKY(G.tocsc())

    Z_low, P = _supernodal_selected_inverse_from_cholmod(fac)
    assert Z_low is not None and P is not None
    G_inv_dense = np.linalg.inv(G.toarray())
    G_inv_perm = G_inv_dense[np.ix_(P, P)]
    z_coo = Z_low.tocoo()
    assert np.allclose(z_coo.data, G_inv_perm[z_coo.row, z_coo.col], rtol=1e-11, atol=1e-11)

    lev_dense = measurement_leverage(H_sp, G_inv_dense)
    lev_spmm = _measurement_leverage_from_selected_inv(H_sp, Z_low, P, cholmod_factor=fac, _force_spmm=True)
    assert lev_spmm is not None
    assert np.allclose(lev_spmm, lev_dense, rtol=1e-11, atol=1e-11)

    # 人工抹去 Z_low 中 3 个严格下三角非零元以模拟数值抵消缺失，验证 SpMM 路径 CHOLMOD 补齐精确一致
    z_coo2 = Z_low.tocoo()
    strict_lower = np.flatnonzero(z_coo2.row > z_coo2.col)
    drop_idx = set(strict_lower[:3].tolist())
    keep_mask = np.array([i not in drop_idx for i in range(z_coo2.nnz)], dtype=bool)
    Z_dropped = csc_matrix(
        (z_coo2.data[keep_mask], (z_coo2.row[keep_mask], z_coo2.col[keep_mask])),
        shape=Z_low.shape,
    )
    Z_dropped.sort_indices()
    lev_backfill = _measurement_leverage_from_selected_inv(H_sp, Z_dropped, P, cholmod_factor=fac, _force_spmm=True)
    assert lev_backfill is not None
    assert np.allclose(lev_backfill, lev_dense, rtol=1e-11, atol=1e-11)

    # 2. 验证 40 个强主导峰值 + 15 个中等下界行并存时：40 个强峰值免回代，仅 15 个中等下界行进入精确回代且无遗漏
    call_records = []
    orig_exact_lev = se_math_mod.exact_leverage_for_candidate_rows

    def _spy_exact_lev(H_arg, cand_arg, fac_arg, *args, **kwargs):
        call_records.append(np.asarray(cand_arg, dtype=np.intp).copy())
        return orig_exact_lev(H_arg, cand_arg, fac_arg, *args, **kwargs)

    monkeypatch.setattr(se_math_mod, "exact_leverage_for_candidate_rows", _spy_exact_lev)

    # 每个状态配置 2 条冗余量测（单量测对角结构会使全部量测成为不可辨识的临界量测）
    H_iso = csr_matrix(
        (np.ones(2 * n_s, dtype=np.float64), (np.arange(2 * n_s), np.tile(np.arange(n_s), 2))),
        shape=(2 * n_s, n_s),
    )
    m_iso = 2 * n_s
    w_iso = np.full(m_iso, 100.0, dtype=np.float64)
    G_iso, _ = build_normal_equations(H_iso, np.zeros(m_iso), w_iso, dense_gain_limit=0)
    fac_iso = CHOLMOD_CHOLESKY(G_iso.tocsc())
    res_many = np.full(m_iso, 1e-4, dtype=np.float64)
    strong_ids = list(range(0, 40))
    medium_ids = list(range(100, 115))
    res_many[strong_ids] = 1.5  # lb = 15.0 >= 8.0
    res_many[medium_ids] = 0.5  # lb = 5.0 (4.0 < lb < 8.0)

    st_m, rows_m, norms_m = screen_initial_bad_data_fast(
        res_many,
        H_iso,
        w_iso,
        np.zeros(m_iso, dtype=bool),
        fac_iso,
        threshold=4.0,
        skip_upper_cert=True,
        allow_direct_strong_peaks=True,
    )
    assert st_m == "candidates"
    assert len(call_records) == 1  # 强峰值核验与中等下界行合并为单次批量回代
    assert set(medium_ids).issubset(set(call_records[0].tolist()))
    assert set(strong_ids).issubset(set(rows_m.tolist()))
    assert set(medium_ids).issubset(set(rows_m.tolist()))


def test_se_4hop_batch_woodbury_solver_and_pseudo_moved_exemption():
    """验证 >=4 跳隔离批删、WoodburyRemovalSolver 多步复用精确性及纯伪量测盲节点位移豁免 moved_cols。"""
    from scipy.sparse import csr_matrix
    from secore.se_math import (
        CHOLMOD_CHOLESKY,
        screen_bad_data_after_removal,
        select_independent_bad_data_batch,
        solve_woodbury_after_row_removal,
    )

    # 1. 链式图 15 状态：测试 min_hops=4 严格封锁距离 1/2/3 跳的节点，仅放行距离 >=4 跳的节点
    n = 15
    rows, cols, vals = [], [], []
    r_id = 0
    for c in range(n):
        rows.append(r_id)
        cols.append(c)
        vals.append(1.0)
        r_id += 1
    for c in range(n - 1):
        rows.extend([r_id, r_id])
        cols.extend([c, c + 1])
        vals.extend([1.0, -1.0])
        r_id += 1
    H_chain = csr_matrix((vals, (rows, cols)), shape=(r_id, n), dtype=np.float64)
    cands = [0, 3, 4, 8, 11]
    norms = [4.9, 4.8, 4.7, 4.6, 4.5]
    chosen_3 = select_independent_bad_data_batch(H_chain, cands, norms, threshold=4.0, min_batch_norm=4.0, min_hops=3)
    chosen_4 = select_independent_bad_data_batch(H_chain, cands, norms, threshold=4.0, min_batch_norm=4.0, min_hops=4)
    assert [cands[i] for i in chosen_3] == [0, 3, 8, 11]
    assert [cands[i] for i in chosen_4] == [0, 4, 8]  # 3 跳的 3 和 11(距8仅3跳)均被 4 跳策略封锁

    if CHOLMOD_CHOLESKY is None:
        pytest.skip("CHOLMOD unavailable")

    # 2. 验证 WoodburyRemovalSolver 单行与批量多步复用精确等价于重构 G_new
    rng = np.random.default_rng(2033)
    n_s = 60
    m_s = 160
    H_dense = np.zeros((m_s, n_s), dtype=np.float64)
    for i in range(n_s):
        H_dense[i, i] = 1.0
    for i in range(n_s, m_s):
        a, b = rng.choice(n_s, size=2, replace=False)
        H_dense[i, a] = float(rng.uniform(0.5, 2.0))
        H_dense[i, b] = float(rng.uniform(-2.0, -0.5))
    H_sp = csr_matrix(H_dense)
    w = rng.uniform(50.0, 400.0, size=m_s)
    G_old, _ = build_normal_equations(H_sp, np.zeros(m_s), w, dense_gain_limit=0)
    fac_old = CHOLMOD_CHOLESKY(G_old.tocsc())

    for rem_rows in ([80], [70, 82, 95, 110, 140]):
        w_new = w.copy()
        w_new[rem_rows] = 0.0
        G_new, _ = build_normal_equations(H_sp, np.zeros(m_s), w_new, dense_gain_limit=0)
        G_new_dense = G_new.toarray()
        rhs1 = rng.normal(0.0, 1.0, size=n_s)
        rhs2 = rng.normal(0.0, 1.0, size=n_s)
        dx1, wb_solver = solve_woodbury_after_row_removal(H_sp, w, rem_rows, rhs1, fac_old, return_solver=True)
        assert dx1 is not None and wb_solver is not None
        dx2 = wb_solver.solve(rhs2)
        assert dx2 is not None
        assert np.allclose(dx1, np.linalg.solve(G_new_dense, rhs1), rtol=1e-11, atol=1e-11)
        assert np.allclose(dx2, np.linalg.solve(G_new_dense, rhs2), rtol=1e-11, atol=1e-11)

    # 3. 验证纯伪量测盲节点状态列发生 >0.3 大位移（数量=100 > 64）时，不误触发 local_only_shift=False 回退
    n_real = 450
    n_blind = 100
    n_tot = n_real + n_blind  # 550 > 512 触发大网自检
    r_rows, r_cols, r_vals = [], [], []
    rid = 0
    for i in range(n_real):
        r_rows.append(rid); r_cols.append(i); r_vals.append(1.0); rid += 1
        if i + 1 < n_real:
            r_rows.extend([rid, rid]); r_cols.extend([i, i + 1]); r_vals.extend([1.0, -1.0]); rid += 1
    n_real_meas = rid
    # 100 个纯伪量测盲节点（不连接任何真实量测）
    for i in range(n_real, n_tot):
        r_rows.append(rid); r_cols.append(i); r_vals.append(1.0); rid += 1
    m_tot = rid
    H_mix = csr_matrix((r_vals, (r_rows, r_cols)), shape=(m_tot, n_tot), dtype=np.float64)
    w_mix = np.full(m_tot, 100.0, dtype=np.float64)
    w_mix[n_real_meas:] = 1e-3
    is_pseudo_mix = np.zeros(m_tot, dtype=bool)
    is_pseudo_mix[n_real_meas:] = True

    G_m0, _ = build_normal_equations(H_mix, np.zeros(m_tot), w_mix, dense_gain_limit=0)
    fac_m0 = CHOLMOD_CHOLESKY(G_m0.tocsc())
    lev_m0 = measurement_leverage(H_mix, np.linalg.inv(G_m0.toarray()))

    rem_r = 10
    w_m1 = w_mix.copy()
    w_m1[rem_r] = 0.0
    mask_m1 = np.ones(m_tot, dtype=bool)
    mask_m1[rem_r] = False
    G_m1, _ = build_normal_equations(H_mix, np.zeros(m_tot), w_m1, dense_gain_limit=0)
    fac_m1 = CHOLMOD_CHOLESKY(G_m1.tocsc())
    res_clean = rng.normal(0.0, 0.05, size=m_tot)  # 约 0.5 sigma，无坏数据
    res_clean[rem_r] = 0.0

    # 100 个纯伪量测盲节点全部位移 0.35（>0.25 且数量 100 > 64），真实节点仅微动 1e-4
    dx_vec = np.full(n_tot, 1e-4, dtype=np.float64)
    dx_vec[n_real:] = 0.35
    st, prop_l, hit_r, _ = screen_bad_data_after_removal(
        lev_m0,
        H_mix,
        w_mix,
        rem_r,
        fac_m0,
        res_clean,
        H_mix,
        w_m1,
        is_pseudo_mix,
        fac_m1,
        threshold=4.0,
        state_delta_inf=0.35,
        state_delta_vec=dx_vec,
        active_mask=mask_m1,
        keep_shape=True,
    )
    # 严格上界稀疏认证短路时不传播杠杆率（prop_l 可为 None），关键是不得因盲节点大位移误判或回退
    assert st == "verified_clean" and hit_r is not None and hit_r.size == 0
    assert prop_l is None or prop_l.size == m_tot


def test_se_p2_woodbury_callable_deferred_anchor_and_high_blind_moved_rows(tmp_path):
    """验证 WoodburyRemovalSolver 多右端 __call__、延迟因子防近似终止与高盲区 moved_rows 伪量测过滤。"""
    from scipy.sparse import csr_matrix
    from secore.se_math import (
        CHOLMOD_CHOLESKY,
        build_normal_equations,
        exact_leverage_for_candidate_rows,
        measurement_leverage,
        screen_bad_data_after_removal,
        solve_woodbury_after_row_removal,
        update_leverage_after_row_removal,
    )

    if CHOLMOD_CHOLESKY is None:
        pytest.skip("CHOLMOD unavailable")

    rng = np.random.default_rng(2034)
    n_s = 80
    m_s = 220
    H_dense = np.zeros((m_s, n_s), dtype=np.float64)
    for i in range(n_s):
        H_dense[i, i] = 1.0
    for i in range(n_s, m_s):
        a, b = rng.choice(n_s, size=2, replace=False)
        H_dense[i, a] = float(rng.uniform(0.6, 1.8))
        H_dense[i, b] = float(rng.uniform(-1.8, -0.6))
    H_sp = csr_matrix(H_dense)
    w = rng.uniform(50.0, 300.0, size=m_s)
    G_old, _ = build_normal_equations(H_sp, np.zeros(m_s), w, dense_gain_limit=0)
    fac_old = CHOLMOD_CHOLESKY(G_old.tocsc())
    lev_old = measurement_leverage(H_sp, np.linalg.inv(G_old.toarray()))

    for rem_rows in ([95], [95, 112, 130, 155]):
        w_new = w.copy()
        w_new[rem_rows] = 0.0
        G_new, _ = build_normal_equations(H_sp, np.zeros(m_s), w_new, dense_gain_limit=0)
        G_new_dense = G_new.toarray()
        G_new_inv = np.linalg.inv(G_new_dense)
        rhs_1d = rng.normal(0.0, 1.0, size=n_s)
        dx1, wb_solver = solve_woodbury_after_row_removal(H_sp, w, rem_rows, rhs_1d, fac_old, return_solver=True)
        assert dx1 is not None and wb_solver is not None and getattr(wb_solver, "is_woodbury_solver", False)
        # 1. 多右端 2D __call__ 与精确线性求解一致
        rhs_2d = rng.normal(0.0, 1.0, size=(n_s, 7))
        sol_2d = wb_solver(rhs_2d)
        assert sol_2d.shape == (n_s, 7)
        assert np.allclose(sol_2d, np.linalg.solve(G_new_dense, rhs_2d), rtol=1e-11, atol=1e-11)
        # 2. exact_leverage_for_candidate_rows 无缝兼容 wb_solver
        cand_idx = np.array([0, 10, 85, 140, 205], dtype=np.intp)
        lev_wb = exact_leverage_for_candidate_rows(H_sp, cand_idx, wb_solver)
        lev_exact_all = measurement_leverage(H_sp, G_new_inv)
        assert lev_wb is not None
        assert np.allclose(lev_wb, lev_exact_all[cand_idx], rtol=1e-11, atol=1e-11)
        if len(rem_rows) == 1:
            prop_lev = update_leverage_after_row_removal(
                lev_old, H_sp, w, rem_rows[0], wb_solver, keep_shape=True, factor_is_post_removal=True
            )
            assert prop_lev is not None
            keep_m = np.ones(m_s, dtype=bool)
            keep_m[rem_rows[0]] = False
            assert np.allclose(prop_lev[keep_m], lev_exact_all[keep_m], rtol=1e-10, atol=1e-10)

    # 3. 延迟 Woodbury 因子在 screen_bad_data_after_removal 中：有坏数据时返回 candidates，无坏数据时绝不近似 verified_clean
    rem_r = 95
    w_1 = w.copy()
    w_1[rem_r] = 0.0
    mask_1 = np.ones(m_s, dtype=bool)
    mask_1[rem_r] = False
    _, wb_1 = solve_woodbury_after_row_removal(H_sp, w, [rem_r], np.ones(n_s), fac_old, return_solver=True)
    res_bad = np.full(m_s, 1e-4, dtype=np.float64)
    res_bad[rem_r] = 0.0
    res_bad[120] = 0.8  # 强坏数据
    st_cand, _, hit_cand, _ = screen_bad_data_after_removal(
        lev_old, H_sp, w, rem_r, fac_old, res_bad, H_sp, w_1, np.zeros(m_s, dtype=bool), wb_1, threshold=4.0,
        active_mask=mask_1, keep_shape=True, allow_fast_final_verify=True,
    )
    assert st_cand == "candidates" and hit_cand is not None and 120 in hit_cand.tolist()

    w_1_safe = np.where(w_1 > 0.0, w_1, 1.0)
    G_1, _ = build_normal_equations(H_sp, np.zeros(m_s), w_1, dense_gain_limit=0)
    lev_1 = measurement_leverage(H_sp, np.linalg.inv(G_1.toarray()))
    omega_1 = np.maximum(1.0 / w_1_safe - lev_1, 1e-12)
    res_quiet = 1.5 * np.sqrt(omega_1)
    res_quiet[rem_r] = 0.0
    st_clean, _, _, _ = screen_bad_data_after_removal(
        lev_old, H_sp, w, rem_r, fac_old, res_quiet, H_sp, w_1, np.zeros(m_s, dtype=bool), wb_1, threshold=4.0,
        active_mask=mask_1, keep_shape=True, allow_fast_final_verify=True,
    )
    assert st_clean == "need_full"

    # 4. 用 80 节点 AC 端到端多坏数据（n_state > 128，实际触发 CHOLMOD AAt 与跨轮持久锚点延迟 Woodbury 刷新）
    ac_e, ac_m = _generate_ac_case(80, tmp_path, seed=2035, inject_bad=False)
    ac_est = ACStateEstimator(e_file=ac_e, meas_file=ac_m, parameters=SE_PARAMS, flat_start=True)
    base_plan_tables = ac_est._active_measurement_plan_tables_ref()
    base_table = ac_est._common_measurement_plan_table(base_plan_tables).table
    orig_vals = base_table.value.copy()
    orig_active_z = ac_est.active_z.copy()
    try:
        # 在同一局部区域连续注入 3 条耦合坏数据，迫使走多轮连续单删并触发跨轮持久锚点 Woodbury 延迟刷新
        for pos in (20, 21, 22):
            if pos < base_table.value.size:
                base_table.value[pos] += 0.35
                ac_est.active_z[pos] += 0.35
        res_rm, removed = ac_est.estimate_with_bad_data_removal(threshold=4.0, max_remove=50)
        assert res_rm.converged is True
        assert len(removed) >= 3
        rem_after, _ = ac_est.identify_bad_data(res_rm, threshold=4.0)
        assert len(rem_after) == 0
    finally:
        base_table.value[:] = orig_vals
        ac_est.active_z[:] = orig_active_z


def test_se_small_scale_structural_rank_no_svd_and_cholmod_eye_leverage(monkeypatch):
    """验证小规模稀疏结构缺秩零 SVD 一次定位、数值缺秩 SVD 兜底与小矩阵 cholmod_factor(I) 精确杠杆。"""
    from scipy.sparse import csr_matrix
    from secore.se_math import (
        CHOLMOD_CHOLESKY,
        build_normal_equations,
        measurement_leverage,
        measurement_leverage_for_bad_data,
        observability_rank_details,
    )

    # 1. 100 状态稀疏矩阵缺失 35 个盲节点：应一次性定位全部 35 个弱状态，绝不调用稠密 SVD
    n_small = 100
    blind_cols = set(range(10, 45))
    rows, cols, vals = [], [], []
    rid = 0
    for c in range(n_small):
        if c not in blind_cols:
            rows.append(rid); cols.append(c); vals.append(1.0); rid += 1
    H_blind = csr_matrix((vals, (rows, cols)), shape=(rid, n_small), dtype=np.float64)

    orig_svd = np.linalg.svd
    svd_calls = []
    def tracked_svd(*args, **kwargs):
        svd_calls.append(1)
        return orig_svd(*args, **kwargs)
    monkeypatch.setattr(np.linalg, "svd", tracked_svd)

    rank_b, def_b, _, weak_b = observability_rank_details(H_blind, n_small)
    assert len(svd_calls) == 0
    assert def_b == len(blind_cols)
    assert rank_b == n_small - len(blind_cols)
    assert {idx for idx, _ in weak_b} == blind_cols

    # 2. 结构满匹配但数值共线（列 0 与列 1 完全成比例）：应安全回退稠密 SVD 准确检出 deficiency=1
    H_num = np.eye(12, dtype=np.float64)
    H_num[:, 1] = 2.0 * H_num[:, 0]
    H_num[1, 1] = 0.0
    H_num_sp = csr_matrix(np.vstack([H_num, H_num[0:1, :]]))
    # 第 1 行改回让结构满匹配但数值线性相关：row0=[1,2,0..], row1=[2,4,0..]
    H_collinear = np.eye(12, dtype=np.float64)
    H_collinear[0, 0] = 1.0; H_collinear[0, 1] = 2.0
    H_collinear[1, 0] = 2.0; H_collinear[1, 1] = 4.0
    svd_calls.clear()
    rank_c, def_c, _, weak_c = observability_rank_details(csr_matrix(H_collinear), 12)
    assert len(svd_calls) == 1
    assert rank_c == 11 and def_c == 1 and len(weak_c) > 0

    if CHOLMOD_CHOLESKY is None:
        pytest.skip("CHOLMOD unavailable")

    # 3. 小规模（n=120 <= 320）带缓存 cholmod_factor 且 gain=None：直接走 cholmod_factor(I) 与稠密逆一致
    rng = np.random.default_rng(2036)
    n_m = 120
    m_m = 320
    H_d = np.zeros((m_m, n_m), dtype=np.float64)
    for i in range(n_m):
        H_d[i, i] = 1.0
    for i in range(n_m, m_m):
        a, b = rng.choice(n_m, size=2, replace=False)
        H_d[i, a] = float(rng.uniform(0.5, 2.0))
        H_d[i, b] = float(rng.uniform(-2.0, -0.5))
    H_sp = csr_matrix(H_d)
    w = rng.uniform(20.0, 200.0, size=m_m)
    G_sp, _ = build_normal_equations(H_sp, np.zeros(m_m), w, dense_gain_limit=0)
    fac = CHOLMOD_CHOLESKY(G_sp.tocsc())
    lev_fast = measurement_leverage_for_bad_data(H_sp, None, cholmod_factor=fac)
    lev_ref = measurement_leverage(H_sp, np.linalg.inv(G_sp.toarray()))
    assert lev_fast is not None
    assert np.allclose(lev_fast, lev_ref, rtol=1e-11, atol=1e-11)


def test_se_4scale_leverage_threshold_verify_cap_and_dc_deferred_woodbury(tmp_path: Path, monkeypatch):
    """验证 ns=400 走 cholmod_factor(I) 杠杆精确一致、>=128 强峰值成对截断回代与 DC 延迟锚点 Woodbury 一致性。"""
    from scipy.sparse import csr_matrix
    import secore.se_math as se_math_mod
    from secore.se_math import (
        CHOLMOD_CHOLESKY,
        build_normal_equations,
        measurement_leverage,
        measurement_leverage_for_bad_data,
        screen_initial_bad_data_fast,
    )

    if CHOLMOD_CHOLESKY is None:
        pytest.skip("CHOLMOD unavailable")

    # 1. ns=400 (320 < ns <= 512) 应走 cholmod_factor(I) 精确杠杆而不触发选元求逆，且与稠密逆完全一致
    rng = np.random.default_rng(2037)
    n_m = 400
    m_m = 900
    rows_l, cols_l, vals_l = [], [], []
    for i in range(n_m):
        rows_l.append(i)
        cols_l.append(i)
        vals_l.append(1.0)
    for i in range(n_m, m_m):
        a, b = rng.choice(n_m, size=2, replace=False)
        rows_l.extend([i, i])
        cols_l.extend([int(a), int(b)])
        vals_l.extend([float(rng.uniform(0.5, 2.0)), float(rng.uniform(-2.0, -0.5))])
    H_400 = csr_matrix((vals_l, (rows_l, cols_l)), shape=(m_m, n_m), dtype=np.float64)
    w_400 = rng.uniform(20.0, 200.0, size=m_m)
    G_400, _ = build_normal_equations(H_400, np.zeros(m_m), w_400, dense_gain_limit=0)
    fac_400 = CHOLMOD_CHOLESKY(G_400.tocsc())

    selinv_calls = []
    orig_selinv = se_math_mod._supernodal_selected_inverse_from_cholmod

    def _spy_selinv(*args, **kwargs):
        selinv_calls.append(1)
        return orig_selinv(*args, **kwargs)

    monkeypatch.setattr(se_math_mod, "_supernodal_selected_inverse_from_cholmod", _spy_selinv)
    lev_400 = measurement_leverage_for_bad_data(H_400, None, cholmod_factor=fac_400)
    assert len(selinv_calls) == 0
    assert lev_400 is not None
    lev_400_ref = measurement_leverage(H_400, np.linalg.inv(G_400.toarray()))
    assert np.allclose(lev_400, lev_400_ref, rtol=1e-11, atol=1e-11)

    # 2. >=128 个强主导峰值 + 大批 1 跳竞争对手：精确回代预算收紧至 <=512 且每个入选竞争对成对保留 (peak, rival)
    n_p = 760
    r_rows, r_cols, r_vals = [], [], []
    rid = 0
    # 前 330 对形成独立 2-节点组件（共 660 个状态，每对 2 条孤立节点量测 + 1 条连接支路，互不干扰）
    pair_a_rows, pair_b_rows = [], []
    for k in range(330):
        u, v = 2 * k, 2 * k + 1
        r_rows.append(rid); r_cols.append(u); r_vals.append(1.0); pair_a_rows.append(rid); rid += 1
        r_rows.append(rid); r_cols.append(v); r_vals.append(1.0); pair_b_rows.append(rid); rid += 1
        r_rows.extend([rid, rid]); r_cols.extend([u, v]); r_vals.extend([1.0, -1.0]); rid += 1
    # 其余 100 个独立状态各挂 1 条量测
    iso_rows = []
    for u in range(660, n_p):
        r_rows.append(rid); r_cols.append(u); r_vals.append(1.0); iso_rows.append(rid); rid += 1
    H_p = csr_matrix((r_vals, (r_rows, r_cols)), shape=(rid, n_p), dtype=np.float64)
    w_p = np.full(rid, 100.0, dtype=np.float64)
    G_p, _ = build_normal_equations(H_p, np.zeros(rid), w_p, dense_gain_limit=0)
    fac_p = CHOLMOD_CHOLESKY(G_p.tocsc())

    res_p = np.full(rid, 1e-4, dtype=np.float64)
    # 140 个高优先级孤立强峰值（前 60 对仅激活 pair_a_rows，加上 80 个 iso_rows -> >=128 强主导免回代）
    for k in range(60):
        res_p[pair_a_rows[k]] = 9.0 + 0.01 * k
    for idx_i, r in enumerate(iso_rows[:80]):
        res_p[r] = 9.5 + 0.01 * idx_i
    # 另外 270 对设置强竞争对手（peak 与 rival 同处 1 跳且 lb 比 > 0.6），总竞争行 540 > 512
    rival_map = {}
    for k in range(60, 330):
        pa, pb = pair_a_rows[k], pair_b_rows[k]
        res_p[pa] = 3.0 + 0.02 * (k - 60)
        res_p[pb] = 2.8 + 0.02 * (k - 60)
        rival_map[pa] = pb
        rival_map[pb] = pa

    call_records = []
    orig_exact_lev = se_math_mod.exact_leverage_for_candidate_rows

    def _spy_exact_lev(H_arg, cand_arg, fac_arg, *args, **kwargs):
        call_records.append(np.asarray(cand_arg, dtype=np.intp).copy())
        return orig_exact_lev(H_arg, cand_arg, fac_arg, *args, **kwargs)

    monkeypatch.setattr(se_math_mod, "exact_leverage_for_candidate_rows", _spy_exact_lev)
    st_p, rows_p, _ = screen_initial_bad_data_fast(
        res_p,
        H_p,
        w_p,
        np.zeros(rid, dtype=bool),
        fac_p,
        threshold=4.0,
        skip_upper_cert=True,
        allow_direct_strong_peaks=True,
    )
    assert st_p == "candidates"
    assert len(call_records) == 1
    queried = set(call_records[0].tolist())
    assert len(queried) <= 512
    # 每个进入精确回代的竞争行都必须成对携带其竞争对手，绝不单边截断
    for q in queried:
        if q in rival_map:
            assert rival_map[q] in queried
    assert len(rows_p) >= 140

    # 3. DC 端到端多坏数据剔除：验证跨轮持久锚点延迟 Woodbury 正常工作且最终不泄漏 WoodburyRemovalSolver
    dc_e, dc_m = _generate_dc_case(80, tmp_path, seed=2038, inject_bad=False)
    dc_est = DCStateEstimator(e_file=dc_e, meas_file=dc_m, parameters=SE_PARAMS, flat_start=True)
    base_plan_tables = dc_est._active_measurement_plan_tables_ref()
    base_table = dc_est._common_measurement_plan_table(base_plan_tables).table
    orig_vals = base_table.value.copy()
    orig_active_z = dc_est.active_z.copy()
    try:
        # 在同一局部区域连续注入 3 条耦合坏数据，触发连续单删与跨轮持久锚点 Woodbury 延迟刷新
        for pos in (15, 16, 17):
            if pos < base_table.value.size:
                base_table.value[pos] += 0.35
                dc_est.active_z[pos] += 0.35
        res_dc, removed_dc = dc_est.estimate_with_bad_data_removal(threshold=4.0, max_remove=50)
        assert res_dc.converged is True
        assert len(removed_dc) >= 3
        fac_cache = getattr(dc_est, "_last_estimate_cholmod_factor", None)
        if fac_cache is not None:
            assert not getattr(fac_cache[1], "is_woodbury_solver", False)
        rem_after, _ = dc_est.identify_bad_data(res_dc, threshold=4.0)
        assert len(rem_after) == 0
    finally:
        base_table.value[:] = orig_vals
        dc_est.active_z[:] = orig_active_z


def test_se_adaptive_scale_profile_solveL_nesdis_and_simplicial_selinv():
    """验证 SEScaleProfile 多尺度自适应参数、solve_L 稀疏/稠密杠杆、nesdis 排序与双指针 simplicial 选元求逆精确性。"""
    from scipy.sparse import csc_matrix, csr_matrix
    from secore.se_math import (
        CHOLMOD_ANALYZE_AAT,
        CHOLMOD_CHOLESKY,
        CholmodAAtNormalEquationSolver,
        SEScaleProfile,
        _simplicial_selected_inverse_fast,
        _supernodal_selected_inverse_from_cholmod,
        build_normal_equations,
        exact_leverage_for_candidate_rows,
        measurement_leverage,
        measurement_leverage_for_bad_data,
    )

    # 1. 验证 SEScaleProfile 在 20 / 200 / 2000 / 20000(DC vs AC) / 100000 尺度下的平滑自适应行为
    p20 = SEScaleProfile.for_problem(20, 60, 120, multi_solve=True)
    p200_sp = SEScaleProfile.for_problem(200, 600, 1200, multi_solve=True)
    p2k = SEScaleProfile.for_problem(2000, 8000, 24000, multi_solve=True)
    p20k_dc = SEScaleProfile.for_problem(20000, 80000, 130000, multi_solve=True)
    p20k_ac = SEScaleProfile.for_problem(48060, 220000, 720000, multi_solve=True)
    p100k = SEScaleProfile.for_problem(100000, 400000, 1600000, multi_solve=True)

    assert p20.use_aat_normal_solver is True and p20.aat_ordering_method == "default"
    assert p20.woodbury_max_rank == 4 and not p20.fast_init_screen_enabled and not p20.coarse_early_stop_enabled
    assert p200_sp.leverage_eye_max_state == 768 and p200_sp.exact_leverage_use_sparse_rhs is True
    assert p2k.fast_init_screen_enabled is True and p2k.coarse_early_stop_enabled is False
    assert p2k.woodbury_max_rank > p200_sp.woodbury_max_rank
    assert p20k_dc.aat_ordering_method == "default" and p20k_dc.exact_leverage_use_sparse_rhs is True
    assert p20k_ac.aat_ordering_method == "nesdis" and p20k_ac.exact_leverage_use_sparse_rhs is False
    assert p20k_ac.woodbury_max_rank == 48 and p20k_ac.coarse_early_stop_enabled is True
    assert p100k.sparse_leverage_max_state >= 250000
    assert p100k.exact_leverage_use_sparse_rhs is False
    assert p100k.screen_verify_cap_rich == 16 and p100k.screen_verify_cap == 384 and p100k.screen_selinv_switch_k == 512
    assert p100k.exact_leverage_chunk_size <= p20k_ac.exact_leverage_chunk_size <= p2k.exact_leverage_chunk_size

    if CHOLMOD_CHOLESKY is None or CHOLMOD_ANALYZE_AAT is None:
        pytest.skip("CHOLMOD unavailable")

    rng = np.random.default_rng(2040)

    # 2. 极稀疏图（avg_nnz < 10 -> 稀疏 CSC solve_L）与较稠密图（avg_nnz >= 10 -> 列主序稠密分块 solve_L）精确杠杆一致
    for avg_tag, extra_rows, min_deg in (("sparse", 120, 2), ("dense", 420, 4)):
        n_s = 120
        r_l, c_l, v_l = [], [], []
        rid = 0
        for i in range(n_s):
            r_l.append(rid); c_l.append(i); v_l.append(1.0); rid += 1
        for _ in range(extra_rows):
            cols = rng.choice(n_s, size=min_deg, replace=False)
            for k_c, c_id in enumerate(cols):
                r_l.append(rid); c_l.append(int(c_id))
                v_l.append(float(rng.uniform(0.4, 1.8) * (1.0 if k_c % 2 == 0 else -1.0)))
            rid += 1
        H_sp = csr_matrix((v_l, (r_l, c_l)), shape=(rid, n_s), dtype=np.float64)
        w = rng.uniform(30.0, 200.0, size=rid)
        G, _ = build_normal_equations(H_sp, np.zeros(rid), w, dense_gain_limit=0)
        fac = CHOLMOD_CHOLESKY(G.tocsc())
        lev_ref = measurement_leverage(H_sp, np.linalg.inv(G.toarray()))
        cand = np.arange(0, rid, max(1, rid // 40), dtype=np.intp)
        lev_fast = exact_leverage_for_candidate_rows(H_sp, cand, fac)
        assert lev_fast is not None
        assert np.allclose(lev_fast, lev_ref[cand], rtol=1e-11, atol=1e-11), f"mismatch on {avg_tag}"

        # 验证 CholmodAAtNormalEquationSolver(ordering_method='nesdis') 与 default 求解等价且记录 last_normal_operand
        A_csc = (H_sp.T.multiply(np.sqrt(w))).tocsc()
        rhs = rng.normal(0.0, 1.0, size=n_s)
        s_def = CholmodAAtNormalEquationSolver(assume_fixed_pattern=True, ordering_method="default")
        s_nes = CholmodAAtNormalEquationSolver(assume_fixed_pattern=True, ordering_method="nesdis")
        dx_def, _ = s_def.solve(A_csc, rhs)
        dx_nes, _ = s_nes.solve(A_csc, rhs)
        assert np.allclose(dx_nes, dx_def, rtol=1e-11, atol=1e-11)
        assert s_nes.last_normal_operand is A_csc

        # 验证双指针 _simplicial_selected_inverse_fast 与超节点选元求逆精确一致
        L_csc = fac.L().tocsc()
        L_csc.sort_indices()
        Z_simp = _simplicial_selected_inverse_fast(L_csc)
        Z_sup, P_sup = _supernodal_selected_inverse_from_cholmod(fac, aat_operand=A_csc)
        assert Z_sup is not None and P_sup is not None
        G_inv = np.linalg.inv(G.toarray())
        P_fac = np.asarray(fac.P(), dtype=np.intp)
        G_inv_p = G_inv[np.ix_(P_fac, P_fac)]
        zc = Z_simp.tocoo()
        assert np.allclose(zc.data, G_inv_p[zc.row, zc.col], rtol=1e-11, atol=1e-11)

        # 验证 measurement_leverage_for_bad_data 透传 aat_operand 精确一致
        lev_aat = measurement_leverage_for_bad_data(
            H_sp, None, cholmod_factor=fac, aat_operand=A_csc, sparse_threshold=16
        )
        assert lev_aat is not None
        assert np.allclose(lev_aat, lev_ref, rtol=1e-11, atol=1e-11)


def test_ultra_scale_observability_no_4096_truncation_and_fast_screen_rich_peaks():
    """验证 13 尺度优化核心不变量：>4096 缺秩单轮全量返回 + 强主导峰值富余免冗余回代。"""
    from scipy.sparse import csr_matrix
    from secore.se_math import (
        CHOLMOD_CHOLESKY,
        SEScaleProfile,
        build_normal_equations,
        observability_rank_details,
        screen_initial_bad_data_fast,
    )

    # 1. 构造含 5000 个结构零覆盖列的 6000 维稀疏雅可比，验证 observability_rank_details 单轮全部返回（不被 4096 截断）
    n_state = 6000
    obs_cols = np.arange(0, 1000, dtype=np.int64)
    H_def = csr_matrix(
        (np.ones(obs_cols.size, dtype=np.float64), (np.arange(obs_cols.size, dtype=np.int64), obs_cols)),
        shape=(obs_cols.size, n_state),
    )
    rank, deficiency, _sv, weak_states = observability_rank_details(H_def, n_state)
    assert deficiency == 5000 and rank == 1000
    assert len(weak_states) == 5000
    assert weak_states[0][0] == 1000 and weak_states[-1][0] == 5999

    # 2. 验证 10 ~ 250k 状态 SEScaleProfile 批删与回代上限平滑单调且覆盖 10 万节点 AC
    p250k = SEScaleProfile.for_problem(250000, 1150000, 3800000, multi_solve=True)
    assert p250k.sparse_leverage_max_state >= 250000
    assert p250k.batch_max_base == 8192
    assert p250k.screen_primary_cap == 16384
    assert p250k.screen_verify_cap == 384 and p250k.screen_verify_cap_rich == 16 and p250k.screen_selinv_switch_k == 512

    if CHOLMOD_CHOLESKY is None:
        pytest.skip("CHOLMOD unavailable")

    # 3. 构造含 40 个相互隔离的强坏数据（>32 触发 screen_verify_cap_rich=0），验证快速初筛精准锁定全部强峰且零漏检
    n_s = 600
    r_idx = np.concatenate([np.arange(n_s), np.arange(n_s, 2 * n_s - 1), np.arange(n_s, 2 * n_s - 1)])
    c_idx = np.concatenate([np.arange(n_s), np.arange(n_s - 1), np.arange(1, n_s)])
    v_dat = np.concatenate([np.ones(n_s), np.ones(n_s - 1), -np.ones(n_s - 1)])
    H_chain = csr_matrix((v_dat, (r_idx, c_idx)), shape=(2 * n_s - 1, n_s), dtype=np.float64)
    w = np.full(2 * n_s - 1, 100.0, dtype=np.float64)
    G, _ = build_normal_equations(H_chain, np.zeros(2 * n_s - 1), w, dense_gain_limit=0)
    fac = CHOLMOD_CHOLESKY(G.tocsc())
    res = np.zeros(2 * n_s - 1, dtype=np.float64)
    bad_rows = np.arange(5, n_s - 5, 14, dtype=np.intp)[:40]
    res[bad_rows] = 3.0  # lb = 3.0 * 10 = 30.0 >> direct_lb_gate=8.0
    status, hit_rows, hit_norms = screen_initial_bad_data_fast(
        res, H_chain, w, None, fac, threshold=4.0, allow_direct_strong_peaks=True
    )
    assert status == "candidates"
    assert set(bad_rows.tolist()).issubset(set(hit_rows.tolist()))
    assert float(np.min(hit_norms)) >= 29.9


def test_woodbury_incremental_u_col_cache_and_zero_backsolve_leverage():
    """验证同锚点 Woodbury 增量列缓存仅求解新增行、切换因子自动清空，且与精确解逐位等价。"""
    from scipy.sparse import csr_matrix
    from secore.se_math import (
        CHOLMOD_CHOLESKY,
        SEScaleProfile,
        build_normal_equations,
        measurement_leverage,
        solve_woodbury_after_row_removal,
        update_leverage_after_batch_removal,
    )

    p50k = SEScaleProfile.for_problem(120000, 360000, 1900000, multi_solve=True)
    assert p50k.frozen_max_steps >= 5 and p50k.local_warm_frozen_max_steps >= 4
    assert p50k.local_warm_frozen_max_dx >= 0.60 and p50k.woodbury_max_steps >= 6

    if CHOLMOD_CHOLESKY is None:
        pytest.skip("CHOLMOD unavailable")

    rng = np.random.default_rng(2050)
    n_s = 120
    rows_l, cols_l, vals_l = [], [], []
    rid = 0
    for i in range(n_s):
        rows_l.append(rid); cols_l.append(i); vals_l.append(1.0); rid += 1
    for _ in range(360):
        a, b = rng.choice(n_s, size=2, replace=False)
        rows_l.extend([rid, rid]); cols_l.extend([int(a), int(b)])
        vals_l.extend([float(rng.uniform(0.5, 1.5)), float(rng.uniform(-1.5, -0.5))])
        rid += 1
    H = csr_matrix((vals_l, (rows_l, cols_l)), shape=(rid, n_s), dtype=np.float64)
    w = rng.uniform(50.0, 200.0, size=rid)
    G, _ = build_normal_equations(H, np.zeros(rid), w, dense_gain_limit=0)
    fac = CHOLMOD_CHOLESKY(G.tocsc())
    lev0 = measurement_leverage(H, np.linalg.inv(G.toarray()))

    col_counts = []

    class _CountingFactor:
        _numeric_version = 1

        def __call__(self, rhs):
            arr = np.asarray(rhs)
            col_counts.append(1 if arr.ndim == 1 else int(arr.shape[1]))
            return fac(rhs)

    cfac = _CountingFactor()
    cache = {}
    rhs1 = rng.normal(size=n_s)
    rem_seq = [130, 145, 170, 210]

    # 第 1 次移除 [130, 145]：需解 rhs + 2 列 = 3 列
    dx1, wb1 = solve_woodbury_after_row_removal(H, w, rem_seq[:2], rhs1, cfac, return_solver=True, u_col_cache=cache)
    assert dx1 is not None and wb1 is not None
    assert col_counts[-1] == 3

    # 第 2 次累计移除 [130, 145, 170]：仅新增 1 列，故只解 rhs + 1 列 = 2 列（复用 130, 145）
    dx2, wb2 = solve_woodbury_after_row_removal(H, w, rem_seq[:3], rhs1, cfac, return_solver=True, u_col_cache=cache)
    assert dx2 is not None and wb2 is not None
    assert col_counts[-1] == 2

    # 同锚点利用缓存传播杠杆：3 列全命中，底层因子回代次数增加 0！
    n_calls_before_lev = len(col_counts)
    lev_cached = update_leverage_after_batch_removal(
        lev0, H, w, rem_seq[:3], cfac, keep_shape=True, factor_is_post_removal=False, u_col_cache=cache
    )
    assert len(col_counts) == n_calls_before_lev
    assert lev_cached is not None

    # 与直接重算 G_new^-1 精确对比
    w_new = w.copy()
    w_new[rem_seq[:3]] = 0.0
    G_new, _ = build_normal_equations(H, np.zeros(rid), w_new, dense_gain_limit=0)
    dx_exact = np.linalg.solve(G_new.toarray(), rhs1)
    lev_exact = measurement_leverage(H, np.linalg.inv(G_new.toarray()))
    lev_exact[rem_seq[:3]] = 0.0
    assert np.allclose(dx2, dx_exact, rtol=1e-11, atol=1e-11)
    assert np.allclose(lev_cached, lev_exact, rtol=1e-11, atol=1e-11)

    # 切换新因子实例时缓存应自动失效重建（不串缓存）
    cfac2 = _CountingFactor()
    dx3 = solve_woodbury_after_row_removal(H, w, rem_seq[:3], rhs1, cfac2, u_col_cache=cache)
    assert col_counts[-1] == 4
    assert np.allclose(dx3, dx_exact, rtol=1e-11, atol=1e-11)

    # 验证 WoodburyRemovalSolver 半边 solve_L 精确杠杆快速路径（单删 b=1 与批删 b=3）均逐位一致
    from secore.se_math import exact_leverage_for_candidate_rows
    cand_check = np.arange(0, rid, max(1, rid // 32), dtype=np.intp)
    for rem_sub in (rem_seq[:1], rem_seq[:3]):
        _, wb_sub = solve_woodbury_after_row_removal(H, w, rem_sub, rhs1, fac, return_solver=True)
        assert wb_sub is not None
        lev_wb_fast = exact_leverage_for_candidate_rows(H, cand_check, wb_sub)
        w_sub = w.copy()
        w_sub[rem_sub] = 0.0
        G_sub, _ = build_normal_equations(H, np.zeros(rid), w_sub, dense_gain_limit=0)
        lev_sub_exact = measurement_leverage(H, np.linalg.inv(G_sub.toarray()))
        assert lev_wb_fast is not None
        assert np.allclose(lev_wb_fast, lev_sub_exact[cand_check], rtol=1e-11, atol=1e-11)


def test_mkl_pardiso_cpu_vendor_and_arch_compatibility_policy():
    """验证 MKL PARDISO 跨架构（x86_64/ARM64）与跨 CPU 厂商（Intel/AMD）兼容策略。"""
    from secore.mkl_pardiso import _should_allow_mkl_on_cpu

    # Intel x86_64 正常启用
    ok, _ = _should_allow_mkl_on_cpu(arch="amd64", cpu_vendor="GenuineIntel", mkl_major=2025, preference="auto")
    assert ok
    # AMD x86_64 + oneMKL >= 2021（已原生开放 AVX2/AVX-512）正常启用
    ok, _ = _should_allow_mkl_on_cpu(arch="x86_64", cpu_vendor="AuthenticAMD", mkl_major=2024, preference="auto")
    assert ok
    # AMD x86_64 + 旧版 MKL (< 2021) 自动安全回退 CHOLMOD
    ok, reason = _should_allow_mkl_on_cpu(arch="x86_64", cpu_vendor="AuthenticAMD", mkl_major=2020, preference="auto")
    assert not ok and "legacy_mkl_on_non_intel" in reason
    # ARM64 / aarch64 自动跳过
    ok, reason = _should_allow_mkl_on_cpu(arch="aarch64", cpu_vendor="ARM", mkl_major=2025, preference="auto")
    assert not ok and "unsupported_arch" in reason
    # 环境变量显式指定 cholmod / scipy 时关闭 PARDISO
    ok, reason = _should_allow_mkl_on_cpu(arch="amd64", cpu_vendor="GenuineIntel", mkl_major=2025, preference="cholmod")
    assert not ok and "disabled_by_env" in reason


def test_mkl_pardiso_factor_solve_leverage_and_woodbury_equivalence(monkeypatch):
    """验证 MKL PARDISO 单/多右端求解、phase=331 半边杠杆及 Woodbury 锚点复用与精确解等价。"""
    from scipy import sparse
    from secore.mkl_pardiso import (
        MKLPardisoFactor,
        build_upper_csr_from_aat,
        is_mkl_pardiso_available,
    )
    from secore.se_math import (
        CholmodAAtNormalEquationSolver,
        build_normal_equations,
        exact_leverage_for_candidate_rows,
        measurement_leverage,
        measurement_leverage_for_bad_data,
        solve_woodbury_after_row_removal,
    )

    if not is_mkl_pardiso_available():
        pytest.skip("当前环境未安装或未启用 MKL PARDISO")

    rng = np.random.default_rng(20261123)
    n = 120
    rows, cols, vals = [], [], []
    rid = 0
    for i in range(n):
        rows.append(rid)
        cols.append(i)
        vals.append(1.0)
        rid += 1
        if i + 1 < n:
            rows.extend([rid, rid])
            cols.extend([i, i + 1])
            vals.extend([1.0, -1.0])
            rid += 1
        if i + 7 < n:
            rows.extend([rid, rid])
            cols.extend([i, i + 7])
            vals.extend([0.8, -0.6])
            rid += 1
    H = sparse.csr_matrix((vals, (rows, cols)), shape=(rid, n), dtype=np.float64)
    w = rng.uniform(0.5, 4.0, size=rid)
    A = H.multiply(np.sqrt(w)[:, None]).T.tocsc()

    ia, ja, a, pat = build_upper_csr_from_aat(A)
    pfac = MKLPardisoFactor(n, ia, ja)
    try:
        pfac.factorize_inplace(a, aat_operand=A)
        G_dense = (A @ A.T).toarray()
        G_inv = np.linalg.inv(G_dense)

        rhs1 = rng.normal(size=n)
        rhs4 = rng.normal(size=(n, 4))
        assert np.allclose(pfac(rhs1), G_inv @ rhs1, rtol=1e-10, atol=1e-10)
        assert np.allclose(pfac(rhs4), G_inv @ rhs4, rtol=1e-10, atol=1e-10)

        # 验证 phase=331 半边杠杆快速路径与稠密精确值一致
        cand = np.arange(0, rid, 5, dtype=np.intp)
        lev_exact = measurement_leverage(H, G_inv)
        lev_p = exact_leverage_for_candidate_rows(H, cand, pfac)
        assert lev_p is not None
        assert np.allclose(lev_p, lev_exact[cand], rtol=1e-10, atol=1e-10)

        # 验证 WoodburyRemovalSolver 复用 MKLPardisoFactor 锚点的单删与批删半边杠杆
        for rem_sub in ([15], [15, 42, 77]):
            dx_wb, wb_solver = solve_woodbury_after_row_removal(
                H, w, rem_sub, rhs1, pfac, return_solver=True
            )
            assert dx_wb is not None and wb_solver is not None
            w_sub = w.copy()
            w_sub[rem_sub] = 0.0
            G_sub, _ = build_normal_equations(H, np.zeros(rid), w_sub, dense_gain_limit=0)
            G_sub_inv = np.linalg.inv(G_sub.toarray())
            assert np.allclose(dx_wb, G_sub_inv @ rhs1, rtol=1e-10, atol=1e-10)
            lev_wb = exact_leverage_for_candidate_rows(H, cand, wb_solver)
            assert lev_wb is not None
            assert np.allclose(lev_wb, measurement_leverage(H, G_sub_inv)[cand], rtol=1e-10, atol=1e-10)

        # 验证按需物化 CHOLMOD 选元求逆（稀疏分支）与精确杠杆一致
        lev_sel = measurement_leverage_for_bad_data(
            H, None, cholmod_factor=pfac, aat_operand=A, sparse_threshold=32
        )
        assert lev_sel is not None
        assert np.allclose(lev_sel, lev_exact, rtol=1e-10, atol=1e-10)

        # 验证固定模式复分解（更换权值）复用同一掩码与符号分析，以及 cholesky_AAt_inplace 协议
        w2 = rng.uniform(0.5, 4.0, size=rid)
        A2 = H.multiply(np.sqrt(w2)[:, None]).T.tocsc()
        ia2, ja2, a2, pat2 = build_upper_csr_from_aat(A2, cached_pattern=pat)
        assert pat2 is pat
        pfac.factorize_inplace(a2, aat_operand=A2)
        assert np.allclose(pfac(rhs1), np.linalg.solve((A2 @ A2.T).toarray(), rhs1), rtol=1e-10, atol=1e-10)
        w3 = rng.uniform(0.5, 4.0, size=rid)
        A3 = H.multiply(np.sqrt(w3)[:, None]).T.tocsc()
        pfac.cholesky_AAt_inplace(A3)
        assert np.allclose(pfac(rhs1), np.linalg.solve((A3 @ A3.T).toarray(), rhs1), rtol=1e-10, atol=1e-10)
    finally:
        pfac.close()

    # 验证 SE_LINEAR_SOLVER=pardiso / cholmod 路由与解等价
    monkeypatch.setenv("SE_LINEAR_SOLVER", "pardiso")
    s_p = CholmodAAtNormalEquationSolver()
    dx_p, _ = s_p.solve(A, rhs1)
    assert getattr(s_p.last_cholmod_factor, "is_mkl_pardiso_factor", False)
    assert np.allclose(s_p.solve_with_cached_factor(rhs1), dx_p, rtol=1e-12, atol=1e-12)

    monkeypatch.setenv("SE_LINEAR_SOLVER", "cholmod")
    s_c = CholmodAAtNormalEquationSolver()
    dx_c, _ = s_c.solve(A, rhs1)
    assert not getattr(s_c.last_cholmod_factor, "is_mkl_pardiso_factor", False)
    assert np.allclose(dx_p, dx_c, rtol=1e-10, atol=1e-10)


def test_native_kernels_equivalence_and_env_fallback(monkeypatch):
    """验证 secore._native 三个原生算子与纯 Python 路径机器精度等价及 SE_NATIVE_KERNELS=off 回退。"""
    from scipy import sparse
    from secore.mkl_pardiso import build_upper_csr_from_aat
    from secore.native_kernels import (
        assemble_aat_upper_csr_native,
        is_native_kernels_available,
        leverage_from_selected_inv_native,
        supernodal_selected_inverse_native,
    )
    from secore.se_math import (
        _measurement_leverage_from_selected_inv,
        _supernodal_selected_inverse_from_cholmod,
        measurement_leverage,
    )

    if not is_native_kernels_available():
        pytest.skip("当前环境未编译 secore._native 扩展")
    try:
        from sksparse.cholmod import analyze_AAt
    except ImportError:
        pytest.skip("当前环境未安装 sksparse.cholmod")

    rng = np.random.default_rng(20261124)
    n = 180
    rows, cols, vals = [], [], []
    rid = 0
    for i in range(n):
        rows.append(rid)
        cols.append(i)
        vals.append(1.0)
        rid += 1
        for step in (1, 2, 11):
            if i + step < n:
                rows.extend([rid, rid])
                cols.extend([i, i + step])
                vals.extend([1.0, -0.7])
                rid += 1
    H = sparse.csr_matrix((vals, (rows, cols)), shape=(rid, n), dtype=np.float64)
    w = rng.uniform(0.5, 5.0, size=rid)
    A = H.multiply(np.sqrt(w)[:, None]).T.tocsc()

    # 1. 验证 Takahashi 选元求逆与杠杆点积在原生 vs 纯 Python 回退模式下逐位等价
    fac = analyze_AAt(A, ordering_method="nesdis")
    fac.cholesky_AAt_inplace(A)
    L = fac.L().tocsc()
    L.sort_indices()
    P = np.asarray(fac.P(), dtype=np.int32)
    inv_P = np.empty(n, dtype=np.int32)
    inv_P[P] = np.arange(n, dtype=np.int32)

    zdata_c = supernodal_selected_inverse_native(L)
    assert zdata_c is not None
    Z_c = sparse.csc_matrix((zdata_c, L.indices, L.indptr), shape=(n, n), copy=False)
    Z_c.has_sorted_indices = True
    lev_c = leverage_from_selected_inv_native(H, Z_c, inv_P)
    assert lev_c is not None

    # 关闭原生核走纯 Python 回退，验证结果与稠密精确解一致
    monkeypatch.setenv("SE_NATIVE_KERNELS", "off")
    assert not is_native_kernels_available()
    Z_py, P_py = _supernodal_selected_inverse_from_cholmod(fac)
    lev_py = _measurement_leverage_from_selected_inv(H, Z_py, P_py, cholmod_factor=fac)
    lev_exact = measurement_leverage(H, np.linalg.inv((A @ A.T).toarray()))
    assert np.allclose(Z_c.data, Z_py.data, rtol=1e-12, atol=1e-12)
    assert np.allclose(lev_c, lev_py, rtol=1e-12, atol=1e-12)
    assert np.allclose(lev_c, lev_exact, rtol=1e-11, atol=1e-11)

    # 2. 验证固定模式上三角 AAt 数值装配（含 masked-weight 置零与 damping > 0）
    monkeypatch.setenv("SE_NATIVE_KERNELS", "on")
    assert is_native_kernels_available()
    ia, ja, a0, pat = build_upper_csr_from_aat(A)
    w_masked = w.copy()
    w_masked[::9] = 0.0
    A_masked = H.multiply(np.sqrt(w_masked)[:, None]).T.tocsc()
    # 保持与 A 相同的稀疏拓扑结构（将置零列的 data 填 0.0）
    A_same_pat = A.copy()
    scale_col = np.sqrt(w_masked / w)
    col_nnz = np.diff(A_same_pat.indptr)
    A_same_pat.data = A_same_pat.data * np.repeat(scale_col, col_nnz)

    for beta in (0.0, 1e-4):
        a_nat = assemble_aat_upper_csr_native(A_same_pat, ia, ja, damping=beta)
        assert a_nat is not None
        _, _, a_fast, pat2 = build_upper_csr_from_aat(A_same_pat, damping=beta, cached_pattern=pat)
        assert pat2 is pat
        G_ref = (A_masked @ A_masked.T).toarray() + beta * np.eye(n)
        Gu_nat = sparse.csr_matrix((a_nat, ja, ia), shape=(n, n)).toarray()
        Gu_ref = np.triu(G_ref)
        assert np.allclose(Gu_nat, Gu_ref, rtol=1e-13, atol=1e-13)
        assert np.allclose(a_fast, a_nat, rtol=1e-14, atol=1e-14)


def test_missing_voltage_column_defaults_to_one_pu(tmp_path):
    """验证 E 文件节点表缺少 voltage 列（或为空）时按标幺 1.0 p.u. 初始化，而非 1.0/vbase。"""
    from model.ac_array_model import build_ac_ppc_from_e_file
    from model.dc_array_model import build_dc_ppc_from_e_file

    ac_text = (
        "<Model>\n"
        "@ name p_base u_unit p_unit i_unit\n"
        "# ac_no_v 100 V kW A\n"
        "</Model>\n"
        "<ACNode>\n"
        "@ idx name vbase angle isl run_stat\n"
        "# 1 n1 380 0 0 1\n"
        "# 2 n2 380 0 0 1\n"
        "</ACNode>\n"
    )
    ac_file = tmp_path / "ac_no_v.e"
    ac_file.write_text(ac_text, encoding="utf-8")
    ac_ppc = build_ac_ppc_from_e_file(ac_file)
    ac_v = ac_ppc["bus"][:, ac_ppc["bus_cols"]["voltage"]]
    assert np.allclose(ac_v, 1.0)

    dc_text = (
        "<Model>\n"
        "@ name p_base u_unit p_unit i_unit\n"
        "# dc_no_v 100 V kW A\n"
        "</Model>\n"
        "<DCNode>\n"
        "@ idx name vbase isl run_stat\n"
        "# 1 d1 750 0 1\n"
        "# 2 d2 750 0 1\n"
        "</DCNode>\n"
    )
    dc_file = tmp_path / "dc_no_v.e"
    dc_file.write_text(dc_text, encoding="utf-8")
    dc_ppc = build_dc_ppc_from_e_file(dc_file)
    dc_v = dc_ppc["bus"][:, dc_ppc["bus_cols"]["voltage"]]
    assert np.allclose(dc_v, 1.0)


def test_internal_constraint_measurements_protected_from_bad_data_removal():
    """验证内部物理约束（ACPowerBalance、零阻抗/开关/断路器约束）受坏数据不可删保护。"""
    from model.meas_model import (
        MEAS_STATUS_NORMAL,
        MEAS_STATUS_PSEUDO,
        MeasurementTable,
        measurement_table_bad_data_protected_mask,
    )
    from model.meas_type import (
        DEVICE_TYPE_ACBreakConstraint,
        DEVICE_TYPE_ACNode,
        DEVICE_TYPE_ACPowerBalance,
        DEVICE_TYPE_ACSwitchConstraint,
        DEVICE_TYPE_ACZeroBranchConstraint,
        DEVICE_TYPE_DCBreakConstraint,
        DEVICE_TYPE_DCNode,
        DEVICE_TYPE_DCSwitchConstraint,
        DEVICE_TYPE_DCZeroBranchConstraint,
    )

    dt = np.array(
        [
            DEVICE_TYPE_ACNode,
            DEVICE_TYPE_ACNode,
            DEVICE_TYPE_ACPowerBalance,
            DEVICE_TYPE_ACZeroBranchConstraint,
            DEVICE_TYPE_ACSwitchConstraint,
            DEVICE_TYPE_ACBreakConstraint,
            DEVICE_TYPE_DCNode,
            DEVICE_TYPE_DCZeroBranchConstraint,
            DEVICE_TYPE_DCSwitchConstraint,
            DEVICE_TYPE_DCBreakConstraint,
        ],
        dtype=np.int16,
    )
    st = np.array(
        [
            MEAS_STATUS_NORMAL,
            MEAS_STATUS_PSEUDO,
            MEAS_STATUS_NORMAL,
            MEAS_STATUS_NORMAL,
            MEAS_STATUS_NORMAL,
            MEAS_STATUS_NORMAL,
            MEAS_STATUS_NORMAL,
            MEAS_STATUS_NORMAL,
            MEAS_STATUS_NORMAL,
            MEAS_STATUS_NORMAL,
        ],
        dtype=np.int16,
    )
    tbl = MeasurementTable(
        idx=np.arange(dt.size, dtype=np.int64),
        name=np.asarray([], dtype=object),
        device_type=np.asarray([], dtype=object),
        device_name=np.asarray([], dtype=object),
        meas_type=np.asarray([], dtype=object),
        weight=np.ones(dt.size, dtype=np.float64),
        valid=np.ones(dt.size, dtype=bool),
        value=np.zeros(dt.size, dtype=np.float64),
        device_type_code=dt,
        angle_mask=np.zeros(dt.size, dtype=bool),
        status_code=st,
    )
    mask = measurement_table_bad_data_protected_mask(tbl)
    # 伪量测（索引 1）允许参与坏数据辨识与排除，硬物理等式约束（索引 2..5, 7..9）继续受不可删保护
    expected = np.array([False, False, True, True, True, True, False, True, True, True], dtype=bool)
    assert np.array_equal(mask, expected)


def test_se_iteration_divergence_bounds_and_max_iter_exit(tmp_path):
    """验证迭代次数上限（默认200）、电压上下界与相角上下界越界立即判定失败退出。"""
    # 1. 验证 load_se_parameters 默认值（max_iter=200, voltage=[0.1, 1.9], angle=[-270, 270]）
    para_text = (
        "<StateEstimationParameter>\n"
        "@ name value\n"
        "# tol 1e-6\n"
        "# diff_step 1e-6\n"
        "# flat_start true\n"
        "# bad_threshold 4.0\n"
        "# max_remove 10\n"
        "# pseudo_measurement_weight 1e-2\n"
        "# targeted_pseudo_measurement_max 50\n"
        "# voltage_floor 0.1\n"
        "# min_current_voltage 0.1\n"
        "# power_flow_tol 1e-6\n"
        "# power_flow_max_iter 50\n"
        "# power_flow_min_voltage 0.1\n"
        "</StateEstimationParameter>\n"
    )
    para_file = tmp_path / "se_default.para"
    para_file.write_text(para_text, encoding="utf-8")
    loaded = algorithm_parameters.load_se_parameters(para_file)
    assert loaded.max_iter == 200
    assert loaded.voltage_min == pytest.approx(0.1)
    assert loaded.voltage_max == pytest.approx(1.9)
    assert loaded.angle_min_deg == pytest.approx(-270.0)
    assert loaded.angle_max_deg == pytest.approx(270.0)

    # 2. 验证 AC / DC / Hybrid 在电压或相角超界时立即退出并判定失败
    ac_dir = tmp_path / "ac_bounds"
    ac_dir.mkdir(parents=True, exist_ok=True)
    ac_e, ac_m = _generate_ac_case(6, ac_dir)
    ac_est = ACStateEstimator(
        ac_e,
        ac_m,
        parameters=SE_PARAMS,
        voltage_min=0.1,
        voltage_max=1.9,
        angle_min_deg=-270.0,
        angle_max_deg=270.0,
    )
    x_v_high = ac_est.initial_state().copy()
    x_v_high[ac_est.n_angle] = 1.95
    res_v_high = ac_est.estimate(x0=x_v_high)
    assert not res_v_high.converged
    assert res_v_high.iterations == 1

    x_a_high = ac_est.initial_state().copy()
    if ac_est.n_angle > 0:
        x_a_high[0] = np.deg2rad(275.0)
        res_a_high = ac_est.estimate(x0=x_a_high)
        assert not res_a_high.converged
        assert res_a_high.iterations == 1

    dc_dir = tmp_path / "dc_bounds"
    dc_dir.mkdir(parents=True, exist_ok=True)
    dc_e, dc_m = _generate_dc_case(6, dc_dir)
    dc_est = DCStateEstimator(
        dc_e,
        dc_m,
        parameters=SE_PARAMS,
        voltage_min=0.1,
        voltage_max=1.9,
    )
    x_dc_low = dc_est.initial_state().copy()
    x_dc_low[0] = 0.05
    res_dc_low = dc_est.estimate(x0=x_dc_low)
    assert not res_dc_low.converged
    assert res_dc_low.iterations == 1

    hy_dir = tmp_path / "hy_bounds"
    hy_dir.mkdir(parents=True, exist_ok=True)
    hy_e, hy_m = _generate_hybrid_case(6, 4, hy_dir)
    hy_est = HybridStateEstimator(
        hy_e,
        hy_m,
        parameters=SE_PARAMS,
        voltage_min=0.1,
        voltage_max=1.9,
        angle_min_deg=-270.0,
        angle_max_deg=270.0,
    )
    x_hy_high = hy_est.initial_state().copy()
    x_hy_high[hy_est.voltage_cols[0]] = 2.05
    res_hy_high = hy_est.estimate(x0=x_hy_high)
    assert not res_hy_high.converged
    assert res_hy_high.iterations == 1

    # 3. 验证最大迭代次数超限退出（设为 1 轮且极严容差确保不收敛退出）
    ac_est_iter1 = ACStateEstimator(
        ac_e,
        ac_m,
        parameters=SE_PARAMS,
        max_iter=1,
        tol=1e-15,
        flat_start=True,
    )
    res_iter1 = ac_est_iter1.estimate()
    assert res_iter1.iterations <= 1


def test_bad_data_batch_backoff_prevents_ping_pong(tmp_path, monkeypatch):
    """验证大批量剔除试探失败时自动折半收缩并退避，不再反复以同一大批量撞墙死循环。"""
    dc_dir = tmp_path / "dc_backoff"
    dc_dir.mkdir(parents=True, exist_ok=True)
    dc_e, dc_m = _generate_dc_case(25, dc_dir, seed=2025)
    # 在 .meas 文件中给 4 条相互远离的节点电压量测注入大坏数据，制造批删场景
    lines = dc_m.read_text(encoding="utf-8").splitlines()
    injected = 0
    new_lines = []
    v_seen = 0
    for ln in lines:
        if ln.startswith("#") and " DCNode " in ln and " V " in ln:
            if v_seen % 6 == 0 and injected < 4:
                parts = ln.split()
                parts[-1] = f"{float(parts[-1]) * 1.60:.6f}"
                ln = " ".join(parts)
                injected += 1
            v_seen += 1
        new_lines.append(ln)
    assert injected == 4
    dc_m.write_text("\n".join(new_lines) + "\n", encoding="utf-8")

    est = DCStateEstimator(dc_e, dc_m, parameters=SE_PARAMS, flat_start=True)
    orig_estimate = est.estimate
    batch_trial_sizes = []
    accepted_dropped = [0]

    def _wrapped_estimate(*args, **kwargs):
        w_ov = kwargs.get("_weight_override")
        if w_ov is not None:
            total_dropped = int(np.count_nonzero(np.asarray(w_ov) == 0.0))
            delta = total_dropped - accepted_dropped[0]
            if delta >= 2:
                batch_trial_sizes.append(delta)
                # 强制模拟单轮批删 >=2 条发散，验证自动折半退避后仍可平稳收敛
                res = orig_estimate(*args, **kwargs)
                res.converged = False
                return res
            res = orig_estimate(*args, **kwargs)
            if res.converged:
                accepted_dropped[0] = total_dropped
            return res
        return orig_estimate(*args, **kwargs)

    monkeypatch.setattr(est, "estimate", _wrapped_estimate)
    res, removed = est.estimate_with_bad_data_removal(threshold=4.0, max_remove=10)
    assert res.converged
    assert len(removed) >= 2
    # 批删试探失败一次后应收缩 dynamic_batch_cap 并进入退避，不会反复以同大批量撞墙
    assert len(batch_trial_sizes) <= 2


def test_island_fixed_voltage_bus_selection_and_robust_average(tmp_path):
    """验证每拓扑岛选取合理有效电压量测最多的母线设为定电压母线，含跨设备/断路器双端汇总与稳健去极值均值。"""
    from secore.se_math import select_island_fixed_voltage_reference_buses

    # 1. 单元测试核心选优算法：2 个电气岛，岛 0 中母线 1 有 4 条合理电压（含 1 条离群坏数据 1.19 -> 过滤后均值 1.00），
    #    母线 0 只有 2 条，母线 2 有 5 条但全为不合理越界坏数据 1.60（应被合理性筛选排除）；
    #    岛 1 只有母线 3（2 条均值 0.98）。
    sample_pos = np.array([0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3], dtype=np.int64)
    sample_val = np.array(
        [
            1.02, 1.04,             # comp 0: 2 条
            0.99, 1.00, 1.01, 1.19, # comp 1: 4 条合理，其中 1.19 偏离中位数 1.005 > 0.15 被剔除 -> 均值 1.00
            1.60, 1.62, 1.58, 1.65, 1.70, # comp 2: 5 条均超出 [0.8, 1.2] 不合理区间
            0.96, 1.00,             # comp 3 (岛 1): 2 条 -> 均值 0.98
        ],
        dtype=np.float64,
    )
    comp_by_pos = np.array([0, 1, 2, 3], dtype=np.int64)
    isl_by_pos = np.array([0, 0, 0, 1], dtype=np.int64)
    alive = np.array([True, True], dtype=bool)
    chosen = select_island_fixed_voltage_reference_buses(
        sample_pos,
        sample_val,
        comp_by_pos,
        4,
        isl_by_pos,
        island_alive_mask=alive,
    )
    assert set(chosen.keys()) == {1, 3}
    assert chosen[1] == pytest.approx(1.00, abs=1e-9)
    assert chosen[3] == pytest.approx(0.98, abs=1e-9)

    # 2. 端到端 AC 验证：给某母线额外挂接多条支路 V_FROM/V_TO 与发/负荷电压量测，确认该母线被选为定电压母线，
    #    电压估计值等于其合理有效电压量测均值，且注入到该母线的一条大坏数据（+60%）既不污染定电压基准又能被精准剔除
    ac_dir = tmp_path / "ac_ref_v"
    ac_dir.mkdir(parents=True, exist_ok=True)
    ac_e, ac_m = _generate_ac_case(9, ac_dir, seed=2026)
    lines = ac_m.read_text(encoding="utf-8").splitlines()
    # 找到 bus_5 的真实电压值，并给连向 bus_5 的支路添加多条 V_FROM/V_TO 使其成为电压测点数最多的母线
    bus5_v = None
    max_idx = 0
    for ln in lines:
        if ln.startswith("#"):
            parts = ln.split()
            max_idx = max(max_idx, int(parts[1]))
            if " ACNode bus_5 V " in ln:
                bus5_v = float(parts[-1])
    assert bus5_v is not None
    # 在 </Measurement> 前追加 4 条与 bus_5 关联的支路端电压（带正负对称偏差，均值精确等于 bus5_v）+ 1 条不合理大坏数据
    extra_meas = []
    # 查找挂在 bus_5 的支路名（bus_5 对应 idx=5，在 3x3 网格中连向 bus_2/bus_4/bus_6/bus_8）
    e_lines = ac_e.read_text(encoding="utf-8").splitlines()
    br_to_5 = []
    br_from_5 = []
    for ln in e_lines:
        if ln.startswith("#") and " br_" in ln:
            parts = ln.split()
            if parts[3] == "5":
                br_from_5.append(parts[2])
            elif parts[4] == "5":
                br_to_5.append(parts[2])
    offsets = [-0.02, -0.01, +0.01, +0.02]
    k = 0
    for bname in br_from_5:
        max_idx += 1
        extra_meas.append(f"# {max_idx} extra_vf_{max_idx} ACBranch {bname} V_FROM 100.0 1 {bus5_v * (1.0 + offsets[k % 4]):.6f}")
        k += 1
    for bname in br_to_5:
        max_idx += 1
        extra_meas.append(f"# {max_idx} extra_vt_{max_idx} ACBranch {bname} V_TO 100.0 1 {bus5_v * (1.0 + offsets[k % 4]):.6f}")
        k += 1
    # 追加 1 条明显不合理的大坏数据（+60%）挂在 bus_5 上
    max_idx += 1
    bad_idx = max_idx
    extra_meas.append(f"# {bad_idx} bad_v_bus5 ACNode bus_5 V 100.0 1 {bus5_v * 1.60:.6f}")
    out_lines = [ln for ln in lines if ln.strip() != "</Measurement>"] + extra_meas + ["</Measurement>"]
    ac_m.write_text("\n".join(out_lines) + "\n", encoding="utf-8")

    ac_est = ACStateEstimator(ac_e, ac_m, parameters=SE_PARAMS, flat_start=True)
    # 确认 bus_5 被选为定电压参考母线，且其定电压值未被 +60% 坏数据拉偏
    bus5_pos = int(np.nonzero(np.asarray(ac_est._ac_node_names) == "bus_5")[0][0])
    assert bus5_pos in ac_est.ref_voltages
    assert abs(float(ac_est.ref_voltages[bus5_pos]) - bus5_v / 110.0) < 1e-2
    res_ac, rem_ac = ac_est.estimate_with_bad_data_removal(threshold=3.5, max_remove=5)
    assert res_ac.converged
    assert any(int(item.measurement.idx) == bad_idx for item in rem_ac)

    # 3. 端到端 DC 验证：每岛存在合理有效电压量测时选出定电压母线并稳定收敛
    dc_dir = tmp_path / "dc_ref_v"
    dc_dir.mkdir(parents=True, exist_ok=True)
    dc_e, dc_m = _generate_dc_case(9, dc_dir, seed=2027)
    dc_est = DCStateEstimator(dc_e, dc_m, parameters=SE_PARAMS, flat_start=True)
    assert len(dc_est.ref_voltages) >= 1
    res_dc = dc_est.estimate()
    assert res_dc.converged


def test_ac_initial_state_nonflat_rebases_angles_without_reference_tear(tmp_path):
    """验证不含相角量测且参考母线初始相角非零时，initial_state(flat=False) 一致平移全岛相角无断层。"""
    ac_dir = tmp_path / "ac_rebase"
    ac_dir.mkdir(parents=True, exist_ok=True)
    ac_e, ac_m = _generate_ac_case(6, ac_dir, seed=2028)
    est = ACStateEstimator(ac_e, ac_m, parameters=SE_PARAMS, flat_start=True)
    # 人为给全网 file_theta 叠加统一偏置 -20°，验证打包/解包后所有节点间相角差严格守恒
    orig_theta = np.linspace(-0.35, -0.25, est.n_nodes)
    est.file_theta = orig_theta.copy()
    x_nonflat = est.initial_state(flat=False)
    th_unpacked, _ = est._unpack_state(x_nonflat)
    ref_pos = int(next(iter(est.ref_idx)))
    assert abs(float(th_unpacked[ref_pos])) < 1e-12
    expected_shifted = orig_theta - orig_theta[ref_pos]
    assert np.allclose(th_unpacked, expected_shifted, atol=1e-12)


def test_default_max_iter_200_and_unconverged_bad_data_circuit_breaker(tmp_path):
    """验证缺省 max_iter 为 200，且持续不收敛时坏数据剔除自动熔断不陷入超长循环。"""
    para_path = tmp_path / "se_default.para"
    para_path.write_text(
        "<StateEstimationParameter>\n"
        "@ name value\n"
        "# tol 1e-6\n"
        "# diff_step 1e-6\n"
        "# flat_start true\n"
        "# bad_threshold 4.0\n"
        "# max_remove 100\n"
        "# pseudo_measurement_weight 1e-3\n"
        "# targeted_pseudo_measurement_max 50\n"
        "# voltage_floor 0.1\n"
        "# min_current_voltage 1e-3\n"
        "# power_flow_tol 1e-7\n"
        "# power_flow_max_iter 50\n"
        "# power_flow_min_voltage 0.1\n"
        "</StateEstimationParameter>\n",
        encoding="utf-8",
    )
    loaded = algorithm_parameters.load_se_parameters(para_path)
    assert loaded.max_iter == 200

    # 构造带多条坏数据但 max_iter=1 持续无法收敛的场景，确认外层熔断不会循环跑满 max_remove=50 次
    ac_dir = tmp_path / "ac_cb"
    ac_dir.mkdir(parents=True, exist_ok=True)
    ac_e, ac_m = _generate_ac_case(9, ac_dir, seed=2029)
    lines = ac_m.read_text(encoding="utf-8").splitlines()
    edited = []
    injected = 0
    for ln in lines:
        if ln.startswith("#") and " ACBranch " in ln and " P_FROM " in ln and injected < 6:
            parts = ln.split()
            parts[-1] = f"{float(parts[-1]) + 25.0:.6f}"
            edited.append(" ".join(parts))
            injected += 1
        else:
            edited.append(ln)
    ac_m.write_text("\n".join(edited) + "\n", encoding="utf-8")

    cb_params = SE_PARAMS.with_overrides(max_iter=1, max_remove=50, bad_threshold=2.0)
    est = ACStateEstimator(ac_e, ac_m, parameters=cb_params, flat_start=True)
    call_count = 0
    orig_est = est.estimate

    def _counted_estimate(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        return orig_est(*args, **kwargs)

    est.estimate = _counted_estimate
    res, removed = est.estimate_with_bad_data_removal(threshold=2.0, max_remove=50)
    assert not res.converged
    assert call_count <= 25
    assert len(removed) <= 10


def test_pseudo_measurement_split_weights_and_default_values(tmp_path):
    """验证伪量测双权重参数（V=0.1, PQ=0.01）与默认值（电压伪量测=1.0、有功/无功伪量测=0.0）。"""
    # 1. 验证 load_se_parameters 缺省读取与自定义覆盖
    para_default = tmp_path / "se_split_default.para"
    para_default.write_text(
        "<StateEstimationParameter>\n"
        "@ name value\n"
        "# tol 1e-6\n"
        "# diff_step 1e-6\n"
        "# flat_start true\n"
        "# bad_threshold 4.0\n"
        "# max_remove 10\n"
        "# targeted_pseudo_measurement_max 50\n"
        "# voltage_floor 0.1\n"
        "# min_current_voltage 1e-3\n"
        "# power_flow_tol 1e-7\n"
        "# power_flow_max_iter 50\n"
        "# power_flow_min_voltage 0.1\n"
        "</StateEstimationParameter>\n",
        encoding="utf-8",
    )
    loaded = algorithm_parameters.load_se_parameters(para_default)
    assert loaded.pseudo_measurement_weight_v == pytest.approx(0.1)
    assert loaded.pseudo_measurement_weight_pq == pytest.approx(0.01)
    overridden = loaded.with_overrides(pseudo_measurement_weight_v=0.25, pseudo_measurement_weight_pq=0.02)
    assert overridden.pseudo_measurement_weight_v == pytest.approx(0.25)
    assert overridden.pseudo_measurement_weight_pq == pytest.approx(0.02)

    # 2. 端到端 AC 盲区验证：移除部分节点的真实 V 与 P/Q 量测，确认电压伪量测使用相邻实测均值且权重为 0.25、有功无功伪量测为 0.0@0.02
    ac_dir = tmp_path / "ac_pseudo_split"
    ac_dir.mkdir(parents=True, exist_ok=True)
    ac_e, ac_m = _generate_ac_case(9, ac_dir, seed=2030)
    lines = ac_m.read_text(encoding="utf-8").splitlines()
    # 去掉 bus_6、bus_7 的所有真实量测制造不可观测盲区
    filtered = [ln for ln in lines if not (ln.startswith("#") and (" bus_6 " in ln or " bus_7 " in ln or " load_6 " in ln or " load_7 " in ln))]
    ac_m.write_text("\n".join(filtered) + "\n", encoding="utf-8")

    p_custom = SE_PARAMS.with_overrides(pseudo_measurement_weight_v=0.25, pseudo_measurement_weight_pq=0.02)
    est = ACStateEstimator(ac_e, ac_m, parameters=p_custom, flat_start=True)
    tbl = est._active_measurement_table_ref()
    from model.meas_model import (
        MEAS_STATUS_PSEUDO,
        POWER_PSEUDO_MEAS_TYPE_CODES,
        VOLTAGE_PSEUDO_MEAS_TYPE_CODES,
        measurement_table_status_code,
    )
    st = measurement_table_status_code(tbl)
    mt = np.asarray(tbl.meas_type_code, dtype=np.int16)
    is_pseudo = st == MEAS_STATUS_PSEUDO
    v_pseudo = is_pseudo & np.isin(mt, VOLTAGE_PSEUDO_MEAS_TYPE_CODES)
    pq_pseudo = is_pseudo & np.isin(mt, POWER_PSEUDO_MEAS_TYPE_CODES)
    assert np.any(v_pseudo)
    assert np.any(pq_pseudo)
    # 3×3 网格中 6 的邻居为 3、5、9，7 的邻居为 4、8。只用未遮蔽的实测值计算先验。
    measured = {int(row[1]): float(row[-1]) / 110 for row in map(str.split, filtered)
                if row and row[0] == "#" and row[3] == "ACNode"}
    expected = [np.mean([measured[i] for i in neighbors]) for neighbors in ((3, 5, 9), (4, 8))]
    np.testing.assert_allclose(np.sort(tbl.value[v_pseudo]), np.sort(expected), rtol=1e-9)
    assert np.allclose(tbl.weight[v_pseudo], 0.25)
    assert np.allclose(tbl.value[pq_pseudo], 0.0)
    assert np.allclose(tbl.weight[pq_pseudo], 0.02)
    res = est.estimate()
    assert res.converged


def test_zero_branch_topology_pseudo_weight_matches_pq_param(tmp_path):
    """验证零阻抗支路/断路器有功无功伪量测权重与 pseudo_measurement_weight_pq 保持一致，不再乘 1e-4 异常降权。"""
    from model.meas_model import (
        MEAS_STATUS_PSEUDO,
        POWER_PSEUDO_MEAS_TYPE_CODES,
        measurement_table_status_code,
    )
    from model.meas_type import DEVICE_TYPE_ACBreak, DEVICE_TYPE_ACZeroBranch, DEVICE_TYPE_DCBreak, DEVICE_TYPE_DCZeroBranch

    ac_params = SE_PARAMS.with_overrides(pseudo_measurement_weight_v=0.1, pseudo_measurement_weight_pq=0.01)

    # 1. AC 含无量测 ACZeroBranch 的自包含模型
    ac_dir = tmp_path / "ac_zbr_pseudo"
    ac_dir.mkdir(parents=True, exist_ok=True)
    ac_e, ac_m = _generate_ac_case(9, ac_dir, seed=2031)
    ac_text = ac_e.read_text(encoding="utf-8")
    ac_text = ac_text.replace(
        "</ACNode>",
        "# 10 bus_10 110.0 110.0 0.0 1 1\n</ACNode>",
    )
    ac_text += "\n<ACZeroBranch>\n@ idx name i_node j_node run_stat\n# 1 zbr_1 9 10 1\n</ACZeroBranch>\n"
    ac_e.write_text(ac_text, encoding="utf-8")

    ac_est = ACStateEstimator(ac_e, ac_m, parameters=ac_params, flat_start=True)
    ac_tbl = ac_est._active_measurement_table_ref()
    ac_st = measurement_table_status_code(ac_tbl)
    ac_dt = np.asarray(ac_tbl.device_type_code, dtype=np.int16)
    ac_mt = np.asarray(ac_tbl.meas_type_code, dtype=np.int16)
    ac_topo_pq = (
        (ac_st == MEAS_STATUS_PSEUDO)
        & np.isin(ac_dt, (DEVICE_TYPE_ACZeroBranch, DEVICE_TYPE_ACBreak))
        & np.isin(ac_mt, POWER_PSEUDO_MEAS_TYPE_CODES)
    )
    assert np.any(ac_topo_pq)
    assert np.allclose(ac_tbl.weight[ac_topo_pq], 0.01)
    assert np.allclose(ac_tbl.value[ac_topo_pq], 0.0)
    ac_res = ac_est.estimate()
    assert ac_res.converged

    # 2. DC 含无量测 DCZeroBranch 的自包含模型
    dc_dir = tmp_path / "dc_zbr_pseudo"
    dc_dir.mkdir(parents=True, exist_ok=True)
    dc_e, dc_m = _generate_dc_case(9, dc_dir, seed=2032)
    dc_text = dc_e.read_text(encoding="utf-8")
    dc_text = dc_text.replace(
        "</DCNode>",
        "# 10 dcbus_10 100.0 100.0 1 1\n</DCNode>",
    )
    dc_text += "\n<DCZeroBranch>\n@ idx name i_node j_node run_stat\n# 1 dczbr_1 9 10 1\n</DCZeroBranch>\n"
    dc_e.write_text(dc_text, encoding="utf-8")

    dc_est = DCStateEstimator(dc_e, dc_m, parameters=ac_params, flat_start=True)
    dc_tbl = dc_est._active_measurement_table_ref()
    dc_st = measurement_table_status_code(dc_tbl)
    dc_dt = np.asarray(dc_tbl.device_type_code, dtype=np.int16)
    dc_mt = np.asarray(dc_tbl.meas_type_code, dtype=np.int16)
    dc_topo_pq = (
        (dc_st == MEAS_STATUS_PSEUDO)
        & np.isin(dc_dt, (DEVICE_TYPE_DCZeroBranch, DEVICE_TYPE_DCBreak))
        & np.isin(dc_mt, POWER_PSEUDO_MEAS_TYPE_CODES)
    )
    assert np.any(dc_topo_pq)
    assert np.allclose(dc_tbl.weight[dc_topo_pq], 0.01)
    assert np.allclose(dc_tbl.value[dc_topo_pq], 0.0)
    dc_res = dc_est.estimate()
    assert dc_res.converged


def test_bad_data_removal_prevents_singularity_on_critical_pair_and_column_loss(tmp_path):
    """验证坏数据剔除三道防奇异护栏：拦截列覆盖归零、拆分临界量测对并保持最终系统满秩非奇异。"""
    from scipy.sparse import csr_matrix
    from secore.se_math import (
        check_active_structural_full_rank,
        compute_active_column_degrees,
        filter_batch_preserving_column_coverage,
    )

    # 1. 单元测试：列覆盖防奇异筛选与结构秩检查
    # 3 个状态，4 条量测：row 0 独占 col 0（单条临界量测）；row 1 与 row 2 共同覆盖 col 1（临界对）；row 3 覆盖 col 2
    H_toy = csr_matrix(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 1.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    act = np.ones(4, dtype=bool)
    w = np.ones(4, dtype=np.float64)
    deg = compute_active_column_degrees(H_toy, act, w)
    assert np.array_equal(deg, np.asarray([1, 2, 2], dtype=np.int32))
    # 候选顺序 [row 0, row 1, row 2]：row 0 必被拦截；row 1 可安全删，但 row 2 随后因 col 1 剩余度=1 必被拦截
    safe_idx, blocked_idx = filter_batch_preserving_column_coverage(H_toy, [0, 1, 2], deg)
    assert safe_idx == [1]
    assert blocked_idx == [0, 2]
    assert check_active_structural_full_rank(H_toy, np.asarray([True, False, True, True]), w) is True
    assert check_active_structural_full_rank(H_toy, np.asarray([True, False, False, True]), w) is False

    # 2. 端到端 AC 验证：向多条关联量测（含冗余与末端节点量测）同时注入大幅坏数据，验证删坏后原问题保持满秩收敛
    ac_dir = tmp_path / "ac_anti_singular"
    ac_dir.mkdir(parents=True, exist_ok=True)
    ac_e, ac_m = _generate_ac_case(9, ac_dir, seed=2033)
    lines = ac_m.read_text(encoding="utf-8").splitlines()
    edited = []
    for ln in lines:
        if ln.startswith("#") and (" ACNode bus_9 V " in ln or " ACBranch br_12 P_TO " in ln or " ACBranch br_12 Q_TO " in ln):
            parts = ln.split()
            parts[-1] = f"{float(parts[-1]) + 80.0:.6f}"
            edited.append(" ".join(parts))
        else:
            edited.append(ln)
    ac_m.write_text("\n".join(edited) + "\n", encoding="utf-8")

    est = ACStateEstimator(ac_e, ac_m, parameters=SE_PARAMS.with_overrides(bad_threshold=3.5, max_remove=20), flat_start=True)
    res, rem = est.estimate_with_bad_data_removal(threshold=3.5, max_remove=20)
    assert res.converged
    assert len(rem) >= 1
    obs = est.observability_analysis(res.x, res.measurement_plan_tables)
    assert obs.observable
    assert not bool(getattr(res, "_undamped_spd_failed", False))

    # 3. 端到端 DC 验证：同理验证删坏后保持满秩可观测收敛
    dc_dir = tmp_path / "dc_anti_singular"
    dc_dir.mkdir(parents=True, exist_ok=True)
    dc_e, dc_m = _generate_dc_case(9, dc_dir, seed=2034)
    dc_lines = dc_m.read_text(encoding="utf-8").splitlines()
    dc_edited = []
    for ln in dc_lines:
        if ln.startswith("#") and (" DCNode dcbus_9 V " in ln or " DCBranch dcbr_12 P_TO " in ln):
            parts = ln.split()
            parts[-1] = f"{float(parts[-1]) + 80.0:.6f}"
            dc_edited.append(" ".join(parts))
        else:
            dc_edited.append(ln)
    dc_m.write_text("\n".join(dc_edited) + "\n", encoding="utf-8")

    dc_est = DCStateEstimator(dc_e, dc_m, parameters=SE_PARAMS.with_overrides(bad_threshold=3.5, max_remove=20), flat_start=True)
    dc_res, dc_rem = dc_est.estimate_with_bad_data_removal(threshold=3.5, max_remove=20)
    assert dc_res.converged
    assert len(dc_rem) >= 1
    dc_obs = dc_est.observability_analysis(dc_res.x, dc_res.measurement_plan_tables)
    assert dc_obs.observable
    assert not bool(getattr(dc_res, "_undamped_spd_failed", False))


def test_bad_data_limits_per_round_total_and_zero_injection_protection(tmp_path):
    """验证坏数据双上限默认推导、单步/总上限严格约束及零注入量测不可删保护。"""
    import algorithm_parameters
    from model.meas_model import MeasurementTable, measurement_table_bad_data_protected_mask
    from model.meas_type import (
        DEVICE_TYPE_ACNode,
        DEVICE_TYPE_ACPowerBalance,
        MEAS_TYPE_P_BALANCE,
        MEAS_TYPE_Q_BALANCE,
        MEAS_TYPE_V,
    )

    # 1. 验证纯比例默认公式（无固定硬封顶）：total = max(1, int(N*0.01)), per_round = max(1, int(total*0.20))
    assert algorithm_parameters.resolve_bad_data_limits(300) == (3, 1)
    assert algorithm_parameters.resolve_bad_data_limits(10000) == (100, 20)
    assert algorithm_parameters.resolve_bad_data_limits(250000) == (2500, 500)
    assert algorithm_parameters.resolve_bad_data_limits(250000, max_remove=15, max_remove_per_round=4) == (15, 4)
    assert algorithm_parameters.resolve_bad_data_limits(250000, max_remove=0) == (0, 0)
    assert algorithm_parameters.resolve_bad_data_limits(0) == (0, 0)

    # 验证 se.para 缺省 max_remove / max_remove_per_round 读取为 None，显式配置则精确保留
    para_auto = tmp_path / "se_auto.para"
    para_auto.write_text(
        "<StateEstimationParameter>\n"
        "@ name value\n"
        "# tol 1e-6\n"
        "# diff_step 1e-6\n"
        "# flat_start false\n"
        "# bad_threshold 3.0\n"
        "# targeted_pseudo_measurement_max 50\n"
        "# voltage_floor 0.1\n"
        "# min_current_voltage 0.1\n"
        "# power_flow_tol 1e-8\n"
        "# power_flow_max_iter 50\n"
        "# power_flow_min_voltage 0.1\n"
        "</StateEstimationParameter>\n",
        encoding="utf-8",
    )
    loaded_auto = algorithm_parameters.load_se_parameters(para_auto)
    assert loaded_auto.max_remove is None
    assert loaded_auto.max_remove_per_round is None

    para_custom = tmp_path / "se_custom.para"
    para_custom.write_text(
        "<StateEstimationParameter>\n"
        "@ name value\n"
        "# tol 1e-6\n"
        "# diff_step 1e-6\n"
        "# flat_start false\n"
        "# bad_threshold 3.0\n"
        "# max_remove 30\n"
        "# max_remove_per_round 5\n"
        "# targeted_pseudo_measurement_max 50\n"
        "# voltage_floor 0.1\n"
        "# min_current_voltage 0.1\n"
        "# power_flow_tol 1e-8\n"
        "# power_flow_max_iter 50\n"
        "# power_flow_min_voltage 0.1\n"
        "</StateEstimationParameter>\n",
        encoding="utf-8",
    )
    loaded_custom = algorithm_parameters.load_se_parameters(para_custom)
    assert loaded_custom.max_remove == 30
    assert loaded_custom.max_remove_per_round == 5

    # 2. 验证零注入/功率平衡量测无论按 device_type_code、meas_type_code 还是 device_type 名称均受保护
    tbl = MeasurementTable(
        idx=np.asarray([1, 2, 3, 4], dtype=np.int64),
        name=np.asarray(["v1", "pbal", "qbal", "dcbal"], dtype=object),
        device_type=np.asarray(["ACNode", "ACNode", "ACPowerBalance", "DCPowerBalance"], dtype=object),
        device_name=np.asarray(["b1", "b1", "b2", "dcb1"], dtype=object),
        meas_type=np.asarray(["V", "P_BALANCE", "Q_BALANCE", "P_BALANCE"], dtype=object),
        weight=np.asarray([100.0, 10.0, 10.0, 10.0], dtype=np.float64),
        valid=np.ones(4, dtype=bool),
        value=np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        device_type_code=np.asarray([DEVICE_TYPE_ACNode, DEVICE_TYPE_ACNode, DEVICE_TYPE_ACPowerBalance, 0], dtype=np.int16),
        angle_mask=np.zeros(4, dtype=bool),
        meas_type_code=np.asarray([MEAS_TYPE_V, MEAS_TYPE_P_BALANCE, MEAS_TYPE_Q_BALANCE, 0], dtype=np.int16),
    )
    prot = measurement_table_bad_data_protected_mask(tbl)
    assert prot.tolist() == [False, True, True, True]
    # 即使非临界零注入行有极大残差，compute_normalized_residuals_for_bad_data 也必须归零抑制
    from secore.se_math import compute_normalized_residuals_for_bad_data

    norm_noncrit, crit_noncrit = compute_normalized_residuals_for_bad_data(
        np.asarray([0.5, 50.0, 50.0, 50.0], dtype=np.float64),
        tbl.weight,
        0.2 / tbl.weight,
        is_pseudo=prot,
    )
    assert not np.any(crit_noncrit)
    assert norm_noncrit[0] > 4.0
    assert norm_noncrit[1] == 0.0 and norm_noncrit[2] == 0.0 and norm_noncrit[3] == 0.0

    # 3. 端到端 AC 验证：注入 6 条大幅坏数据，验证每轮排除数 <= max_remove_per_round、总排除数 <= max_remove 且零注入不受影响
    ac_dir = tmp_path / "ac_per_round_limits"
    ac_dir.mkdir(parents=True, exist_ok=True)
    ac_e, ac_m = _generate_ac_case(25, ac_dir, seed=2039)
    lines = ac_m.read_text(encoding="utf-8").splitlines()
    edited = []
    injected = 0
    for ln in lines:
        if ln.startswith("#") and " ACBranch " in ln and " P_FROM " in ln and injected < 6:
            parts = ln.split()
            parts[-1] = f"{float(parts[-1]) + 200.0 + injected * 30.0:.6f}"
            edited.append(" ".join(parts))
            injected += 1
        else:
            edited.append(ln)
    assert injected == 6
    ac_m.write_text("\n".join(edited) + "\n", encoding="utf-8")

    # 3a. 严格限额测试：每轮最多 2 条、总数最多 4 条
    est_cap = ACStateEstimator(
        ac_e,
        ac_m,
        parameters=SE_PARAMS.with_overrides(bad_threshold=3.5, max_remove=4, max_remove_per_round=2),
        flat_start=True,
    )
    prev_zero = 0
    step_deltas = []
    orig_est = est_cap.estimate

    def _wrapped_est(*args, **kwargs):
        nonlocal prev_zero
        w = kwargs.get("_weight_override", None)
        if w is not None:
            cur_zero = int(np.count_nonzero(np.asarray(w) == 0.0))
            if cur_zero > prev_zero:
                step_deltas.append(cur_zero - prev_zero)
                prev_zero = cur_zero
        return orig_est(*args, **kwargs)

    est_cap.estimate = _wrapped_est
    res_cap, rem_cap = est_cap.estimate_with_bad_data_removal(threshold=3.5, max_remove=4, max_remove_per_round=2)
    assert res_cap.converged
    assert len(rem_cap) == 4
    assert step_deltas and max(step_deltas) <= 2
    assert all(str(item.measurement.device_type) != "ACPowerBalance" for item in rem_cap)

    # 3b. 充裕限额测试：每轮最多 2 条、总数最多 10 条 -> 应清空 6 条后因最大残差 <= threshold 提前收敛退出
    est_full = ACStateEstimator(
        ac_e,
        ac_m,
        parameters=SE_PARAMS.with_overrides(bad_threshold=3.5, max_remove=10, max_remove_per_round=2),
        flat_start=True,
    )
    res_full, rem_full = est_full.estimate_with_bad_data_removal(threshold=3.5, max_remove=10, max_remove_per_round=2)
    assert res_full.converged
    assert 6 <= len(rem_full) <= 10
    rem_items_after, _ = est_full.identify_bad_data(res_full, threshold=3.5)
    assert len(rem_items_after) == 0
    assert all(str(item.measurement.device_type) != "ACPowerBalance" for item in rem_full)


def test_native_kernels_equivalence_aat_ac_and_meas_parser(tmp_path):
    """验证 C++17/OpenMP 原生核（固定模式 A·A^T、AC 复电压/支路/平衡雅可比、.meas 解析及 PARDISO 阻尼原位更新）与参考实现逐位等价。"""
    from scipy.sparse import csc_matrix, csr_matrix, eye as sp_eye
    from secore.native_kernels import (
        assemble_aat_upper_csr_native,
        build_csc_transpose_map_native,
        complex_voltage_native,
        eval_ac_branch_power_values_native,
        fill_ac_balance_jacobian_native,
        fill_ac_branch_power_jacobian_native,
        is_native_kernels_available,
    )
    from secore.mkl_pardiso import (
        MKLPardisoFactor,
        build_upper_csr_from_aat,
        is_mkl_pardiso_available,
    )
    from model import meas_array_model as mam

    if not is_native_kernels_available():
        pytest.skip("secore._native 扩展不可用")

    rng = np.random.default_rng(20261124)

    # 1. 固定模式转置映射 + Gustavson A·A^T 装配等价性（含 0 掩蔽行与非零阻尼）
    n_s, m_s = 180, 420
    rows, cols, vals = [], [], []
    for c in range(m_s):
        k = int(rng.integers(1, 6))
        rs = np.sort(rng.choice(n_s, size=k, replace=False))
        rows.extend(rs.tolist())
        cols.extend([c] * k)
        vals.extend(rng.normal(0.0, 2.0, size=k).tolist())
    A_csc = csc_matrix((vals, (rows, cols)), shape=(n_s, m_s), dtype=np.float64)
    A_csc.sort_indices()
    ia, ja, a_init, pat = build_upper_csr_from_aat(A_csc, damping=0.25)
    tmap = build_csc_transpose_map_native(A_csc)
    assert tmap is not None
    # 模拟部分列置零（坏数据权重归零掩蔽）
    A_masked = A_csc.copy()
    A_masked.data[A_masked.indptr[10] : A_masked.indptr[25]] = 0.0
    a_nat = assemble_aat_upper_csr_native(A_masked, ia, ja, damping=0.35, transpose_map=tmap)
    assert a_nat is not None
    G_ref = (A_masked @ A_masked.T + sp_eye(n_s, format="csr") * 0.35).toarray()
    G_nat = np.zeros((n_s, n_s), dtype=np.float64)
    for i in range(n_s):
        for gp in range(int(ia[i]), int(ia[i + 1])):
            j = int(ja[gp])
            G_nat[i, j] = a_nat[gp]
            G_nat[j, i] = a_nat[gp]
    assert np.allclose(G_nat, G_ref, rtol=1e-12, atol=1e-12)

    # 若 MKL PARDISO 可用，同步校验原位阻尼更新与 O(n) 无阻尼对角元读取
    if is_mkl_pardiso_available():
        fac = MKLPardisoFactor(n_s, ia, ja, upper_pattern=pat)
        fac.factorize_inplace(a_init, aat_operand=A_csc, damping=0.25)
        diag_nat = fac.unregularized_diagonal()
        diag_ref = np.asarray(A_csc.power(2).sum(axis=1), dtype=np.float64).ravel()
        assert diag_nat is not None
        assert np.allclose(diag_nat, diag_ref, rtol=1e-12, atol=1e-12)
        rhs = rng.normal(0.0, 1.0, size=n_s)
        fac.update_damping_and_factorize(1.5, aat_operand=A_csc)
        dx_nat = fac.solve(rhs)
        G_ref2 = (A_csc @ A_csc.T).toarray() + np.eye(n_s) * 1.5
        dx_ref = np.linalg.solve(G_ref2, rhs)
        assert np.allclose(dx_nat, dx_ref, rtol=1e-11, atol=1e-11)
        # 验证 phase=22 遇非正定失败释放污染句柄 pt 后，后续加正阻尼仍可自动恢复精确分解
        a_neg = a_init.copy()
        a_neg[ia[:-1]] -= 1e6
        with pytest.raises(RuntimeError):
            fac.factorize_inplace(a_neg, aat_operand=A_csc, damping=0.25 - 1e6)
        fac.update_damping_and_factorize(1.5, aat_operand=A_csc)
        dx_rec = fac.solve(rhs)
        assert np.allclose(dx_rec, dx_ref, rtol=1e-11, atol=1e-11)
        fac.close()

    # 2. AC 复电压、支路/变压器求值与雅可比（含三绕组与 direct scatter）等价性
    n_bus = 1500
    theta = rng.uniform(-0.8, 0.8, size=n_bus)
    voltage = rng.uniform(0.85, 1.15, size=n_bus)
    vc_ref = voltage * np.exp(1j * theta)
    vc_nat = complex_voltage_native(theta, voltage)
    assert vc_nat is not None
    assert np.allclose(vc_nat, vc_ref, rtol=1e-13, atol=1e-13)

    m_pow = 600
    own = rng.integers(0, n_bus, size=m_pow, dtype=np.int64)
    other = rng.integers(0, n_bus, size=m_pow, dtype=np.int64)
    third = rng.integers(0, n_bus, size=m_pow, dtype=np.int64)
    is_p = rng.integers(0, 2, size=m_pow, dtype=np.int8).astype(bool)
    ys = rng.normal(0.0, 5.0, size=m_pow) + 1j * rng.normal(0.0, 5.0, size=m_pow)
    ym = rng.normal(0.0, 5.0, size=m_pow) + 1j * rng.normal(0.0, 5.0, size=m_pow)
    yt = rng.normal(0.0, 2.0, size=m_pow) + 1j * rng.normal(0.0, 2.0, size=m_pow)
    rows_pow = np.arange(m_pow, dtype=np.int64)

    for has_third in (False, True):
        vals_nat = np.zeros(m_pow, dtype=np.float64)
        ok_ev = eval_ac_branch_power_values_native(
            vals_nat, rows_pow, own, other, third if has_third else None,
            is_p, ys, ym, yt if has_third else None, vc_ref, has_third,
        )
        assert ok_ev
        cur_ref = ys * vc_ref[own] + ym * vc_ref[other] + (yt * vc_ref[third] if has_third else 0.0)
        pow_ref = vc_ref[own] * np.conj(cur_ref)
        vals_ref = np.where(is_p, pow_ref.real, pow_ref.imag)
        assert np.allclose(vals_nat, vals_ref, rtol=1e-12, atol=1e-12)

        # 雅可比输出模式与 direct scatter 模式对比
        outs = [np.empty(m_pow, dtype=np.float64) for _ in range(6)]
        ch_arr = tuple((outs[i], None) if (has_third or i not in (2, 5)) else (None, None) for i in range(6))
        assert fill_ac_branch_power_jacobian_native(
            own, other, third if has_third else None, is_p,
            np.conj(ys), np.conj(ym), np.conj(yt) if has_third else None,
            voltage, vc_ref, has_third, ch_arr,
        )
        # 构造随机 scatter 槽位测试直写路径
        n_ch = 6 if has_third else 4
        target = np.full(m_pow * n_ch, -999.0, dtype=np.float64)
        perm = rng.permutation(m_pow * n_ch).astype(np.int64)
        slot_chunks = [perm[i * m_pow : (i + 1) * m_pow] for i in range(n_ch)]
        if has_third:
            ch_sc = tuple((target, slot_chunks[i]) for i in range(6))
        else:
            ch_sc = (
                (target, slot_chunks[0]),
                (target, slot_chunks[1]),
                (None, None),
                (target, slot_chunks[2]),
                (target, slot_chunks[3]),
                (None, None),
            )
        assert fill_ac_branch_power_jacobian_native(
            own, other, third if has_third else None, is_p,
            np.conj(ys), np.conj(ym), np.conj(yt) if has_third else None,
            voltage, vc_ref, has_third, ch_sc,
        )
        # 与纯 NumPy 参考对比
        v_conj = np.conj(vc_ref)
        inv_v = 1.0 / np.maximum(voltage, 1e-12)
        oo = np.conj(ym) * vc_ref[own] * v_conj[other]
        o3 = np.conj(yt) * vc_ref[own] * v_conj[third] if has_third else 0.0
        off = oo + o3
        dvo = 2.0 * np.conj(ys) * voltage[own] + off * inv_v[own]
        dvt = oo * inv_v[other]
        refs = [
            np.where(is_p, -off.imag, off.real),
            np.where(is_p, oo.imag, -oo.real),
            np.where(is_p, o3.imag, -o3.real) if has_third else None,
            np.where(is_p, dvo.real, dvo.imag),
            np.where(is_p, dvt.real, dvt.imag),
            np.where(is_p, (o3 * inv_v[third]).real, (o3 * inv_v[third]).imag) if has_third else None,
        ]
        sc_idx = 0
        for i in range(6):
            if refs[i] is not None:
                assert np.allclose(outs[i], refs[i], rtol=1e-12, atol=1e-12)
                assert np.allclose(target[slot_chunks[sc_idx]], refs[i], rtol=1e-12, atol=1e-12)
                sc_idx += 1

    # 3. AC 节点功率平衡雅可比原生核等价性
    n_bal = 300
    bal_pos = np.sort(rng.choice(n_bus, size=n_bal, replace=False)).astype(np.int64)
    y_diag_conj = rng.normal(0.0, 4.0, size=n_bus) + 1j * rng.normal(0.0, 4.0, size=n_bus)
    yb_list, yn_list, yp_list, yc_list = [], [], [], []
    for b in range(n_bal):
        bp = int(bal_pos[b])
        nbrs = np.unique(np.concatenate(([bp], rng.integers(0, n_bus, size=4))))
        for nd in nbrs:
            yb_list.append(b)
            yn_list.append(int(nd))
            yp_list.append(bp)
            yc_list.append(complex(rng.normal(0.0, 3.0), rng.normal(0.0, 3.0)))
    y_bal = np.asarray(yb_list, dtype=np.int32)
    y_nodes = np.asarray(yn_list, dtype=np.int64)
    y_pos = np.asarray(yp_list, dtype=np.int64)
    y_conj = np.asarray(yc_list, dtype=np.complex128)
    off_mask = y_nodes != y_pos
    n_off = int(np.count_nonzero(off_mask))
    counts_yb = np.bincount(y_bal, minlength=n_bal)
    y_bal_ptr = np.empty(n_bal + 1, dtype=np.int64)
    y_bal_ptr[0] = 0
    np.cumsum(counts_yb, dtype=np.int64, out=y_bal_ptr[1:])
    y_off_idx = np.full(y_bal.size, -1, dtype=np.int32)
    y_off_idx[off_mask] = np.arange(n_off, dtype=np.int32)

    b_outs = [np.empty(n_off, dtype=np.float64) for _ in range(4)] + [np.empty(n_bal, dtype=np.float64) for _ in range(4)]
    assert fill_ac_balance_jacobian_native(
        bal_pos, y_bal_ptr, y_nodes, y_pos, y_conj, y_off_idx, y_diag_conj,
        voltage, vc_ref, n_off, tuple((arr, None) for arr in b_outs),
    )
    inv_v = 1.0 / np.maximum(voltage, 1e-12)
    y_vt = y_conj * (vc_ref * inv_v)[y_pos] * np.conj(vc_ref)[y_nodes]
    term = y_vt * voltage[y_pos]
    off_term = term[off_mask]
    off_sum = (
        np.bincount(y_bal[off_mask], weights=off_term.real, minlength=n_bal)
        + 1j * np.bincount(y_bal[off_mask], weights=off_term.imag, minlength=n_bal)
    )
    sum_all = (
        np.bincount(y_bal, weights=y_vt.real, minlength=n_bal)
        + 1j * np.bincount(y_bal, weights=y_vt.imag, minlength=n_bal)
    )
    th_off = -1j * off_term
    v_off = off_term * inv_v[y_nodes[off_mask]]
    th_own = 1j * off_sum
    v_own = y_diag_conj[bal_pos] * voltage[bal_pos] + sum_all
    b_refs = [th_off.real, th_off.imag, v_off.real, v_off.imag, th_own.real, th_own.imag, v_own.real, v_own.imag]
    for arr_n, arr_r in zip(b_outs, b_refs):
        assert np.allclose(arr_n, arr_r, rtol=1e-12, atol=1e-12)

    # 4. .meas C++ 单遍解析核与 Python 分块解析器 100% 逐列等价性（含 status 列与不含 status 列）
    for with_status in (False, True):
        f_meas = tmp_path / f"sample_{int(with_status)}.meas"
        hdr = "@ idx name dev_type dev_name meas_type weight valid value" + (" status" if with_status else "")
        rows_txt = ["<Measurement>", hdr]
        statuses = ("NORMAL", "invalid", "PSEUDO", "3", "0")
        for i in range(1, 201):
            dev = f"BUS_{(i % 40) + 1}"
            dt = "ACNode" if i % 3 else "ACBranch"
            mt = "V" if i % 3 == 1 else ("q_from" if i % 15 == 0 else "P_FROM")
            w_val = 100.0 + (i % 7) * 0.125
            vld = 0 if i % 11 == 0 else 1
            val = ((-1) ** i) * (1.2345e-2 * i)
            st_sfx = f" {statuses[i % len(statuses)]}" if with_status else ""
            rows_txt.append(f"# {i} m_{i} {dt} {dev} {mt} {w_val:.6f} {vld} {val:.8e}{st_sfx}")
        rows_txt.append("</Measurement>")
        f_meas.write_text("\n".join(rows_txt) + "\n", encoding="utf-8")

        ppc_nat = mam._try_parse_meas_ppc_bulk_bytes(f_meas, include_strings=False, include_matrix=True)
        orig_fn = mam._NATIVE_PARSE_MEAS_BULK_BYTES
        try:
            mam._NATIVE_PARSE_MEAS_BULK_BYTES = None
            ppc_py = mam._try_parse_meas_ppc_bulk_bytes(f_meas, include_strings=False, include_matrix=True)
        finally:
            mam._NATIVE_PARSE_MEAS_BULK_BYTES = orig_fn

        assert ppc_nat is not None and ppc_py is not None
        for key in (
            "idx_array",
            "device_type_code_array",
            "meas_type_code_array",
            "valid_array",
            "status_array",
            "device_name_id_array",
            "angle_mask_array",
        ):
            assert np.array_equal(ppc_nat[key], ppc_py[key]), f"mismatch on {key}"
        assert np.allclose(ppc_nat["weight_array"], ppc_py["weight_array"], rtol=1e-14, atol=1e-14)
        assert np.allclose(ppc_nat["value_array"], ppc_py["value_array"], rtol=1e-14, atol=1e-14)
        assert list(ppc_nat["device_names"]) == list(ppc_py["device_names"])
        assert ppc_nat["device_name_id_by_bytes"] == ppc_py["device_name_id_by_bytes"]


def test_fluid_se_vectorized_observability_and_bad_data_removal(tmp_path):
    """验证流体网络向量化求值/雅可比精度、50% 盲区 O(N) 补齐及双上限精确杠杆坏数据剔除。"""
    from lfcore.heat_lf import HeatPowerFlowCalc
    from lfcore.steam_lf import SteamPowerFlowCalc
    from model.heat_model import load_heat_network_from_e_file
    from model.meas_model import Measurement
    from model.steam_model import load_steam_network_from_e_file
    from secore.heat_se import HeatStateEstimator
    from secore.steam_se import SteamStateEstimator

    lf_params = algorithm_parameters.PowerFlowParameters(
        tol=1e-7, max_iter=100, min_voltage=0.1, divergence_threshold=1e6
    )

    # 1. 自包含 25 节点蒸汽网（含管段、阀门、减压器、源、负荷）
    n_s = 25
    steam_lines = [
        "<SteamMedium>",
        "@ density compressibility molar_mass temperature heat_capacity ambient_enthalpy reference_temperature reference_enthalpy feedwater_enthalpy flow_factor",
        "# 4.0 1.0 0.018 473.15 2.08 419.0 100.0 2676.0 419.0 1.0",
        "</SteamMedium>",
        "<SteamNode>",
        "@ idx name pressure enthalpy temperature run_stat",
    ]
    for i in range(1, n_s + 1):
        p_init = 10.0 - 0.015 * (i // 2)
        steam_lines.append(f"# {i} s_n{i} {p_init:.4f} 3000.0 255.76923 1")
    steam_lines += [
        "</SteamNode>",
        "<SteamSource>",
        "@ idx name node control_type pressure_set flow_set alpha flow_min flow_max enthalpy_set run_stat",
        "# 1 s_src 1 PRESSURE 10.0 0.0 1.0 0.0 5.0 3000.0 1",
        "</SteamSource>",
        "<SteamLoad>",
        "@ idx name node flow_set condensate_enthalpy run_stat",
    ]
    for k, nd in enumerate(range(13, n_s + 1), start=1):
        steam_lines.append(f"# {k} s_ld_{k} {nd} 0.05 419.0 1")
    steam_lines += [
        "</SteamLoad>",
        "<SteamPipe>",
        "@ idx name i_node j_node conductance heat_loss run_stat",
    ]
    pid = 1
    valve_rows = []
    red_rows = []
    for child in range(2, n_s + 1):
        parent = child // 2
        if child == 2:
            red_rows.append(f"# 1 s_red_1_2 1 2 RATIO 1.0 0.0 2.0e-6 1")
        elif child == 3:
            valve_rows.append(f"# 1 s_val_1_3 1 3 OPEN 1.0 0.0 1.5e-6 1")
        else:
            steam_lines.append(f"# {pid} s_pipe_{parent}_{child} {parent} {child} 1.0 2.0e-6 1")
            pid += 1
    steam_lines += [
        "</SteamPipe>",
        "<SteamValve>",
        "@ idx name i_node j_node control_type conductance flow_set heat_loss run_stat",
        *valve_rows,
        "</SteamValve>",
        "<SteamPressureReducer>",
        "@ idx name i_node j_node control_type ratio flow_set heat_loss run_stat",
        *red_rows,
        "</SteamPressureReducer>",
    ]
    steam_e = tmp_path / "steam_unit.e"
    steam_e.write_text("\n".join(steam_lines) + "\n", encoding="utf-8")

    s_net_true = load_steam_network_from_e_file(str(steam_e))
    s_lf = SteamPowerFlowCalc(s_net_true, parameters=lf_params, result_mode="none")
    assert s_lf.run() == 0
    s_net_true.prepare()

    # 构造覆盖节点压力/焓/温、管段流量/端压/下游焓/下游温、负荷热的量测文件
    meas_specs = []
    for i in range(n_s):
        nm = f"s_n{i + 1}"
        meas_specs.append(("SteamNode", nm, "PRESSURE", i))
        meas_specs.append(("SteamNode", nm, "ENTHALPY", i))
        if i % 3 == 0:
            meas_specs.append(("SteamNode", nm, "TEMPERATURE", i))
    for epos, edge in enumerate(s_net_true.edges):
        dt = "SteamPressureReducer" if edge.name.startswith("s_red_") else (
            "SteamValve" if edge.name.startswith("s_val_") else "SteamPipe"
        )
        ni = int(s_net_true.edge_i[epos])
        meas_specs.append((dt, edge.name, "FLOW_FROM", ni))
        meas_specs.append((dt, edge.name, "PRESSURE_FROM", ni))
        meas_specs.append((dt, edge.name, "H_TO", ni))
        if epos % 4 == 0:
            meas_specs.append((dt, edge.name, "T_TO", ni))
    meas_specs.append(("SteamLoad", "s_ld_1", "HEAT", 12))

    dummy = [
        Measurement(idx + 1, f"m_{idx + 1}", dt, dn, mt, 100.0, True, 0.0)
        for idx, (dt, dn, mt, _nd) in enumerate(meas_specs)
    ]
    ref_s = SteamStateEstimator(s_net_true, measurements=dummy, parameters=SE_PARAMS, flat_start=False)
    ref_s.prepare()
    x_true = ref_s.initial_state(flat_start=False)
    if ref_s.n_regulated > 0 and getattr(s_lf, "edge_flow", None) is not None:
        x_true[ref_s.base_regulated_flow : ref_s.base_supply_temperature] = np.asarray(
            s_lf.edge_flow, dtype=np.float64
        )[s_net_true.regulated_edge_pos]
    h_true = ref_s.evaluate(x_true)

    # 1a. 中心有限差分核验向量化解析雅可比逐元素一致
    H_an = ref_s.jacobian_sparse(x_true).toarray()
    eps = 1e-6
    for col in range(ref_s.state_count):
        xp = x_true.copy()
        xm = x_true.copy()
        step = eps * max(1.0, abs(float(x_true[col])) * 1e-2)
        xp[col] += step
        xm[col] -= step
        fd_col = (ref_s.evaluate(xp) - ref_s.evaluate(xm)) / (2.0 * step)
        assert np.allclose(H_an[:, col], fd_col, rtol=1e-4, atol=1e-5), f"Steam jac mismatch at col={col}"

    # 1b. 写入 .meas（注入 3 条大幅坏数据：2 条节点压力 + 1 条节点焓值）校验双上限精准剔除
    bad_targets = {("SteamNode", "s_n4", "PRESSURE"), ("SteamNode", "s_n9", "PRESSURE"), ("SteamNode", "s_n1", "ENTHALPY")}
    bad_idxs = set()
    m_lines = ["<Measurement>", "@ idx name dev_type dev_name meas_type weight valid value"]
    for idx, (dt, dn, mt, _nd) in enumerate(meas_specs):
        val0 = float(h_true[idx])
        scale = max(abs(val0), 1.0 if "FLOW" not in mt else 0.1)
        sigma = 0.005 * scale
        w = 1.0 / (sigma * sigma)
        if (dt, dn, mt) in bad_targets:
            val = val0 * 1.35
            bad_idxs.add(idx + 1)
        else:
            val = val0
        m_lines.append(f"# {idx + 1} m_{idx + 1} {dt} {dn} {mt} {w:.6g} 1 {val:.8g}")
    m_lines.append("</Measurement>")
    steam_m = tmp_path / "steam_bad.meas"
    steam_m.write_text("\n".join(m_lines) + "\n", encoding="utf-8")

    s_net_bad = load_steam_network_from_e_file(str(steam_e))
    s_est = SteamStateEstimator(
        s_net_bad,
        str(steam_m),
        parameters=SE_PARAMS.with_overrides(bad_threshold=4.0, max_remove=6, max_remove_per_round=2),
        flat_start=True,
    )
    res_bad, removed = s_est.estimate_with_bad_data_removal(threshold=4.0, max_remove=6, max_remove_per_round=2)
    assert res_bad.converged
    removed_ids = {int(it.measurement.idx) for it in removed}
    assert bad_idxs.issubset(removed_ids), f"expected {bad_idxs} in {removed_ids}"
    assert len(removed_ids) <= 4
    p_true = np.sqrt(np.maximum(x_true[: s_est.n_potential], 1e-12))
    p_est = np.sqrt(np.maximum(res_bad.x[: s_est.n_potential], 1e-12))
    assert float(np.max(np.abs(p_est - p_true) / np.maximum(p_true, 1e-6))) < 0.01

    # 1c. 50% 盲区 O(N) 可观测性定向补齐并满秩收敛
    blind_lines = ["<Measurement>", "@ idx name dev_type dev_name meas_type weight valid value"]
    for idx, (dt, dn, mt, nd) in enumerate(meas_specs):
        val0 = float(h_true[idx])
        scale = max(abs(val0), 1.0 if "FLOW" not in mt else 0.1)
        w = 1.0 / ((0.01 * scale) ** 2)
        vld = 0 if (nd % 2 == 1) else 1
        blind_lines.append(f"# {idx + 1} m_{idx + 1} {dt} {dn} {mt} {w:.6g} {vld} {val0:.8g}")
    blind_lines.append("</Measurement>")
    steam_blind_m = tmp_path / "steam_blind.meas"
    steam_blind_m.write_text("\n".join(blind_lines) + "\n", encoding="utf-8")

    s_net_blind = load_steam_network_from_e_file(str(steam_e))
    s_blind = SteamStateEstimator(
        s_net_blind,
        str(steam_blind_m),
        parameters=SE_PARAMS.with_overrides(targeted_pseudo_measurement_max=500),
        flat_start=True,
    )
    obs_blind = s_blind.analyze_observability(add_pseudo=True)
    assert obs_blind.observable and obs_blind.rank == s_blind.state_count
    res_blind = s_blind.estimate(observability=obs_blind)
    assert res_blind.converged

    # 2. 自包含 8 节点热网向量化温度求值与雅可比有限差分一致性校验
    heat_lines = [
        "<HeatMedium>",
        "@ density heat_capacity ambient_temperature temperature flow_factor",
        "# 998.0 4.186 20.0 353.15 1.0",
        "</HeatMedium>",
        "<HeatNode>",
        "@ idx name pressure temperature supply_temperature return_temperature run_stat",
        "# 1 h_n1 10.0 90.0 90.0 70.0 1",
        "# 2 h_n2 9.95 89.5 89.5 69.5 1",
        "# 3 h_n3 9.90 89.0 89.0 69.0 1",
        "# 4 h_n4 9.85 88.5 88.5 68.5 1",
        "</HeatNode>",
        "<HeatSource>",
        "@ idx name node control_type pressure_set flow_set supply_temperature run_stat",
        "# 1 h_src 1 PRESSURE 10.0 0.0 90.0 1",
        "</HeatSource>",
        "<HeatLoad>",
        "@ idx name node flow_set return_temperature run_stat",
        "# 1 h_ld1 3 0.2 68.0 1",
        "# 2 h_ld2 4 0.2 68.0 1",
        "</HeatLoad>",
        "<HeatPipe>",
        "@ idx name i_node j_node conductance heat_loss run_stat",
        "# 1 h_p12 1 2 1.0 1.0e-3 1",
        "# 2 h_p23 2 3 1.0 1.0e-3 1",
        "# 3 h_p24 2 4 1.0 1.0e-3 1",
        "</HeatPipe>",
    ]
    heat_e = tmp_path / "heat_unit.e"
    heat_e.write_text("\n".join(heat_lines) + "\n", encoding="utf-8")
    h_net = load_heat_network_from_e_file(str(heat_e))
    h_lf = HeatPowerFlowCalc(h_net, parameters=lf_params, result_mode="none")
    assert h_lf.run() == 0
    h_net.prepare()
    h_meas = [
        Measurement(1, "hm1", "HeatNode", "h_n1", "PRESSURE", 100.0, True, 0.0),
        Measurement(2, "hm2", "HeatNode", "h_n2", "PRESSURE", 100.0, True, 0.0),
        Measurement(3, "hm3", "HeatNode", "h_n3", "PRESSURE", 100.0, True, 0.0),
        Measurement(4, "hm4", "HeatNode", "h_n4", "PRESSURE", 100.0, True, 0.0),
        Measurement(5, "hm5", "HeatNode", "h_n1", "T_SUPPLY", 100.0, True, 0.0),
        Measurement(6, "hm6", "HeatNode", "h_n2", "T_SUPPLY", 100.0, True, 0.0),
        Measurement(7, "hm7", "HeatNode", "h_n3", "T_SUPPLY", 100.0, True, 0.0),
        Measurement(8, "hm8", "HeatNode", "h_n4", "T_SUPPLY", 100.0, True, 0.0),
        Measurement(9, "hm9", "HeatNode", "h_n1", "T_RETURN", 100.0, True, 0.0),
        Measurement(10, "hm10", "HeatNode", "h_n2", "T_RETURN", 100.0, True, 0.0),
        Measurement(11, "hm11", "HeatNode", "h_n3", "T_RETURN", 100.0, True, 0.0),
        Measurement(12, "hm12", "HeatNode", "h_n4", "T_RETURN", 100.0, True, 0.0),
        Measurement(13, "hm13", "HeatPipe", "h_p12", "FLOW_FROM", 100.0, True, 0.0),
        Measurement(14, "hm14", "HeatPipe", "h_p23", "TS_FROM", 100.0, True, 0.0),
        Measurement(15, "hm15", "HeatPipe", "h_p24", "TR_TO", 100.0, True, 0.0),
    ]
    h_est = HeatStateEstimator(h_net, measurements=h_meas, parameters=SE_PARAMS, flat_start=False)
    h_est.prepare()
    xh = h_est.initial_state(flat_start=False)
    zh = h_est.evaluate(xh)
    for m_obj, v_val in zip(h_meas, zh.tolist()):
        m_obj.value = float(v_val)
    h_est._rebuild_measurement_groups()
    Hh_an = h_est.jacobian_sparse(xh).toarray()
    for col in range(h_est.state_count):
        xp = xh.copy()
        xm = xh.copy()
        xp[col] += 1e-6
        xm[col] -= 1e-6
        fd_col = (h_est.evaluate(xp) - h_est.evaluate(xm)) / 2e-6
        assert np.allclose(Hh_an[:, col], fd_col, rtol=1e-4, atol=1e-5), f"Heat jac mismatch at col={col}"
    obs_h = h_est.analyze_observability(add_pseudo=True)
    assert obs_h.observable
    res_h = h_est.estimate(observability=obs_h)
    assert res_h.converged


def test_fluid_table_backed_runtime_and_pardiso_cholmod_symbolic_reuse(tmp_path):
    """验证流体表驱动零对象编译与对象路径逐位等价、十万级稀疏杠杆上限、奇异矩阵禁稠密 SVD 及 CHOLMOD 符号复用。"""
    from scipy.sparse import csc_matrix, csr_matrix
    from model.gas_model import load_gas_network_from_e_file
    from model.meas_model import Measurement, TableBackedMeasurementList
    from secore.gas_se import GasStateEstimator
    from secore.mkl_pardiso import (
        MKLPardisoFactor,
        build_upper_csr_from_aat,
        is_mkl_pardiso_available,
    )
    from secore.se_math import SEScaleProfile, inverse_gain_for_bad_data

    # 1. 验证 40w 状态规模档案启用稀疏选元求逆（覆盖 10w 节点 AC），且 >512 阶奇异矩阵不跌落稠密 pinv SVD
    prof_400k = SEScaleProfile.for_problem(400_000, 900_000, 3_600_000, multi_solve=True)
    assert prof_400k.sparse_leverage_max_state >= 500_000
    singular_520 = csr_matrix((520, 520), dtype=np.float64)
    assert inverse_gain_for_bad_data(singular_520, dense_state_limit=1000) is None

    # 2. 验证流体 TableBackedMeasurementList 零对象绑定/向量化编译路径与显式对象列表路径逐位等价
    gas_lines = [
        "<GasMedium>",
        "@ density compressibility molar_mass temperature flow_factor",
        "# 0.8 1.0 0.018 288.15 1.0",
        "</GasMedium>",
        "<GasNode>",
        "@ idx name pressure run_stat",
    ]
    for i in range(1, 16):
        gas_lines.append(f"# {i} gn_{i} {10.0 - 0.02 * i:.4f} 1")
    gas_lines += [
        "</GasNode>",
        "<GasSource>",
        "@ idx name node control_type pressure_set flow_set alpha flow_min flow_max run_stat",
        "# 1 gsrc 1 PRESSURE 10.0 0.0 1.0 0.0 5.0 1",
        "</GasSource>",
        "<GasLoad>",
        "@ idx name node flow_set run_stat",
    ]
    for k, nd in enumerate(range(8, 16), start=1):
        gas_lines.append(f"# {k} gld_{k} {nd} 0.1 1")
    gas_lines += [
        "</GasLoad>",
        "<GasPipe>",
        "@ idx name i_node j_node conductance run_stat",
    ]
    for pid, child in enumerate(range(2, 16), start=1):
        gas_lines.append(f"# {pid} gp_{child // 2}_{child} {child // 2} {child} 1.0 1")
    gas_lines.append("</GasPipe>")
    gas_e = tmp_path / "gas_tbl.e"
    gas_e.write_text("\n".join(gas_lines) + "\n", encoding="utf-8")

    meas_rows = ["<Measurement>", "@ idx name dev_type dev_name meas_type weight valid value"]
    mid = 1
    for i in range(1, 16):
        meas_rows.append(f"# {mid} m_{mid} GasNode gn_{i} PRESSURE 100.0 1 {10.0 - 0.02 * i:.6f}")
        mid += 1
    for child in range(2, 16):
        meas_rows.append(f"# {mid} m_{mid} GasPipe gp_{child // 2}_{child} FLOW_FROM 100.0 1 0.15")
        mid += 1
    meas_rows.append("</Measurement>")
    gas_m = tmp_path / "gas_tbl.meas"
    gas_m.write_text("\n".join(meas_rows) + "\n", encoding="utf-8")

    net1 = load_gas_network_from_e_file(str(gas_e))
    est_tbl = GasStateEstimator(net1, str(gas_m), parameters=SE_PARAMS, flat_start=True)
    est_tbl.prepare()
    assert isinstance(est_tbl.active_measurements, TableBackedMeasurementList)

    net2 = load_gas_network_from_e_file(str(gas_e))
    raw_objs = Measurement.read_from_file(gas_m)
    est_obj = GasStateEstimator(net2, measurements=raw_objs, parameters=SE_PARAMS, flat_start=True)
    est_obj.prepare()

    x0 = est_tbl.initial_state()
    assert np.allclose(est_tbl.evaluate(x0), est_obj.evaluate(x0), rtol=1e-13, atol=1e-13)
    assert np.allclose(est_tbl.jacobian_sparse(x0).toarray(), est_obj.jacobian_sparse(x0).toarray(), rtol=1e-13, atol=1e-13)
    res_tbl = est_tbl.estimate()
    res_obj = est_obj.estimate()
    assert res_tbl.converged and res_obj.converged
    assert np.allclose(res_tbl.x, res_obj.x, rtol=1e-11, atol=1e-11)

    # 3. 若 MKL PARDISO 与 CHOLMOD 均可用，验证同稀疏模式下多次数值复分解复用 _cholmod_symbolic_factor
    from secore.mkl_pardiso import CHOLMOD_ANALYZE as _MP_CHOLMOD_ANALYZE
    if is_mkl_pardiso_available() and _MP_CHOLMOD_ANALYZE is not None:
        rng = np.random.default_rng(20261125)
        n_s = 120
        rows, cols, vals = [], [], []
        rid = 0
        for i in range(n_s):
            rows.append(rid); cols.append(i); vals.append(1.0); rid += 1
            if i + 1 < n_s:
                rows.extend([rid, rid]); cols.extend([i, i + 1]); vals.extend([1.0, -0.8]); rid += 1
        H = csr_matrix((vals, (rows, cols)), shape=(rid, n_s), dtype=np.float64)
        w1 = rng.uniform(1.0, 4.0, size=rid)
        w2 = rng.uniform(1.0, 4.0, size=rid)
        A1 = H.multiply(np.sqrt(w1)[:, None]).T.tocsc()
        A2 = H.multiply(np.sqrt(w2)[:, None]).T.tocsc()
        ia, ja, a1, pat = build_upper_csr_from_aat(A1)
        _, _, a2, _ = build_upper_csr_from_aat(A2, cached_pattern=pat)
        pfac = MKLPardisoFactor(n_s, ia, ja, upper_pattern=pat)
        try:
            pfac.factorize_inplace(a1, aat_operand=A1)
            f1 = pfac.materialize_cholmod_factor(ordering_method="amd")
            assert f1 is not None
            sym_ref = pfac._cholmod_symbolic_factor
            pfac.factorize_inplace(a2, aat_operand=A2)
            assert pfac._cholmod_materialized is None
            assert pfac._cholmod_symbolic_factor is sym_ref
            f2 = pfac.materialize_cholmod_factor(ordering_method="amd")
            assert f2 is not None
            assert pfac._cholmod_symbolic_factor is sym_ref
            rhs = rng.normal(size=n_s)
            assert np.allclose(f2(rhs), pfac.solve(rhs), rtol=1e-11, atol=1e-11)
        finally:
            pfac.close()


def test_fluid_bad_data_pressure_explosion_rollback_and_fullstep_damping(tmp_path):
    """验证流体删坏压力上界爆炸回滚拦截及满步振荡自动切入曲率阻尼收敛。"""
    from model.steam_model import load_steam_network_from_e_file
    from secore.steam_se import SteamStateEstimator

    # 构造 8 节点树状蒸汽网：叶节点 8 的连接管 sp_4_8 注入显著大误差流量（-15.0 vs 真值 ~0.25），
    # 若误删节点 8 的压力量测会由该坏流量反算出压力爆炸，验证压力上界回滚保护拦截并正确剔除坏流量。
    lines = [
        "<SteamMedium>",
        "@ density compressibility molar_mass temperature heat_capacity ambient_enthalpy reference_temperature reference_enthalpy feedwater_enthalpy flow_factor",
        "# 4.0 1.0 0.018 473.15 2.08 419.0 100.0 2676.0 419.0 1.0",
        "</SteamMedium>",
        "<SteamNode>",
        "@ idx name pressure enthalpy temperature run_stat",
    ]
    for i in range(1, 9):
        lines.append(f"# {i} sn_{i} {10.0 - 0.02 * i:.4f} 3000.0 255.76923 1")
    lines.append("</SteamNode>")
    lines.append("<SteamSource>\n@ idx name node control_type pressure_set flow_set alpha flow_min flow_max enthalpy_set run_stat\n# 1 ssrc_1 1 PRESSURE 10.0 0.0 1.0 0.0 5.0 3000.0 1\n</SteamSource>")
    lines.append("<SteamLoad>\n@ idx name node flow_set condensate_enthalpy run_stat")
    for idx_l, nd in enumerate((5, 6, 7, 8), start=1):
        lines.append(f"# {idx_l} sld_{nd} {nd} 0.25 419.0 1")
    lines.append("</SteamLoad>")
    lines.append("<SteamPipe>\n@ idx name i_node j_node conductance heat_loss run_stat")
    for pid, child in enumerate(range(2, 9), start=1):
        lines.append(f"# {pid} sp_{child // 2}_{child} {child // 2} {child} 1.0 1e-6 1")
    lines.append("</SteamPipe>")
    steam_e = tmp_path / "steam_guard.e"
    steam_e.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 用真实状态前向评估构造一致量测，再向叶管 sp_4_8 的 FLOW_FROM 注入大误差
    net_ref = load_steam_network_from_e_file(str(steam_e))
    net_ref.prepare()
    meas_tpl = ["<Measurement>", "@ idx name dev_type dev_name meas_type weight valid value"]
    mid = 1
    for i in range(1, 9):
        meas_tpl.append(f"# {mid} m_{mid} SteamNode sn_{i} PRESSURE 100.0 1 {10.0 - 0.02 * i:.6f}")
        mid += 1
        meas_tpl.append(f"# {mid} m_{mid} SteamNode sn_{i} ENTHALPY 1.0 1 3000.0")
        mid += 1
    for child in range(2, 9):
        meas_tpl.append(f"# {mid} m_{mid} SteamPipe sp_{child // 2}_{child} FLOW_FROM 100.0 1 0.25")
        mid += 1
        meas_tpl.append(f"# {mid} m_{mid} SteamPipe sp_{child // 2}_{child} PRESSURE_FROM 100.0 1 9.9")
        mid += 1
    meas_tpl.append("</Measurement>")
    steam_m = tmp_path / "steam_guard.meas"
    steam_m.write_text("\n".join(meas_tpl) + "\n", encoding="utf-8")
    est_ref = SteamStateEstimator(net_ref, str(steam_m), parameters=SE_PARAMS, flat_start=False)
    est_ref.prepare()
    x_ref = est_ref.initial_state(flat_start=False)
    h_ref = est_ref.evaluate(x_ref)
    meas_real = ["<Measurement>", "@ idx name dev_type dev_name meas_type weight valid value"]
    for idx_row, m_obj in enumerate(est_ref.active_measurements):
        val = float(h_ref[idx_row])
        if m_obj.device_name == "sp_4_8" and m_obj.meas_type == "FLOW_FROM":
            val = -40.0
        meas_real.append(
            f"# {idx_row + 1} m_{idx_row + 1} {m_obj.device_type} {m_obj.device_name} {m_obj.meas_type} {m_obj.weight:.6g} 1 {val:.8g}"
        )
    meas_real.append("</Measurement>")
    steam_m.write_text("\n".join(meas_real) + "\n", encoding="utf-8")

    net = load_steam_network_from_e_file(str(steam_e))
    est = SteamStateEstimator(
        net,
        str(steam_m),
        parameters=SE_PARAMS.with_overrides(bad_threshold=4.0, max_iter=100),
        flat_start=True,
    )
    res, rem = est.estimate_with_bad_data_removal(threshold=4.0, max_remove=10)
    assert res.converged
    pw = float(est.network.potential_power)
    pressures = np.maximum(res.x[: est.n_potential], 1e-12) ** (1.0 / pw)
    assert float(np.min(pressures)) >= 2.0
    assert float(np.max(pressures)) <= 30.0
    # 坏流量测点被剔除后叶节点 8 压力恢复接近真值 ~9.84
    assert abs(float(pressures[7]) - 9.84) < 0.5
    assert any(it.measurement.device_name == "sp_4_8" and it.measurement.meas_type == "FLOW_FROM" for it in rem)


def test_fluid_zero_flow_heat_loss_jacobian_well_conditioned_and_bad_data_no_redundant_id(tmp_path):
    """验证零流量蒸汽管热损雅可比良态无数值爆炸，且删坏跳过临界行时不重复调用 identify_bad_data。"""
    from model.steam_model import load_steam_network_from_e_file
    from secore.steam_se import SteamStateEstimator

    lines = [
        "<SteamMedium>",
        "@ density compressibility molar_mass temperature heat_capacity ambient_enthalpy reference_temperature reference_enthalpy feedwater_enthalpy flow_factor",
        "# 4.0 1.0 0.018 473.15 2.08 419.0 100.0 2676.0 419.0 1.0",
        "</SteamMedium>",
        "<SteamNode>",
        "@ idx name pressure enthalpy temperature run_stat",
        "# 1 sn_1 10.0 3000.0 255.76923 1",
        "# 2 sn_2 9.95 3000.0 255.76923 1",
        "# 3 sn_3 9.95 3000.0 255.76923 1",
        "</SteamNode>",
        "<SteamSource>\n@ idx name node control_type pressure_set flow_set alpha flow_min flow_max enthalpy_set run_stat\n# 1 ssrc_1 1 PRESSURE 10.0 0.0 1.0 0.0 5.0 3000.0 1\n</SteamSource>",
        "<SteamLoad>\n@ idx name node flow_set condensate_enthalpy run_stat\n# 1 sld_2 2 0.25 419.0 1\n</SteamLoad>",
        "<SteamPipe>\n@ idx name i_node j_node conductance heat_loss run_stat\n# 1 sp_1_2 1 2 1.0 1e-6 1\n# 2 sp_2_3 2 3 1.0 1e-6 1\n</SteamPipe>",
    ]
    steam_e = tmp_path / "steam_zero_flow.e"
    steam_e.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 支路 sp_2_3 无负荷故稳态流量近似为 0，在两端放 PRESSURE / H_TO / FLOW_FROM 量测
    meas = [
        "<Measurement>",
        "@ idx name dev_type dev_name meas_type weight valid value",
        "# 1 m_1 SteamNode sn_1 PRESSURE 100.0 1 10.0",
        "# 2 m_2 SteamNode sn_2 PRESSURE 100.0 1 9.95",
        "# 3 m_3 SteamNode sn_3 PRESSURE 100.0 1 9.9499",
        "# 4 m_4 SteamNode sn_1 ENTHALPY 1e-3 1 3000.0",
        "# 5 m_5 SteamNode sn_2 ENTHALPY 1e-3 1 3000.0",
        "# 6 m_6 SteamNode sn_3 ENTHALPY 1e-3 1 3000.0",
        "# 7 m_7 SteamPipe sp_1_2 FLOW_FROM 100.0 1 0.9975",
        "# 8 m_8 SteamPipe sp_2_3 FLOW_FROM 100.0 1 0.0005",
        "# 9 m_9 SteamPipe sp_2_3 H_TO 1e-3 1 2997.42",
        "</Measurement>",
    ]
    steam_m = tmp_path / "steam_zero_flow.meas"
    steam_m.write_text("\n".join(meas) + "\n", encoding="utf-8")

    net = load_steam_network_from_e_file(str(steam_e))
    est = SteamStateEstimator(net, str(steam_m), parameters=SE_PARAMS.with_overrides(max_iter=100), flat_start=True)
    est.prepare()
    obs = est.analyze_observability(add_pseudo=True)
    # 1. 在极微正流量平台段内（|f| = sqrt(1e-7) ≈ 3.16e-4 < 1e-3）校验解析雅可比与中心差分吻合且量级有界
    x_probe = est.initial_state(flat_start=False)
    x_probe[2] = x_probe[1] - 1e-7
    if int(getattr(est, "n_passive_flow", 0)) > 0 and est._mixed_active():
        # 混合列式：无源支路流量为独立状态 q，探针点须与势能一致（q = f(π)），才落在同一极微正流量平台段
        x_probe[est.base_passive_flow : est.base_supply_temperature] = est._classic_passive_flows(x_probe[: est.n_potential])
    H_ana = est.jacobian_sparse(x_probe).toarray()
    assert float(np.max(np.abs(H_ana))) < 1e4
    eps = 1e-9
    H_num = np.zeros_like(H_ana)
    for j in range(x_probe.size):
        dx = np.zeros_like(x_probe)
        dx[j] = eps
        H_num[:, j] = (est.evaluate(x_probe + dx) - est.evaluate(x_probe - dx)) / (2.0 * eps)
    assert np.allclose(H_ana, H_num, rtol=1e-4, atol=1e-4)

    # 2. 求解后信息矩阵良态无负特征值，且删坏在遇临界行跳过时不会无限重复调用 identify_bad_data
    res = est.estimate(observability=obs)
    assert res.converged
    G = res.gain.toarray()
    eigs = np.linalg.eigvalsh(G)
    assert float(eigs.min()) > 0.0
    assert float(eigs.max() / max(eigs.min(), 1e-30)) < 1e14

    call_cnt = {"n": 0}
    orig_id = est.identify_bad_data

    def counted_id(*args, **kwargs):
        call_cnt["n"] += 1
        return orig_id(*args, **kwargs)

    est.identify_bad_data = counted_id
    res2, rem2 = est.estimate_with_bad_data_removal(threshold=0.01, max_remove=5)
    assert res2.converged
    # 每次成功删坏最多触发 1 次重识 + 1 次收尾（绝不因跳过临界行暴增至数十次）
    assert call_cnt["n"] <= len(rem2) + 2


def test_multi_energy_ac_fluid_identify_bad_data_no_delegate_crash_and_fast_converge(tmp_path):
    """验证纯 AC+流体多能耦合（不含 DC）辨识与剔除坏数据不误委派崩溃，且跨能域尺度不变阻尼快速收敛。"""
    # 构造 AC(6节点) + Gas(6节点) 多能系统（不含 DC，此前必触发 delegate.identify_bad_data RuntimeError）
    e_text = "\n".join(
        [
            "<Model>",
            "@ p_base u_unit p_unit i_unit",
            "# 100.0 kV MW kA",
            "</Model>",
            "<ACNode>",
            "@ idx name vbase voltage angle isl run_stat",
            "# 1 ac_1 110.0 110.0 0.0 1 1",
            "# 2 ac_2 110.0 110.0 0.0 1 1",
            "# 3 ac_3 110.0 110.0 0.0 1 1",
            "# 4 ac_4 110.0 110.0 0.0 1 1",
            "# 5 ac_5 110.0 110.0 0.0 1 1",
            "# 6 ac_6 110.0 110.0 0.0 1 1",
            "</ACNode>",
            "<ACBranch>",
            "@ idx name i_node j_node r x b run_stat",
            "# 1 br_1_2 1 2 0.008 0.04 0.005 1",
            "# 2 br_2_3 2 3 0.008 0.04 0.005 1",
            "# 3 br_3_4 3 4 0.008 0.04 0.005 1",
            "# 4 br_4_5 4 5 0.008 0.04 0.005 1",
            "# 5 br_5_6 5 6 0.008 0.04 0.005 1",
            "# 6 br_6_1 6 1 0.010 0.05 0.005 1",
            "</ACBranch>",
            "<ACGenerator>",
            "@ idx name node control_type p_set q_set v_set alpha run_stat",
            "# 1 g_slack 1 SLACK 0.0 0.0 111.0 1.0 1",
            "</ACGenerator>",
            "<ACLoad>",
            "@ idx name node pbase pv0 pv1 pv2 qbase qv0 qv1 qv2 run_stat",
            "# 1 ld_2 2 0.2 1.0 0.0 0.0 0.05 1.0 0.0 0.0 1",
            "# 2 ld_3 3 0.2 1.0 0.0 0.0 0.05 1.0 0.0 0.0 1",
            "# 3 ld_4 4 0.2 1.0 0.0 0.0 0.05 1.0 0.0 0.0 1",
            "# 4 ld_5 5 0.2 1.0 0.0 0.0 0.05 1.0 0.0 0.0 1",
            "# 5 ld_6 6 0.2 1.0 0.0 0.0 0.05 1.0 0.0 0.0 1",
            "</ACLoad>",
            "<GasMedium>",
            "@ density compressibility molar_mass temperature flow_factor",
            "# 0.8 1.0 0.018 288.15 1.0",
            "</GasMedium>",
            "<GasNode>",
            "@ idx name pressure run_stat",
            "# 1 gn_1 10.0 1",
            "# 2 gn_2 9.95 1",
            "# 3 gn_3 9.90 1",
            "# 4 gn_4 9.88 1",
            "# 5 gn_5 9.85 1",
            "# 6 gn_6 9.82 1",
            "</GasNode>",
            "<GasSource>",
            "@ idx name node control_type pressure_set flow_set alpha flow_min flow_max run_stat",
            "# 1 gsrc_1 1 PRESSURE 10.0 0.0 1.0 0.0 10.0 1",
            "</GasSource>",
            "<GasLoad>",
            "@ idx name node flow_set run_stat",
            "# 1 gld_4 4 0.2 1",
            "# 2 gld_5 5 0.2 1",
            "# 3 gld_6 6 0.2 1",
            "</GasLoad>",
            "<GasPipe>",
            "@ idx name i_node j_node conductance run_stat",
            "# 1 gp_1_2 1 2 1.0 1",
            "# 2 gp_2_3 2 3 1.0 1",
            "# 3 gp_3_4 3 4 1.0 1",
            "# 4 gp_3_5 3 5 1.0 1",
            "# 5 gp_4_6 4 6 1.0 1",
            "# 6 gp_5_6 5 6 1.0 1",
            "</GasPipe>",
        ]
    )
    e_path = tmp_path / "me_ac_gas.e"
    e_path.write_text(e_text + "\n", encoding="utf-8")

    # 分别以 AC 真实潮流 + Gas 初始状态构造物理一致的跨能域量测，并向气网节点与电网支路各注入 1 条显著坏数据
    from lfcore.ac_lf import ACPowerFlowCalc
    from model.ac_array_model import build_ac_ppc_from_e_file
    from model.gas_model import load_gas_network_from_e_file
    from model.meas_model import Measurement
    from secore.gas_se import GasStateEstimator

    lf_ac = ACPowerFlowCalc(build_ac_ppc_from_e_file(e_path), parameters=LF_PARAMS, keep_node_objects=False, verbose=False)
    lf_ac.prepare()
    assert lf_ac.run(result_mode="array") == 0

    ac_specs = [("ACNode", f"ac_{i}", "V") for i in range(1, 7)] + [
        ("ACBranch", f"br_{u}_{v}", mt)
        for (u, v) in ((1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 1))
        for mt in ("P_FROM", "Q_FROM", "P_TO", "Q_TO")
    ]
    gas_specs = [("GasNode", f"gn_{i}", "PRESSURE") for i in range(1, 7)] + [
        ("GasPipe", f"gp_{u}_{v}", "FLOW_FROM")
        for (u, v) in ((1, 2), (2, 3), (3, 4), (3, 5), (4, 6), (5, 6))
    ]
    ac_tpl = ["<Measurement>", "@ idx name dev_type dev_name meas_type weight valid value"]
    for k, (dt, dn, mt) in enumerate(ac_specs, start=1):
        ac_tpl.append(f"# {k} m_{k} {dt} {dn} {mt} 100.0 1 {110.0 if mt == 'V' else 0.1}")
    ac_tpl.append("</Measurement>")
    ac_m_tmp = tmp_path / "ac_tpl.meas"
    ac_m_tmp.write_text("\n".join(ac_tpl) + "\n", encoding="utf-8")
    ac_ref = ACStateEstimator(str(e_path), str(ac_m_tmp), parameters=SE_PARAMS, flat_start=True, auto_prepare=False)
    ac_ref.prepare()
    ac_ref.file_voltage = np.asarray(lf_ac.result["bus"][:, lf_ac.ppc["bus_cols"]["voltage"]], dtype=np.float64).copy()
    ac_ref.file_theta = np.asarray(lf_ac.result["bus"][:, lf_ac.ppc["bus_cols"]["angle"]], dtype=np.float64).copy()
    h_ac = ac_ref.evaluate(ac_ref.initial_state(flat=False))

    g_net = load_gas_network_from_e_file(str(e_path))
    g_net.prepare()
    g_dummy = [Measurement(i + 1, f"gm_{i + 1}", gas_specs[i][0], gas_specs[i][1], gas_specs[i][2], 100.0, True, 0.0) for i in range(len(gas_specs))]
    g_ref = GasStateEstimator(g_net, measurements=g_dummy, parameters=SE_PARAMS, flat_start=False)
    g_ref.prepare()
    h_gas = g_ref.evaluate(g_ref.initial_state(flat_start=False))

    real_lines = ["<Measurement>", "@ idx name dev_type dev_name meas_type weight valid value"]
    mid = 1
    for i, (dt, dn, mt) in enumerate(ac_specs):
        val = float(h_ac[i]) * (110.0 if mt == "V" else 100.0)
        if dn == "br_3_4" and mt == "P_FROM":
            val += 80.0
        real_lines.append(f"# {mid} m_{mid} {dt} {dn} {mt} 100.0 1 {val:.8g}")
        mid += 1
    for i, (dt, dn, mt) in enumerate(gas_specs):
        val = float(h_gas[i])
        if dn == "gn_5" and mt == "PRESSURE":
            val = 14.5
        real_lines.append(f"# {mid} m_{mid} {dt} {dn} {mt} 100.0 1 {val:.8g}")
        mid += 1
    real_lines.append("</Measurement>")
    m_path = tmp_path / "me_ac_gas.meas"
    m_path.write_text("\n".join(real_lines) + "\n", encoding="utf-8")

    est = HybridStateEstimator(
        str(e_path),
        str(m_path),
        parameters=SE_PARAMS.with_overrides(bad_threshold=4.0, max_iter=100),
        flat_start=True,
        auto_prepare=False,
    )
    est.prepare()
    res0 = est.estimate()
    assert res0.converged
    bad0, _ = est.identify_bad_data(res0, threshold=4.0)
    assert len(bad0) >= 2
    res_clean, removed = est.estimate_with_bad_data_removal(threshold=4.0, max_remove=5)
    assert res_clean.converged
    assert len(removed) >= 2
    rem_pairs = {(it.measurement.device_type, it.measurement.meas_type) for it in removed}
    assert ("GasNode", "PRESSURE") in rem_pairs
    assert ("ACBranch", "P_FROM") in rem_pairs


def test_multi_energy_hybrid_ac_dc_gas_reuses_ac_gen_state_col_observable(tmp_path):
    """验证 AC+DC+Gas 含 Gas2AcE 耦合时复用电侧 AC_GEN_P 状态列，不产生全零不可观测列。"""
    hyb_e, hyb_m = _generate_hybrid_case(10, 4, tmp_path)
    hyb_text = hyb_e.read_text(encoding="utf-8")
    # 提取生成的 ACGenerator 编号，选取最后一台（PV 机优先）接入 Gas2AcE
    ac_gen_idxs = []
    in_gen = False
    for ln in hyb_text.splitlines():
        s = ln.strip()
        if s == "<ACGenerator>":
            in_gen = True
        elif s == "</ACGenerator>":
            in_gen = False
        elif in_gen and s.startswith("#"):
            ac_gen_idxs.append(int(s.split()[1]))
    assert ac_gen_idxs
    target_gen_idx = ac_gen_idxs[-1]
    gas_blocks = "\n".join(
        [
            "<GasMedium>",
            "@ density compressibility molar_mass temperature flow_factor",
            "# 0.8 1.0 0.018 288.15 1.0",
            "</GasMedium>",
            "<GasNode>",
            "@ idx name pressure run_stat",
            "# 1 gn_1 10.0 1",
            "# 2 gn_2 9.6 1",
            "# 3 gn_3 9.2 1",
            "</GasNode>",
            "<GasSource>",
            "@ idx name node control_type pressure_set flow_set alpha flow_min flow_max run_stat",
            "# 1 gs_1 1 PRESSURE 10.0 0.0 1.0 0.0 10.0 1",
            "</GasSource>",
            "<GasLoad>",
            "@ idx name node flow_set run_stat",
            "# 1 gld_2 2 0.05 1",
            "# 2 gld_3 3 0.15 1",
            "</GasLoad>",
            "<GasPipe>",
            "@ idx name i_node j_node conductance run_stat",
            "# 1 gp_1_2 1 2 1.0 1",
            "# 2 gp_2_3 2 3 1.0 1",
            "# 3 gp_1_3 1 3 1.0 1",
            "</GasPipe>",
            "<Gas2AcE>",
            "@ idx name idx_gas_load_t1 idx_ac_gen_t2 control_type g2e_coeff run_stat",
            f"# 1 gt_1 1 {target_gen_idx} FLOW 500.0 1",
            "</Gas2AcE>",
        ]
    )
    e_path = tmp_path / "me_ac_dc_gas_reuse.e"
    e_path.write_text(hyb_text + "\n" + gas_blocks + "\n", encoding="utf-8")

    # 在原 AC+DC 量测末尾追加气网压力与流量量测
    base_m_lines = [ln for ln in hyb_m.read_text(encoding="utf-8").splitlines() if ln.strip() != "</Measurement>"]
    max_idx = max(int(ln.split()[1]) for ln in base_m_lines if ln.startswith("#"))
    gas_meas_specs = [
        ("GasNode", "gn_1", "PRESSURE", 10.0),
        ("GasNode", "gn_2", "PRESSURE", 9.6),
        ("GasNode", "gn_3", "PRESSURE", 9.2),
        ("GasPipe", "gp_1_2", "FLOW_FROM", 0.1),
        ("GasPipe", "gp_2_3", "FLOW_FROM", 0.1),
        ("GasPipe", "gp_1_3", "FLOW_FROM", 0.1),
    ]
    for offset, (dt, dn, mt, val) in enumerate(gas_meas_specs, start=1):
        mid = max_idx + offset
        base_m_lines.append(f"# {mid} gm_{mid} {dt} {dn} {mt} 100.0 1 {val}")
    base_m_lines.append("</Measurement>")
    m_path = tmp_path / "me_ac_dc_gas_reuse.meas"
    m_path.write_text("\n".join(base_m_lines) + "\n", encoding="utf-8")

    est = HybridStateEstimator(
        str(e_path),
        str(m_path),
        parameters=SE_PARAMS.with_overrides(max_iter=100),
        flat_start=True,
        auto_prepare=False,
    )
    est.prepare()

    # 1. 验证 Gas2AcE 耦合计划直接复用电侧 AC_GEN_P 状态列（未追加多余控制状态）
    assert len(est.multi_energy_se_coupling_plans) == 1
    plan = est.multi_energy_se_coupling_plans[0]
    assert 0 <= plan.control_col < est.electric_state_count
    assert est.multi_energy_coupling_state_slice.start == est.multi_energy_coupling_state_slice.stop

    # 2. 验证联合雅可比不存在任何全零列且可观测性为 True
    x0 = est._multi_energy_initial_state()
    H0 = est._multi_energy_jacobian_sparse(x0).tocsc()
    col_nnz = np.diff(H0.indptr)
    assert int(np.sum(col_nnz == 0)) == 0
    obs = est._multi_energy_observability_analysis(x0)
    assert obs.observable
    assert obs.rank == est.multi_energy_state_count


def test_steam_near_zero_flow_enthalpy_step_escapes_high_damping_lock(tmp_path):
    """验证含近似零流量管段且两端焓值存在差异的蒸汽网不会锁死在高阻尼慢爬满 200 步。"""
    from model.steam_model import load_steam_network_from_e_file
    from secore.steam_se import SteamStateEstimator

    e_text = "\n".join(
        [
            "<SteamMedium>",
            "@ heat_capacity ambient_enthalpy feedwater_enthalpy reference_enthalpy reference_temperature",
            "# 2.1 2500.0 419.0 2800.0 200.0",
            "</SteamMedium>",
            "<SteamNode>",
            "@ idx name pressure enthalpy run_stat",
            "# 1 sn_1 10.0 3000.0 1",
            "# 2 sn_2 9.95 2990.0 1",
            "# 3 sn_3 9.95 2920.0 1",
            "# 4 sn_4 9.90 2950.0 1",
            "</SteamNode>",
            "<SteamSource>",
            "@ idx name node control_type pressure_set flow_set enthalpy_set alpha flow_min flow_max run_stat",
            "# 1 ss_1 1 PRESSURE 10.0 0.0 3000.0 1.0 0.0 50.0 1",
            "</SteamSource>",
            "<SteamLoad>",
            "@ idx name node flow_set condensate_enthalpy run_stat",
            "# 1 sl_4 4 0.5 419.0 1",
            "</SteamLoad>",
            "<SteamPipe>",
            "@ idx name i_node j_node conductance heat_loss run_stat",
            "# 1 sp_1_2 1 2 1.5 2e-5 1",
            "# 2 sp_2_3 2 3 1.5 2e-5 1",
            "# 3 sp_2_4 2 4 1.5 2e-5 1",
            "# 4 sp_3_4 3 4 1.5 2e-5 1",
            "</SteamPipe>",
        ]
    )
    e_path = tmp_path / "steam_zero_flow.e"
    e_path.write_text(e_text + "\n", encoding="utf-8")

    # 制造节点 2 与节点 3 压差近似 0 但焓值差 90 kJ/kg 的零流量非光滑边界场景
    m_text = "\n".join(
        [
            "<Measurement>",
            "@ idx name dev_type dev_name meas_type weight valid value",
            "# 1 m1 SteamNode sn_1 PRESSURE 400.0 1 10.02",
            "# 2 m2 SteamNode sn_2 PRESSURE 400.0 1 9.95",
            "# 3 m3 SteamNode sn_3 PRESSURE 400.0 1 9.95",
            "# 4 m4 SteamNode sn_4 PRESSURE 400.0 1 9.88",
            "# 5 m5 SteamNode sn_1 ENTHALPY 4.0 1 3010.0",
            "# 6 m6 SteamNode sn_2 ENTHALPY 4.0 1 3035.0",
            "# 7 m7 SteamNode sn_3 ENTHALPY 4.0 1 2945.0",
            "# 8 m8 SteamNode sn_4 ENTHALPY 4.0 1 2960.0",
            "# 9 m9 SteamPipe sp_1_2 FLOW_FROM 100.0 1 1.0",
            "# 10 m10 SteamPipe sp_2_3 FLOW_FROM 100.0 1 0.0",
            "# 11 m11 SteamPipe sp_2_4 FLOW_FROM 100.0 1 0.5",
            "# 12 m12 SteamPipe sp_3_4 FLOW_FROM 100.0 1 0.5",
            "# 13 m13 SteamPipe sp_2_3 H_TO 4.0 1 2990.0",
            "# 14 m14 SteamPipe sp_2_4 H_TO 4.0 1 3030.0",
            "# 15 m15 SteamPipe sp_3_4 H_TO 4.0 1 2950.0",
            "</Measurement>",
        ]
    )
    m_path = tmp_path / "steam_zero_flow.meas"
    m_path.write_text(m_text + "\n", encoding="utf-8")

    net = load_steam_network_from_e_file(str(e_path))
    est = SteamStateEstimator(net, str(m_path), parameters=SE_PARAMS.with_overrides(max_iter=200), flat_start=True)
    est.prepare()
    res = est.estimate()
    assert res.converged
    assert res.iterations < 60


def test_multi_energy_boundary_voltage_warm_start_recovers_and_converges(tmp_path):
    """验证多能耦合在电压紧贴下界 voltage_floor 的恶劣初值下不会于 it=1 误判越界，能够投影恢复并收敛。"""
    hyb_e, hyb_m = _generate_hybrid_case(6, 4, tmp_path)
    gas_blocks = "\n".join(
        [
            "<GasMedium>",
            "@ density compressibility molar_mass temperature flow_factor",
            "# 0.8 1.0 0.018 288.15 1.0",
            "</GasMedium>",
            "<GasNode>",
            "@ idx name pressure run_stat",
            "# 1 gn_1 10.0 1",
            "# 2 gn_2 9.6 1",
            "# 3 gn_3 9.2 1",
            "</GasNode>",
            "<GasSource>",
            "@ idx name node control_type pressure_set flow_set alpha flow_min flow_max run_stat",
            "# 1 gs_1 1 PRESSURE 10.0 0.0 1.0 0.0 10.0 1",
            "</GasSource>",
            "<GasLoad>",
            "@ idx name node flow_set run_stat",
            "# 1 gld_2 2 0.05 1",
            "# 2 gld_3 3 0.15 1",
            "</GasLoad>",
            "<GasPipe>",
            "@ idx name i_node j_node conductance run_stat",
            "# 1 gp_1_2 1 2 1.0 1",
            "# 2 gp_2_3 2 3 1.0 1",
            "# 3 gp_1_3 1 3 1.0 1",
            "</GasPipe>",
        ]
    )
    e_path = tmp_path / "me_wall_recover.e"
    e_path.write_text(hyb_e.read_text(encoding="utf-8") + "\n" + gas_blocks + "\n", encoding="utf-8")

    base_m = [ln for ln in hyb_m.read_text(encoding="utf-8").splitlines() if ln.strip() != "</Measurement>"]
    max_idx = max(int(ln.split()[1]) for ln in base_m if ln.startswith("#"))
    for k, (dt, dn, mt, val) in enumerate(
        [
            ("GasNode", "gn_1", "PRESSURE", 10.0),
            ("GasNode", "gn_2", "PRESSURE", 9.6),
            ("GasNode", "gn_3", "PRESSURE", 9.2),
            ("GasPipe", "gp_1_2", "FLOW_FROM", 0.5),
            ("GasPipe", "gp_2_3", "FLOW_FROM", 0.3),
            ("GasPipe", "gp_1_3", "FLOW_FROM", 0.4),
        ],
        start=1,
    ):
        base_m.append(f"# {max_idx + k} gm_{k} {dt} {dn} {mt} 100.0 1 {val}")
    base_m.append("</Measurement>")
    m_path = tmp_path / "me_wall_recover.meas"
    m_path.write_text("\n".join(base_m) + "\n", encoding="utf-8")

    est = HybridStateEstimator(
        str(e_path),
        str(m_path),
        parameters=SE_PARAMS.with_overrides(max_iter=100),
        flat_start=True,
        auto_prepare=False,
    )
    est.prepare()
    # 人为构造一个母线电压紧贴 voltage_floor 的贴墙初值，验证线搜索先投影不于 it=1 自杀且能收敛
    x_wall = est._multi_energy_initial_state()
    v_cols = est._multi_energy_voltage_cols
    assert v_cols.size > 0
    x_wall[v_cols[-1]] = float(est.voltage_floor) + 1e-5
    res = est._estimate_multi_energy(x0=x_wall)
    assert res.converged
    assert res.iterations < 50


def test_dc_and_hybrid_warm_start_no_lf_para_dependency(tmp_path):
    """验证 DC 与 Hybrid 在 flat_start=False 热启动下不依赖磁盘 data/lf/lf.para，稳定完成潮流种子初始化并收敛。"""
    dc_dir = tmp_path / "dc_warm"
    dc_dir.mkdir(parents=True, exist_ok=True)
    dc_e, dc_m = _generate_dc_case(9, dc_dir, seed=2041)
    dc_est = DCStateEstimator(
        dc_e,
        dc_m,
        parameters=SE_PARAMS.with_overrides(flat_start=False),
        flat_start=False,
    )
    dc_res = dc_est.estimate()
    assert dc_res.converged

    hyb_dir = tmp_path / "hyb_warm"
    hyb_dir.mkdir(parents=True, exist_ok=True)
    hyb_e, hyb_m = _generate_hybrid_case(8, 4, hyb_dir)
    hyb_est = HybridStateEstimator(
        hyb_e,
        hyb_m,
        parameters=SE_PARAMS.with_overrides(flat_start=False),
        flat_start=False,
    )
    hyb_res = hyb_est.estimate()
    assert hyb_res.converged


def test_multi_energy_small_dc_steam_transient_zero_col_converges(tmp_path):
    """验证小规模 DC+Steam 盲区流向翻转产生瞬态零列时，Jacobi 列均衡与零列保护能稳定收敛不奇异退出。"""
    dc_e, dc_m = _generate_dc_case(5, tmp_path, seed=2042)
    steam_blocks = "\n".join(
        [
            "<SteamMedium>",
            "@ heat_capacity ambient_enthalpy feedwater_enthalpy reference_enthalpy reference_temperature",
            "# 2.1 2500.0 419.0 2800.0 200.0",
            "</SteamMedium>",
            "<SteamNode>",
            "@ idx name pressure enthalpy run_stat",
            "# 1 sn_1 10.0 3000.0 1",
            "# 2 sn_2 9.8 2980.0 1",
            "# 3 sn_3 9.7 2960.0 1",
            "</SteamNode>",
            "<SteamSource>",
            "@ idx name node control_type pressure_set flow_set enthalpy_set alpha flow_min flow_max run_stat",
            "# 1 ss_1 1 PRESSURE 10.0 0.0 3000.0 1.0 0.0 50.0 1",
            "</SteamSource>",
            "<SteamLoad>",
            "@ idx name node flow_set condensate_enthalpy run_stat",
            "# 1 sl_3 3 0.3 419.0 1",
            "</SteamLoad>",
            "<SteamPipe>",
            "@ idx name i_node j_node conductance heat_loss run_stat",
            "# 1 sp_1_2 1 2 1.5 2e-5 1",
            "# 2 sp_2_3 2 3 1.5 2e-5 1",
            "</SteamPipe>",
        ]
    )
    e_path = tmp_path / "me_dc_steam_zcol.e"
    e_path.write_text(dc_e.read_text(encoding="utf-8") + "\n" + steam_blocks + "\n", encoding="utf-8")

    # 省略末端节点 sn_3 的直接 ENTHALPY 量测，并注入反号流量诱发流向翻转形成瞬态零列
    m_lines = [ln for ln in dc_m.read_text(encoding="utf-8").splitlines() if ln.strip() != "</Measurement>"]
    max_idx = max(int(ln.split()[1]) for ln in m_lines if ln.startswith("#"))
    extra = [
        ("SteamNode", "sn_1", "PRESSURE", 400.0, 10.0),
        ("SteamNode", "sn_2", "PRESSURE", 400.0, 9.8),
        ("SteamNode", "sn_3", "PRESSURE", 400.0, 9.7),
        ("SteamNode", "sn_1", "ENTHALPY", 4.0, 3000.0),
        ("SteamNode", "sn_2", "ENTHALPY", 4.0, 2980.0),
        ("SteamPipe", "sp_1_2", "FLOW_FROM", 100.0, 0.3),
        ("SteamPipe", "sp_2_3", "FLOW_FROM", 100.0, -0.5),
        ("SteamPipe", "sp_1_2", "H_TO", 4.0, 2980.0),
        ("SteamPipe", "sp_2_3", "H_TO", 4.0, 2960.0),
    ]
    for k, (dt, dn, mt, w, val) in enumerate(extra, start=1):
        m_lines.append(f"# {max_idx + k} sm_{k} {dt} {dn} {mt} {w} 1 {val}")
    m_lines.append("</Measurement>")
    m_path = tmp_path / "me_dc_steam_zcol.meas"
    m_path.write_text("\n".join(m_lines) + "\n", encoding="utf-8")

    est = HybridStateEstimator(
        str(e_path),
        str(m_path),
        parameters=SE_PARAMS.with_overrides(max_iter=100),
        flat_start=True,
        auto_prepare=False,
    )
    est.prepare()
    res, _ = est.estimate_with_bad_data_removal()
    assert res.converged


def test_jacobi_scaled_marquardt_and_hetero_weight_ac_se(tmp_path):
    """验证高异构对角元极差时自动启用 Jacobi 列均衡 Marquardt 阻尼、不泄露缩放因子且异构权 AC 收敛。"""
    from scipy.sparse import csc_matrix
    from secore.se_math import CholmodAAtNormalEquationSolver

    # 构造对角元跨度为 1e8 的满秩稀疏矩阵 A（G = A A^T）
    A_dense = np.array(
        [
            [1e4, 0.0, 1.0, 0.0],
            [0.0, 1.0, 1.0, 0.5],
            [0.0, 0.0, 1e-1, 1.0],
        ],
        dtype=np.float64,
    )
    A_csc = csc_matrix(A_dense)
    rhs = np.array([1e4, 2.0, -0.5], dtype=np.float64)
    solver = CholmodAAtNormalEquationSolver(assume_fixed_pattern=False)
    beta = 0.5
    dx, _ = solver.solve(A_csc, rhs, damping=beta)

    G = A_dense @ A_dense.T
    diag_g = np.diag(G)
    col_scale = 1.0 / np.sqrt(np.maximum(diag_g, 1e-12))
    G_sc = (col_scale[:, None] * G) * col_scale[None, :]
    expected = col_scale * np.linalg.solve(G_sc + beta * np.eye(3), rhs * col_scale)
    assert np.allclose(dx, expected, rtol=1e-10, atol=1e-10)
    # 缩放因子严禁泄露为无阻尼精确因子，且 unregularized_diagonal 保持返回原始未缩放对角元
    assert solver.last_cholmod_factor is None
    unreg_diag = solver.unregularized_diagonal()
    assert unreg_diag is not None and np.allclose(unreg_diag, diag_g, rtol=1e-12)

    # 紧接着无阻尼求解应恢复未缩放精确解
    dx0, _ = solver.solve(A_csc, rhs, damping=0.0)
    assert np.allclose(dx0, np.linalg.solve(G, rhs), rtol=1e-9, atol=1e-9)

    # 5 数量级异构权重 AC 网络状态估计稳定收敛
    ac_e, ac_m = _generate_ac_case(12, tmp_path, seed=2051, inject_bad=True)
    m_lines = ac_m.read_text(encoding="utf-8").splitlines()
    rng = np.random.default_rng(2051)
    new_lines = []
    for ln in m_lines:
        if ln.startswith("#"):
            parts = ln.split()
            parts[6] = f"{float(10.0 ** rng.uniform(0.0, 5.0)):.2f}"
            ln = " ".join(parts)
        new_lines.append(ln)
    ac_m.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    est = ACStateEstimator(ac_e, ac_m, parameters=SE_PARAMS.with_overrides(max_iter=100), flat_start=True)
    res, _ = est.estimate_with_bad_data_removal()
    assert res.converged


def test_dc_and_hybrid_single_degree_voltage_spike_rescue_converges(tmp_path):
    """验证 DC 与 Hybrid 面对强上界电压尖峰攻击（vp_spike > 2.5 pu）时，贴墙自救安全降级并收敛且不污染原表。"""
    dc_dir = tmp_path / "dc_vspike"
    dc_dir.mkdir(parents=True, exist_ok=True)
    dc_e, dc_m = _generate_dc_case(10, dc_dir, seed=2052)
    lines = dc_m.read_text(encoding="utf-8").splitlines()
    spiked = False
    for idx, ln in enumerate(lines):
        if ln.startswith("#") and " DCNode " in ln and " V " in ln and not spiked:
            parts = ln.split()
            parts[7] = f"{float(parts[7]) * 2.8:.4f}"
            lines[idx] = " ".join(parts)
            spiked = True
            break
    assert spiked
    dc_m.write_text("\n".join(lines) + "\n", encoding="utf-8")
    dc_est = DCStateEstimator(dc_e, dc_m, parameters=SE_PARAMS.with_overrides(max_iter=100), flat_start=True)
    orig_dc_vals = np.asarray(dc_est.measurement_table.value, dtype=np.float64).copy()
    dc_res, _ = dc_est.estimate_with_bad_data_removal()
    assert dc_res.converged
    assert np.array_equal(np.asarray(dc_est.measurement_table.value, dtype=np.float64), orig_dc_vals)

    hyb_dir = tmp_path / "hyb_vspike"
    hyb_dir.mkdir(parents=True, exist_ok=True)
    hyb_e, hyb_m = _generate_hybrid_case(8, 6, hyb_dir)
    h_lines = hyb_m.read_text(encoding="utf-8").splitlines()
    h_spiked = False
    for idx, ln in enumerate(h_lines):
        if ln.startswith("#") and " DCNode " in ln and " V " in ln and not h_spiked:
            parts = ln.split()
            parts[7] = f"{float(parts[7]) * 2.8:.4f}"
            h_lines[idx] = " ".join(parts)
            h_spiked = True
            break
    assert h_spiked
    hyb_m.write_text("\n".join(h_lines) + "\n", encoding="utf-8")
    hyb_est = HybridStateEstimator(hyb_e, hyb_m, parameters=SE_PARAMS.with_overrides(max_iter=100), flat_start=True)
    hyb_res, _ = hyb_est.estimate_with_bad_data_removal()
    assert hyb_res.converged


def test_multi_energy_pure_ac_fluid_voltage_cols_populated_and_positive(tmp_path):
    """验证纯 AC+流体（无 DC）多能耦合正确填充电压列、防止 AC 节点跌为负电压导致雅可比错配。"""
    ac_e, ac_m = _generate_ac_case(6, tmp_path, seed=2053)
    steam_blocks = "\n".join(
        [
            "<SteamMedium>",
            "@ heat_capacity ambient_enthalpy feedwater_enthalpy reference_enthalpy reference_temperature",
            "# 2.1 2500.0 419.0 2800.0 200.0",
            "</SteamMedium>",
            "<SteamNode>",
            "@ idx name pressure enthalpy run_stat",
            "# 1 sn_1 10.0 3000.0 1",
            "# 2 sn_2 9.8 2980.0 1",
            "</SteamNode>",
            "<SteamSource>",
            "@ idx name node control_type pressure_set flow_set enthalpy_set alpha flow_min flow_max run_stat",
            "# 1 ss_1 1 PRESSURE 10.0 0.0 3000.0 1.0 0.0 50.0 1",
            "</SteamSource>",
            "<SteamLoad>",
            "@ idx name node flow_set condensate_enthalpy run_stat",
            "# 1 sl_2 2 0.2 419.0 1",
            "</SteamLoad>",
            "<SteamPipe>",
            "@ idx name i_node j_node conductance heat_loss run_stat",
            "# 1 sp_1_2 1 2 1.5 2e-5 1",
            "</SteamPipe>",
        ]
    )
    e_path = tmp_path / "me_ac_steam_vcols.e"
    e_path.write_text(ac_e.read_text(encoding="utf-8") + "\n" + steam_blocks + "\n", encoding="utf-8")

    m_lines = [ln for ln in ac_m.read_text(encoding="utf-8").splitlines() if ln.strip() != "</Measurement>"]
    # 对一个 AC 节点注入极端近零电压坏测点，检验电压下界保护生效、绝不跌成负电压
    for idx, ln in enumerate(m_lines):
        if ln.startswith("#") and " ACNode " in ln and " V " in ln:
            parts = ln.split()
            parts[7] = "0.0001"
            m_lines[idx] = " ".join(parts)
            break
    max_idx = max(int(ln.split()[1]) for ln in m_lines if ln.startswith("#"))
    for k, (dt, dn, mt, w, val) in enumerate(
        [
            ("SteamNode", "sn_1", "PRESSURE", 400.0, 10.0),
            ("SteamNode", "sn_2", "PRESSURE", 400.0, 9.8),
            ("SteamNode", "sn_1", "ENTHALPY", 4.0, 3000.0),
            ("SteamNode", "sn_2", "ENTHALPY", 4.0, 2980.0),
            ("SteamPipe", "sp_1_2", "FLOW_FROM", 100.0, 0.2),
            ("SteamPipe", "sp_1_2", "H_TO", 4.0, 2980.0),
        ],
        start=1,
    ):
        m_lines.append(f"# {max_idx + k} sm_{k} {dt} {dn} {mt} {w} 1 {val}")
    m_lines.append("</Measurement>")
    m_path = tmp_path / "me_ac_steam_vcols.meas"
    m_path.write_text("\n".join(m_lines) + "\n", encoding="utf-8")

    est = HybridStateEstimator(
        str(e_path),
        str(m_path),
        parameters=SE_PARAMS.with_overrides(max_iter=100),
        flat_start=True,
        auto_prepare=False,
    )
    est.prepare()
    assert est.voltage_cols.size > 0
    assert est._multi_energy_voltage_cols.size > 0
    assert int(est._multi_energy_voltage_cols.min()) >= 0
    res, _ = est.estimate_with_bad_data_removal()
    assert res.converged
    assert float(res.x[est._multi_energy_voltage_cols].min()) >= float(est.voltage_floor) - 1e-6


def test_fluid_steam_damped_fullstep_divergence_escalates_damping(tmp_path):
    """验证蒸汽环网存在强离群压力/焓坏数据诱发轻阻尼满步发散时，流体求解器阶梯抬升阻尼并收敛。"""
    from model.steam_model import load_steam_network_from_e_file
    from secore.steam_se import SteamStateEstimator

    e_path = tmp_path / "steam_loop_osc.e"
    e_path.write_text(
        "\n".join(
            [
                "<SteamMedium>",
                "@ heat_capacity ambient_enthalpy feedwater_enthalpy reference_enthalpy reference_temperature",
                "# 2.1 2500.0 419.0 2800.0 200.0",
                "</SteamMedium>",
                "<SteamNode>",
                "@ idx name pressure enthalpy run_stat",
                "# 1 sn_1 10.0 3000.0 1",
                "# 2 sn_2 9.8 2990.0 1",
                "# 3 sn_3 9.6 2980.0 1",
                "# 4 sn_4 9.7 2985.0 1",
                "</SteamNode>",
                "<SteamSource>",
                "@ idx name node control_type pressure_set flow_set enthalpy_set alpha flow_min flow_max run_stat",
                "# 1 ss_1 1 PRESSURE 10.0 0.0 3000.0 1.0 0.0 50.0 1",
                "</SteamSource>",
                "<SteamLoad>",
                "@ idx name node flow_set condensate_enthalpy run_stat",
                "# 1 sl_3 3 0.5 419.0 1",
                "</SteamLoad>",
                "<SteamPipe>",
                "@ idx name i_node j_node conductance heat_loss run_stat",
                "# 1 sp_1_2 1 2 1.2 2e-5 1",
                "# 2 sp_2_3 2 3 1.2 2e-5 1",
                "# 3 sp_1_4 1 4 1.1 2e-5 1",
                "# 4 sp_4_3 4 3 1.1 2e-5 1",
                "</SteamPipe>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    m_path = tmp_path / "steam_loop_osc.meas"
    m_path.write_text(
        "\n".join(
            [
                "<Measurement>",
                "@ idx name dev_type dev_name meas_type weight valid value",
                "# 1 m1 SteamNode sn_1 PRESSURE 400.0 1 10.0",
                "# 2 m2 SteamNode sn_2 PRESSURE 400.0 1 9.8",
                "# 3 m3 SteamNode sn_3 PRESSURE 400.0 1 9.6",
                "# 4 m4 SteamNode sn_4 PRESSURE 400.0 1 9.7",
                "# 5 m5 SteamNode sn_1 ENTHALPY 4.0 1 3000.0",
                "# 6 m6 SteamNode sn_2 ENTHALPY 4.0 1 2990.0",
                "# 7 m7 SteamNode sn_3 ENTHALPY 4.0 1 2980.0",
                "# 8 m8 SteamNode sn_4 ENTHALPY 4.0 1 2985.0",
                "# 9 m9 SteamPipe sp_1_2 FLOW_FROM 100.0 1 0.25",
                "# 10 m10 SteamPipe sp_2_3 FLOW_FROM 100.0 1 0.25",
                "# 11 m11 SteamPipe sp_1_4 FLOW_FROM 100.0 1 0.25",
                "# 12 m12 SteamPipe sp_4_3 FLOW_FROM 100.0 1 0.25",
                "# 13 m13 SteamPipe sp_2_3 H_TO 4.0 1 1900.0",
                "# 14 m14 SteamPipe sp_4_3 H_TO 4.0 1 2980.0",
                "</Measurement>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    net = load_steam_network_from_e_file(str(e_path))
    est = SteamStateEstimator(net, str(m_path), parameters=SE_PARAMS.with_overrides(max_iter=120), flat_start=True)
    est.prepare()
    res, rem = est.estimate_with_bad_data_removal()
    assert res.converged
    assert len(rem) >= 1


@pytest.mark.parametrize("kind", ["ac", "dc", "hybrid"])
def test_measurement_prefilter_abnormal_status_and_extreme_bounds_ac_dc_hybrid(tmp_path: Path, kind: str):
    """验证 AC/DC/Hybrid 量测预过滤：非 0 状态码、NaN/Inf 及用户可配置上下限越界点均置不可用且不参与估计。"""
    case_dir = tmp_path / f"pf_bounds_{kind}"
    case_dir.mkdir(parents=True, exist_ok=True)
    if kind == "ac":
        ef, mf = _generate_ac_case(10, case_dir, seed=2101)
        cls = ACStateEstimator
        v_dt, v_dn = "ACNode", "bus_2"
        p_dt, p_dn = "ACBranch", "br_1"
        v_base = 110.0
    elif kind == "dc":
        ef, mf = _generate_dc_case(10, case_dir, seed=2102)
        cls = DCStateEstimator
        v_dt, v_dn = "DCNode", "dcbus_2"
        p_dt, p_dn = "DCBranch", "dcbr_1"
        v_base = 100.0
    else:
        ef, mf = _generate_hybrid_case(8, 6, case_dir)
        cls = HybridStateEstimator
        v_dt, v_dn = "ACNode", "bus_2"
        p_dt, p_dn = "ACBranch", "br_1"
        v_base = 110.0

    # 为原始量测文件追加 status 列（原有效行 status=0），并附加多类异常量测
    orig_lines = mf.read_text(encoding="utf-8").splitlines()
    new_lines = []
    max_idx = 0
    for ln in orig_lines:
        if ln.startswith("@ "):
            new_lines.append(ln + " status")
        elif ln.startswith("# "):
            parts = ln.split()
            max_idx = max(max_idx, int(parts[1]))
            new_lines.append(ln + " 0")
        elif ln.strip() == "</Measurement>":
            continue
        else:
            new_lines.append(ln)

    # 1) 原始 status != 0（即使 valid=1），含 status=1/2/3/4/-1，均应不参与估计
    injected = [
        (max_idx + 1, "m_st1", v_dt, v_dn, "V", 100.0, 1, v_base * 1.0, 1),
        (max_idx + 2, "m_st2", v_dt, v_dn, "V", 100.0, 1, v_base * 1.0, 2),
        (max_idx + 3, "m_st3", v_dt, v_dn, "V", 100.0, 1, v_base * 1.0, 3),
        (max_idx + 4, "m_st4", v_dt, v_dn, "V", 100.0, 1, v_base * 1.0, 4),
        (max_idx + 5, "m_stm1", v_dt, v_dn, "V", 100.0, 1, v_base * 1.0, -1),
        # 2) status=0 但数值明显越用户自定义上下限（电压 [0.5, 1.5] pu、功率 [-5.0, 5.0] pu）
        (max_idx + 6, "m_v_low", v_dt, v_dn, "V", 100.0, 1, v_base * 0.2, 0),
        (max_idx + 7, "m_v_high", v_dt, v_dn, "V", 100.0, 1, v_base * 2.5, 0),
        (max_idx + 8, "m_p_high", p_dt, p_dn, "P_FROM", 25.0, 1, 900.0, 0),
        (max_idx + 9, "m_nan", v_dt, v_dn, "V", 100.0, 1, float("nan"), 0),
    ]
    for idx, nm, dt, dn, mt, w, vld, val, st in injected:
        new_lines.append(f"# {idx} {nm} {dt} {dn} {mt} {w} {vld} {val} {st}")
    new_lines.append("</Measurement>")
    mf.write_text("\n".join(new_lines) + "\n", encoding="utf-8")

    # 通过输入参数自定义预过滤上下限（不依赖硬编码）
    custom_params = SE_PARAMS.with_overrides(
        prefilter_voltage_min_pu=0.5,
        prefilter_voltage_max_pu=1.5,
        prefilter_power_min_pu=-5.0,
        prefilter_power_max_pu=5.0,
    )
    est = cls(e_file=ef, meas_file=mf, parameters=custom_params, flat_start=True)
    se_res = est.run(result_mode="full", skip_bad_data=True, verbose=False)
    assert est.converged is True
    assert se_res is not None

    # 校验全部注入异常点均未进入 active_measurements，且出现在 prefiltered_measurements 并带精准原因
    active_ids = set(int(x) for x in est.estimate_result.measurement_table.idx.tolist())
    pref_by_id = {int(r.idx): str(r.reason) for r in se_res.prefiltered_measurements.rows}
    for idx, *_rest in injected:
        assert idx not in active_ids
        assert idx in pref_by_id

    assert pref_by_id[max_idx + 2] == "abnormal_status"
    assert pref_by_id[max_idx + 3] == "abnormal_status"
    assert pref_by_id[max_idx + 4] == "abnormal_status"
    assert pref_by_id[max_idx + 5] == "abnormal_status"
    assert pref_by_id[max_idx + 6] == "voltage_out_of_range"
    assert pref_by_id[max_idx + 7] == "voltage_out_of_range"
    assert pref_by_id[max_idx + 8] == "power_out_of_range"
    assert pref_by_id[max_idx + 9] == "nonfinite_value"
    assert se_res.statistics.prefiltered_measurement_count >= len(injected)


@pytest.mark.parametrize("kind", ["ac", "dc", "hybrid"])
def test_measurement_prefilter_dead_island_nonzero_ac_dc_hybrid(tmp_path: Path, kind: str):
    """验证 AC/DC/Hybrid 中处于无源死岛的设备报非零电压或非零功率时，精准预过滤为 dead_island_nonzero 且活岛收敛。"""
    case_dir = tmp_path / f"pf_dead_{kind}"
    case_dir.mkdir(parents=True, exist_ok=True)
    if kind == "ac":
        ef, mf = _generate_ac_case(8, case_dir, seed=2111)
        cls = ACStateEstimator
        e_txt = ef.read_text(encoding="utf-8")
        e_txt = e_txt.replace(
            "</ACNode>",
            "# 101 dead_bus_1 110.0 110.0 0.0 2 1\n# 102 dead_bus_2 110.0 110.0 0.0 2 1\n</ACNode>",
        )
        e_txt = e_txt.replace(
            "</ACBranch>",
            "# 101 dead_br_1 101 102 0.01 0.05 0.01 1\n</ACBranch>",
        )
        ef.write_text(e_txt, encoding="utf-8")
        dead_meas = [
            ("ACNode", "dead_bus_1", "V", 110.0, "dead_island_nonzero"),
            ("ACBranch", "dead_br_1", "P_FROM", 25.0, "dead_island_nonzero"),
            ("ACNode", "dead_bus_2", "V", 0.0, "dead_island"),
        ]
    elif kind == "dc":
        ef, mf = _generate_dc_case(8, case_dir, seed=2112)
        cls = DCStateEstimator
        e_txt = ef.read_text(encoding="utf-8")
        e_txt = e_txt.replace(
            "</DCNode>",
            "# 101 dead_dcbus_1 100.0 100.0 2 1\n# 102 dead_dcbus_2 100.0 100.0 2 1\n</DCNode>",
        )
        e_txt = e_txt.replace(
            "</DCBranch>",
            "# 101 dead_dcbr_1 101 102 0.02 1\n</DCBranch>",
        )
        ef.write_text(e_txt, encoding="utf-8")
        dead_meas = [
            ("DCNode", "dead_dcbus_1", "V", 100.0, "dead_island_nonzero"),
            ("DCBranch", "dead_dcbr_1", "P_FROM", 15.0, "dead_island_nonzero"),
            ("DCNode", "dead_dcbus_2", "V", 0.0, "dead_island"),
        ]
    else:
        ef, mf = _generate_hybrid_case(6, 6, case_dir)
        cls = HybridStateEstimator
        e_txt = ef.read_text(encoding="utf-8")
        e_txt = e_txt.replace(
            "</ACNode>",
            "# 101 dead_bus_1 110.0 110.0 0.0 2 1\n</ACNode>",
        )
        e_txt = e_txt.replace(
            "</DCNode>",
            "# 101 dead_dcbus_1 100.0 100.0 2 1\n# 102 dead_dcbus_2 100.0 100.0 2 1\n</DCNode>",
        )
        e_txt = e_txt.replace(
            "</DCBranch>",
            "# 101 dead_dcbr_1 101 102 0.02 1\n</DCBranch>",
        )
        ef.write_text(e_txt, encoding="utf-8")
        dead_meas = [
            ("ACNode", "dead_bus_1", "V", 110.0, "dead_island_nonzero"),
            ("DCBranch", "dead_dcbr_1", "P_FROM", 20.0, "dead_island_nonzero"),
            ("DCNode", "dead_dcbus_2", "V", 0.0, "dead_island"),
        ]

    m_lines = [ln for ln in mf.read_text(encoding="utf-8").splitlines() if ln.strip() != "</Measurement>"]
    max_idx = max(int(ln.split()[1]) for ln in m_lines if ln.startswith("# "))
    injected_ids = []
    for offset, (dt, dn, mt, val, expected_reason) in enumerate(dead_meas, start=1):
        mid = max_idx + offset
        m_lines.append(f"# {mid} m_dead_{offset} {dt} {dn} {mt} 100.0 1 {val}")
        injected_ids.append((mid, expected_reason))
    m_lines.append("</Measurement>")
    mf.write_text("\n".join(m_lines) + "\n", encoding="utf-8")

    est = cls(
        e_file=ef,
        meas_file=mf,
        parameters=SE_PARAMS.with_overrides(prefilter_dead_island_zero_tol=1e-3),
        flat_start=True,
    )
    se_res = est.run(result_mode="full", skip_bad_data=True, verbose=False)
    assert est.converged is True
    assert se_res is not None

    active_ids = set(int(x) for x in est.estimate_result.measurement_table.idx.tolist())
    pref_by_id = {int(r.idx): str(r.reason) for r in se_res.prefiltered_measurements.rows}
    for mid, expected_reason in injected_ids:
        assert mid not in active_ids
        assert pref_by_id.get(mid) == expected_reason


def test_measurement_prefilter_fluid_and_para_file_configuration(tmp_path: Path):
    """验证流体域量测预过滤（非 0 状态、停运设备非零异常、用户自定义上下限）以及 se.para 文件参数解析。"""
    from algorithm_parameters import load_se_parameters
    from model.steam_model import load_steam_network_from_e_file
    from secore.steam_se import SteamStateEstimator

    # 1. 验证从外部 se.para 文件完整解析用户自定义预过滤上下限及 None 不限配置
    para_file = tmp_path / "custom_se.para"
    para_file.write_text(
        "\n".join(
            [
                "<StateEstimationParameter>",
                "@ name value",
                "# tol 1e-6",
                "# max_iter 80",
                "# diff_step 1e-6",
                "# flat_start true",
                "# bad_threshold 3.0",
                "# max_remove 10",
                "# targeted_pseudo_measurement_max 50",
                "# voltage_floor 0.1",
                "# min_current_voltage 0.1",
                "# power_flow_tol 1e-6",
                "# power_flow_max_iter 50",
                "# power_flow_min_voltage 0.1",
                "# enable_measurement_prefilter true",
                "# prefilter_dead_island_zero_tol 5e-3",
                "# prefilter_voltage_min_pu 0.4",
                "# prefilter_voltage_max_pu 1.6",
                "# prefilter_power_min_pu -25.0",
                "# prefilter_power_max_pu 25.0",
                "# prefilter_pressure_min 0.5",
                "# prefilter_pressure_max 20.0",
                "# prefilter_enthalpy_min 100.0",
                "# prefilter_enthalpy_max 4500.0",
                "# prefilter_flow_max 500.0",
                "# prefilter_heat_max none",
                "</StateEstimationParameter>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    loaded_params = load_se_parameters(para_file)
    assert loaded_params.enable_measurement_prefilter is True
    assert loaded_params.prefilter_dead_island_zero_tol == pytest.approx(5e-3)
    assert loaded_params.prefilter_voltage_min_pu == pytest.approx(0.4)
    assert loaded_params.prefilter_voltage_max_pu == pytest.approx(1.6)
    assert loaded_params.prefilter_power_min_pu == pytest.approx(-25.0)
    assert loaded_params.prefilter_power_max_pu == pytest.approx(25.0)
    assert loaded_params.prefilter_pressure_min == pytest.approx(0.5)
    assert loaded_params.prefilter_pressure_max == pytest.approx(20.0)
    assert loaded_params.prefilter_enthalpy_min == pytest.approx(100.0)
    assert loaded_params.prefilter_enthalpy_max == pytest.approx(4500.0)
    assert loaded_params.prefilter_flow_min == pytest.approx(-500.0)
    assert loaded_params.prefilter_flow_max == pytest.approx(500.0)
    assert loaded_params.prefilter_heat_min is None
    assert loaded_params.prefilter_heat_max is None

    # 2. 构造含停运设备与各类异常量测的蒸汽网算例，验证预过滤精准剔除与收敛
    e_path = tmp_path / "steam_pf.e"
    e_path.write_text(
        "\n".join(
            [
                "<SteamMedium>",
                "@ heat_capacity ambient_enthalpy feedwater_enthalpy reference_enthalpy reference_temperature",
                "# 2.1 2500.0 419.0 2800.0 200.0",
                "</SteamMedium>",
                "<SteamNode>",
                "@ idx name pressure enthalpy run_stat",
                "# 1 sn_1 10.0 3000.0 1",
                "# 2 sn_2 9.8 2985.0 1",
                "# 3 sn_dead 10.0 3000.0 0",
                "</SteamNode>",
                "<SteamSource>",
                "@ idx name node control_type pressure_set flow_set enthalpy_set alpha flow_min flow_max run_stat",
                "# 1 ss_1 1 PRESSURE 10.0 0.0 3000.0 1.0 0.0 50.0 1",
                "</SteamSource>",
                "<SteamLoad>",
                "@ idx name node flow_set condensate_enthalpy run_stat",
                "# 1 sl_2 2 0.25 419.0 1",
                "</SteamLoad>",
                "<SteamPipe>",
                "@ idx name i_node j_node conductance heat_loss run_stat",
                "# 1 sp_1_2 1 2 1.2 2e-5 1",
                "# 2 sp_dead 2 3 1.0 2e-5 0",
                "</SteamPipe>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    m_path = tmp_path / "steam_pf.meas"
    m_path.write_text(
        "\n".join(
            [
                "<Measurement>",
                "@ idx name dev_type dev_name meas_type weight valid value status",
                "# 1 m1 SteamNode sn_1 PRESSURE 400.0 1 10.0 0",
                "# 2 m2 SteamNode sn_2 PRESSURE 400.0 1 9.8 0",
                "# 3 m3 SteamNode sn_1 ENTHALPY 4.0 1 3000.0 0",
                "# 4 m4 SteamNode sn_2 ENTHALPY 4.0 1 2985.0 0",
                "# 5 m5 SteamPipe sp_1_2 FLOW_FROM 100.0 1 0.25 0",
                "# 6 m6 SteamNode sn_2 PRESSURE 400.0 1 9.8 4",
                "# 7 m7 SteamNode sn_2 PRESSURE 400.0 1 0.1 0",
                "# 8 m8 SteamNode sn_2 PRESSURE 400.0 1 50.0 0",
                "# 9 m9 SteamNode sn_2 ENTHALPY 4.0 1 9000.0 0",
                "# 10 m10 SteamPipe sp_1_2 FLOW_FROM 100.0 1 9999.0 0",
                "# 11 m11 SteamNode sn_dead PRESSURE 400.0 1 8.5 0",
                "# 12 m12 SteamPipe sp_dead FLOW_FROM 100.0 1 0.0 0",
                "</Measurement>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    net = load_steam_network_from_e_file(str(e_path))
    est = SteamStateEstimator(net, str(m_path), parameters=loaded_params, flat_start=True)
    rc = est.run()
    assert rc == 0
    assert est.result is not None and est.result.converged
    active_ids = {int(m.idx) for m in est.active_measurements if str(m.meas_type) != "PIPE_LAW"}
    assert active_ids == {1, 2, 3, 4, 5}
    pref_reasons = {int(m.idx): str(reason) for m, reason in est.prefiltered_measurements}
    assert pref_reasons[6] == "abnormal_status"
    assert pref_reasons[7] == "pressure_out_of_range"
    assert pref_reasons[8] == "pressure_out_of_range"
    assert pref_reasons[9] == "enthalpy_out_of_range"
    assert pref_reasons[10] == "flow_out_of_range"
    assert pref_reasons[11] == "dead_island_nonzero"
    assert pref_reasons[12] == "dead_island"


def test_fluid_and_multi_energy_internal_pu_scaling_preserves_physical_io(tmp_path):
    """验证流体单域与电-气多能联合求解空间无量纲标幺化：外部输入输出有名值不变、坏数据杠杆精确一致。"""
    from model.steam_model import load_steam_network_from_e_file
    from secore.steam_se import SteamStateEstimator

    # 1. 蒸汽单域大跨度量级验证（压力 ~10 MPa、比焓 ~3000 kJ/kg、流量 ~0.25）
    steam_e = tmp_path / "steam_pu.e"
    steam_e.write_text(
        "\n".join(
            [
                "<SteamMedium>",
                "@ heat_capacity ambient_enthalpy feedwater_enthalpy reference_enthalpy reference_temperature",
                "# 2.1 2500.0 419.0 2800.0 200.0",
                "</SteamMedium>",
                "<SteamNode>",
                "@ idx name pressure enthalpy run_stat",
                "# 1 sn_1 10.0 3000.0 1",
                "# 2 sn_2 9.8 2985.0 1",
                "# 3 sn_3 9.6 2970.0 1",
                "</SteamNode>",
                "<SteamSource>",
                "@ idx name node control_type pressure_set flow_set enthalpy_set alpha flow_min flow_max run_stat",
                "# 1 ss_1 1 PRESSURE 10.0 0.0 3000.0 1.0 0.0 50.0 1",
                "</SteamSource>",
                "<SteamLoad>",
                "@ idx name node flow_set condensate_enthalpy run_stat",
                "# 1 sl_2 2 0.20 419.0 1",
                "# 2 sl_3 3 0.20 419.0 1",
                "</SteamLoad>",
                "<SteamPipe>",
                "@ idx name i_node j_node conductance heat_loss run_stat",
                "# 1 sp_1_2 1 2 1.2 2e-5 1",
                "# 2 sp_2_3 2 3 1.2 2e-5 1",
                "# 3 sp_1_3 1 3 0.8 2e-5 1",
                "</SteamPipe>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    steam_m = tmp_path / "steam_pu.meas"
    steam_m.write_text(
        "\n".join(
            [
                "<Measurement>",
                "@ idx name dev_type dev_name meas_type weight valid value",
                "# 1 m1 SteamNode sn_1 PRESSURE 400.0 1 10.0",
                "# 2 m2 SteamNode sn_2 PRESSURE 400.0 1 9.8",
                "# 3 m3 SteamNode sn_3 PRESSURE 400.0 1 9.6",
                "# 4 m4 SteamNode sn_1 ENTHALPY 4.0 1 3000.0",
                "# 5 m5 SteamNode sn_2 ENTHALPY 4.0 1 2985.0",
                "# 6 m6 SteamNode sn_3 ENTHALPY 4.0 1 2970.0",
                "# 7 m7 SteamPipe sp_1_2 FLOW_FROM 100.0 1 0.25",
                "# 8 m8 SteamPipe sp_2_3 FLOW_FROM 100.0 1 0.10",
                "# 9 m9 SteamPipe sp_1_3 FLOW_FROM 100.0 1 0.15",
                "</Measurement>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    s_net = load_steam_network_from_e_file(str(steam_e))
    s_est = SteamStateEstimator(s_net, str(steam_m), parameters=SE_PARAMS, flat_start=False)
    s_est.prepare()
    # 先用真值构造严格自洽的量测，再注入 1 条比焓大坏数据
    x_true = s_est.initial_state()
    z_true = s_est.evaluate(x_true, s_est.active_measurements)
    s_base = s_est.state_base_scales()
    assert s_base.size == x_true.size
    assert float(s_base.max()) > 1000.0  # 比焓基准 ~3000 kJ/kg
    assert float(s_base.min()) < 100.0   # 压力/流量基准远小于比焓
    meas_lines = ["<Measurement>", "@ idx name dev_type dev_name meas_type weight valid value"]
    for idx_i, (m_obj, zv) in enumerate(zip(s_est.active_measurements, z_true), start=1):
        val = float(zv) + (180.0 if idx_i == 6 else 0.0)
        meas_lines.append(
            f"# {idx_i} m{idx_i} {m_obj.device_type} {m_obj.device_name} {m_obj.meas_type} {m_obj.weight} 1 {val:.6f}"
        )
    # 额外为 sn_3 增加一条健康比焓冗余量测，保证坏数据可辨识
    meas_lines.append(f"# 10 m10 SteamNode sn_3 ENTHALPY 4.0 1 {float(z_true[5]):.6f}")
    meas_lines.append("</Measurement>")
    steam_m.write_text("\n".join(meas_lines) + "\n", encoding="utf-8")

    s_est2 = SteamStateEstimator(load_steam_network_from_e_file(str(steam_e)), str(steam_m), parameters=SE_PARAMS, flat_start=True)
    res_s, rem_s = s_est2.estimate_with_bad_data_removal(threshold=3.5, max_remove=3)
    assert res_s.converged
    assert [int(it.measurement.idx) for it in rem_s] == [6]
    # 外部状态向量与网络物理有名值必须保持原始量纲（比焓 ~3000、压力 ~10）
    x_ref_s = s_est2._lift_state_to_layout(np.asarray(x_true, dtype=np.float64).copy()) if res_s.x.size != x_true.size else x_true
    assert np.allclose(res_s.x, x_ref_s, rtol=1e-4, atol=1e-3)
    assert float(s_est2.network.nodes[0].pressure) == pytest.approx(10.0, abs=1e-2)
    assert float(s_est2.network.nodes[0].enthalpy) == pytest.approx(3000.0, abs=1.0)

    # 2. 电-气多能联合标幺化：电侧基准严格为 1.0，气侧基准按势能自动归一，外部输出有名值严格一致
    me_e = tmp_path / "me_pu.e"
    me_e.write_text(
        "\n".join(
            [
                "<Model>",
                "@ p_base u_unit p_unit i_unit",
                "# 100.0 kV MW kA",
                "</Model>",
                "<ACNode>",
                "@ idx name vbase voltage angle isl run_stat",
                "# 1 ac_1 110.0 110.0 0.0 1 1",
                "# 2 ac_2 110.0 109.5 -1.0 1 1",
                "# 3 ac_3 110.0 109.0 -2.0 1 1",
                "</ACNode>",
                "<ACBranch>",
                "@ idx name i_node j_node r x b run_stat",
                "# 1 br_1_2 1 2 0.01 0.05 0.002 1",
                "# 2 br_2_3 2 3 0.01 0.05 0.002 1",
                "# 3 br_1_3 1 3 0.015 0.06 0.002 1",
                "</ACBranch>",
                "<ACGenerator>",
                "@ idx name node control_type p_set q_set v_set alpha run_stat",
                "# 1 g1 1 SLACK 0.0 0.0 110.0 1.0 1",
                "</ACGenerator>",
                "<ACLoad>",
                "@ idx name node pbase pv0 pv1 pv2 qbase qv0 qv1 qv2 run_stat",
                "# 1 ld2 2 0.2 1.0 0.0 0.0 0.05 1.0 0.0 0.0 1",
                "# 2 ld3 3 0.2 1.0 0.0 0.0 0.05 1.0 0.0 0.0 1",
                "</ACLoad>",
                "<GasMedium>",
                "@ density compressibility molar_mass temperature flow_factor",
                "# 0.8 1.0 0.018 288.15 1.0",
                "</GasMedium>",
                "<GasNode>",
                "@ idx name pressure run_stat",
                "# 1 gn_1 80.0 1",
                "# 2 gn_2 79.0 1",
                "# 3 gn_3 78.0 1",
                "</GasNode>",
                "<GasSource>",
                "@ idx name node control_type pressure_set flow_set alpha flow_min flow_max run_stat",
                "# 1 gs_1 1 PRESSURE 80.0 0.0 1.0 0.0 50.0 1",
                "</GasSource>",
                "<GasLoad>",
                "@ idx name node flow_set run_stat",
                "# 1 gl_2 2 0.5 1",
                "# 2 gl_3 3 0.5 1",
                "</GasLoad>",
                "<GasPipe>",
                "@ idx name i_node j_node conductance run_stat",
                "# 1 gp_1_2 1 2 1.0 1",
                "# 2 gp_2_3 2 3 1.0 1",
                "# 3 gp_1_3 1 3 0.8 1",
                "</GasPipe>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    me_m = tmp_path / "me_pu.meas"
    me_m.write_text(
        "\n".join(
            [
                "<Measurement>",
                "@ idx name dev_type dev_name meas_type weight valid value",
                "# 1 m1 ACNode ac_1 V 100.0 1 110.0",
                "# 2 m2 ACNode ac_2 V 100.0 1 109.5",
                "# 3 m3 ACNode ac_3 V 100.0 1 109.0",
                "# 4 m4 ACBranch br_1_2 P_FROM 100.0 1 20.0",
                "# 5 m5 ACBranch br_1_2 Q_FROM 100.0 1 5.0",
                "# 6 m6 ACBranch br_2_3 P_FROM 100.0 1 10.0",
                "# 7 m7 ACBranch br_2_3 Q_FROM 100.0 1 2.0",
                "# 8 m8 ACBranch br_1_3 P_FROM 100.0 1 20.0",
                "# 9 m9 ACBranch br_1_3 Q_FROM 100.0 1 5.0",
                "# 10 m10 GasNode gn_1 PRESSURE 400.0 1 80.0",
                "# 11 m11 GasNode gn_2 PRESSURE 400.0 1 79.0",
                "# 12 m12 GasNode gn_3 PRESSURE 400.0 1 78.0",
                "# 13 m13 GasPipe gp_1_2 FLOW_FROM 100.0 1 1.0",
                "# 14 m14 GasPipe gp_2_3 FLOW_FROM 100.0 1 0.5",
                "# 15 m15 GasPipe gp_1_3 FLOW_FROM 100.0 1 1.0",
                "</Measurement>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    me_est = HybridStateEstimator(me_e, me_m, parameters=SE_PARAMS, flat_start=False)
    me_est.prepare()
    me_base = me_est._multi_energy_state_base_scales()
    gas_sl = me_est.fluid_state_slices["gas"]
    assert np.allclose(me_base[: gas_sl.start], 1.0)
    assert float(me_base[gas_sl].max()) > 1000.0  # 气网压力平方 p^2 ~ 6400
    ac_sub = me_est._ac_sub_estimator
    gas_sub = me_est.fluid_estimators["gas"]
    x_ac_true = ac_sub.initial_state(flat=False)
    x_gas_true = gas_sub.initial_state()
    z_ac_true = ac_sub.evaluate(x_ac_true, ac_sub.active_measurements)
    z_gas_true = gas_sub.evaluate(x_gas_true, gas_sub.active_measurements)
    ac_idx_arr = np.asarray(ac_sub.active_measurements.table.idx, dtype=np.int64)
    z_by_idx = {int(mid): float(zv) for mid, zv in zip(ac_idx_arr, z_ac_true)}
    for m_obj, zv in zip(gas_sub.active_measurements, z_gas_true):
        z_by_idx[int(m_obj.idx)] = float(zv)
    # 注入一条气网压力坏数据（+12 MPa）并保留一条冗余压力量测
    me_specs = [
        ("ACNode", "ac_1", "V", 100.0, 110.0),
        ("ACNode", "ac_2", "V", 100.0, 110.0),
        ("ACNode", "ac_3", "V", 100.0, 110.0),
        ("ACBranch", "br_1_2", "P_FROM", 100.0, 100.0),
        ("ACBranch", "br_1_2", "Q_FROM", 100.0, 100.0),
        ("ACBranch", "br_2_3", "P_FROM", 100.0, 100.0),
        ("ACBranch", "br_2_3", "Q_FROM", 100.0, 100.0),
        ("ACBranch", "br_1_3", "P_FROM", 100.0, 100.0),
        ("ACBranch", "br_1_3", "Q_FROM", 100.0, 100.0),
        ("GasNode", "gn_1", "PRESSURE", 400.0, 1.0),
        ("GasNode", "gn_2", "PRESSURE", 400.0, 1.0),
        ("GasNode", "gn_3", "PRESSURE", 400.0, 1.0),
        ("GasPipe", "gp_1_2", "FLOW_FROM", 100.0, 1.0),
        ("GasPipe", "gp_2_3", "FLOW_FROM", 100.0, 1.0),
        ("GasPipe", "gp_1_3", "FLOW_FROM", 100.0, 1.0),
    ]
    me_lines = ["<Measurement>", "@ idx name dev_type dev_name meas_type weight valid value"]
    for idx_i, (dt, dn, mt, wt, scale) in enumerate(me_specs, start=1):
        val = z_by_idx[idx_i] * scale
        if idx_i == 12:
            val += 12.0
        me_lines.append(f"# {idx_i} m{idx_i} {dt} {dn} {mt} {wt} 1 {val:.6f}")
    me_lines.append(f"# 16 m16 GasNode gn_3 PRESSURE 400.0 1 {z_by_idx[12]:.6f}")
    me_lines.append("</Measurement>")
    me_m.write_text("\n".join(me_lines) + "\n", encoding="utf-8")

    me_est2 = HybridStateEstimator(me_e, me_m, parameters=SE_PARAMS, flat_start=True)
    res_me, rem_me = me_est2.estimate_with_bad_data_removal(threshold=3.5, max_remove=3)
    assert res_me.converged
    assert [str(it.measurement.name) for it in rem_me] == ["m12"]
    va_len = int(ac_sub.base_switch_re)
    assert np.allclose(res_me.x[:va_len], x_ac_true[:va_len], rtol=1e-4, atol=1e-4)
    assert np.allclose(res_me.x[gas_sl], x_gas_true, rtol=1e-4, atol=1e-2)
    assert float(me_est2.fluid_estimators["gas"].network.nodes[0].pressure) == pytest.approx(80.0, abs=1e-2)


def test_switch_current_exact_curvature_and_jacobi_damping_soft_cap(tmp_path):
    """验证零阻抗支路电流幅值负残差精确秩 1 半正定二阶曲率修正及 Jacobi 阻尼软限幅。"""
    from scipy.sparse import csc_matrix
    from secore.se_math import CholmodAAtNormalEquationSolver, build_switch_current_curvature_columns

    # 1. 单元测试曲率列构造：正残差短路返回 None，负残差精确匹配 (w*(-r)/|I|) * t * t^T
    x_vec = np.array([0.0, 1.0, 0.03, 0.04], dtype=np.float64)  # |I| = 0.05, t = (-0.8, 0.6)
    sw_rows = np.array([0], dtype=np.int64)
    col_re = np.array([2], dtype=np.int64)
    col_im = np.array([3], dtype=np.int64)
    w_vec = np.array([2000.0], dtype=np.float64)

    V_pos, has_pos = build_switch_current_curvature_columns(4, sw_rows, col_re, col_im, x_vec, np.array([0.05]), w_vec)
    assert not has_pos and V_pos is None

    V_neg, has_neg = build_switch_current_curvature_columns(4, sw_rows, col_re, col_im, x_vec, np.array([-0.05]), w_vec)
    assert has_neg and V_neg is not None
    expected_curv = (2000.0 * 0.05) / 0.05
    t = np.array([0.0, 0.0, -0.8, 0.6], dtype=np.float64)
    assert np.allclose((V_neg @ V_neg.T).toarray(), expected_curv * np.outer(t, t), atol=1e-12)

    # 2. 单元测试 Jacobi 缩放空间保持严格原值阻尼：damping=0.5 与 damping=10.0 均精确按调用方阻尼求解
    A_het = csc_matrix(np.diag([1.0, 1e4]))
    rhs_het = np.array([1.0, 1e8], dtype=np.float64)
    solver = CholmodAAtNormalEquationSolver()
    sol_half, _ = solver.solve(A_het, rhs_het, damping=0.5)
    # diag(G) = [1, 1e8], G_sc = I, (I + 0.5 I) y = [1, 1e4] -> x = [1/1.5, 1/1.5]
    assert np.allclose(sol_half, np.array([1.0 / 1.5, 1.0 / 1.5]), rtol=1e-10)
    sol_ten, _ = solver.solve(A_het, rhs_het, damping=10.0)
    # 严格原值阻尼 (I + 10.0 I) y = [1, 1e4] -> x = [1/11.0, 1/11.0]
    assert np.allclose(sol_ten, np.array([1.0 / 11.0, 1.0 / 11.0]), rtol=1e-10)

    # 3. 端到端含轻载零阻抗支路与矛盾功率/电流坏数据的 AC 场景：补齐精确曲率后快速稳定收敛
    e_path = tmp_path / "ac_zb_curv.e"
    e_path.write_text(
        "\n".join(
            [
                "<Model>",
                "@ p_base u_unit p_unit i_unit",
                "# 100.0 kV MW kA",
                "</Model>",
                "<ACNode>",
                "@ idx name vbase voltage angle isl run_stat",
                "# 1 b1 110.0 110.0 0.0 1 1",
                "# 2 b2 110.0 110.0 0.0 1 1",
                "# 3 b3 110.0 109.8 -0.2 1 1",
                "</ACNode>",
                "<ACZeroBranch>",
                "@ idx name i_node j_node run_stat",
                "# 1 zb_1_2 1 2 1",
                "</ACZeroBranch>",
                "<ACBranch>",
                "@ idx name i_node j_node r x b run_stat",
                "# 1 br_2_3 2 3 0.01 0.05 0.002 1",
                "# 2 br_1_3 1 3 0.01 0.05 0.002 1",
                "</ACBranch>",
                "<ACGenerator>",
                "@ idx name node control_type p_set q_set v_set alpha run_stat",
                "# 1 g1 1 SLACK 0.0 0.0 110.0 1.0 1",
                "</ACGenerator>",
                "<ACLoad>",
                "@ idx name node pbase pv0 pv1 pv2 qbase qv0 qv1 qv2 run_stat",
                "# 1 ld3 3 0.001 1.0 0.0 0.0 0.0005 1.0 0.0 0.0 1",
                "</ACLoad>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    # 故意在轻载零阻抗支路上给高权重矛盾功率 Q_FROM=-15 MW 与极小电流幅值 I_FROM=0.0002 kA（无坏数据剔除，强制在锥尖求解）
    m_path = tmp_path / "ac_zb_curv.meas"
    m_path.write_text(
        "\n".join(
            [
                "<Measurement>",
                "@ idx name dev_type dev_name meas_type weight valid value",
                "# 1 m1 ACNode b1 V 2000.0 1 110.0",
                "# 2 m2 ACNode b2 V 2000.0 1 110.0",
                "# 3 m3 ACNode b3 V 2000.0 1 109.99",
                "# 4 m4 ACZeroBranch zb_1_2 Q_FROM 2000.0 1 -15.0",
                "# 5 m5 ACZeroBranch zb_1_2 I_FROM 2000.0 1 0.0002",
                "# 6 m6 ACBranch br_2_3 P_FROM 500.0 1 0.05",
                "# 7 m7 ACBranch br_2_3 Q_FROM 500.0 1 0.025",
                "# 8 m8 ACBranch br_1_3 P_FROM 500.0 1 0.05",
                "# 9 m9 ACBranch br_1_3 Q_FROM 500.0 1 0.025",
                "</Measurement>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    est = ACStateEstimator(e_path, m_path, parameters=SE_PARAMS.with_overrides(max_iter=80), flat_start=True)
    res = est.estimate()
    assert res.converged
    assert res.iterations < 40


def test_unconverged_bdr_prioritization_and_warm_start_flat_fallback(tmp_path):
    """验证热启动失稳自动平启动兜底，以及带坏数据未收敛态 BDR 优先剔除真大坏数据而非近临界健康量测。"""
    # 1. 构造含强坏数据且人为将热启动初始电压/相角拉至偏远恶劣点的交流场景，
    #    验证 flat_start=False 也能自动平启动兜底收敛并精准剔除真坏数据
    ac_dir = tmp_path / "ac_warm_fb"
    ac_dir.mkdir(parents=True, exist_ok=True)
    ac_e, ac_m = _generate_ac_case(9, ac_dir, seed=2035)
    lines = ac_m.read_text(encoding="utf-8").splitlines()
    edited = []
    bad_idx = None
    for ln in lines:
        if ln.startswith("#") and " ACBranch " in ln and " P_FROM " in ln and bad_idx is None:
            parts = ln.split()
            bad_idx = int(parts[1])
            parts[-1] = f"{float(parts[-1]) + 250.0:.6f}"
            edited.append(" ".join(parts))
        else:
            edited.append(ln)
    ac_m.write_text("\n".join(edited) + "\n", encoding="utf-8")
    assert bad_idx is not None

    est = ACStateEstimator(ac_e, ac_m, parameters=SE_PARAMS, flat_start=False)
    est.prepare()
    # 故意将热启动初始电压拉至偏离真值的恶劣边界并叠加相角大幅扰动
    est.file_voltage[:] = 0.55
    est.file_theta[:] = np.linspace(-1.2, 1.2, est.n_nodes)
    res, rem = est.estimate_with_bad_data_removal(threshold=3.5, max_remove=5)
    assert res.converged
    assert [int(item.measurement.idx) for item in rem] == [bad_idx]

    # 2. 验证在 max_iter=2 的未收敛状态下，BDR 第一轮即优先选中注入的大坏数据（而非误删其他健康量测）
    est_short = ACStateEstimator(ac_e, ac_m, parameters=SE_PARAMS.with_overrides(max_iter=2), flat_start=True)
    _, rem_short = est_short.estimate_with_bad_data_removal(threshold=3.5, max_remove=3)
    assert len(rem_short) >= 1
    assert int(rem_short[0].measurement.idx) == bad_idx


def test_steam_multistage_prv_potential_floor_prevents_zero_singularity(tmp_path):
    """验证三级减压阀蒸汽网在高压平启动下，压势防穿零下界可避开 u->1e-12 真空奇点并精确收敛。"""
    from model.steam_model import load_steam_network_from_e_file
    from secore.steam_se import SteamStateEstimator

    e_file = tmp_path / "steam_prv_3stage.e"
    e_file.write_text(
        "\n".join(
            [
                "<SteamMedium>",
                "@ heat_capacity ambient_enthalpy feedwater_enthalpy reference_enthalpy reference_temperature",
                "# 2.1 2500.0 419.0 2800.0 200.0",
                "</SteamMedium>",
                "<SteamNode>",
                "@ idx name pressure enthalpy run_stat",
                "# 1 sn_1 12.0 3100.0 1",
                "# 2 sn_2 11.8 3095.0 1",
                "# 3 sn_3 6.0 2950.0 1",
                "# 4 sn_4 5.8 2945.0 1",
                "# 5 sn_5 2.5 2820.0 1",
                "# 6 sn_6 2.4 2815.0 1",
                "</SteamNode>",
                "<SteamSource>",
                "@ idx name node control_type pressure_set flow_set enthalpy_set alpha flow_min flow_max run_stat",
                "# 1 ss_1 1 PRESSURE 12.0 0.0 3100.0 1.0 0.0 500.0 1",
                "</SteamSource>",
                "<SteamLoad>",
                "@ idx name node flow_set condensate_enthalpy run_stat",
                "# 1 sl_1 2 0.20 419.0 1",
                "# 2 sl_2 4 0.15 419.0 1",
                "# 3 sl_3 6 0.12 419.0 1",
                "</SteamLoad>",
                "<SteamPipe>",
                "@ idx name i_node j_node conductance heat_loss run_stat",
                "# 1 sp_1 1 2 1.5 0.00002 1",
                "# 2 sp_2 3 4 1.5 0.00002 1",
                "# 3 sp_3 5 6 1.5 0.00002 1",
                "</SteamPipe>",
                "<SteamPressureReducer>",
                "@ idx name i_node j_node control_type ratio flow_set heat_loss run_stat",
                "# 1 sprv_1 2 3 RATIO 0.50 0.0 0.0001 1",
                "# 2 sprv_2 4 5 RATIO 0.42 0.0 0.0001 1",
                "</SteamPressureReducer>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # 先以真实三压级状态计算物理一致量测，再以高压平启动（全网 u0=144）求解
    net_ref = load_steam_network_from_e_file(e_file)
    tpl_m = tmp_path / "steam_prv_tpl.meas"
    tpl_rows = [
        "<Measurement>",
        "@ idx name dev_type dev_name meas_type weight valid value status",
    ]
    mid = 0
    for nname in ("sn_1", "sn_2", "sn_3", "sn_4", "sn_5", "sn_6"):
        for mt in ("PRESSURE", "ENTHALPY"):
            mid += 1
            tpl_rows.append(f"# {mid} m_{mid} SteamNode {nname} {mt} 100.0 1 1.0 0")
    for pname in ("sp_1", "sp_2", "sp_3"):
        for mt in ("FLOW_FROM", "H_TO"):
            mid += 1
            tpl_rows.append(f"# {mid} m_{mid} SteamPipe {pname} {mt} 50.0 1 1.0 0")
    for rname in ("sprv_1", "sprv_2"):
        for mt in ("PRESSURE_FROM", "PRESSURE_TO", "H_FROM", "H_TO"):
            mid += 1
            tpl_rows.append(f"# {mid} m_{mid} SteamPressureReducer {rname} {mt} 50.0 1 1.0 0")
    tpl_rows.append("</Measurement>")
    tpl_m.write_text("\n".join(tpl_rows) + "\n", encoding="utf-8")

    ref_est = SteamStateEstimator(net_ref, str(tpl_m), parameters=SE_PARAMS, flat_start=False)
    ref_est.prepare()
    x_true = ref_est.initial_state()
    z_true = ref_est.evaluate(x_true, ref_est.active_measurements)
    exact_rows = [
        "<Measurement>",
        "@ idx name dev_type dev_name meas_type weight valid value status",
    ]
    for pos, m_obj in enumerate(ref_est.active_measurements):
        exact_rows.append(
            f"# {int(m_obj.idx)} {m_obj.name} {m_obj.device_type} {m_obj.device_name} "
            f"{m_obj.meas_type} {float(m_obj.weight):.1f} 1 {float(z_true[pos]):.6f} 0"
        )
    exact_rows.append("</Measurement>")
    m_file = tmp_path / "steam_prv_exact.meas"
    m_file.write_text("\n".join(exact_rows) + "\n", encoding="utf-8")

    for use_flat in (True, False):
        net_run = load_steam_network_from_e_file(e_file)
        est = SteamStateEstimator(net_run, str(m_file), parameters=SE_PARAMS, flat_start=use_flat)
        est.prepare()
        rc = est.run()
        assert rc == 0
        assert est.result is not None and est.result.converged
        p_est = np.sqrt(np.maximum(est.result.x[: est.n_potential], 0.0))
        p_true = np.sqrt(np.maximum(x_true[: est.n_potential], 0.0))
        assert float(np.min(est.result.x[: est.n_potential])) > 1.0
        assert float(np.max(np.abs(p_est - p_true))) < 1e-3


def test_dc_box_constrained_kkt_releases_bad_branch_power_pinning(tmp_path):
    """验证 DC 极端支路功率坏数据把健康节点拉至电压下界墙时，盒约束驻点确认可释放 BDR 并精准剔除坏数据。"""
    dc_dir = tmp_path / "dc_box_kkt"
    dc_dir.mkdir(parents=True, exist_ok=True)
    dc_e, dc_m = _generate_dc_case(12, dc_dir, seed=2041)
    lines = dc_m.read_text(encoding="utf-8").splitlines()
    edited = []
    bad_idx = None
    for ln in lines:
        if ln.startswith("#") and " DCBranch " in ln and " P_FROM " in ln and bad_idx is None:
            parts = ln.split()
            bad_idx = int(parts[1])
            # 注入极端支路有功坏数据，将关联节点拉向物理下界 voltage_min=0.1
            parts[-1] = f"{float(parts[-1]) + 3000.0:.6f}"
            edited.append(" ".join(parts))
        else:
            edited.append(ln)
    dc_m.write_text("\n".join(edited) + "\n", encoding="utf-8")
    assert bad_idx is not None

    est = DCStateEstimator(dc_e, dc_m, parameters=SE_PARAMS, flat_start=False)
    est.prepare()
    res, rem = est.estimate_with_bad_data_removal(threshold=3.5, max_remove=5)
    assert res.converged
    assert bad_idx in [int(item.measurement.idx) for item in rem]
    v_est = res.x[: est.n_voltage]
    assert float(v_est.min()) > 0.85 and float(v_est.max()) < 1.15


def test_multi_energy_ac_fluid_without_dc_run_and_bad_data(tmp_path):
    """验证 2 域无 DC 侧多能联合（AC + Steam）执行 run() 与 identify_bad_data() 不再误委派给 ACStateEstimator 崩溃。"""
    from model.steam_model import load_steam_network_from_e_file
    from secore.hybrid_se import HybridStateEstimator
    from secore.steam_se import SteamStateEstimator

    me_dir = tmp_path / "me_ac_steam"
    me_dir.mkdir(parents=True, exist_ok=True)
    ac_e, ac_m = _generate_ac_case(6, me_dir, seed=2045)

    # 在 AC .e 模型后追加小型 Steam 子网（不含任何 DC 元件）
    ac_text = ac_e.read_text(encoding="utf-8")
    steam_block = "\n".join(
        [
            "",
            "<SteamMedium>",
            "@ heat_capacity ambient_enthalpy feedwater_enthalpy reference_enthalpy reference_temperature",
            "# 2.1 2500.0 419.0 2800.0 200.0",
            "</SteamMedium>",
            "<SteamNode>",
            "@ idx name pressure enthalpy run_stat",
            "# 1 sn_1 10.0 3000.0 1",
            "# 2 sn_2 9.6 2990.0 1",
            "# 3 sn_3 9.2 2980.0 1",
            "</SteamNode>",
            "<SteamSource>",
            "@ idx name node control_type pressure_set flow_set enthalpy_set alpha flow_min flow_max run_stat",
            "# 1 ss_1 1 PRESSURE 10.0 0.0 3000.0 1.0 0.0 500.0 1",
            "</SteamSource>",
            "<SteamLoad>",
            "@ idx name node flow_set condensate_enthalpy run_stat",
            "# 1 sl_1 3 0.20 419.0 1",
            "</SteamLoad>",
            "<SteamPipe>",
            "@ idx name i_node j_node conductance heat_loss run_stat",
            "# 1 sp_1 1 2 1.5 0.00002 1",
            "# 2 sp_2 2 3 1.5 0.00002 1",
            "</SteamPipe>",
        ]
    )
    me_e = me_dir / "me_ac_steam.e"
    me_e.write_text(ac_text + steam_block + "\n", encoding="utf-8")

    # 生成与 Steam 子网物理一致的量测并拼入 .meas
    s_net = load_steam_network_from_e_file(me_e)
    tpl_sm = me_dir / "steam_tpl.meas"
    tpl_sm.write_text(
        "\n".join(
            [
                "<Measurement>",
                "@ idx name dev_type dev_name meas_type weight valid value status",
                "# 10001 sm_p1 SteamNode sn_1 PRESSURE 100.0 1 10.0 0",
                "# 10002 sm_h1 SteamNode sn_1 ENTHALPY 100.0 1 3000.0 0",
                "# 10003 sm_p2 SteamNode sn_2 PRESSURE 100.0 1 9.6 0",
                "# 10004 sm_h2 SteamNode sn_2 ENTHALPY 100.0 1 2990.0 0",
                "# 10005 sm_p3 SteamNode sn_3 PRESSURE 100.0 1 9.2 0",
                "# 10006 sm_h3 SteamNode sn_3 ENTHALPY 100.0 1 2980.0 0",
                "# 10007 sm_f1 SteamPipe sp_1 FLOW_FROM 50.0 1 0.2 0",
                "# 10008 sm_f2 SteamPipe sp_2 FLOW_FROM 50.0 1 0.2 0",
                "</Measurement>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    s_ref = SteamStateEstimator(s_net, str(tpl_sm), parameters=SE_PARAMS, flat_start=False)
    s_ref.prepare()
    z_s = s_ref.evaluate(s_ref.initial_state(), s_ref.active_measurements)
    ac_m_lines = [ln for ln in ac_m.read_text(encoding="utf-8").splitlines() if ln.strip() != "</Measurement>"]
    has_status_col = any(ln.startswith("@") and "status" in ln.split() for ln in ac_m_lines)
    steam_meas = [
        (
            f"# {int(m_obj.idx)} {m_obj.name} {m_obj.device_type} {m_obj.device_name} "
            f"{m_obj.meas_type} {float(m_obj.weight):.1f} 1 {float(z_s[pos]):.6f}"
            + (" 0" if has_status_col else "")
        )
        for pos, m_obj in enumerate(s_ref.active_measurements)
    ]
    me_m = me_dir / "me_ac_steam.meas"
    me_m.write_text("\n".join(ac_m_lines + steam_meas + ["</Measurement>"]) + "\n", encoding="utf-8")

    est = HybridStateEstimator(me_e, me_m, parameters=SE_PARAMS, flat_start=True)
    assert isinstance(est._delegate(), ACStateEstimator) and bool(est.fluid_estimators)
    se_res = est.run()
    assert se_res is not None
    assert est.converged
    assert est.estimate_result is not None and est.estimate_result.converged


def test_active_set_box_constrained_gn_converges_without_boundary_crawl(tmp_path):
    """验证活跃集约化牛顿求解数学精确性，及超额不可删坏数据将电压拉贴物理墙时快速收敛不空爬。"""
    from scipy.sparse import csc_matrix
    from secore.se_math import detect_active_box_pinned_cols, solve_box_pinned_normal_equations

    # 1. 数学单元测试：验证块解耦求解 dx[A]=0 且自由子空间解与直接子矩阵求解完全一致
    rng = np.random.default_rng(20261126)
    A_dense = rng.normal(size=(6, 12))
    A_sp = csc_matrix(A_dense)
    G_full = A_dense @ A_dense.T
    rhs = np.asarray([-5.0, 2.0, 1.5, 8.0, -0.7, 3.3], dtype=np.float64)
    x_box = np.asarray([0.10002, 1.0, 1.0, 1.89998, 1.0, 1.0], dtype=np.float64)
    v_cols = np.arange(6, dtype=np.intp)
    pinned = detect_active_box_pinned_cols(x_box, rhs, v_cols, 0.1, 1.9, margin=1e-4)
    assert np.array_equal(pinned, np.asarray([0, 3], dtype=np.intp))
    dx_pin, ok = solve_box_pinned_normal_equations(A_sp, None, rhs, pinned, damping=0.0)
    assert ok
    assert dx_pin[0] == 0.0 and dx_pin[3] == 0.0
    free = np.asarray([1, 2, 4, 5], dtype=np.intp)
    dx_free_ref = np.linalg.solve(G_full[np.ix_(free, free)], rhs[free])
    assert np.allclose(dx_pin[free], dx_free_ref, rtol=1e-10, atol=1e-10)

    # 2. 端到端 DC 验证：禁止删坏 (max_remove=0) 且注入极端大电流坏数据把节点拉死在边界墙，验证短步收敛
    dc_dir = tmp_path / "dc_active_set_pin"
    dc_dir.mkdir(parents=True, exist_ok=True)
    dc_e, dc_m = _generate_dc_case(12, dc_dir, seed=2046)
    lines = dc_m.read_text(encoding="utf-8").splitlines()
    edited = []
    injected = 0
    for ln in lines:
        if ln.startswith("#") and " DCBranch " in ln and " P_FROM " in ln and injected < 2:
            parts = ln.split()
            parts[-1] = f"{float(parts[-1]) + 2500.0:.6f}"
            edited.append(" ".join(parts))
            injected += 1
        else:
            edited.append(ln)
    dc_m.write_text("\n".join(edited) + "\n", encoding="utf-8")

    dc_est = DCStateEstimator(dc_e, dc_m, parameters=SE_PARAMS.with_overrides(max_iter=80, max_remove=0), flat_start=True)
    dc_est.prepare()
    dc_res = dc_est.estimate()
    assert dc_res.converged
    assert dc_res.iterations < 60

    # 3. 端到端 AC 验证：禁止删坏且注入极端支路坏数据拉墙，验证活跃集快速收敛
    ac_dir = tmp_path / "ac_active_set_pin"
    ac_dir.mkdir(parents=True, exist_ok=True)
    ac_e, ac_m = _generate_ac_case(10, ac_dir, seed=2047)
    ac_lines = ac_m.read_text(encoding="utf-8").splitlines()
    ac_edited = []
    ac_inj = 0
    for ln in ac_lines:
        if ln.startswith("#") and " ACBranch " in ln and " Q_FROM " in ln and ac_inj < 2:
            parts = ln.split()
            parts[-1] = f"{float(parts[-1]) - 1500.0:.6f}"
            ac_edited.append(" ".join(parts))
            ac_inj += 1
        else:
            ac_edited.append(ln)
    ac_m.write_text("\n".join(ac_edited) + "\n", encoding="utf-8")

    ac_est = ACStateEstimator(ac_e, ac_m, parameters=SE_PARAMS.with_overrides(max_iter=80, max_remove=0), flat_start=True)
    ac_est.prepare()
    ac_res = ac_est.estimate()
    assert ac_res.converged
    assert ac_res.iterations < 60


def test_dirty_warm_start_switches_to_flat_start_before_bdr(tmp_path):
    """验证严重污染热启动 (flat_start=False) 首轮未收敛时自动切换平启动，不误删健康量测。"""
    dc_dir = tmp_path / "dc_dirty_warm"
    dc_dir.mkdir(parents=True, exist_ok=True)
    dc_e, dc_m = _generate_dc_case(12, dc_dir, seed=2048)

    # 严重污染 .e 中直流母线初始电压值（交替设 0.15 / 1.85 倍基准）
    e_lines = dc_e.read_text(encoding="utf-8").splitlines()
    in_dc_node = False
    dirty_lines = []
    k = 0
    for ln in e_lines:
        if ln.strip() == "<DCNode>":
            in_dc_node = True
            dirty_lines.append(ln)
            continue
        if ln.strip() == "</DCNode>":
            in_dc_node = False
            dirty_lines.append(ln)
            continue
        if in_dc_node and ln.startswith("#"):
            parts = ln.split()
            vb = float(parts[3])
            parts[4] = f"{vb * (0.15 if k % 2 == 0 else 1.85):.6f}"
            k += 1
            dirty_lines.append(" ".join(parts))
        else:
            dirty_lines.append(ln)
    dc_e.write_text("\n".join(dirty_lines) + "\n", encoding="utf-8")

    est = DCStateEstimator(dc_e, dc_m, parameters=SE_PARAMS.with_overrides(max_remove=10), flat_start=False)
    est.prepare()
    res, rem = est.estimate_with_bad_data_removal(threshold=3.5, max_remove=10)
    assert res.converged
    assert len(rem) == 0


def test_fluid_sawtooth_limit_cycle_damping_breaks_stagnation(tmp_path):
    """验证流体无阻尼 2~3 步锯齿周期极限环下，9 位冻结目标函数检测可及时切入曲率阻尼打破震荡收敛。"""
    from model.steam_model import load_steam_network_from_e_file
    from secore.steam_se import SteamStateEstimator

    # 构造 2 级减压阀蒸汽网并施加 6 数量级异构权重与轻微噪声，回归验证曲率阻尼稳定收敛
    e_file = tmp_path / "steam_sawtooth.e"
    e_file.write_text(
        "\n".join(
            [
                "<SteamMedium>",
                "@ heat_capacity ambient_enthalpy feedwater_enthalpy reference_enthalpy reference_temperature",
                "# 2.1 2500.0 419.0 2800.0 200.0",
                "</SteamMedium>",
                "<SteamNode>",
                "@ idx name pressure enthalpy run_stat",
                "# 1 sn_1 18.0 2950.0 1",
                "# 2 sn_2 17.4 2940.0 1",
                "# 3 sn_3 9.0 2940.0 1",
                "# 4 sn_4 8.5 2925.0 1",
                "# 5 sn_5 4.0 2925.0 1",
                "# 6 sn_6 3.6 2910.0 1",
                "</SteamNode>",
                "<SteamSource>",
                "@ idx name node control_type pressure_set flow_set enthalpy_set alpha flow_min flow_max run_stat",
                "# 1 ss_1 1 PRESSURE 18.0 0.0 2950.0 1.0 0.0 500.0 1",
                "</SteamSource>",
                "<SteamLoad>",
                "@ idx name node flow_set condensate_enthalpy run_stat",
                "# 1 sl_1 2 0.15 419.0 1",
                "# 2 sl_2 4 0.15 419.0 1",
                "# 3 sl_3 6 0.12 419.0 1",
                "</SteamLoad>",
                "<SteamPipe>",
                "@ idx name i_node j_node conductance heat_loss run_stat",
                "# 1 sp_1 1 2 1.5 0.00002 1",
                "# 2 sp_2 3 4 1.5 0.00002 1",
                "# 3 sp_3 5 6 1.5 0.00002 1",
                "</SteamPipe>",
                "<SteamPressureReducer>",
                "@ idx name i_node j_node control_type ratio flow_set heat_loss run_stat",
                "# 1 sprv_1 2 3 RATIO 0.517 0.0 0.0001 1",
                "# 2 sprv_2 4 5 RATIO 0.471 0.0 0.0001 1",
                "</SteamPressureReducer>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    net_ref = load_steam_network_from_e_file(e_file)
    tpl_m = tmp_path / "steam_sawtooth_tpl.meas"
    tpl_rows = ["<Measurement>", "@ idx name dev_type dev_name meas_type weight valid value status"]
    mid = 0
    weights_cycle = [0.1, 1.0, 10.0, 1000.0, 1e5]
    for nname in ("sn_1", "sn_2", "sn_3", "sn_4", "sn_5", "sn_6"):
        for mt in ("PRESSURE", "ENTHALPY"):
            mid += 1
            w = weights_cycle[mid % len(weights_cycle)]
            tpl_rows.append(f"# {mid} m_{mid} SteamNode {nname} {mt} {w} 1 100.0 0")
    for pname in ("sp_1", "sp_2", "sp_3"):
        for mt in ("FLOW_FROM", "H_TO"):
            mid += 1
            w = weights_cycle[mid % len(weights_cycle)]
            tpl_rows.append(f"# {mid} m_{mid} SteamPipe {pname} {mt} {w} 1 50.0 0")
    for rname in ("sprv_1", "sprv_2"):
        for mt in ("PRESSURE_FROM", "PRESSURE_TO", "H_FROM", "H_TO"):
            mid += 1
            w = weights_cycle[mid % len(weights_cycle)]
            tpl_rows.append(f"# {mid} m_{mid} SteamPressureReducer {rname} {mt} {w} 1 50.0 0")
    tpl_rows.append("</Measurement>")
    tpl_m.write_text("\n".join(tpl_rows) + "\n", encoding="utf-8")

    ref_est = SteamStateEstimator(net_ref, str(tpl_m), parameters=SE_PARAMS, flat_start=False)
    ref_est.prepare()
    x_true = ref_est.initial_state()
    z_true = ref_est.evaluate(x_true, ref_est.active_measurements)
    rng = np.random.default_rng(438)
    noisy_rows = ["<Measurement>", "@ idx name dev_type dev_name meas_type weight valid value status"]
    for pos, m_obj in enumerate(ref_est.active_measurements):
        sigma = 0.25 / float(np.sqrt(max(float(m_obj.weight), 1.0)))
        val = float(z_true[pos]) + float(rng.normal(0.0, sigma))
        noisy_rows.append(
            f"# {int(m_obj.idx)} {m_obj.name} {m_obj.device_type} {m_obj.device_name} "
            f"{m_obj.meas_type} {float(m_obj.weight):.1f} 1 {val:.6f} 0"
        )
    noisy_rows.append("</Measurement>")
    m_file = tmp_path / "steam_sawtooth_noisy.meas"
    m_file.write_text("\n".join(noisy_rows) + "\n", encoding="utf-8")

    net_run = load_steam_network_from_e_file(e_file)
    est = SteamStateEstimator(net_run, str(m_file), parameters=SE_PARAMS.with_overrides(max_iter=120), flat_start=True)
    est.prepare()
    rc = est.run()
    assert rc == 0
    assert est.result is not None and est.result.converged
    assert est.result.iterations < 120


def test_fluid_nonnegative_potential_active_set_prevents_zero_wall_oscillation(tmp_path):
    """验证热网极端流量坏数据将节点压势拉至非负下界 1e-12 时，活跃集约化牛顿步可快速收敛不震荡。"""
    from model.heat_model import load_heat_network_from_e_file
    from secore.heat_se import HeatStateEstimator

    e_file = tmp_path / "heat_zero_wall.e"
    e_file.write_text(
        "\n".join(
            [
                "<HeatMedium>",
                "@ heat_capacity ambient_temperature return_temperature_default",
                "# 4.186 15.0 50.0",
                "</HeatMedium>",
                "<HeatNode>",
                "@ idx name pressure supply_temperature return_temperature run_stat",
                "# 1 hn_1 1.20 80.0 50.0 1",
                "# 2 hn_2 1.15 79.0 50.5 1",
                "# 3 hn_3 1.10 78.0 51.0 1",
                "# 4 hn_4 1.05 77.0 51.5 1",
                "</HeatNode>",
                "<HeatSource>",
                "@ idx name node control_type pressure_set flow_set supply_temperature_set return_temperature_set alpha flow_min flow_max run_stat",
                "# 1 hs_1 1 PRESSURE 1.20 0.0 80.0 50.0 1.0 0.0 200.0 1",
                "</HeatSource>",
                "<HeatLoad>",
                "@ idx name node flow_set return_temperature_set run_stat",
                "# 1 hl_1 3 0.25 51.0 1",
                "# 2 hl_2 4 0.25 51.5 1",
                "</HeatLoad>",
                "<HeatPipe>",
                "@ idx name i_node j_node conductance heat_loss run_stat",
                "# 1 hp_1 1 2 2.0 0.0001 1",
                "# 2 hp_2 2 3 2.0 0.0001 1",
                "# 3 hp_3 3 4 2.0 0.0001 1",
                "</HeatPipe>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    net_ref = load_heat_network_from_e_file(e_file)
    tpl_m = tmp_path / "heat_zero_wall_tpl.meas"
    tpl_rows = ["<Measurement>", "@ idx name dev_type dev_name meas_type weight valid value status"]
    mid = 0
    for nname in ("hn_1", "hn_2", "hn_3", "hn_4"):
        for mt in ("PRESSURE", "T_SUPPLY", "T_RETURN"):
            mid += 1
            tpl_rows.append(f"# {mid} m_{mid} HeatNode {nname} {mt} 100.0 1 1.0 0")
    for pname in ("hp_1", "hp_2", "hp_3"):
        for mt in ("FLOW_FROM", "FLOW_TO"):
            mid += 1
            tpl_rows.append(f"# {mid} m_{mid} HeatPipe {pname} {mt} 200.0 1 0.5 0")
    tpl_rows.append("</Measurement>")
    tpl_m.write_text("\n".join(tpl_rows) + "\n", encoding="utf-8")

    ref_est = HeatStateEstimator(net_ref, str(tpl_m), parameters=SE_PARAMS, flat_start=False)
    ref_est.prepare()
    z_true = ref_est.evaluate(ref_est.initial_state(), ref_est.active_measurements)
    bad_rows = ["<Measurement>", "@ idx name dev_type dev_name meas_type weight valid value status"]
    for pos, m_obj in enumerate(ref_est.active_measurements):
        val = float(z_true[pos])
        # 在末端支路 hp_3 FLOW_TO 注入极端大流量坏数据，将节点 hn_4 压势死拉向非负下界 1e-12
        if m_obj.device_name == "hp_3" and m_obj.meas_type == "FLOW_TO":
            val = val - 25.0
        bad_rows.append(
            f"# {int(m_obj.idx)} {m_obj.name} {m_obj.device_type} {m_obj.device_name} "
            f"{m_obj.meas_type} {float(m_obj.weight):.1f} 1 {val:.6f} 0"
        )
    bad_rows.append("</Measurement>")
    m_file = tmp_path / "heat_zero_wall.meas"
    m_file.write_text("\n".join(bad_rows) + "\n", encoding="utf-8")

    net_run = load_heat_network_from_e_file(e_file)
    est = HeatStateEstimator(net_run, str(m_file), parameters=SE_PARAMS.with_overrides(max_iter=80), flat_start=True)
    est.prepare()
    rc = est.run()
    assert rc == 0
    assert est.result is not None and est.result.converged
    assert est.result.iterations < 80


def test_ac_dc_lm_guard_allows_healthy_wall_crossing_into_active_set(tmp_path):
    """验证健康幅值贴墙跨界步不被 LM 护栏劫持为重阻尼蜗牛爬，可迅速接入活跃集并满足盒约束 KKT 收敛。"""
    # DC：多条支路功率同时注入极端坏数据且 max_remove=0，触发多节点先后撞墙接入活跃集
    dc_dir = tmp_path / "dc_multi_wall"
    dc_dir.mkdir(parents=True, exist_ok=True)
    dc_e, dc_m = _generate_dc_case(18, dc_dir, seed=2055)
    dc_lines = dc_m.read_text(encoding="utf-8").splitlines()
    edited = []
    inj = 0
    for ln in dc_lines:
        if ln.startswith("#") and " DCBranch " in ln and " P_FROM " in ln and inj < 5:
            parts = ln.split()
            parts[-1] = f"{float(parts[-1]) + (3000.0 if inj % 2 == 0 else -3000.0):.6f}"
            edited.append(" ".join(parts))
            inj += 1
        else:
            edited.append(ln)
    dc_m.write_text("\n".join(edited) + "\n", encoding="utf-8")

    dc_est = DCStateEstimator(dc_e, dc_m, parameters=SE_PARAMS.with_overrides(max_iter=100, max_remove=0), flat_start=True)
    dc_est.prepare()
    dc_res = dc_est.estimate()
    assert dc_res.converged
    assert dc_res.iterations < 80

    # AC：多条支路无功/电流同时注入极端坏数据且 max_remove=0，验证不陷入 200 步重阻尼蜗牛爬
    ac_dir = tmp_path / "ac_multi_wall"
    ac_dir.mkdir(parents=True, exist_ok=True)
    ac_e, ac_m = _generate_ac_case(16, ac_dir, seed=2056)
    ac_lines = ac_m.read_text(encoding="utf-8").splitlines()
    ac_edited = []
    ac_inj = 0
    for ln in ac_lines:
        if ln.startswith("#") and " ACBranch " in ln and " Q_FROM " in ln and ac_inj < 4:
            parts = ln.split()
            parts[-1] = f"{float(parts[-1]) - 1800.0:.6f}"
            ac_edited.append(" ".join(parts))
            ac_inj += 1
        else:
            ac_edited.append(ln)
    ac_m.write_text("\n".join(ac_edited) + "\n", encoding="utf-8")

    ac_est = ACStateEstimator(ac_e, ac_m, parameters=SE_PARAMS.with_overrides(max_iter=100, max_remove=0), flat_start=True)
    ac_est.prepare()
    ac_res = ac_est.estimate()
    assert ac_res.converged
    assert ac_res.iterations < 80


def test_bdr_warm_start_resets_pinned_voltage_and_avoids_low_branch_trap(tmp_path):
    """验证 BDR 删坏后即使上一轮贴墙收敛，也能将贴墙电压复位为 1.0，跳出低电压下支盆地并快速达全局最优。"""
    # 1. DC：极端支路功率坏数据把局部节点电压拍至下界 0.10 并贴墙收敛，删坏后必须摆脱下支并低步收敛
    dc_dir = tmp_path / "dc_bdr_pin"
    dc_dir.mkdir(parents=True, exist_ok=True)
    dc_e, dc_m = _generate_dc_case(20, dc_dir, seed=2071)
    dc_lines = dc_m.read_text(encoding="utf-8").splitlines()
    edited = []
    injected = 0
    for ln in dc_lines:
        if ln.startswith("#") and " DCBranch " in ln and " P_FROM " in ln and injected < 3:
            parts = ln.split()
            parts[-1] = f"{float(parts[-1]) - 5000.0:.6f}"
            edited.append(" ".join(parts))
            injected += 1
        else:
            edited.append(ln)
    dc_m.write_text("\n".join(edited) + "\n", encoding="utf-8")

    dc_est = DCStateEstimator(dc_e, dc_m, parameters=SE_PARAMS.with_overrides(max_iter=100, bad_threshold=4.0), flat_start=True)
    dc_est.prepare()
    dc_res, dc_rem = dc_est.estimate_with_bad_data_removal(verbose=False)
    assert dc_res.converged
    assert dc_res.iterations <= 30
    assert len(dc_rem) >= 1
    assert float(np.min(dc_res.x[: dc_est.n_voltage])) > 0.5

    # 2. AC：极端支路无功坏数据触发贴墙后，BDR 剔除坏数据后应恢复健康电压且无须空磨百步
    ac_dir = tmp_path / "ac_bdr_pin"
    ac_dir.mkdir(parents=True, exist_ok=True)
    ac_e, ac_m = _generate_ac_case(18, ac_dir, seed=2072)
    ac_lines = ac_m.read_text(encoding="utf-8").splitlines()
    ac_edited = []
    ac_inj = 0
    for ln in ac_lines:
        if ln.startswith("#") and " ACBranch " in ln and " Q_FROM " in ln and ac_inj < 2:
            parts = ln.split()
            parts[-1] = f"{float(parts[-1]) - 2500.0:.6f}"
            ac_edited.append(" ".join(parts))
            ac_inj += 1
        else:
            ac_edited.append(ln)
    ac_m.write_text("\n".join(ac_edited) + "\n", encoding="utf-8")

    ac_est = ACStateEstimator(ac_e, ac_m, parameters=SE_PARAMS.with_overrides(max_iter=100, bad_threshold=4.0), flat_start=True)
    ac_est.prepare()
    ac_res, ac_rem = ac_est.estimate_with_bad_data_removal(verbose=False)
    assert ac_res.converged
    assert ac_res.iterations <= 30
    assert len(ac_rem) >= 1
    v_ac = ac_res.x[ac_est.n_angle : ac_est.base_switch_re]
    assert float(np.min(v_ac)) > 0.5


def test_fluid_and_me_smooth_damping_release_avoids_high_damp_stall(tmp_path):
    """验证流体与多能联合在高阻尼提示起步下，连续满步单调改善时可平滑释放阻尼并快速收敛，无高阻尼焊死。"""
    from model.steam_model import load_steam_network_from_e_file
    from secore.steam_se import SteamStateEstimator

    # 1. 蒸汽网以 _hint_lm_damping=10.0（模拟高阻尼切入）起步，验证不会焊死高阻尼且步数紧凑、max_correction 健康
    lines = [
        "<SteamMedium>",
        "@ density compressibility molar_mass temperature heat_capacity ambient_enthalpy reference_temperature reference_enthalpy feedwater_enthalpy flow_factor",
        "# 4.0 1.0 0.018 473.15 2.08 419.0 100.0 2676.0 419.0 1.0",
        "</SteamMedium>",
        "<SteamNode>",
        "@ idx name pressure enthalpy temperature run_stat",
    ]
    for i in range(1, 11):
        lines.append(f"# {i} sn_{i} {10.0 - 0.03 * i:.4f} 3000.0 255.76923 1")
    lines.append("</SteamNode>")
    lines.append("<SteamSource>\n@ idx name node control_type pressure_set flow_set alpha flow_min flow_max enthalpy_set run_stat\n# 1 ssrc_1 1 PRESSURE 10.0 0.0 1.0 0.0 5.0 3000.0 1\n</SteamSource>")
    lines.append("<SteamLoad>\n@ idx name node flow_set condensate_enthalpy run_stat")
    for idx_l, nd in enumerate(range(6, 11), start=1):
        lines.append(f"# {idx_l} sld_{nd} {nd} 0.2 419.0 1")
    lines.append("</SteamLoad>")
    lines.append("<SteamPipe>\n@ idx name i_node j_node conductance heat_loss run_stat")
    for pid, child in enumerate(range(2, 11), start=1):
        lines.append(f"# {pid} sp_{child // 2}_{child} {child // 2} {child} 1.0 1e-5 1")
    lines.append("</SteamPipe>")
    se = tmp_path / "steam_damp_release.e"
    se.write_text("\n".join(lines) + "\n", encoding="utf-8")

    meas_rows = ["<Measurement>", "@ idx name dev_type dev_name meas_type weight valid value"]
    mid = 1
    for i in range(1, 11):
        meas_rows.append(f"# {mid} m_{mid} SteamNode sn_{i} PRESSURE 100.0 1 {10.0 - 0.03 * i:.6f}")
        mid += 1
        meas_rows.append(f"# {mid} m_{mid} SteamNode sn_{i} ENTHALPY 1.0 1 3000.0")
        mid += 1
    for child in range(2, 11):
        meas_rows.append(f"# {mid} m_{mid} SteamPipe sp_{child // 2}_{child} FLOW_FROM 100.0 1 0.2")
        mid += 1
    meas_rows.append("</Measurement>")
    sm = tmp_path / "steam_damp_release.meas"
    sm.write_text("\n".join(meas_rows) + "\n", encoding="utf-8")

    net = load_steam_network_from_e_file(str(se))
    est = SteamStateEstimator(net, str(sm), parameters=SE_PARAMS.with_overrides(max_iter=80), flat_start=True)
    est.prepare()
    x0_shifted = est.initial_state().copy()
    x0_shifted[: est.n_potential] *= np.linspace(0.65, 0.55, est.n_potential)
    res = est.estimate(x0=x0_shifted, _hint_lm_damping=10.0)
    assert res.converged
    assert res.iterations < 50
    assert res.max_correction < 1e-2
    assert float(getattr(res, "_final_lm_damping", 0.0)) < 1.0


def test_mkl_pardiso_windows_2thread_guard():
    """验证 Windows 平台自动规避 Intel oneMKL PARDISO 2 线程 phase=22 访问违例，且不影响 1/4/8 线程及 Linux。"""
    from secore.mkl_pardiso import _sanitize_mkl_threads

    assert _sanitize_mkl_threads(1, platform_name="win32") == 1
    assert _sanitize_mkl_threads(2, platform_name="win32") == 1
    assert _sanitize_mkl_threads(4, platform_name="win32") == 4
    assert _sanitize_mkl_threads(8, platform_name="win32") == 8
    assert _sanitize_mkl_threads(2, platform_name="linux") == 2
    assert _sanitize_mkl_threads(0, platform_name="win32") == 1


def test_marquardt_jacobi_scaling_continuous_below_005_damping():
    """验证极端异构对角元矩阵（diag_ratio > 5e7）在低阻尼 (<0.05) 下仍连续启用 Jacobi 相对阻尼，无阶跃断崖。"""
    from scipy.sparse import csc_matrix
    from secore.se_math import CholmodAAtNormalEquationSolver

    # 构造 4x4 极端异构对角元 A，使 G = A A^T 对角元跨度为 1e10 (> 5e7)
    d = np.array([1.0, 100.0, 1e3, 1e5], dtype=np.float64)
    A = csc_matrix(np.diag(d))
    rhs = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    solver = CholmodAAtNormalEquationSolver(assume_fixed_pattern=False)
    dx, _ = solver.solve(A, rhs, damping=0.01)
    assert solver._last_factor_scaled is True
    # 相对阻尼 (G + 0.01 * diag(G)) dx = rhs => dx_i = rhs_i / (1.01 * d_i^2)
    expected = rhs / (1.01 * d * d)
    assert np.allclose(dx, expected, rtol=1e-10, atol=1e-12)


def test_ac_dc_hybrid_curvature_damping_hint_smooth_release(tmp_path):
    """验证 AC/DC/Hybrid 携带高初始曲率阻尼进入平滑区后，可温和释放阻尼并在低迭代数内精确收敛。"""
    ac_dir = tmp_path / "ac_rel"
    dc_dir = tmp_path / "dc_rel"
    hyb_dir = tmp_path / "hyb_rel"
    for d in (ac_dir, dc_dir, hyb_dir):
        d.mkdir(parents=True, exist_ok=True)

    ac_e, ac_m = _generate_ac_case(10, ac_dir, seed=2061, inject_bad=False)
    ac_est = ACStateEstimator(ac_e, ac_m, parameters=SE_PARAMS.with_overrides(max_iter=80), flat_start=True)
    ac_res = ac_est.estimate(_hint_lm_damping=1.0)
    assert ac_res.converged
    assert ac_res.iterations < 50
    assert float(getattr(ac_res, "_final_lm_damping", 0.0)) < 0.5

    dc_e, dc_m = _generate_dc_case(10, dc_dir, seed=2062, inject_bad=False)
    dc_est = DCStateEstimator(dc_e, dc_m, parameters=SE_PARAMS.with_overrides(max_iter=80), flat_start=True)
    dc_res = dc_est.estimate(_hint_lm_damping=1.0)
    assert dc_res.converged
    assert dc_res.iterations < 50
    assert float(getattr(dc_res, "_final_lm_damping", 0.0)) < 0.5

    hyb_e, hyb_m = _generate_hybrid_case(8, 6, hyb_dir)
    hyb_est = HybridStateEstimator(hyb_e, hyb_m, parameters=SE_PARAMS.with_overrides(max_iter=80), flat_start=True)
    hyb_res = hyb_est.estimate(_hint_lm_damping=1.0)
    assert hyb_res.converged
    assert hyb_res.iterations < 50
    assert float(getattr(hyb_res, "_final_lm_damping", 0.0)) < 0.5


def test_anderson_accelerator_extrapolates_slow_linear_fixed_point():
    """验证 Type-II Anderson 加速器对谱半径 0.99 的慢线性不动点迭代可在数步内直接外推至真解，且阻尼变化自动重置窗口。"""
    from secore.se_math import AndersonAccelerator

    # 构造不动点映射 G(x) = A x + b，主特征值 0.99（普通迭代需约 1400 步收敛至 1e-6）
    A = np.diag([0.99, 0.90, 0.70])
    x_star = np.array([2.5, -1.2, 0.8], dtype=np.float64)
    b = (np.eye(3) - A) @ x_star

    x = np.zeros(3, dtype=np.float64)
    accel = AndersonAccelerator(m=4, min_slow_streak=3)
    prev_dx = np.inf
    hit = False
    for _ in range(18):
        x_next = A @ x + b
        cur_dx = float(np.max(np.abs(x_next - x)))
        ratio = cur_dx / prev_dx if np.isfinite(prev_dx) and prev_dx > 0.0 else 0.0
        x_aa = accel.update_and_propose(x, x_next, step_ratio=ratio, damping=0.0, allow_propose=True)
        prev_dx = cur_dx
        if x_aa is not None:
            x = x_aa
            accel.on_accepted()
            if float(np.max(np.abs(x - x_star))) < 1e-6:
                hit = True
                break
        else:
            x = x_next
    assert hit, f"Anderson acceleration failed to reach fixed point: err={np.max(np.abs(x - x_star))}"
    # 验证阻尼变化时自动清空切空间窗口
    accel.update_and_propose(x_star, x_star + 1e-3, step_ratio=0.95, damping=0.1)
    assert accel.update_and_propose(x_star + 1e-3, x_star + 2e-3, step_ratio=0.95, damping=0.5) is None


def test_nielsen_lm_damping_and_projected_box_kkt_unit():
    """验证 Nielsen (1999) 连续增益比阻尼更新律在好/中/差三种模型匹配度下的行为，及 Projected KKT 扣墙逻辑。"""
    from secore.se_math import nielsen_lm_damping_update, projected_box_kkt_residual

    rhs = np.array([2.0, -1.0], dtype=np.float64)
    dx = np.array([0.5, -0.25], dtype=np.float64)
    lam = 0.2
    # half_obj=True 时 pred = 0.5 * (g^T dx + lam * ||dx||^2) = 0.5 * (1.25 + 0.2 * 0.3125) = 0.65625
    pred_exact = 0.5 * (float(np.dot(rhs, dx)) + lam * float(np.dot(dx, dx)))
    # 1) rho == 1.0 (模型极准): 按 1/3 缩减阻尼
    lam_good, rho_good = nielsen_lm_damping_update(lam, rhs, dx, pred_exact, 1.0, half_obj=True)
    assert np.isclose(rho_good, 1.0, rtol=1e-10)
    assert np.isclose(lam_good, lam / 3.0, rtol=1e-10)
    # 2) rho == 0.5 (中等弯道): 因子 == 1.0，精确稳停在当前阻尼台阶
    lam_mid, rho_mid = nielsen_lm_damping_update(lam, rhs, dx, 0.5 * pred_exact, 1.0, half_obj=True)
    assert np.isclose(rho_mid, 0.5, rtol=1e-10)
    assert np.isclose(lam_mid, lam, rtol=1e-10)
    # 3) rho == 0.1 (严重高估): 提前温和抬升阻尼，避免撞回溯
    lam_bad, rho_bad = nielsen_lm_damping_update(lam, rhs, dx, 0.1 * pred_exact, 1.0, half_obj=True)
    assert np.isclose(rho_bad, 0.1, rtol=1e-10)
    assert lam_bad > lam * 1.4

    # 验证 Projected KKT 扣除紧贴下界且梯度指向墙外的活跃约束分量
    x = np.array([0.5, 1.0, 1.0], dtype=np.float64)
    g = np.array([-100.0, 1e-5, 2.0], dtype=np.float64)
    diag = np.array([10.0, 10.0, 10.0], dtype=np.float64)
    core_kkt, all_kkt = projected_box_kkt_residual(
        x, g, diag, np.array([0, 1]), 0.5, 1.5, core_cols=np.array([0, 1])
    )
    assert core_kkt <= 1e-5
    assert np.isclose(all_kkt, 0.2, rtol=1e-12)


def test_critical_leverage_dimensionless_and_adaptive_bad_threshold_unit():
    """验证无量纲临界冗余度保护（高权不漏判、低权不误判）与自适应坏数据阈值。"""
    from secore.se_math import (
        compute_adaptive_bad_threshold,
        compute_normalized_residuals_for_bad_data,
        is_critical_leverage_row,
    )

    # 1. 高权临界量测（w=1e5, R=1e-5, H_ii=R*(1-1e-6)）必须识别为临界；
    #    低权冗余伪量测（w=0.01, R=100, H_ii=10, S_ii=0.9）绝不可误判为临界
    weights = np.array([1e5, 0.01, 1e4], dtype=np.float64)
    R_diag = 1.0 / weights
    cur_lev = np.array([R_diag[0] * (1.0 - 1e-6), 10.0, 0.2 * R_diag[2]], dtype=np.float64)
    assert is_critical_leverage_row(cur_lev, weights, 0) is True
    assert is_critical_leverage_row(cur_lev, weights, 1) is False
    assert is_critical_leverage_row(cur_lev, weights, 2) is False

    # 2. 准临界高权量测（S_ii = 1e-6, 原始残差仅 0.016 sigma）在 1e-4 临界保护下必须归零，不再放大成 16 sigma
    res = np.array([5.2e-5, 2.0, 0.05], dtype=np.float64)
    norm, crit = compute_normalized_residuals_for_bad_data(res, weights, cur_lev)
    assert crit.tolist() == [True, False, False]
    assert norm[0] == 0.0
    assert norm[2] > 5.0

    # 3. 中小网（<=200）严格保持用户 base_threshold；万级大网按 FWER 守恒自动上调
    thr_small, row_small = compute_adaptive_bad_threshold(4.0, 120)
    assert thr_small == 4.0 and row_small is None
    thr_custom, _ = compute_adaptive_bad_threshold(3.0, 150)
    assert thr_custom == 3.0
    thr_large, _ = compute_adaptive_bad_threshold(4.0, 25000)
    assert 4.9 < thr_large < 5.3

    # 4. 异构权值（w_ratio=1e5）分桶校准：膨胀高权桶阈值上调压制误删，正常桶保持不变，真坏数据仍清晰检出
    rng = np.random.default_rng(1234)
    n_low, n_high = 500, 500
    w_het = np.concatenate([np.full(n_low, 1.0), np.full(n_high, 1e5)])
    rn_low = np.abs(rng.normal(0.0, 1.0, size=n_low))
    rn_high = np.abs(rng.normal(0.0, 3.0, size=n_high))  # 高权桶整体方差低估 9 倍（std=3x）
    rn_high[0] = 60.0  # 真实大幅坏数据
    rn_all = np.concatenate([rn_low, rn_high])
    tau_s, per_row = compute_adaptive_bad_threshold(4.0, n_low + n_high, normalized=rn_all, weights=w_het)
    assert per_row is not None
    assert np.allclose(per_row[:n_low], tau_s)
    assert float(per_row[n_low]) > 2.2 * tau_s
    # 误标率从几十条压至极低，且真实 60 sigma 坏数据必被检出
    high_hits = np.flatnonzero(rn_high > per_row[n_low:])
    assert 0 in high_hits.tolist()
    assert high_hits.size <= 3


def test_pseudo_measurement_participates_in_bad_data_removal(tmp_path):
    """验证冗余错误伪量测（MEAS_STATUS_PSEUDO）可参与坏数据辨识并被排除。"""
    from model.meas_model import MEAS_STATUS_PSEUDO

    ac_dir = tmp_path / "ac_pseudo_bdr"
    ac_dir.mkdir(parents=True, exist_ok=True)
    ac_e, ac_m = _generate_ac_case(12, ac_dir, seed=2041)

    # 在正常量测基础上追加一条冗余支路 P_FROM 量测，加载后在活跃量测表中将其标为 PSEUDO 并注入大偏差
    lines = ac_m.read_text(encoding="utf-8").splitlines()
    target_row = None
    max_idx = 0
    for ln in lines:
        if ln.startswith("#"):
            parts = ln.split()
            if len(parts) >= 8 and parts[1].isdigit():
                max_idx = max(max_idx, int(parts[1]))
                if parts[3] == "ACBranch" and parts[5] == "P_FROM":
                    target_row = parts
    assert target_row is not None
    pseudo_idx = max_idx + 1
    bad_val = float(target_row[-1]) + 150.0
    bad_pseudo_line = (
        f"# {pseudo_idx} bad_pseudo_p {target_row[3]} {target_row[4]} "
        f"{target_row[5]} 100.0 1 {bad_val:.6f}"
    )
    out_lines = []
    inserted = False
    for ln in lines:
        if (not inserted) and ln.strip().startswith("</Measurement"):
            out_lines.append(bad_pseudo_line)
            inserted = True
        out_lines.append(ln)
    assert inserted
    ac_m_bad = ac_dir / "pseudo_bad.meas"
    ac_m_bad.write_text("\n".join(out_lines) + "\n", encoding="utf-8")

    est = ACStateEstimator(
        ac_e,
        ac_m_bad,
        parameters=SE_PARAMS.with_overrides(bad_threshold=4.0, max_remove=5),
        flat_start=True,
    )
    est.prepare()
    active_tbl = est._common_measurement_plan_table(est._active_measurement_plan_tables_ref()).table
    pseudo_hits = np.flatnonzero(np.asarray(active_tbl.idx, dtype=np.int64) == pseudo_idx)
    assert pseudo_hits.size == 1
    active_tbl.status_code[int(pseudo_hits[0])] = MEAS_STATUS_PSEUDO

    res, removed = est.estimate_with_bad_data_removal()
    assert res.converged
    removed_idxs = {int(it.measurement.idx) for it in removed}
    assert pseudo_idx in removed_idxs


def test_nielsen_trust_region_controller_anti_limit_cycle_and_anderson_rolling_window():
    """验证 NielsenTrustRegionController 反极限环下界记忆与自动解锁，及 AA 小步滚动窗口。"""
    from secore.se_math import AndersonAccelerator, NielsenTrustRegionController

    ctrl = NielsenTrustRegionController()
    rhs = np.array([1.0, 1.0], dtype=np.float64)
    dx = np.array([1.0, 1.0], dtype=np.float64)
    # 两次“缩减 -> 回溯反弹”后，控制器必须锁定 bounce_floor，阻止第三次跌穿临界阻尼
    lam, _ = ctrl.update(0.4, rhs, dx, actual_drop=1.2, step_scale=1.0, current_obj=100.0, half_obj=True)
    assert lam < 0.4
    lam, _ = ctrl.update(lam, rhs, dx, actual_drop=0.05, step_scale=0.25, current_obj=99.9, half_obj=True)
    assert lam > 0.2
    lam2, _ = ctrl.update(lam, rhs, dx, actual_drop=1.5, step_scale=1.0, current_obj=99.0, half_obj=True)
    assert lam2 < lam
    lam3, _ = ctrl.update(lam2, rhs, dx, actual_drop=0.05, step_scale=0.25, current_obj=98.9, half_obj=True)
    assert ctrl.bounce_floor > 0.0
    # 目标尚未大幅下降时，即便 rho≈1 也不允许跌破 bounce_floor
    lam_hold, _ = ctrl.update(lam3, rhs, dx, actual_drop=2.0, step_scale=1.0, current_obj=97.0, half_obj=True)
    assert lam_hold >= ctrl.bounce_floor - 1e-12
    # 目标下降 >=10%（离开高曲率区）且模型匹配良态（rho≈1）后，自动释放下界恢复二阶缩减
    lam_free, _ = ctrl.update(lam_hold, rhs, dx, actual_drop=1.0 + lam_hold, step_scale=1.0, current_obj=80.0, half_obj=True)
    assert ctrl.bounce_floor == 0.0
    assert lam_free < lam_hold

    # 验证 AndersonAccelerator 光滑小步采纳时保留切空间，大步采纳时重置
    aa = AndersonAccelerator(m=5)
    for k in range(4):
        xp = np.array([1.0 / (k + 1), 0.5 / (k + 1)], dtype=np.float64)
        xn = xp * 0.9
        aa.update_and_propose(xp, xn, step_ratio=0.9, damping=0.0, allow_propose=False)
    assert len(aa._df_hist) == 3
    aa.on_accepted(step_norm=0.01)
    assert len(aa._df_hist) == 3
    assert aa._last_x is None
    aa.on_accepted(step_norm=0.1)
    assert len(aa._df_hist) == 0


def test_nielsen_spectral_scaled_zero_cutoff_for_high_susceptance():
    """验证超高电纳网络在 Jacobi 相对阻尼模式下按 90 分位主体刚度缩细归零阈值，且不被单个高权节点误触发。"""
    from secore.se_math import nielsen_lm_damping_update

    rhs = np.ones(20, dtype=np.float64)
    dx = np.full(20, 1e-3, dtype=np.float64)
    lam = 1.2e-3
    # 1. 普通网络（含 1 个极端高权零注入节点 1e9，占比 5%，主体 90 分位仍为 1e6 <= 5e7）：按 zero_cutoff=1e-3 正常归零
    dg_normal = np.full(20, 1e6, dtype=np.float64)
    dg_normal[0] = 1e9
    dg_normal[-1] = 1e4
    pred_norm = 0.5 * (float(np.dot(rhs, dx)) + lam * float(np.dot(dx * dx, dg_normal)))
    new_norm, rho_norm = nielsen_lm_damping_update(
        lam, rhs, dx, pred_norm, 1.0, half_obj=True, diag_reg=dg_normal, zero_cutoff=1e-3
    )
    assert 0.99 <= rho_norm <= 1.01
    assert new_norm == 0.0

    # 2. 主体超高电纳网络（90 分位 = 5e9 > 5e7）：1e-3*d_90 仍高达 5e6，不在 1e-3 过早一刀归零
    dg_stiff = np.full(20, 5e9, dtype=np.float64)
    pred_stiff = 0.5 * (float(np.dot(rhs, dx)) + lam * float(np.dot(dx * dx, dg_stiff)))
    new_stiff, rho_stiff = nielsen_lm_damping_update(
        lam, rhs, dx, pred_stiff, 1.0, half_obj=True, diag_reg=dg_stiff, zero_cutoff=1e-3
    )
    assert 0.99 <= rho_stiff <= 1.01
    assert 0.0 < new_stiff < lam
    # 当阻尼进一步平滑降至频谱阈值 (5e2/5e9 = 1e-7) 以下时正常归零
    lam_tiny = 2e-7
    pred_tiny = 0.5 * (float(np.dot(rhs, dx)) + lam_tiny * float(np.dot(dx * dx, dg_stiff)))
    new_tiny, _ = nielsen_lm_damping_update(
        lam_tiny, rhs, dx, pred_tiny, 1.0, half_obj=True, diag_reg=dg_stiff, zero_cutoff=1e-3
    )
    assert new_tiny == 0.0


def test_box_pinned_jacobi_scaled_diag_reg_preserves_trust_region_rho():
    """验证 Box-Pinning 触发 Jacobi 列均衡时，缓存求解器正确提供 diag_reg 使信赖域增益比 rho ≈ 1.0 而非错算为 2.0。"""
    from scipy.sparse import csc_matrix
    from secore.se_math import (
        nielsen_lm_damping_update,
        solve_box_pinned_normal_equations,
    )

    # 构造 4 维对角占优、跨度 > 1e8 的 A_csc（触发 Jacobi 列均衡），其中第 0 列固定
    diag_vals = np.array([1.0, 1.0, 1.0e4, 1.0e5], dtype=np.float64)
    A = csc_matrix(np.diag(diag_vals))
    rhs = np.array([-5.0, 2.0, 3.0e6, 4.0e7], dtype=np.float64)
    pinned = np.array([0], dtype=np.intp)
    cache: dict = {}
    lam = 10.0

    dx, ok = solve_box_pinned_normal_equations(A, None, rhs, pinned, damping=lam, solver_cache=cache)
    assert ok
    assert dx[0] == 0.0
    pin_solver = cache.get("solver")
    assert pin_solver is not None
    assert bool(getattr(pin_solver, "_last_factor_scaled", False))
    diag_reg = pin_solver.unregularized_diagonal()
    assert diag_reg is not None and diag_reg.size == rhs.size

    # 对线性二次模型 J = 0.5 ||r||^2，精确实际降幅 = g^T dx - 0.5 * dx^T G dx
    G = (A @ A.T).toarray()
    actual_drop = float(np.dot(rhs, dx) - 0.5 * float(dx @ (G @ dx)))

    # 正确传入 diag_reg 时，rho 必须精确等于 1.0 且阻尼平稳缩减
    new_d_ok, rho_ok = nielsen_lm_damping_update(
        lam, rhs, dx, actual_drop, 1.0, half_obj=True, diag_reg=diag_reg
    )
    assert abs(rho_ok - 1.0) < 1e-6
    assert new_d_ok < lam

    # 对照：若漏传 diag_reg=None（旧 BUG），rho 会飙升至 ~2.0 并错误翻倍阻尼
    new_d_bug, rho_bug = nielsen_lm_damping_update(
        lam, rhs, dx, actual_drop, 1.0, half_obj=True, diag_reg=None
    )
    assert rho_bug > 1.85
    assert new_d_bug >= lam


def test_tr_zero_bounce_adaptive_cutoff_and_fast_floor_release():
    """验证归零反弹后自动缩细有效归零阈值以消除 1e-3 跳崖死循环，并在近完美二次区 5 步释放 bounce_floor。"""
    from secore.se_math import NielsenTrustRegionController

    ctrl = NielsenTrustRegionController()
    rhs = np.ones(8, dtype=np.float64)
    dx = np.full(8, 1e-3, dtype=np.float64)
    dg = np.full(8, 1e4, dtype=np.float64)

    # 1. 先在 1.2e-3 正常归零，再模拟立即撞壁重开阻尼
    lam0 = 1.2e-3
    drop0 = 0.5 * (float(np.dot(rhs, dx)) + lam0 * float(np.dot(dx * dx, dg)))
    nd0, rho0 = ctrl.update(lam0, rhs, dx, drop0, 1.0, half_obj=True, diag_reg=dg, zero_cutoff=1e-3)
    assert abs(rho0 - 1.0) < 1e-6 and nd0 == 0.0
    ctrl.notify_damping_activated(1e-2, current_obj=100.0)

    # 再次降至 1.2e-3 时，不再一刀跳崖归零，而是平滑缩减至 ~4e-4
    nd1, _ = ctrl.update(lam0, rhs, dx, drop0, 1.0, half_obj=True, diag_reg=dg, zero_cutoff=1e-3)
    assert 0.0 < nd1 < lam0

    # 2. 手动设置 bounce_floor，连续 8 步完美二次匹配即应自动释放下界并恢复阻尼缩减
    ctrl.bounce_floor = 2e-3
    ctrl.bounce_ref_obj = 100.0
    ctrl._good_streak = 0
    for _step_i in range(9):
        lam_c = 2e-3
        drop_c = 0.5 * (float(np.dot(rhs, dx)) + lam_c * float(np.dot(dx * dx, dg)))
        nd_c, _ = ctrl.update(
            lam_c,
            rhs,
            dx,
            drop_c,
            1.0,
            current_obj=99.9,
            half_obj=True,
            diag_reg=dg,
            zero_cutoff=1e-3,
            dx_growing=False,
        )
    assert ctrl.bounce_floor == 0.0
    assert nd_c < 2e-3


def test_huber_unhealthy_warmup_preserves_flat_fallback_x0(tmp_path, monkeypatch):
    """验证 Huber 预热返回贴墙崩溃态时，不污染兜底平启动初值 x0 且不阻断后续正常收敛。"""
    import secore.dc_se as dc_se_mod

    dc_dir = tmp_path / "dc_huber_guard"
    dc_dir.mkdir(parents=True, exist_ok=True)
    dc_e, dc_m = _generate_dc_case(12, dc_dir, seed=2031)
    est = DCStateEstimator(dc_e, dc_m, parameters=SE_PARAMS, flat_start=True)

    # 模拟首轮不收敛以触发 Huber 预热，并让预热返回含贴墙电压 0.11 的崩溃态
    orig_est = est.estimate
    seen_x0_vmin = []
    call_no = [0]

    def _wrapped_est(*args, **kwargs):
        call_no[0] += 1
        x0_in = kwargs.get("x0")
        if x0_in is not None and est.n_voltage > 0:
            seen_x0_vmin.append(float(np.min(x0_in[: est.n_voltage])))
        res = orig_est(*args, **kwargs)
        if call_no[0] == 1:
            res.converged = False
        return res

    def _poison_huber(*args, **kwargs):
        x_bad = est.initial_state(flat=True).copy()
        x_bad[0] = float(est.voltage_min) + 0.01  # 模拟贴墙崩溃电压 0.11
        n_m = len(est.active_measurements)
        return x_bad, np.full(n_m, 50.0, dtype=np.float64), np.zeros(n_m, dtype=np.float64)

    monkeypatch.setattr(est, "estimate", _wrapped_est)
    monkeypatch.setattr(dc_se_mod, "run_huber_irls_warmup", _poison_huber)
    res, _rem = est.estimate_with_bad_data_removal(threshold=4.0, max_remove=5)
    # 崩溃态 x_hub 不应传入任何一次 estimate(x0=...)，避免污染健康平启动兜底
    assert all(vmin >= float(est.voltage_min) + 0.10 for vmin in seen_x0_vmin)
    assert float(np.min(res.x[: est.n_voltage])) > 0.5


def test_ac_lm_guard_handoff_and_fluid_mid_damping_escape(tmp_path):
    """验证 AC/HYB 连续 LM 护栏拦截接管及流体中阻尼长尾脱困在边界场景下均稳定收敛。"""
    # 1. AC 极端异构权重 + 脏初值：验证稳定收敛且不会因无阻尼反复被护栏拦截空转 200 步
    ac_dir = tmp_path / "ac_lm_handoff"
    ac_dir.mkdir(parents=True, exist_ok=True)
    ac_e, ac_m = _generate_ac_case(12, ac_dir, seed=2041)
    lines = ac_m.read_text(encoding="utf-8").splitlines()
    edited = []
    idx_k = 0
    for ln in lines:
        if ln.startswith("#"):
            parts = ln.split()
            # 制造 6 个数量级异构权重跨度（第 7 列 parts[6] 为 weight）
            parts[6] = "1e4" if (idx_k % 3 == 0) else "1e-2"
            edited.append(" ".join(parts))
            idx_k += 1
        else:
            edited.append(ln)
    ac_m.write_text("\n".join(edited) + "\n", encoding="utf-8")
    est = ACStateEstimator(ac_e, ac_m, parameters=SE_PARAMS, flat_start=True)
    res, _rem = est.estimate_with_bad_data_removal(threshold=4.0, max_remove=5)
    assert res.converged
    assert res.iterations < 80


def test_woodbury_step_backtrack_no_unbound_normal_operand(tmp_path):
    """验证 BDR 命中 Woodbury 步并连续回溯时，DC/AC/HYB 均不会抛出 normal_operand UnboundLocalError。"""
    dc_dir = tmp_path / "dc_wb_unbound"
    dc_dir.mkdir(parents=True, exist_ok=True)
    dc_e, dc_m = _generate_dc_case(16, dc_dir, seed=2045)
    lines = dc_m.read_text(encoding="utf-8").splitlines()
    edited = []
    injected = 0
    for ln in lines:
        if ln.startswith("#") and " DCNode " in ln and " V " in ln and injected < 3:
            parts = ln.split()
            parts[-1] = f"{float(parts[-1]) * 1.45:.6f}"
            edited.append(" ".join(parts))
            injected += 1
        else:
            edited.append(ln)
    dc_m.write_text("\n".join(edited) + "\n", encoding="utf-8")

    est = DCStateEstimator(dc_e, dc_m, parameters=SE_PARAMS, flat_start=True)
    est.prepare()
    res1 = est.estimate()
    assert res1.converged
    # 显式传入 Woodbury 缓存（移除 1 条量测）构造首步直接走 Woodbury 低秩更新路径，校验无 UnboundLocalError
    w_ov = np.asarray(est._active_measurement_table_ref().weight, dtype=np.float64).copy()
    prev_w = w_ov.copy()
    w_ov[0] = 0.0
    prev_H = est.jacobian_sparse(res1.x, est.active_measurements)
    res2 = est.estimate(
        x0=res1.x,
        _weight_override=w_ov,
        _woodbury_removed_rows=[0],
        _woodbury_prev_weights=prev_w,
        _woodbury_prev_H=prev_H,
    )
    assert res2.converged


def test_trust_region_calm_streak_releases_bounce_floor_and_guard_ladder():
    """验证 3 步周期良态满步（rho 在 0.65/0.95/0.95 循环）连续 20 步可自动释放 bounce_floor 及低阻尼护栏档位。"""
    from secore.se_math import NielsenTrustRegionController

    ctrl = NielsenTrustRegionController()
    rhs = np.array([1.0, -0.5], dtype=np.float64)
    dx = np.array([0.05, -0.02], dtype=np.float64)
    dg = np.array([100.0, 100.0], dtype=np.float64)

    # 1. 手动锁定 bounce_floor，每 3 步插入 1 步 rho=0.65（仍属良态满步，但会清零严苛 _good_streak）
    ctrl.bounce_floor = 0.5
    ctrl.bounce_ref_obj = 100.0
    lam = 0.5
    pred = 0.5 * (float(np.dot(rhs, dx)) + lam * float(np.dot(dx * dx, dg)))
    for k in range(21):
        rho_target = 0.65 if (k % 3 == 0) else 0.95
        nd, _ = ctrl.update(
            lam,
            rhs,
            dx,
            rho_target * pred,
            1.0,
            current_obj=99.9,
            half_obj=True,
            diag_reg=dg,
            zero_cutoff=1e-3,
            dx_growing=False,
        )
    # 连续 20 步良态满步后应打破 0->1->2->0 周期锁死并释放 bounce_floor
    assert ctrl.bounce_floor == 0.0
    assert nd < lam

    # 2. 验证归零撞壁后 lm_guard_damping_ladder 能在 1e-2 之前插入低阻尼平滑过渡档位
    ctrl2 = NielsenTrustRegionController()
    assert ctrl2.lm_guard_damping_ladder() == (1e-2, 1e-1, 1.0, 10.0)
    ctrl2._zero_bounce_count = 1
    ctrl2._last_safe_nonzero = 2e-4
    ladder = ctrl2.lm_guard_damping_ladder()
    assert ladder[0] == pytest.approx(2e-4)
    assert ladder[1] < 1e-2
    assert ladder[-1] == pytest.approx(10.0)


def test_hub_star_dense_column_routes_to_cholmod_in_auto_mode(monkeypatch):
    """验证 auto 线性求解模式下，星型大度超稠密列自动路由至 CHOLMOD 隐式 AAt，而常规稀疏大网保持 PARDISO。"""
    from scipy.sparse import csc_matrix
    import secore.se_math as se_math_mod
    from secore.se_math import CholmodAAtNormalEquationSolver

    if se_math_mod.CHOLMOD_ANALYZE_AAT is None and se_math_mod.CHOLMOD_CHOLESKY_AAT is None:
        pytest.skip("CHOLMOD unavailable")
    if not se_math_mod.is_mkl_pardiso_available():
        pytest.skip("MKL PARDISO unavailable")

    monkeypatch.setenv("SE_LINEAR_SOLVER", "auto")
    n_state = 3200

    # 1. 常规低度稀疏网络（单列非零元 <= 4）：应优先选用多线程 MKL PARDISO
    rows_reg, cols_reg, vals_reg = [], [], []
    col_id = 0
    for i in range(n_state):
        rows_reg.append(i)
        cols_reg.append(col_id)
        vals_reg.append(2.0)
        col_id += 1
    for i in range(n_state - 1):
        rows_reg.extend([i, i + 1])
        cols_reg.extend([col_id, col_id])
        vals_reg.extend([1.0, -1.0])
        col_id += 1
    A_regular = csc_matrix((vals_reg, (rows_reg, cols_reg)), shape=(n_state, col_id), dtype=np.float64)
    solver_reg = CholmodAAtNormalEquationSolver(assume_fixed_pattern=True)
    assert solver_reg._should_use_pardiso(n_state, A_regular.nnz, A_regular) is True

    # 2. 含单列 >= 256 非零元的星型枢纽超稠密团：auto 模式应自动避开显式 CSR 展开、路由至 CHOLMOD
    hub_deg = 320
    rows_hub = list(rows_reg) + list(range(hub_deg))
    cols_hub = list(cols_reg) + [col_id] * hub_deg
    vals_hub = list(vals_reg) + [0.25] * hub_deg
    A_hub = csc_matrix((vals_hub, (rows_hub, cols_hub)), shape=(n_state, col_id + 1), dtype=np.float64)
    solver_hub = CholmodAAtNormalEquationSolver(assume_fixed_pattern=True)
    assert solver_hub._should_use_pardiso(n_state, A_hub.nnz, A_hub) is False
    rhs = np.ones(n_state, dtype=np.float64)
    sol, _ = solver_hub.solve(A_hub, rhs)
    assert solver_hub._active_backend == "cholmod"
    assert np.all(np.isfinite(sol))

    # 3. 极端异构列均衡加阻尼步后，refresh_unregularized_factor 能原位恢复无阻尼精确因子
    A_hetero = A_hub.copy()
    A_hetero.data[0] = 1e5
    solver_hub.solve(A_hetero, rhs, damping=1.0)
    assert solver_hub._last_factor_scaled is True
    assert solver_hub.last_cholmod_factor is None
    assert solver_hub.refresh_unregularized_factor(A_hetero) is True
    assert solver_hub._last_factor_scaled is False
    assert solver_hub.last_cholmod_factor is not None

    # 4. 星型超稠密聚合行不会导致拓扑批选把独立辐射支路坏数据锁死为仅选 1 条
    from secore.se_math import select_independent_bad_data_batch

    H_star = A_hub.T.tocsr()
    cand_rows = [10, 80, 150, 220, 290]
    cand_norms = [15.0, 14.0, 13.0, 12.0, 11.0]
    picked = select_independent_bad_data_batch(H_star, cand_rows, cand_norms, 4.0, max_batch=10, min_hops=3)
    assert len(picked) >= 4


def test_meas_missing_trailing_value_downgrades_to_invalid_and_strict_malformed(tmp_path):
    """验证 .meas 数据行仅缺失最末 value 列时安全降级为无效量测，而严重缺列行仍严格抛错。"""
    from model.meas_array_model import (
        MEAS_STATUS_INVALID,
        MEAS_STATUS_NORMAL,
        build_meas_ppc_from_e_file,
        build_meas_ppc_from_efile_rows,
        meas_ppc_active_mask,
    )

    meas_file = tmp_path / "missing_trailing_val.meas"
    meas_file.write_text(
        "<Measurement>\n"
        "@ idx name dev_type dev_name meas_type weight valid value\n"
        "# 1 m_1 GasNode n1 PRESSURE 100.0 1 10.5\n"
        "# 2 m_2 GasNode n2 PRESSURE 100.0 1\n"
        "# 3 m_3 GasNode n3 PRESSURE 50.0 1e7\n"
        "</Measurement>\n",
        encoding="utf-8",
    )

    for inc_str in (False, True):
        ppc = build_meas_ppc_from_e_file(meas_file, include_strings=inc_str)
        assert list(ppc["idx_array"]) == [1, 2, 3]
        assert list(ppc["valid_array"]) == [True, False, False]
        assert list(ppc["status_array"]) == [MEAS_STATUS_NORMAL, MEAS_STATUS_INVALID, MEAS_STATUS_INVALID]
        assert ppc["value_array"][0] == pytest.approx(10.5)
        assert np.isnan(ppc["value_array"][1]) and np.isnan(ppc["value_array"][2])
        assert list(meas_ppc_active_mask(ppc)) == [True, False, False]

    rows_dict = {
        "Measurement": {
            "header_list": ["idx", "name", "dev_type", "dev_name", "meas_type", "weight", "valid", "value"],
            "rows": [
                ["1", "m_1", "GasNode", "n1", "PRESSURE", "100.0", "1", "10.5"],
                ["2", "m_2", "GasNode", "n2", "PRESSURE", "100.0", "1"],
            ],
        }
    }
    ppc_rows = build_meas_ppc_from_efile_rows(meas_file, rows_dict)
    assert list(ppc_rows["valid_array"]) == [True, False]
    assert np.isnan(ppc_rows["value_array"][1])

    # 缺失前序必需列（仅 6 列）的严重残缺行仍必须抛出 RuntimeError
    bad_file = tmp_path / "severely_malformed.meas"
    bad_file.write_text(
        "<Measurement>\n"
        "@ idx name dev_type dev_name meas_type weight valid value\n"
        "# 1 m_1 GasNode n1 PRESSURE 100.0\n"
        "</Measurement>\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="Malformed Measurement row"):
        build_meas_ppc_from_e_file(bad_file, include_strings=False)
    with pytest.raises(RuntimeError, match="Malformed Measurement row"):
        build_meas_ppc_from_e_file(bad_file, include_strings=True)


def test_dc_line_search_rejection_activates_trust_region_no_even_odd_loop(tmp_path):
    """验证线搜索完全拒绝 (step_scale=0) 时信赖域控制器正确记录 bounce_floor，且 DC 求解器不陷入无阻尼奇偶步死循环。"""
    from secore.se_math import NielsenTrustRegionController

    ctrl = NielsenTrustRegionController()
    rhs = np.array([2.0, -1.0], dtype=np.float64)
    dx = np.array([0.2, -0.1], dtype=np.float64)
    # 模拟阻尼从 0.8 缩减到 0.27 后下一步线搜索完全拒绝 (step_scale=0.0)，连续 2 次缩减碰壁必须锁定 bounce_floor
    ctrl.notify_damping_activated(0.8, 50.0)
    pred1 = 0.5 * (float(np.dot(rhs, dx)) + 0.8 * float(np.dot(dx, dx)))
    d_reduced, _ = ctrl.update(0.8, rhs, dx, pred1, 1.0, current_obj=45.0, half_obj=True)
    assert d_reduced < 0.8
    d_up1, _ = ctrl.update(d_reduced, rhs, dx, 0.0, 0.0, current_obj=45.0, half_obj=True)
    assert d_up1 > d_reduced
    assert ctrl.bounce_count == 1

    pred2 = 0.5 * (float(np.dot(rhs, dx)) + d_up1 * float(np.dot(dx, dx)))
    d_reduced2, _ = ctrl.update(d_up1, rhs, dx, pred2, 1.0, current_obj=44.0, half_obj=True)
    assert d_reduced2 < d_up1
    d_up2, _ = ctrl.update(d_reduced2, rhs, dx, 0.0, 0.0, current_obj=44.0, half_obj=True)
    assert ctrl.bounce_count >= 2
    assert ctrl.bounce_floor >= 1.25 * d_reduced2
    assert d_up2 >= ctrl.bounce_floor


def test_converter_current_curvature_columns_exact_hessian_and_aat_shape_guard():
    """验证换流器 I_AC 负残差二阶曲率列与精确二阶海森完全一致，且 assume_fixed_pattern 下追加曲率列不抛异常。"""
    from scipy.sparse import csc_matrix, hstack
    from secore.se_math import (
        CholmodAAtNormalEquationSolver,
        build_converter_current_curvature_columns,
    )

    p_val = -0.10136
    q_val = -0.00116
    v_val = 1.0004
    s_val = float(np.hypot(p_val, q_val))
    z_i = 0.01407
    i_est = s_val / v_val
    res = np.array([z_i - i_est], dtype=np.float64)
    w = np.array([100.0], dtype=np.float64)

    V_curv, has_curv = build_converter_current_curvature_columns(
        4,
        np.array([0], dtype=np.int64),
        np.array([1], dtype=np.int32),
        np.array([3], dtype=np.int32),
        np.array([v_val], dtype=np.float64),
        np.array([p_val], dtype=np.float64),
        np.array([q_val], dtype=np.float64),
        res,
        w,
    )
    assert has_curv and V_curv is not None
    H2_mat = (V_curv @ V_curv.T).toarray()
    # 精确解析二阶导：-w * r * d^2(hypot(P,Q)/V)/d(P,Q)^2
    scale = float(w[0] * (-res[0])) / (v_val * (s_val ** 3))
    expected_sub = scale * np.array(
        [[q_val * q_val, -p_val * q_val], [-p_val * q_val, p_val * p_val]],
        dtype=np.float64,
    )
    assert np.allclose(H2_mat[np.ix_([1, 3], [1, 3])], expected_sub, rtol=1e-12, atol=1e-12)
    assert H2_mat[3, 3] > 80.0  # Q 过零处恢复百量级正交曲率

    # 正残差时不应注入非正定曲率
    _, has_pos = build_converter_current_curvature_columns(
        4,
        np.array([0], dtype=np.int64),
        np.array([1], dtype=np.int32),
        np.array([3], dtype=np.int32),
        np.array([v_val], dtype=np.float64),
        np.array([p_val], dtype=np.float64),
        np.array([q_val], dtype=np.float64),
        np.array([0.05], dtype=np.float64),
        w,
    )
    assert has_pos is False

    # 验证 assume_fixed_pattern=True 的求解器在动态追加曲率列改变列数时不崩溃且求解精确
    A_base = csc_matrix(np.eye(4, dtype=np.float64) * 2.0)
    rhs = np.array([1.0, 2.0, -1.0, 0.5], dtype=np.float64)
    solver = CholmodAAtNormalEquationSolver(assume_fixed_pattern=True)
    x1, _ = solver.solve(A_base, rhs)
    assert np.allclose(x1, rhs / 4.0)
    A_aug = hstack([A_base, V_curv], format="csc")
    x2, _ = solver.solve(A_aug, rhs)
    G_aug = (A_aug @ A_aug.T).toarray()
    assert np.allclose(G_aug @ x2, rhs, rtol=1e-10, atol=1e-10)


def test_zero_injection_tight_conservation_across_ac_dc_hybrid_and_fluid(tmp_path):
    """验证 AC、DC、Hybrid（含 DCAC 单侧盲区有功损耗守恒）与 Fluid 在带噪盲区下纯零注入节点残差均严格 < 1e-4 p.u.。"""
    from lfcore.gas_lf import GasPowerFlowCalc
    from model.gas_model import load_gas_network_from_e_file
    from secore.gas_se import GasStateEstimator

    rng = np.random.default_rng(20261127)

    # 1. AC 纯零注入联络母线紧守恒（带高斯噪声 + 部分支路盲区）
    ac_dir = tmp_path / "zi_ac"
    ac_dir.mkdir()
    ac_e, ac_tpl = _generate_ac_case(12, ac_dir, seed=811)
    ppc_ac = build_ac_ppc_from_e_file(ac_e)
    lf_ac = ACPowerFlowCalc(ppc_ac, parameters=LF_PARAMS, keep_node_objects=False, verbose=False)
    lf_ac.prepare()
    assert lf_ac.run(result_mode="array") == 0
    bus_ac, br_ac = lf_ac.result["bus"], lf_ac.result["branch"]
    p_base = float(lf_ac.ppc["base"]["p_base"])
    ac_mlines = ["<Measurement>", "@ idx name dev_type dev_name meas_type weight valid value"]
    mid = 0
    for i in range(12):
        mid += 1
        v_noisy = float(bus_ac[i, 2] * bus_ac[i, 1]) + float(rng.normal(0.0, 0.08))
        ac_mlines.append(f"# {mid} m_{mid} ACNode bus_{i + 1} V 100.0 1 {v_noisy:.6f}")
    for i in range(br_ac.shape[0]):
        if i % 4 == 3:
            continue  # 25% 支路置盲
        for mtype, col in (("P_FROM", 7), ("Q_FROM", 8), ("P_TO", 10), ("Q_TO", 11)):
            mid += 1
            pq_noisy = float(br_ac[i, col] * p_base) + float(rng.normal(0.0, 0.25))
            ac_mlines.append(f"# {mid} m_{mid} ACBranch br_{i + 1} {mtype} 25.0 1 {pq_noisy:.6f}")
    ac_mlines.append("</Measurement>")
    ac_tpl.write_text("\n".join(ac_mlines) + "\n", encoding="utf-8")

    est_ac = ACStateEstimator(ac_e, ac_tpl, parameters=SE_PARAMS, flat_start=True)
    est_ac.prepare()
    assert est_ac.observability_analysis().observable
    res_ac = est_ac.estimate()
    assert res_ac.converged
    th_ac, v_ac = est_ac._unpack_state(res_ac.x)
    vc_ac = est_ac._complex_voltage(th_ac, v_ac)
    p_bal_ac, q_bal_ac = est_ac._power_balance_totals(res_ac.x, vc_ac, est_ac._switch_current_from_state(res_ac.x))
    # bus_3, bus_6, bus_9, bus_12 (pos 2, 5, 8, 11) 为无源无荷纯零注入母线
    zi_pos_ac = [2, 5, 8, 11]
    assert float(np.max(np.abs(p_bal_ac[zi_pos_ac]))) < 1e-4
    assert float(np.max(np.abs(q_bal_ac[zi_pos_ac]))) < 1e-4

    # 2. DC 纯零注入母线紧守恒（带高斯噪声 + 部分支路盲区）
    dc_dir = tmp_path / "zi_dc"
    dc_dir.mkdir()
    dc_e, dc_tpl = _generate_dc_case(12, dc_dir, seed=812)
    ppc_dc = build_dc_ppc_from_e_file(dc_e)
    lf_dc = DCPowerFlowCalc(ppc_dc, parameters=LF_PARAMS, keep_node_objects=False, verbose=False)
    lf_dc.prepare()
    assert lf_dc.run(result_mode="array") == 0
    bus_dc, br_dc = lf_dc.result["bus"], lf_dc.result["branch"]
    dc_mlines = ["<Measurement>", "@ idx name dev_type dev_name meas_type weight valid value"]
    mid = 0
    for i in range(12):
        mid += 1
        v_noisy = float(bus_dc[i, 2] * bus_dc[i, 1]) + float(rng.normal(0.0, 0.08))
        dc_mlines.append(f"# {mid} m_{mid} DCNode dcbus_{i + 1} V 100.0 1 {v_noisy:.6f}")
    for i in range(br_dc.shape[0]):
        if i % 4 == 2:
            continue
        for mtype, col in (("P_FROM", 5), ("P_TO", 6)):
            mid += 1
            p_noisy = float(br_dc[i, col] * p_base) + float(rng.normal(0.0, 0.25))
            dc_mlines.append(f"# {mid} m_{mid} DCBranch dcbr_{i + 1} {mtype} 25.0 1 {p_noisy:.6f}")
    dc_mlines.append("</Measurement>")
    dc_tpl.write_text("\n".join(dc_mlines) + "\n", encoding="utf-8")

    est_dc = DCStateEstimator(dc_e, dc_tpl, parameters=SE_PARAMS, flat_start=True)
    est_dc.prepare()
    assert est_dc.observability_analysis().observable
    res_dc = est_dc.estimate()
    assert res_dc.converged
    v_dc, _, _, _ = est_dc._unpack_state(res_dc.x)
    i_bal_dc = est_dc._dc_kcl_g_csr.dot(v_dc)
    zi_pos_dc = [2, 5, 8, 11]
    assert float(np.max(np.abs(v_dc[zi_pos_dc] * i_bal_dc[zi_pos_dc]))) < 1e-4

    # 3. Hybrid 交直流零注入紧守恒 + DCACConverter 直流功率盲区有功损耗守恒紧约束
    hyb_dir = tmp_path / "zi_hyb"
    hyb_dir.mkdir()
    hyb_e, hyb_m = _generate_hybrid_case(12, 12, hyb_dir)
    hcalc = HybridPowerFlowCalc.from_file_fast(hyb_e, parameters=LF_PARAMS, verbose=False)
    hcalc.prepare()
    assert hcalc.run(result_mode="array") == 0
    ac_r, dc_r = hcalc.ac_calc.result, hcalc.dc_calc.result
    conv_true = hcalc.network.dcac_converters[0]
    p_dc_true = float(conv_true.dc_p)
    p_ac_true = float(conv_true.ac_p)
    q_ac_true = float(conv_true.ac_q)

    h_mlines = ["<Measurement>", "@ idx name dev_type dev_name meas_type weight valid value"]
    mid = 0
    for i in range(12):
        mid += 1
        h_mlines.append(f"# {mid} m_{mid} ACNode bus_{i + 1} V 100.0 1 {float(ac_r['bus'][i, 2] * ac_r['bus'][i, 1]) + float(rng.normal(0.0, 0.05)):.6f}")
    for i in range(ac_r["branch"].shape[0]):
        for mtype, col in (("P_FROM", 7), ("Q_FROM", 8), ("P_TO", 10), ("Q_TO", 11)):
            mid += 1
            h_mlines.append(f"# {mid} m_{mid} ACBranch br_{i + 1} {mtype} 25.0 1 {float(ac_r['branch'][i, col] * p_base) + float(rng.normal(0.0, 0.15)):.6f}")
    for i in range(12):
        mid += 1
        h_mlines.append(f"# {mid} m_{mid} DCNode dcbus_{i + 1} V 100.0 1 {float(dc_r['bus'][i, 2] * dc_r['bus'][i, 1]) + float(rng.normal(0.0, 0.05)):.6f}")
    for i in range(dc_r["branch"].shape[0]):
        # 将与耦合母线 dcbus_3 相连的部分支路置盲，考验 DCAC P_LOSS_BALANCE 跨侧紧约束恢复能力
        if int(round(dc_r["branch"][i, 1])) == 3 or int(round(dc_r["branch"][i, 2])) == 3:
            continue
        for mtype, col in (("P_FROM", 5), ("P_TO", 6)):
            mid += 1
            h_mlines.append(f"# {mid} m_{mid} DCBranch dcbr_{i + 1} {mtype} 25.0 1 {float(dc_r['branch'][i, col] * p_base) + float(rng.normal(0.0, 0.15)):.6f}")
    # 故意不提供 DCACConverter 的 P_DC / I_DC 测点（直流侧完全盲区），仅提供交流侧 P_AC / Q_AC
    mid += 1
    h_mlines.append(f"# {mid} m_{mid} DCACConverter dcac_1 P_AC 100.0 1 {p_ac_true * p_base:.6f}")
    mid += 1
    h_mlines.append(f"# {mid} m_{mid} DCACConverter dcac_1 Q_AC 100.0 1 {q_ac_true * p_base:.6f}")
    h_mlines.append("</Measurement>")
    hyb_m.write_text("\n".join(h_mlines) + "\n", encoding="utf-8")

    est_hyb = HybridStateEstimator(hyb_e, hyb_m, parameters=SE_PARAMS, flat_start=True)
    est_hyb.prepare()
    assert est_hyb.observability_analysis().observable
    res_hyb = est_hyb.estimate()
    assert res_hyb.converged
    ac_x_h, dc_x_h, hyb_x_h = est_hyb._split_state(res_hyb.x)
    # 校验 DCAC 有功损耗守恒残差与跨侧 P_DC 恢复精度
    p_dc_est, p_ac_est, q_ac_est = float(hyb_x_h[0]), float(hyb_x_h[1]), float(hyb_x_h[2])
    vd_est = float(dc_x_h[2])
    _, va_vec = est_hyb._ac_sub_estimator._unpack_state(ac_x_h)
    va_est = float(va_vec[2])
    loss_res = abs(
        (p_dc_est + p_ac_est)
        - 0.005 * (p_dc_est / vd_est) ** 2
        - 0.005 * (p_ac_est**2 + q_ac_est**2) / (va_est**2)
    )
    assert loss_res < 1e-6
    assert abs(p_dc_est - p_dc_true) < 1e-3
    # 校验 AC/DC 纯零注入母线 (pos 5, 8, 11；pos 2 为换流器耦合母线已自动豁免)
    th_h, v_h = est_hyb._ac_sub_estimator._unpack_state(ac_x_h)
    vc_h = est_hyb._ac_sub_estimator._complex_voltage(th_h, v_h)
    pb_h, qb_h = est_hyb._ac_sub_estimator._power_balance_totals(ac_x_h, vc_h, est_hyb._ac_sub_estimator._switch_current_from_state(ac_x_h))
    assert float(np.max(np.abs(pb_h[[5, 8, 11]]))) < 1e-4
    assert float(np.max(np.abs(qb_h[[5, 8, 11]]))) < 1e-4
    v_dc_h, _, _, _ = est_hyb._dc_sub_estimator._unpack_state(dc_x_h)
    ib_dc_h = est_hyb._dc_sub_estimator._dc_kcl_g_csr.dot(v_dc_h)
    assert float(np.max(np.abs(v_dc_h[[5, 8, 11]] * ib_dc_h[[5, 8, 11]]))) < 1e-4

    # 4. Fluid (Gas) 纯汇流节点质量流量紧守恒（带量测噪声）
    gas_e = tmp_path / "gas_zi.e"
    gas_e.write_text(
        "\n".join(
            [
                "<GasMedium>",
                "@ density compressibility molar_mass temperature flow_factor",
                "# 0.8 1.0 0.018 288.15 1.0",
                "</GasMedium>",
                "<GasNode>",
                "@ idx name pressure run_stat",
                "# 1 gn_1 60.0 1",
                "# 2 gn_2 58.0 1",
                "# 3 gn_3 55.0 1",
                "# 4 gn_4 54.0 1",
                "</GasNode>",
                "<GasSource>",
                "@ idx name node control_type pressure_set flow_set alpha flow_min flow_max run_stat",
                "# 1 gs_1 1 PRESSURE 60.0 0.0 1.0 0.0 200.0 1",
                "</GasSource>",
                "<GasLoad>",
                "@ idx name node flow_set run_stat",
                "# 1 gl_3 3 4.0 1",
                "# 2 gl_4 4 6.0 1",
                "</GasLoad>",
                "<GasPipe>",
                "@ idx name i_node j_node conductance run_stat",
                "# 1 gp_1 1 2 1.2 1",
                "# 2 gp_2 2 3 0.8 1",
                "# 3 gp_3 2 4 1.0 1",
                "</GasPipe>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    net_gas_lf = load_gas_network_from_e_file(gas_e)
    lf_gas = GasPowerFlowCalc(net_gas_lf, parameters=LF_PARAMS)
    lf_gas.prepare()
    assert lf_gas.run() == 0
    # 用精确潮流解构造带噪量测（gn_2 为无源无荷纯汇流节点）
    p_true_g = [float(nd.pressure) for nd in net_gas_lf.nodes]
    gas_m = tmp_path / "gas_zi.meas"
    g_rows = [
        "<Measurement>",
        "@ idx name dev_type dev_name meas_type weight valid value",
        f"# 1 gm1 GasNode gn_1 PRESSURE 100.0 1 {p_true_g[0] + 0.05:.6f}",
        f"# 2 gm2 GasNode gn_2 PRESSURE 100.0 1 {p_true_g[1] - 0.08:.6f}",
        f"# 3 gm3 GasNode gn_3 PRESSURE 100.0 1 {p_true_g[2] + 0.06:.6f}",
        f"# 4 gm4 GasNode gn_4 PRESSURE 100.0 1 {p_true_g[3] - 0.04:.6f}",
        "# 5 gm5 GasPipe gp_1 FLOW_FROM 25.0 1 10.25",
        "# 6 gm6 GasPipe gp_2 FLOW_TO 25.0 1 -4.15",
        "</Measurement>",
    ]
    gas_m.write_text("\n".join(g_rows) + "\n", encoding="utf-8")
    est_gas = GasStateEstimator(load_gas_network_from_e_file(gas_e), str(gas_m), parameters=SE_PARAMS, flat_start=True)
    assert est_gas.run() == 0
    assert est_gas.result is not None and est_gas.result.converged
    _, flow_g, _ = est_gas._flow_state_arrays(est_gas.result.x, need_derivative=False)
    zi_imb_gas = abs(float((est_gas.network.incidence @ flow_g)[1]))
    assert zi_imb_gas / max(float(np.max(np.abs(flow_g))), 1.0) < 1e-4


def test_steam_prv_blind_regulated_flow_anti_runaway_and_no_false_bdr(tmp_path):
    """复现减压阀 SteamPressureReducer 流量盲区场景 (#2913 机理)：验证受控流量不逃逸、零误删健康量测且快速收敛。"""
    from lfcore.steam_lf import SteamPowerFlowCalc
    from model.steam_model import load_steam_network_from_e_file
    from secore.steam_se import SteamStateEstimator

    e_file = tmp_path / "steam_prv_blind.e"
    e_file.write_text(
        "\n".join(
            [
                "<SteamMedium>",
                "@ gas_constant enthalpy_ref specific_heat_p ambient_temperature",
                "# 461.5 2500.0 2.1 20.0",
                "</SteamMedium>",
                "<SteamNode>",
                "@ idx name pressure enthalpy run_stat",
                "# 1 sn_1 12.0 2950.0 1",
                "# 2 sn_2 6.0 2945.0 1",
                "# 3 sn_3 5.6 2935.0 1",
                "# 4 sn_4 5.5 2930.0 1",
                "</SteamNode>",
                "<SteamSource>",
                "@ idx name node control_type pressure_set flow_set enthalpy_set alpha flow_min flow_max run_stat",
                "# 1 ss_1 1 PRESSURE 12.0 0.0 2950.0 1.0 0.0 500.0 1",
                "</SteamSource>",
                "<SteamLoad>",
                "@ idx name node flow_set condensate_enthalpy run_stat",
                "# 1 sl_3 3 2.0 419.0 1",
                "# 2 sl_4 4 3.0 419.0 1",
                "</SteamLoad>",
                "<SteamPressureReducer>",
                "@ idx name i_node j_node control_type ratio flow_set heat_loss run_stat",
                "# 1 sprv_1 1 2 RATIO 0.5 0.0 0.0001 1",
                "</SteamPressureReducer>",
                "<SteamPipe>",
                "@ idx name i_node j_node conductance heat_loss run_stat",
                "# 1 sp_1 2 3 1.5 0.00002 1",
                "# 2 sp_2 2 4 2.0 0.00002 1",
                "</SteamPipe>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    net_lf = load_steam_network_from_e_file(e_file)
    lf = SteamPowerFlowCalc(net_lf, parameters=LF_PARAMS)
    lf.prepare()
    assert lf.run() == 0
    net_lf.node_pressure[:] = lf.pressure
    net_lf.node_enthalpy[:] = lf.enthalpy

    # 用潮流真解生成量测：故意将 sprv_1 流量完全置盲，并在 sp_1 FLOW_FROM 注入 1 条大幅坏数据
    tpl_m = tmp_path / "steam_prv_tpl.meas"
    tpl_rows = [
        "<Measurement>",
        "@ idx name dev_type dev_name meas_type weight valid value",
        "# 1 m1 SteamNode sn_1 PRESSURE 200.0 1 12.0",
        "# 2 m2 SteamNode sn_2 PRESSURE 200.0 1 6.0",
        "# 3 m3 SteamNode sn_3 PRESSURE 200.0 1 5.6",
        "# 4 m4 SteamNode sn_4 PRESSURE 200.0 1 5.5",
        "# 5 m5 SteamNode sn_1 ENTHALPY 10.0 1 2950.0",
        "# 6 m6 SteamNode sn_2 ENTHALPY 10.0 1 2945.0",
        "# 7 m7 SteamNode sn_3 ENTHALPY 10.0 1 2935.0",
        "# 8 m8 SteamNode sn_4 ENTHALPY 10.0 1 2930.0",
        "# 9 m9 SteamPressureReducer sprv_1 PRESSURE_TO 200.0 1 6.0",
        "# 10 m10 SteamPressureReducer sprv_1 H_TO 10.0 1 2945.0",
        "# 11 m11 SteamPipe sp_1 FLOW_FROM 100.0 1 2.0",
        "# 12 m12 SteamPipe sp_1 FLOW_TO 100.0 1 -2.0",
        "# 13 m13 SteamPipe sp_2 FLOW_FROM 100.0 1 3.0",
        "# 14 m14 SteamPipe sp_2 FLOW_TO 100.0 1 -3.0",
        "</Measurement>",
    ]
    tpl_m.write_text("\n".join(tpl_rows) + "\n", encoding="utf-8")

    ref_est = SteamStateEstimator(net_lf, str(tpl_m), parameters=SE_PARAMS, flat_start=False)
    ref_est.prepare()
    x_true = ref_est.initial_state(flat_start=False)
    reg_col_idx = int(ref_est.regulated_state_by_edge[ref_est.network.regulated_edge_pos[0]])
    true_reg_flow = float(lf.edge_flow[ref_est.network.regulated_edge_pos[0]])
    x_true[reg_col_idx] = true_reg_flow
    z_true = ref_est.evaluate(x_true, ref_est.active_measurements)

    m_file = tmp_path / "steam_prv_blind.meas"
    m_rows = ["<Measurement>", "@ idx name dev_type dev_name meas_type weight valid value"]
    for pos, m_obj in enumerate(ref_est.active_measurements):
        val = float(z_true[pos])
        if m_obj.name == "m11":
            val += 35.0  # 强坏数据
        m_rows.append(
            f"# {int(m_obj.idx)} {m_obj.name} {m_obj.device_type} {m_obj.device_name} "
            f"{m_obj.meas_type} {float(m_obj.weight):.1f} 1 {val:.6f}"
        )
    m_rows.append("</Measurement>")
    m_file.write_text("\n".join(m_rows) + "\n", encoding="utf-8")

    est = SteamStateEstimator(
        net_lf,
        str(m_file),
        parameters=SE_PARAMS.with_overrides(max_iter=80, max_remove=None),
        flat_start=True,
    )
    assert est.run(remove_bad_data=True) == 0
    assert est.result is not None and est.result.converged
    assert est.result.iterations <= 35
    assert [str(it.measurement.name) for it in est.bad_data] == ["m11"]
    _, flow_e, _ = est._flow_state_arrays(est.result.x, need_derivative=False)
    est_reg_col = int(est.regulated_state_by_edge[est.network.regulated_edge_pos[0]])
    assert float(est.result.x[est_reg_col]) == pytest.approx(true_reg_flow, abs=0.2)
    # 纯汇流节点 sn_2 (pos 1) 守恒残差 < 1e-3
    assert abs(float((est.network.incidence @ flow_e)[1])) < 1e-3


def test_multi_energy_state_bounds_fixed_scale_and_bad_data_removal(tmp_path):
    """验证多能联合状态估计 (ME) 的流体状态盒边界防无界逃逸、固定尺度防伪收敛及 run(remove_bad_data=True) 跨能域剔除。"""
    from lfcore.gas_lf import GasPowerFlowCalc
    from model.gas_model import load_gas_network_from_e_file

    me_e = tmp_path / "me_bounds_zi.e"
    me_e.write_text(
        "\n".join(
            [
                "<Model>",
                "@ p_base u_unit p_unit i_unit",
                "# 100.0 kV MW kA",
                "</Model>",
                "<ACNode>",
                "@ idx name vbase voltage angle isl run_stat",
                "# 1 ac_1 110.0 110.0 0.0 1 1",
                "# 2 ac_2 110.0 110.0 0.0 1 1",
                "# 3 ac_3 110.0 110.0 0.0 1 1",
                "</ACNode>",
                "<ACBranch>",
                "@ idx name i_node j_node r x b run_stat",
                "# 1 br_1_2 1 2 0.01 0.04 0.002 1",
                "# 2 br_2_3 2 3 0.01 0.04 0.002 1",
                "</ACBranch>",
                "<ACGenerator>",
                "@ idx name node control_type p_set q_set v_set alpha run_stat",
                "# 1 g1 1 SLACK 0.0 0.0 110.0 1.0 1",
                "</ACGenerator>",
                "<ACLoad>",
                "@ idx name node pbase pv0 pv1 pv2 qbase qv0 qv1 qv2 run_stat",
                "# 1 ld3 3 0.25 1.0 0.0 0.0 0.06 1.0 0.0 0.0 1",
                "</ACLoad>",
                "<GasMedium>",
                "@ density compressibility molar_mass temperature flow_factor",
                "# 0.8 1.0 0.018 288.15 1.0",
                "</GasMedium>",
                "<GasNode>",
                "@ idx name pressure run_stat",
                "# 1 gn_1 50.0 1",
                "# 2 gn_2 48.0 1",
                "# 3 gn_3 45.0 1",
                "</GasNode>",
                "<GasSource>",
                "@ idx name node control_type pressure_set flow_set alpha flow_min flow_max run_stat",
                "# 1 gs_1 1 PRESSURE 50.0 0.0 1.0 0.0 100.0 1",
                "</GasSource>",
                "<GasLoad>",
                "@ idx name node flow_set run_stat",
                "# 1 gl_3 3 5.0 1",
                "</GasLoad>",
                "<GasPipe>",
                "@ idx name i_node j_node conductance run_stat",
                "# 1 gp_1_2 1 2 1.2 1",
                "# 2 gp_2_3 2 3 1.2 1",
                "</GasPipe>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    ppc_ac = build_ac_ppc_from_e_file(me_e)
    lf_ac = ACPowerFlowCalc(ppc_ac, parameters=LF_PARAMS, keep_node_objects=False, verbose=False)
    lf_ac.prepare()
    assert lf_ac.run(result_mode="array") == 0
    net_g = load_gas_network_from_e_file(me_e)
    lf_g = GasPowerFlowCalc(net_g, parameters=LF_PARAMS)
    lf_g.prepare()
    assert lf_g.run() == 0

    bus_ac, br_ac = lf_ac.result["bus"], lf_ac.result["branch"]
    p_g = [float(nd.pressure) for nd in net_g.nodes]
    me_m = tmp_path / "me_bounds_zi.meas"
    me_m.write_text(
        "\n".join(
            [
                "<Measurement>",
                "@ idx name dev_type dev_name meas_type weight valid value",
                f"# 1 m1 ACNode ac_1 V 100.0 1 {bus_ac[0, 2] * bus_ac[0, 1]:.6f}",
                f"# 2 m2 ACNode ac_2 V 100.0 1 {bus_ac[1, 2] * bus_ac[1, 1]:.6f}",
                f"# 3 m3 ACNode ac_3 V 100.0 1 {bus_ac[2, 2] * bus_ac[2, 1]:.6f}",
                f"# 4 m4 ACBranch br_1_2 P_FROM 100.0 1 {br_ac[0, 7] * 100.0:.6f}",
                f"# 5 m5 ACBranch br_1_2 Q_FROM 100.0 1 {br_ac[0, 8] * 100.0:.6f}",
                f"# 6 m6 ACBranch br_2_3 P_FROM 100.0 1 {br_ac[1, 7] * 100.0 + 350.0:.6f}",  # 电侧极端强粗差 (|r_N| > 25)
                f"# 7 m7 ACBranch br_2_3 P_TO 100.0 1 {br_ac[1, 10] * 100.0:.6f}",
                f"# 8 m8 ACBranch br_2_3 Q_FROM 100.0 1 {br_ac[1, 8] * 100.0:.6f}",
                f"# 9 m9 ACBranch br_2_3 Q_TO 100.0 1 {br_ac[1, 11] * 100.0:.6f}",
                f"# 10 m10 GasNode gn_1 PRESSURE 200.0 1 {p_g[0]:.6f}",
                f"# 11 m11 GasNode gn_2 PRESSURE 200.0 1 {p_g[1]:.6f}",
                f"# 12 m12 GasNode gn_3 PRESSURE 200.0 1 {p_g[2] + 30.0:.6f}",  # 气侧强坏数据
                f"# 13 m13 GasNode gn_3 PRESSURE 200.0 1 {p_g[2]:.6f}",
                "# 14 m14 GasPipe gp_1_2 FLOW_FROM 100.0 1 5.0",
                "# 15 m15 GasPipe gp_2_3 FLOW_TO 100.0 1 -5.0",
                "</Measurement>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    me_est = HybridStateEstimator(me_e, me_m, parameters=SE_PARAMS.with_overrides(max_remove=5), flat_start=True)
    me_est.prepare()
    # 1. 验证流体状态防逃逸盒边界裁剪（根治 1e114 伪收敛）
    gas_sl = me_est.fluid_state_slices["gas"]
    gas_sub = me_est.fluid_estimators["gas"]
    x_wild = me_est._multi_energy_initial_state()
    x_wild[gas_sl.start] = -999.0
    x_wild[gas_sl.stop - 1] = 1.0e40
    x_clipped = me_est._apply_multi_energy_state_bounds(x_wild)
    assert float(np.min(x_clipped[gas_sl][: gas_sub.n_potential])) > 0.0
    assert float(np.max(np.abs(x_clipped[gas_sl]))) < 1.0e12

    # 2. 验证 run(remove_bad_data=True) 跨能域坏数据剔除与电/气零注入紧守恒 (ac_2 与 gn_2 均为纯零注入节点)
    res_out = me_est.run(remove_bad_data=True)
    assert res_out is not None
    assert me_est.multi_energy_estimate_result is not None and me_est.multi_energy_estimate_result.converged
    rem_names = {str(it.measurement.name) for it in me_est.removed_bad_data}
    assert {"m6", "m12"}.issubset(rem_names)

    ac_sub = me_est._ac_sub_estimator
    ac_x = me_est.multi_energy_estimate_result.x[: ac_sub.n_state]
    th_m, v_m = ac_sub._unpack_state(ac_x)
    pb_m, qb_m = ac_sub._power_balance_totals(ac_x, ac_sub._complex_voltage(th_m, v_m), ac_sub._switch_current_from_state(ac_x))
    assert abs(float(pb_m[1])) < 1e-4 and abs(float(qb_m[1])) < 1e-4

    gas_sub = me_est.fluid_estimators["gas"]
    _, flow_m, _ = gas_sub._flow_state_arrays(me_est.multi_energy_estimate_result.x[gas_sl], need_derivative=False)
    assert abs(float((gas_sub.network.incidence @ flow_m)[1])) < 1e-4


def test_auto_extreme_bad_data_caps_vs_explicit_max_remove(tmp_path):
    """验证全自动模式下高显著性极端粗差弹性配额生效，且显式 max_remove 严格受控不突破。"""
    # 1. 接口契约断言：200 测点常规纯比例上限为 (2, 1)，全自动极端粗差弹性上限为 (7, 1)；显式指定时完全不扩增
    assert algorithm_parameters.resolve_bad_data_limits(200) == (2, 1)
    assert algorithm_parameters.resolve_auto_extreme_bad_data_caps(200) == (7, 1)
    assert algorithm_parameters.resolve_auto_extreme_bad_data_caps(2000) == (70, 14)
    assert algorithm_parameters.resolve_auto_extreme_bad_data_caps(2000, max_remove=4, max_remove_per_round=2) == (4, 2)
    assert algorithm_parameters.resolve_auto_extreme_bad_data_caps(2000, param_max_remove=5) == (5, 5)

    # 2. 端到端验证：25 节点 AC 网络（~185 真实测点，常规自动上限仅 1 条）注入 4 条 |r_N| > 30 的极端强粗差
    ac_dir = tmp_path / "ext_caps_ac"
    ac_dir.mkdir()
    ac_e, ac_m = _generate_ac_case(25, ac_dir, seed=909)
    ppc_ac = build_ac_ppc_from_e_file(ac_e)
    lf_ac = ACPowerFlowCalc(ppc_ac, parameters=LF_PARAMS, keep_node_objects=False, verbose=False)
    lf_ac.prepare()
    assert lf_ac.run(result_mode="array") == 0
    bus_ac, br_ac = lf_ac.result["bus"], lf_ac.result["branch"]
    p_base = float(lf_ac.ppc["base"]["p_base"])

    mlines = ["<Measurement>", "@ idx name dev_type dev_name meas_type weight valid value"]
    mid = 0
    for i in range(25):
        mid += 1
        mlines.append(f"# {mid} m_{mid} ACNode bus_{i + 1} V 100.0 1 {bus_ac[i, 2] * bus_ac[i, 1]:.6f}")
    bad_br_indices = {0, 7, 15, 23}
    for i in range(br_ac.shape[0]):
        for mtype, col in (("P_FROM", 7), ("Q_FROM", 8), ("P_TO", 10), ("Q_TO", 11)):
            mid += 1
            val = float(br_ac[i, col] * p_base)
            if i in bad_br_indices and mtype == "P_FROM":
                val += 500.0  # 5.0 p.u. * sqrt(25) = 25 > 15，构成高显著性极端强粗差
            mlines.append(f"# {mid} m_{mid} ACBranch br_{i + 1} {mtype} 25.0 1 {val:.6f}")
    mlines.append("</Measurement>")
    ac_m.write_text("\n".join(mlines) + "\n", encoding="utf-8")

    # 2a. 全自动模式 (max_remove=None)：突破常规 1 条配额，将 4 条极端强粗差全部剔除干净
    auto_params = SE_PARAMS.with_overrides(max_remove=None, bad_threshold=3.5)
    est_auto = ACStateEstimator(ac_e, ac_m, parameters=auto_params, flat_start=True)
    res_auto, rem_auto = est_auto.estimate_with_bad_data_removal(threshold=3.5, max_remove=None)
    assert res_auto.converged
    assert len(rem_auto) == 4
    left_bad, _ = est_auto.identify_bad_data(res_auto, threshold=3.5)
    assert len(left_bad) == 0

    # 2b. 显式指定 max_remove=2：严格服从调用方限额，绝不突破为 >2 条
    est_exp = ACStateEstimator(ac_e, ac_m, parameters=auto_params, flat_start=True)
    res_exp, rem_exp = est_exp.estimate_with_bad_data_removal(threshold=3.5, max_remove=2)
    assert len(rem_exp) == 2


def test_fluid_hetero_zi_tight_conservation_and_me_coupling_prior_isolation(tmp_path):
    """验证异构权重+高权重压力测点+等压初值下流体零注入不误豁免且残差 < 1e-4，且多能耦合先验权重不被紧约束污染。"""
    from lfcore.gas_lf import GasPowerFlowCalc
    from model.gas_model import load_gas_network_from_e_file
    from model.meas_type import MEAS_TYPE_FLOW_BALANCE
    from secore.gas_se import GasStateEstimator

    # 1. 构造节点初始压力全部相同 (60.0 -> 初值 delta=0) 的气网 .e 文件，模拟 #2401 / #2462 异构权重场景
    gas_e = tmp_path / "gas_hetero_flat_init.e"
    gas_e.write_text(
        "\n".join(
            [
                "<GasMedium>",
                "@ density compressibility molar_mass temperature flow_factor",
                "# 0.8 1.0 0.018 288.15 1.0",
                "</GasMedium>",
                "<GasNode>",
                "@ idx name pressure run_stat",
                "# 1 gn_1 60.0 1",
                "# 2 gn_2 60.0 1",
                "# 3 gn_3 60.0 1",
                "# 4 gn_4 60.0 1",
                "</GasNode>",
                "<GasSource>",
                "@ idx name node control_type pressure_set flow_set alpha flow_min flow_max run_stat",
                "# 1 gs_1 1 PRESSURE 60.0 0.0 1.0 0.0 200.0 1",
                "</GasSource>",
                "<GasLoad>",
                "@ idx name node flow_set run_stat",
                "# 1 gl_3 3 4.5 1",
                "# 2 gl_4 4 5.5 1",
                "</GasLoad>",
                "<GasPipe>",
                "@ idx name i_node j_node conductance run_stat",
                "# 1 gp_1 1 2 1.2 1",
                "# 2 gp_2 2 3 0.9 1",
                "# 3 gp_3 2 4 1.1 1",
                "</GasPipe>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    net_lf = load_gas_network_from_e_file(gas_e)
    lf = GasPowerFlowCalc(net_lf, parameters=LF_PARAMS)
    lf.prepare()
    assert lf.run() == 0
    p_true = [float(p) for p in lf.pressure]
    f_true = [float(f) for f in lf.edge_flow]

    # 压力测点赋高权重 5000.0，多条流量测点赋极低异构权重 0.01，叠加真实测量噪声
    gas_m = tmp_path / "gas_hetero_flat_init.meas"
    gas_m.write_text(
        "\n".join(
            [
                "<Measurement>",
                "@ idx name dev_type dev_name meas_type weight valid value",
                f"# 1 gm1 GasNode gn_1 PRESSURE 5000.0 1 {p_true[0] + 0.02:.6f}",
                f"# 2 gm2 GasNode gn_2 PRESSURE 5000.0 1 {p_true[1] - 0.03:.6f}",
                f"# 3 gm3 GasNode gn_3 PRESSURE 5000.0 1 {p_true[2] + 0.02:.6f}",
                f"# 4 gm4 GasNode gn_4 PRESSURE 5000.0 1 {p_true[3] - 0.02:.6f}",
                f"# 5 gm5 GasPipe gp_1 FLOW_FROM 0.01 1 {f_true[0] + 0.3:.6f}",
                f"# 6 gm6 GasPipe gp_1 FLOW_TO 0.01 1 {-f_true[0] - 0.2:.6f}",
                f"# 7 gm7 GasPipe gp_2 FLOW_FROM 0.01 1 {f_true[1] - 0.25:.6f}",
                f"# 8 gm8 GasPipe gp_3 FLOW_FROM 0.01 1 {f_true[2] + 0.25:.6f}",
                "</Measurement>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    # 故意从磁盘加载未更新等压初值的 gas_e
    est = GasStateEstimator(load_gas_network_from_e_file(gas_e), str(gas_m), parameters=SE_PARAMS, flat_start=True)
    assert est.run() == 0
    assert est.result is not None and est.result.converged
    tbl = est.active_measurements.table
    fbal_mask = tbl.meas_type_code == MEAS_TYPE_FLOW_BALANCE
    assert int(np.count_nonzero(fbal_mask)) == 1  # gn_2 未被误豁免
    assert float(tbl.weight[fbal_mask][0]) > 5000.0  # 紧权重未被 delta=0 或低权重中位数压扁
    _, flow_est, _ = est._flow_state_arrays(est.result.x, need_derivative=False)
    zi_pu = abs(float((est.network.incidence @ flow_est)[1])) / max(float(np.max(np.abs(flow_est))), 1.0)
    assert zi_pu < 1e-4

    # 2. 验证多能联合估计耦合先验权重不被电/气零注入紧约束放大污染，且停运端耦合潮流汇总不抛 TypeError
    me_e = tmp_path / "me_prior_iso.e"
    me_e.write_text(
        "\n".join(
            [
                "<Model>",
                "@ p_base u_unit p_unit i_unit",
                "# 100.0 kV MW kA",
                "</Model>",
                "<ACNode>",
                "@ idx name vbase voltage angle isl run_stat",
                "# 1 ac_1 110.0 110.0 0.0 1 1",
                "# 2 ac_2 110.0 110.0 0.0 1 1",
                "# 3 ac_3 110.0 110.0 0.0 1 1",
                "# 4 ac_dead 110.0 110.0 0.0 0 0",
                "</ACNode>",
                "<ACBranch>",
                "@ idx name i_node j_node r x b run_stat",
                "# 1 br_1_2 1 2 0.01 0.04 0.002 1",
                "# 2 br_2_3 2 3 0.01 0.04 0.002 1",
                "</ACBranch>",
                "<ACGenerator>",
                "@ idx name node control_type p_set q_set v_set alpha run_stat",
                "# 1 g1 1 SLACK 0.0 0.0 110.0 1.0 1",
                "# 2 g_dead 4 PQ 0.1 0.0 110.0 1.0 0",
                "</ACGenerator>",
                "<ACLoad>",
                "@ idx name node pbase pv0 pv1 pv2 qbase qv0 qv1 qv2 run_stat",
                "# 1 ld3 3 0.20 1.0 0.0 0.0 0.05 1.0 0.0 0.0 1",
                "</ACLoad>",
            ]
        )
        + "\n"
        + gas_e.read_text(encoding="utf-8")
        + "\n".join(
            [
                "<GasElectricCoupling>",
                "@ idx name ac_gen gas_load control_type g2e_coeff run_stat",
                "# 1 gec_dead 2 1 P 0.2 1",
                "</GasElectricCoupling>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    hcalc = HybridPowerFlowCalc.from_file_fast(me_e, parameters=LF_PARAMS, verbose=False)
    hcalc.prepare()
    assert hcalc.run(result_mode="array") == 0  # 不因停运端 plan=None 抛 TypeError: float(None)

    me_m = tmp_path / "me_prior_iso.meas"
    me_m.write_text(
        "\n".join(
            [
                "<Measurement>",
                "@ idx name dev_type dev_name meas_type weight valid value",
                "# 1 m1 ACNode ac_1 V 100.0 1 110.0",
                "# 2 m2 ACNode ac_2 V 100.0 1 109.8",
                "# 3 m3 ACNode ac_3 V 100.0 1 109.6",
                "# 4 m4 ACBranch br_1_2 P_FROM 50.0 1 20.0",
                "# 5 m5 ACBranch br_1_2 Q_FROM 50.0 1 5.0",
                "# 6 m6 ACBranch br_2_3 P_FROM 50.0 1 20.0",
                "# 7 m7 ACBranch br_2_3 Q_FROM 50.0 1 5.0",
                f"# 8 gm1 GasNode gn_1 PRESSURE 100.0 1 {p_true[0]:.6f}",
                f"# 9 gm2 GasNode gn_2 PRESSURE 100.0 1 {p_true[1]:.6f}",
                f"# 10 gm3 GasNode gn_3 PRESSURE 100.0 1 {p_true[2]:.6f}",
                f"# 11 gm4 GasNode gn_4 PRESSURE 100.0 1 {p_true[3]:.6f}",
                f"# 12 gm5 GasPipe gp_1 FLOW_FROM 50.0 1 {f_true[0]:.6f}",
                "</Measurement>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    me_est = HybridStateEstimator(me_e, me_m, parameters=SE_PARAMS, flat_start=True)
    me_est.prepare()
    assert me_est.run() is not None
    assert me_est.multi_energy_coupling_prior_weight <= 200.0
    gas_sub = me_est.fluid_estimators["gas"]
    gas_sl = me_est.fluid_state_slices["gas"]
    _, me_flow, _ = gas_sub._flow_state_arrays(me_est.multi_energy_estimate_result.x[gas_sl], need_derivative=False)
    assert abs(float((gas_sub.network.incidence @ me_flow)[1])) / max(float(np.max(np.abs(me_flow))), 1.0) < 1e-4


def test_dc_and_ac_low_impedance_hetero_zi_tight_conservation(tmp_path):
    """验证极低阻抗支路 (高 jac_sq / y_row_sq) + 异构高权重 + 多粗差下 DC 与 AC 零注入母线紧权重不塌缩且残差 < 1e-4。"""
    rng = np.random.default_rng(20261128)

    # 1. DC 极低电阻网络 (R ~ 0.0015 p.u. -> G ~ 667 p.u., jac_sq > 1e6) + 异构高权重 (10.0 ~ 1e5) + 2 条强粗差
    dc_dir = tmp_path / "low_r_dc"
    dc_dir.mkdir()
    dc_e, dc_m = _generate_dc_case(12, dc_dir, seed=928)
    dc_lines = []
    in_dc_br = False
    for ln in dc_e.read_text(encoding="utf-8").splitlines():
        if ln == "<DCBranch>":
            in_dc_br = True
            dc_lines.append(ln)
            continue
        if ln == "</DCBranch>":
            in_dc_br = False
            dc_lines.append(ln)
            continue
        if in_dc_br and ln.startswith("# "):
            parts = ln.split()
            parts[5] = "0.001500"  # 极小线路电阻使 jac_sq 超过 1e6，检验相对行刚度定权不被 2.5e7/jac_sq 压扁
            dc_lines.append(" ".join(parts))
        else:
            dc_lines.append(ln)
    dc_e.write_text("\n".join(dc_lines) + "\n", encoding="utf-8")

    ppc_dc = build_dc_ppc_from_e_file(dc_e)
    lf_dc = DCPowerFlowCalc(ppc_dc, parameters=LF_PARAMS, keep_node_objects=False, verbose=False)
    lf_dc.prepare()
    assert lf_dc.run(result_mode="array") == 0
    bus_dc, br_dc = lf_dc.result["bus"], lf_dc.result["branch"]
    p_base = float(lf_dc.ppc["base"]["p_base"])

    dc_mlines = ["<Measurement>", "@ idx name dev_type dev_name meas_type weight valid value"]
    mid = 0
    for i in range(12):
        mid += 1
        v_val = float(bus_dc[i, 2] * bus_dc[i, 1]) + float(rng.normal(0.0, 0.04))
        dc_mlines.append(f"# {mid} m_{mid} DCNode dcbus_{i + 1} V 10.0 1 {v_val:.6f}")
    bad_dc_ids = set()
    for i in range(br_dc.shape[0]):
        for mtype, col in (("P_FROM", 5), ("P_TO", 6)):
            mid += 1
            w_val = 1.0e5 if (i % 3 == 0) else 400.0
            p_val = float(br_dc[i, col] * p_base) + float(rng.normal(0.0, 0.20 if w_val < 1e4 else 0.05))
            if i in {1, 7} and mtype == "P_FROM":
                p_val += 180.0
                bad_dc_ids.add(mid)
            dc_mlines.append(f"# {mid} m_{mid} DCBranch dcbr_{i + 1} {mtype} {w_val:.1f} 1 {p_val:.6f}")
    dc_mlines.append("</Measurement>")
    dc_m.write_text("\n".join(dc_mlines) + "\n", encoding="utf-8")

    est_dc = DCStateEstimator(dc_e, dc_m, parameters=SE_PARAMS, flat_start=True)
    est_dc.prepare()
    res_dc, rem_dc = est_dc.estimate_with_bad_data_removal(max_remove=4)
    assert res_dc.converged
    assert bad_dc_ids.issubset({int(it.measurement.idx) for it in rem_dc})
    v_dc, _, _, _ = est_dc._unpack_state(res_dc.x)
    i_bal_dc = est_dc._dc_kcl_g_csr.dot(v_dc)
    zi_pos = [2, 5, 8, 11]
    assert float(np.max(np.abs(v_dc[zi_pos] * i_bal_dc[zi_pos]))) < 1e-4
    assert float(np.max(np.abs(i_bal_dc[zi_pos]))) < 1e-4

    # 2. AC 极低阻抗短联络线 (R=0.001, X=0.003 p.u. -> y_row_sq > 2e5) + 异构高权重 (10.0 ~ 5e4)
    ac_dir = tmp_path / "low_z_ac"
    ac_dir.mkdir()
    ac_e, ac_m = _generate_ac_case(12, ac_dir, seed=929)
    ac_lines = []
    in_ac_br = False
    for ln in ac_e.read_text(encoding="utf-8").splitlines():
        if ln == "<ACBranch>":
            in_ac_br = True
            ac_lines.append(ln)
            continue
        if ln == "</ACBranch>":
            in_ac_br = False
            ac_lines.append(ln)
            continue
        if in_ac_br and ln.startswith("# "):
            parts = ln.split()
            parts[5] = "0.001000"
            parts[6] = "0.003000"
            ac_lines.append(" ".join(parts))
        else:
            ac_lines.append(ln)
    ac_e.write_text("\n".join(ac_lines) + "\n", encoding="utf-8")

    ppc_ac = build_ac_ppc_from_e_file(ac_e)
    lf_ac = ACPowerFlowCalc(ppc_ac, parameters=LF_PARAMS, keep_node_objects=False, verbose=False)
    lf_ac.prepare()
    assert lf_ac.run(result_mode="array") == 0
    bus_ac, br_ac = lf_ac.result["bus"], lf_ac.result["branch"]
    p_base_ac = float(lf_ac.ppc["base"]["p_base"])

    ac_mlines = ["<Measurement>", "@ idx name dev_type dev_name meas_type weight valid value"]
    mid = 0
    for i in range(12):
        mid += 1
        v_val = float(bus_ac[i, 2] * bus_ac[i, 1]) + float(rng.normal(0.0, 0.03))
        ac_mlines.append(f"# {mid} m_{mid} ACNode bus_{i + 1} V 10.0 1 {v_val:.6f}")
    for i in range(br_ac.shape[0]):
        w_val = 5.0e4 if (i % 3 == 0) else 400.0
        sig = 0.05 if w_val > 1e4 else 0.20
        for mtype, col in (("P_FROM", 7), ("Q_FROM", 8), ("P_TO", 10), ("Q_TO", 11)):
            mid += 1
            val = float(br_ac[i, col] * p_base_ac) + float(rng.normal(0.0, sig))
            ac_mlines.append(f"# {mid} m_{mid} ACBranch br_{i + 1} {mtype} {w_val:.1f} 1 {val:.6f}")
    ac_mlines.append("</Measurement>")
    ac_m.write_text("\n".join(ac_mlines) + "\n", encoding="utf-8")

    est_ac = ACStateEstimator(ac_e, ac_m, parameters=SE_PARAMS, flat_start=True)
    est_ac.prepare()
    res_ac, _ = est_ac.estimate_with_bad_data_removal()
    assert res_ac.converged
    th_ac, v_ac = est_ac._unpack_state(res_ac.x)
    vc_ac = est_ac._complex_voltage(th_ac, v_ac)
    p_bal_ac, q_bal_ac = est_ac._power_balance_totals(res_ac.x, vc_ac, est_ac._switch_current_from_state(res_ac.x))
    assert float(np.max(np.abs(p_bal_ac[zi_pos]))) < 1e-4
    assert float(np.max(np.abs(q_bal_ac[zi_pos]))) < 1e-4


def test_fluid_dead_end_zero_injection_tight_and_device_names_preserved(tmp_path):
    """验证高管导悬空死胡同零注入叶节点在 4% 压力偏差下严格守恒，且追加伪量测后表设备名不丢失。"""
    from model.gas_model import load_gas_network_from_e_file
    from secore.gas_se import GasStateEstimator

    e_lines = [
        "<GasMedium>",
        "@ density compressibility molar_mass temperature flow_factor",
        "# 0.72 0.92 0.016 288.15 1.0",
        "</GasMedium>",
        "<GasNode>",
        "@ idx name pressure run_stat",
        "# 1 gn_1 50.0000 1",
        "# 2 gn_2 49.5000 1",
        "# 3 gn_3 49.0000 1",
        "# 4 gn_dead_end 49.5000 1",
        "# 5 gn_blind 49.0000 1",
        "</GasNode>",
        "<GasSource>",
        "@ idx name node control_type pressure_set flow_set alpha flow_min flow_max run_stat",
        "# 1 gsrc_1 1 PRESSURE 50.0 0.0 1.0 0.0 500.0 1",
        "</GasSource>",
        "<GasLoad>",
        "@ idx name node flow_set run_stat",
        "# 1 gld_3 3 12.0 1",
        "# 2 gld_5 5 6.0 1",
        "</GasLoad>",
        "<GasPipe>",
        "@ idx name i_node j_node conductance run_stat",
        "# 1 gp_1_2 1 2 80.0 1",
        "# 2 gp_2_3 2 3 80.0 1",
        "# 3 gp_2_4 2 4 120.0 1",
        "# 4 gp_3_5 3 5 80.0 1",
        "</GasPipe>",
    ]
    ge = tmp_path / "gas_dead_end.e"
    ge.write_text("\n".join(e_lines) + "\n", encoding="utf-8")

    # 节点 4 为度数 1 无源无荷死胡同叶节点，施加 4% 压力偏差；节点 5 全盲触发伪量测追加
    m_lines = [
        "<Measurement>",
        "@ idx name dev_type dev_name meas_type weight valid value status",
        "# 1 m_1 GasNode gn_1 PRESSURE 400.0 1 50.0000 0",
        "# 2 m_2 GasNode gn_2 PRESSURE 400.0 1 49.9700 0",
        "# 3 m_3 GasNode gn_3 PRESSURE 400.0 1 49.9400 0",
        "# 4 m_4 GasNode gn_dead_end PRESSURE 1000.0 1 47.9000 0",
        "# 5 m_5 GasPipe gp_1_2 FLOW_FROM 100.0 1 18.0000 0",
        "# 6 m_6 GasPipe gp_2_3 FLOW_FROM 100.0 1 18.0000 0",
        "</Measurement>",
    ]
    gm = tmp_path / "gas_dead_end.meas"
    gm.write_text("\n".join(m_lines) + "\n", encoding="utf-8")

    net = load_gas_network_from_e_file(ge)
    est = GasStateEstimator(net, str(gm), parameters=SE_PARAMS, flat_start=True)
    est.prepare()
    rc = est.run(remove_bad_data=True, verbose=False)
    assert rc == 0 and est.result.converged
    _, flow, _ = est._flow_state_arrays(est.result.x, need_derivative=False)
    node_bal = np.asarray(net.incidence @ flow, dtype=np.float64)
    # gn_2 (pos=1) 与死胡同叶节点 gn_dead_end (pos=3) 均为零注入节点，相对特征流量 (18.0) 标幺残差严格 < 1e-4
    f_base = 18.0
    assert abs(float(node_bal[1])) / f_base < 1e-4
    assert abs(float(node_bal[3])) / f_base < 1e-4
    for item in est.active_measurements:
        assert not str(item.device_name).startswith("pos:")


def test_multi_energy_coupled_observability_and_cross_unit_bdr_no_false_unobs(tmp_path):
    """验证 AC+Steam 多能耦合在 3% 全量测随机偏差与固定权重比焓量纲膨胀下不误删正常比焓测点，且耦合支撑子域不报假性 UNOBS。"""
    e_lines = [
        "<Model>",
        "@ p_base u_unit p_unit i_unit",
        "# 100.0 kV MW kA",
        "</Model>",
        "<ACNode>",
        "@ idx name vbase voltage angle isl run_stat",
        "# 1 bus_1 110.0 110.0 0.0 1 1",
        "# 2 bus_2 110.0 109.5 -0.8 1 1",
        "# 3 bus_3 110.0 109.2 -1.2 1 1",
        "</ACNode>",
        "<ACBranch>",
        "@ idx name i_node j_node r x b run_stat",
        "# 1 br_1_2 1 2 0.005 0.030 0.002 1",
        "# 2 br_2_3 2 3 0.006 0.035 0.002 1",
        "</ACBranch>",
        "<ACGenerator>",
        "@ idx name node control_type p_set q_set v_set v_gain run_stat",
        "# 1 gen_1 1 SLACK 0.0 0.0 110.0 1.0 1",
        "</ACGenerator>",
        "<ACLoad>",
        "@ idx name node pbase pv0 pv1 pv2 qbase qv0 qv1 qv2 run_stat",
        "# 1 ld_2 2 0.20 1.0 0.0 0.0 0.05 1.0 0.0 0.0 1",
        "# 2 ld_3 3 0.15 1.0 0.0 0.0 0.04 1.0 0.0 0.0 1",
        "</ACLoad>",
        "<SteamMedium>",
        "@ density compressibility molar_mass temperature heat_capacity ambient_enthalpy reference_temperature reference_enthalpy feedwater_enthalpy flow_factor",
        "# 4.0 1.0 0.018 473.15 2.08 419.0 100.0 2676.0 419.0 1.0",
        "</SteamMedium>",
        "<SteamNode>",
        "@ idx name pressure enthalpy temperature run_stat",
        *[f"# {k} sn_{k} {10.0 - 0.02 * (k - 1):.4f} 3000.0 255.76923 1" for k in range(1, 11)],
        "</SteamNode>",
        "<SteamSource>",
        "@ idx name node control_type pressure_set flow_set alpha flow_min flow_max enthalpy_set run_stat",
        "# 1 ssrc_1 1 PRESSURE 10.0 0.0 1.0 0.0 10.0 3000.0 1",
        "# 2 sfsrc_2 2 FLOW 9.98 0.0684 1.0 0.0 5.0 3000.0 1",
        "</SteamSource>",
        "<SteamLoad>",
        "@ idx name node flow_set condensate_enthalpy run_stat",
        *[f"# {k - 2} sld_{k} {k} 0.0200 419.0 1" for k in range(3, 11)],
        "</SteamLoad>",
        "<SteamPipe>",
        "@ idx name i_node j_node conductance heat_loss run_stat",
        *[f"# {k - 1} sp_{k - 1}_{k} {k - 1} {k} 40.0 1.0e-6 1" for k in range(2, 11)],
        "</SteamPipe>",
        "<AcE2Steam>",
        "@ idx name idx_ac_load_t1 idx_steam_source_t2 control_type e2s_coeff run_stat",
        "# 1 es_1 1 2 P 0.88 1",
        "</AcE2Steam>",
    ]
    me_e = tmp_path / "me_ac_steam_r6.e"
    me_e.write_text("\n".join(e_lines) + "\n", encoding="utf-8")

    # 先用耦合潮流求精确物理真解，再叠加 2%~3.5% 全量测随机偏差与 1 条巨幅粗差 + 局部缺测
    from lfcore.hybrid_lf import HybridPowerFlowCalc
    hc = HybridPowerFlowCalc.from_file_fast(me_e, parameters=LF_PARAMS, verbose=False)
    hc.prepare()
    assert hc.run(result_mode="array") == 0
    bus_ac = hc.ac_calc.result["bus"]
    br_ac = hc.ac_calc.result["branch"]
    st_lf = hc.fluid_calcs["steam"]
    clean_map = {}
    for b in (1, 2, 3):
        clean_map[("ACNode", f"bus_{b}", "V")] = float(bus_ac[b - 1, 2] * bus_ac[b - 1, 1])
    for br in (1, 2):
        for mt, col in (("P_FROM", 7), ("Q_FROM", 8), ("P_TO", 10), ("Q_TO", 11)):
            clean_map[("ACBranch", f"br_{br}_{br+1}", mt)] = float(br_ac[br - 1, col] * 100.0)
    for k in range(1, 10):
        clean_map[("SteamNode", f"sn_{k}", "PRESSURE")] = float(st_lf.pressure[k - 1])
        clean_map[("SteamNode", f"sn_{k}", "ENTHALPY")] = float(st_lf.enthalpy[k - 1])
    for k in range(2, 9):
        clean_map[("SteamPipe", f"sp_{k - 1}_{k}", "FLOW_FROM")] = float(st_lf.edge_flow[k - 2])

    rng = np.random.default_rng(20261128)
    noisy_rows = ["<Measurement>", "@ idx name dev_type dev_name meas_type weight valid value status"]
    mid = 0
    for (dt_s, dn_s, mt_s), base_v in clean_map.items():
        mid += 1
        val = base_v * (1.0 + float(rng.uniform(-0.03, 0.03)))
        if dt_s == "SteamNode" and dn_s == "sn_4" and mt_s == "PRESSURE":
            val = base_v * 1.75  # 注入 75% 压力大粗差
        noisy_rows.append(f"# {mid} m_{mid} {dt_s} {dn_s} {mt_s} 100.0 1 {val:.6f} 0")
    noisy_rows.append("</Measurement>")
    me_m = tmp_path / "me_ac_steam_r6.meas"
    me_m.write_text("\n".join(noisy_rows) + "\n", encoding="utf-8")

    est = HybridStateEstimator(me_e, me_m, parameters=SE_PARAMS, flat_start=True)
    est.prepare()
    est.run(remove_bad_data=True, verbose=False, result_mode="none")
    assert est.multi_energy_result.observable is True
    assert est.multi_energy_result.converged is True
    rem_keys = {(str(it.measurement.device_name), str(it.measurement.meas_type)) for it in est.removed_bad_data}
    assert ("sn_4", "PRESSURE") in rem_keys
    # 9 条正常 3% 偏差蒸汽比焓测点绝不可被误屠杀
    rem_enth = [it for it in est.removed_bad_data if str(it.measurement.meas_type) == "ENTHALPY"]
    assert len(rem_enth) == 0


def test_multi_energy_steam_reverse_upwind_blind_sink_no_false_unobs_and_bdr_unlocked(tmp_path):
    """验证蒸汽管道首端连接盲区汇点（平启动 flow=0 假上游、收敛后 flow<0 反流）时不退化为零列、不报假性 UNOBS 且不锁死多能 BDR。"""
    from lfcore.hybrid_lf import HybridPowerFlowCalc

    # 特意令末端管道 sp_rev 的 i_node=4 (纯汇点负荷)、j_node=3 (上游干管)，真实流量 flow < 0
    e_lines = [
        "<Model>",
        "@ p_base u_unit p_unit i_unit",
        "# 100.0 kV MW kA",
        "</Model>",
        "<ACNode>",
        "@ idx name vbase voltage angle isl run_stat",
        "# 1 bus_1 110.0 110.0 0.0 1 1",
        "# 2 bus_2 110.0 109.6 -0.6 1 1",
        "</ACNode>",
        "<ACBranch>",
        "@ idx name i_node j_node r x b run_stat",
        "# 1 br_1_2 1 2 0.005 0.030 0.002 1",
        "</ACBranch>",
        "<ACGenerator>",
        "@ idx name node control_type p_set q_set v_set v_gain run_stat",
        "# 1 gen_1 1 SLACK 0.0 0.0 110.0 1.0 1",
        "</ACGenerator>",
        "<ACLoad>",
        "@ idx name node pbase pv0 pv1 pv2 qbase qv0 qv1 qv2 run_stat",
        "# 1 ld_2 2 0.18 1.0 0.0 0.0 0.04 1.0 0.0 0.0 1",
        "</ACLoad>",
        "<SteamMedium>",
        "@ density compressibility molar_mass temperature heat_capacity ambient_enthalpy reference_temperature reference_enthalpy feedwater_enthalpy flow_factor",
        "# 4.0 1.0 0.018 473.15 2.08 419.0 100.0 2676.0 419.0 1.0",
        "</SteamMedium>",
        "<SteamNode>",
        "@ idx name pressure enthalpy temperature run_stat",
        "# 1 sn_1 10.00 3000.0 255.76923 1",
        "# 2 sn_2 9.96 2995.0 253.36538 1",
        "# 3 sn_3 9.92 2990.0 250.96154 1",
        "# 4 sn_4 9.86 2980.0 246.15385 1",
        "</SteamNode>",
        "<SteamSource>",
        "@ idx name node control_type pressure_set flow_set alpha flow_min flow_max enthalpy_set run_stat",
        "# 1 ssrc_1 1 PRESSURE 10.0 0.0 1.0 0.0 10.0 3000.0 1",
        "# 2 sfsrc_2 2 FLOW 9.96 0.0600 1.0 0.0 5.0 3000.0 1",
        "</SteamSource>",
        "<SteamLoad>",
        "@ idx name node flow_set condensate_enthalpy run_stat",
        "# 1 sld_3 3 0.0300 419.0 1",
        "# 2 sld_4 4 0.0500 419.0 1",
        "</SteamLoad>",
        "<SteamPipe>",
        "@ idx name i_node j_node conductance heat_loss run_stat",
        "# 1 sp_1_2 1 2 40.0 1.0e-5 1",
        "# 2 sp_2_3 2 3 40.0 1.0e-5 1",
        "# 3 sp_rev_4_3 4 3 40.0 1.0e-5 1",
        "</SteamPipe>",
        "<AcE2Steam>",
        "@ idx name idx_ac_load_t1 idx_steam_source_t2 control_type e2s_coeff run_stat",
        "# 1 es_1 1 2 P 0.88 1",
        "</AcE2Steam>",
    ]
    me_e = tmp_path / "me_rev_upwind.e"
    me_e.write_text("\n".join(e_lines) + "\n", encoding="utf-8")

    hc = HybridPowerFlowCalc.from_file_fast(me_e, parameters=LF_PARAMS, verbose=False)
    hc.prepare()
    assert hc.run(result_mode="array") == 0
    bus_ac = hc.ac_calc.result["bus"]
    br_ac = hc.ac_calc.result["branch"]
    st_lf = hc.fluid_calcs["steam"]
    assert float(st_lf.edge_flow[2]) < 0.0  # 确认 sp_rev_4_3 真实流向为负 (3 -> 4)

    rows = [
        "<Measurement>",
        "@ idx name dev_type dev_name meas_type weight valid value status",
        f"# 1 m1 ACNode bus_1 V 100.0 1 {float(bus_ac[0, 2] * bus_ac[0, 1]):.6f} 0",
        f"# 2 m2 ACNode bus_2 V 100.0 1 {float(bus_ac[1, 2] * bus_ac[1, 1]):.6f} 0",
        f"# 3 m3 ACBranch br_1_2 P_FROM 100.0 1 {float(br_ac[0, 7] * 100.0):.6f} 0",
        f"# 4 m4 ACBranch br_1_2 Q_FROM 100.0 1 {float(br_ac[0, 8] * 100.0):.6f} 0",
        f"# 5 m5 ACBranch br_1_2 P_TO 100.0 1 {float(br_ac[0, 10] * 100.0):.6f} 0",
        f"# 6 m6 ACBranch br_1_2 Q_TO 100.0 1 {float(br_ac[0, 11] * 100.0):.6f} 0",
        f"# 7 m7 SteamNode sn_1 PRESSURE 100.0 1 {float(st_lf.pressure[0]):.6f} 0",
        f"# 8 m8 SteamNode sn_2 PRESSURE 100.0 1 {float(st_lf.pressure[1]) * 1.80:.6f} 0",  # 80% 压力大粗差
        f"# 9 m9 SteamNode sn_3 PRESSURE 100.0 1 {float(st_lf.pressure[2]):.6f} 0",
        f"# 10 m10 SteamNode sn_4 PRESSURE 100.0 1 {float(st_lf.pressure[3]):.6f} 0",
        f"# 11 m11 SteamNode sn_1 ENTHALPY 100.0 1 {float(st_lf.enthalpy[0]):.6f} 0",
        f"# 12 m12 SteamNode sn_2 ENTHALPY 100.0 1 {float(st_lf.enthalpy[1]):.6f} 0",
        # 故意省略 sn_3 与 sn_4 的直接 ENTHALPY 测点，仅配置反向管 sp_rev_4_3 的 H_FROM / H_TO 测点
        f"# 13 m13 SteamPipe sp_1_2 FLOW_FROM 100.0 1 {float(st_lf.edge_flow[0]):.6f} 0",
        f"# 14 m14 SteamPipe sp_2_3 FLOW_FROM 100.0 1 {float(st_lf.edge_flow[1]):.6f} 0",
        f"# 15 m15 SteamPipe sp_rev_4_3 FLOW_FROM 100.0 1 {float(st_lf.edge_flow[2]):.6f} 0",
        f"# 16 m16 SteamPipe sp_rev_4_3 H_TO 100.0 1 {float(st_lf.enthalpy[2]):.6f} 0",
        "</Measurement>",
    ]
    me_m = tmp_path / "me_rev_upwind.meas"
    me_m.write_text("\n".join(rows) + "\n", encoding="utf-8")

    est = HybridStateEstimator(me_e, me_m, parameters=SE_PARAMS, flat_start=True)
    est.prepare()
    est.run(remove_bad_data=True, verbose=False, result_mode="none")
    assert est.multi_energy_result.observable is True
    assert est.multi_energy_result.converged is True
    assert est.fluid_estimators["steam"].observability.observable is True
    assert est.fluid_estimators["steam"].observability.deficiency == 0
    # 验证 BDR 未被汇点零列锁死，成功剔除 sn_2 压力大粗差
    rem_keys = {(str(it.measurement.device_name), str(it.measurement.meas_type)) for it in est.removed_bad_data}
    assert ("sn_2", "PRESSURE") in rem_keys
    # 验证上游节点 sn_3 比焓仍由 H_TO 精确反推（不受 1e-7 防翻转弱先验干扰）
    st_x = est.fluid_estimators["steam"].result.x
    h3_est = float(st_x[est.fluid_estimators["steam"].base_enthalpy + 2])
    assert abs(h3_est - float(st_lf.enthalpy[2])) < 1e-3


def test_me_dead_end_gas_cross_zero_overshoot_and_dirty_warm_with_outliers(tmp_path):
    """验证多能气网零注入死胡同跨零 2x 过冲快速阻尼收敛，且严重热启动畸变在大粗差底噪下仍能稳健切至平启动。"""
    e_lines = [
        "<Model>",
        "@ p_base u_unit p_unit i_unit",
        "# 100.0 kV MW kA",
        "</Model>",
        "<ACNode>",
        "@ idx name vbase voltage angle isl run_stat",
        "# 1 bus_1 110.0 110.0 0.0 1 1",
        "# 2 bus_2 110.0 218.0 42.0 1 1",  # 严重热启动电压与相角畸变 (V=1.98 pu, ang=42 deg)
        "</ACNode>",
        "<ACBranch>",
        "@ idx name i_node j_node r x b run_stat",
        "# 1 br_1_2 1 2 0.005 0.030 0.002 1",
        "</ACBranch>",
        "<ACGenerator>",
        "@ idx name node control_type p_set q_set v_set v_gain run_stat",
        "# 1 gen_1 1 SLACK 0.0 0.0 110.0 1.0 1",
        "</ACGenerator>",
        "<ACLoad>",
        "@ idx name node pbase pv0 pv1 pv2 qbase qv0 qv1 qv2 run_stat",
        "# 1 ld_2 2 0.15 1.0 0.0 0.0 0.03 1.0 0.0 0.0 1",
        "</ACLoad>",
        "<GasMedium>",
        "@ density compressibility molar_mass temperature flow_factor",
        "# 0.72 0.92 0.016 288.15 1.0",
        "</GasMedium>",
        "<GasNode>",
        "@ idx name pressure run_stat",
        "# 1 gn_1 10.00 1",
        "# 2 gn_2 9.95 1",
        "# 3 gn_3 9.90 1",
        "# 4 gn_dead 10.25 1",  # 无源无荷死胡同零注入叶节点，初值偏高触发跨零翻转
        "</GasNode>",
        "<GasSource>",
        "@ idx name node control_type pressure_set flow_set alpha flow_min flow_max run_stat",
        "# 1 gsrc_1 1 PRESSURE 10.0 0.0 1.0 0.0 500.0 1",
        "# 2 gfsrc_2 2 FLOW 9.95 4.0 1.0 0.0 200.0 1",
        "</GasSource>",
        "<GasLoad>",
        "@ idx name node flow_set run_stat",
        "# 1 gld_3 3 10.0 1",
        "</GasLoad>",
        "<GasPipe>",
        "@ idx name i_node j_node conductance run_stat",
        "# 1 gp_1_2 1 2 40.0 1",
        "# 2 gp_2_3 2 3 40.0 1",
        "# 3 gp_2_4 2 4 40.0 1",
        "</GasPipe>",
        "<AcE2Gas>",
        "@ idx name idx_ac_load_t1 idx_gas_source_t2 control_type e2g_coeff run_stat",
        "# 1 eg_1 1 2 P 0.50 1",
        "</AcE2Gas>",
    ]
    me_e = tmp_path / "me_gas_dead_end.e"
    me_e.write_text("\n".join(e_lines) + "\n", encoding="utf-8")

    # 在 gp_2_4 上施加偏置流量测点诱发紧 FLOW_BALANCE 跨零争夺，并在 gp_1_2 注入巨幅粗差抬高总目标底噪
    m_lines = [
        "<Measurement>",
        "@ idx name dev_type dev_name meas_type weight valid value status",
        "# 1 m1 ACNode bus_1 V 100.0 1 110.000 0",
        "# 2 m2 ACNode bus_2 V 100.0 1 109.950 0",
        "# 3 m3 ACBranch br_1_2 P_FROM 100.0 1 15.010 0",
        "# 4 m4 ACBranch br_1_2 Q_FROM 100.0 1 2.850 0",
        "# 5 m5 ACBranch br_1_2 P_TO 100.0 1 -15.000 0",
        "# 6 m6 ACBranch br_1_2 Q_TO 100.0 1 -3.000 0",
        "# 7 m7 GasNode gn_1 PRESSURE 400.0 1 10.000 0",
        "# 8 m8 GasNode gn_2 PRESSURE 400.0 1 9.960 0",
        "# 9 m9 GasNode gn_3 PRESSURE 400.0 1 9.890 0",
        "# 10 m10 GasNode gn_dead PRESSURE 400.0 1 10.220 0",
        "# 11 m11 GasPipe gp_1_2 FLOW_FROM 100.0 1 850.000 0",  # 巨幅流量粗差垫高平方和底噪 (~7e7)
        "# 12 m12 GasPipe gp_2_3 FLOW_FROM 100.0 1 10.000 0",
        "# 13 m13 GasPipe gp_2_4 FLOW_FROM 10.0 1 2.600 0",
        "</Measurement>",
    ]
    me_m = tmp_path / "me_gas_dead_end.meas"
    me_m.write_text("\n".join(m_lines) + "\n", encoding="utf-8")

    est = HybridStateEstimator(me_e, me_m, parameters=SE_PARAMS.with_overrides(max_iter=80), flat_start=False)
    est.prepare()
    est.run(remove_bad_data=True, verbose=False, result_mode="none")
    assert est.multi_energy_result.observable is True
    assert est.multi_energy_result.converged is True
    assert est.estimate_result.iterations <= 40


def test_ac_blind_parallel_loads_and_breaker_current_outlier_convergence(tmp_path):
    """验证同母线并联盲区负荷差模投影与零阻抗断路器电流巨幅粗差下 ACSE 不发散且快速收敛。"""
    e_lines = [
        "<Model>",
        "@ p_base u_unit p_unit i_unit",
        "# 100.0 kV MW kA",
        "</Model>",
        "<ACNode>",
        "@ idx name vbase voltage angle isl run_stat",
        "# 1 b1 110.0 110.0 0.0 1 1",
        "# 2 b2 110.0 109.8 -0.5 1 1",
        "# 3 b3 110.0 109.8 -0.5 1 1",
        "# 4 b4 110.0 109.5 -1.1 1 1",
        "</ACNode>",
        "<ACBranch>",
        "@ idx name i_node j_node r x b run_stat",
        "# 1 br_1_2 1 2 0.0002 0.0010 0.0 1",
        "# 2 br_3_4 3 4 0.0002 0.0010 0.0 1",
        "</ACBranch>",
        "<ACBreak>",
        "@ idx name i_node j_node status run_stat",
        "# 1 bk_2_3 2 3 1 1",
        "</ACBreak>",
        "<ACGenerator>",
        "@ idx name node control_type p_set q_set v_set v_gain run_stat",
        "# 1 g1 1 SLACK 0.0 0.0 110.0 1.0 1",
        "</ACGenerator>",
        "<ACLoad>",
        "@ idx name node pbase pv0 pv1 pv2 qbase qv0 qv1 qv2 run_stat",
        "# 1 ld_4a 4 10.0 1.0 0.0 0.0 3.0 1.0 0.0 0.0 1",
        "# 2 ld_4b 4 12.0 1.0 0.0 0.0 4.0 1.0 0.0 0.0 1",
        "# 3 ld_4c 4 8.0 1.0 0.0 0.0 2.0 1.0 0.0 0.0 1",
        "</ACLoad>",
    ]
    ac_e = tmp_path / "ac_blind_par_bk.e"
    ac_e.write_text("\n".join(e_lines) + "\n", encoding="utf-8")

    ppc = build_ac_ppc_from_e_file(ac_e)
    lf = ACPowerFlowCalc(ppc, parameters=LF_PARAMS, keep_node_objects=False, verbose=False)
    lf.prepare()
    assert lf.run(result_mode="array") == 0
    bus_r, br_r = lf.result["bus"], lf.result["branch"]

    # 母线 4 上 3 个并联负荷全缺测（触发显式功率辅助状态 + 弱伪量测），且断路器 bk_2_3 注入 95 kA 巨幅电流粗差
    m_lines = [
        "<Measurement>",
        "@ idx name dev_type dev_name meas_type weight valid value status",
        f"# 1 m1 ACNode b1 V 1e4 1 {float(bus_r[0, 2] * bus_r[0, 1]):.6f} 0",
        f"# 2 m2 ACNode b2 V 1e4 1 {float(bus_r[1, 2] * bus_r[1, 1]):.6f} 0",
        f"# 3 m3 ACNode b4 V 1e4 1 {float(bus_r[3, 2] * bus_r[3, 1]):.6f} 0",
        f"# 4 m4 ACBranch br_1_2 P_FROM 400.0 1 {float(br_r[0, 7] * 100.0):.6f} 0",
        f"# 5 m5 ACBranch br_1_2 Q_FROM 400.0 1 {float(br_r[0, 8] * 100.0):.6f} 0",
        f"# 6 m6 ACBranch br_1_2 P_TO 400.0 1 {float(br_r[0, 10] * 100.0):.6f} 0",
        f"# 7 m7 ACBranch br_1_2 Q_TO 400.0 1 {float(br_r[0, 11] * 100.0):.6f} 0",
        f"# 8 m8 ACBranch br_3_4 P_FROM 400.0 1 {float(br_r[1, 7] * 100.0):.6f} 0",
        f"# 9 m9 ACBranch br_3_4 Q_FROM 400.0 1 {float(br_r[1, 8] * 100.0):.6f} 0",
        f"# 10 m10 ACBranch br_3_4 P_TO 400.0 1 {float(br_r[1, 10] * 100.0):.6f} 0",
        f"# 11 m11 ACBranch br_3_4 Q_TO 400.0 1 {float(br_r[1, 11] * 100.0):.6f} 0",
        "# 12 m12 ACBreak bk_2_3 I_TO 400.0 1 95.000000 0",
        "</Measurement>",
    ]
    ac_m = tmp_path / "ac_blind_par_bk.meas"
    ac_m.write_text("\n".join(m_lines) + "\n", encoding="utf-8")

    est = ACStateEstimator(ac_e, ac_m, parameters=SE_PARAMS.with_overrides(max_iter=80), flat_start=True)
    est.prepare()
    res, rem = est.estimate_with_bad_data_removal()
    assert res.converged is True
    rem_idxs = {int(it.measurement.idx) for it in rem}
    assert 12 in rem_idxs


def test_measurement_prefilter_device_limits_ac_dc_hybrid_and_fluid(tmp_path: Path):
    """验证状态估计前基于设备自身状态限值区间的超倍预过滤（功率/电压/电流/流量/压力/温度/比焓）与 se.para 配置。"""
    from algorithm_parameters import load_se_parameters
    from model.heat_model import load_heat_network_from_e_file
    from model.steam_model import load_steam_network_from_e_file
    from secore.heat_se import HeatStateEstimator
    from secore.meas_prefilter import REASON_DEVICE_LIMIT_EXCEEDED
    from secore.steam_se import SteamStateEstimator

    # 1. 验证 se.para 解析 enable_device_limit_prefilter 与 prefilter_device_limit_factor
    para_file = tmp_path / "device_lim_se.para"
    para_file.write_text(
        "\n".join(
            [
                "<StateEstimationParameter>",
                "@ name value",
                "# tol 1e-6",
                "# max_iter 80",
                "# diff_step 1e-6",
                "# flat_start true",
                "# bad_threshold 3.0",
                "# max_remove 10",
                "# targeted_pseudo_measurement_max 50",
                "# voltage_floor 0.1",
                "# min_current_voltage 0.1",
                "# power_flow_tol 1e-6",
                "# power_flow_max_iter 50",
                "# power_flow_min_voltage 0.1",
                "# enable_measurement_prefilter true",
                "# enable_device_limit_prefilter true",
                "# prefilter_device_limit_factor 2.0",
                "</StateEstimationParameter>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    loaded = load_se_parameters(para_file)
    assert loaded.enable_device_limit_prefilter is True
    assert loaded.prefilter_device_limit_factor == pytest.approx(2.0)

    # 2. AC 设备状态限值预过滤：节点电压 [0.9, 1.1] pu -> k=2.0 允许 [0.7, 1.3]；
    #    支路功率 [-50, 50] MW -> 允许 [-150, 150]；发电机有功 [0, 60] MW -> 允许 [-60, 120]；
    #    断路器电流 [0, 1.0] kA -> 允许 [0, 2.0] kA。
    ac_e = tmp_path / "ac_dev_lim.e"
    ac_e.write_text(
        "\n".join(
            [
                "<Model>",
                "@ p_base u_unit p_unit i_unit",
                "# 100.0 kV MW kA",
                "</Model>",
                "<ACNode>",
                "@ idx name vbase voltage angle isl run_stat v_min v_max",
                "# 1 b1 110.0 110.0 0.0 1 1 99.0 121.0",
                "# 2 b2 110.0 109.5 -0.6 1 1 99.0 121.0",
                "# 3 b3 110.0 109.5 -0.6 1 1 99.0 121.0",
                "</ACNode>",
                "<ACBranch>",
                "@ idx name i_node j_node r x b run_stat p_min p_max q_min q_max",
                "# 1 br_1_2 1 2 0.005 0.030 0.002 1 -50.0 50.0 -30.0 30.0",
                "</ACBranch>",
                "<ACBreak>",
                "@ idx name i_node j_node status run_stat i_max",
                "# 1 bk_2_3 2 3 1 1 1.0",
                "</ACBreak>",
                "<ACGenerator>",
                "@ idx name node control_type p_set q_set v_set alpha run_stat p_min p_max q_min q_max",
                "# 1 g1 1 SLACK 0.0 0.0 110.0 1.0 1 0.0 60.0 -40.0 40.0",
                "</ACGenerator>",
                "<ACLoad>",
                "@ idx name node pbase pv0 pv1 pv2 qbase qv0 qv1 qv2 run_stat",
                "# 1 ld_3 3 25.0 1.0 0.0 0.0 8.0 1.0 0.0 0.0 1",
                "</ACLoad>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    ppc_ac = build_ac_ppc_from_e_file(ac_e)
    lf_ac = ACPowerFlowCalc(ppc_ac, parameters=LF_PARAMS, keep_node_objects=False, verbose=False)
    lf_ac.prepare()
    assert lf_ac.run(result_mode="array") == 0
    bus_r, br_r = lf_ac.result["bus"], lf_ac.result["branch"]
    ac_m = tmp_path / "ac_dev_lim.meas"
    ac_m.write_text(
        "\n".join(
            [
                "<Measurement>",
                "@ idx name dev_type dev_name meas_type weight valid value status",
                f"# 1 m1 ACNode b1 V 100.0 1 {float(bus_r[0, 2] * 110.0):.6f} 0",
                f"# 2 m2 ACNode b2 V 100.0 1 {float(bus_r[1, 2] * 110.0):.6f} 0",
                f"# 3 m3 ACNode b3 V 100.0 1 {float(bus_r[2, 2] * 110.0):.6f} 0",
                f"# 4 m4 ACBranch br_1_2 P_FROM 50.0 1 {float(br_r[0, 7] * 100.0):.6f} 0",
                f"# 5 m5 ACBranch br_1_2 Q_FROM 50.0 1 {float(br_r[0, 8] * 100.0):.6f} 0",
                f"# 6 m6 ACBranch br_1_2 P_TO 50.0 1 {float(br_r[0, 10] * 100.0):.6f} 0",
                f"# 7 m7 ACBranch br_1_2 Q_TO 50.0 1 {float(br_r[0, 11] * 100.0):.6f} 0",
                # 在全局 [0.1, 1.9] pu 内，但超过设备电压 [0.9, 1.1] pu 的 2.0 系数允许区间 [0.7, 1.3] pu
                "# 8 m_v_over ACNode b2 V 100.0 1 165.0 0",
                # 端口电压回退节点电压限值：1.5 pu > 1.3 pu
                "# 9 m_vfrom_over ACBranch br_1_2 V_FROM 100.0 1 165.0 0",
                # 超过支路 [-50, 50] MW 的 2.0 系数区间 [-150, 150] MW（但在全局 ±1e4 pu 内）
                "# 10 m_p_over ACBranch br_1_2 P_FROM 50.0 1 220.0 0",
                # 超过发电机 [0, 60] MW 的 2.0 系数区间 [-60, 120] MW
                "# 11 m_pg_over ACGenerator g1 P_GEN 50.0 1 180.0 0",
                # 超过断路器 i_max=1.0 kA 的 2.0 系数上限 2.0 kA
                "# 12 m_i_over ACBreak bk_2_3 I_FROM 50.0 1 3.5 0",
                # 轻度越限（1.2 pu 在 [0.7, 1.3] 内）不应被设备越限预过滤误删
                "# 13 m_v_mild ACNode b3 V 1.0 1 132.0 0",
                "</Measurement>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    est_ac = ACStateEstimator(ac_e, ac_m, parameters=loaded, flat_start=True)
    se_ac = est_ac.run(result_mode="full", skip_bad_data=True, verbose=False)
    assert est_ac.converged is True
    active_ac = set(int(x) for x in est_ac.estimate_result.measurement_table.idx.tolist())
    pref_ac = {int(r.idx): str(r.reason) for r in se_ac.prefiltered_measurements.rows}
    for over_id in (8, 9, 10, 11, 12):
        assert over_id not in active_ac
        assert pref_ac[over_id] == REASON_DEVICE_LIMIT_EXCEEDED
    assert 13 in active_ac

    # 关闭 enable_device_limit_prefilter 后，上述点不再被设备越限预过滤
    est_ac_off = ACStateEstimator(
        ac_e,
        ac_m,
        parameters=loaded.with_overrides(enable_device_limit_prefilter=False),
        flat_start=True,
    )
    se_ac_off = est_ac_off.run(result_mode="full", skip_bad_data=True, verbose=False)
    pref_ac_off = {int(r.idx): str(r.reason) for r in se_ac_off.prefiltered_measurements.rows}
    for over_id in (8, 9, 10, 11, 12):
        assert pref_ac_off.get(over_id) != REASON_DEVICE_LIMIT_EXCEEDED

    # 3. DC + Hybrid（DCNode/DCBranch/DCACConverter）设备限值预过滤
    hyb_e = tmp_path / "hyb_dev_lim.e"
    hyb_e.write_text(
        "\n".join(
            [
                "<Model>",
                "@ p_base u_unit p_unit i_unit",
                "# 100.0 kV MW kA",
                "</Model>",
                "<ACNode>",
                "@ idx name vbase voltage angle isl run_stat v_min v_max",
                "# 1 ab1 110.0 110.0 0.0 1 1 99.0 121.0",
                "# 2 ab2 110.0 109.5 -0.4 1 1 99.0 121.0",
                "</ACNode>",
                "<ACBranch>",
                "@ idx name i_node j_node r x b run_stat",
                "# 1 abr_1 1 2 0.005 0.030 0.002 1",
                "</ACBranch>",
                "<ACGenerator>",
                "@ idx name node control_type p_set q_set v_set alpha run_stat",
                "# 1 ag1 1 SLACK 0.0 0.0 110.0 1.0 1",
                "</ACGenerator>",
                "<DCNode>",
                "@ idx name vbase voltage isl run_stat v_min v_max",
                "# 1 db1 100.0 100.0 1 1 90.0 110.0",
                "# 2 db2 100.0 99.5 1 1 90.0 110.0",
                "</DCNode>",
                "<DCBranch>",
                "@ idx name i_node j_node r run_stat p_max i_max",
                "# 1 dbr_1 1 2 0.015 1 40.0 0.5",
                "</DCBranch>",
                "<DCGenerator>",
                "@ idx name node control_type p_set v_set run_stat",
                "# 1 dg1 1 V 0.0 100.0 1",
                "</DCGenerator>",
                "<DCLoad>",
                "@ idx name node pbase pv0 pv1 pv2 run_stat",
                "# 1 dld1 2 10.0 1.0 0.0 0.0 1",
                "</DCLoad>",
                "<DCACConverter>",
                "@ idx name ac_node dc_node r1 r2 ac_control_type dc_control_type p_ac_set p_dc_set q_ac_set v_ac_set v_dc_set run_stat p_ac_min p_ac_max",
                "# 1 dcac_1 2 2 0.005 0.005 PQ NONE 5.0 0.0 1.0 0.0 0.0 1 -30.0 30.0",
                "</DCACConverter>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    hcalc = HybridPowerFlowCalc.from_file_fast(hyb_e, parameters=LF_PARAMS, verbose=False)
    hcalc.prepare()
    assert hcalc.run(result_mode="array") == 0
    ab, abr = hcalc.ac_calc.result["bus"], hcalc.ac_calc.result["branch"]
    db, dbr = hcalc.dc_calc.result["bus"], hcalc.dc_calc.result["branch"]
    conv0 = hcalc.network.dcac_converters[0]
    hyb_m = tmp_path / "hyb_dev_lim.meas"
    hyb_m.write_text(
        "\n".join(
            [
                "<Measurement>",
                "@ idx name dev_type dev_name meas_type weight valid value status",
                f"# 1 m1 ACNode ab1 V 100.0 1 {float(ab[0, 2] * 110.0):.6f} 0",
                f"# 2 m2 ACNode ab2 V 100.0 1 {float(ab[1, 2] * 110.0):.6f} 0",
                f"# 3 m3 ACBranch abr_1 P_FROM 50.0 1 {float(abr[0, 7] * 100.0):.6f} 0",
                f"# 4 m4 ACBranch abr_1 Q_FROM 50.0 1 {float(abr[0, 8] * 100.0):.6f} 0",
                f"# 5 m5 DCNode db1 V 100.0 1 {float(db[0, 2] * 100.0):.6f} 0",
                f"# 6 m6 DCNode db2 V 100.0 1 {float(db[1, 2] * 100.0):.6f} 0",
                f"# 7 m7 DCBranch dbr_1 P_FROM 50.0 1 {float(dbr[0, 5] * 100.0):.6f} 0",
                f"# 8 m8 DCACConverter dcac_1 P_AC 50.0 1 {float(conv0.ac_p * 100.0):.6f} 0",
                f"# 9 m9 DCACConverter dcac_1 Q_AC 50.0 1 {float(conv0.ac_q * 100.0):.6f} 0",
                # DC 电压越限（[0.9, 1.1] pu -> 允许 [0.7, 1.3]，报 1.55 pu）
                "# 10 m_dv_over DCNode db2 V 100.0 1 155.0 0",
                # DC 支路单侧额定功率 p_max=40 MW（双向对称允许 [-80, 80]），报 -120 MW
                "# 11 m_dp_over DCBranch dbr_1 P_FROM 50.0 1 -120.0 0",
                # DC 支路单侧载流量 i_max=0.5 kA（双向允许 [-1.0, 1.0] kA），报 1.8 kA
                "# 12 m_di_over DCBranch dbr_1 I_FROM 50.0 1 1.8 0",
                # DCACConverter p_ac 限值 [-30, 30] MW -> 允许 [-90, 90] MW，报 150 MW
                "# 13 m_dcac_p_over DCACConverter dcac_1 P_AC 50.0 1 150.0 0",
                # DCACConverter V_DC 回退 DCNode [90, 110] kV -> 允许 [70, 130] kV，报 160 kV
                "# 14 m_dcac_vdc_over DCACConverter dcac_1 V_DC 100.0 1 160.0 0",
                "</Measurement>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    est_hyb = HybridStateEstimator(hyb_e, hyb_m, parameters=loaded, flat_start=True)
    se_hyb = est_hyb.run(result_mode="full", skip_bad_data=True, verbose=False)
    assert est_hyb.converged is True
    active_hyb = set(int(x) for x in est_hyb.estimate_result.measurement_table.idx.tolist())
    pref_hyb = {int(r.idx): str(r.reason) for r in se_hyb.prefiltered_measurements.rows}
    for over_id in (10, 11, 12, 13, 14):
        assert over_id not in active_hyb
        assert pref_hyb[over_id] == REASON_DEVICE_LIMIT_EXCEEDED

    # 4. 流体热网与蒸汽网：压力 / 温度 / 流量 / 比焓 设备限值超倍预过滤
    heat_e = tmp_path / "heat_dev_lim.e"
    heat_e.write_text(
        "\n".join(
            [
                "<HeatMedium>",
                "@ density heat_capacity ambient_temperature",
                "# 998.0 4.186 20.0",
                "</HeatMedium>",
                "<HeatNode>",
                "@ idx name pressure supply_temperature return_temperature run_stat pressure_min pressure_max supply_temperature_min supply_temperature_max",
                "# 1 hn_1 5.0 90.0 60.0 1 4.0 6.0 75.0 95.0",
                "# 2 hn_2 4.9 89.0 60.5 1 4.0 6.0 75.0 95.0",
                "</HeatNode>",
                "<HeatSource>",
                "@ idx name node control_type pressure_set flow_set supply_temperature_set return_temperature_set alpha flow_min flow_max run_stat",
                "# 1 hs_1 1 PRESSURE 5.0 0.0 90.0 60.0 1.0 0.0 2.0 1",
                "</HeatSource>",
                "<HeatLoad>",
                "@ idx name node flow_set return_temperature_set run_stat",
                "# 1 hl_2 2 0.3 60.5 1",
                "</HeatLoad>",
                "<HeatPipe>",
                "@ idx name i_node j_node conductance heat_loss run_stat flow_min flow_max",
                "# 1 hp_1_2 1 2 4.0 1e-4 1 -1.0 1.0",
                "</HeatPipe>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    heat_m = tmp_path / "heat_dev_lim.meas"
    heat_m.write_text(
        "\n".join(
            [
                "<Measurement>",
                "@ idx name dev_type dev_name meas_type weight valid value status",
                "# 1 m1 HeatNode hn_1 PRESSURE 100.0 1 5.0 0",
                "# 2 m2 HeatNode hn_2 PRESSURE 100.0 1 4.9 0",
                "# 3 m3 HeatNode hn_1 T_SUPPLY 25.0 1 90.0 0",
                "# 4 m4 HeatNode hn_2 T_SUPPLY 25.0 1 89.0 0",
                "# 5 m5 HeatNode hn_1 T_RETURN 25.0 1 60.0 0",
                "# 6 m6 HeatNode hn_2 T_RETURN 25.0 1 60.5 0",
                "# 7 m7 HeatPipe hp_1_2 FLOW_FROM 50.0 1 0.3 0",
                # 压力 [4, 6] -> 允许 [2, 8]，报 15.0（仍在全局 [0, 1e4] 内）
                "# 8 m_p_over HeatNode hn_2 PRESSURE 100.0 1 15.0 0",
                # 供温 [75, 95] -> 允许 [55, 115]，报 180.0（仍在全局 [-50, 1000] 内）
                "# 9 m_t_over HeatNode hn_2 T_SUPPLY 25.0 1 180.0 0",
                # 管道流量 [-1, 1] -> 允许 [-3, 3]，报 8.0（仍在全局 ±1e6 内）
                "# 10 m_f_over HeatPipe hp_1_2 FLOW_FROM 50.0 1 8.0 0",
                # 热源流量 [0, 2] -> 允许 [-2, 4]，报 9.0
                "# 11 m_sf_over HeatSource hs_1 FLOW 50.0 1 9.0 0",
                "</Measurement>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    est_heat = HeatStateEstimator(load_heat_network_from_e_file(str(heat_e)), str(heat_m), parameters=loaded, flat_start=True)
    assert est_heat.run() == 0
    assert est_heat.result is not None and est_heat.result.converged
    active_heat = {int(m.idx) for m in est_heat.active_measurements}
    pref_heat = {int(m.idx): str(reason) for m, reason in est_heat.prefiltered_measurements}
    for over_id in (8, 9, 10, 11):
        assert over_id not in active_heat
        assert pref_heat[over_id] == REASON_DEVICE_LIMIT_EXCEEDED

    # 蒸汽比焓设备限值
    steam_e = tmp_path / "steam_dev_lim.e"
    steam_e.write_text(
        "\n".join(
            [
                "<SteamMedium>",
                "@ heat_capacity ambient_enthalpy feedwater_enthalpy reference_enthalpy reference_temperature",
                "# 2.1 2500.0 419.0 2800.0 200.0",
                "</SteamMedium>",
                "<SteamNode>",
                "@ idx name pressure enthalpy run_stat enthalpy_min enthalpy_max",
                "# 1 sn_1 10.0 3000.0 1 2800.0 3200.0",
                "# 2 sn_2 9.8 2985.0 1 2800.0 3200.0",
                "</SteamNode>",
                "<SteamSource>",
                "@ idx name node control_type pressure_set flow_set enthalpy_set alpha flow_min flow_max run_stat",
                "# 1 ss_1 1 PRESSURE 10.0 0.0 3000.0 1.0 0.0 50.0 1",
                "</SteamSource>",
                "<SteamLoad>",
                "@ idx name node flow_set condensate_enthalpy run_stat",
                "# 1 sl_2 2 0.25 419.0 1",
                "</SteamLoad>",
                "<SteamPipe>",
                "@ idx name i_node j_node conductance heat_loss run_stat",
                "# 1 sp_1_2 1 2 1.2 2e-5 1",
                "</SteamPipe>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    steam_m = tmp_path / "steam_dev_lim.meas"
    steam_m.write_text(
        "\n".join(
            [
                "<Measurement>",
                "@ idx name dev_type dev_name meas_type weight valid value status",
                "# 1 m1 SteamNode sn_1 PRESSURE 400.0 1 10.0 0",
                "# 2 m2 SteamNode sn_2 PRESSURE 400.0 1 9.8 0",
                "# 3 m3 SteamNode sn_1 ENTHALPY 4.0 1 3000.0 0",
                "# 4 m4 SteamNode sn_2 ENTHALPY 4.0 1 2985.0 0",
                "# 5 m5 SteamPipe sp_1_2 FLOW_FROM 100.0 1 0.25 0",
                # 比焓 [2800, 3200] -> 允许 [2400, 3600]，报 4500（仍在全局 [0, 6000] 内）
                "# 6 m_h_over SteamNode sn_2 ENTHALPY 4.0 1 4500.0 0",
                "</Measurement>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    est_steam = SteamStateEstimator(load_steam_network_from_e_file(str(steam_e)), str(steam_m), parameters=loaded, flat_start=True)
    assert est_steam.run() == 0
    assert est_steam.result is not None and est_steam.result.converged
    active_steam = {int(m.idx) for m in est_steam.active_measurements}
    pref_steam = {int(m.idx): str(reason) for m, reason in est_steam.prefiltered_measurements}
    assert 6 not in active_steam
    assert pref_steam[6] == REASON_DEVICE_LIMIT_EXCEEDED


def test_hybrid_dirty_warm_start_and_lower_csc_fallback_regression(tmp_path: Path):
    """验证交直流混合网畸变热启动不再抛 UnboundLocalError，且无 CHOLMOD 时下三角稀疏正规矩阵对称补全精确求解。"""
    from scipy.sparse import tril as sp_tril
    from secore.se_math import LowerNormalEquationCscPlan, NormalEquationSolver

    # 1. 验证下三角 CSC 矩阵在无 CHOLMOD / scipy 偏好下与稠密对称正定求解机器精度一致
    rng = np.random.default_rng(20261128)
    H_dense = rng.normal(size=(40, 12))
    from scipy.sparse import csc_matrix

    H_sp = csc_matrix(H_dense)
    w = np.linspace(1.0, 100.0, 40)
    r = rng.normal(size=40)
    plan = LowerNormalEquationCscPlan.from_jacobian(H_sp)
    gain_lower, rhs = plan.assemble(H_sp, r, w, dense_gain_limit=0)
    gain_full = (H_dense.T * w) @ H_dense
    dx_ref = np.linalg.solve(gain_full, rhs)
    solver = NormalEquationSolver()
    solver._cholmod_disabled = True
    dx_sp, _ = solver.solve(gain_lower, rhs, return_factor_diag=False)
    assert np.allclose(dx_sp, dx_ref, rtol=1e-10, atol=1e-10)
    dx_damp_ref = np.linalg.solve(gain_full + 0.5 * np.eye(12), rhs)
    dx_damp_sp, _ = solver.solve(sp_tril(csc_matrix(gain_full), format="csc"), rhs, return_factor_diag=False, damping=0.5)
    assert np.allclose(dx_damp_sp, dx_damp_ref, rtol=1e-10, atol=1e-10)

    # 2. 验证 HybridStateEstimator 在 flat_start=False 且初值电压/相角严重偏离时正常回退平启动并快速收敛
    ef, mf = _generate_hybrid_case(8, 6, tmp_path, inject_bad=False)
    lines = ef.read_text(encoding="utf-8").splitlines()
    dirty_lines = []
    in_ac_node = False
    perturbed = False
    for ln in lines:
        s = ln.strip()
        if s == "<ACNode>":
            in_ac_node = True
            dirty_lines.append(ln)
            continue
        if s == "</ACNode>":
            in_ac_node = False
            dirty_lines.append(ln)
            continue
        if in_ac_node and s.startswith("#") and not perturbed:
            parts = ln.split()
            # idx name vbase voltage angle ... -> 注入 1.32 pu 畸变热启动初值触发 severe_hyb_warm
            vbase = float(parts[3])
            parts[4] = f"{vbase * 1.32:.4f}"
            parts[5] = "28.0"
            dirty_lines.append(" ".join(parts))
            perturbed = True
        else:
            dirty_lines.append(ln)
    ef.write_text("\n".join(dirty_lines) + "\n", encoding="utf-8")
    est = HybridStateEstimator(e_file=ef, meas_file=mf, parameters=SE_PARAMS, flat_start=False)
    res = est.estimate(verbose=False)
    assert res.converged
    assert res.iterations <= 20


def test_fluid_flat_start_compressor_zi_and_summary_bdr_device_names_regression(tmp_path: Path):
    """验证平启动流体压缩机零注入不假收敛锁定，且电侧 summary 模式回填坏数据真实设备名。"""
    from lfcore.gas_lf import GasPowerFlowCalc
    from model.gas_model import load_gas_network_from_e_file
    from secore.gas_se import GasStateEstimator

    # 1. 平启动气网 + RATIO 压缩机 + 纯零注入节点：不得在首两步因等压奇点大导数提前假收敛锁死在 0.1
    gas_e = tmp_path / "gas_cmp_zi.e"
    gas_m = tmp_path / "gas_cmp_zi.meas"
    gas_e.write_text(
        "\n".join(
            [
                "<GasMedium>",
                "@ density compressibility molar_mass temperature flow_factor",
                "# 0.78 0.96 0.017 288.15 1.0",
                "</GasMedium>",
                "<GasNode>",
                "@ idx name pressure run_stat",
                "# 1 gn_1 20.0 1",
                "# 2 gn_2 19.8 1",
                "# 3 gn_zi 19.6 1",
                "# 4 gn_4 23.0 1",
                "# 5 gn_dead_zi 19.6 1",
                "</GasNode>",
                "<GasSource>",
                "@ idx name node control_type pressure_set flow_set alpha flow_min flow_max run_stat",
                "# 1 gsrc_1 1 PRESSURE 20.0 0.0 1.0 0.0 500.0 1",
                "</GasSource>",
                "<GasLoad>",
                "@ idx name node flow_set run_stat",
                "# 1 gld_2 2 1.2 1",
                "# 2 gld_4 4 2.5 1",
                "</GasLoad>",
                "<GasPipe>",
                "@ idx name i_node j_node conductance run_stat",
                "# 1 gp_1_2 1 2 60.0 1",
                "# 2 gp_2_3 2 3 60.0 1",
                "# 3 gp_2_5 2 5 60.0 1",
                "</GasPipe>",
                "<GasCompressor>",
                "@ idx name i_node j_node control_type ratio flow_set run_stat",
                "# 1 gcmp_1 3 4 RATIO 1.18 0.0 1",
                "</GasCompressor>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    lf_g = GasPowerFlowCalc(load_gas_network_from_e_file(str(gas_e)), parameters=LF_PARAMS)
    lf_g.prepare()
    assert lf_g.run() == 0
    gas_m.write_text(
        "\n".join(
            [
                "<Measurement>",
                "@ idx name dev_type dev_name meas_type weight valid value status",
                f"# 1 m1 GasNode gn_1 PRESSURE 400.0 1 {float(lf_g.pressure[0]):.6f} 0",
                f"# 2 m2 GasNode gn_2 PRESSURE 400.0 1 {float(lf_g.pressure[1]):.6f} 0",
                f"# 3 m3 GasNode gn_4 PRESSURE 400.0 1 {float(lf_g.pressure[3]):.6f} 0",
                f"# 4 m4 GasNode gn_dead_zi PRESSURE 400.0 1 {float(lf_g.pressure[4]) * 0.96:.6f} 0",
                f"# 5 m5 GasPipe gp_1_2 FLOW_FROM 100.0 1 {float(lf_g.edge_flow[0]):.6f} 0",
                f"# 6 m6 GasCompressor gcmp_1 FLOW_FROM 100.0 1 {float(lf_g.edge_flow[3]):.6f} 0",
                "</Measurement>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    est_g = GasStateEstimator(load_gas_network_from_e_file(str(gas_e)), str(gas_m), parameters=SE_PARAMS, flat_start=True)
    assert est_g.run(remove_bad_data=True, verbose=False) == 0
    _, flow_g, _ = est_g._flow_state_arrays(est_g.result.x, need_derivative=False)
    nb_g = np.asarray(est_g.network.incidence @ flow_g, dtype=np.float64)
    assert abs(float(nb_g[2])) < 1e-4
    assert abs(float(nb_g[4])) < 1e-4

    # 2. 验证电侧 summary 模式剔除坏数据后回填真实设备名称而非 'pos:k'
    ac_e, ac_m = _generate_ac_case(8, tmp_path, inject_bad=True)
    est_ac = ACStateEstimator(e_file=ac_e, meas_file=ac_m, parameters=SE_PARAMS, flat_start=True)
    se_res = est_ac.run(result_mode="summary", remove_bad_data=True, skip_bad_data=False, verbose=False)
    assert se_res is not None
    assert len(est_ac.removed_bad_data) >= 1
    for item in est_ac.removed_bad_data:
        assert item.measurement.device_name
        assert not str(item.measurement.device_name).startswith("pos:")


def test_me_hydro_high_potential_and_mixed_z_zi_alm_and_dirty_warm_regression(tmp_path: Path):
    """验证电氢耦合高压势跨量级收敛、畸变热启动抗粗差回退与高低阻混联电侧零注入 ALM 精修。"""
    from model.meas_type import DEVICE_TYPE_DCPowerBalance

    # 1. 电氢耦合高压势跨数量级（u_0=25 -> u* > 4000）：不应因静态尺度步长限幅锁死
    me_e = tmp_path / "me_hydro.e"
    me_m = tmp_path / "me_hydro.meas"
    me_e.write_text(
        "\n".join(
            [
                "<Model>",
                "@ p_base u_unit p_unit i_unit",
                "# 100.0 kV MW kA",
                "</Model>",
                "<ACNode>",
                "@ idx name vbase voltage angle isl run_stat",
                "# 1 bus_1 110.0 110.0 0.0 1 1",
                "# 2 bus_2 110.0 109.5 -0.8 1 1",
                "</ACNode>",
                "<ACBranch>",
                "@ idx name i_node j_node r x b run_stat",
                "# 1 br_1 1 2 0.005 0.030 0.002 1",
                "</ACBranch>",
                "<ACGenerator>",
                "@ idx name node control_type p_set q_set v_set alpha run_stat",
                "# 1 gen_1 1 SLACK 0.0 0.0 110.0 1.0 1",
                "</ACGenerator>",
                "<ACLoad>",
                "@ idx name node pbase pv0 pv1 pv2 qbase qv0 qv1 qv2 run_stat",
                "# 1 load_1 2 1.80 1.0 0.0 0.0 0.40 1.0 0.0 0.0 1",
                "</ACLoad>",
                "<HydroMedium>",
                "@ density compressibility molar_mass temperature flow_factor",
                "# 0.08375 1.0 0.002016 288.15 1.0",
                "</HydroMedium>",
                "<HydroNode>",
                "@ idx name pressure run_stat",
                "# 1 hy_1 5.0 1",
                "# 2 hy_2 5.0 1",
                "# 3 hy_zi 5.0 1",
                "# 4 hy_4 5.0 1",
                "</HydroNode>",
                "<HydroSource>",
                "@ idx name node control_type pressure_set flow_set alpha flow_min flow_max run_stat",
                "# 1 hysrc_1 1 PRESSURE 5.0 0.0 1.0 0.0 2000.0 1",
                "# 2 hysrc_2 2 FLOW 5.0 1.0 1.0 0.0 2000.0 1",
                "</HydroSource>",
                "<HydroLoad>",
                "@ idx name node flow_set run_stat",
                "# 1 hyld_4 4 2.0 1",
                "</HydroLoad>",
                "<HydroPipe>",
                "@ idx name i_node j_node conductance run_stat",
                "# 1 hyp_1 1 3 4.0 1",
                "# 2 hyp_2 2 3 4.0 1",
                "# 3 hyp_3 3 4 4.0 1",
                "</HydroPipe>",
                "<AcE2Hydro>",
                "@ idx name idx_ac_load_t1 idx_hydro_source_t2 control_type e2h_coeff run_stat",
                "# 1 e2h_1 1 2 P 0.50 1",
                "</AcE2Hydro>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    hc = HybridPowerFlowCalc.from_file_fast(me_e, parameters=LF_PARAMS, verbose=False)
    hc.prepare()
    assert hc.run(result_mode="array") == 0
    fc = hc.fluid_calcs["hydro"]
    ab, abr = hc.ac_calc.result["bus"], hc.ac_calc.result["branch"]
    me_m.write_text(
        "\n".join(
            [
                "<Measurement>",
                "@ idx name dev_type dev_name meas_type weight valid value status",
                f"# 1 m1 ACNode bus_1 V 100.0 1 {float(ab[0, 2] * ab[0, 1]):.6f} 0",
                f"# 2 m2 ACNode bus_2 V 100.0 1 {float(ab[1, 2] * ab[1, 1]):.6f} 0",
                f"# 3 m3 ACBranch br_1 P_FROM 100.0 1 {float(abr[0, 7] * 100.0):.6f} 0",
                f"# 4 m4 ACBranch br_1 Q_FROM 100.0 1 {float(abr[0, 8] * 100.0):.6f} 0",
                f"# 5 m5 HydroNode hy_1 PRESSURE 100.0 1 {float(fc.pressure[0]):.6f} 0",
                f"# 6 m6 HydroNode hy_2 PRESSURE 100.0 1 {float(fc.pressure[1]):.6f} 0",
                f"# 7 m7 HydroNode hy_4 PRESSURE 100.0 1 {float(fc.pressure[3]):.6f} 0",
                f"# 8 m8 HydroPipe hyp_1 FLOW_FROM 25.0 1 {float(fc.edge_flow[0]):.6f} 0",
                f"# 9 m9 HydroPipe hyp_3 FLOW_FROM 25.0 1 {float(fc.edge_flow[2]):.6f} 0",
                "</Measurement>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    est_me = HybridStateEstimator(me_e, me_m, parameters=SE_PARAMS, flat_start=True)
    est_me.run(result_mode="summary", remove_bad_data=True, skip_bad_data=False, verbose=False)
    assert est_me.multi_energy_result.converged
    assert est_me.estimate_result.iterations <= 35

    # 2. 高低阻混联直流电网（r=0.0005 与 r=0.05）+ 高权重残差牵拉下纯零注入残差应 < 5e-5
    dc_e = tmp_path / "dc_mixed_zi.e"
    dc_m = tmp_path / "dc_mixed_zi.meas"
    dc_e.write_text(
        "\n".join(
            [
                "<Model>",
                "@ p_base u_unit p_unit i_unit",
                "# 100.0 kV MW kA",
                "</Model>",
                "<DCNode>",
                "@ idx name vbase voltage isl run_stat",
                "# 1 dcb_1 100.0 100.0 1 1",
                "# 2 dcb_zi 100.0 100.0 1 1",
                "# 3 dcb_3 100.0 100.0 1 1",
                "# 4 dcb_4 100.0 100.0 1 1",
                "</DCNode>",
                "<DCBranch>",
                "@ idx name i_node j_node r run_stat",
                "# 1 dcbr_1 1 2 0.0005 1",
                "# 2 dcbr_2 2 3 0.0500 1",
                "# 3 dcbr_3 3 4 0.0500 1",
                "</DCBranch>",
                "<DCGenerator>",
                "@ idx name node control_type p_set v_set run_stat",
                "# 1 dcg_1 1 V 0.0 100.0 1",
                "</DCGenerator>",
                "<DCLoad>",
                "@ idx name node pbase pv0 pv1 pv2 run_stat",
                "# 1 dcld_3 3 5.0 1.0 0.0 0.0 1",
                "# 2 dcld_4 4 4.0 1.0 0.0 0.0 1",
                "</DCLoad>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    lf_dc = DCPowerFlowCalc(build_dc_ppc_from_e_file(dc_e), parameters=LF_PARAMS, keep_node_objects=False, verbose=False)
    lf_dc.prepare()
    assert lf_dc.run(result_mode="array") == 0
    db, dbr = lf_dc.result["bus"], lf_dc.result["branch"]
    dc_m.write_text(
        "\n".join(
            [
                "<Measurement>",
                "@ idx name dev_type dev_name meas_type weight valid value status",
                f"# 1 m1 DCNode dcb_1 V 100.0 1 {float(db[0, 2] * 100.0):.6f} 0",
                f"# 2 m2 DCNode dcb_3 V 10.0 1 {float(db[2, 2] * 100.0):.6f} 0",
                f"# 3 m3 DCNode dcb_4 V 10.0 1 {float(db[3, 2] * 100.0):.6f} 0",
                f"# 4 m4 DCBranch dcbr_1 P_FROM 5000.0 1 {float(dbr[0, 5] * 100.0) + 18.0:.6f} 0",
                f"# 5 m5 DCBranch dcbr_2 P_FROM 5000.0 1 {float(dbr[1, 5] * 100.0) - 15.0:.6f} 0",
                f"# 6 m6 DCBranch dcbr_3 P_FROM 20.0 1 {float(dbr[2, 5] * 100.0):.6f} 0",
                "</Measurement>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    est_dc = DCStateEstimator(dc_e, dc_m, parameters=SE_PARAMS, flat_start=True)
    est_dc.run(result_mode="summary", remove_bad_data=False, skip_bad_data=True, verbose=False)
    res_dc = est_dc.estimate_result
    assert res_dc.converged
    zi_m_dc = res_dc.measurement_table.device_type_code == DEVICE_TYPE_DCPowerBalance
    assert float(np.max(np.abs(res_dc.residual[zi_m_dc]))) < 5.0e-5


def test_anderson_rolling_window_and_gas_compressor_zi_bridge_regression(tmp_path: Path):
    """验证 Anderson 小步滚动窗口不卡死旧子空间，且气网压缩机在大压差粗差与紧零注入下经温和桥接快速收敛。"""
    from lfcore.gas_lf import GasPowerFlowCalc
    from model.gas_model import load_gas_network_from_e_file
    from secore.gas_se import GasStateEstimator
    from secore.se_math import AndersonAccelerator

    # 1. 验证 AndersonAccelerator 在小步外推 (step_norm <= 0.02) 采纳后重置 _slow_streak，使滚动窗口持续扩充至 m 维
    aa = AndersonAccelerator(m=5, min_slow_streak=3)
    A = np.diag([0.985, 0.975, 0.960, 0.940])
    x_cur = np.array([1.0e-3, -8.0e-4, 6.0e-4, -5.0e-4], dtype=np.float64)
    prev_step_inf = np.inf
    accepted_count = 0
    for it in range(1, 18):
        x_nxt = A @ x_cur
        cur_inf = float(np.max(np.abs(x_nxt - x_cur)))
        ratio = (cur_inf / prev_step_inf) if np.isfinite(prev_step_inf) and prev_step_inf > 0.0 else 0.98
        prev_step_inf = cur_inf
        # 微阻尼微调 (< 5e-5) 不应误清空切空间窗口
        cand = aa.update_and_propose(x_cur, x_nxt, step_ratio=ratio, damping=1.8e-5 + 1.0e-7 * it, allow_propose=True)
        if cand is not None and float(np.linalg.norm(cand)) < float(np.linalg.norm(x_nxt)):
            jump = float(np.max(np.abs(cand - x_nxt)))
            assert jump <= 0.02
            aa.on_accepted(step_norm=jump)
            assert aa._slow_streak == 0
            x_cur = cand
            prev_step_inf = np.inf
            accepted_count += 1
        else:
            x_cur = x_nxt
    assert accepted_count >= 2
    assert len(aa._df_hist) >= 3
    assert float(np.max(np.abs(x_cur))) < 1.0e-10

    # 2. 验证平启动气网 + RATIO 压缩机 + 高电导管道邻接压力粗差下温和零注入桥接快速收敛
    gas_e = tmp_path / "gas_cmp_bridge.e"
    gas_m = tmp_path / "gas_cmp_bridge.meas"
    gas_e.write_text(
        "\n".join(
            [
                "<GasMedium>",
                "@ density compressibility molar_mass temperature flow_factor",
                "# 0.78 0.96 0.017 288.15 1.0",
                "</GasMedium>",
                "<GasNode>",
                "@ idx name pressure run_stat",
                "# 1 gn_1 26.0 1",
                "# 2 gn_zi_in 25.8 1",
                "# 3 gn_zi_out 31.5 1",
                "# 4 gn_4 31.2 1",
                "# 5 gn_5 25.7 1",
                "</GasNode>",
                "<GasSource>",
                "@ idx name node control_type pressure_set flow_set alpha flow_min flow_max run_stat",
                "# 1 gsrc_1 1 PRESSURE 26.0 0.0 1.0 0.0 500.0 1",
                "</GasSource>",
                "<GasLoad>",
                "@ idx name node flow_set run_stat",
                "# 1 gld_4 4 5.5 1",
                "# 2 gld_5 5 2.0 1",
                "</GasLoad>",
                "<GasPipe>",
                "@ idx name i_node j_node conductance run_stat",
                "# 1 gp_1_2 1 2 85.0 1",
                "# 2 gp_2_5 2 5 95.0 1",
                "# 3 gp_3_4 3 4 80.0 1",
                "</GasPipe>",
                "<GasCompressor>",
                "@ idx name i_node j_node control_type ratio flow_set run_stat",
                "# 1 gcmp_1 2 3 RATIO 1.22 0.0 1",
                "</GasCompressor>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    lf_g = GasPowerFlowCalc(load_gas_network_from_e_file(str(gas_e)), parameters=LF_PARAMS)
    lf_g.prepare()
    assert lf_g.run() == 0
    # 在节点 5 注入大幅压力粗差 (+30%) 并对压缩机给较低流量权重，复现软阶段奇异导数压低零注入权重后的大流量失衡场景
    gas_m.write_text(
        "\n".join(
            [
                "<Measurement>",
                "@ idx name dev_type dev_name meas_type weight valid value status",
                f"# 1 m1 GasNode gn_1 PRESSURE 400.0 1 {float(lf_g.pressure[0]):.6f} 0",
                f"# 2 m2 GasNode gn_zi_in PRESSURE 2500.0 1 {float(lf_g.pressure[1]):.6f} 0",
                f"# 3 m3 GasNode gn_zi_out PRESSURE 100.0 1 {float(lf_g.pressure[2]):.6f} 0",
                f"# 4 m4 GasNode gn_4 PRESSURE 200.0 1 {float(lf_g.pressure[3]):.6f} 0",
                f"# 5 m5 GasNode gn_5 PRESSURE 200.0 1 {float(lf_g.pressure[4]) * 1.30:.6f} 0",
                f"# 6 m6 GasPipe gp_1_2 FLOW_FROM 400.0 1 {float(lf_g.edge_flow[0]):.6f} 0",
                f"# 7 m7 GasPipe gp_2_5 FLOW_FROM 400.0 1 {float(lf_g.edge_flow[1]):.6f} 0",
                f"# 8 m8 GasPipe gp_3_4 FLOW_FROM 200.0 1 {float(lf_g.edge_flow[2]):.6f} 0",
                f"# 9 m9 GasCompressor gcmp_1 FLOW_FROM 20.0 1 {float(lf_g.edge_flow[3]):.6f} 0",
                "</Measurement>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    est_g = GasStateEstimator(
        load_gas_network_from_e_file(str(gas_e)),
        str(gas_m),
        parameters=SE_PARAMS.with_overrides(max_iter=100),
        flat_start=True,
    )
    assert est_g.run(remove_bad_data=True, verbose=False) == 0
    assert est_g.result.converged
    assert est_g.result.iterations <= 40
    _, flow_g, _ = est_g._flow_state_arrays(est_g.result.x, need_derivative=False)
    nb_g = np.asarray(est_g.network.incidence @ flow_g, dtype=np.float64)
    assert abs(float(nb_g[1])) < 1e-4
    assert abs(float(nb_g[2])) < 1e-4


def test_full_kirchhoff_alm_and_robust_adaptive_bdr_caps_regression(tmp_path: Path):
    """验证全有效基尔霍夫功率/换流器损耗守恒终末 ALM 精修与鲁棒 MAD 坏数据弹性配额。"""
    from model.meas_type import (
        DEVICE_TYPE_ACPowerBalance,
        DEVICE_TYPE_DCACConverter,
        DEVICE_TYPE_DCPowerBalance,
        MEAS_TYPE_P_LOSS_BALANCE,
    )
    from secore.se_math import compute_robust_outlier_norm_floor

    # 1. 参数配额与鲁棒 MAD 门槛测试
    assert algorithm_parameters.resolve_adaptive_bad_data_caps(100) == (12, 2)
    assert algorithm_parameters.resolve_adaptive_bad_data_caps(2000) == (240, 30)
    assert algorithm_parameters.resolve_adaptive_bad_data_caps(2000, max_remove=5, max_remove_per_round=2) == (5, 2)
    assert algorithm_parameters.resolve_adaptive_bad_data_caps(2000, param_max_remove=6) == (6, 6)

    rng_m = np.random.default_rng(202612)
    w_unit = np.full(120, 100.0, dtype=np.float64)
    r_low_bg = rng_m.normal(0.0, 0.08, size=120)
    r_high_bg = rng_m.normal(0.0, 0.45, size=120)
    fl_low = compute_robust_outlier_norm_floor(r_low_bg, w_unit, 3.0, n_state=30)
    fl_high = compute_robust_outlier_norm_floor(r_high_bg, w_unit, 3.0, n_state=30)
    assert 5.5 <= fl_low <= 7.5
    assert fl_high >= 15.0

    # 2. 含显式负荷/发电机状态与换流器的 Hybrid 混联网络：全有效守恒行残差均应闭合至 < 5e-5
    hyb_e, hyb_m = _generate_hybrid_case(8, 4, tmp_path)
    m_lines = hyb_m.read_text(encoding="utf-8").splitlines()
    # 删掉部分母线负荷侧支路量测制造盲区显式负荷状态，并叠加偏置牵拉
    kept = []
    dropped = 0
    for ln in m_lines:
        if ln.startswith("#") and (" P_FROM " in ln or " Q_FROM " in ln) and dropped < 4:
            parts = ln.split()
            parts[7] = "0"
            ln = " ".join(parts)
            dropped += 1
        elif ln.startswith("#") and " ACBranch " in ln and " P_TO " in ln:
            parts = ln.split()
            parts[8] = f"{float(parts[8]) + 65.0:.4f}"
            ln = " ".join(parts)
        kept.append(ln)
    hyb_m.write_text("\n".join(kept) + "\n", encoding="utf-8")
    est_h = HybridStateEstimator(
        hyb_e,
        hyb_m,
        parameters=SE_PARAMS.with_overrides(max_iter=100, max_remove=None),
        flat_start=True,
    )
    est_h.run(result_mode="summary", remove_bad_data=True, skip_bad_data=False, verbose=False)
    res_h = est_h.estimate_result
    assert res_h.converged
    tbl_h = res_h.measurement_table
    dt_h = np.asarray(tbl_h.device_type_code, dtype=np.int16)
    mt_h = np.asarray(tbl_h.meas_type_code, dtype=np.int16)
    val_h = np.asarray(tbl_h.valid, dtype=bool) & (np.asarray(tbl_h.weight, dtype=np.float64) > 0.0)
    cons_h = val_h & (
        np.isin(dt_h, (DEVICE_TYPE_ACPowerBalance, DEVICE_TYPE_DCPowerBalance))
        | ((dt_h == DEVICE_TYPE_DCACConverter) & (mt_h == MEAS_TYPE_P_LOSS_BALANCE))
    )
    assert np.any(cons_h)
    assert float(np.max(np.abs(res_h.residual[cons_h]))) < 5.0e-5

    # 3. 全自动模式 (max_remove=None) 下注入多个中等幅度粗差（突破常规 0.5%=1 个名额且 |r_N| < 15）应全部识别剔除
    ac_dir = tmp_path / "ac_multi_bad"
    ac_dir.mkdir(parents=True, exist_ok=True)
    ac_e, ac_m = _generate_ac_case(16, ac_dir, seed=2066, inject_bad=False)
    ac_lines = ac_m.read_text(encoding="utf-8").splitlines()
    injected_ids = set()
    p_from_seen = 0
    out_ac_lines = []
    for ln in ac_lines:
        if ln.startswith("#") and " ACBranch " in ln and " P_FROM " in ln:
            p_from_seen += 1
            if p_from_seen in (2, 6, 11, 16):
                parts = ln.split()
                injected_ids.add(int(parts[1]))
                parts[6] = "25.0"
                parts[8] = f"{float(parts[8]) + 185.0:.6f}"
                ln = " ".join(parts)
        out_ac_lines.append(ln)
    assert len(injected_ids) == 4
    ac_m.write_text("\n".join(out_ac_lines) + "\n", encoding="utf-8")
    est_ac = ACStateEstimator(
        ac_e,
        ac_m,
        parameters=SE_PARAMS.with_overrides(max_iter=80, max_remove=None),
        flat_start=True,
    )
    est_ac.run(result_mode="summary", remove_bad_data=True, skip_bad_data=False, verbose=False)
    assert est_ac.estimate_result.converged
    rem_ids = {int(it.measurement.idx) for it in (est_ac.removed_bad_data or ())}
    assert rem_ids == injected_ids


def test_large_scale_no_cholmod_superlu_leverage_pseudo_masking_and_dc_alm_regression(tmp_path: Path):
    """验证第六轮超大规模无 CHOLMOD 随机投影精确杠杆率、高权重伪量测配对粗差反遮蔽与单域 DC 终末 ALM 精修。"""
    from scipy.sparse import csc_matrix, csr_matrix, diags
    from model.meas_type import DEVICE_TYPE_DCPowerBalance
    from secore.se_math import (
        NormalEquationSolver,
        compute_normalized_residuals_for_bad_data,
        measurement_leverage_for_bad_data,
        unmask_pseudo_paired_gross_errors,
    )

    # 1. 验证伪量测配额与自适应坏数据配额的大规模弹性伸缩及显式覆盖契约
    assert algorithm_parameters.resolve_effective_pseudo_cap(50, 80000, explicit_override=False) == 120000
    assert algorithm_parameters.resolve_effective_pseudo_cap(50, 80000, explicit_override=True) == 50
    assert algorithm_parameters.resolve_effective_pseudo_cap(0, 80000, explicit_override=False) == 0
    tot_150k, rnd_150k = algorithm_parameters.resolve_adaptive_bad_data_caps(150000)
    assert tot_150k == 33000
    assert rnd_150k == 6000

    # 2. 验证 n_state=1400 (>1024) 稀疏系统下 SuperLU 因子复用 + 伪量测配对高杠杆粗差 (h_ii=0.999998) 精确检出
    n_st = 1400
    rows_i, cols_j, vals_v = [], [], []
    w_list, z_true_list, is_pseudo_list = [], [], []
    # 前 1399 个状态各有 2 条常规测量支撑
    for c in range(n_st - 1):
        for k_rep in range(2):
            r_id = len(w_list)
            rows_i.append(r_id)
            cols_j.append(c)
            vals_v.append(1.0)
            w_list.append(100.0 if k_rep == 0 else 25.0)
            z_true_list.append(1.0)
            is_pseudo_list.append(False)
    # 最后一个盲区状态 c = 1399：1 条超高权重真实粗差测点 (w=5000) + 1 条低权靶向伪量测 (w=0.01)
    bad_real_row = len(w_list)
    rows_i.append(bad_real_row)
    cols_j.append(n_st - 1)
    vals_v.append(1.0)
    w_list.append(5000.0)
    z_true_list.append(65.0)  # 注入 +65 p.u. 巨型粗差
    is_pseudo_list.append(False)

    pseudo_pair_row = len(w_list)
    rows_i.append(pseudo_pair_row)
    cols_j.append(n_st - 1)
    vals_v.append(1.0)
    w_list.append(0.01)
    z_true_list.append(0.0)
    is_pseudo_list.append(True)

    m_tot = len(w_list)
    H_sp = csr_matrix((np.asarray(vals_v, dtype=np.float64), (rows_i, cols_j)), shape=(m_tot, n_st))
    w_vec = np.asarray(w_list, dtype=np.float64)
    z_vec = np.asarray(z_true_list, dtype=np.float64)
    prot_vec = np.asarray(is_pseudo_list, dtype=bool)
    gain_sp = (H_sp.T @ diags(w_vec) @ H_sp).tocsc()
    rhs_sp = np.asarray(H_sp.T @ (w_vec * z_vec), dtype=np.float64)

    ne_solver = NormalEquationSolver(assume_fixed_pattern=True)
    x_hat, _ = ne_solver.solve(gain_sp, rhs_sp, return_factor_diag=False)
    res_vec = z_vec - np.asarray(H_sp @ x_hat, dtype=np.float64)
    # 未补偿杠杆时粗差自身加权残差仅 ~0.009，远低于阈值 3.0
    assert float(abs(res_vec[bad_real_row]) * np.sqrt(w_vec[bad_real_row])) < 0.02

    lev_est = measurement_leverage_for_bad_data(
        H_sp,
        gain_sp,
        linear_factor=ne_solver.last_linear_factor,
        weights=w_vec,
        residual=res_vec,
        is_pseudo=prot_vec,
        dense_state_limit=500,  # 强制走无 CHOLMOD 大规模随机投影 + 双通道精确回代路径
    )
    assert lev_est is not None
    exact_h_bad = 1.0 / (5000.0 + 0.01)
    assert lev_est[bad_real_row] == pytest.approx(exact_h_bad, rel=1e-9)
    norm_res, crit_mask = compute_normalized_residuals_for_bad_data(
        res_vec, w_vec, lev_est, is_pseudo=prot_vec
    )
    unmasked = unmask_pseudo_paired_gross_errors(
        H_sp, res_vec, w_vec, lev_est, norm_res, crit_mask, is_pseudo=prot_vec
    )
    assert int(bad_real_row) in set(unmasked.tolist())
    assert not bool(crit_mask[bad_real_row])
    assert float(norm_res[bad_real_row]) == pytest.approx(0.1 * 65.0 * np.sqrt(5000.0 / 5000.01), rel=1e-5)
    assert float(norm_res[bad_real_row]) > 6.0

    # 3. 验证单域 DC 含盲区与功率粗差牵拉时终末 ALM 将 DCPowerBalance 守恒残差闭合至 < 5e-5
    dc_dir = tmp_path / "dc_alm_zi"
    dc_dir.mkdir(parents=True, exist_ok=True)
    dc_e, dc_m = _generate_dc_case(12, dc_dir, seed=2088, inject_bad=False)
    dc_lines = dc_m.read_text(encoding="utf-8").splitlines()
    out_dc = []
    dropped_dc = 0
    for ln in dc_lines:
        if ln.startswith("#") and " DCBranch " in ln and " P_FROM " in ln and dropped_dc < 4:
            parts = ln.split()
            parts[7] = "0"
            ln = " ".join(parts)
            dropped_dc += 1
        elif ln.startswith("#") and " DCBranch " in ln and " P_TO " in ln:
            parts = ln.split()
            parts[6] = "2500.0"
            parts[8] = f"{float(parts[8]) + 45.0:.4f}"
            ln = " ".join(parts)
        out_dc.append(ln)
    dc_m.write_text("\n".join(out_dc) + "\n", encoding="utf-8")
    est_dc = DCStateEstimator(
        dc_e,
        dc_m,
        parameters=SE_PARAMS.with_overrides(max_iter=80, max_remove=None),
        flat_start=True,
    )
    est_dc.run(result_mode="summary", remove_bad_data=True, skip_bad_data=False, verbose=False)
    res_dc = est_dc.estimate_result
    assert res_dc.converged
    tbl_dc = res_dc.measurement_table
    bal_dc = (np.asarray(tbl_dc.device_type_code, dtype=np.int16) == DEVICE_TYPE_DCPowerBalance) & np.asarray(tbl_dc.valid, dtype=bool)
    if np.any(bal_dc):
        assert float(np.max(np.abs(res_dc.residual[bal_dc]))) < 5.0e-5

    # 4. 验证多能联合估计合并量测表严格保留原始 .meas 真实量测 idx（含 valid=0 跳号场景下 removed_bad_data.idx 精准对齐）
    root_dir = Path(__file__).resolve().parents[1]
    me_e = root_dir / "data" / "hybrid_ac_gas" / "hybrid_ac_gas.e"
    me_m = root_dir / "data" / "hybrid_ac_gas" / "hybrid_ac_gas.meas"
    if me_e.exists() and me_m.exists():
        me_dir = tmp_path / "me_idx_preserve"
        me_dir.mkdir(parents=True, exist_ok=True)
        dst_e = me_dir / "case.e"
        dst_m = me_dir / "case.meas"
        dst_e.write_text(me_e.read_text(encoding="utf-8"), encoding="utf-8")
        raw_me_lines = me_m.read_text(encoding="utf-8").splitlines()
        mod_lines = []
        corrupted_idx = None
        dropped_first = False
        for ln in raw_me_lines:
            if ln.startswith("#"):
                ps = ln.split()
                if not dropped_first and len(ps) >= 9 and ps[7] == "1":
                    ps[7] = "0"  # 制造首个有效测点跳号缺口，检验后续测点 idx 是否被错误顺移重编
                    dropped_first = True
                    ln = " ".join(ps)
                elif corrupted_idx is None and len(ps) >= 9 and ps[7] == "1" and "GasPipe" in ps[3]:
                    corrupted_idx = int(ps[1])
                    ps[6] = "400.0"
                    ps[8] = f"{float(ps[8]) + 250.0:.4f}"
                    ln = " ".join(ps)
            mod_lines.append(ln)
        dst_m.write_text("\n".join(mod_lines) + "\n", encoding="utf-8")
        if corrupted_idx is not None:
            me_est = HybridStateEstimator(
                dst_e,
                dst_m,
                parameters=SE_PARAMS.with_overrides(max_iter=60, max_remove=10, bad_threshold=3.0),
                flat_start=True,
            )
            me_est.run(result_mode="summary", remove_bad_data=True, skip_bad_data=False, verbose=False)
            me_tbl = me_est._multi_energy_measurement_table
            assert int(np.unique(me_tbl.idx).size) == int(me_tbl.idx.size)
            rem_ids = {int(it.measurement.idx) for it in me_est.removed_bad_data}
            assert corrupted_idx in rem_ids


def test_steam_lf_decoupled_warmup_and_multi_energy_prefilter_idx_isolation(tmp_path: Path) -> None:
    """验证蒸汽网潮流水热解耦热启动收敛及多能耦合预过滤 idx 隔离与统计计数准确性。"""
    from lfcore.steam_lf import SteamPowerFlowCalc
    from model.steam_model import load_steam_network_from_e_file

    # 1. 构造多级分支蒸汽管网（节点初始比焓偏离源点且下游初值压降平坦），验证水热解耦热启动一次精确收敛
    n_steam = 300
    s_lines = [
        "<Model>",
        "@ p_base u_unit p_unit i_unit",
        "# 100.0 kV MW kA",
        "</Model>",
        "<SteamMedium>",
        "@ idx name rho cp t_ref h_ref t_amb h_amb h_fw",
        "# 1 steam_med 4.5 2.1 220.0 2800.0 20.0 100.0 420.0",
        "</SteamMedium>",
        "<SteamNode>",
        "@ idx name p_init h_init isl run_stat",
    ]
    for i in range(1, n_steam + 1):
        s_lines.append(f"# {i} snode_{i} 12.0 2650.0 1 1")
    s_lines += [
        "</SteamNode>",
        "<SteamSource>",
        "@ idx name node ctrl p_set q_set h_set q_min q_max alpha run_stat",
        "# 1 ssrc_1 1 PRESSURE 16.0 0.0 3050.0 -5000.0 5000.0 1.0 1",
        "</SteamSource>",
        "<SteamLoad>",
        "@ idx name node q_set h_cond run_stat",
    ]
    for k in range(2, n_steam + 1, 3):
        s_lines.append(f"# {k} sload_{k} {k} 0.45 420.0 1")
    s_lines += [
        "</SteamLoad>",
        "<SteamPipe>",
        "@ idx name i_node j_node r heat_loss q_min q_max run_stat",
    ]
    for i in range(2, n_steam + 1):
        par = (i - 2) // 4 + 1
        s_lines.append(f"# {i - 1} spipe_{i - 1} {par} {i} 0.015 0.002 -2000.0 2000.0 1")
    s_lines.append("</SteamPipe>")
    steam_e = tmp_path / "steam_300.e"
    steam_e.write_text("\n".join(s_lines) + "\n", encoding="utf-8")
    s_net = load_steam_network_from_e_file(str(steam_e))
    s_lf = SteamPowerFlowCalc(s_net, parameters=LF_PARAMS, result_mode="array")
    rc_s = s_lf.run()
    assert rc_s == 0 and s_lf.converged
    assert float(s_lf.normF) < 1.0e-6

    # 2. 验证多能耦合末尾预过滤探针被剔除后，伪量测合成 idx 不复用被剔除探针 idx，且 prefiltered_measurement_count 准确
    root_dir = Path(__file__).resolve().parents[1]
    me_e = root_dir / "data" / "hybrid_ac_gas" / "hybrid_ac_gas.e"
    me_m = root_dir / "data" / "hybrid_ac_gas" / "hybrid_ac_gas.meas"
    if me_e.exists() and me_m.exists():
        pf_dir = tmp_path / "me_pf_iso"
        pf_dir.mkdir(parents=True, exist_ok=True)
        dst_e = pf_dir / "case.e"
        dst_m = pf_dir / "case.meas"
        dst_e.write_text(me_e.read_text(encoding="utf-8"), encoding="utf-8")
        raw_lines = me_m.read_text(encoding="utf-8").splitlines()
        out_lines = []
        max_orig_id = 0
        blinded = 0
        for ln in raw_lines:
            if ln.startswith("#"):
                ps = ln.split()
                if len(ps) >= 9:
                    max_orig_id = max(max_orig_id, int(ps[1]))
                    if blinded < 3 and ps[7] == "1" and ps[3] in ("ACNode", "GasNode"):
                        ps[7] = "0"
                        blinded += 1
                        ln = " ".join(ps)
            if ln.strip() == "</Measurement>":
                probe_ids = [max_orig_id + 1, max_orig_id + 2, max_orig_id + 3]
                out_lines.append(f"# {probe_ids[0]} pf_abn ACNode NONEXIST_BUS V 100.0 1 1.0 2")
                out_lines.append(f"# {probe_ids[1]} pf_vhi ACNode NONEXIST_BUS V 100.0 1 999999.0 0")
                out_lines.append(f"# {probe_ids[2]} pf_gas GasNode NONEXIST_GNODE PRESSURE 100.0 1 -50.0 0")
            out_lines.append(ln)
        dst_m.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
        est_me = HybridStateEstimator(
            dst_e,
            dst_m,
            parameters=SE_PARAMS.with_overrides(max_iter=60, max_remove=10),
            flat_start=True,
        )
        se_res_me = est_me.run(result_mode="summary", remove_bad_data=True, skip_bad_data=False, verbose=False)
        assert se_res_me is not None
        active_ids_me = set(np.asarray(est_me._multi_energy_measurement_table.idx, dtype=np.int64).tolist())
        for pid in probe_ids:
            assert pid not in active_ids_me, f"Prefiltered probe idx={pid} collided with synthetic pseudo idx"
        assert int(se_res_me.statistics.prefiltered_measurement_count) >= 3 + blinded


def test_fluid_two_stage_zi_low_pressure_bdr_and_ac_corrupted_warmstart(tmp_path):
    """验证流体两阶段零注入紧闭合与低压粗差防误回滚，以及交流畸变热启动 BDR 前向初值净化零误删。"""
    from lfcore.gas_lf import GasPowerFlowCalc
    from model.gas_model import load_gas_network_from_e_file
    from secore.gas_se import GasStateEstimator

    # 1. 构造含盲零注入汇流节点与深幅低压粗差（0.22 * p_true）的气网，验证 BDR 不因 Huber 预热切换误回滚且终末 ALM 精确闭合
    rng = np.random.default_rng(20261128)
    n_gas = 40
    g_lines = [
        "<GasMedium>",
        "@ density compressibility molar_mass temperature flow_factor",
        "# 0.8 1.0 0.018 288.15 1.0",
        "</GasMedium>",
        "<GasNode>",
        "@ idx name pressure run_stat",
    ]
    for i in range(1, n_gas + 1):
        g_lines.append(f"# {i} gnode_{i} {12.0 - 0.03 * i:.4f} 1")
    g_lines += [
        "</GasNode>",
        "<GasSource>",
        "@ idx name node control_type pressure_set flow_set alpha flow_min flow_max run_stat",
        "# 1 gsrc_1 1 PRESSURE 12.0 0.0 1.0 0.0 50.0 1",
        "</GasSource>",
        "<GasLoad>",
        "@ idx name node flow_set run_stat",
    ]
    load_nodes = [k for k in range(4, n_gas + 1) if k % 3 == 0]
    for lid, nd in enumerate(load_nodes, start=1):
        g_lines.append(f"# {lid} gload_{lid} {nd} 0.12 1")
    g_lines += [
        "</GasLoad>",
        "<GasPipe>",
        "@ idx name i_node j_node conductance run_stat",
    ]
    for pid in range(2, n_gas + 1):
        par = (pid - 2) // 3 + 1
        g_lines.append(f"# {pid - 1} gpipe_{pid - 1} {par} {pid} 1.5 1")
    g_lines.append("</GasPipe>")
    gas_e = tmp_path / "gas_round8.e"
    gas_e.write_text("\n".join(g_lines) + "\n", encoding="utf-8")

    net0 = load_gas_network_from_e_file(str(gas_e))
    lf_g = GasPowerFlowCalc(net0, parameters=LF_PARAMS)
    lf_g.prepare()
    assert lf_g.run() == 0
    p_true = np.asarray(lf_g.pressure, dtype=np.float64).copy()
    flow_true = np.asarray(lf_g.edge_flow, dtype=np.float64).copy()

    # 构造带冗余与盲零注入节点的量测，注入 2 条粗差：节点 9 深幅低压粗差与支路大流量粗差
    m_lines = ["<Measurement>", "@ idx name dev_type dev_name meas_type weight valid value"]
    mid = 1
    bad_low_p_idx = None
    bad_flow_idx = None
    for i in range(1, n_gas + 1):
        # 让部分纯零注入中间节点无直接压力测点，依赖零注入方程与邻域流量可观测
        if i not in load_nodes and i > 1 and i % 4 == 2:
            continue
        val_p = float(p_true[i - 1]) * (1.0 + float(rng.normal(0.0, 0.002)))
        if i == 9:
            val_p = 0.42 * float(p_true[i - 1])
            bad_low_p_idx = mid
        m_lines.append(f"# {mid} gm_{mid} GasNode gnode_{i} PRESSURE 100.0 1 {val_p:.6f}")
        mid += 1
    for pid in range(2, n_gas + 1):
        e_idx = pid - 2
        chd = int(net0.edge_j[e_idx])
        fl = float(flow_true[e_idx])
        val_f = fl * (1.0 + float(rng.normal(0.0, 0.005)))
        if pid == 3:
            val_f = fl - 3.5
            bad_flow_idx = mid
        m_lines.append(f"# {mid} gm_{mid} GasPipe gpipe_{pid - 1} FLOW_FROM 100.0 1 {val_f:.6f}")
        mid += 1
        m_lines.append(f"# {mid} gm_{mid} GasPipe gpipe_{pid - 1} PRESSURE_TO 100.0 1 {float(p_true[chd]):.6f}")
        mid += 1
    m_lines.append("</Measurement>")
    gas_m = tmp_path / "gas_round8.meas"
    gas_m.write_text("\n".join(m_lines) + "\n", encoding="utf-8")

    est_g = GasStateEstimator(
        load_gas_network_from_e_file(str(gas_e)),
        str(gas_m),
        parameters=SE_PARAMS.with_overrides(max_iter=80, bad_threshold=4.0),
        flat_start=True,
    )
    res_g, rem_g = est_g.estimate_with_bad_data_removal(threshold=4.0, max_remove=10)
    assert res_g.converged
    rem_g_ids = {int(it.measurement.idx) for it in rem_g}
    assert bad_low_p_idx in rem_g_ids and bad_flow_idx in rem_g_ids
    _, flow_est_g, _ = est_g._flow_state_arrays(res_g.x, need_derivative=False)
    f_ref_g = max(float(np.max(np.abs(flow_est_g))), 1.0)
    node_bal_g = np.asarray(est_g.network.incidence @ flow_est_g, dtype=np.float64)
    zi_pos_g = [k - 1 for k in range(2, n_gas + 1) if k not in load_nodes]
    assert float(np.max(np.abs(node_bal_g[zi_pos_g]))) / f_ref_g < 1.0e-4

    # 2. 验证交流电网严重畸变热启动（flat_start=False）叠加坏数据时，前向初值净化直接切换至平启动且不误删正常测点
    ac_e, ac_m = _generate_ac_case(30, tmp_path)
    est_ac = ACStateEstimator(
        str(ac_e),
        str(ac_m),
        parameters=SE_PARAMS.with_overrides(max_iter=60, bad_threshold=4.0),
        flat_start=False,
        auto_prepare=False,
    )
    est_ac.prepare()
    # 向初值电压与相角注入严重随机畸变，并向第 1 条支路功率量测注入单条坏数据
    est_ac.file_voltage = np.clip(est_ac.file_voltage * rng.uniform(0.76, 1.26, size=est_ac.file_voltage.size), 0.72, 1.30)
    est_ac.file_theta = est_ac.file_theta + rng.uniform(-22.0, 22.0, size=est_ac.file_theta.size)
    tbl_ac = est_ac.active_measurements.table
    br_p_pos = int(np.flatnonzero(np.asarray(tbl_ac.weight) > 1.0)[0])
    bad_ac_idx = int(tbl_ac.idx[br_p_pos])
    tbl_ac.value[br_p_pos] += 50.0 * max(abs(float(tbl_ac.value[br_p_pos])), 10.0)

    res_ac, rem_ac = est_ac.estimate_with_bad_data_removal(threshold=4.0, max_remove=15)
    assert res_ac.converged
    rem_ac_ids = {int(it.measurement.idx) for it in rem_ac}
    assert bad_ac_idx in rem_ac_ids
    assert len(rem_ac_ids - {bad_ac_idx}) == 0


def test_hydro_large_pinned_solver_unlock_and_interior_floor(tmp_path):
    """验证 n_state >= 500 时贴墙约化求解器在任意低阻尼下不锁死及 600 节点高盲区高噪管网快速收敛。"""
    from scipy.sparse import csc_matrix
    from lfcore.hydro_lf import HydroPowerFlowCalc
    from model.hydro_model import load_hydro_network_from_e_file
    from secore.hydro_se import HydroStateEstimator
    from secore.se_math import solve_box_pinned_normal_equations

    # 1. 直接验证 n_state = 600 >= 500 时 solve_box_pinned_normal_equations 在 beta=0.0 与 beta=0.1 下均正常返回有限解
    n_st = 600
    rows_a, cols_a, vals_a = [], [], []
    col_id = 0
    for i in range(n_st):
        rows_a.append(i)
        cols_a.append(col_id)
        vals_a.append(2.0)
        col_id += 1
        if i + 1 < n_st:
            rows_a.extend([i, i + 1])
            cols_a.extend([col_id, col_id])
            vals_a.extend([1.0, -1.0])
            col_id += 1
    A_op = csc_matrix((vals_a, (rows_a, cols_a)), shape=(n_st, col_id), dtype=np.float64)
    rhs_p = np.ones(n_st, dtype=np.float64)
    pin_cols = np.asarray([5, 120, 480], dtype=np.intp)
    pin_cache = {}
    try:
        for beta_chk in (0.0, 1.0e-3, 0.5):
            dx_p, ok_p = solve_box_pinned_normal_equations(
                A_op, None, rhs_p, pin_cols, damping=beta_chk, solver_cache=pin_cache
            )
            assert ok_p and dx_p.size == n_st and np.all(np.isfinite(dx_p))
            assert np.all(dx_p[pin_cols] == 0.0)
    finally:
        ps = pin_cache.get("solver")
        if ps is not None and hasattr(ps, "_reset_pardiso"):
            ps._reset_pardiso()

    # 2. 构造 600 节点高管导 Hydro 网络（超过 55% 盲区 + 12% 噪声 + 粗差），验证内点缓冲与低阻尼二阶收敛
    rng = np.random.default_rng(20261129)
    n_hy = 600
    p0 = 22.0
    h_lines = [
        "<HydroMedium>",
        "@ density compressibility molar_mass temperature flow_factor",
        "# 0.08375 1.0 0.002016 288.15 1.0",
        "</HydroMedium>",
        "<HydroNode>",
        "@ idx name pressure pressure_min pressure_max run_stat",
    ]
    for i in range(1, n_hy + 1):
        h_lines.append(f"# {i} hyn_{i} {p0:.3f} 2.0 35.0 1")
    h_lines += [
        "</HydroNode>",
        "<HydroSource>",
        "@ idx name node control_type pressure_set flow_set alpha flow_min flow_max run_stat",
        f"# 1 hysrc_1 1 PRESSURE {p0:.3f} 0.0 1.0 -9999.0 9999.0 1",
        f"# 2 hysrc_2 150 PRESSURE {p0 + 0.15:.3f} 0.0 1.0 -9999.0 9999.0 1",
        f"# 3 hysrc_3 300 PRESSURE {p0 + 0.10:.3f} 0.0 1.0 -9999.0 9999.0 1",
        "</HydroSource>",
        "<HydroLoad>",
        "@ idx name node flow_set run_stat",
    ]
    zi_set = set(range(2, n_hy + 1, 3)) - {150, 300}
    load_list = [i for i in range(2, n_hy + 1) if (i not in zi_set and i not in {150, 300})]
    for k, nd in enumerate(load_list, start=1):
        h_lines.append(f"# {k} hyld_{k} {nd} 0.03 1")
    h_lines += [
        "</HydroLoad>",
        "<HydroPipe>",
        "@ idx name i_node j_node conductance run_stat",
    ]
    for pid in range(2, n_hy + 1):
        par = (pid - 2) // 4 + 1
        h_lines.append(f"# {pid - 1} hyp_{pid - 1} {par} {pid} 85.0 1")
    h_lines.append("</HydroPipe>")
    hy_e = tmp_path / "hydro_600.e"
    hy_e.write_text("\n".join(h_lines) + "\n", encoding="utf-8")

    net_lf = load_hydro_network_from_e_file(str(hy_e))
    lf_hy = HydroPowerFlowCalc(net_lf, parameters=LF_PARAMS.with_overrides(tol=1e-6, max_iter=80))
    lf_hy.prepare()
    assert lf_hy.run() == 0
    p_arr = np.asarray(lf_hy.pressure, dtype=np.float64)
    f_arr = np.asarray(lf_hy.edge_flow, dtype=np.float64)

    m_lines = ["<Measurement>", "@ idx name dev_type dev_name meas_type weight valid value"]
    mid = 1
    for i in range(1, n_hy + 1):
        vld = 1 if (i == 1 or rng.random() > 0.56) else 0
        vp = float(p_arr[i - 1]) * (1.0 + float(rng.normal(0.0, 0.06)))
        if i == 25 and vld == 1:
            vp = 0.35 * float(p_arr[i - 1])
        m_lines.append(f"# {mid} hm_{mid} HydroNode hyn_{i} PRESSURE 100.0 {vld} {vp:.5f}")
        mid += 1
    for e_i in range(n_hy - 1):
        vld = 1 if rng.random() > 0.55 else 0
        vf = float(f_arr[e_i]) * (1.0 + float(rng.normal(0.0, 0.06)))
        m_lines.append(f"# {mid} hm_{mid} HydroPipe hyp_{e_i + 1} FLOW_FROM 25.0 {vld} {vf:.5f}")
        mid += 1
    m_lines.append("</Measurement>")
    hy_m = tmp_path / "hydro_600.meas"
    hy_m.write_text("\n".join(m_lines) + "\n", encoding="utf-8")

    est_hy = HydroStateEstimator(
        load_hydro_network_from_e_file(str(hy_e)),
        str(hy_m),
        parameters=SE_PARAMS.with_overrides(max_iter=80, bad_threshold=4.0),
        flat_start=True,
    )
    res_hy, _ = est_hy.estimate_with_bad_data_removal(threshold=4.0)
    assert res_hy.converged and res_hy.iterations < 75
    _, fl_hy, _ = est_hy._flow_state_arrays(res_hy.x, need_derivative=False)
    f_ref_hy = max(float(np.max(np.abs(fl_hy))), 1.0)
    nb_hy = np.asarray(est_hy.network.incidence @ fl_hy, dtype=np.float64)
    zi_pos_hy = [nd_i - 1 for nd_i in sorted(zi_set)]
    assert float(np.max(np.abs(nb_hy[zi_pos_hy]))) / f_ref_hy < 1.0e-4












