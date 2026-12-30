"""Explicit review checks. Run with pytest reviews/round76/checks.py, not by default."""
import numpy as np
import pytest

from lfcore.hybrid_lf import HybridPowerFlowCalc, _read_lf_network_from_file
from mcpcore.service import _default_lf_parameters
from model.meas_model import TableBackedMeasurementList
from model.ppc_topology import ensure_hybrid_ppc_topology
from projection import examine
from scan import ROOT
from secore.ac_se import ACStateEstimator
from secore.hybrid_se import HybridStateEstimator
from secore.se_array_plan import measurement_table_take
from test_round71_reference_and_topology import AC, DC, HEADER, write_model
from test_se_consistency import _generate_hybrid_case, SE_PARAMS


def make_calc(net):
    return HybridPowerFlowCalc(net, parameters=_default_lf_parameters(), verbose=False, result_mode="array")


@pytest.mark.parametrize("side,case", [
    ("ac", None), ("dc", None), ("ac", "case3375wp_polish"), ("dc", "dc_pegase2869")
])
def test_restore_source(tmp_path, side, case):
    if case is None:
        path = write_model(tmp_path, AC if side == "ac" else DC)
    else:
        path = ROOT / f"{side}_grid" / case / "model.e"
        if not path.is_file():
            pytest.skip(f"Requires {path}")
    net = _read_lf_network_from_file(path)
    ppc = net.ppc[side]
    col = ppc["gen_cols"]["run_stat"]
    status = ppc["gen"][:, col].copy()
    net.ppc.pop("_fresh_hybrid_topology", None)
    ppc["gen"][:, col] = 0
    ensure_hybrid_ppc_topology(net.ppc)
    reused = make_calc(net)
    assert reused.run() == 0 and reused.x.size == 0
    ppc["gen"][:, col] = status
    ensure_hybrid_ppc_topology(net.ppc)
    reused.prepare()
    code = reused.run()
    voltage = reused.result[side]["bus"][:, 2].copy()
    fresh = make_calc(net)
    assert fresh.run() == 0 and fresh.x.size > 0
    reference = fresh.result[side]["bus"][:, 2]
    assert np.any(reference > 0)
    assert code == 0 and reused.converged
    assert np.count_nonzero(voltage) == np.count_nonzero(reference)
    np.testing.assert_allclose(voltage, reference, atol=1e-6)


@pytest.mark.parametrize("side,model", [("ac", AC), ("dc", DC)], ids=["ac", "dc"])
def test_consistent_input_snapshot(tmp_path, side, model):
    net = _read_lf_network_from_file(write_model(tmp_path, model))
    ppc = net.ppc[side]
    col = ppc["gen_cols"]["p"]
    calc = make_calc(net)
    assert calc.run() == 0
    original = calc.result[side]["gen"][:, col].sum()
    ppc["gen"][:, ppc["gen_cols"]["run_stat"]] = 0
    ppc["load"][:, ppc["load_cols"]["pbase"]] *= 1.1
    ensure_hybrid_ppc_topology(net.ppc)
    calc.prepare()
    assert calc.run() == 0
    output = calc.result[side]["gen"][:, col].sum()
    fresh = make_calc(net)
    assert fresh.run() == 0
    updated = fresh.result[side]["gen"][:, col].sum()
    assert original > 0 and updated == 0
    # Either immutable input or complete refresh is coherent. A load-only
    # refresh solves a third state that was never requested.
    assert np.isclose(output, original) or np.isclose(output, updated), (original, output, updated)


@pytest.mark.parametrize("n", [4, 128])
def test_retire_infeasible_converter(tmp_path, n):
    path, _ = _generate_hybrid_case(n, n, tmp_path)
    model = path.read_text(encoding="utf8")

    def build(status):
        path.write_text(model + f"""
<DCDCConverter>
@ idx name i_node j_node i_control_type j_control_type v_set p_set r1 r2 run_stat
# 1 c1 1 2 P NONE 100.0 -80.0 0.0 1.0 {status}
</DCDCConverter>
""", encoding="utf8")
        return make_calc(_read_lf_network_from_file(path))

    reused = build(1)
    with pytest.warns(RuntimeWarning, match="DCDC loss equation infeasible"):
        assert reused.run() != 0
    assert "no real root" in reused.failure_reason
    dc = reused.dc_calc.ppc
    dc["dcdc"][0, dc["dcdc_cols"]["run_stat"]] = 0
    reused.prepare()
    code = reused.run()
    fresh = build(0)
    assert fresh.run() == 0 and fresh.converged
    assert reused.dc_calc.N_dcdc == fresh.dc_calc.N_dcdc == 0
    assert reused.normF < 1e-6 and fresh.normF < 1e-6
    assert code == 0 and reused.converged, reused.failure_reason


def star(path, n, independent):
    lines = [
        "<Model>", "@ p_base u_unit p_unit i_unit", "# 100.0 kV MW kA", "</Model>",
        "<ACNode>", "@ idx name vbase voltage angle isl run_stat",
    ]
    lines += [f"# {i} b{i} 110 110 0 1 1" for i in range(1, n + 2)]
    lines += ["</ACNode>", "<ACBranch>", "@ idx name i_node j_node r x b run_stat"]
    rows = ["# 1 m1 ACNode b1 V 100 1 110", "# 2 m2 ACGenerator g P_GEN 25 1 0",
            "# 3 m3 ACGenerator g Q_GEN 25 1 0"]
    for i in range(n):
        for j in (0, 1):
            b = i * 2 + 1 + j
            lines.append(f"# {b} line{b} 1 {i+2} 0.01 0.1 0 1")
            mt = "Q_FROM" if independent and j else "P_FROM"
            rows.append(f"# {b+3} m{b+3} ACBranch line{b} {mt} 25 1 0")
    lines += ["</ACBranch>", "<ACGenerator>",
              "@ idx name node control_type p_set q_set v_set alpha run_stat",
              "# 1 g 1 SLACK 0 0 110 1 1", "</ACGenerator>"]
    p = path / "star.e"
    z = p.with_suffix(".meas")
    p.write_text("\n".join(lines) + "\n", encoding="utf8")
    z.write_text(HEADER + "\n".join(rows) + "\n</Measurement>\n", encoding="utf8")
    return p, z


@pytest.mark.parametrize("cls", [ACStateEstimator, HybridStateEstimator])
@pytest.mark.parametrize("n", [2, 1024])
@pytest.mark.parametrize("independent", [True, False], ids=["P_Q", "P_P"])
def test_parallel_observability(tmp_path, cls, n, independent):
    a = cls(*star(tmp_path, n, independent), parameters=SE_PARAMS)
    a.prepare()
    x = a.initial_state()
    t = a.active_measurements.table
    raw = measurement_table_take(t, np.flatnonzero(t.idx <= 2*n+3))
    m = TableBackedMeasurementList(raw, normalized=True)
    H = a.jacobian_sparse(x, m).copy()
    H.eliminate_zeros()
    assert H.shape == (2*n+3, 2*n+2) and H[0].nnz == 0
    # Each leaf affects its own angle and voltage only. Check the 2 x 2 blocks
    # independently so the large example needs no dense rank decomposition.
    c = np.arange(n)
    r = 3 + 2*c
    assert H[3:].nnz == 4*n
    a11, a12 = np.asarray(H[r, c]).ravel(), np.asarray(H[r, c+n]).ravel()
    a21, a22 = np.asarray(H[r+1, c]).ravel(), np.asarray(H[r+1, c+n]).ravel()
    assert np.all(a11 != 0) and np.all(a12 != 0)
    assert np.linalg.matrix_rank(H[1:3, -2:].toarray()) == 2
    if independent:
        assert np.all(np.abs(a11*a22 - a12*a21) > 1e-3)
    else:
        assert (H[3::2] - H[4::2]).nnz == 0
    rank = 2 + n*(2 if independent else 1)
    if n <= 2:
        assert np.linalg.matrix_rank(H.toarray()) == rank
    obs = a.observability_analysis(x, m)
    if cls is ACStateEstimator:
        # Two distinct operating points with identical measured P for these
        # branches, because V*(cos(theta) + (x/r)*sin(theta)) = 1.
        y = x.copy()
        y[:n] = 0.01
        y[n:2*n] = 1 / (np.cos(0.01) + 10*np.sin(0.01))
        separation = np.max(np.abs(a.evaluate(x, m) - a.evaluate(y, m)))
        if independent:
            assert separation > 0.9
        else:
            assert separation < 1e-12
        starts = [a.estimate(measurements=m, x0=z) for z in (x, y)]
        if independent:
            assert all(s.converged for s in starts)
            assert np.max(np.abs(starts[0].x - starts[1].x)) < 1e-5
        elif all(s.converged and s.observability.observable for s in starts):
            difference = np.max(np.abs(starts[0].x - starts[1].x))
            assert difference < 1e-5, "Two distinct exact fits both certified observable"
    assert obs.rank == rank
    assert bool(obs.observable) == independent


def project(case, scenario, num):
    path = ROOT / "ac_grid" / case / "scenarios" / scenario / "model.e"
    if not path.with_suffix(f".meas_{num}").is_file():
        pytest.skip(f"Requires benchmark {case}/{scenario}")
    result = examine(path, num)
    assert result["calls"] > 0 and "eq_after" in result, "Terminal projection not observed"
    return result


@pytest.mark.parametrize("case,scenario,num", [
    ("case13659_pegase", "sc2_light_reverse", 3),
    ("activsg10k", "sc4_boundary_shift", 4),
])
def test_projection_free_coordinate(case, scenario, num):
    result = project(case, scenario, num)
    assert result["eq_change"] < 1e-10
    # Review threshold for a material feasible decrease, not a product setting.
    assert not result["converged"] or result["drop"] <= 1e-6 * max(1, result["cost"]), result["step"]


def test_projection_target():
    result = project("case13659_pegase", "sc4_boundary_shift", 4)
    # A quality target for this review. The projector can currently be best-effort.
    assert not result["converged"] or result["eq_after"] <= result["eq_tolerance"]
