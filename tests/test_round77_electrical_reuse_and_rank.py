"""Regression checks for reused power-flow inputs and electrical observability."""
import numpy as np
import pytest
from scipy.sparse import eye

from lfcore.hybrid_lf import HybridPowerFlowCalc, _read_lf_network_from_file
from mcpcore.service import _default_lf_parameters
from secore.ac_se import ACStateEstimator
from secore.dc_se import DCStateEstimator
from secore.hybrid_se import HybridStateEstimator
from test_round71_reference_and_topology import AC, DC, write_model
from test_se_consistency import (
    SE_PARAMS, _generate_ac_case, _generate_dc_case, _generate_hybrid_case,
)


def make_calc(net):
    return HybridPowerFlowCalc(net, parameters=_default_lf_parameters(), verbose=False, result_mode="array")


@pytest.mark.parametrize("side,model", [("ac", AC), ("dc", DC)], ids=["ac", "dc"])
def test_repeated_source_changes_and_load_edit(tmp_path, side, model):
    net = _read_lf_network_from_file(write_model(tmp_path, model))
    calc = make_calc(net)
    ppc = net.ppc[side]
    col = ppc["gen_cols"]["run_stat"]
    initial_status = ppc["gen"][:, col].copy()
    assert calc.run() == 0
    ppc["load"][:, ppc["load_cols"]["pbase"]] *= 1.1
    for live in (False, True, False, True):
        ppc["gen"][:, col] = initial_status if live else 0
        assert calc.run() == 0 and calc.converged
        assert bool(calc.x.size) == live
        v = calc.result[side]["bus"][:, 2]
        if live:
            assert np.all(v > 0)
            reference = make_calc(net)
            assert reference.run() == 0
            np.testing.assert_allclose(v, reference.result[side]["bus"][:, 2], atol=1e-7)
        else:
            assert not v.any()
            assert not calc.result[side]["gen"][:, ppc["gen_cols"]["p"]].any()


@pytest.mark.parametrize("side,model", [("ac", AC), ("dc", DC)], ids=["ac", "dc"])
def test_source_reactivated_before_first_run(tmp_path, side, model):
    net = _read_lf_network_from_file(write_model(tmp_path, model))
    ppc = net.ppc[side]
    col = ppc["gen_cols"]["run_stat"]
    original = ppc["gen"][:, col].copy()
    ppc["gen"][:, col] = 0
    net.ppc.pop("_fresh_hybrid_topology", None)
    calc = make_calc(net)
    ppc["gen"][:, col] = original
    calc.prepare()
    assert calc.run() == 0
    assert np.all(calc.result[side]["bus"][:, 2] > 0)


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


@pytest.mark.parametrize("domain", ["ac", "dc", "hybrid"])
@pytest.mark.parametrize("with_gram", [False, True])
def test_proportional_rows_cannot_certify_observability(tmp_path, domain, with_gram):
    if domain == "hybrid":
        est = HybridStateEstimator(*_generate_hybrid_case(4, 4, tmp_path), parameters=SE_PARAMS)
    elif domain == "ac":
        est = ACStateEstimator(*_generate_ac_case(4, tmp_path), parameters=SE_PARAMS)
    else:
        est = DCStateEstimator(*_generate_dc_case(4, tmp_path), parameters=SE_PARAMS)
    est.prepare()
    n = est.n_state
    m = len(est.active_measurements)
    h = eye(m, n, format="lil")
    h[0, :2] = [1, 2]
    h[1, :2] = [-3, -6]
    h = h.tocsr()
    obs = est.observability_analysis(H=h, normal_matrix=(h.T @ h if with_gram else None))
    assert not obs.observable and obs.rank == n-1 and obs.deficiency == 1
    # A distinct information direction on the same sparsity pattern restores full rank.
    h[1, 1] = -5
    obs = est.observability_analysis(H=h, normal_matrix=(h.T @ h if with_gram else None))
    assert obs.observable and obs.rank == n

@pytest.mark.parametrize("scenario,measurement", [("sc2_light_reverse", 3), ("sc4_boundary_shift", 4)])
def test_pegase_terminal_balance_and_generator_optimum(scenario, measurement):
    from pathlib import Path
    from test_round65_v17_19_math_and_speed import _strict_params

    bench = Path(__file__).resolve().parents[2] / "se_benchmarks"
    base = bench / "ac_grid/case13659_pegase/scenarios" / scenario
    data = base / f"model.meas_{measurement}"
    if not data.is_file():
        pytest.skip("Requires PEGASE 13659 benchmarks")
    estimator = ACStateEstimator(base / "model.e", data, parameters=_strict_params(60))
    result = estimator.estimate()
    assert result.converged
    if measurement == 3:
        # Only the P measurement and a soft balance depend on this generator.
        i = list(estimator.state_labels).index("P_GEN:gen_11492")
        t = result.measurement_table
        for step in (-0.001, 0.001):
            trial = result.x.copy()
            trial[i] += step
            residual = t.value - estimator.evaluate(trial)
            assert 0.5 * np.dot(t.weight * residual, residual) >= result.objective - 1e-8
    assert result.projection_max_correction > 0
    assert result.projection_eq_error <= result.projection_eq_tolerance <= 1e-5


def test_projection_also_refits_free_load_and_voltage():
    from pathlib import Path
    from test_round65_v17_19_math_and_speed import _strict_params

    bench = Path(__file__).resolve().parents[2] / "se_benchmarks"
    base = bench / "ac_grid/case3375wp_polish/scenarios/sc4_boundary_shift"
    if not (base / "model.meas_4").is_file():
        pytest.skip("Requires case3375wp_polish benchmarks")
    est = ACStateEstimator(base / "model.e", base / "model.meas_4", parameters=_strict_params(60))
    r = est.estimate()
    assert r.converged and r.projection_eq_error <= 1e-5
    t = r.measurement_table
    for name, step in (("P_LOAD:load_3096", 1e-3), ("V:bus_3190", 1e-5)):
        i = list(est.state_labels).index(name)
        for delta in (-step, step):
            trial = r.x.copy()
            trial[i] += delta
            residual = t.value - est.evaluate(trial)
            assert 0.5 * np.dot(t.weight * residual, residual) >= r.objective - 1e-7, name


def test_mixed_subgrid_disconnect_and_restore(tmp_path):
    path, _ = _generate_hybrid_case(32, 32, tmp_path)
    net = _read_lf_network_from_file(path)
    calc = make_calc(net)
    for ac, dc, coupled in ((1, 1, 1), (1, 0, 0), (0, 1, 0), (0, 0, 0), (1, 1, 0), (1, 1, 1)):
        for side, status in (("ac", ac), ("dc", dc)):
            ppc = net.ppc[side]
            ppc["gen"][:, ppc["gen_cols"]["run_stat"]] = status
        net.ppc["dcac"][:, net.ppc["dcac_cols"]["run_stat"]] = coupled
        assert calc.run() == 0 and calc.N_dcac == coupled
        fresh = make_calc(net)
        assert fresh.run() == 0 and fresh.x.size == calc.x.size
        for side in ("ac", "dc"):
            np.testing.assert_allclose(calc.result[side]["bus"][:, 2],
                                       fresh.result[side]["bus"][:, 2], atol=1e-7)
