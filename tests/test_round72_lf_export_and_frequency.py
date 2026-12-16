"""MATPOWER 母线合并、调频事件分步和公开潮流接口的回归测试。"""
import numpy as np
import pytest

from lfcore.ac_lf import ACPowerFlowCalc
from lfcore.dc_lf import DCPowerFlowCalc
from lfcore.hybrid_lf import HybridPowerFlowCalc, _read_lf_network_from_file
from mcpcore.service import _default_lf_parameters
from model.ac_array_model import (
    BUS_COLS, GEN_COLS, MP_BS, MP_GS, build_ac_ppc_from_e_file, build_ac_ppc_from_mat_file,
    build_matpower_ppc_from_ac_ppc, save_ac_ppc_to_mat_file,
)
from model.ppc_topology import build_dc_ppc_with_topology_from_e_file
from simu.primary_frequency_response import (
    DieselGovernor, Disturbance, GridFormingStorage, SystemFrequencyModel, simulate_primary_frequency_response,
)
from test_round71_reference_and_topology import AC, DC, solve_ac, write_model
from test_se_consistency import _generate_hybrid_case


@pytest.mark.parametrize("charging", ["0.000", "0.010"])
def test_mat_roundtrip_keeps_charging_on_bypassed_line(tmp_path, charging):
    text = AC.replace("0.008 0.030 0.010", f"0.008 0.030 {charging}") + """<ACSwitch>
@ idx name i_node j_node closed_status_set closed_status run_stat
# 1 sw12 1 2 1 1 1
</ACSwitch>
"""
    ppc = build_ac_ppc_from_e_file(write_model(tmp_path, text))
    before = solve_ac(ppc)["gen"][0, GEN_COLS["q"]]
    file = tmp_path / "roundtrip.mat"
    save_ac_ppc_to_mat_file(ppc, file)
    after = solve_ac(build_ac_ppc_from_mat_file(file))["gen"][0, GEN_COLS["q"]]
    assert after == pytest.approx(before, abs=1e-7)


def test_all_offline_mat_export_handles_empty_network(tmp_path):
    ppc = build_ac_ppc_from_e_file(write_model(tmp_path, AC))
    ppc["bus"][:, BUS_COLS["run_stat"]] = 0
    try:
        mp = build_matpower_ppc_from_ac_ppc(ppc)
    except ValueError:
        return  # An explicit rejection is also reasonable.
    assert len(mp["bus"]) == 0


@pytest.mark.parametrize("kind", ["ac", "dc", "hybrid"])
@pytest.mark.parametrize("method", ["get_f", "get_jacobi"])
def test_previous_evaluation_survives_next_call(tmp_path, kind, method):
    path = write_model(tmp_path, DC if kind == "dc" else AC)
    cls, read = {
        "ac": (ACPowerFlowCalc, build_ac_ppc_from_e_file),
        "dc": (DCPowerFlowCalc, build_dc_ppc_with_topology_from_e_file),
        "hybrid": (HybridPowerFlowCalc, _read_lf_network_from_file),
    }[kind]
    calc = cls(read(path), parameters=_default_lf_parameters(), verbose=False)
    calc.prepare()
    h = np.zeros_like(calc.x)
    h[0] = 1e-5
    evaluate = getattr(calc, method)
    first = evaluate(calc.x + h)
    held = first.data if method == "get_jacobi" else first
    snapshot = held.copy()
    evaluate(calc.x - h)
    assert np.array_equal(held, snapshot), np.max(abs(held - snapshot))


@pytest.mark.parametrize("step", [0.1, 1.0])
def test_short_disturbance_energy(step):
    result = simulate_primary_frequency_response(
        system=SystemFrequencyModel(), disturbance=Disturbance(0.2, 1.0, 0.4), duration_s=2.0, dt_s=step,
    )
    assert result.final_frequency_hz == pytest.approx(49.875)


SWITCH = """<ACSwitch>
@ idx name i_node j_node closed_status_set closed_status run_stat
# 1 sw12 1 2 1 1 1
</ACSwitch>
"""


@pytest.mark.parametrize("closed, expected", [(1, 0.007), (0, 0.0)])
def test_parallel_charging_is_accumulated_once_for_active_lines(tmp_path, closed, expected):
    more = """# 5 br_5 2 1 0.01 0.05 -0.003 1
# 6 br_6 1 2 0.01 0.05 0.080 0
"""
    text = AC.replace("</ACBranch>", more + "</ACBranch>") + SWITCH.replace("1 2 1 1 1", f"1 2 {closed} {closed} 1")
    ppc = build_ac_ppc_from_e_file(write_model(tmp_path, text))
    mp = build_matpower_ppc_from_ac_ppc(ppc)
    assert mp["bus"][0, MP_BS] == pytest.approx(expected * mp["baseMVA"])
    assert len(mp["branch"]) == (3 if closed else 5)


@pytest.mark.parametrize("tap,shift", [(1.0, 0.0), (1.05, 0.0), (1.0, 8.0), (0.97, -4.0)])
def test_collapsed_transformer_preserves_admittance_and_slack_pq(tmp_path, tap, shift):
    text = AC + SWITCH + f"""<ACTransformer>
@ idx name i_node j_node r x gt bt tap shift run_stat
# 1 tr 1 2 0.01 0.08 0.001 -0.002 {tap} {shift} 1
</ACTransformer>
"""
    ppc = build_ac_ppc_from_e_file(write_model(tmp_path, text))
    mp = build_matpower_ppc_from_ac_ppc(ppc)
    # 两端电压相同时，表中四个导纳元素之和应全部留在合并后的母线上。
    y = 1 / complex(0.01, 0.08)
    t = tap * np.exp(1j * np.deg2rad(shift))
    shunt = (y + complex(0.001, -0.002)) / tap**2 - y / t - y / t.conjugate() + y + 0.010j
    np.testing.assert_allclose(mp["bus"][0, [MP_GS, MP_BS]], [shunt.real * 100, shunt.imag * 100], atol=1e-10)
    file = tmp_path / "transformer.mat"
    save_ac_ppc_to_mat_file(ppc, file)
    cols = [GEN_COLS["p"], GEN_COLS["q"]]
    before = solve_ac(ppc)["gen"][0, cols]
    after = solve_ac(build_ac_ppc_from_mat_file(file))["gen"][0, cols]
    np.testing.assert_allclose(after, before, atol=1e-7)


def test_collapsed_three_winding_arm_preserves_series_losses(tmp_path):
    text = AC + SWITCH + """<ACThreeWindingTransformer>
@ idx name i_node j_node k_node i_r i_x j_r j_x k_r k_x i_tap j_tap k_tap run_stat
# 1 tr3 1 2 3 0 0 0.01 0.08 0.02 0.10 1.05 0.98 1.0 1
</ACThreeWindingTransformer>
"""
    ppc = build_ac_ppc_from_e_file(write_model(tmp_path, text))
    mp = build_matpower_ppc_from_ac_ppc(ppc)
    shunt = (1 / 1.05 - 1 / 0.98)**2 / complex(0.01, 0.08) + 0.010j
    np.testing.assert_allclose(mp["bus"][0, [MP_GS, MP_BS]], [shunt.real * 100, shunt.imag * 100], atol=1e-10)


@pytest.mark.parametrize("start,end,duration,overlap", [
    (0.2, 1.4, 2.0, 1.2), (0.25, None, 1.75, 1.5), (0.3, 0.7, 0.45, 0.15),
    (0.9, 0.9, 2.0, 0.0), (2.0, None, 2.0, 0.0), (0.0, 0.4, 1.0, 0.4),
])
def test_disturbance_exact_overlap_and_sampling(start, end, duration, overlap):
    result = simulate_primary_frequency_response(
        system=SystemFrequencyModel(), disturbance=Disturbance(start, 1.0, end), duration_s=duration, dt_s=1.0,
    )
    assert result.time_s == [*np.arange(0, duration, 1.0), duration]
    assert result.final_frequency_hz == pytest.approx(50 - overlap / 1.6)
    assert result.power_deficit_mw == [float(start <= t and (end is None or t < end)) for t in result.time_s]


def test_substep_updates_governor_storage_and_extrema():
    args = dict(
        system=SystemFrequencyModel(damping_mw_per_hz=0.8), disturbance=Disturbance(0.25, 1.0, 0.5),
        duration_s=0.75, diesel=DieselGovernor(1.0, 3.0, 0.2, 0.4),
        storage=GridFormingStorage(1.0, 1.0, 4.0, inertia_mw_s_per_hz=0.1, energy_mwh=0.05),
    )
    coarse = simulate_primary_frequency_response(dt_s=1.0, **args)
    aligned = simulate_primary_frequency_response(dt_s=0.25, **args)
    assert coarse.time_s == [0.0, 0.75]
    for key in ("frequency_hz", "storage_power_mw", "diesel_power_mw", "storage_soc"):
        assert getattr(coarse, key)[-1] == pytest.approx(getattr(aligned, key)[-1], abs=1e-12)
    for key in ("nadir_hz", "nadir_time_s", "max_diesel_power_mw", "max_storage_power_mw"):
        assert getattr(coarse, key) == pytest.approx(getattr(aligned, key), abs=1e-12)


def test_dc_public_finite_difference_can_hold_both_evaluations(tmp_path):
    path = write_model(tmp_path, DC)
    calc = DCPowerFlowCalc(build_dc_ppc_with_topology_from_e_file(path), parameters=_default_lf_parameters(), verbose=False)
    calc.prepare()
    h = np.array([1e-5, 0.0])
    derivative = (calc.get_f(calc.x + h) - calc.get_f(calc.x - h)) / (2 * h[0])
    np.testing.assert_allclose(derivative, [-20.0, 1.0], atol=1e-8)


def test_coupled_hybrid_public_results_own_their_storage(tmp_path):
    path, _ = _generate_hybrid_case(4, 4, tmp_path)
    calc = HybridPowerFlowCalc.from_file_fast(path, parameters=_default_lf_parameters(), verbose=False)
    calc.prepare()
    f = calc.get_f(calc.x)
    jac = calc.get_jacobi(calc.x)
    f0, jac0 = f.copy(), jac.copy()
    f[:] = 123
    jac.data[:] = 456
    f2 = calc.get_f(calc.x)
    jac2 = calc.get_jacobi(calc.x)
    assert not np.shares_memory(f, f2)
    for key in ("data", "indices", "indptr"):
        assert not np.shares_memory(getattr(jac, key), getattr(jac2, key))
    np.testing.assert_allclose(f2, f0)
    np.testing.assert_allclose(jac2.toarray(), jac0.toarray())


def test_frequency_service_downsampling_includes_off_grid_nadir():
    from mcpcore.service import simulate_frequency_response

    result = simulate_frequency_response(
        system={"damping_mw_per_hz": 1.0},
        disturbance={"start_s": 0.2, "deficit_mw": 1.0, "end_s": 0.4},
        dt_s=1.0, duration_s=2.0, max_points=3,
    )
    assert result["summary"]["nadir_time_s"] == pytest.approx(0.4)
    assert result["series"]["time_s"] == pytest.approx([0.0, 0.4, 2.0])
    assert result["series"]["frequency_hz"][1] == pytest.approx(50 - 0.2 / 1.8)
