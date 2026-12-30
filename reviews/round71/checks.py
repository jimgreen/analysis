"""Round 71. Run explicitly with python -m pytest -q reviews/round71/checks.py."""
from pathlib import Path
import sys

import numpy as np
import pytest

from cacore.hybrid_ca import run_hybrid_ca
from mcpcore.service import _default_lf_parameters, run_state_estimation
from secore.hybrid_se import HybridStateEstimator

original_path = sys.path.copy()
try:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
    from test_round71_reference_and_topology import (
        DC, write_model,
        test_ac_bdr_keeps_accurate_slack_voltage, test_dc_ref_follows_weight,
        test_empty_healthy_interval_gives_no_reference, test_reference_invariant_to_common_weight_scale,
        test_shunt_conductance_needs_real_power_even_without_acload, test_generated_measurements_match_slack_setpoint,
    )
    from test_round72_lf_export_and_frequency import (
        test_mat_roundtrip_keeps_charging_on_bypassed_line, test_all_offline_mat_export_handles_empty_network,
        test_previous_evaluation_survives_next_call, test_short_disturbance_energy,
    )
    import test_round70_dc_ghost_ref_and_heat_second_law as heat_cases
    import test_water_network_lf_se as water_cases
finally:
    sys.path[:] = original_path


@pytest.fixture
def water(tmp_path):
    path = write_model(tmp_path, water_cases.WATER_ONLY_E)
    z = path.with_suffix(".meas")
    z.write_text("""<Measurement>
@ idx name dev_type dev_name meas_type value weight valid
# 1 m_1 WaterNode wn_1 PRESSURE 5.00000000 1000 1
# 2 m_2 WaterNode wn_2 PRESSURE 4.80859375 1000 1
# 3 m_3 WaterNode wn_3 PRESSURE 5.10859375 1000 1
# 4 m_4 WaterNode wn_4 PRESSURE 4.84129677 1000 1
# 5 m_5 WaterPipe wp_1_2 FLOW 3.50000000 100 1
# 6 m_6 WaterPipe wp_2_4 FLOW -1.08503859 100 1
# 7 m_7 WaterPipe wp_3_4 FLOW 2.58503859 100 1
# 8 m_8 WaterPump wpump_1 FLOW 4.58503859 100 1
# 99 disabled WaterNode wn_1 PRESSURE 5.0 1000 0
</Measurement>
""", encoding="utf8")
    return path, z


@pytest.mark.parametrize("native", [True, False])
def test_prefilter_details_match_count(water, native):
    if native:
        net = water_cases.load_water_network_from_e_file(water[0])
        se = water_cases.WaterStateEstimator(net, water[1], parameters=water_cases._se_params())
        assert se.run() == 0
    else:
        se = HybridStateEstimator(*water, parameters=water_cases._se_params())
        se.run(result_mode="full")
        assert se.converged
    assert se.se_result.statistics.prefiltered_measurement_count == 1
    assert [(r.idx, r.reason) for r in se.se_result.prefiltered_measurements] == [(99, "invalid")]


@pytest.mark.parametrize("field", ["exported_e_file", "statistics", "electric_estimate"])
def test_water_only_service_result(water, tmp_path, field):
    path, z = water
    out = tmp_path / "water_out.e"
    r = run_state_estimation(model_text=path.read_text(encoding="utf8"), meas_text=z.read_text(encoding="utf8"),
                             remove_bad_data=False, output_e_file=str(out))
    assert r["converged"]
    if field == "exported_e_file":
        assert r[field] and out.is_file() and out.stat().st_size > 0
    elif field == "statistics":
        assert r[field] is not None
    else:
        assert r[field] is None


def test_heat_removed_residual_is_measurement_minus_estimate():
    case = heat_cases.BENCH_ROOT / "heat_net/sw_heat_488/scenarios/sc2_light_reverse"
    path, z = case / "model.e", case / "model.meas_4"
    if not (path.is_file() and z.is_file()):
        pytest.skip("External sw_heat_488 case unavailable")
    se = HybridStateEstimator(path, z, parameters=heat_cases._make_strict_params(True))
    se.run(remove_bad_data=True)
    assert se.converged
    mismatch = {b.measurement.idx: (b.measured_value - b.estimated_value, b.residual)
                for b in se.removed_bad_data if abs(b.measured_value - b.estimated_value - b.residual) > 1e-6}
    assert not mismatch, mismatch


@pytest.mark.parametrize("explicit_zero", [False, True])
def test_n1_covers_equivalent_zero_line(tmp_path, explicit_zero):
    """Coverage comparison. Whether to scan dedicated zero ties needs a product decision."""
    raw = DC.replace("0.05", "0.0")
    if explicit_zero:
        raw = raw.replace("DCBranch", "DCZeroBranch").replace(" r run_stat", " run_stat")
        raw = raw.replace("br1 1 2 0.0 1", "br1 1 2 1")
    limits = tmp_path / "limits.calmt"
    limits.write_text("<DCNode>\n@ idx name v_min v_max\n# 2 n2 9 11\n</DCNode>\n", encoding="utf8")
    base, outages = run_hybrid_ca(write_model(tmp_path, raw), limits, tmp_path / "n0", tmp_path / "n1",
                                   tmp_path / "info", parameters=_default_lf_parameters())
    assert not base
    assert any(r.risk_source.endswith(".br1") and r.risk_type == "负荷损失" and r.risk_value == 5 for r in outages)
