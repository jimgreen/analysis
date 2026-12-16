"""参考母线、孤岛判定和潮流量测基准的跨入口回归。"""
from pathlib import Path

import numpy as np
import pytest

from lfcore.ac_lf import ACPowerFlowCalc
from lfcore.hybrid_lf import HybridPowerFlowCalc, _read_lf_network_from_file
from mcpcore.service import _default_lf_parameters, _default_se_parameters
from model.ac_array_model import BRANCH_COLS, BUS_COLS, build_ac_ppc_from_e_file
from model.hybrid_model import HybridPowerNetwork
from model.ppc_topology import build_ac_ppc_with_topology_from_e_file
from secore.hybrid_se import HybridStateEstimator
from secore.se_math import select_island_fixed_voltage_reference_buses as select_ref
import test_mcp_server as mcp_cases
import test_se_consistency as se_cases

AC = mcp_cases.SAMPLE_AC4_MODEL_TEXT
DC = """<PowerBase>
@ idx p_base u_unit p_unit i_unit
# 1 10 kV MW kA
</PowerBase>
<DCNode>
@ idx name vbase voltage run_stat
# 1 n1 10 10 1
# 2 n2 10 10 1
</DCNode>
<DCGenerator>
@ idx name node control_type p_set v_set run_stat
# 1 g1 1 V 0 10 1
</DCGenerator>
<DCLoad>
@ idx name node pbase pv0 pv1 pv2 run_stat
# 1 l1 2 5 1 0 0 1
</DCLoad>
<DCBranch>
@ idx name i_node j_node r run_stat
# 1 br1 1 2 0.05 1
</DCBranch>
"""
HEADER = "<Measurement>\n@ idx name dev_type dev_name meas_type weight valid value\n"


def write_model(root, text):
    path = root / "model.e"
    path.write_text(text, encoding="utf8")
    return path


def solve_ac(ppc):
    calc = ACPowerFlowCalc(ppc, parameters=_default_lf_parameters(), verbose=False)
    calc.prepare()
    assert calc.run(result_mode="array") == 0
    return calc.result


@pytest.mark.parametrize("extra", [False, True])
def test_ac_bdr_keeps_accurate_slack_voltage(tmp_path, extra):
    path = write_model(tmp_path, AC)
    res = solve_ac(build_ac_ppc_from_e_file(path))
    rows = []
    for i, vm in enumerate(res["bus"][:, BUS_COLS["voltage"]], 1):
        rows.append(f"# {i} m{i} ACNode bus_{i} V {10000 if i == 1 else 100} 1 {110 * vm:.10f}")
    for i, row in enumerate(res["branch"], 1):
        for mt, col in [("P_FROM", "i_p"), ("P_TO", "j_p"), ("Q_FROM", "i_q"), ("Q_TO", "j_q")]:
            j = 1 + len(rows)
            rows.append(f"# {j} m{j} ACBranch br_{i} {mt} 25 1 {100 * row[BRANCH_COLS[col]]:.12g}")
    if extra:
        rows.append("# 21 m21 ACNode bus_1 V 1 1 123")
    z = path.with_suffix(".meas")
    z.write_text(HEADER + "\n".join(rows) + "\n</Measurement>\n", encoding="utf8")
    se = HybridStateEstimator(path, z, parameters=_default_se_parameters())
    se.run(remove_bad_data=True)
    assert se.converged
    assert 1 not in [b.measurement.idx for b in se.removed_bad_data]
    result = se.estimate_result
    row = np.flatnonzero(result.measurement_table.idx == 1)
    assert row.size == 1
    assert result.z_est[row[0]] * 110 == pytest.approx(112, abs=0.01)


@pytest.mark.parametrize("w1,w2,expected", [(10000, 1, 1.00001), (1, 10000, 1.09999)])
def test_dc_ref_follows_weight(tmp_path, w1, w2, expected):
    path = write_model(tmp_path, DC)
    z = path.with_suffix(".meas")
    z.write_text(HEADER + f"""# 1 m1 DCNode n1 V {w1} 1 10
# 2 m2 DCNode n1 V {w2} 1 11
# 3 m3 DCNode n2 V 100 1 9.9
</Measurement>
""", encoding="utf8")
    se = HybridStateEstimator(path, z, parameters=_default_se_parameters())
    se.run(remove_bad_data=False)
    assert se.converged
    assert se.estimate_result.z_est[0] == pytest.approx(expected, abs=1e-6)


def test_empty_healthy_interval_gives_no_reference():
    assert select_ref([0, 0], [0.62, 0.60], [0], 1, [0], voltage_min=0.5, voltage_max=0.7) == {}


@pytest.mark.parametrize("w", [1.0, 1e-16, 1e308])
def test_reference_invariant_to_common_weight_scale(w):
    ref = select_ref([0, 0], [1.0, 1.1], [0], 1, [0], sample_weights=[w, w])
    assert ref[0] == pytest.approx(1.05)


@pytest.mark.parametrize("dummy", [True, False])
def test_shunt_conductance_needs_real_power_even_without_acload(tmp_path, dummy):
    text = AC.split("<ACLoad>")[0] + """<ACShuntCompensator>
@ idx name node control_type g_set b_set q_set v_set run_stat
# 1 sh1 2 Q 0.05 0 0 110 1
</ACShuntCompensator>
"""
    if dummy:
        text += """<ACLoad>
@ idx name node pbase pv0 pv1 pv2 qbase qv0 qv1 qv2 run_stat
# 1 zero 2 0 1 0 0 0 1 0 0 1
</ACLoad>
"""
    net = _read_lf_network_from_file(write_model(tmp_path, text))
    calc = HybridPowerFlowCalc(net, parameters=_default_lf_parameters(), verbose=False)
    assert calc.run() == 0
    grid = calc.lf_result.ac_network
    assert grid.generators[0].p == pytest.approx(0.05186993, abs=1e-6)
    assert grid.nodes[0].voltage == pytest.approx(112 / 110)


@pytest.mark.parametrize("kind,kv", [("ac", 112), ("dc", 102), ("mcp", 112)])
def test_generated_measurements_match_slack_setpoint(tmp_path, kind, kv):
    if kind == "mcp":
        text = mcp_cases._build_ac4_meas_text(tmp_path, inject_bad=False)
    else:
        gen = se_cases._generate_ac_case if kind == "ac" else se_cases._generate_dc_case
        _, file = gen(4, tmp_path)
        text = file.read_text(encoding="utf8")
    rows = [line.split() for line in text.splitlines() if line.startswith("#")]
    assert float(rows[0][-1]) == pytest.approx(kv)
    assert any(row[5] == "P_FROM" and abs(float(row[-1])) > 1e-6 for row in rows)


@pytest.mark.parametrize("shunt, gen, alive", [(1, 1, True), (0, 1, False), (1, 0, False)])
def test_single_bus_shunt_and_source(tmp_path: Path, shunt, gen, alive):
    path = write_model(tmp_path, f"""<PowerBase>
@ p_base u_unit p_unit i_unit
# 100 kV MW kA
</PowerBase>
<ACNode>
@ idx name vbase voltage angle isl run_stat
# 1 bus1 110 110 0 1 1
</ACNode>
<ACGenerator>
@ idx name node control_type p_set q_set v_set alpha run_stat
# 1 gen1 1 SLACK 0 0 110 1 {gen}
</ACGenerator>
<ACShuntCompensator>
@ idx name node control_type g_set b_set q_set v_set run_stat
# 1 sh1 1 Q 0.05 0 0 110 {shunt}
</ACShuntCompensator>
""")
    ppc = build_ac_ppc_with_topology_from_e_file(path)
    assert ppc["_topology_arrays"].node_alive_mask.tolist() == [alive]
    net = HybridPowerNetwork.read_from_file(path)
    net.prepare(verbose=False)
    assert any(island.is_alive for island in net.hybrid_islands) == alive
    calc = HybridPowerFlowCalc(_read_lf_network_from_file(path), parameters=_default_lf_parameters(), verbose=False)
    assert calc.run() == 0
    assert calc.lf_result.ac_network.generators[0].p == pytest.approx(0.05 if alive else 0.0)


@pytest.mark.parametrize("w", [1e-16, 1e308])
def test_reference_scale_and_outlier_filter(w):
    ref = select_ref([0, 0, 0], [0.81, 1.0, 1.1], [0], 1, [0], sample_weights=[w, w, w])
    assert ref[0] == pytest.approx(1.05)


def test_generated_hybrid_measurements_use_both_solved_grids(tmp_path):
    _, file = se_cases._generate_hybrid_case(4, 4, tmp_path)
    rows = [line.split() for line in file.read_text(encoding="utf8").splitlines() if line.startswith("#")]
    for grid, kv in (("AC", 112), ("DC", 102)):
        volts = [float(row[-1]) for row in rows if row[3] == grid + "Node" and row[5] == "V"]
        assert volts[0] == pytest.approx(kv)
        flows = [float(row[-1]) for row in rows if row[3] == grid + "Branch" and row[5] == "P_FROM"]
        assert any(abs(p) > 1e-6 for p in flows)


@pytest.mark.parametrize("side", ["ac", "dc"])
def test_connected_source_keeps_voltage_without_explicit_load(tmp_path, side):
    if side == "ac":
        text = AC.split("<ACLoad>")[0]
    else:
        text = DC.split("<DCLoad>")[0] + DC.split("</DCLoad>")[1]
    path = write_model(tmp_path, text)
    net = HybridPowerNetwork.read_from_file(path)
    net.prepare(verbose=False)
    assert len(net.hybrid_islands) == 1 and net.hybrid_islands[0].is_alive
    calc = HybridPowerFlowCalc(_read_lf_network_from_file(path), parameters=_default_lf_parameters(), verbose=False)
    assert calc.run() == 0
    grid = calc.lf_result.ac_network if side == "ac" else calc.lf_result.dc_network
    assert len(grid.nodes) == (4 if side == "ac" else 2)
    assert all(n.voltage > 0.99 for n in grid.nodes)
    if side == "ac":
        assert grid.generators[0].q < -0.04  # 空载线路仍有充电无功


def test_converter_terminal_reference_uses_corresponding_weights(tmp_path):
    path, z = se_cases._generate_hybrid_case(4, 4, tmp_path)
    text = z.read_text(encoding="utf8")
    volts = {row[4]: float(row[-1]) for row in map(str.split, text.splitlines()) if row and row[0] == "#" and row[5] == "V"}
    z.write_text(text.replace("</Measurement>", """# 35 m35 DCACConverter dcac_1 V_AC 1 1 121
# 36 m36 DCACConverter dcac_1 V_DC 2 1 110
</Measurement>"""), encoding="utf8")
    se = HybridStateEstimator(path, z, parameters=_default_se_parameters())
    se.prepare()
    # 换流器两端分别并在交流、直流的节点 3，原节点电压权重均为 100。
    ac_expected = (100 * volts["bus_3"] + 121) / (101 * 110)
    dc_expected = (100 * volts["dcbus_3"] + 2 * 110) / (102 * 100)
    assert se._ac_sub_estimator.ref_voltages[2] == pytest.approx(ac_expected, abs=1e-9)
    assert se._dc_sub_estimator.ref_voltages[2] == pytest.approx(dc_expected, abs=1e-9)


def test_invalid_weights_are_not_replaced_with_unit_weights():
    weights = [0.0, -1.0, np.nan, np.inf, 1.0]
    ref = select_ref([0] * 5, [1.1] * 4 + [1.0], [0], 1, [0], sample_weights=weights)
    assert ref == {0: 1.0}
    with pytest.raises(ValueError, match="sample_weights"):
        select_ref([0, 0], [1.0, 1.1], [0], 1, [0], sample_weights=[1.0])
