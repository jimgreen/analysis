"""第二十轮：热网潮流反向定压源热边界与物理一致性诊断回归测试。

背景（R19 新 50 例 #09）：定压源被耦合流量源倒灌成汇时，旧模型未把吸收的质量回注回水管网，
回水管网质量不守恒、热回路失去温度锚点，潮流解温度达 7,068 °C 且无任何告警。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from algorithm_parameters import PowerFlowParameters
from lfcore.heat_lf import HeatPowerFlowCalc
from model.heat_model import load_heat_network_from_e_file

LF_PARAMS = PowerFlowParameters(tol=1e-9, max_iter=60, min_voltage=0.1, divergence_threshold=1e6)
PREFIX = "[physical-check] "


def _write_reverse_case(tmp_path: Path, *, t_max: float = 165.0) -> Path:
    """仿 #09：节点 1 定压源，节点 2 流量源 6.5 kg/s，节点 3 负荷仅 0.049 kg/s，定压源必然反向。"""
    path = tmp_path / "heat_reverse3.e"
    path.write_text(
        "\n".join(
            [
                "<HeatMedium>",
                "@ density heat_capacity ambient_temperature temperature flow_factor",
                "# 998.0 4.186 15.0 353.15 1.0",
                "</HeatMedium>",
                "<HeatNode>",
                "@ idx name pressure temperature supply_temperature return_temperature temperature_min temperature_max run_stat",
                f"# 1 hn_1 7.1 100.0 76.45 70.79 10.0 {t_max} 1",
                f"# 2 hn_2 7.1 100.0 76.45 70.79 10.0 {t_max} 1",
                f"# 3 hn_3 7.1 100.0 76.45 70.79 10.0 {t_max} 1",
                "</HeatNode>",
                "<HeatSource>",
                "@ idx name node control_type pressure_set flow_set supply_temperature_set return_temperature_set alpha flow_min flow_max run_stat",
                "# 1 hnsrc_1 1 PRESSURE 8.346 0.0 94.45 60.79 1.0 -99999.0 99999.0 1",
                "# 2 hnsrc_cpl 2 FLOW 8.266 6.5 94.45 60.79 1.0 -99999.0 99999.0 1",
                "</HeatSource>",
                "<HeatLoad>",
                "@ idx name node flow_set run_stat",
                "# 1 hnld_1 3 0.04911 1",
                "</HeatLoad>",
                "<HeatPipe>",
                "@ idx name i_node j_node conductance heat_loss run_stat",
                "# 1 hnp_1 1 2 75.6 0.00002 1",
                "# 2 hnp_2 1 3 19.5504 0.00002 1",
                "</HeatPipe>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def _physical_warnings(calc) -> list:
    return [str(w) for w in calc.network.warnings if str(w).startswith(PREFIX)]


def _return_side_mass_balance(calc) -> np.ndarray:
    """按回水管网核算各节点质量平衡：管道（反向）+ 负荷回水 + 源取水 / 反向热汇回注。"""
    net = calc.network
    n = len(net.nodes)
    bal = np.zeros(n, dtype=np.float64)
    for e, f in enumerate(np.asarray(calc.edge_flow, dtype=np.float64)):
        i, j = int(net.edge_i[e]), int(net.edge_j[e])
        bal[i] += f
        bal[j] -= f
    for l in range(len(net.loads)):
        bal[int(net.load_return_node_pos[l])] += float(net.load_flow_set[l])
    for s, f in enumerate(np.asarray(calc.source_flow, dtype=np.float64)):
        # 正向：源从回水节点取水 f；反向：热汇向回水节点回注 |f|，两种情况均为 -f
        bal[int(net.source_return_node_pos[s])] -= f
    return bal


def test_reverse_pressure_source_returns_mass_at_return_set_temperature(tmp_path: Path):
    """反向定压源按回水设定温度回注回水管网：回水质量守恒、温度回到物理区间、仅给出反向运行告警。"""
    net = load_heat_network_from_e_file(str(_write_reverse_case(tmp_path)))
    calc = HeatPowerFlowCalc(net, parameters=LF_PARAMS)
    assert calc.run() == 0
    sf = np.asarray(calc.source_flow, dtype=np.float64)
    assert sf[0] < -6.0  # 定压源确实反向
    assert np.max(np.abs(_return_side_mass_balance(calc))) <= 1e-8

    ts = np.asarray(calc.supply_temperature, dtype=np.float64)
    tr = np.asarray(calc.return_temperature, dtype=np.float64)
    assert np.all(ts <= 94.45 + 1e-6) and np.all(ts >= 60.79 - 1e-6)
    assert np.all(tr <= 94.45 + 1e-6) and np.all(tr >= 60.79 - 1e-6)
    # 回水节点 1 主要由热汇回注（6.45 kg/s @ 60.79 °C）与负荷回水（0.049 kg/s）混合
    assert abs(float(tr[0]) - 60.79) < 0.5

    warns = _physical_warnings(calc)
    assert any("hnsrc_1 operates in reverse flow" in w and "heat sink" in w for w in warns)
    assert not any("without temperature anchor" in w for w in warns)
    assert not any("out of physical/limit range" in w for w in warns)

    res = calc.lf_result
    if res is not None and getattr(res, "sources", None):
        hp = float(res.sources["hnsrc_1"].heat_power)
        expected = float(sf[0]) * float(net.medium.heat_capacity) * (float(ts[0]) - 60.79)
        assert abs(hp - expected) <= 1e-9 * max(1.0, abs(expected))


def test_unanchored_thermal_circuit_detector(tmp_path: Path, monkeypatch):
    """诊断器自检：撤销反向热汇回注且流量源出口温度标记为功率决定时，必须报告热回路无温度锚点与越限。"""
    net = load_heat_network_from_e_file(str(_write_reverse_case(tmp_path)))
    calc = HeatPowerFlowCalc(net, parameters=LF_PARAMS)
    monkeypatch.setattr(HeatPowerFlowCalc, "_reverse_source_returns_to_return_circuit", lambda self, pos: False)
    calc.power_controlled_thermal_sources = {1}
    calc.run()
    warns = _physical_warnings(calc)
    assert any("without temperature anchor" in w for w in warns)
    assert any("no return-side thermal boundary" in w for w in warns)


def test_temperature_limit_violation_warning(tmp_path: Path):
    """节点给定温度上限低于潮流解时给出越限告警。"""
    net = load_heat_network_from_e_file(str(_write_reverse_case(tmp_path, t_max=50.0)))
    calc = HeatPowerFlowCalc(net, parameters=LF_PARAMS)
    assert calc.run() == 0
    warns = _physical_warnings(calc)
    assert any("supply temperature out of physical/limit range" in w for w in warns)


def test_no_reverse_source_results_unchanged_and_no_warning(tmp_path: Path, monkeypatch):
    """无反向源的热网：新旧反向语义下潮流结果逐位一致，且不产生任何物理一致性告警。"""
    path = tmp_path / "heat6.e"
    path.write_text(
        "\n".join(
            [
                "<HeatMedium>",
                "@ density heat_capacity ambient_temperature temperature flow_factor",
                "# 998.0 4.186 15.0 353.15 1.0",
                "</HeatMedium>",
                "<HeatNode>",
                "@ idx name pressure temperature supply_temperature return_temperature run_stat",
                "# 1 hn1 12.0 95.0 95.0 55.0 1",
                "# 2 hn2 11.8 60.0 60.0 40.0 1",
                "# 3 hn3 11.5 60.0 60.0 40.0 1",
                "# 4 hn4 11.2 60.0 60.0 40.0 1",
                "</HeatNode>",
                "<HeatSource>",
                "@ idx name node control_type pressure_set flow_set supply_temperature run_stat",
                "# 1 hsrc 1 PRESSURE 12.0 0.0 95.0 1",
                "</HeatSource>",
                "<HeatLoad>",
                "@ idx name node flow_set return_temperature run_stat",
                "# 1 hld3 3 1.2 52.0 1",
                "# 2 hld4 4 1.0 50.0 1",
                "</HeatLoad>",
                "<HeatPipe>",
                "@ idx name i_node j_node conductance heat_loss run_stat",
                "# 1 hp12 1 2 4.0 0.02 1",
                "# 2 hp23 2 3 4.0 0.02 1",
                "# 3 hp24 2 4 3.5 0.02 1",
                "</HeatPipe>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    calc_new = HeatPowerFlowCalc(load_heat_network_from_e_file(str(path)), parameters=LF_PARAMS)
    assert calc_new.run() == 0
    assert _physical_warnings(calc_new) == []
    monkeypatch.setattr(HeatPowerFlowCalc, "_reverse_source_returns_to_return_circuit", lambda self, pos: False)
    calc_old = HeatPowerFlowCalc(load_heat_network_from_e_file(str(path)), parameters=LF_PARAMS)
    assert calc_old.run() == 0
    np.testing.assert_array_equal(calc_new.heat_temperature_state, calc_old.heat_temperature_state)
    np.testing.assert_array_equal(calc_new.pressure, calc_old.pressure)
