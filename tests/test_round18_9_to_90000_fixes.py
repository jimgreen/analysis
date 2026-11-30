"""第十八轮跨五档数量级（9 ~ 90,000 节点，50 例）三维代码完善专项回归单元测试。

覆盖：
1. 离散最大值原理物理可行包络（无源管网压力上界、热网温度 / 蒸汽比焓上界）的推导条件与数值；
2. 状态盒 ``state_bounds()`` 与包络取交集；
3. 双边积极集投影 Gauss-Newton：粗差把状态推向上界时，估计严格留在可行包络内并正常收敛。
"""

from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from algorithm_parameters import StateEstimationParameters  # noqa: E402
from lfcore.steam_lf import SteamPowerFlowCalc  # noqa: E402
from algorithm_parameters import PowerFlowParameters  # noqa: E402
from model.meas_model import Measurement  # noqa: E402
from model.steam_model import load_steam_network_from_e_file  # noqa: E402
from secore.fluid_se import FluidStateEstimator  # noqa: E402
from secore.steam_se import SteamStateEstimator  # noqa: E402

LF_PARAMS = PowerFlowParameters(tol=1e-9, max_iter=60, min_voltage=0.1, divergence_threshold=1e6)
SE_BASE = StateEstimationParameters(
    tol=1e-6,
    max_iter=200,
    diff_step=1e-6,
    flat_start=True,
    bad_threshold=3.5,
    max_remove=None,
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


def _fake_estimator(pressure_enabled: bool = True, **net_kw):
    """构造仅含包络推导所需属性的轻量估计器替身（直接调用未绑定方法）。"""
    base_net = dict(
        controllers=[],
        heat_exchangers=[],
        storages=[],
        sources=[1, 2],
        source_is_pressure_controlled=np.array([True, True]),
        source_pressure_set=np.array([10.0, 9.5]),
        source_supply_temperature_set=np.array([96.0, 90.0]),
        source_enthalpy_set=np.array([3050.0, 3000.0]),
        thermal=False,
        steam=False,
    )
    base_net.update(net_kw)
    return SimpleNamespace(
        network=SimpleNamespace(**base_net),
        n_potential=5,
        MAXIMUM_PRINCIPLE_PRESSURE_ENABLED=pressure_enabled,
        MAXIMUM_PRINCIPLE_PRESSURE_MARGIN=FluidStateEstimator.MAXIMUM_PRINCIPLE_PRESSURE_MARGIN,
        MAXIMUM_PRINCIPLE_TEMPERATURE_MARGIN=FluidStateEstimator.MAXIMUM_PRINCIPLE_TEMPERATURE_MARGIN,
        MAXIMUM_PRINCIPLE_ENTHALPY_MARGIN=FluidStateEstimator.MAXIMUM_PRINCIPLE_ENTHALPY_MARGIN,
    )


def test_maximum_principle_envelope_passive_steam():
    """无控制器、全压力源蒸汽网：压力上界 = 1.3 × 最大源压力，比焓上界 = 1.15 × 最大源比焓。"""
    env = FluidStateEstimator._maximum_principle_envelope(_fake_estimator(steam=True))
    assert np.isclose(env["pressure_upper"], 10.0 * 1.30)
    assert np.isclose(env["enthalpy_upper"], 3050.0 * 1.15)
    assert "temperature_upper" not in env


def test_pressure_envelope_switch():
    """压力势能包络可由类开关关闭；关闭时温度 / 比焓包络照常生效。"""
    env = FluidStateEstimator._maximum_principle_envelope(_fake_estimator(pressure_enabled=False, steam=True))
    assert "pressure_upper" not in env
    assert "enthalpy_upper" in env


def _fake_tree_network():
    """0(源)-1(零注入枢纽)-2(负荷)，1-3(零注入)-4(零注入叶)，1-5(零注入叶)：悬空子树 {3,4,5} 应绑定到 1。"""
    from scipy.sparse import csr_matrix as _csr

    ei = np.array([0, 1, 1, 3, 1])
    ej = np.array([1, 2, 3, 4, 5])
    n_node, n_edge = 6, 5
    rows = np.concatenate([ei, ej])
    cols = np.concatenate([np.arange(n_edge), np.arange(n_edge)])
    data = np.concatenate([np.ones(n_edge), -np.ones(n_edge)])
    inc = _csr((data, (rows, cols)), shape=(n_node, n_edge))
    net = SimpleNamespace(
        nodes=list(range(n_node)),
        edges=list(range(n_edge)),
        incidence=inc,
        edge_i=ei,
        edge_j=ej,
        passive_edge_pos=np.arange(n_edge),
    )
    fake = SimpleNamespace(network=net, n_potential=n_node)
    fake._zero_injection_node_positions = lambda: np.array([1, 3, 4, 5])
    return fake


def test_dead_end_zero_injection_subtree_ties():
    """零注入悬空子树递归剪枝：叶 4 -> 3 -> 1、叶 5 -> 1 绑定到锚 1；枢纽 1 本身（仍接源与负荷）不被剪枝。"""
    fake = _fake_tree_network()
    leaves, anchors, edges = FluidStateEstimator._dead_end_zero_injection_ties(fake)
    tie = dict(zip(leaves.tolist(), anchors.tolist()))
    assert tie == {4: 1, 3: 1, 5: 1}
    assert sorted(edges.tolist()) == [2, 3, 4]
    fake._dead_end_zero_injection_ties = lambda: (leaves, anchors, edges)
    x = np.array([10.0, 9.0, 8.5, 7.0, 6.0, 5.0, 123.0])
    out = FluidStateEstimator._apply_state_ties(fake, x)
    assert np.allclose(out[[3, 4, 5]], 9.0)
    assert out[6] == 123.0 and out[2] == 8.5


def test_maximum_principle_envelope_requires_passive_pressure_sources():
    """存在增压控制器或流量控制源时，最大值原理对压力不成立，必须不施加压力上界。"""
    env_ctrl = FluidStateEstimator._maximum_principle_envelope(_fake_estimator(steam=True, controllers=[object()]))
    assert "pressure_upper" not in env_ctrl
    env_flow = FluidStateEstimator._maximum_principle_envelope(
        _fake_estimator(steam=True, source_is_pressure_controlled=np.array([True, False]))
    )
    assert "pressure_upper" not in env_flow
    # 比焓上界与压力控制方式无关，仍然成立
    assert "enthalpy_upper" in env_flow


def test_maximum_principle_envelope_thermal_and_heat_exchanger_guard():
    """热网温度包络 [0, 1.25 × 最大源供水温度]；含换热器（可能存在未建模设定值）时跳过温度包络。"""
    env = FluidStateEstimator._maximum_principle_envelope(_fake_estimator(thermal=True))
    assert np.isclose(env["temperature_upper"], 96.0 * 1.25)
    assert env["temperature_lower"] == 0.0
    env_hx = FluidStateEstimator._maximum_principle_envelope(_fake_estimator(thermal=True, heat_exchangers=[object()]))
    assert "temperature_upper" not in env_hx


def _steam5_case(tmp_path: Path):
    steam_e = tmp_path / "steam5_r18.e"
    steam_e.write_text(
        "\n".join(
            [
                "<SteamMedium>",
                "@ heat_capacity reference_temperature reference_enthalpy ambient_enthalpy feedwater_enthalpy flow_factor",
                "# 2.1 250.0 2900.0 180.0 420.0 1.0",
                "</SteamMedium>",
                "<SteamNode>",
                "@ idx name pressure enthalpy run_stat",
                "# 1 sn1 25.0 3050.0 1",
                "# 2 sn2 24.5 2600.0 1",
                "# 3 sn3 24.0 2600.0 1",
                "# 4 sn4 23.5 2600.0 1",
                "# 5 sn5 23.0 2600.0 1",
                "</SteamNode>",
                "<SteamSource>",
                "@ idx name node control_type pressure_set flow_set enthalpy_set run_stat",
                "# 1 ssrc 1 PRESSURE 25.0 0.0 3050.0 1",
                "</SteamSource>",
                "<SteamLoad>",
                "@ idx name node flow_set condensate_enthalpy run_stat",
                "# 1 sld4 4 3.0 420.0 1",
                "# 2 sld5 5 2.5 420.0 1",
                "</SteamLoad>",
                "<SteamPipe>",
                "@ idx name i_node j_node conductance heat_loss run_stat",
                "# 1 sp12 1 2 6.0 0.05 1",
                "# 2 sp23 2 3 6.0 0.05 1",
                "# 3 sp34 3 4 5.0 0.05 1",
                "# 4 sp35 3 5 5.0 0.05 1",
                "</SteamPipe>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return steam_e


def test_state_bounds_intersect_envelope_and_two_sided_active_set(tmp_path: Path):
    """压力 ×2.6 / 比焓 +1200 的上冲粗差下：比焓状态盒已收紧至最大值原理包络，双边积极集下估计收敛且严格留在包络内。"""
    steam_e = _steam5_case(tmp_path)
    lf = SteamPowerFlowCalc(load_steam_network_from_e_file(str(steam_e)), parameters=LF_PARAMS)
    assert lf.run() == 0
    p_true = np.asarray(lf.pressure, dtype=np.float64)
    h_true = np.asarray(lf.enthalpy, dtype=np.float64)
    q_true = np.asarray(lf.edge_flow, dtype=np.float64)

    meas = []
    mid = 1
    for i in range(5):
        val = float(p_true[i]) * (2.6 if i == 4 else 1.0)
        meas.append(Measurement(mid, f"sp{i+1}", "SteamNode", f"sn{i+1}", "PRESSURE", 100.0, True, val))
        mid += 1
    for i, nm in enumerate(("sp12", "sp23", "sp34", "sp35")):
        meas.append(Measurement(mid, f"sq{i+1}", "SteamPipe", nm, "FLOW_FROM", 100.0, True, float(q_true[i])))
        mid += 1
    for i in range(5):
        val = float(h_true[i]) + (1200.0 if i == 3 else 0.0)
        meas.append(Measurement(mid, f"sh{i+1}", "SteamNode", f"sn{i+1}", "ENTHALPY", 4.0, True, val))
        mid += 1

    est = SteamStateEstimator(
        load_steam_network_from_e_file(str(steam_e)),
        measurements=meas,
        parameters=SE_BASE.with_overrides(tol=1e-7, max_iter=200, bad_threshold=3.5),
        flat_start=True,
    )
    if not getattr(est, "prepared", True):
        est.prepare()
    lo, hi = est.state_bounds()
    h_cap = 3050.0 * (1.0 + FluidStateEstimator.MAXIMUM_PRINCIPLE_ENTHALPY_MARGIN)
    assert np.all(hi[est.base_enthalpy :] <= h_cap + 1e-9)

    res, _removed = est.estimate_with_bad_data_removal(threshold=3.5)
    assert res.converged
    assert int(res.iterations) <= 80
    h_est = res.x[est.base_enthalpy :]
    assert np.all(h_est <= h_cap + 1e-6)
    # 上冲比焓粗差不再把节点拖出物理可行域：误差严格小于粗差幅度
    assert float(np.max(np.abs(h_est - h_true))) < 1200.0 * 0.5


def test_dead_end_zero_injection_leaf_tied_in_estimation(tmp_path: Path):
    """蒸汽网带零注入悬空叶 sn6：估计后 x[sn6] 与 x[sn3] 精确相等、零注入守恒闭合且雅可比无奇点刚度。"""
    steam_e = _steam5_case(tmp_path)
    txt = steam_e.read_text(encoding="utf-8")
    txt = txt.replace("# 5 sn5 23.0 2600.0 1\n", "# 5 sn5 23.0 2600.0 1\n# 6 sn6 23.8 2600.0 1\n")
    txt = txt.replace("# 4 sp35 3 5 5.0 0.05 1\n", "# 4 sp35 3 5 5.0 0.05 1\n# 5 sp36 3 6 4.0 0.05 1\n")
    steam_e.write_text(txt, encoding="utf-8")
    lf = SteamPowerFlowCalc(load_steam_network_from_e_file(str(steam_e)), parameters=LF_PARAMS)
    assert lf.run() == 0
    p_true = np.asarray(lf.pressure, dtype=np.float64)
    q_true = np.asarray(lf.edge_flow, dtype=np.float64)
    h_true = np.asarray(lf.enthalpy, dtype=np.float64)
    meas = []
    mid = 1
    for i in range(6):
        meas.append(Measurement(mid, f"sp{i+1}", "SteamNode", f"sn{i+1}", "PRESSURE", 100.0, True, float(p_true[i])))
        mid += 1
    for i, nm in enumerate(("sp12", "sp23", "sp34", "sp35")):
        meas.append(Measurement(mid, f"sq{i+1}", "SteamPipe", nm, "FLOW_FROM", 100.0, True, float(q_true[i])))
        mid += 1
    for i in range(5):
        meas.append(Measurement(mid, f"sh{i+1}", "SteamNode", f"sn{i+1}", "ENTHALPY", 4.0, True, float(h_true[i])))
        mid += 1
    est = SteamStateEstimator(
        load_steam_network_from_e_file(str(steam_e)),
        measurements=meas,
        parameters=SE_BASE.with_overrides(tol=1e-7, max_iter=200, bad_threshold=3.5),
        flat_start=True,
    )
    res, _removed = est.estimate_with_bad_data_removal(threshold=3.5)
    assert res.converged
    leaves, anchors, edges = est._dead_end_zero_injection_ties()
    assert 5 in leaves.tolist()
    assert anchors[leaves.tolist().index(5)] == 2
    assert res.x[5] == res.x[2]
    H = est.jacobian_sparse(res.x)
    assert float(np.max(np.abs(H.data))) < 1.0e5
