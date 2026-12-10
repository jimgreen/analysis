# -*- coding: utf-8 -*-
"""第五轮全库深度审计（64 项修复）核心回归单测套件。"""

from __future__ import annotations

import math
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def _default_lf_params():
    from algorithm_parameters import PowerFlowParameters

    return PowerFlowParameters(
        tol=1e-8,
        max_iter=50,
        min_voltage=1e-4,
        divergence_threshold=1e10,
    )


def _default_se_params():
    from algorithm_parameters import StateEstimationParameters

    return StateEstimationParameters(
        tol=1e-6,
        max_iter=50,
        diff_step=1e-6,
        flat_start=True,
        bad_threshold=3.0,
        max_remove=10,
        targeted_pseudo_measurement_max=200,
        targeted_pseudo_measurement_redundancy_ratio=0.0,
        targeted_pseudo_measurement_step=10,
        voltage_floor=0.1,
        min_current_voltage=0.05,
        power_flow_tol=1e-8,
        power_flow_max_iter=50,
        power_flow_min_voltage=1e-4,
    )


class TestRound5FullAuditFixes(unittest.TestCase):
    """覆盖第五轮全库审计 4 大板块的核心 P0/P1 修复回归测试。"""

    def test_c01_unit_system_scales_load_p_set_and_guards_zero_vbase(self):
        from unit_system import normalize_model_named_units

        ac_node = SimpleNamespace(idx=1, vbase=110.0, voltage=110.0, angle=0.0)
        ac_node_zero = SimpleNamespace(idx=2, vbase=0.0, voltage=10.0, angle=0.0)
        ac_load = SimpleNamespace(idx=1, node=1, pbase=25.0, p_set=25.0, qbase=10.0)
        dc_node = SimpleNamespace(idx=1, vbase=10.0, voltage=10.0)
        dc_load = SimpleNamespace(idx=1, node=1, pbase=20.0, p_set=20.0)
        model = SimpleNamespace(
            Model=[SimpleNamespace(p_base=100.0, u_unit="kV", p_unit="MW", i_unit="kA")],
            ACNode=[ac_node, ac_node_zero],
            ACLoad=[ac_load],
            DCNode=[dc_node],
            DCLoad=[dc_load],
        )
        normalize_model_named_units(model)
        self.assertAlmostEqual(ac_load.p_set, 0.25, places=9)
        self.assertAlmostEqual(dc_load.p_set, 0.20, places=9)
        # vbase=0 不应触发 ZeroDivisionError
        self.assertEqual(ac_node_zero.voltage, 10.0)

    def test_c02_c09_acac_legacy_control_and_validation(self):
        from model.ac_model import ACACConverter, _coerce_ac_rows
        from model.ac_array_model import _build_acac_from_rows, ACAC_COLS, ACAC_SIDE_CONTROL_CODE

        raw_row = SimpleNamespace(idx=1, name="acac1", i_node=1, j_node=2, control_type="PVQ")
        coerced = _coerce_ac_rows([raw_row], "ACACConverter")
        self.assertEqual(coerced[0].i_control_type, "PV")
        self.assertEqual(coerced[0].j_control_type, "PQ")

        conv_ph = ACACConverter(1, 1, 2, 0.0, 0.0, "PH", "PQ", 0.0, 0.0, 0.0, 1.0, 1.0)
        self.assertEqual(conv_ph.control_type, "PH/PQ")

        cols = {
            "idx": 0, "i_node": 1, "j_node": 2, "r1": 3, "r2": 4,
            "i_control_type": 5, "j_control_type": 6, "p_set": 7,
            "i_q_set": 8, "j_q_set": 9, "i_v_set": 10, "j_v_set": 11, "run_stat": 12,
        }
        with self.assertRaises(ValueError):
            _build_acac_from_rows([[1, 1, 2, 0, 0, "BADCTRL", "PQ", 0, 0, 0, 1, 1, 1]], cols, {1: 10.0, 2: 10.0}, {}, 100.0)
        with self.assertRaises(ValueError):
            _build_acac_from_rows([[1, 1, 2, 0, 0, "NONE", "NONE", 0, 0, 0, 1, 1, 1]], cols, {1: 10.0, 2: 10.0}, {}, 100.0)
        arr, _ = _build_acac_from_rows([[1, 1, 2, 0, 0, "PH", "PQ", 0, 0, 0, 10, 10, 1]], cols, {1: 10.0, 2: 10.0}, {}, 100.0)
        self.assertEqual(int(arr[0, ACAC_COLS["i_control_type"]]), ACAC_SIDE_CONTROL_CODE["PH"])

    def test_c03_c07_hybrid_ppc_topology_unsorted_dc_nodes_and_clean_defer_flag(self):
        from model.dc_array_model import build_dc_ppc_from_network
        from model.dc_model import DCPowerNetwork, DCNode, DCBranch, DCGenerator, DCLoad, DCDCConverter
        from model.ppc_topology import ensure_hybrid_ppc_topology

        # 刻意采用非升序直流节点编号 [30, 10, 20, 5]
        dc_net = DCPowerNetwork()
        dc_net.p_base = 100.0
        dc_net.p_base_kW = 100000.0
        dc_net.u_scale = 1.0
        dc_net.p_scale = 1.0
        dc_net.i_scale = 1.0
        n30 = DCNode(30, 10.0, voltage=1.0, run_stat=1); n30.name = "n30"
        n10 = DCNode(10, 10.0, voltage=1.0, run_stat=1); n10.name = "n10"
        n20 = DCNode(20, 5.0, voltage=1.0, run_stat=1); n20.name = "n20"
        n5 = DCNode(5, 5.0, voltage=1.0, run_stat=1); n5.name = "n5"
        dc_net.nodes = [n30, n10, n20, n5]
        b1 = DCBranch(1, 30, 10, 0.05, 1); b1.name = "b1"
        b2 = DCBranch(2, 20, 5, 0.05, 1); b2.name = "b2"
        dc_net.branches = [b1, b2]
        g1 = DCGenerator(1, 30, "V", 0.0, 1.0, 0.0, 1); g1.name = "g1"
        dc_net.generators = [g1]
        l1 = DCLoad(1, 5, 0.2, 1.0, 0.0, 0.0, 1); l1.name = "l1"
        dc_net.loads = [l1]
        c1 = DCDCConverter(1, 10, 20, 0.01, 0.01, "NONE", "V", 0.0, 1.0, 0.0, 1); c1.name = "c1"
        dc_net.dcdc_converters = [c1]
        dc_net.topo()
        dc_ppc = build_dc_ppc_from_network(dc_net)

        hybrid_ppc = {"ac": None, "dc": dc_ppc, "dcac": np.zeros((0, 22), dtype=np.float64)}
        ensure_hybrid_ppc_topology(hybrid_ppc)
        # C-07: 不得永久残留 _defer_operational_island_filter
        self.assertNotIn("_defer_operational_island_filter", dc_ppc)
        # C-03: 含 DCDC 定压侧的非升序直流孤岛 (20, 5) 必须存活
        topo = dc_ppc["_topology_arrays"]
        self.assertTrue(bool(np.all(topo.node_alive_mask)), f"Unexpected dead nodes: {topo.node_ids[~topo.node_alive_mask]}")

    def test_c05_c06_c10_fluid_and_multi_energy_guards(self):
        from model.fluid_model import (
            FluidNetwork, FluidNode, FluidSource, FluidLoad, FluidEdge, FluidMedium,
            PRESSURE_CONTROL, _validate_heat_ports,
        )
        from model.multi_energy_model import EnergyCoupling, EnergyTerminal, gas_electric_dependent_value

        # C-05: 混填隐式 node 与半残显式 supply_node 必须报错
        s_bad = FluidSource(idx=1, name="hs1", node=1, control_type=PRESSURE_CONTROL, pressure_set=1.0, supply_node=1, return_node=None)
        with self.assertRaises(ValueError):
            _validate_heat_ports([s_bad], [], [])

        # C-05: 热网 prepare() 遇 node=None 的未连接源不应抛 TypeError
        hnet = FluidNetwork(
            prefix="Heat", potential_power=1, thermal=True, medium=FluidMedium(),
            nodes=[FluidNode(idx=1, name="hn1", pressure=1.0), FluidNode(idx=2, name="hn2", pressure=0.9)],
            sources=[
                FluidSource(idx=1, name="hs_ok", node=1, control_type=PRESSURE_CONTROL, pressure_set=1.0),
                FluidSource(idx=2, name="hs_none", node=None, control_type=PRESSURE_CONTROL, pressure_set=1.0, supply_node=None, return_node=None),
            ],
            loads=[FluidLoad(idx=1, name="hl1", node=2, flow_set=1.0, heat_power=10.0)],
            pipes=[FluidEdge(idx=1, name="hp1", kind="PIPE", i_node=1, j_node=2, conductance=5.0)],
        )
        hnet.prepare()
        self.assertEqual(len(hnet.sources), 1)

        # C-06: NaN 介质参数与耦合系数不得静默穿透
        with self.assertRaises(ValueError):
            FluidMedium(compressibility=float("nan")).conductance_factor(potential_power=2)
        cpl = EnergyCoupling(
            table_name="GasToAC", idx=1, name="gt1", run_stat=1,
            t1=EnergyTerminal("gas", "GasLoad", 1, "idx_gas_load_t1"),
            t2=EnergyTerminal("ac", "ACGenerator", 1, "idx_ac_gen_t2"),
            g2e_coeff=float("nan"), control_type="P",
        )
        self.assertFalse(cpl.supports_energy_balance)
        with self.assertRaises(ValueError):
            gas_electric_dependent_value(cpl, 0.5, 1000.0)

        # C-10: 未知边控制类型必须抛 ValueError
        bad_ctrl_net = FluidNetwork(
            prefix="Gas", potential_power=2, medium=FluidMedium(),
            nodes=[FluidNode(idx=1, name="g1", pressure=10.0), FluidNode(idx=2, name="g2", pressure=9.0)],
            sources=[FluidSource(idx=1, name="gs1", node=1, control_type=PRESSURE_CONTROL, pressure_set=10.0)],
            loads=[FluidLoad(idx=1, name="gl1", node=2, flow_set=1.0)],
            pipes=[FluidEdge(idx=1, name="gp1", kind="PIPE", i_node=1, j_node=2, control_type="MYSTERY_CTRL", conductance=5.0)],
        )
        with self.assertRaises(ValueError):
            bad_ctrl_net.prepare()

    def test_c13_effective_state_missing_run_stat_and_duplicate_idx(self):
        from model.effective_state import propagate_composite_run_states

        rows = {
            "ParentUnit": {
                "header_list": ["idx", "name", " idx_ChildDev_t1", "run_stat"],
                "rows": [[1, "p1", 10, 0]],
            },
            "ChildDev": {
                "header_list": ["idx", "name"],  # 无 run_stat 列且存在重复 idx=10
                "rows": [[10, "c10_a"], [10, "c10_b"], [20, "c20"]],
            },
        }
        eff, overrides = propagate_composite_run_states(rows)
        self.assertEqual(len(overrides), 1)
        self.assertIn("run_stat", eff["ChildDev"]["header_list"])
        rs_col = eff["ChildDev"]["header_list"].index("run_stat")
        self.assertEqual(eff["ChildDev"]["rows"][0][rs_col], 0)
        self.assertEqual(eff["ChildDev"]["rows"][1][rs_col], 0)
        self.assertEqual(eff["ChildDev"]["rows"][2][rs_col], 1)

    def test_b05_compressible_gain_control_physics_and_jacobian(self):
        from model.fluid_model import (
            FluidNetwork, FluidNode, FluidSource, FluidLoad, FluidEdge, FluidMedium,
            PRESSURE_CONTROL, GAIN_CONTROL,
        )
        from lfcore.fluid_lf import FluidPowerFlowCalc

        net = FluidNetwork(
            prefix="Gas", potential_power=2, medium=FluidMedium(),
            nodes=[
                FluidNode(idx=1, name="gn1", pressure=20.0),
                FluidNode(idx=2, name="gn2", pressure=25.0),
                FluidNode(idx=3, name="gn3", pressure=22.0),
            ],
            sources=[FluidSource(idx=1, name="gs1", node=1, control_type=PRESSURE_CONTROL, pressure_set=20.0)],
            loads=[FluidLoad(idx=1, name="gl1", node=3, flow_set=50.0)],
            pipes=[FluidEdge(idx=2, name="gp23", kind="PIPE", i_node=2, j_node=3, conductance=10.0)],
            controllers=[FluidEdge(idx=1, name="gc12", kind="CONTROLLER", i_node=1, j_node=2, control_type=GAIN_CONTROL, pressure_gain=5.0)],
        )
        net.prepare()
        calc = FluidPowerFlowCalc(net, parameters=_default_lf_params())
        calc.prepare()
        x0 = calc.x.copy()
        _, j0, _, _ = calc._hydraulic_residual_and_jacobian(x0, return_jacobian=True)
        j_dense = j0.toarray()
        eps = 1e-6
        j_fd = np.zeros_like(j_dense)
        for k in range(x0.size):
            xp = x0.copy(); xp[k] += eps
            xm = x0.copy(); xm[k] -= eps
            rp, _, _, _ = calc._hydraulic_residual_and_jacobian(xp, return_jacobian=False)
            rm, _, _, _ = calc._hydraulic_residual_and_jacobian(xm, return_jacobian=False)
            j_fd[:, k] = (rp - rm) / (2.0 * eps)
        self.assertLess(float(np.max(np.abs(j_dense - j_fd))), 1e-8)
        rc = calc.run()
        self.assertEqual(rc, 0)
        self.assertTrue(calc.converged)
        self.assertAlmostEqual(calc.lf_result.nodes["gn2"].pressure - calc.lf_result.nodes["gn1"].pressure, 5.0, places=6)

    def test_b10_dc_lf_rejects_dcdc_slack_conflict(self):
        from model.dc_model import DCPowerNetwork, DCNode, DCBranch, DCGenerator, DCLoad, DCDCConverter
        from model.dc_array_model import build_dc_ppc_from_network
        from lfcore.dc_lf import DCPowerFlowCalc

        net = DCPowerNetwork()
        net.p_base = 100.0; net.p_base_kW = 100000.0
        net.u_scale = 1.0; net.p_scale = 1.0; net.i_scale = 1.0
        n1 = DCNode(1, 10.0, voltage=1.0, run_stat=1); n1.name = "n1"
        n2 = DCNode(2, 10.0, voltage=1.0, run_stat=1); n2.name = "n2"
        net.nodes = [n1, n2]
        b1 = DCBranch(1, 1, 2, 0.05, 1); b1.name = "b1"
        net.branches = [b1]
        g1 = DCGenerator(1, 1, "V", 0.0, 1.0, 0.0, 1); g1.name = "g1"
        net.generators = [g1]
        l1 = DCLoad(1, 2, 0.2, 1.0, 0.0, 0.0, 1); l1.name = "l1"
        net.loads = [l1]
        # DCDC 定压端挂在已有 DC Slack 母线 1 上，必须显式报错
        c1 = DCDCConverter(1, 1, 2, 0.01, 0.01, "V", "NONE", 0.0, 1.0, 0.0, 1); c1.name = "c1"
        net.dcdc_converters = [c1]
        net.topo()
        ppc = build_dc_ppc_from_network(net)
        calc = DCPowerFlowCalc(ppc, parameters=_default_lf_params(), verbose=False)
        with self.assertRaises(ValueError):
            calc.prepare()

    def test_a05_dc_se_dcdc_loss_balance_jacobian(self):
        from model.dc_model import DCPowerNetwork, DCNode, DCBranch, DCGenerator, DCLoad, DCDCConverter
        from model.dc_array_model import build_dc_ppc_from_network
        from model.ppc_topology import ensure_dc_ppc_topology
        from model.meas_model import Measurement, measurement_table_from_measurements
        from secore.dc_se import DCStateEstimator

        net = DCPowerNetwork()
        net.p_base = 100.0; net.p_base_kW = 100000.0
        net.u_scale = 1.0; net.p_scale = 1.0; net.i_scale = 1.0
        n1 = DCNode(1, 10.0, voltage=1.0, run_stat=1); n1.name = "dn1"
        n2 = DCNode(2, 10.0, voltage=0.98, run_stat=1); n2.name = "dn2"
        n3 = DCNode(3, 5.0, voltage=1.0, run_stat=1); n3.name = "dn3"
        n4 = DCNode(4, 5.0, voltage=0.99, run_stat=1); n4.name = "dn4"
        net.nodes = [n1, n2, n3, n4]
        b1 = DCBranch(1, 1, 2, 0.05, 1); b1.name = "db12"
        b2 = DCBranch(2, 3, 4, 0.04, 1); b2.name = "db34"
        net.branches = [b1, b2]
        g1 = DCGenerator(1, 1, "V", 0.0, 1.0, 0.0, 1); g1.name = "dg1"
        net.generators = [g1]
        l1 = DCLoad(1, 4, 0.4, 1.0, 0.0, 0.0, 1); l1.name = "dl4"
        net.loads = [l1]
        c1 = DCDCConverter(1, 2, 3, 0.02, 0.03, "NONE", "V", 0.0, 1.0, 0.0, 1); c1.name = "dcdc1"
        net.dcdc_converters = [c1]
        net.topo()
        net.ppc = ensure_dc_ppc_topology(build_dc_ppc_from_network(net))

        meas = [
            Measurement(idx=1, name="v1", device_type="DCNode", device_name="dn1", meas_type="V", value=10.0, weight=1e4, valid=True),
            Measurement(idx=2, name="v2", device_type="DCNode", device_name="dn2", meas_type="V", value=9.8, weight=1e4, valid=True),
            Measurement(idx=3, name="v3", device_type="DCNode", device_name="dn3", meas_type="V", value=5.0, weight=1e4, valid=True),
            Measurement(idx=4, name="v4", device_type="DCNode", device_name="dn4", meas_type="V", value=4.95, weight=1e4, valid=True),
            Measurement(idx=5, name="pf_c1", device_type="DCDCConverter", device_name="dcdc1", meas_type="P_FROM", value=40.0, weight=1e4, valid=True),
        ]
        est = DCStateEstimator(network=net, measurements=measurement_table_from_measurements(meas), parameters=_default_se_params(), flat_start=True)
        x0 = est.initial_state().copy()
        x0[est.dcdc_start] = 0.42
        x0[est.dcdc_start + 1] = -0.39
        H = est.jacobian_sparse(x0).toarray()
        eps = 1e-6
        H_fd = np.zeros_like(H)
        for k in range(x0.size):
            xp = x0.copy(); xp[k] += eps
            xm = x0.copy(); xm[k] -= eps
            H_fd[:, k] = (est.evaluate(xp) - est.evaluate(xm)) / (2.0 * eps)
        self.assertLess(float(np.max(np.abs(H - H_fd))), 1e-8)

    def test_d03_woodbury_anchor_version_and_dedup(self):
        from scipy.sparse import csr_matrix
        from secore.se_bdr_engine import WoodburyAnchorState

        fac = SimpleNamespace(_numeric_version=1, is_woodbury_solver=False)
        res = SimpleNamespace(H=csr_matrix(np.eye(3)), x=np.ones(3))
        w = np.ones(3)
        anc = WoodburyAnchorState()
        anc.reset(res, fac, np.full(3, 0.5), weights_arr=w)
        anc.begin_or_extend_deferred(
            used_anchor_wb=False,
            wb_cum_rows=None,
            cur_factor=fac,
            cur_leverage=np.full(3, 0.5),
            prev_H=res.H,
            prev_weights=w,
            prev_x=res.x,
            add_rows=[1, 1, 2],
        )
        self.assertEqual(anc.removed_rows, [1, 2])
        solver = SimpleNamespace(last_cholmod_factor=fac)
        rows_out, _, _, _, used_anc = anc.prepare_args(
            [2, 0], prev_x=res.x, prev_H=res.H, prev_weights=w,
            cur_factor=fac, shared_aat_solver=solver, wb_max_rank=4,
        )
        self.assertTrue(used_anc)
        self.assertEqual(rows_out, [1, 2, 0])
        # 因子原地重分解后版本号变化，锚点必须自动失效
        fac._numeric_version = 2
        self.assertFalse(anc.can_direct_propagate(SimpleNamespace(_factor=fac), 3))

    def test_d06_d07_d09_meas_prefilter_fixes(self):
        from model.meas_model import MeasurementTable, MEAS_STATUS_NORMAL, MEAS_STATUS_INVALID
        from model.meas_type import DEVICE_TYPE_ACNode, MEAS_TYPE_V
        from secore.meas_prefilter import prefilter_electric_measurements, _coalesce_limit_vecs

        # D-06: 零权重行必须置 valid=False 且 status=INVALID
        tbl = MeasurementTable(
            idx=np.asarray([1, 2], dtype=np.int64),
            name=np.asarray(["m1", "m2"], dtype=object),
            device_type=np.asarray(["ACNode", "ACNode"], dtype=object),
            device_name=np.asarray(["b1", "b2"], dtype=object),
            meas_type=np.asarray(["V", "V"], dtype=object),
            weight=np.asarray([100.0, 0.0], dtype=np.float64),
            valid=np.asarray([True, True], dtype=bool),
            value=np.asarray([1.0, 1.0], dtype=np.float64),
            device_type_code=np.asarray([DEVICE_TYPE_ACNode, DEVICE_TYPE_ACNode], dtype=np.int16),
            angle_mask=np.asarray([False, False], dtype=bool),
            meas_type_code=np.asarray([MEAS_TYPE_V, MEAS_TYPE_V], dtype=np.int16),
            status_code=np.asarray([MEAS_STATUS_NORMAL, MEAS_STATUS_NORMAL], dtype=np.int16),
        )
        inv, reasons = prefilter_electric_measurements(tbl, _default_se_params(), side="ac")
        self.assertTrue(bool(inv[1]))
        self.assertFalse(bool(tbl.valid[1]))
        self.assertEqual(int(tbl.status_code[1]), MEAS_STATUS_INVALID)
        self.assertEqual(str(reasons[1]), "zero weight")

        # D-07: _coalesce_limit_vecs 异长数组不应广播崩溃
        merged = _coalesce_limit_vecs(np.asarray([np.nan, 2.0, np.nan]), np.asarray([1.0, 9.0]))
        self.assertEqual(merged.shape, (3,))
        self.assertAlmostEqual(merged[0], 1.0)
        self.assertAlmostEqual(merged[1], 2.0)

    def test_d01_d04_d13_d15_mcp_and_svg_fixes(self):
        from mcpcore import service
        from mcpcore.server import _run_silent_stdout
        from drawcore.station_svg import _as_int, StationNode, StationEdge, StationGraph, _route_station_edge

        # D-01: 越界路径必须被拦截
        outside = Path("C:/Windows/System32/drivers/etc/hosts") if sys.platform == "win32" else Path("/etc/passwd")
        with self.assertRaises(PermissionError):
            service._validate_mcp_path(outside, label="测试文件", resolve_project=False)

        # D-04: 并发调用 _run_silent_stdout 后 sys.stdout 必须还原原对象
        orig_stdout = sys.stdout
        barrier = threading.Barrier(4)
        def worker():
            def inner():
                barrier.wait(timeout=3.0)
                return 1
            _run_silent_stdout(inner)
        threads = [threading.Thread(target=worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertIs(sys.stdout, orig_stdout)

        # D-15: 超大步数必须拒绝防止 OOM
        with self.assertRaises(ValueError):
            service.simulate_frequency_response(
                system={"f_nom_hz": 50.0, "s_base_mw": 10.0, "inertia_s": 4.0},
                disturbance={"start_s": 1.0, "deficit_mw": 1.0},
                duration_s=100000.0,
                dt_s=0.001,
            )

        # D-13: _as_int(inf) 不抛 OverflowError，且母线相连换流器保持 source->target 方向
        self.assertEqual(_as_int(float("inf"), default=-1), -1)
        self.assertEqual(_as_int(float("nan"), default=-1), -1)
        ac_bus = StationNode(key="AC:1", side="AC", idx=1, name="ac1", table="ACNode", vbase=110.0, is_bus=True)
        dc_n = StationNode(key="DC:2", side="DC", idx=2, name="dc2", table="DCNode", vbase=10.0, is_bus=False)
        edge = StationEdge(source="AC:1", target="DC:2", name="vsc1", table="DCACConverter")
        g = StationGraph(nodes={"AC:1": ac_bus, "DC:2": dc_n}, edges=[edge], injections=[])
        route = _route_station_edge(edge, g, {"AC:1": (500.0, 265.0), "DC:2": (200.0, 450.0)}, {"AC": "AC:1"}, 0)
        self.assertEqual(route[0], (200.0, 265.0))  # 起点在 AC 母线上
        self.assertEqual(route[-1], (200.0, 450.0))  # 终点在 DC 节点上


if __name__ == "__main__":
    unittest.main()
