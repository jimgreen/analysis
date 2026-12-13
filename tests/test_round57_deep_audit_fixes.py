"""第 57 轮全仓超深水漏洞审计回归单元测试（覆盖全部 P0 / P1 / P2 实锤缺陷）。"""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.sparse import csr_matrix

from algorithm_parameters import PowerFlowParameters, load_se_parameters
from lfcore.ac_lf import ACPowerFlowCalc
from lfcore.dc_lf import DCPowerFlowCalc
from mcpcore.service import _resolve_se_parameters
from model.ac_model import ACBranch, ACBus, ACGenerator, ACLoad, ACNode, ACPowerNetwork, ACZeroBranch
from model.dc_model import DCBranch, DCGenerator, DCLoad, DCNode, DCPowerNetwork, DCZeroBranch
from model.hybrid_model import DCACConverter, HybridPowerNetwork
from model.meas_array_model import (
    _build_meas_ppc_from_measurement_file,
    _build_meas_ppc_from_measurement_file_array_only,
    measurement_table_from_meas_ppc,
)
from model.meas_model import (
    MEAS_STATUS_NORMAL,
    MEAS_STATUS_PSEUDO,
)
from model.multi_energy_model import EnergyCoupling, EnergyTerminal
from secore.ac_se import ACStateEstimator
from secore.meas_prefilter import (
    check_device_bounds_violation,
    check_single_fluid_measurement_prefilter,
    prefilter_multi_energy_coupling_measurements,
)
from secore.se_math import (
    CholmodAAtNormalEquationPlan,
    run_equilibrated_alm_manifold_projection,
    select_dominant_critical_outliers_for_reanchor,
)
from secore.se_wls_solver import (
    run_tangent_box_newton_polish,
    verify_tangent_kkt_converged,
)


class TestRound57DeepAuditFixes(unittest.TestCase):
    """验证第 57 轮审计锁定的全仓关键漏洞已彻底根治。"""

    def test_p0_ac_lf_write_ppc_result_reordered_nodes_and_empty_bus(self) -> None:
        """P0-1: _write_ppc_result_to_network 不得对 NumPy 行数组使用 or 导致 ValueError。"""
        net = ACPowerNetwork()
        n1 = ACNode(idx=1, vbase=10.0, voltage=1.0, angle=0.0, run_stat=1)
        n2 = ACNode(idx=2, vbase=10.0, voltage=1.0, angle=0.0, run_stat=1)
        b1 = ACBus(idx=1, nodes=[n1])
        b2 = ACBus(idx=2, nodes=[])  # 空 bus.nodes 触发回退路径
        net.nodes = [n1, n2]
        net.buses = [b1, b2]
        net.generators = [ACGenerator(idx=1, node=1, control_type="PH", p_set=0.0, q_set=0.0, v_set=1.02, run_stat=1)]
        net.loads = [ACLoad(1, 2, 1.0, 1.0, 0.0, 0.0, 0.2, 1.0, 0.0, 0.0, 1)]
        net.branches = [ACBranch(idx=1, i_node=1, j_node=2, r=0.01, x=0.05, b=0.0, run_stat=1)]
        lf_params = PowerFlowParameters(tol=1e-8, max_iter=30, min_voltage=1e-4, divergence_threshold=1e8)
        calc = ACPowerFlowCalc(net, parameters=lf_params)
        rc = calc.run()
        self.assertEqual(rc, 0)
        # 故意反转 network.nodes 顺序以触发 else 分支（原 L4170 必抛 ValueError）
        net.nodes = [n2, n1]
        calc.write_array_result_to_network(net)
        self.assertTrue(math.isfinite(float(n1.voltage)))
        self.assertTrue(math.isfinite(float(n2.voltage)))
        self.assertTrue(math.isfinite(float(b2.voltage)))

    def test_p1_zero_branch_conflicting_v_set_raises_under_default_topology(self) -> None:
        """P1-15: 默认拓扑预缩并路径下，零阻抗短接异压/异角定压源必须抛出 ValueError。"""
        # AC 跨中间节点零阻抗短接不同设定值平衡机
        ac_net = ACPowerNetwork()
        ac_net.nodes = [
            ACNode(idx=1, vbase=10.0, voltage=1.0, angle=0.0, run_stat=1),
            ACNode(idx=2, vbase=10.0, voltage=1.0, angle=0.0, run_stat=1),
            ACNode(idx=3, vbase=10.0, voltage=1.05, angle=0.5, run_stat=1),
        ]
        ac_net.generators = [
            ACGenerator(idx=1, node=1, control_type="PH", p_set=0.0, q_set=0.0, v_set=1.0, run_stat=1),
            ACGenerator(idx=2, node=3, control_type="PH", p_set=0.0, q_set=0.0, v_set=1.05, run_stat=1),
        ]
        ac_net.zero_branches = [
            ACZeroBranch(idx=1, i_node=1, j_node=2, run_stat=1),
            ACZeroBranch(idx=2, i_node=2, j_node=3, run_stat=1),
        ]
        lf_params = PowerFlowParameters(tol=1e-8, max_iter=30, min_voltage=1e-4, divergence_threshold=1e8)
        with self.assertRaises(ValueError):
            ACPowerFlowCalc(ac_net, parameters=lf_params).prepare()

        # DC 跨中间节点零阻抗短接不同定压源
        dc_net = DCPowerNetwork()
        dc_net.nodes = [
            DCNode(idx=1, vbase=10.0, voltage=1.0, run_stat=1),
            DCNode(idx=2, vbase=10.0, voltage=1.0, run_stat=1),
            DCNode(idx=3, vbase=10.0, voltage=1.05, run_stat=1),
        ]
        dc_net.generators = [
            DCGenerator(idx=1, node=1, control_type="V", p_set=0.0, v_set=1.0, i_set=0.0, run_stat=1),
            DCGenerator(idx=2, node=3, control_type="V", p_set=0.0, v_set=1.05, i_set=0.0, run_stat=1),
        ]
        dc_net.zero_branches = [
            DCZeroBranch(idx=1, i_node=1, j_node=2, run_stat=1),
            DCZeroBranch(idx=2, i_node=2, j_node=3, run_stat=1),
        ]
        with self.assertRaises(ValueError):
            DCPowerFlowCalc(dc_net, parameters=lf_params).prepare()

    def test_p2_lf_run_same_result_mode_preserves_prepared_state(self) -> None:
        """P2-7: prepare() 后以相同 result_mode 调用 run() 不得清空 node_pos / alive_nodes。"""
        ac_net = ACPowerNetwork()
        ac_net.nodes = [
            ACNode(idx=1, vbase=10.0, voltage=1.0, angle=0.0, run_stat=1),
            ACNode(idx=2, vbase=10.0, voltage=1.0, angle=0.0, run_stat=1),
        ]
        ac_net.generators = [ACGenerator(idx=1, node=1, control_type="PH", p_set=0.0, q_set=0.0, v_set=1.0, run_stat=1)]
        ac_net.loads = [ACLoad(1, 2, 1.0, 1.0, 0.0, 0.0, 0.2, 1.0, 0.0, 0.0, 1)]
        ac_net.branches = [ACBranch(idx=1, i_node=1, j_node=2, r=0.01, x=0.05, b=0.0, run_stat=1)]
        lf_params = PowerFlowParameters(tol=1e-8, max_iter=30, min_voltage=1e-4, divergence_threshold=1e8)
        ac_calc = ACPowerFlowCalc(ac_net, parameters=lf_params, result_mode="full")
        ac_calc.keep_node_objects = True
        ac_calc.prepare()
        prev_pos = dict(ac_calc.node_pos)
        self.assertEqual(len(prev_pos), 2)
        self.assertEqual(ac_calc.run(result_mode="full"), 0)
        self.assertEqual(ac_calc.node_pos, prev_pos)
        self.assertTrue(ac_calc.keep_node_objects)

        dc_net = DCPowerNetwork()
        dc_net.nodes = [
            DCNode(idx=1, vbase=10.0, voltage=1.0, run_stat=1),
            DCNode(idx=2, vbase=10.0, voltage=1.0, run_stat=1),
        ]
        dc_net.generators = [DCGenerator(idx=1, node=1, control_type="V", p_set=0.0, v_set=1.0, i_set=0.0, run_stat=1)]
        dc_net.loads = [DCLoad(1, 2, 1.0, 1.0, 0.0, 0.0, 1)]
        dc_net.branches = [DCBranch(idx=1, i_node=1, j_node=2, r=0.02, run_stat=1)]
        dc_calc = DCPowerFlowCalc(dc_net, parameters=lf_params, result_mode="full")
        dc_calc.prepare()
        dc_calc.keep_node_objects = True
        dc_calc.alive_nodes = list(dc_net.nodes)
        self.assertEqual(dc_calc.run(result_mode="full"), 0)
        self.assertEqual(len(dc_calc.alive_nodes), 2)
        self.assertTrue(dc_calc.keep_node_objects)

    def test_p1_energy_coupling_direction_follows_endpoint_domains(self) -> None:
        """P1-13: EnergyCoupling 方向属性优先依据实际端点域 t1.domain / t2.domain。"""
        cpl = EnergyCoupling(
            table_name="AcE2Gas",
            idx=1,
            name="C_REV",
            run_stat=1,
            t1=EnergyTerminal(domain="gas", device_type="GasLoad", device_idx=1, reference_field="idx_gas_load_t1"),
            t2=EnergyTerminal(domain="ac", device_type="ACGenerator", device_idx=1, reference_field="idx_ac_gen_t2"),
            control_type="FLOW",
            g2e_coeff=2.5,
            e2g_coeff=None,
        )
        self.assertEqual(cpl.gas_electric_direction, "G2E")
        self.assertEqual(cpl.gas_electric_coeff, 2.5)
        self.assertTrue(cpl.supports_energy_balance)

    def test_p1_hybrid_model_topo_blocks_conflicting_dcac_and_keeps_pv_auto_slack(self) -> None:
        """P1-14: HybridPowerNetwork.topo() 拦截 (PH, V) 双侧冲突 DCAC 且死岛占位不擦除独立 PV 孤岛自动平衡机。"""
        # 1) 双侧构网冲突 (PH, V) DCAC 不得点亮无源死 DC 岛
        ac1 = ACPowerNetwork()
        ac1.nodes = [ACNode(idx=1, vbase=10.0, voltage=1.0, angle=0.0, run_stat=1)]
        ac1.generators = [ACGenerator(idx=1, node=1, control_type="PH", p_set=0.0, q_set=0.0, v_set=1.0, run_stat=1)]
        dc1 = DCPowerNetwork()
        dc1.nodes = [DCNode(idx=10, vbase=10.0, voltage=1.0, run_stat=1)]
        conv1 = DCACConverter(
            idx=1, ac_node=1, dc_node=10, r1=0.01, r2=0.01,
            ac_control_type="PQ", dc_control_type="V",
            p_ac_set=0.0, q_ac_set=0.0, v_ac_set=1.0, v_dc_set=1.0, run_stat=1,
        )
        # 模拟外部篡改/反序列化得到双侧构网冲突 (PH, V) 换流器
        conv1.ac_control_type = "PH"
        hyb = HybridPowerNetwork(ac1, dc1, [conv1], [])
        hyb.topo()
        self.assertFalse(any(isl.is_alive for isl in hyb.dc.islands))

        # 2) 无物理 Slack 的独立 AC PV 孤岛挂接死 DC 岛上的 DCAC(PH)，第二趟 topo 仍保留自动平衡机 slack_nodes
        ac2 = ACPowerNetwork()
        ac2.nodes = [
            ACNode(idx=1, vbase=10.0, voltage=1.0, angle=0.0, run_stat=1),
            ACNode(idx=2, vbase=10.0, voltage=1.0, angle=0.0, run_stat=1),
        ]
        ac2.generators = [
            ACGenerator(idx=1, node=1, control_type="PV", p_set=10.0, q_set=0.0, v_set=1.0, p_max=50.0, run_stat=1)
        ]
        ac2.loads = [ACLoad(1, 2, 1.0, 1.0, 0.0, 0.0, 0.2, 1.0, 0.0, 0.0, 1)]
        ac2.branches = [ACBranch(idx=1, i_node=1, j_node=2, r=0.01, x=0.05, b=0.0, run_stat=1)]
        dc2 = DCPowerNetwork()
        dc2.nodes = [DCNode(idx=10, vbase=10.0, voltage=1.0, run_stat=1)]
        conv2 = DCACConverter(
            idx=1, ac_node=1, dc_node=10, r1=0.01, r2=0.01,
            ac_control_type="PH", dc_control_type="NONE",
            p_ac_set=0.0, q_ac_set=0.0, v_ac_set=1.0, v_dc_set=1.0, run_stat=1,
        )
        hyb2 = HybridPowerNetwork(ac2, dc2, [conv2], [])
        hyb2.topo()
        self.assertTrue(len(hyb2.ac.islands) == 1 and hyb2.ac.islands[0].is_alive)
        self.assertGreaterEqual(len(hyb2.ac.islands[0].slack_nodes), 1)

    def test_p1_meas_array_model_implicit_close_before_next_block(self) -> None:
        """P1-16: 慢路径量测解析器遇到省略 </Measurement> 后的新块开标签时正常结束量测块。"""
        content = (
            "<Measurement>\n"
            "@ idx name dev_type dev_name meas_type weight valid value status\n"
            "# 1 M1 ACNode N1 V 100.0 1 1.0 0\n"
            "<ACNode>\n"
            "@ idx name vbase\n"
            "# 1 N1 10.0\n"
            "</ACNode>\n"
        )
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "combined.e"
            p.write_text(content, encoding="utf-8")
            ppc_fast = _build_meas_ppc_from_measurement_file_array_only(p)
            ppc_full = _build_meas_ppc_from_measurement_file(p)
            tbl_fast = measurement_table_from_meas_ppc(ppc_fast, include_strings=False)
            tbl_full = measurement_table_from_meas_ppc(ppc_full, include_strings=True)
            self.assertEqual(int(tbl_fast.idx.size), 1)
            self.assertEqual(int(tbl_full.idx.size), 1)
            self.assertEqual(int(tbl_full.idx[0]), 1)

    def test_p2_mcp_resolve_se_parameters_string_booleans(self) -> None:
        """P2-6: _resolve_se_parameters 对字符串 'false' 正确解析为 False，不因 bool('false') 反转。"""
        eff, _ = _resolve_se_parameters(
            flat_start="false",
            enable_measurement_prefilter="false",
        )
        self.assertFalse(eff.flat_start)
        self.assertFalse(eff.enable_measurement_prefilter)

    def test_p1_tangent_kkt_and_polish_reject_false_conv_and_mask_zero_weight_inf(self) -> None:
        """P1-1 & P1-2: 切空间核验/精修拒绝大目标/小目标伪收敛，并正确屏蔽零权行 Inf 残差与 NaN 权重。"""
        H = csr_matrix(np.diag([1.0, 1.0]))
        w = np.array([1.0, 1.0], dtype=np.float64)
        rhs = np.array([0.25, 0.0], dtype=np.float64)
        x = np.array([1.0, 1.0], dtype=np.float64)
        ok_big, _ = verify_tangent_kkt_converged(
            x,
            rhs,
            H=H,
            weight=w,
            v_cols=np.array([0, 1], dtype=np.intp),
            v_min=0.5,
            v_max=1.5,
            tol=1e-8,
            obj_cur=1.0e8,
        )
        self.assertFalse(ok_big)

        ok_small, _ = verify_tangent_kkt_converged(
            x,
            np.array([0.05, 0.0], dtype=np.float64),
            H=H,
            weight=w,
            v_cols=np.array([0, 1], dtype=np.intp),
            v_min=0.5,
            v_max=1.5,
            tol=1e-8,
            obj_cur=2.0e-3,
        )
        self.assertFalse(ok_small)

        H3 = csr_matrix(np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=np.float64))
        w3 = np.array([1.0, 1.0, float("nan")], dtype=np.float64)
        z_target = np.array([1.0, 1.0, float("inf")], dtype=np.float64)

        def _eval_zr(xv):
            ze = np.array([xv[0], xv[1], xv[0] + xv[1]], dtype=np.float64)
            rr = np.array([z_target[0] - ze[0], z_target[1] - ze[1], float("inf")], dtype=np.float64)
            oo = 0.5 * (rr[0] ** 2 + rr[1] ** 2)
            return ze, rr, oo

        out = run_tangent_box_newton_polish(
            np.array([1.1, 0.9], dtype=np.float64),
            np.array([-0.1, 0.1, float("inf")], dtype=np.float64),
            0.01,
            w3,
            eval_zr_fn=_eval_zr,
            jac_fn=lambda _x: H3,
            v_cols=np.array([0, 1], dtype=np.intp),
            v_min=0.5,
            v_max=1.5,
            tol=1e-8,
            max_steps=5,
        )
        self.assertIsNotNone(out)
        x_f, _zf, _rf, o_f, steps_f, _dx_f, conv_f = out
        self.assertTrue(conv_f)
        self.assertGreaterEqual(steps_f, 1)
        self.assertLess(o_f, 1e-12)
        self.assertTrue(np.allclose(x_f, [1.0, 1.0], atol=1e-6))

    def test_p1_reanchor_explicit_zero_and_nan_threshold_and_prefilter_nan_factor(self) -> None:
        """P1-3: 显式零元不污染主导性认证，NaN 门限与 NaN 倍数均不失效。"""
        H_ez = csr_matrix(
            (np.array([1.0, 0.0, 1.0], dtype=np.float64), np.array([0, 1, 1], dtype=np.int32), np.array([0, 2, 3], dtype=np.int32)),
            shape=(2, 2),
        )
        picked = select_dominant_critical_outliers_for_reanchor(
            H_ez,
            critical_rows=[1],
            usable_rows=[0],
            normalized=np.array([30.0, 20.0], dtype=np.float64),
            weights=np.array([10.0, 10.0], dtype=np.float64),
            base_threshold=3.0,
        )
        self.assertEqual(len(picked), 1)
        self.assertEqual(picked[0][0], 1)

        H_coup = csr_matrix(np.array([[1.0, 1.0], [0.0, 1.0]], dtype=np.float64))
        picked_nan = select_dominant_critical_outliers_for_reanchor(
            H_coup,
            critical_rows=[1],
            usable_rows=[0],
            normalized=np.array([40.0, 20.0], dtype=np.float64),
            weights=np.array([10.0, 10.0], dtype=np.float64),
            base_threshold=3.0,
            row_thresholds=np.array([float("nan"), 3.0], dtype=np.float64),
        )
        self.assertEqual(picked_nan, [])

        viol = check_device_bounds_violation(
            np.array([1.0e9], dtype=np.float64),
            lower=None,
            upper=np.array([10.0], dtype=np.float64),
            factor=float("nan"),
        )
        self.assertTrue(bool(viol[0]))

    def test_p1_cholmod_aat_plan_cleans_nonfinite_weights(self) -> None:
        """P1-4: CholmodAAtNormalEquationPlan 清洗 NaN/Inf 权重并在 scale=0 防 0*Inf=NaN。"""
        H = csr_matrix(np.array([[1.0, 0.0], [0.0, 2.0]], dtype=np.float64))
        plan = CholmodAAtNormalEquationPlan.from_jacobian(H)
        A, rhs = plan.assemble(H, np.array([1.5, float("inf")], dtype=np.float64), np.array([1.0, float("nan")], dtype=np.float64))
        self.assertTrue(np.all(np.isfinite(A.data)))
        self.assertTrue(np.all(np.isfinite(rhs)))
        H_inf = csr_matrix(np.array([[float("inf"), 0.0], [0.0, 2.0]], dtype=np.float64))
        A0, rhs0 = plan.assemble(H_inf, np.array([1.0, 1.0], dtype=np.float64), np.array([0.0, 0.0], dtype=np.float64), uniform_weight=0.0)
        self.assertTrue(np.all(A0.data == 0.0))
        self.assertTrue(np.all(rhs0 == 0.0))

    def test_p1_p2_prefilter_fluid_default_and_coupling_no_collateral(self) -> None:
        """P1-5 & P2-3: 流体对象预过滤默认拒绝外部 status=3；耦合多表冲突兜底不连坐零误差健康表。"""
        params = SimpleNamespace(
            enable_measurement_prefilter=True,
            enable_cross_measurement_prefilter=True,
            prefilter_coupling_conflict_ratio=4.0,
        )
        reason = check_single_fluid_measurement_prefilter(
            value=5.0,
            weight=100.0,
            valid=True,
            status=MEAS_STATUS_PSEUDO,
            meas_type="PRESSURE",
            params=params,
        )
        self.assertNotEqual(reason, "")

        plan = SimpleNamespace(
            controlled_measurement_rows=[0],
            dependent_measurement_rows=[1, 2, 3],
            t1_scale=1.0,
            t2_scale=1.0,
            controlled=SimpleNamespace(key="c"),
            t1=SimpleNamespace(key="c"),
            t2=SimpleNamespace(key="d"),
            controlled_setpoint=26.0,
            dependent_setpoint=0.0,
            electric_heat=False,
            gas_heat=False,
        )
        z_vec = np.array([12.0, 26.0, 50.0, 50.0], dtype=np.float64)
        w_vec = np.ones(4, dtype=np.float64)
        valid_vec = np.ones(4, dtype=bool)
        status_vec = np.full(4, MEAS_STATUS_NORMAL, dtype=np.int16)
        n_drop, dropped = prefilter_multi_energy_coupling_measurements(
            [plan],
            z_vec,
            w_vec,
            valid_vec,
            status_vec,
            params,
        )
        dropped_rows = {r for r, _ in dropped}
        self.assertGreater(n_drop, 0)
        self.assertNotIn(1, dropped_rows)  # 行 1 (26.0 == p_ref) 绝不被连坐
        self.assertIn(2, dropped_rows)
        self.assertIn(3, dropped_rows)

    def test_p2_alm_projection_fingerprint_detects_cross_row_migration(self) -> None:
        """P2-2: run_equilibrated_alm_manifold_projection 结构指纹纳入行非零分布，跨行迁移能正确解冻新列。"""
        call_count = {"n": 0}

        def _eval_fn(xv):
            eq_val = xv[0] + xv[1] - 1.0
            ze = np.array([xv[0], xv[1], eq_val], dtype=np.float64)
            r = np.array([0.0 - xv[0], 0.0 - xv[1], 0.0 - eq_val], dtype=np.float64)
            return ze, r

        def _jac_fn(_xv):
            call_count["n"] += 1
            if call_count["n"] == 1:
                return csr_matrix(np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]], dtype=np.float64))
            # 展平 indices 同为 [0, 1, 0]，但列 1 从行 1 迁移到等式行 2
            return csr_matrix(np.array([[1.0, 0.0], [0.0, 0.0], [1.0, 1.0]], dtype=np.float64))

        x0 = np.array([0.0, 0.0], dtype=np.float64)
        ze0, r0 = _eval_fn(x0)
        x_out, _ze, r_out, did, _err = run_equilibrated_alm_manifold_projection(
            x0,
            ze0,
            r0,
            np.array([1.0, 1.0, 1.0e4], dtype=np.float64),
            np.array([2], dtype=np.int64),
            evaluate_fn=_eval_fn,
            jacobian_fn=_jac_fn,
            max_outer=3,
            max_inner=4,
            tol_eq=1.0e-5,
            gamma=1.0e3,
        )
        self.assertTrue(did)
        self.assertGreater(abs(float(x_out[1])), 1.0e-3)
        self.assertLess(abs(float(r_out[2])), 1.0e-2)

    def test_p1_ac_ghost_escape_preserves_angle_ref_and_handles_dense_y(self) -> None:
        """P1-7: AC 幽灵分岔状态构造不篡改相角参考母线且兼容稠密 Y 矩阵与零阻抗分量。"""
        est = ACStateEstimator.__new__(ACStateEstimator)
        est.n_nodes = 3
        est.n_angle = 2
        est.n_state = 5
        est.voltage_floor = 0.1
        est.voltage_min = 0.2
        est.voltage_max = 1.8
        est._effective_voltage_min = lambda: 0.2
        est._angle_unpack_nodes = np.array([1, 2], dtype=np.int64)
        est._angle_unpack_cols = np.array([0, 1], dtype=np.int64)
        est._voltage_unpack_nodes = np.array([0, 1, 2], dtype=np.int64)
        est._voltage_unpack_cols = np.array([0, 1, 2], dtype=np.int64)
        est.zero_tie_component_by_pos = np.array([0, 1, 1], dtype=np.int32)
        est.zero_tie_components = {1: np.array([1, 2], dtype=np.int32)}
        est.Y = np.array(
            [
                [10.0 - 10.0j, -10.0 + 10.0j, 0.0],
                [-10.0 + 10.0j, 10.0 - 10.0j, 0.0],
                [0.0, 0.0, 0.0],
            ],
            dtype=np.complex128,
        )
        est._unpack_state = lambda xv: (
            np.array([0.0, float(xv[0]), float(xv[1])], dtype=np.float64),
            np.array([float(xv[2]), float(xv[3]), float(xv[4])], dtype=np.float64),
        )
        x_in = np.array([0.3, 0.3, 1.0, 0.2, 0.2], dtype=np.float64)
        res = est._build_ac_ghost_branch_escape_state(x_in)
        self.assertIsNotNone(res)
        x_flip, flipped_nodes, _lo, _hi = res
        self.assertEqual(set(flipped_nodes), {1, 2})
        self.assertAlmostEqual(float(x_flip[3]), float(x_flip[4]), places=9)
        self.assertGreater(float(x_flip[3]), 0.85)


if __name__ == "__main__":
    unittest.main()
