"""第 36 轮全仓超深水审计修复专项回归单测（覆盖 P0-1~P0-18 与关键 P1/P2 修复）。"""
from __future__ import annotations

import pathlib
import sys
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np
from scipy.sparse import csc_matrix, csr_matrix

ROOT_DIR = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


class TestRound36DeepAuditFixes(unittest.TestCase):
    def test_p0_02_progressive_half_reinclusion(self):
        """整批重纳入因尾部 1 条临界坏点失败时，应按 u_rel 升序截取前 50% 渐进恢复。"""
        from secore.se_bdr_engine import run_transactional_post_bdr_re_inclusion

        res_base = SimpleNamespace(converged=True, x=np.array([1.0, 2.0]), objective=1.0)
        z_true = np.array([1.0, 1.0, 1.0, 1.0])
        w = np.array([1.0, 1.0, 1.0, 1.0])
        # 4 条候选重纳入行：前 2 条极一致 (r=0.05)，后 2 条边缘 (r=1.5 试算时会爆掉)
        r_post = np.array([0.05, 0.08, 1.4, 1.5])
        calls = []

        def run_trial(sub_rows):
            calls.append(list(sub_rows))
            if any(r >= 2 for r in sub_rows):
                return SimpleNamespace(converged=False, x=np.array([1.0, 2.0]), objective=1e5, residual=np.full(len(sub_rows), 10.0))
            return SimpleNamespace(converged=True, x=np.array([1.0, 2.0]), objective=1.02, residual=np.full(len(sub_rows), 0.05))

        rollbacks = []
        ok, new_res, acc_pos, acc_rows = run_transactional_post_bdr_re_inclusion(
            res_base,
            [0, 1, 2, 3],
            orig_weights=w,
            orig_z=z_true,
            base_threshold=3.0,
            eval_z_post_fn=lambda x: z_true - r_post,
            eval_residual_fn=lambda x: r_post,
            run_trial_fn=run_trial,
            extract_trial_residuals_fn=lambda tr, rr: tr.residual,
            snapshot_fn=lambda: "snap_token",
            rollback_fn=lambda s: rollbacks.append(s),
        )
        self.assertTrue(ok)
        self.assertEqual(sorted(acc_rows), [0, 1])
        self.assertEqual(len(calls), 2)
        self.assertEqual(len(rollbacks), 1)

    def test_p0_04_08_adaptive_threshold_and_explicit_is_pseudo(self):
        """验证中等粗差群不被误判欠标定，且显式 is_pseudo 正确区分低权重真实量测。"""
        from secore.se_math import compute_adaptive_bad_threshold, unmask_pseudo_paired_gross_errors

        rng = np.random.default_rng(3601)
        # 200 条标准高斯测点 + 10 条 8σ 粗差
        u = np.concatenate([np.abs(rng.normal(0.0, 1.0, 200)), np.full(10, 8.0)])
        w = np.ones_like(u)
        res = u / np.sqrt(w)
        tau_eff, _ = compute_adaptive_bad_threshold(4.0, int(u.size), weights=w, residual=res)
        # 应维持接近基线阈值，不可被 10 条粗差抬高吞掉粗差
        self.assertLessEqual(float(tau_eff), 6.0)

        # 低权重真实测点（如蒸汽比焓 w=0.01）与配对伪量测同被显式 is_pseudo 区分
        H = csr_matrix(np.array([[1.0], [1.0]]))
        w2 = np.array([0.01, 1e-4])
        # 真实测点与伪量测分担同一自由度，伪量测有较大加权残差 sqrt(1e-4)*600=6.0 > 4.0
        r2 = np.array([10.0, -600.0])
        is_pseudo = np.array([False, True])
        rn = np.array([1.0, 3.0])
        crit = np.array([True, False])
        lev = np.array([0.99, 0.01])
        z_vals = np.array([1000.0, 700.0])
        unmasked = unmask_pseudo_paired_gross_errors(
            H, r2, w2, lev, rn, crit, is_pseudo=is_pseudo, z_values=z_vals
        )
        self.assertIn(0, unmasked.tolist())
        self.assertGreater(float(rn[0]), 4.0)

    def test_p0_06_15_native_upwind_hermite_no_underflow(self):
        """验证 C++ 原生迎风混合核在极小 m_reg 下无 NaN 且活跃区精确无偏、过渡区 C1 光滑。"""
        from secore.native_kernels import eval_fluid_upwind_mix_native, is_native_kernels_available

        if not is_native_kernels_available():
            self.skipTest("原生 C++ 扩展不可用")

        # 极端小 m_reg = 1e-200（m_reg*m_reg 下溢为 0，旧公式产生 NaN）
        x = np.array([100.0, 80.0], dtype=np.float64)
        flow = np.array([1.0, 5e-7], dtype=np.float64)
        he_k = np.array([0, 1], dtype=np.int32)
        he_edge = np.array([0, 1], dtype=np.int32)
        he_inflow_sign = np.array([1.0, 1.0], dtype=np.float64)
        self_col = np.array([1, 0], dtype=np.int32)
        he_other_col = np.array([0, 1], dtype=np.int32)
        he_loss = np.array([0.0, 0.0], dtype=np.float64)
        he_amb = np.array([20.0, 20.0], dtype=np.float64)

        out = eval_fluid_upwind_mix_native(
            x, flow, he_k, he_edge, he_inflow_sign, self_col, he_other_col,
            he_loss, he_amb, 1.0e-6, 1.0e-6, 1.0e-200,
        )
        self.assertIsNotNone(out)
        self.assertTrue(np.all(np.isfinite(out)))
        # 活跃区 flow=1.0 >= eps_q=1e-6：w_up = 1.0，残差 = 1.0*(80.0 - 100.0) / (1.0 + eps_gate)
        self.assertAlmostEqual(float(out[0]), -20.0 / (1.0 + 1.0e-6), places=9)

        # 过渡区 q = 0.5 * eps_q：t = 0.5 -> s(t) = t^2*(3-2t) = 0.5 -> w_up = 0.5*q0
        eps_q = 1.0e-3
        q0 = 0.5 * eps_q
        out_c = eval_fluid_upwind_mix_native(
            x, np.array([q0, 1.0]), he_k, he_edge, he_inflow_sign, self_col, he_other_col,
            he_loss, he_amb, eps_q, eps_q, 1.0e-6,
        )
        self.assertIsNotNone(out_c)
        w_expected = 0.5 * q0
        self.assertAlmostEqual(float(out_c[0]), w_expected * (-20.0) / (w_expected + eps_q), places=9)

    def test_p0_12_native_parse_meas_bool_tokens_and_status(self):
        """验证 C++ parse_meas_bulk_bytes 识别 true/False/1.0/0.0 及 valid=0 与 status=0 自洽置 INVALID。"""
        from model.meas_model import MEAS_STATUS_INVALID, MEAS_STATUS_NORMAL, MEAS_STATUS_REMOVED
        from secore.native_kernels import is_native_kernels_available, parse_meas_bulk_bytes_native

        if not is_native_kernels_available():
            self.skipTest("原生 C++ 扩展不可用")

        raw = (
            b"# 1 m1 ACNode n1 V 100.0 true 1.0 0\n"
            b"# 2 m2 ACNode n1 V 100.0 false 1.0 0\n"
            b"# 3 m3 ACNode n1 V 100.0 1.0 1.0 0\n"
            b"# 4 m4 ACNode n1 V 100.0 0.0 1.0 0\n"
        )
        idx_arr = np.zeros(4, dtype=np.int64)
        w_arr = np.zeros(4, dtype=np.float64)
        val_arr = np.zeros(4, dtype=np.float64)
        valid_arr = np.zeros(4, dtype=bool)
        status_arr = np.zeros(4, dtype=np.int16)
        dt_arr = np.zeros(4, dtype=np.int16)
        mt_arr = np.zeros(4, dtype=np.int16)
        dn_id = np.zeros(4, dtype=np.int32)
        res = parse_meas_bulk_bytes_native(
            raw, 10, 1, 3, 4, 5, 6, 7, 8, 9,
            MEAS_STATUS_NORMAL, MEAS_STATUS_INVALID, MEAS_STATUS_REMOVED,
            {b"ACNode": 1}, {b"V": 1}, {b"0": MEAS_STATUS_NORMAL},
            idx_arr, w_arr, val_arr, valid_arr, status_arr, dt_arr, mt_arr, dn_id,
        )
        self.assertIsNotNone(res)
        self.assertEqual(valid_arr.tolist(), [True, False, True, False])
        self.assertEqual(
            status_arr.tolist(),
            [MEAS_STATUS_NORMAL, MEAS_STATUS_INVALID, MEAS_STATUS_NORMAL, MEAS_STATUS_INVALID],
        )

    def test_p0_16_17_18_ca_vset_and_efile_double_quotes(self):
        """验证变压器电流标幺折算、缺失电压设定值不除 vbase 及 E 文件双引号含空格解析。"""
        from cacore.hybrid_ca import collect_limit_risks
        from efile_read import _read_efile_rows, efile_factory_from_rows
        from model.array_common import _voltage_set_column

        # P0-17: 缺失电压设定值回填 1.0 p.u.，而非 1.0 / 220.0
        rows_v = [["1", ""], ["2", "231.0"]]
        v_pu = _voltage_set_column(rows_v, {"idx": 0, "v_set": 1}, "v_set", np.array([1, 2]), {1: 220.0, 2: 220.0})
        self.assertAlmostEqual(float(v_pu[0]), 1.0, places=9)
        self.assertAlmostEqual(float(v_pu[1]), 1.05, places=9)

        # P0-18 & P1-28: 双引号含空格 + 名称列保留字符串不转浮点
        with tempfile.TemporaryDirectory() as td:
            ep = pathlib.Path(td) / "dq.e"
            ep.write_text(
                '<ACNode>\n'
                '@ idx name vbase\n'
                '# 1 "10kV Bus A" 10.0\n'
                '# 2 "100" 220.0\n'
                '</ACNode>\n',
                encoding="utf-8",
            )
            parsed = _read_efile_rows(ep)
            self.assertEqual(len(parsed["ACNode"]["rows"]), 2)
            self.assertEqual(parsed["ACNode"]["rows"][0][1], '"10kV Bus A"')
            model = efile_factory_from_rows(parsed)
            self.assertIsInstance(model.ACNode[1].name, str)

        # P0-16: 220kV/10kV 变压器标幺电流均为 0.8 p.u.，按高压侧折算不因低压侧变比虚放大误报越限
        n_hi = SimpleNamespace(idx=1, vbase=220.0, voltage=1.0, run_stat=1, is_alive=True)
        n_lo = SimpleNamespace(idx=2, vbase=10.0, voltage=1.0, run_stat=1, is_alive=True)
        tr = SimpleNamespace(
            idx=1, name="T1", i_node=1, j_node=2, i_c=0.8, j_c=0.8, i_p=0.8, i_q=0.0, j_p=-0.8, j_q=0.0,
            run_stat=1, is_alive=True,
        )
        net = SimpleNamespace(p_base=100.0, p_base_kW=100000.0, u_scale=1.0, p_scale=1.0, i_scale=1.0)
        res = SimpleNamespace(
            network=net,
            ac_network=SimpleNamespace(nodes=[n_hi, n_lo], transformers=[tr], generators=[], loads=[], branches=[], three_winding_transformers=[]),
            dc_network=SimpleNamespace(nodes=[], generators=[], loads=[], branches=[], dcdc_converters=[]),
            dcac_converters=[],
        )
        # 高压侧额定电流基准 I_base_hi = 100000 / (1000*sqrt(3)*220) ≈ 0.2624 kA，0.8 p.u. ≈ 0.21 kA < 0.30 kA
        risks = collect_limit_risks(res, {"ACTransformer": {1: {"i_max": 0.30}}}, "N-0")
        self.assertEqual(len(risks), 0)

    def test_p1_mkl_nan_guard_builder_snapshot_and_misc(self):
        """验证 MKL NaN 拒入、SparseJacobianBuilder 快照隔离、switching_status 与 algorithm_parameters。"""
        from algorithm_parameters import StateEstimationParameters
        from model.switching_status import normalize_switching_device_fields, switching_status_columns
        from secore.mkl_pardiso import build_upper_csr_from_aat
        from secore.se_math import SparseJacobianBuilder

        # P1-15: NaN 输入显式抛出 ValueError 拒绝污染 PARDISO 句柄
        a_nan = csc_matrix(np.array([[1.0, np.nan], [0.0, 1.0]]))
        with self.assertRaises(ValueError):
            build_upper_csr_from_aat(a_nan)

        # P1-13: 外部就地篡改 rows 数组不破坏已录制模式
        b = SparseJacobianBuilder((3, 3))
        r_arr = np.array([0, 1], dtype=np.int32)
        c_arr = np.array([0, 1], dtype=np.int32)
        b.add_many(r_arr, c_arr, np.array([2.0, 3.0]))
        m1 = b.to_csr().toarray()
        r_arr[0] = 2  # 外部篡改
        b2 = SparseJacobianBuilder((3, 3))
        b2.add_many(np.array([0, 1], dtype=np.int32), c_arr, np.array([2.0, 3.0]))
        self.assertTrue(np.allclose(m1, b2.to_csr().toarray()))

        # switching_status: "--" / "null" / NaN 不崩溃
        dev = SimpleNamespace(status="--", closed_status=float("nan"), closed_status_set="null")
        normalize_switching_device_fields(dev)
        self.assertEqual(dev.closed_status_set, 1)
        leg, cset, cstat = switching_status_columns([["--", "null"], ["0", "NaN"]], {"status": 0, "closed_status": 1})
        self.assertEqual(cset.tolist(), [1.0, 0.0])

        # algorithm_parameters: 拒绝 bool 覆写浮点参数
        p = StateEstimationParameters(
            tol=1e-5, max_iter=50, diff_step=1e-6, flat_start=True, bad_threshold=3.0, max_remove=10,
            targeted_pseudo_measurement_max=100, targeted_pseudo_measurement_redundancy_ratio=1.0,
            targeted_pseudo_measurement_step=10, voltage_floor=0.1, min_current_voltage=0.1,
            power_flow_tol=1e-6, power_flow_max_iter=50, power_flow_min_voltage=0.5,
        )
        with self.assertRaises(ValueError):
            p.with_overrides(voltage_min=True)


if __name__ == "__main__":
    unittest.main()
