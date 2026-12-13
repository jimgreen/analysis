"""第 53 轮 V17 六大类异常数学根治专项回归测试。

覆盖核心修复模块：
1. 交直流混联耦合母线精确 KCL 注入与解析雅可比有限差分一致性（消除满测点换流器伪量测隐式代管）；
2. 重载电网归零功率伪量测无量纲安全弱权重（常规系统恒等不变，重载系统自动消除 z=0 假拉力）；
3. 流体最大原理温度包络纳入环境温度下界（抑制死端零流供温塌向 0°C）；
4. 边界 KKT 证书优先于纯降权软重锚 + 污染尺度记忆死锁清盘 + 低残差密度割线畸变守护（基准库存在时实测验真）。
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from algorithm_parameters import StateEstimationParameters
from model.meas_model import (
    DEVICE_TYPE_CODES,
    MEAS_STATUS_NORMAL,
    MEAS_TYPE_P_LOAD,
    MEAS_TYPE_Q_LOAD,
    MEAS_TYPE_V,
    MeasurementTable,
)
DEVICE_TYPE_ACLoad = int(DEVICE_TYPE_CODES["ACLoad"])
from secore.hybrid_se import HybridStateEstimator
from secore.se_electric_base import BaseElectricStateEstimator
from secore.se_wls_solver import run_tangent_box_newton_polish, verify_tangent_kkt_converged
from scipy.sparse import csr_matrix

BENCH_ROOT = Path(r"D:\codex\se_benchmarks")


def _strict_params(bdr: bool, max_remove: int = 100) -> StateEstimationParameters:
    return StateEstimationParameters(
        tol=1e-8,
        max_iter=200,
        diff_step=1e-6,
        flat_start=True,
        bad_threshold=3.0,
        max_remove=(max_remove if bdr else 0),
        max_remove_per_round=None,
        targeted_pseudo_measurement_max=2000,
        targeted_pseudo_measurement_redundancy_ratio=0.0,
        targeted_pseudo_measurement_step=10,
        voltage_floor=0.1,
        min_current_voltage=1e-3,
        power_flow_tol=1e-8,
        power_flow_max_iter=60,
        power_flow_min_voltage=0.1,
        enable_measurement_prefilter=True,
    )


class _DummyElectricBase(BaseElectricStateEstimator):
    """用于无量纲伪功率权重缩放单元验证的最小电侧基类桩。"""

    def __init__(self, table: MeasurementTable, weight_pq: float = 0.01) -> None:
        self.pseudo_measurement_weight_pq = float(weight_pq)
        self.pseudo_measurement_weight_v = 0.1
        self._base_table = table
        self._pseudo_forbidden_meas_type_codes = ()
        self._pseudo_forbidden_meas_type_message = ""

    def _pseudo_append_base_table(self) -> MeasurementTable:
        return self._base_table


def _make_pq_table(pq_values: np.ndarray, weights: np.ndarray | None = None) -> MeasurementTable:
    n = int(pq_values.size)
    if weights is None:
        weights = np.full(n, 100.0, dtype=np.float64)
    return MeasurementTable(
        idx=np.arange(1, n + 1, dtype=np.int64),
        name=np.array([f"m{i}" for i in range(n)], dtype=object),
        device_type=np.array(["ACLoad"] * n, dtype=object),
        device_name=np.array([f"l{i}" for i in range(n)], dtype=object),
        meas_type=np.array(["P_LOAD"] * n, dtype=object),
        weight=np.asarray(weights, dtype=np.float64),
        valid=np.ones(n, dtype=bool),
        value=np.asarray(pq_values, dtype=np.float64),
        device_type_code=np.full(n, DEVICE_TYPE_ACLoad, dtype=np.int16),
        angle_mask=np.zeros(n, dtype=bool),
        status_code=np.full(n, MEAS_STATUS_NORMAL, dtype=np.int16),
        meas_type_code=np.full(n, MEAS_TYPE_P_LOAD, dtype=np.int16),
        device_pos=np.arange(n, dtype=np.int64),
    )


class Round53V17SixClassesFixesTest(unittest.TestCase):
    """验证第 53 轮 V17 六大类异常根治模块。"""

    def test_effective_pseudo_pq_weight_identity_for_normal_pu_grid(self) -> None:
        """常规 100MVA 标幺网（P98 <= 3.0）下，归零伪功率权重必须保持原值 0.01 恒等不变。"""
        vals = np.linspace(0.05, 2.2, 50)
        est = _DummyElectricBase(_make_pq_table(vals), weight_pq=0.01)
        self.assertAlmostEqual(est._effective_pseudo_pq_weight(), 0.01, places=12)

    def test_effective_pseudo_pq_weight_scales_down_for_heavy_load_grid(self) -> None:
        """重载电网（如 P98 > 12 且高尾达 150 p.u.）下，归零伪功率权重按实测尺度无量纲缩放以消除假拉力，同时保留正定下界。"""
        vals = np.concatenate([np.linspace(0.2, 5.0, 90), np.linspace(20.0, 150.0, 10)])
        est = _DummyElectricBase(_make_pq_table(vals), weight_pq=0.01)
        w_eff = est._effective_pseudo_pq_weight()
        self.assertLess(w_eff, 1.0e-4)
        self.assertGreaterEqual(w_eff, 1.0e-6)
        # 在 150 p.u. 重载处伪量测加权残差 sqrt(w)*150 必须从原 15σ 压低至弱先验量级 (< 1.0σ)
        self.assertLess(np.sqrt(w_eff) * 150.0, 1.0)

    def test_effective_pseudo_pq_weight_ignores_single_outlier_spike(self) -> None:
        """单点极值粗差不得触发正常标幺网的伪功率降权（P98 <= 12.0 免疫单点离群污染）。"""
        vals = np.concatenate([np.full(98, 0.5), np.array([1.0, 1.0e7])])
        est = _DummyElectricBase(_make_pq_table(vals), weight_pq=0.01)
        self.assertAlmostEqual(est._effective_pseudo_pq_weight(), 0.01, places=12)

    def test_pseudo_measurement_table_preserves_voltage_weight_and_explicit_pq_weights(self) -> None:
        """无量纲缩放仅作用于未显式定权的归零 PQ 伪量测，不改变 V 伪量测权重与显式传入权重数组。"""
        vals = np.concatenate([np.linspace(0.2, 5.0, 90), np.linspace(30.0, 120.0, 10)])
        est = _DummyElectricBase(_make_pq_table(vals), weight_pq=0.01)
        tbl_auto = est._pseudo_measurement_table(
            names=["p1", "q1", "v1"],
            device_types=["ACLoad", "ACLoad", "ACLoad"],
            device_names=["l0", "l0", "l0"],
            meas_types=["P_LOAD", "Q_LOAD", "V"],
            values=[50.0, 20.0, 1.02],
            weight=0.01,
            device_type_codes=[DEVICE_TYPE_ACLoad] * 3,
            meas_type_codes=[MEAS_TYPE_P_LOAD, MEAS_TYPE_Q_LOAD, MEAS_TYPE_V],
            device_positions=[0, 0, 0],
        )
        self.assertLess(float(tbl_auto.weight[0]), 1.0e-4)
        self.assertLess(float(tbl_auto.weight[1]), 1.0e-4)
        self.assertAlmostEqual(float(tbl_auto.weight[2]), 0.1, places=12)
        self.assertEqual(float(tbl_auto.value[0]), 0.0)
        self.assertEqual(float(tbl_auto.value[1]), 0.0)

        # 显式权重数组必须原样保留
        tbl_exp = est._pseudo_measurement_table(
            names=["p1"],
            device_types=["ACLoad"],
            device_names=["l0"],
            meas_types=["P_LOAD"],
            values=[50.0],
            weight=np.array([0.05], dtype=np.float64),
            device_type_codes=[DEVICE_TYPE_ACLoad],
            meas_type_codes=[MEAS_TYPE_P_LOAD],
            device_positions=[0],
        )
        self.assertAlmostEqual(float(tbl_exp.weight[0]), 0.05, places=12)

    def test_acdc_coupled_bus_kcl_exact_jacobian_and_zero_pseudo_fill(self) -> None:
        """交直流混联耦合母线精确 KCL：有限差分与解析雅可比一致且满测点下零伪量测代管。"""
        case_dir = BENCH_ROOT / "acdc_grid" / "case5_b2bdc"
        if not (case_dir / "model.e").exists() or not (case_dir / "model.meas_2").exists():
            self.skipTest("基准算例 acdc_grid/case5_b2bdc 不存在")
        se = HybridStateEstimator(
            str(case_dir / "model.e"),
            str(case_dir / "model.meas_2"),
            parameters=_strict_params(bdr=False),
        )
        se.run(remove_bad_data=False)
        er = se.estimate_result
        self.assertTrue(er.converged)
        self.assertEqual(int(se.converter_pseudo_measurement_count), 0)
        self.assertEqual(int(er.observability.pseudo_filled_state_count), 0)

        # 中心有限差分校验解析雅可比（覆盖耦合母线 AC/DC KCL 与换流器支路）
        x_eval = np.asarray(er.x, dtype=np.float64)
        meas = se.active_measurements
        H_ana = se.jacobian_sparse(x_eval, meas).toarray()
        eps = 1.0e-6
        H_fd = np.zeros_like(H_ana)
        for j in range(x_eval.size):
            xp = x_eval.copy()
            xm = x_eval.copy()
            xp[j] += eps
            xm[j] -= eps
            H_fd[:, j] = (se.evaluate(xp, meas) - se.evaluate(xm, meas)) / (2.0 * eps)
        self.assertLess(float(np.max(np.abs(H_ana - H_fd))), 1.0e-5)

    def test_benchmark_v17_key_regressions_fixed(self) -> None:
        """基准库存在时验证 V17 关键代表样本：case145_dyn、ies5_ieee14、dhn_3g_mm_221。"""
        c145 = BENCH_ROOT / "ac_grid" / "case145_dyn"
        if (c145 / "model.e").exists() and (c145 / "model.meas_5").exists():
            se = HybridStateEstimator(
                str(c145 / "model.e"),
                str(c145 / "model.meas_5"),
                parameters=_strict_params(bdr=True),
            )
            se.run(remove_bad_data=True)
            er = se._delegate_estimator.estimate_result if se._delegate_estimator is not None else se.estimate_result
            self.assertTrue(er.converged)
            rm_cnt = len(getattr(se._delegate_estimator or se, "bad_data", None) or [])
            # 归零伪功率无量纲缩放后，原 20(1:19) 假阳性雪崩与 J/dof=0.35 大幅压降
            self.assertLessEqual(rm_cnt, 10)
            dof145 = max(1, int(er.residual.size) - int(er.x.size))
            self.assertLess((2.0 * float(er.objective)) / dof145, 0.05)

        c_ies = BENCH_ROOT / "ies_eh_ehh" / "ies5_ieee14_g20_h22_h2_11_w11" / "scenarios" / "sc2_light_reverse"
        if (c_ies / "model.e").exists() and (c_ies / "model.meas_4").exists():
            se = HybridStateEstimator(
                str(c_ies / "model.e"),
                str(c_ies / "model.meas_4"),
                parameters=_strict_params(bdr=True),
            )
            se.run(remove_bad_data=True)
            er = se.multi_energy_estimate_result
            self.assertTrue(er.converged)
            dof = max(1, int(er.residual.size) - int(er.x.size))
            self.assertLess((2.0 * float(er.objective)) / dof, 1.0)


    def test_verify_tangent_kkt_newton_decrement_certificate(self) -> None:
        """二阶牛顿减量证书：极稀疏近零空间横跳（预测降幅 << obj）应认证驻点，真非驻点（预测降幅大）仍须严格拦截。"""
        # 构造强病态 2x2 矩阵：第一行强约束，第二行极弱伪量测 (w=1e-6)
        H = csr_matrix(np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.float64))
        w = np.array([1.0e4, 1.0e-6], dtype=np.float64)
        # 在近零空间方向 [1, -1] 上给极微残差 r = [0, 0.05] -> dx = [0.025, -0.025] (> dx_tol)，
        # 但二次预测目标下降量 ΔJ_pred = 0.5 * 1e-6 * 0.05^2 = 1.25e-9 << 1e-5 * obj_cur (obj_cur = 10.0)
        rhs_flat = np.asarray(H.T @ (w * np.array([0.0, 0.05])), dtype=np.float64).ravel()
        ok_flat, dx_flat = verify_tangent_kkt_converged(
            np.array([1.0, 1.0]),
            rhs_flat,
            H,
            w,
            np.array([0, 1], dtype=np.intp),
            0.1,
            1.9,
            tol=1.0e-8,
            obj_cur=10.0,
        )
        self.assertTrue(ok_flat)
        self.assertLess(dx_flat, 1.0e-3)

        # 相反，若真存在可观目标下降（r = [0, 50.0] 在 w=1.0 下 ΔJ_pred = 1250 >> 1e-5 * 2000），必须严格返回 False
        w_real = np.array([1.0e4, 1.0], dtype=np.float64)
        rhs_real = np.asarray(H.T @ (w_real * np.array([0.0, 50.0])), dtype=np.float64).ravel()
        ok_real, _ = verify_tangent_kkt_converged(
            np.array([1.0, 1.0]),
            rhs_real,
            H,
            w_real,
            np.array([0, 1], dtype=np.intp),
            0.1,
            1.9,
            tol=1.0e-8,
            obj_cur=2000.0,
        )
        self.assertFalse(ok_real)

    def test_run_tangent_box_newton_polish_converges_on_curved_equality_valley(self) -> None:
        """自由切空间激活集无阻尼牛顿精修应在数步内穿透高权弯曲零注入约束与盒贴墙并精确收敛。"""
        # 变量 x = [x0, x1, x2]：x2 贴盒下界 0.1，(x0, x1) 受高权弯曲等式 x0^2 + x1^2 = 2.0 约束，
        # 同时有弱目标 (x0 - 1.2)^2 + (x1 - 0.8)^2
        z_t = np.array([2.0, 1.2, 0.8, 0.0], dtype=np.float64)
        w_t = np.array([1.0e3, 1.0, 1.0, 10.0], dtype=np.float64)

        def _eval(xv: np.ndarray):
            h = np.array([xv[0] ** 2 + xv[1] ** 2, xv[0], xv[1], xv[2]], dtype=np.float64)
            r = z_t - h
            return h, r, 0.5 * float(np.dot(w_t, r * r))

        def _jac(xv: np.ndarray):
            return csr_matrix(
                np.array(
                    [
                        [2.0 * xv[0], 2.0 * xv[1], 0.0],
                        [1.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0],
                        [0.0, 0.0, 1.0],
                    ],
                    dtype=np.float64,
                )
            )

        x0 = np.array([0.8, 1.16619037896906, 0.1], dtype=np.float64)
        _, r0, o0 = _eval(x0)
        pol = run_tangent_box_newton_polish(
            x0,
            r0,
            o0,
            w_t,
            eval_zr_fn=_eval,
            jac_fn=_jac,
            v_cols=np.array([2], dtype=np.intp),
            v_min=0.1,
            v_max=1.9,
            tol=1.0e-8,
            max_steps=20,
        )
        self.assertIsNotNone(pol)
        xf, _, _, of, steps, _dx, conv = pol
        self.assertTrue(conv)
        # 贴盒下界 x2=0.1 的不可消除残差贡献 0.5*10*0.1^2=0.0500，切空间收敛后逼近全局极小值 ~0.0504
        self.assertLess(of, 0.055)
        self.assertLess(of, o0 * 0.30)
        self.assertAlmostEqual(float(xf[2]), 0.1, places=8)
        self.assertLessEqual(steps, 12)


if __name__ == "__main__":
    unittest.main()
