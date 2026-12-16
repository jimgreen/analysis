"""第 85 轮回归单元测试：
1. _polish_electric_projection 自由列精修扩展步数与回溯阶梯（压降 free_relative_drop <= 1e-6）；
2. multi_energy_se / fluid_se 辅助护栏容差 tol_guard 隔离（tol=1e-5, max_iter=300 下消除 1000x~5000x 放大畸变）；
3. 真实基准算例在 max_iter=300, tol=1e-5 下的收敛与精度护栏（pandapipes_heat_delta, egs_ieee39, dhn_3g_ls_50_alt）。
"""
from __future__ import annotations

from pathlib import Path
import sys
import unittest
from types import SimpleNamespace

import numpy as np
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from algorithm_parameters import StateEstimationParameters
from secore.hybrid_se import HybridStateEstimator
from secore.se_electric_base import BaseElectricStateEstimator
from secore.se_math import ElectricProjectionCheck, _polish_electric_projection

BENCH_ROOT = Path(r"D:\codex\se_benchmarks")


def _make_params_300_1e5(bdr: bool, n_nodes: int) -> StateEstimationParameters:
    return StateEstimationParameters(
        tol=1e-5,
        max_iter=300,
        diff_step=1e-6,
        flat_start=True,
        bad_threshold=3.0,
        max_remove=(30 if int(n_nodes) >= 5000 else 100) if bdr else 0,
        max_remove_per_round=None,
        pseudo_measurement_weight_v=1e-4,
        pseudo_measurement_weight_pq=1e-4,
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


class TestRound85Tol1e5AndProjectionPolish(unittest.TestCase):
    def test_polish_electric_projection_finishes_nonlinear_free_columns(self) -> None:
        """_polish_electric_projection 在强非线性自由列上通过扩展回溯与精修步数将 free_relative_drop 压入 <= 1e-6。"""
        # x[0] 参与等式约束 r[0] = x[0] - 1.0；x[1] 为正交自由列，满足非线性残差 r[1] = x[1]^3 - 8.0
        eq = np.asarray([0], dtype=np.int64)
        weights = np.asarray([1.0e8, 10.0], dtype=np.float64)
        scales = np.asarray([1.0], dtype=np.float64)

        def eval_fn(xv: np.ndarray):
            ze = np.asarray([xv[0], xv[1] ** 3], dtype=np.float64)
            z = np.asarray([1.0, 8.0], dtype=np.float64)
            return ze, z - ze

        def jac_fn(xv: np.ndarray):
            return csr_matrix(np.asarray([[1.0, 0.0], [0.0, 3.0 * xv[1] * xv[1]]], dtype=np.float64))

        x0 = np.asarray([1.0, 0.25], dtype=np.float64)
        ze0, r0 = eval_fn(x0)
        chk = ElectricProjectionCheck(eq_tolerance=1.0e-6)
        x_p, ze_p, r_p, eq_e = _polish_electric_projection(
            chk, x0, ze0, r0, weights, eq, scales, eval_fn, jac_fn, None, None
        )
        chk.eq_error = eq_e
        self.assertAlmostEqual(float(x_p[0]), 1.0, places=12)
        self.assertAlmostEqual(float(x_p[1]), 2.0, places=5)
        self.assertLessEqual(float(chk.free_relative_drop), 1.0e-6)
        res = SimpleNamespace(converged=True)
        chk.apply(res)
        self.assertTrue(res.converged)

    def test_refit_after_reference_removal_retries_warm_when_flat_unconverged(self) -> None:
        """_refit_after_reference_removal 在平启动单轮偶发未收敛时触发热启动二轮收口并返回收敛解。"""
        calls = []

        class _FakeEst(BaseElectricStateEstimator):
            def __init__(self, **kwargs):
                self.e_file = kwargs.get("e_file", "")
                self.meas_file = kwargs.get("meas_file", "")
                self.params = kwargs.get("parameters")
                self.profile_enabled = False
                self.matrix_dump_dir = None
                self.power_flow_linear_solver = "auto"
                self.network = kwargs.get("network")
                self.meas_ppc = kwargs.get("measurements") or {}
                self.ref_voltages = {0: 1.0}
                self._array_only_estimate_result = False

            def prepare(self):
                if getattr(self, "_excluded_reference_idx", None) is not None:
                    self.ref_voltages = {1: 1.01}

            def estimate(self, measurements=None, x0=None, verbose=False):
                calls.append(x0 is not None)
                if x0 is None:
                    return SimpleNamespace(
                        converged=False,
                        iterations=10,
                        objective=50.0,
                        x=np.asarray([1.01, 1.02], dtype=np.float64),
                        total_iterations=10,
                        bdr_rounds=1,
                    )
                return SimpleNamespace(
                    converged=True,
                    iterations=4,
                    objective=1.2,
                    x=np.asarray([1.01, 1.02], dtype=np.float64),
                    total_iterations=4,
                    bdr_rounds=1,
                )

        est = _FakeEst()
        orig_res = SimpleNamespace(
            converged=True,
            iterations=6,
            total_iterations=12,
            bdr_rounds=2,
            objective=2.0,
            measurement_table=SimpleNamespace(
                idx=np.asarray([2], dtype=np.int64),
                weight=np.asarray([10.0]),
                value=np.asarray([1.01]),
            ),
        )
        rem = [SimpleNamespace(measurement=SimpleNamespace(idx=1, meas_type="V"))]
        out = est._refit_after_reference_removal(orig_res, rem, verbose=False)
        self.assertEqual(calls, [False, True])
        self.assertTrue(out.converged)
        self.assertEqual(out.iterations, 14)
        self.assertEqual(out.total_iterations, 26)

    def test_tol_1e5_max_iter_300_real_benchmarks_converge_without_drift(self) -> None:
        """真实基准算例在 max_iter=300, tol=1e-5 下全部收敛、满秩且无热网粗态伪收敛温漂。"""
        cases = [
            ("heat_net", "pandapipes_heat_delta", "sc4_boundary_shift", "model.meas_3", False, 10),
            ("ies_egh", "egs_ieee39_g40_s40", "sc3_n1_contingency", "model.meas_3", False, 119),
            ("heat_net", "dhn_3g_ls_50_alt", "sc1_heavy_load", "model.meas_4", True, 50),
        ]
        for cat, cid, sc, mf, bdr, nn in cases:
            scen = BENCH_ROOT / cat / cid / "scenarios" / sc
            e_path = scen / "model.e"
            m_path = scen / mf
            if not (e_path.exists() and m_path.exists()):
                self.skipTest(f"Benchmark {cat}/{cid} not found")
            se = HybridStateEstimator(str(e_path), str(m_path), parameters=_make_params_300_1e5(bdr, nn))
            se.run(remove_bad_data=bdr, verbose=False)
            er = se.multi_energy_estimate_result
            self.assertTrue(er.converged, f"{cat}/{cid} must converge under tol=1e-5, max_iter=300")
            self.assertTrue(er.observability is None or er.observability.observable)
            if cid == "dhn_3g_ls_50_alt":
                # 严禁在 tol=1e-5 下因倍增门限伪收敛漏删高权供温坏数据
                self.assertLess(float(er.objective), 2.5)


if __name__ == "__main__":
    unittest.main()
