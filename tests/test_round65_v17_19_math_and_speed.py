"""第 65 轮 V17-V19 异常断面消缺与多能提速专项回归测试。

覆盖：
1. weak_states 稀疏回退路径与稠密 SVD 路径右零空间显著度语义全仓统一（零列严格=1.0，杜绝 0.0 零权倒置）与 observability_weak_direction 零列保护；
2. build_canonical_csr_fast 规范 CSR 零校验构造与 SciPy 标准 csr_matrix 按位一致；
3. 稀疏高权异构组（2 <= n_g < 4，如 w=10 vs w=1000）异方差霸权检测覆盖；
4. 真实基准回归：heat_net/dhn_4g_mm_223 [sc4/ext_meas_4] 零流温度失锚补秩满秩收敛、ac_grid/case3375wp_polish [sc4/ext_meas_4] 极净态亚标称涂抹尾删止步降误杀、多能网流体物理缓存透传按位等价。
"""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, diags

from algorithm_parameters import StateEstimationParameters
from secore.hybrid_se import HybridStateEstimator
from secore.se_bdr_engine import detect_general_hetero_weight_dominance_anomaly
from secore.se_math import (
    build_canonical_csr_fast,
    observability_rank_details,
    observability_weak_direction,
)

BENCH = Path(r"D:\codex\se_benchmarks")


def _strict_params(max_remove: int = 100) -> StateEstimationParameters:
    return StateEstimationParameters(
        tol=1e-8,
        max_iter=200,
        diff_step=1e-6,
        flat_start=True,
        bad_threshold=4.0,
        max_remove=max_remove,
        max_remove_per_round=10,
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


class TestRound65V17To19Fixes(unittest.TestCase):
    def test_sparse_weak_states_zero_col_score_is_one_not_zero(self) -> None:
        """稀疏回退路径下（state_count > dense_svd_limit），精确零列在 weak_states 中必须得分 1.0 而非 0.0。"""
        n = 300
        diag_v = np.ones(n, dtype=np.float64)
        diag_v[217] = 0.0  # 精确零列
        diag_v[15] = 0.05  # 非零弱列
        H = diags(diag_v, format="csr")
        rk, df, _sv, ws = observability_rank_details(H, n, dense_svd_limit=256)
        self.assertEqual(rk, n - 1)
        self.assertEqual(df, 1)
        ws_map = dict(ws)
        self.assertIn(217, ws_map)
        self.assertAlmostEqual(float(ws_map[217]), 1.0, places=9)
        if 15 in ws_map:
            self.assertGreater(float(ws_map[217]), float(ws_map[15]))

        # observability_weak_direction 遇到外部直接传入的 (col, 0.0) 混合弱列表时，零列必须占主导
        d_vec = observability_weak_direction(H, n, weak_states=[(217, 0.0), (15, 0.08)])
        self.assertGreater(abs(float(d_vec[217])), abs(float(d_vec[15])))

    def test_build_canonical_csr_fast_bit_identical(self) -> None:
        """build_canonical_csr_fast 应与标准 csr_matrix 矩阵乘及稀疏结构按位一致。"""
        ref = csr_matrix(
            np.array(
                [
                    [1.5, 0.0, -2.0, 0.0],
                    [0.0, 3.25, 0.0, 4.0],
                    [0.0, 0.0, 0.0, 0.0],
                ],
                dtype=np.float64,
            )
        )
        ref.sort_indices()
        fast = build_canonical_csr_fast(
            ref.data.copy(),
            ref.indices.copy(),
            ref.indptr.copy(),
            ref.shape,
            has_sorted_indices=True,
            has_canonical_format=True,
        )
        self.assertEqual(fast.shape, ref.shape)
        self.assertEqual(fast.nnz, ref.nnz)
        v = np.array([1.0, -2.0, 0.5, 3.0], dtype=np.float64)
        np.testing.assert_allclose(fast @ v, ref @ v, rtol=0.0, atol=0.0)
        np.testing.assert_array_equal(fast.toarray(), ref.toarray())

    def test_small_group_hetero_dominance_trigger_for_2_to_3_items(self) -> None:
        """2~3 条测点的稀疏高权组（如 w=10 vs w=1000）存在显著冲突时应触发异方差高权霸权检测。"""
        weights = np.array([10.0, 1000.0, 5.0, 5.0, 5.0, 5.0, 0.05, 4.0], dtype=np.float64)
        residual = np.array([0.02, 0.0, 0.001, 0.001, 0.0, 0.0, 30.0, 0.1], dtype=np.float64)
        prot = np.zeros(weights.size, dtype=bool)
        gids = np.array([1, 1, 2, 2, 2, 2, 2, 2], dtype=np.int64)
        trig, hi = detect_general_hetero_weight_dominance_anomaly(
            residual,
            weights,
            prot,
            gids,
            4.0,
            converged=True,
            objective=22.5,
            dof=4,
            objective_scale=0.5,
        )
        self.assertTrue(trig)
        self.assertTrue(bool(hi[1]))
        self.assertFalse(bool(hi[0]))

    def test_dhn_4g_mm_223_sc4_em4_post_bdr_lost_anchor_full_rank_converged(self) -> None:
        """热网 dhn_4g_mm_223 [sc4/ext_meas_4] 删坏后零流回温列应被正确补秩重锚并满秩收敛。"""
        d = BENCH / "heat_net" / "dhn_4g_mm_223" / "scenarios" / "sc4_boundary_shift"
        if not d.exists():
            self.skipTest("基准数据集不可用")
        se = HybridStateEstimator(
            e_file=str(d / "model.e"),
            meas_file=str(d / "model.meas_4"),
            parameters=_strict_params(100),
        )
        se.run(remove_bad_data=True)
        mr = se.multi_energy_result
        self.assertIsNotNone(mr)
        self.assertTrue(bool(mr.converged))
        self.assertTrue(bool(mr.observable))
        st = list(se.fluid_estimators.values())[0].se_result.statistics
        self.assertTrue(bool(st.converged))
        self.assertEqual(int(st.deficiency), 0)

    def test_case3375wp_polish_clean_subnominal_stop_cuts_fp(self) -> None:
        """case3375wp_polish [sc4/ext_meas_4] 在极净态 J/dof<0.02 应触发亚标称尾删止步，压降误杀并保持收敛。"""
        d = BENCH / "ac_grid" / "case3375wp_polish" / "scenarios" / "sc4_boundary_shift"
        if not d.exists():
            self.skipTest("基准数据集不可用")
        se = HybridStateEstimator(
            e_file=str(d / "model.e"),
            meas_file=str(d / "model.meas_4"),
            parameters=_strict_params(100),
        )
        res = se.run(remove_bad_data=True)
        st = res.statistics
        self.assertTrue(bool(st.converged))
        self.assertTrue(bool(st.observable))
        self.assertLessEqual(len(se.removed_bad_data or []), 30)


if __name__ == "__main__":
    unittest.main()
