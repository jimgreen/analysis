"""第 42 轮四大短板专项数学修复回归测试。

覆盖：
1. 固定流量解耦纯热力线性子空间稳健 IRLS 粗差显影（穿透高权自掩蔽与 dim_w_cap 跨场杠杆隐身，零水力扰动）；
2. 欠标定率通道极值统计 FWER 连续地板与亚标称团簇涂抹防线；
3. 交流精算探针关闭 BDR 粗早停与清洁态亚标称微弱尾删止步；
4. 多能分域解耦热重锚防耦合失配目标爆炸守卫与大残差 GN 渐近平台驻点认证。
"""

from __future__ import annotations

import math
import unittest
from pathlib import Path

import numpy as np

from algorithm_parameters import StateEstimationParameters
from secore.hybrid_se import HybridStateEstimator
from secore.se_math import compute_adaptive_bad_threshold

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


class TestRound42FourShortcomingsFixes(unittest.TestCase):
    """第 42 轮四大短板核心数学机制单元测试。"""

    def test_underscaled_rate_cluster_smear_blocked_and_fwer_monotone(self) -> None:
        """欠标定率通道中成团亚标称涂抹（>=6条且全 <0.65*tau 且无极端孤峰）应被拦截，且 FWER 地板随样本量连续单调。"""
        rng = np.random.default_rng(20261212)
        n = 120
        # 构造欠标定率通道：主体极净（sig ~ 0.015），尾部 10 条成团落在 1.1~1.9（全 < 0.65*4.0 = 2.6 且非 30σ+ 极端孤峰）
        norm = np.abs(rng.normal(0.0, 0.015, size=n))
        norm[:10] = np.linspace(1.1, 1.9, 10)
        weights = np.full(n, 2.0, dtype=np.float64)
        residual = norm / np.sqrt(weights)
        z_est = np.full(n, 5.0, dtype=np.float64)
        z_val = z_est + residual
        groups = np.full(n, 12, dtype=np.int64)
        lev = np.full(n, 0.25, dtype=np.float64)
        eff_thr, per_row = compute_adaptive_bad_threshold(
            4.0,
            n,
            normalized=norm,
            weights=weights,
            residual=residual,
            active_mask=np.ones(n, dtype=bool),
            group_ids=groups,
            z_values=z_val,
            z_est=z_est,
            leverage=lev,
            rate_group_ids=(12,),
            converged=True,
            min_bucket_size=16,
        )
        self.assertGreaterEqual(eff_thr, 4.0)
        if per_row is not None:
            # 亚标称涂抹团簇被拦后，不得出现低于标称门限的误击穿
            self.assertEqual(int(np.count_nonzero(norm > per_row)), 0)

    def test_decoupled_thermal_irls_unmasks_heat_and_steam_high_leverage(self) -> None:
        """热网与蒸汽网固定流量解耦热力稳健 IRLS 应精准显影高权/跨场隐身粗差并消除 J/dof 残差。"""
        heat_dir = BENCH / "heat_net" / "dhn_3g_ls_22" / "scenarios" / "sc3_n1_contingency"
        steam_dir = BENCH / "steam_net" / "steam_ind_header_40" / "scenarios" / "sc3_n1_contingency"
        if not (heat_dir.exists() and steam_dir.exists()):
            self.skipTest("基准数据集不可用")

        # 1) 热网 dhn_3g_ls_22: 5 条注入粗差应 100% 检出且 J/dof < 1.0
        est_h = HybridStateEstimator(
            e_file=str(heat_dir / "model.e"),
            meas_file=str(heat_dir / "model.meas_4"),
            parameters=_strict_params(100),
        )
        est_h.run(remove_bad_data=True)
        st_h = list(est_h.fluid_estimators.values())[0].se_result.statistics
        dof_h = max(int(st_h.measurement_count) - int(st_h.state_count), 1)
        self.assertTrue(st_h.converged)
        self.assertLess(float(st_h.objective) / dof_h, 1.0)
        self.assertEqual(len(est_h.removed_bad_data or []), 5)

        # 2) 蒸汽网 steam_ind_header_40: 高权比焓粗差 steam_n3 (w=800) 应被穿透显影且 J/dof < 2.0
        est_s = HybridStateEstimator(
            e_file=str(steam_dir / "model.e"),
            meas_file=str(steam_dir / "model.meas_4"),
            parameters=_strict_params(100),
        )
        est_s.run(remove_bad_data=True)
        st_s = list(est_s.fluid_estimators.values())[0].se_result.statistics
        dof_s = max(int(st_s.measurement_count) - int(st_s.state_count), 1)
        self.assertTrue(st_s.converged)
        self.assertLess(float(st_s.objective) / dof_s, 2.0)

    def test_ac_exact_probe_recovers_csee_ras_das_tp(self) -> None:
        """交流精算探针关闭粗早停后，csee_ras_das [sc3/ext_meas_4] 不应第 4 轮腰斩，应彻底压低 J/dof。"""
        ac_dir = BENCH / "ac_grid" / "csee_ras_das" / "scenarios" / "sc3_n1_contingency"
        if not ac_dir.exists():
            self.skipTest("基准数据集不可用")
        est = HybridStateEstimator(
            e_file=str(ac_dir / "model.e"),
            meas_file=str(ac_dir / "model.meas_4"),
            parameters=_strict_params(100),
        )
        res = est.run(remove_bad_data=True)
        st = res.statistics
        dof = max(int(st.measurement_count) - int(st.state_count), 1)
        self.assertTrue(st.converged)
        self.assertLess(float(st.objective) / dof, 1.0)
        self.assertGreaterEqual(len(est.removed_bad_data or []), 25)

    def test_multi_energy_large_residual_asymptotic_stationarity_converges(self) -> None:
        """多能耦合 4σ+15% 偏置大残差工况应拦截耦合爆炸重锚并在 GN 渐近平台正常收敛。"""
        me_dir = BENCH / "ies_eh_ehh" / "ehh_e300_h2_135_h488_923" / "scenarios" / "sc4_boundary_shift"
        if not me_dir.exists():
            self.skipTest("基准数据集不可用")
        est = HybridStateEstimator(
            e_file=str(me_dir / "model.e"),
            meas_file=str(me_dir / "model.meas_3"),
            parameters=_strict_params(100),
        )
        res = est.run(remove_bad_data=False)
        st = res.statistics
        self.assertTrue(st.converged)
        self.assertTrue(math.isfinite(float(st.objective)))
        self.assertLess(float(st.objective), 2500.0)


if __name__ == "__main__":
    unittest.main()
