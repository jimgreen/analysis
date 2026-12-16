# -*- coding: utf-8 -*-
"""第 88 轮数学机理与深水消缺专项单元测试。

覆盖：
1. run_general_hetero_dominance_gnc_screen 稀疏高权组 1:1 真等权化破除 2:1 高权碾压；
2. 相对边界健康门控（state_violation_count_fn）允许已触壁原解的不恶化稳健解放行，并严守健康原解零容忍；
3. 顶壁饱和高权直暴露（hi_wall_saturated）与等权砍权高权回收（hi_reclaimed）；
4. 率通道极重尾单调可辨识异方差检验（tail_extreme_trigger）保护 500~1100 p.u. 完好大功率表且对归零/虚高/反号粗差零膨胀；
5. 多能耦合与纯交流/流体代表性回归契约验证。
"""
from __future__ import annotations

from types import SimpleNamespace
import unittest
import numpy as np

from secore.se_bdr_engine import run_general_hetero_dominance_gnc_screen
from secore.se_math import compute_adaptive_bad_threshold


class TestRound88GeneralGncAndExtremeTail(unittest.TestCase):
    def test_sparse_group_true_equalization_breaks_2to1_dominance(self) -> None:
        """稀疏组（2 条 w=10 好表 + 1 条 w=1000 坏表）在 1:1 真等权化下必须压倒单条高权霸主。"""
        # 构造线性 1D 状态 x，3 条压力表（group=1101）：[10, 10, 1000]，真值 10.0，坏表 z=108.0
        # 另加 6 条普通辅助表（group=1102，w=4）测量同一状态真值 10.0 以满足 n_m >= 6
        z = np.array([10.0, 10.0, 108.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0], dtype=np.float64)
        w = np.array([10.0, 10.0, 1000.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0], dtype=np.float64)
        gids = np.array([1101, 1101, 1101, 1102, 1102, 1102, 1102, 1102, 1102], dtype=np.int64)
        prot = np.zeros(z.size, dtype=bool)

        def _solve(x_start: np.ndarray, w_ov: np.ndarray, m_cap: int):
            _ = (x_start, m_cap)
            # 模拟 group=1101 仅观测 x[0]（水位基准），group=1102 仅观测 x[1]（流量）
            x0_est = float(np.dot(w_ov[:3], z[:3]) / max(float(np.sum(w_ov[:3])), 1.0e-12))
            x1_est = float(np.dot(w_ov[3:], z[3:]) / max(float(np.sum(w_ov[3:])), 1.0e-12))
            z_est = np.concatenate([np.full(3, x0_est), np.full(6, x1_est)])
            r = z - z_est
            obj = 0.5 * float(np.dot(w_ov, r * r))
            return SimpleNamespace(
                x=np.array([x0_est, x1_est], dtype=np.float64),
                residual=r,
                z_est=z_est,
                objective=obj,
                converged=True,
                max_correction=1.0e-8,
            )

        init_res = _solve(np.array([10.0, 10.0]), w, 15)
        # 在原 WLS 中，w=1000 坏表把 x0_est 拉到 ~106.08，2 条好表背锅
        self.assertGreater(init_res.x[0], 100.0)

        out = run_general_hetero_dominance_gnc_screen(
            init_res,
            np.array([10.0, 10.0], dtype=np.float64),
            base_weights=w,
            protected_mask=prot,
            group_ids=gids,
            base_z=z,
            threshold=3.0,
            dof=7,
            estimate_weighted_fn=_solve,
            snapshot_fn=lambda: None,
            restore_fn=lambda s: None,
            cap_mult=4.0,
        )
        self.assertIsNotNone(out)
        x_dom, _, _, cand_rows, _ = out
        # 1:1 真等权化后 2 条好表（总权 20）压倒 1 条坏表（权 10），坏表 row=2 必居榜首
        self.assertLess(x_dom[0], 20.0)
        self.assertEqual(cand_rows[0], 2)

    def test_relative_boundary_health_and_wall_saturated_dominance(self) -> None:
        """原解已触壁且高权坏表顶壁爆表时，允许不恶化的稳健解通过并直接显影顶壁高权霸主；
        但当原解严格健康（0 违规）时，仍严守零容忍绝不放行触壁解。
        """
        # 8 条表：row=0 是 w=1000 极端坏压力表 z=100，其余 7 条 w=10 好表 z=10
        z = np.array([100.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0], dtype=np.float64)
        w = np.array([1000.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0], dtype=np.float64)
        gids = np.full(8, 1101, dtype=np.int64)
        prot = np.zeros(8, dtype=bool)
        hi_wall = 35.0

        def _solve_walled(x_start: np.ndarray, w_ov: np.ndarray, m_cap: int):
            _ = (x_start, m_cap)
            # 模拟节点 0 被坏表顶到上界 hi_wall=35.0，节点 1 为正常节点
            x0_raw = float(w_ov[0] * z[0] + 0.01 * np.dot(w_ov[1:], z[1:])) / max(float(w_ov[0] + 0.01 * np.sum(w_ov[1:])), 1.0e-12)
            x0_v = min(hi_wall, x0_raw)
            x1_v = float(np.dot(w_ov[1:], z[1:]) / max(float(np.sum(w_ov[1:])), 1.0e-12))
            z_est = np.array([x0_v] + [x1_v] * 7, dtype=np.float64)
            r = z - z_est
            return SimpleNamespace(
                x=np.array([x0_v, x1_v], dtype=np.float64),
                residual=r,
                z_est=z_est,
                objective=0.5 * float(np.dot(w_ov, r * r)),
                converged=True,
                max_correction=1.0e-7,
            )

        init_res = _solve_walled(np.array([10.0, 10.0]), w, 15)
        viol_fn = lambda xv: int(np.count_nonzero(xv >= hi_wall - 1.0e-9))
        self.assertEqual(viol_fn(init_res.x), 1)

        out = run_general_hetero_dominance_gnc_screen(
            init_res,
            np.array([10.0, 10.0], dtype=np.float64),
            base_weights=w,
            protected_mask=prot,
            group_ids=gids,
            base_z=z,
            threshold=3.0,
            dof=6,
            estimate_weighted_fn=_solve_walled,
            snapshot_fn=lambda: None,
            restore_fn=lambda s: None,
            is_state_healthy_fn=lambda xv: viol_fn(xv) == 0,
            state_violation_count_fn=viol_fn,
        )
        self.assertIsNotNone(out)
        self.assertEqual(out[3][0], 0)

        # 若原解本身 0 违规（严格健康），而 GNC 解产生违规（1 违规），必须严格拒采
        init_healthy_fake = SimpleNamespace(
            x=np.array([10.0, 10.0], dtype=np.float64),
            residual=init_res.residual,
            z_est=init_res.z_est,
            objective=init_res.objective,
            converged=True,
            max_correction=1.0e-7,
        )
        out_reject = run_general_hetero_dominance_gnc_screen(
            init_healthy_fake,
            np.array([10.0, 10.0], dtype=np.float64),
            base_weights=w,
            protected_mask=prot,
            group_ids=gids,
            base_z=z,
            threshold=3.0,
            dof=6,
            estimate_weighted_fn=_solve_walled,
            snapshot_fn=lambda: None,
            restore_fn=lambda s: None,
            is_state_healthy_fn=lambda xv: viol_fn(xv) == 0,
            state_violation_count_fn=viol_fn,
        )
        self.assertIsNone(out_reject)

    def test_extreme_tail_rate_heteroscedasticity_protects_uhv_without_masking_bad_data(self) -> None:
        """极重尾单调可辨识检验：当 98% 支路在 0.1~2 p.u.、10 条支路在 25~50 p.u.、3 条特高压达 600~1100 p.u.
        且整通道存在 ~0.5% 真实仪表比例噪声时，应仅保护特高压完好重载表，且对归零/虚高/反号粗差严格零膨胀。
        """
        rng = np.random.default_rng(88)
        n_small = 200
        n_mid = 10
        n_uhv = 3
        mu_small = np.clip(rng.lognormal(-0.8, 1.0, size=n_small), 0.05, 5.0)
        mu_mid = rng.uniform(25.0, 50.0, size=n_mid)
        mu_uhv = np.array([620.0, 980.0, 1100.0], dtype=np.float64)
        # 追加 3 条粗差：归零 (z=0, h=500)、虚高 (z=500, h=0.2)、反号 (z=-800, h=800)
        h_all = np.concatenate([mu_small, mu_mid, mu_uhv, [500.0, 0.2, 800.0]])
        rel_noise = 0.005
        noise_good = np.concatenate([
            rng.normal(0.0, 0.003 + rel_noise * mu_small),
            rng.normal(0.0, 0.003 + rel_noise * mu_mid),
            np.array([4.5, 6.8, 7.5]),  # 0.7% 正常比例误差 -> 在 w=2 下 r_norm ~ 6.4~10.6σ
        ])
        z_all = np.concatenate([h_all[:-3] + noise_good, [0.0, 500.0, -800.0]])
        w_all = np.full(z_all.size, 2.0, dtype=np.float64)
        r_all = z_all - h_all
        norm_r = np.sqrt(w_all) * np.abs(r_all)
        gids = np.full(z_all.size, 9, dtype=np.int64)  # Q_TO 率通道
        act = np.ones(z_all.size, dtype=bool)
        pseudo = np.zeros(z_all.size, dtype=bool)

        _, thr = compute_adaptive_bad_threshold(
            3.0,
            int(z_all.size),
            normalized=norm_r,
            weights=w_all,
            residual=r_all,
            active_mask=act,
            protected_mask=pseudo,
            group_ids=gids,
            rate_group_ids=(9,),
            z_values=z_all,
            z_est=h_all,
        )
        self.assertIsNotNone(thr)
        # 3 条特高压完好表（索引 n_small+n_mid .. -4）门限被抬升保护
        uhv_slice = slice(n_small + n_mid, n_small + n_mid + n_uhv)
        self.assertTrue(np.all(thr[uhv_slice] > norm_r[uhv_slice]))
        # 常规小功率测点几乎零膨胀（<= 3.6）
        self.assertLess(float(np.median(thr[:n_small])), 3.6)
        # 归零、虚高、反号 3 条粗差由于双端同号下界 mu=0 或极小，残差远超其门限，绝不被包庇！
        for g_idx in range(z_all.size - 3, z_all.size):
            self.assertGreater(float(norm_r[g_idx]), float(thr[g_idx]))

    def test_subdomain_violation_tuple_prevents_cross_domain_tradeoff(self) -> None:
        """子域违规元组门控：严禁用流体子域触壁配额去抵消电侧新增电压塌陷。"""
        z = np.array([10.0, 10.0, 108.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0], dtype=np.float64)
        w = np.array([10.0, 10.0, 1000.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0], dtype=np.float64)
        gids = np.array([1101, 1101, 1101, 1102, 1102, 1102, 1102, 1102, 1102], dtype=np.int64)
        prot = np.zeros(z.size, dtype=bool)

        def _solve_tradeoff(x_start: np.ndarray, w_ov: np.ndarray, m_cap: int):
            _ = (x_start, m_cap)
            # x[0]: 模拟电侧电压 (正常 1.0, GNC 塌陷为 0.2), x[1]: 模拟流体势 (原解触壁 100.0, GNC 救回 10.0)
            x1_est = float(np.dot(w_ov[:3], z[:3]) / max(float(np.sum(w_ov[:3])), 1.0e-12))
            is_gnc = float(w_ov[2]) < 500.0
            v_el = 0.2 if is_gnc else 1.0
            z_est = np.concatenate([np.full(3, x1_est), np.full(6, 10.0)])
            r = z - z_est
            return SimpleNamespace(
                x=np.array([v_el, x1_est], dtype=np.float64),
                residual=r,
                z_est=z_est,
                objective=0.5 * float(np.dot(w_ov, r * r)),
                converged=True,
                max_correction=1.0e-8,
            )

        init_res = _solve_tradeoff(np.array([1.0, 10.0]), w, 15)
        # 原解违规元组 = (电侧=0, 流体=1)，总和 1；GNC 解违规元组 = (电侧=1, 流体=0)，总和虽仍为 1 但电侧恶化！
        viol_tuple_fn = lambda xv: (1 if xv[0] < 0.45 else 0, 1 if xv[1] > 90.0 else 0)
        self.assertEqual(viol_tuple_fn(init_res.x), (0, 1))

        out_reject = run_general_hetero_dominance_gnc_screen(
            init_res,
            np.array([1.0, 10.0], dtype=np.float64),
            base_weights=w,
            protected_mask=prot,
            group_ids=gids,
            base_z=z,
            threshold=3.0,
            dof=7,
            estimate_weighted_fn=_solve_tradeoff,
            snapshot_fn=lambda: None,
            restore_fn=lambda s: None,
            state_violation_count_fn=viol_tuple_fn,
        )
        self.assertIsNone(out_reject)

    def test_high_weight_downscale_compensation_exposes_bad_voltage(self) -> None:
        """高权缩尺补偿显影：w=1000 坏电压被 1:1 等权压至 w_eq=10 后，即使 u_rob_eq=2.6 < 4.5，
        但原权 u_rob_orig=26.4 > 12 且相对原解大幅暴露，仍必须被精准纳入 hi_exposed 首位点杀。
        """
        # 2 条好电压 (w=10, z=1.0) + 1 条坏电压 (w=1000, z=1.83) + 6 条辅助表 (w=4, z=1.0)
        z = np.array([1.0, 1.0, 1.83, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
        w = np.array([10.0, 10.0, 1000.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0], dtype=np.float64)
        gids = np.array([1, 1, 1, 12, 12, 12, 12, 12, 12], dtype=np.int64)
        prot = np.zeros(z.size, dtype=bool)

        def _solve_v(x_start: np.ndarray, w_ov: np.ndarray, m_cap: int):
            _ = (x_start, m_cap)
            # 含无功耦合的真实最小二乘解：min sum w_v*(v - z_v)^2 + sum w_q*(1 + 4*(v-1) - z_q)^2
            num = float(np.dot(w_ov[:3], z[:3])) + float(np.dot(w_ov[3:], 4.0 * (z[3:] + 3.0)))
            den = float(np.sum(w_ov[:3])) + float(np.sum(w_ov[3:]) * 16.0)
            v_est = num / max(den, 1.0e-12)
            q_est = 1.0 + 4.0 * (v_est - 1.0)
            z_est = np.concatenate([np.full(3, v_est), np.full(6, q_est)])
            r = z - z_est
            return SimpleNamespace(
                x=np.array([v_est], dtype=np.float64),
                residual=r,
                z_est=z_est,
                objective=0.5 * float(np.dot(w_ov, r * r)),
                converged=True,
                max_correction=1.0e-8,
            )

        init_res = _solve_v(np.array([1.0]), w, 15)
        out = run_general_hetero_dominance_gnc_screen(
            init_res,
            np.array([1.0], dtype=np.float64),
            base_weights=w,
            protected_mask=prot,
            group_ids=gids,
            base_z=z,
            threshold=3.0,
            dof=8,
            estimate_weighted_fn=_solve_v,
            snapshot_fn=lambda: None,
            restore_fn=lambda s: None,
        )
        self.assertIsNotNone(out)
        self.assertEqual(out[3][0], 2)


if __name__ == "__main__":
    unittest.main()
