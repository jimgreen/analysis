"""第 66 轮全量 818 异常断面收口专项单元测试与基准回归守护。

覆盖 4 项数学根因修复：
1. 多能/单流体 Post-BDR Lost-Anchor 补锚层级（直接缺秩右零空间列 100x 优先级不被全连通主干 BFS 淹没）
   + 失锚叶子节点零压降先验（p_leaf = p_neighbor => q = 0）与平启动保底；
2. 电侧 GNC 轮间低压鞍结高压分支重投影 + 规模无关极稀疏孤立贴边容忍（<= 0.2% 节点且移交前复位高压初值）；
3. 通用异构权重霸权 GNC 验收：排除已显影霸主 (~hi_exposed) 后结合受保护物理守恒方程（REG_LAW/PIPE_LAW/FLOW_BALANCE）
   的有界截断能量证伪，避免双重惩罚掩盖物理守恒律压倒性改善；
4. 流体/多能 KKT 物理盒边界不可行证书（bound_infeasibility_certificate_rows）对齐 min_eff_ratio=2.5，
   消除 [12.0, 18.0+] 物理不可行界外粗差漏检盲区。
"""
from __future__ import annotations

import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.sparse import csr_matrix

from algorithm_parameters import StateEstimationParameters
from secore.hybrid_se import HybridStateEstimator
from secore.se_bdr_engine import (
    run_general_hetero_dominance_gnc_screen,
    run_initial_robust_warmup_stage,
)

BENCH_ROOT = Path(r"D:\codex\se_benchmarks")


def _qinling_strict_params(max_remove: int = 100) -> StateEstimationParameters:
    return StateEstimationParameters(
        tol=1e-8,
        max_iter=200,
        diff_step=1e-6,
        flat_start=True,
        bad_threshold=4.0,
        max_remove=int(max_remove),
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
    )


class TestRound66All818Closure(unittest.TestCase):
    """第 66 轮 4 项数学根因修复专项断言。"""

    def test_general_hetero_gnc_non_hi_conservation_falsification(self) -> None:
        """多能局部高权霸权压爆受保护守恒方程时，排除已显影霸主自身后应按守恒泄压正确采纳 GNC。"""
        # 构造 40 条测点：
        # - 0..27: 健康普通测点 (w=1.0, group=1)
        # - 28..29: 高权霸主 (w=1000.0, group=2)，原 WLS 残差极小 (u_wls=1.5)，GNC 显影至 u_rob=20.0
        # - 30..35: 同组普通测点 (w=1.0, group=2)，原 WLS 略偏 (u_wls=2.5)，GNC 微降 (u_rob=2.2)
        # - 36..39: 受保护物理守恒方程 (w=1e4, protected=True)，原 WLS 被霸主压爆 (u_wls=30.0)，GNC 归零 (u_rob=0.0)
        n_m = 40
        w = np.ones(n_m, dtype=np.float64)
        w[28:30] = 1000.0
        w[36:40] = 1.0e4
        prot = np.zeros(n_m, dtype=bool)
        prot[36:40] = True
        g = np.ones(n_m, dtype=np.int64)
        g[28:36] = 2

        # 在 w_eq 中：group=2 中位权为 1.0，故 w_eq[28:30] 封顶为 4.0（sqrt(w_eq)=2.0）
        r_init = np.zeros(n_m, dtype=np.float64)
        r_init[:28] = 0.05
        r_init[28:30] = 0.75  # u_wls_eq = 2.0 * 0.75 = 1.5
        r_init[30:36] = 2.5   # u_wls_eq = 2.5
        r_init[36:40] = 0.30  # u_wls_eq = 100 * 0.30 = 30.0 (cap=16 each -> 64)

        r_dom = np.zeros(n_m, dtype=np.float64)
        r_dom[:28] = 0.05
        r_dom[28:30] = 10.0   # u_rob_eq = 20.0 (显影高权霸主！cap=+16 each)
        r_dom[30:36] = 2.2    # 非霸主普通测点微降
        r_dom[36:40] = 0.0    # 物理守恒方程彻底归零！

        z = np.zeros(n_m, dtype=np.float64)
        x0 = np.zeros(6, dtype=np.float64)
        init_res = SimpleNamespace(
            converged=False,
            x=x0.copy(),
            residual=r_init.copy(),
            z_est=z - r_init,
            objective=float(0.5 * np.dot(w, r_init ** 2)),
            max_correction=0.5,
        )

        def est_weighted(x_s, w_d, cap):
            return SimpleNamespace(
                converged=True,
                x=x_s + 0.01,
                residual=r_dom.copy(),
                z_est=z - r_dom,
                objective=float(0.5 * np.dot(w_d, r_dom ** 2)),
                max_correction=1.0e-4,
            )

        out = run_general_hetero_dominance_gnc_screen(
            init_res,
            x0,
            base_weights=w,
            protected_mask=prot,
            base_z=z,
            group_ids=g,
            threshold=4.0,
            dof=10,
            snapshot_fn=lambda: None,
            restore_fn=lambda s: None,
            estimate_weighted_fn=est_weighted,
            is_state_healthy_fn=lambda x: True,
            max_gnc_rounds=3,
        )
        self.assertIsNotNone(out, "守恒方程压倒性泄压且高权霸主显影时应采纳 GNC")
        _, _, _, cand_rows, _ = out
        self.assertIn(28, cand_rows[:3])
        self.assertIn(29, cand_rows[:3])

    def test_electric_gnc_reprojects_collapsed_voltage_and_tolerates_sparse_oob(self) -> None:
        """大型电网 GNC 轮间应将孤立低压鞍结母线重投回高压初值，且允许 <=0.2% 孤立贴边节点同时移交前复位高压值。"""
        n_bus = 600  # 0.2% 预算为 1 个孤立母线
        n_m = 600
        x0 = np.ones(n_bus, dtype=np.float64)
        v_cols = np.arange(n_bus, dtype=np.intp)
        w = np.full(n_m, 10.0, dtype=np.float64)
        w[:20] = 400.0  # 异构 40x 高权跨度
        prot = np.zeros(n_m, dtype=bool)
        g = np.full(n_m, 11, dtype=np.int64)
        base_z = np.ones(n_m, dtype=np.float64)

        # 初解未收敛且全局偏大
        r_init = np.full(n_m, 0.8, dtype=np.float64)
        r_init[:5] = 0.05  # 高权霸主掩蔽
        init_res = SimpleNamespace(
            converged=False,
            x=np.full(n_bus, 0.75, dtype=np.float64),
            residual=r_init.copy(),
            z_est=base_z - r_init,
            objective=float(0.5 * np.dot(w, r_init ** 2)),
            max_correction=0.5,
            H=csr_matrix(np.eye(n_m, n_bus)),
            gain=None,
            residual_inf=float(np.max(np.abs(r_init))),
            _coarse_stopped=False,
        )

        seen_v_min_in = []
        round_idx = [0]

        def est_weighted(x_seed, w_ov, m_cap=12, loc_aat=None):
            round_idx[0] += 1
            seen_v_min_in.append(float(np.min(x_seed[v_cols])))
            x_out = np.ones(n_bus, dtype=np.float64)
            # 第 1 轮模拟 2 个母线掉进低压鞍结伪根 (0.11)；后续仅 1 个孤立母线贴死 0.1001
            if round_idx[0] == 1:
                x_out[0] = 0.11
                x_out[1] = 0.12
            else:
                x_out[0] = 0.1001
            r_out = np.full(n_m, 0.02, dtype=np.float64)
            r_out[:5] = 2.0  # 高权霸主显影 (u_eq = sqrt(40)*2 = 12.6)
            return SimpleNamespace(
                converged=True,
                x=x_out,
                residual=r_out,
                z_est=base_z - r_out,
                objective=float(0.5 * np.dot(w_ov, r_out ** 2)),
                max_correction=1.0e-3,
            )

        def eval_fn(xv, out_z):
            out_z[:] = xv

        def res_fn(ze, out_r):
            out_r[:] = base_z - ze

        new_res, new_x0, items = run_initial_robust_warmup_stage(
            init_res,
            x0,
            evaluate_fn=eval_fn,
            residual_fn=res_fn,
            jacobian_fn=lambda xv: csr_matrix(np.eye(n_m, n_bus)),
            estimate_warm_fn=lambda xs: init_res,
            make_bad_item_fn=lambda rp, rv, scv, zv: (rp, rv, scv, zv),
            base_weights=w,
            base_is_pseudo=prot,
            base_z=base_z,
            group_ids=g,
            v_cols=v_cols,
            a_cols=np.empty(0, dtype=np.intp),
            v_min=0.1,
            v_max=1.9,
            threshold=4.0,
            base_threshold=4.0,
            max_iter=60,
            n_state=n_bus,
            max_remove=50,
            estimate_weighted_fn=est_weighted,
        )
        # 第 2 轮入参电压应已被重投影回 1.0（>= 0.99），而非停留在 0.11
        self.assertGreaterEqual(len(seen_v_min_in), 2)
        self.assertGreaterEqual(seen_v_min_in[1], 0.99)
        # 应成功采纳 GNC 显影清单，且移交外层的 new_res.x / new_x0 已将孤立贴边母线复位至高压 1.0
        self.assertIsNotNone(items)
        self.assertGreaterEqual(len(items), 5)
        self.assertGreaterEqual(float(np.min(new_res.x)), 0.99)
        self.assertGreaterEqual(float(np.min(new_x0)), 0.99)

    @unittest.skipUnless(
        (BENCH_ROOT / "steam_net" / "steam_seu_hs3_225" / "scenarios" / "sc3_n1_contingency" / "model.e").exists(),
        "未挂载 D:\\codex\\se_benchmarks 基准库",
    )
    def test_real_steam_seu_hs3_225_post_bdr_full_rank_converged(self) -> None:
        """全量 818 唯一原缺秩断面 steam_seu_hs3_225 [sc3/em4] 必须满秩 674/674 且严格收敛。"""
        d = BENCH_ROOT / "steam_net" / "steam_seu_hs3_225" / "scenarios" / "sc3_n1_contingency"
        se = HybridStateEstimator(
            e_file=str(d / "model.e"),
            meas_file=str(d / "model.meas_4"),
            parameters=_qinling_strict_params(100),
        )
        se.run(remove_bad_data=True)
        res = se.multi_energy_estimate_result
        self.assertTrue(bool(res.converged))
        self.assertTrue(bool(res.observability.observable))
        self.assertEqual(int(res.observability.deficiency), 0)

    @unittest.skipUnless(
        (BENCH_ROOT / "ac_grid" / "case1888_rte" / "scenarios" / "sc1_heavy_load" / "model.e").exists(),
        "未挂载 D:\\codex\\se_benchmarks 基准库",
    )
    def test_real_case1888_rte_sc1_em4_low_fp_and_clean_obj(self) -> None:
        """case1888_rte [sc1/em4] 必须彻底消除高压崩溃伪根退化（终态低目标且零大规模误杀）。"""
        d = BENCH_ROOT / "ac_grid" / "case1888_rte" / "scenarios" / "sc1_heavy_load"
        se = HybridStateEstimator(
            e_file=str(d / "model.e"),
            meas_file=str(d / "model.meas_4"),
            parameters=_qinling_strict_params(100),
        )
        sr = se.run(remove_bad_data=True)
        st = sr.statistics
        self.assertTrue(bool(st.converged))
        self.assertLess(float(st.objective), 100.0)
        self.assertLessEqual(len(sr.bad_data), 45)

    @unittest.skipUnless(
        (BENCH_ROOT / "ies_eh_ehh" / "ies5_ieee14_g20_h22_h2_11_w11" / "scenarios" / "sc2_light_reverse" / "model.e").exists(),
        "未挂载 D:\\codex\\se_benchmarks 基准库",
    )
    def test_real_ies5_and_ehh_ieee14_sc2_em4_exact_recovery(self) -> None:
        """ies5_ieee14 与 ehh_ieee14 [sc2/em4] 均须满秩收敛且消除残留高目标粗差。"""
        for cid in ("ies5_ieee14_g20_h22_h2_11_w11", "ehh_ieee14_h2_24_h22_60"):
            d = BENCH_ROOT / "ies_eh_ehh" / cid / "scenarios" / "sc2_light_reverse"
            se = HybridStateEstimator(
                e_file=str(d / "model.e"),
                meas_file=str(d / "model.meas_4"),
                parameters=_qinling_strict_params(100),
            )
            se.run(remove_bad_data=True)
            res = se.multi_energy_estimate_result
            self.assertTrue(bool(res.converged), cid)
            self.assertTrue(bool(res.observability.observable), cid)
            self.assertLess(float(res.objective), 30.0, cid)


if __name__ == "__main__":
    unittest.main()
