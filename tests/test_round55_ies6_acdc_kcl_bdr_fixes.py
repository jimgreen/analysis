"""第 55 轮定向消缺专项回归测试。

覆盖核心修复：
1. 交直流混联 `_hybrid_direct_state_coverage_ok()` 纳入耦合母线 KCL 桶，避免满可观耦合网误补假电压伪量测；
2. 交直流 BDR 粗筛临时无直测换流器 Tikhonov 零锚在退出后完整卸载且不污染实例活动状态/可观测性结果，并大幅压降
   `case24_7_hvdc` / `case67_hvdc` 高误杀，同时 100% 维持满测点 `base_meas_2` 零代管与 `base_meas_1` 零偏置；
3. `select_dominant_critical_outliers_for_reanchor()` 基于 WLS 杠杆下界
   ``e_eff = max(|r_i|, r_{N,i} / sqrt(w_i))`` 的反杠杆等能量微权封顶，消除高杠杆掩蔽与大标度物理量
   （如蒸汽比焓）软重锚停在 ``w=0.01`` 后与守恒方程 50-50 拔河的尺度失配；
4. 多能 `ies6_ieee30_all_six_domains [sc2_light_reverse/ext_meas_4]` 基准实测验真（`J/dof < 2.0`）。
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.sparse import csr_matrix

from algorithm_parameters import StateEstimationParameters
from secore.hybrid_se import HybridStateEstimator
from secore.se_math import select_dominant_critical_outliers_for_reanchor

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


class _DummyHybridCoverage(HybridStateEstimator):
    """用于独立验证 `_hybrid_direct_state_coverage_ok()` 的轻量桩对象。"""

    def __init__(self, start: int, n_state: int, plan) -> None:
        self.hybrid_state_start = int(start)
        self.hybrid_n_state = int(n_state)
        self._active_hybrid_measurement_plan = plan


class TestRound55Fixes(unittest.TestCase):
    """第 55 轮核心数学与工程修复单元测试。"""

    def test_hybrid_direct_state_coverage_includes_coupled_kcl_buckets(self) -> None:
        """无直接换流器功率量测、仅靠耦合母线 KCL 覆盖换流器状态列时应判定为已覆盖。"""
        empty_bucket = SimpleNamespace(jcol_p=np.array([], dtype=np.int64))
        plan_without_kcl = SimpleNamespace(
            dcac_p_dc=empty_bucket,
            dcac_p_ac=empty_bucket,
            dcac_q_ac=empty_bucket,
            coupled_dc_i_bal=empty_bucket,
            coupled_ac_p_bal=empty_bucket,
            coupled_ac_q_bal=empty_bucket,
        )
        dummy_miss = _DummyHybridCoverage(start=10, n_state=2, plan=plan_without_kcl)
        self.assertFalse(dummy_miss._hybrid_direct_state_coverage_ok())

        plan_with_kcl = SimpleNamespace(
            dcac_p_dc=empty_bucket,
            dcac_p_ac=empty_bucket,
            dcac_q_ac=empty_bucket,
            coupled_dc_i_bal=SimpleNamespace(jcol_p=np.array([10], dtype=np.int64)),
            coupled_ac_p_bal=SimpleNamespace(jcol_p=np.array([11], dtype=np.int64)),
            coupled_ac_q_bal=empty_bucket,
        )
        dummy_ok = _DummyHybridCoverage(start=10, n_state=2, plan=plan_with_kcl)
        self.assertTrue(dummy_ok._hybrid_direct_state_coverage_ok())

    def test_reanchor_unmasks_high_leverage_large_scale_gross_error(self) -> None:
        """高杠杆掩蔽导致表面残差 |r| 很小（如 1.91）但 r_N/sqrt(w) 极大（如 1473.5）时，
        必须按反杠杆有效粗差幅值 e_eff 封顶至无量纲等能量微权，而非停在 w=0.01。
        """
        H = csr_matrix(np.eye(3, dtype=np.float64))
        weights = np.array([8.0, 0.08, 1000.0], dtype=np.float64)
        # 行 0：高杠杆掩蔽的蒸汽比焓粗差，表面 |r|=1.907 <= 10，但 r_N/sqrt(w)=4167.8/sqrt(8)=1473.5
        # 行 1：直接暴露的蒸汽比焓粗差，|r|=1694.6，r_N=479.3
        # 行 2：常规标幺值电侧粗差，w=1000, r_N=60 => e_eff=60/sqrt(1000)=1.897 <= 10
        normalized = np.array([4167.8136, 479.2965, 60.0], dtype=np.float64)
        residual = np.array([-1.907, 1694.569, 0.12], dtype=np.float64)

        pairs = select_dominant_critical_outliers_for_reanchor(
            H,
            critical_rows=[0, 1, 2],
            usable_rows=[],
            normalized=normalized,
            weights=weights,
            base_threshold=3.0,
            residual=residual,
        )
        out = dict(pairs)
        self.assertIn(0, out)
        self.assertIn(1, out)
        self.assertIn(2, out)

        # 行 0：反杠杆还原 e_eff ≈ 1473.54 => w_energy ≈ 1e-2 / 1473.54^2 ≈ 4.605e-9（严禁停在 0.01）
        self.assertGreaterEqual(out[0], 1.0e-10)
        self.assertLess(out[0], 1.0e-7)
        expected_w0 = 1.0e-2 / ((4167.8136 / np.sqrt(8.0)) ** 2)
        self.assertTrue(np.isclose(out[0], expected_w0, rtol=1e-3), msg=f"out[0]={out[0]}, expected={expected_w0}")

        # 行 1：直接大标度残差 |r| ≈ 1694.57 => w_energy ≈ 3.48e-9
        self.assertGreaterEqual(out[1], 1.0e-10)
        self.assertLess(out[1], 1.0e-7)

        # 行 2：小标度电侧量测（e_eff <= 10）保持原 w_floor = 0.01 行为不变
        self.assertAlmostEqual(out[2], 1.0e-2, places=6)

    @unittest.skipUnless(
        (BENCH_ROOT / "ies_eh_ehh" / "ies6_ieee30_all_six_domains" / "scenarios" / "sc2_light_reverse" / "model.meas_4").is_file(),
        "需要外置基准库 se_benchmarks",
    )
    def test_ies6_ieee30_sc2_ext_meas_4_residual_and_convergence(self) -> None:
        """ies6_ieee30 [sc2_light_reverse/ext_meas_4] 须收敛且 J/dof 彻底压至 2.0 以下。"""
        base = BENCH_ROOT / "ies_eh_ehh" / "ies6_ieee30_all_six_domains" / "scenarios" / "sc2_light_reverse"
        se = HybridStateEstimator(
            str(base / "model.e"),
            str(base / "model.meas_4"),
            parameters=_strict_params(bdr=True, max_remove=100),
        )
        se.run(remove_bad_data=True, verbose=False)
        me_res = se.multi_energy_estimate_result
        self.assertIsNotNone(me_res)
        self.assertTrue(bool(me_res.converged))
        dof = max(int(me_res.residual.size) - int(me_res.x.size), 1)
        j_over_dof = (2.0 * float(me_res.objective)) / float(dof)
        self.assertLess(j_over_dof, 2.0, msg=f"期望 J/dof < 2.0，实测 {j_over_dof:.4f}")

    @unittest.skipUnless(
        (BENCH_ROOT / "acdc_grid" / "case24_7_hvdc" / "scenarios" / "sc2_light_reverse" / "model.meas_4").is_file()
        and (BENCH_ROOT / "acdc_grid" / "case24_7_hvdc" / "model.meas_2").is_file(),
        "需要外置基准库 se_benchmarks",
    )
    def test_acdc_case24_7_hvdc_bdr_cleanup_and_zero_pseudo_fill(self) -> None:
        """验证 case24_7_hvdc BDR 临时零锚卸载无泄漏，且满测点 base_meas_2 零内部代管。"""
        # 1) BDR 工况：收敛、总删数大幅收敛、原 measurements 与 observability_result 不残留临时零锚
        sc2_dir = BENCH_ROOT / "acdc_grid" / "case24_7_hvdc" / "scenarios" / "sc2_light_reverse"
        se_bdr = HybridStateEstimator(
            str(sc2_dir / "model.e"),
            str(sc2_dir / "model.meas_4"),
            parameters=_strict_params(bdr=True, max_remove=100),
        )
        orig_meas_len = len(se_bdr.measurements)
        bdr_res = se_bdr.run(remove_bad_data=True, verbose=False)
        self.assertTrue(bool(bdr_res.statistics.converged))
        self.assertEqual(len(se_bdr.measurements), orig_meas_len)
        active_names = getattr(se_bdr.active_measurements, "name", ())
        self.assertTrue(
            all("_bdr_conv_reg_" not in str(nm) for nm in active_names),
            "BDR 结束后活动量测中不得残留临时换流器正则锚",
        )
        bad_cnt = int(bdr_res.statistics.bad_data_count)
        self.assertLessEqual(bad_cnt, 20, msg=f"误杀未压降：删去 {bad_cnt} 条")

        # 2) 满测点 base_meas_2：零内部代管、零伪量测新增
        bm2_dir = BENCH_ROOT / "acdc_grid" / "case24_7_hvdc"
        se_bm2 = HybridStateEstimator(
            str(bm2_dir / "model.e"),
            str(bm2_dir / "model.meas_2"),
            parameters=_strict_params(bdr=False, max_remove=0),
        )
        bm2_res = se_bm2.run(remove_bad_data=False, verbose=False)
        self.assertTrue(bool(bm2_res.statistics.converged))
        obs = se_bm2.observability_result
        self.assertIsNotNone(obs)
        self.assertEqual(int(getattr(obs, "pseudo_filled_states", 0)), 0)
        self.assertEqual(int(getattr(obs, "pseudo_meas_added", 0)), 0)

    def test_gnc_irls_deterministic_without_wallclock_cutoff(self) -> None:
        """验证 GNC-IRLS 显影已彻底移除墙钟截断，即使传入 time_budget_s=0.0 仍按确定性轮数完整运行。"""
        from secore.se_bdr_engine import run_general_hetero_dominance_gnc_screen

        calls = {"n": 0}
        # 构造高权霸主（前 2 行 w=1e4 强拉偏，其余 18 行 w=1.0 全部残留 ~20σ）
        n_m = 20
        w_base = np.ones(n_m, dtype=np.float64)
        w_base[:2] = 1.0e4
        prot = np.zeros(n_m, dtype=bool)
        g_ids = np.zeros(n_m, dtype=np.int64)
        r_init = np.full(n_m, 25.0, dtype=np.float64)
        r_init[:2] = 0.05
        init_res = SimpleNamespace(
            x=np.array([1.0], dtype=np.float64),
            residual=r_init,
            z_est=np.zeros(n_m, dtype=np.float64),
            converged=True,
            objective=0.5 * float(np.dot(w_base, r_init * r_init)),
            max_correction=1.0e-9,
        )

        def _fake_est(x_cur, w_cur, _cap):
            calls["n"] += 1
            r_new = np.full(n_m, 0.2, dtype=np.float64)
            r_new[:2] = 25.0
            return SimpleNamespace(
                x=np.array([0.0], dtype=np.float64),
                residual=r_new,
                z_est=np.zeros(n_m, dtype=np.float64),
                converged=True,
                objective=0.5 * float(np.dot(w_cur, r_new * r_new)),
                max_correction=1.0e-9,
            )

        out = run_general_hetero_dominance_gnc_screen(
            init_res,
            np.array([0.0], dtype=np.float64),
            base_weights=w_base,
            protected_mask=prot,
            group_ids=g_ids,
            base_z=np.zeros(n_m, dtype=np.float64),
            threshold=3.0,
            dof=n_m - 1,
            estimate_weighted_fn=_fake_est,
            snapshot_fn=lambda: None,
            restore_fn=lambda _s: None,
            max_gnc_rounds=4,
            time_budget_s=0.0,
        )
        self.assertIsNotNone(out)
        self.assertGreaterEqual(calls["n"], 3)

    @unittest.skipUnless(
        (BENCH_ROOT / "ac_grid" / "case1888_rte" / "scenarios" / "sc2_light_reverse" / "model.meas_2").is_file(),
        "需要外置基准库 se_benchmarks",
    )
    def test_ac_low_voltage_ghost_branch_escape_case1888(self) -> None:
        """case1888_rte [sc2_light_reverse/ext_meas_2] 应自动逃离 bus_1777 低压分岔伪根并严格降低目标函数。"""
        from secore.ac_se import ACStateEstimator

        base = BENCH_ROOT / "ac_grid" / "case1888_rte" / "scenarios" / "sc2_light_reverse"
        ac = ACStateEstimator(
            str(base / "model.e"),
            str(base / "model.meas_2"),
            parameters=_strict_params(bdr=False, max_remove=0),
        )
        ac.run(remove_bad_data=False, verbose=False)
        er = ac.estimate_result
        self.assertIsNotNone(er)
        self.assertTrue(bool(er.converged))
        _, v_arr = ac._unpack_state(er.x)
        bns = [str(x) for x in ac._ac_node_names]
        p1777 = bns.index("bus_1777")
        self.assertGreater(float(v_arr[p1777]), 1.05, msg=f"bus_1777 仍陷于低压伪根: V={v_arr[p1777]:.4f}")
        self.assertLess(float(er.objective), 61.0, msg=f"目标函数未降至高压真解: obj={er.objective:.4f}")

    @unittest.skipUnless(
        (BENCH_ROOT / "acdc_grid" / "north_sea_mtdc_acdc" / "scenarios" / "sc1_heavy_load" / "model.meas_4").is_file(),
        "需要外置基准库 se_benchmarks",
    )
    def test_acdc_north_sea_two_phase_unload_recovers_all_tp(self) -> None:
        """north_sea_mtdc_acdc [sc1/ext_meas_4] 卸载临时零锚后须经 Phase-2 精筛完整收回真坏数据。"""
        sc1_dir = BENCH_ROOT / "acdc_grid" / "north_sea_mtdc_acdc" / "scenarios" / "sc1_heavy_load"
        se = HybridStateEstimator(
            str(sc1_dir / "model.e"),
            str(sc1_dir / "model.meas_4"),
            parameters=_strict_params(bdr=True, max_remove=100),
        )
        res = se.run(remove_bad_data=True, verbose=False)
        self.assertTrue(bool(res.statistics.converged))
        removed_list = getattr(se, "removed_bad_data", None) or []
        self.assertGreaterEqual(len(removed_list), 25)
        self.assertLess(float(res.statistics.objective), 2.0)


if __name__ == "__main__":
    unittest.main()
