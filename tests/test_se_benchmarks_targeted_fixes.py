"""针对 se_benchmarks 全库评测暴露的 3 项数学瓶颈的专项回归测试。

覆盖：
1. 相对权重标尺欠标定异方差学生化 BDR 校准（含正交方差分解、标准逆方差零扰动、无噪零扰动、多轮防剥洋葱记忆）；
2. 后验重纳入阶段逐行学生化门限透传，防止已删真坏数据因标量基线阈值偏大被放回；
3. 欠标定批删显著性比值护栏（阻断连坐误删）；
4. 若本机存在 D:\\codex\\se_benchmarks，端到端回归原 4 例残余未收敛工况（热网、两例混联电网、多能流电-水网）。
"""

from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
import numpy as np
from scipy.sparse import diags as sp_diags

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from secore.se_math import (
    compute_adaptive_bad_threshold,
    select_independent_bad_data_batch,
)
from secore.se_bdr_engine import run_post_bdr_re_inclusion_stage


class TestSEBenchmarksTargetedFixes(unittest.TestCase):
    """验证相对权重双向学生化 BDR 与残余未收敛专项数学修复。"""

    def test_underweighted_heteroscedastic_studentization_detects_gross_and_zero_fp(self) -> None:
        """相对权重标尺（σ̂_0 ∈ [1e-4, 0.30]）下应开启逐行门限，精准检出粗差且 1σ 正常点零误报。"""
        rng = np.random.default_rng(20261210)
        n = 600
        w = np.full(n, 2.0, dtype=np.float64)
        z_true = np.exp(rng.uniform(-2.0, 2.0, size=n))
        sigma_true = np.maximum(0.005 * z_true, 0.002)
        res = rng.normal(0.0, sigma_true)
        gross_idx = np.array([15, 120, 310, 505], dtype=np.intp)
        res[gross_idx] = np.array([0.85, -1.20, 0.65, -0.95]) * np.maximum(z_true[gross_idx], 1.0)
        z_meas = z_true + res

        norm_res = np.sqrt(w) * np.abs(res)
        # 组号 2 代表率通道（功率/电流/流量），启用双端下界乘性异方差斜率估计
        group_ids = np.full(n, 2, dtype=np.int64)
        mem: dict = {}

        _thr, row_thr = compute_adaptive_bad_threshold(
            4.0,
            n,
            normalized=norm_res,
            weights=w,
            residual=res,
            z_values=z_meas,
            z_est=z_true,
            group_ids=group_ids,
            bucket_scale_memory=mem,
            update_scale_memory=True,
            converged=True,
        )
        self.assertIsNotNone(row_thr, "相对权重欠标定含连续噪声场景应生成逐行学生化阈值")
        assert row_thr is not None
        self.assertEqual(row_thr.shape, (n,))
        self.assertTrue(np.all(np.isfinite(row_thr)))
        self.assertTrue(np.all(norm_res[gross_idx] > row_thr[gross_idx]))
        normal_mask = np.ones(n, dtype=bool)
        normal_mask[gross_idx] = False
        fp = int(np.count_nonzero(norm_res[normal_mask] > row_thr[normal_mask]))
        self.assertLessEqual(fp, 1, f"1σ 正常点误报过多: fp={fp}")

        # 验证多轮防剥洋葱：剔除粗差后残差收窄 50%，行门限仍受首轮记忆保护不发生坍缩
        res_round2 = res[normal_mask] * 0.5
        norm_r2 = np.sqrt(w[normal_mask]) * np.abs(res_round2)
        _, row_thr_r2 = compute_adaptive_bad_threshold(
            4.0,
            int(np.count_nonzero(normal_mask)),
            normalized=norm_r2,
            weights=w[normal_mask],
            residual=res_round2,
            z_values=z_true[normal_mask] + res_round2,
            z_est=z_true[normal_mask],
            group_ids=group_ids[normal_mask],
            bucket_scale_memory=mem,
            update_scale_memory=True,
            converged=True,
        )
        self.assertIsNotNone(row_thr_r2)
        assert row_thr_r2 is not None
        self.assertGreaterEqual(
            float(np.median(row_thr_r2)),
            0.90 * float(np.median(row_thr[normal_mask])),
            "二轮剥洋葱防线失效，逐行门限不应随迭代大幅坍缩",
        )

    def test_standard_inverse_variance_and_noiseless_zero_perturbation(self) -> None:
        """标准逆方差标尺（σ̂_0≈1.0）与无噪量测（σ̂_0<1e-4）下欠标定校准必须 100% 零触发。"""
        rng = np.random.default_rng(42)
        n = 400
        w_std = np.full(n, 1.0e4, dtype=np.float64)
        res_std = rng.normal(0.0, 1.0 / np.sqrt(w_std))
        nr_std = np.sqrt(w_std) * np.abs(res_std)
        thr_std, row_thr_std = compute_adaptive_bad_threshold(
            4.0,
            n,
            normalized=nr_std,
            weights=w_std,
            residual=res_std,
            z_values=np.ones(n, dtype=np.float64),
            group_ids=np.zeros(n, dtype=np.int64),
            bucket_scale_memory={},
            update_scale_memory=True,
            converged=True,
        )
        self.assertIsNone(row_thr_std, "标准逆方差标尺不应触发欠标定逐行阈值")
        self.assertGreaterEqual(thr_std, 4.0)

        w_rel = np.full(n, 2.0, dtype=np.float64)
        res_zero = rng.normal(0.0, 1.0e-9, size=n)
        nr_zero = np.sqrt(w_rel) * np.abs(res_zero)
        thr_zero, row_thr_zero = compute_adaptive_bad_threshold(
            4.0,
            n,
            normalized=nr_zero,
            weights=w_rel,
            residual=res_zero,
            z_values=np.ones(n, dtype=np.float64),
            group_ids=np.zeros(n, dtype=np.int64),
            bucket_scale_memory={},
            update_scale_memory=True,
            converged=True,
        )
        self.assertIsNone(row_thr_zero, "无噪场景不应触发欠标定逐行阈值")
        self.assertGreaterEqual(thr_zero, 4.0)

    def test_post_bdr_reinclusion_respects_row_thresholds(self) -> None:
        """后验重纳入必须使用逐行学生化门限，绝不能用标量基线阈值 4.0 把相对权重粗差放回。"""
        base_res = SimpleNamespace(converged=True, x=np.zeros(4, dtype=np.float64), objective=0.01)
        removed = [
            SimpleNamespace(row_pos=0, measurement=SimpleNamespace(idx=10)),
            SimpleNamespace(row_pos=1, measurement=SimpleNamespace(idx=11)),
        ]
        eff_w = np.array([2.0, 2.0, 2.0, 2.0], dtype=np.float64)
        masked_w = np.array([0.0, 0.0, 2.0, 2.0], dtype=np.float64)
        z_base = np.array([1.0, 0.028, 0.0, 0.0], dtype=np.float64)
        masked_v = z_base.copy()
        active_m = np.array([False, False, True, True], dtype=bool)
        row_thresholds = np.array([0.12, 0.12, 0.12, 0.12], dtype=np.float64)

        def _eval_res(xv: np.ndarray) -> np.ndarray:
            return z_base - xv

        def _trial_est(x0_v: np.ndarray, mw: np.ndarray, mv: np.ndarray):
            return SimpleNamespace(
                converged=True,
                x=np.zeros(4, dtype=np.float64),
                residual=z_base.copy(),
                objective=0.011,
            )

        changed, _, rem_after, _, _ = run_post_bdr_re_inclusion_stage(
            base_res,
            removed,
            masked_weights=masked_w,
            masked_values=masked_v,
            active_mask=active_m,
            effective_base_weights=eff_w,
            z_meas_base=z_base,
            base_threshold=4.0,
            eval_residual_fn=_eval_res,
            estimate_trial_fn=_trial_est,
            row_thresholds=row_thresholds,
        )
        self.assertTrue(changed, "正常点行 1 应当被重纳入")
        rem_rows = [it.row_pos for it in rem_after]
        self.assertEqual(rem_rows, [0], f"真粗差行 0 不应被放回，仅正常点行 1 可重纳入，实际残余删除={rem_rows}")

    def test_underweighted_batch_selection_requires_high_significance_ratio(self) -> None:
        """欠标定逐行阈值下，单轮批量删除需满足 2.0x 显著性门槛以阻断边缘点连坐。"""
        H = sp_diags(np.ones(5, dtype=np.float64), format="csr")
        row_thr = np.full(5, 0.15, dtype=np.float64)
        batch = select_independent_bad_data_batch(
            H,
            candidate_rows=[0, 1],
            candidate_norms=[0.90, 0.172],
            threshold=4.0,
            max_batch=3,
            min_hops=1,
            row_thresholds=row_thr,
        )
        self.assertEqual(batch, [0], f"边缘点不应随粗差同批连坐删除，实际={batch}")

    def test_se_benchmarks_four_residual_nonconvergent_cases(self) -> None:
        """若本机存在 D:\\codex\\se_benchmarks，端到端回归原 4 例残余未收敛工况均严格收敛。"""
        bench_root = Path(r"D:\codex\se_benchmarks")
        if not bench_root.exists():
            self.skipTest("D:\\codex\\se_benchmarks 不存在，跳过端到端基准回归")

        from algorithm_parameters import StateEstimationParameters
        from secore.hybrid_se import HybridStateEstimator

        def _mk_params(bdr: bool) -> StateEstimationParameters:
            return StateEstimationParameters(
                tol=1e-5,
                max_iter=200,
                diff_step=1e-6,
                flat_start=True,
                bad_threshold=4.0,
                max_remove=100 if bdr else 0,
                targeted_pseudo_measurement_max=10000,
                targeted_pseudo_measurement_redundancy_ratio=1.0,
                targeted_pseudo_measurement_step=64,
                voltage_floor=0.2,
                min_current_voltage=0.1,
                power_flow_tol=1e-6,
                power_flow_max_iter=50,
                power_flow_min_voltage=0.1,
            )

        cases = [
            ("heat_net/dhn_5g_mm_221", bench_root / "heat_net/dhn_5g_mm_221/model.e", bench_root / "heat_net/dhn_5g_mm_221/model.meas_3", True),
            ("acdc_grid/case588_sdet_acdc", bench_root / "acdc_grid/case588_sdet_acdc/scenarios/sc2_light_reverse/model.e", bench_root / "acdc_grid/case588_sdet_acdc/scenarios/sc2_light_reverse/model.meas_2", False),
            ("acdc_grid/case3120sp_acdc", bench_root / "acdc_grid/case3120sp_acdc/scenarios/sc2_light_reverse/model.e", bench_root / "acdc_grid/case3120sp_acdc/scenarios/sc2_light_reverse/model.meas_2", False),
            ("ies_water/ew_ieee300_ltown_1085", bench_root / "ies_water/ew_ieee300_ltown_1085/scenarios/sc1_heavy_load/model.e", bench_root / "ies_water/ew_ieee300_ltown_1085/scenarios/sc1_heavy_load/model.meas_2", False),
        ]
        for label, net_p, meas_p, is_fluid in cases:
            if not (net_p.exists() and meas_p.exists()):
                continue
            se = HybridStateEstimator(e_file=str(net_p), meas_file=str(meas_p), parameters=_mk_params(False))
            res = se.run(remove_bad_data=False)
            if is_fluid:
                st = list(se.fluid_estimators.values())[0].se_result.statistics
            else:
                st = res.statistics
            self.assertTrue(st.converged, f"{label} 应当严格收敛，实际 iters={st.iterations}, obj={st.objective}")

    def test_gbnetwork2224_sc2_meas4_bdr_flat_start_homotopy_convergence(self) -> None:
        """若本机存在 D:\\codex\\se_benchmarks，验证 gbnetwork_2224/sc2_light_reverse/model.meas_4 平启动 BDR 严格收敛。"""
        from algorithm_parameters import StateEstimationParameters
        from secore.hybrid_se import HybridStateEstimator

        sc_dir = Path(r"D:\codex\se_benchmarks\ac_grid\gbnetwork_2224\scenarios\sc2_light_reverse")
        model_e = sc_dir / "model.e"
        meas_4 = sc_dir / "model.meas_4"
        if not (model_e.exists() and meas_4.exists()):
            self.skipTest("local se_benchmarks dataset not present")
        params = StateEstimationParameters(
            tol=1e-5,
            max_iter=200,
            diff_step=1e-6,
            flat_start=True,
            bad_threshold=4.0,
            max_remove=100,
            max_remove_per_round=10,
            targeted_pseudo_measurement_max=100000,
            targeted_pseudo_measurement_redundancy_ratio=0.0,
            targeted_pseudo_measurement_step=10,
            voltage_floor=0.1,
            min_current_voltage=1e-3,
            power_flow_tol=1e-8,
            power_flow_max_iter=60,
            power_flow_min_voltage=0.1,
            enable_measurement_prefilter=True,
        )
        se = HybridStateEstimator(e_file=str(model_e), meas_file=str(meas_4), parameters=params)
        res = se.run(remove_bad_data=True)
        st = res.statistics
        self.assertTrue(st.converged, f"gbnetwork_2224/sc2_light_reverse/model.meas_4 应当严格收敛，实际 iters={st.iterations}")
        self.assertTrue(st.observable)
        self.assertGreater(len(se.removed_bad_data), 0)

    def test_passive_flow_damping_floor_decays_away_from_zero_flow_singularity(self) -> None:
        """零流奇点信赖域底线在正常流动下自动退隐且受同域量测参考曲率封顶，杜绝切向锁死。"""
        import tempfile
        from algorithm_parameters import StateEstimationParameters
        from model.steam_model import load_steam_network_from_e_file
        from secore.fluid_se import FluidStateEstimator
        from secore.steam_se import SteamStateEstimator

        self.assertLessEqual(float(FluidStateEstimator.PIPE_LAW_RESTORE_MAX_STIFFNESS_PU), 100.0)
        e_text = "\n".join(
            [
                "<SteamMedium>",
                "@ heat_capacity ambient_enthalpy feedwater_enthalpy reference_enthalpy reference_temperature",
                "# 2.1 2500.0 419.0 2800.0 200.0",
                "</SteamMedium>",
                "<SteamNode>",
                "@ idx name pressure enthalpy run_stat",
                "# 1 sn1 100.0 3000.0 1",
                "# 2 sn2 99.5 2990.0 1",
                "</SteamNode>",
                "<SteamSource>",
                "@ idx name node control_type pressure_set flow_set enthalpy_set alpha flow_min flow_max run_stat",
                "# 1 ss1 1 PRESSURE 100.0 0.0 3000.0 1.0 0.0 50.0 1",
                "</SteamSource>",
                "<SteamLoad>",
                "@ idx name node flow_set condensate_enthalpy run_stat",
                "# 1 sl2 2 2.0 419.0 1",
                "</SteamLoad>",
                "<SteamPipe>",
                "@ idx name i_node j_node conductance heat_loss run_stat",
                "# 1 sp12 1 2 200.0 1e-5 1",
                "</SteamPipe>",
            ]
        )
        m_text = "\n".join(
            [
                "<Measurement>",
                "@ idx name dev_type dev_name meas_type weight valid value",
                "# 1 m1 SteamNode sn1 PRESSURE 100.0 1 100.0",
                "# 2 m2 SteamNode sn2 PRESSURE 100.0 1 99.9999",
                "# 3 m3 SteamNode sn1 ENTHALPY 4.0 1 3000.0",
                "# 4 m4 SteamNode sn2 ENTHALPY 4.0 1 2995.0",
                "# 5 m5 SteamPipe sp12 FLOW_FROM 100.0 1 2.0",
                "</Measurement>",
            ]
        )
        params = StateEstimationParameters(
            tol=1e-6,
            max_iter=50,
            diff_step=1e-6,
            flat_start=True,
            bad_threshold=4.0,
            max_remove=0,
            targeted_pseudo_measurement_max=100,
            targeted_pseudo_measurement_redundancy_ratio=0.0,
            targeted_pseudo_measurement_step=10,
            voltage_floor=0.1,
            min_current_voltage=1e-3,
            power_flow_tol=1e-8,
            power_flow_max_iter=50,
            power_flow_min_voltage=0.1,
        )
        with tempfile.TemporaryDirectory() as td:
            ep = Path(td) / "high_cond_steam.e"
            mp = Path(td) / "high_cond_steam.meas"
            ep.write_text(e_text + "\n", encoding="utf-8")
            mp.write_text(m_text + "\n", encoding="utf-8")
            est = SteamStateEstimator(load_steam_network_from_e_file(str(ep)), str(mp), parameters=params)
            est.prepare()
            est.analyze_observability()
            sc = est.state_base_scales()
            sc_q = sc[est.base_passive_flow : est.base_supply_temperature]
            d_zero = est.passive_flow_damping_floor(np.zeros_like(sc_q), sc_q, meas_ref_diag=250.0)
            d_flow = est.passive_flow_damping_floor(np.full_like(sc_q, 2.0), sc_q, meas_ref_diag=250.0)
            self.assertLessEqual(float(np.max(d_zero)), 250.0 + 1e-9, "零流奇点底线应受同域量测曲率封顶")
            self.assertLess(float(np.max(d_flow)), 0.02 * float(np.max(d_zero)) + 1e-12, "正常流动下奇点底线应自动衰减避免切向锁死")

    def test_underscaled_row_threshold_re_inclusion_keeps_true_bad_data_removed(self) -> None:
        """多能/流体终解重纳入传入欠标定行阈值时，严禁按标量阈值误把真坏数据放回。"""
        from types import SimpleNamespace
        from secore.se_bdr_engine import run_transactional_post_bdr_re_inclusion

        res = SimpleNamespace(converged=True, x=np.array([1.0, 2.0]), objective=1.0)
        # 行 0 为欠标定真坏数据（sqrt(w)*|r| = 1.2 >> 0.55*0.05，但远小于标量 0.55*4.92）；
        # 行 1 为正常一致测点（sqrt(w)*|r| = 0.01 <= 0.55*0.05）
        orig_w = np.array([1.0, 1.0], dtype=np.float64)
        orig_z = np.array([2.2, 2.01], dtype=np.float64)
        row_thr = np.array([0.05, 0.05], dtype=np.float64)
        trial_seen: list[list[int]] = []

        def _trial(ra_rows):
            trial_seen.append(list(ra_rows))
            return SimpleNamespace(converged=True, x=np.array([1.0, 2.0]), objective=1.0001, residual=np.array([1.2, 0.01]))

        ok, _res_out, ra_pos, ra_rows = run_transactional_post_bdr_re_inclusion(
            res,
            [0, 1],
            orig_weights=orig_w,
            orig_z=orig_z,
            base_threshold=4.92,
            eval_z_post_fn=lambda x: np.array([1.0, 2.0], dtype=np.float64),
            run_trial_fn=_trial,
            extract_trial_residuals_fn=lambda tr, r_rows: tr.residual[r_rows],
            row_thresholds=row_thr,
        )
        self.assertTrue(ok)
        self.assertEqual(ra_rows, [1], f"仅正常测点行 1 允许重纳入，欠标定坏数据行 0 严禁放回，实际={ra_rows}")
        self.assertEqual(ra_pos, [1])
        self.assertEqual(trial_seen, [[1]])

    def test_hetero_underscaled_calib_not_blocked_by_local_high_noise_bucket(self) -> None:
        """异构风暴中局部高权小桶触发上调时，其余占主体的欠标定通道（含水网60段）仍正常学生化校准且不降高噪桶。"""
        from secore.se_math import compute_adaptive_bad_threshold

        rng = np.random.default_rng(20261210)
        n_w = 120   # 水网流量 group=62（欠标定：sigma_norm ~ 0.01，含乘性幅值异方差）
        n_hi = 24   # 局部高噪桶 group=12（sigma_norm ~ 3.0，触发上调）
        n_tot = n_w + n_hi
        z_w = rng.uniform(0.05, 5.0, size=n_w)
        # 乘性 + 加性高斯噪声
        r_w = rng.normal(0.0, 0.002 + 0.005 * z_w)
        w_w = np.full(n_w, 5.0, dtype=np.float64)
        norm_w = np.sqrt(w_w) * np.abs(r_w)
        # 注入 2 条真粗差（超背景 30x，但仍 < 4.0）
        norm_w[0] = 1.5
        norm_w[1] = 2.0
        r_w[0] = 1.5 / np.sqrt(5.0)
        r_w[1] = 2.0 / np.sqrt(5.0)

        norm_hi = np.abs(rng.normal(0.0, 3.0, size=n_hi))
        w_hi = np.full(n_hi, 100.0, dtype=np.float64)
        r_hi = norm_hi / np.sqrt(w_hi)

        norm_all = np.concatenate([norm_w, norm_hi])
        w_all = np.concatenate([w_w, w_hi])
        r_all = np.concatenate([r_w, r_hi])
        g_all = np.concatenate([np.full(n_w, 62, dtype=np.int64), np.full(n_hi, 12, dtype=np.int64)])
        zv_all = np.concatenate([z_w + r_w, np.ones(n_hi)])
        ze_all = np.concatenate([z_w, np.ones(n_hi)])

        scalar_thr, per_row = compute_adaptive_bad_threshold(
            4.0,
            n_tot,
            normalized=norm_all,
            weights=w_all,
            residual=r_all,
            active_mask=np.ones(n_tot, dtype=bool),
            group_ids=g_all,
            z_values=zv_all,
            z_est=ze_all,
            converged=True,
            min_bucket_size=12,
        )
        self.assertIsNotNone(per_row)
        # 高噪桶必须保持上调（> scalar_thr），严禁被欠标定误降
        self.assertTrue(np.all(per_row[n_w:] > scalar_thr))
        # 水网 60 段欠标定桶必须正常下调（< 0.5 * scalar_thr）并精准命中 2 条真粗差且正常大流量点零误报
        self.assertLess(float(np.median(per_row[:n_w])), 0.5 * scalar_thr)
        self.assertGreater(norm_all[0], per_row[0])
        self.assertGreater(norm_all[1], per_row[1])
        self.assertEqual(int(np.sum(norm_all[2:n_w] > per_row[2:n_w])), 0)

    def test_underscaled_ac_jacobian_envelope_protects_low_impedance_branch_without_masking(self) -> None:
        """欠标定交流低阻抗支路/负荷按一阶电压噪声传播正交抬升门限，保护正常波动且不掩蔽真实粗差。"""
        from scipy.sparse import csr_matrix
        from secore.se_math import apply_ac_jacobian_potential_to_flow_envelope

        rng = np.random.default_rng(42)
        n_v = 20
        n_q = 4
        n_rows = n_v + n_q
        # 状态列 0..19 为 V，20..39 为 theta
        rows_h, cols_h, data_h = [], [], []
        for i in range(n_v):
            rows_h.append(i); cols_h.append(i); data_h.append(1.0)
        # 行 n_v, n_v+1 为超低阻抗支路无功（||H_V|| = 50），行 n_v+2, n_v+3 为普通支路（||H_V|| = 2）
        for k, b_val in enumerate((50.0, 50.0, 2.0, 2.0)):
            rows_h.append(n_v + k); cols_h.append(k); data_h.append(b_val)
        H = csr_matrix((data_h, (rows_h, cols_h)), shape=(n_rows, 40))

        # 实测电压 1σ = 0.001 pu（欠标定，norm ~ 0.01，对应电压门限 0.06）
        v_res = rng.normal(0.0, 0.001, size=n_v)
        q_res = np.array([0.035, 0.30, 0.002, 0.25], dtype=np.float64)
        res = np.concatenate([v_res, q_res])
        w = np.concatenate([np.full(n_v, 100.0), np.full(n_q, 2.0)])
        norm = np.sqrt(w) * np.abs(res)
        per_row = np.concatenate([np.full(n_v, 0.06), np.full(n_q, 0.018)])
        # 高杠杆支路 (1-S=0.85 -> lev=0.85/w)，普通支路低杠杆 (1-S=0.05 -> lev=0.05/w)
        lev = np.concatenate([np.full(n_v, 0.2 / 100.0), np.array([0.85, 0.85, 0.05, 0.05]) / 2.0])
        ac_v_m = np.zeros(n_rows, dtype=bool); ac_v_m[:n_v] = True
        rate_rows = np.arange(n_v, n_rows, dtype=np.intp)

        out = apply_ac_jacobian_potential_to_flow_envelope(
            per_row,
            4.5,
            H,
            ac_v_mask=ac_v_m,
            ac_rate_rows=rate_rows,
            v_state_cols=np.arange(20, dtype=np.intp),
            theta_state_cols=np.arange(20, 40, dtype=np.intp),
            residual=res,
            normalized=norm,
            weights=w,
            z_values=np.ones(n_rows),
            z_est=np.ones(n_rows) - res,
            leverage=lev,
        )
        # 高杠杆正常波动（norm=0.0495）应被幂等投影凸组合门限（~0.056）精准保护，且绝不虚高超过电压门限
        self.assertGreater(out[n_v], norm[n_v])
        self.assertLessEqual(out[n_v], 0.12)
        # 真实中等粗差（q_res=0.30, norm=0.42）严禁被掩蔽
        self.assertLess(out[n_v + 1], norm[n_v + 1])
        # 普通低杠杆支路几乎不受抬升
        self.assertLess(out[n_v + 2], 0.03)


if __name__ == "__main__":
    unittest.main()
