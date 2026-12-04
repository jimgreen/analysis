# -*- coding: utf-8 -*-
"""第 32 轮 756 例（<=30,000 节点）大规模双工况综合验证专项回归测试。

覆盖内容：
1. ``compute_adaptive_bad_threshold``：
   - 正定有名值势场下界拓展至 ``>= 5.0``（覆盖 5~15 bar 中压蒸汽/燃气压力，同时距标幺电压 ~1.0 保持 5 倍安全隔离带）；
   - 同量级势场保持抗未收敛留一估计 ``ze_arr`` 偏低塌陷的窄带稳健防护，对掉零/反号/大幅倍增粗差严格保持零掩蔽，并在纯小高斯噪声下严格零膨胀退化；
2. ``HybridStateEstimator._estimate_multi_energy_with_bad_data_removal_impl`` 与
   ``FluidStateEstimator._estimate_with_bad_data_removal_impl``：
   - 终解后验一致性重纳入检验（Posterior Consistency Re-admission）架构与事务性回滚契约，
     确保暂态误删的健康量测在全局收敛解处一致时被事务性恢复、非一致真粗差不被误恢复；
3. ``HybridStateEstimator._estimate_multi_energy``：
   - 热启动渐近超慢线性爬行移交判据，消除有兜底链路时的 200 步无效空转。
"""
from __future__ import annotations

import inspect
import numpy as np

from secore.fluid_se import FluidStateEstimator
from secore.hybrid_se import HybridStateEstimator
from secore.se_math import compute_adaptive_bad_threshold


def test_adaptive_threshold_mid_pressure_steam_floor_and_pu_voltage_isolation() -> None:
    """中压蒸汽/燃气势场（med ~ 10 bar >= 5.0）叠加 12% 比例偏差时应启用相对新息包络校准；
    标幺电压通道（med ~ 1.0 < 5.0）必须保持严格隔离，不被误判为正定有名值势场。"""
    rng = np.random.default_rng(32001)
    n_p = 180
    n_v = 180
    n = n_p + n_v

    # 蒸汽压力 ~ 8..12 bar（此前因 med < 15.0 未启用势场校准）
    p_true = rng.uniform(8.5, 11.8, size=n_p)
    p_vals = p_true * (1.0 + rng.uniform(-0.12, 0.12, size=n_p))
    # 注入 2 条压力真粗差：1 条掉零，1 条 2.6 倍虚高
    idx_p_drop = 5
    idx_p_spike = 15
    p_vals[idx_p_drop] = 0.0
    p_vals[idx_p_spike] = p_true[idx_p_spike] * 2.6

    # 标幺电压 ~ 0.98..1.02 pu，带纯小高斯噪声
    v_true = rng.uniform(0.98, 1.02, size=n_v)
    v_vals = v_true + rng.normal(0.0, 0.004, size=n_v)
    idx_v_bad = n_p + 10
    v_vals[10] = 0.65

    z_est = np.concatenate([p_true, v_true])
    z_vals = np.concatenate([p_vals, v_vals])
    residual = z_vals - z_est
    weights = np.concatenate([np.full(n_p, 100.0), np.full(n_v, 10000.0)])
    normalized = np.sqrt(weights) * np.abs(residual)
    group_ids = np.concatenate([np.full(n_p, 51, dtype=np.int64), np.full(n_v, 11, dtype=np.int64)])
    active = np.ones(n, dtype=bool)
    prot = np.zeros(n, dtype=bool)

    eff_thr, per_row_thr = compute_adaptive_bad_threshold(
        3.0,
        n,
        normalized=normalized,
        weights=weights,
        residual=residual,
        active_mask=active,
        protected_mask=prot,
        group_ids=group_ids,
        z_values=z_vals,
        z_est=z_est,
        min_bucket_size=8,
    )
    assert per_row_thr is not None

    # 中压蒸汽正常测点（±12%）获得势场保护，零误删
    norm_p_mask = np.zeros(n, dtype=bool)
    norm_p_mask[:n_p] = True
    norm_p_mask[idx_p_drop] = False
    norm_p_mask[idx_p_spike] = False
    assert float(np.median(per_row_thr[norm_p_mask])) > 2.5 * float(eff_thr)
    assert int(np.count_nonzero(normalized[norm_p_mask] > per_row_thr[norm_p_mask])) == 0

    # 压力掉零与 2.6x 虚高真粗差保持零掩蔽检出
    assert float(normalized[idx_p_drop]) > float(per_row_thr[idx_p_drop])
    assert float(normalized[idx_p_spike]) > float(per_row_thr[idx_p_spike])

    # 标幺电压通道保持小噪声退化，且电压跌落粗差被清晰检出
    assert float(np.median(per_row_thr[n_p:])) <= float(eff_thr) * 1.05
    assert float(normalized[idx_v_bad]) > float(per_row_thr[idx_v_bad])


def test_adaptive_threshold_mid_pressure_resists_unconverged_ze_collapse_and_zero_masking() -> None:
    """未收敛轮次中留一预测 ze_arr 可能短暂偏低（如 0.35 * med_pot），此时处于窄带
    [0.70, 1.30] * med_pot 内的健康有名值势场测点必须依托 zv_arr 保持稳健防护，不被 ze 塌陷误杀；
    同时对掉零/反号/大幅倍增粗差保持零掩蔽，并在低噪声场景下严格零膨胀退化。"""
    rng = np.random.default_rng(32002)
    n = 220
    z_true = rng.uniform(8.8, 11.2, size=n)  # 中压 ~ 10 bar
    z_vals = z_true * (1.0 + rng.uniform(-0.12, 0.12, size=n))
    # 模拟未收敛轮次局部节点 ze_arr 暂时偏低（~ 0.35 * med），但不应触发窄带内健康测点断崖误删
    z_est = z_true.copy()
    idx_unconv = np.arange(20, 45)
    z_est[idx_unconv] = z_true[idx_unconv] * 0.35

    # 注入 3 条真粗差：1 条 2.2x 虚高，1 条掉零，1 条反号
    idx_spike = 3
    idx_zero = 8
    idx_neg = 12
    z_vals[idx_spike] = z_true[idx_spike] * 2.2
    z_vals[idx_zero] = 0.2
    z_vals[idx_neg] = -5.0

    residual = z_vals - z_true
    weights = np.full(n, 100.0, dtype=np.float64)
    normalized = np.sqrt(weights) * np.abs(residual)
    group_ids = np.full(n, 51, dtype=np.int64)
    active = np.ones(n, dtype=bool)
    prot = np.zeros(n, dtype=bool)

    eff_thr, per_row_thr = compute_adaptive_bad_threshold(
        3.0,
        n,
        normalized=normalized,
        weights=weights,
        residual=residual,
        active_mask=active,
        protected_mask=prot,
        group_ids=group_ids,
        z_values=z_vals,
        z_est=z_est,
        min_bucket_size=8,
    )
    assert per_row_thr is not None

    # 即使 ze_arr 暂时塌陷至 0.35 * med，窄带内正常测点仍维持势场防护（不跌回裸阈值 eff_thr）
    assert float(np.min(per_row_thr[idx_unconv])) > 2.5 * float(eff_thr)
    assert int(np.count_nonzero(normalized[idx_unconv] > per_row_thr[idx_unconv])) == 0

    # 3 类真粗差（2.2x 虚高、掉零、反号）均严格保持零掩蔽检出
    for bad_i in (idx_spike, idx_zero, idx_neg):
        assert float(normalized[bad_i]) > float(per_row_thr[bad_i])

    # 纯小高斯噪声退化验证
    r_lo = rng.normal(0.0, 0.01, size=n)
    z_vals_lo = z_true + r_lo
    norm_lo = np.sqrt(weights) * np.abs(r_lo)
    eff_lo, thr_lo = compute_adaptive_bad_threshold(
        3.0,
        n,
        normalized=norm_lo,
        weights=weights,
        residual=r_lo,
        active_mask=active,
        protected_mask=prot,
        group_ids=group_ids,
        z_values=z_vals_lo,
        z_est=z_true,
        min_bucket_size=8,
    )
    if thr_lo is not None:
        assert float(np.max(thr_lo)) <= float(eff_lo) * 1.01


def test_round32_posterior_readmission_and_me_creep_handoff_contracts() -> None:
    """验证第 32 轮求解器核心架构契约：
    1) 多能与单域流体 BDR 终末阶段均通过统一引擎 se_bdr_engine.run_transactional_post_bdr_re_inclusion
       实现事务性终解后验一致性重纳入检验（且使用 sqrt、含 0.55/0.85 门控与失败回滚）；
    2) 多能估计器热启动渐近超慢线性爬行移交判据存在且受限在有兜底链路下生效。"""
    from secore.se_bdr_engine import run_transactional_post_bdr_re_inclusion

    ra_engine_src = inspect.getsource(run_transactional_post_bdr_re_inclusion)
    assert "ratio: float = 0.55" in ra_engine_src
    assert "max_u_ratio: float = 0.85" in ra_engine_src
    assert "rollback_fn(snap)" in ra_engine_src

    me_bdr_src = inspect.getsource(HybridStateEstimator._estimate_multi_energy_with_bad_data_removal_impl)
    assert "removed_global_rows" in me_bdr_src
    assert "run_transactional_post_bdr_re_inclusion(" in me_bdr_src
    assert "eval_z_post_fn=self._evaluate_multi_energy" in me_bdr_src
    assert "rollback_fn=_rollback_me_ra" in me_bdr_src

    fl_bdr_src = inspect.getsource(FluidStateEstimator._estimate_with_bad_data_removal_impl)
    assert "run_transactional_post_bdr_re_inclusion(" in fl_bdr_src
    assert "eval_z_post_fn=self.evaluate" in fl_bdr_src
    assert "rollback_fn=" in fl_bdr_src

    me_est_src = inspect.getsource(HybridStateEstimator._estimate_multi_energy)
    assert "win24_drop <= 5.0e-2" in me_est_src
    assert "me_curv_stall_exited = True" in me_est_src
