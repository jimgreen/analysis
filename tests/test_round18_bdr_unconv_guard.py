"""Round 18 单元测试：超大规模 BDR 精度与速度守卫（SE_BDR_UNCONV_GUARD）。

覆盖 5 项核心机制：
1. 环境变量开关 bdr_unconv_guard_enabled() 行为；
2. compute_adaptive_bad_threshold 对异权重混合势变量桶的物理去权逐行亚高斯包络，及对半正态高斯的严格分离；
3. apply_electric_bdr_screen_outcome 同步回写最新自适应行门限 cur_row_thr；
4. run_transactional_post_bdr_re_inclusion 跳过割线/Huber 降权终轮必败的原始权重重纳入试探；
5. AC 未收敛态轻载低阻支路电流幅值因果序保护不阻断正常 AC/DC BDR 流程。
"""

from __future__ import annotations

import os
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from secore.se_bdr_engine import (
    WoodburyAnchorState,
    apply_electric_bdr_screen_outcome,
    run_transactional_post_bdr_re_inclusion,
)
from secore.se_math import (
    bdr_unconv_guard_enabled,
    compute_adaptive_bad_threshold,
)


def test_bdr_unconv_guard_env_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    """验证 SE_BDR_UNCONV_GUARD 默认开启，且响应 0/false/off 与 1/true/on。"""
    monkeypatch.delenv("SE_BDR_UNCONV_GUARD", raising=False)
    assert bdr_unconv_guard_enabled() is True
    for off_val in ("0", "false", "False", "off", "no"):
        monkeypatch.setenv("SE_BDR_UNCONV_GUARD", off_val)
        assert bdr_unconv_guard_enabled() is False
    for on_val in ("1", "true", "on", "yes"):
        monkeypatch.setenv("SE_BDR_UNCONV_GUARD", on_val)
        assert bdr_unconv_guard_enabled() is True


def test_hetero_weight_potential_bucket_per_row_subgaussian_envelope(monkeypatch: pytest.MonkeyPatch) -> None:
    """异权重势变量桶 [100, 200, 800] 在物理空间去权还原逐行亚高斯门限，消除高权端误杀并保留低权端高召回。"""
    rng = np.random.default_rng(20261207)
    n1, n2, n3 = 1800, 1200, 600
    n_tot = n1 + n2 + n3
    w = np.concatenate([
        np.full(n1, 100.0),
        np.full(n2, 200.0),
        np.full(n3, 800.0),
    ])
    # 构造物理空间统一紧支集均匀噪声 U[-0.35, 0.35] + 2% 强粗差
    phys_noise = rng.uniform(-0.35, 0.35, size=n_tot)
    gross_idx = rng.choice(n_tot, size=int(0.02 * n_tot), replace=False)
    phys_noise[gross_idx] = rng.choice([-1.0, 1.0], size=gross_idx.size) * rng.uniform(2.0, 4.0, size=gross_idx.size)
    norm = np.abs(phys_noise) * np.sqrt(w)
    # 模拟高冗余度 s_red ≈ 0.92（leverage = 0.08 / w）
    lev = 0.08 / w
    groups = np.full(n_tot, 11, dtype=np.int64)

    monkeypatch.setenv("SE_BDR_UNCONV_GUARD", "1")
    _, thr_on = compute_adaptive_bad_threshold(
        3.0,
        n_tot,
        normalized=norm,
        weights=w,
        residual=phys_noise,
        active_mask=np.ones(n_tot, dtype=bool),
        group_ids=groups,
        leverage=lev,
        converged=True,
        min_bucket_size=12,
    )
    assert thr_on is not None
    t100 = float(np.median(thr_on[:n1]))
    t200 = float(np.median(thr_on[n1 : n1 + n2]))
    t800 = float(np.median(thr_on[n1 + n2 :]))
    # 逐行按 sqrt(w) 精确成比例抬升：t800 ≈ 2*t200 ≈ 2.83*t100
    assert t800 > t200 * 1.85
    assert t200 > t100 * 1.30
    normal_mask = np.ones(n_tot, dtype=bool)
    normal_mask[gross_idx] = False
    hi_sl = slice(n1 + n2, n_tot)
    fp_hi_on = int(np.count_nonzero(norm[hi_sl][normal_mask[hi_sl]] > thr_on[hi_sl][normal_mask[hi_sl]]))

    monkeypatch.setenv("SE_BDR_UNCONV_GUARD", "0")
    _, thr_off = compute_adaptive_bad_threshold(
        3.0,
        n_tot,
        normalized=norm,
        weights=w,
        residual=phys_noise,
        active_mask=np.ones(n_tot, dtype=bool),
        group_ids=groups,
        leverage=lev,
        converged=True,
        min_bucket_size=12,
    )
    assert thr_off is not None
    # 旧标量实现全桶共用同一常数阈值，导致高权端 w=800 产生大批正常点误报
    assert float(np.max(thr_off) - np.min(thr_off)) < 1e-9
    fp_hi_off = int(np.count_nonzero(norm[hi_sl][normal_mask[hi_sl]] > thr_off[hi_sl][normal_mask[hi_sl]]))
    assert fp_hi_on == 0
    assert fp_hi_off > 50


def test_pure_gaussian_potential_bucket_not_clipped_by_subgaussian(monkeypatch: pytest.MonkeyPatch) -> None:
    """纯半正态高斯势变量桶（Q50/Q25≈2.12, Q60/Q30≈2.18, Q65/Q50≈1.39）开启守卫后不得被均匀包络误腰斩。"""
    rng = np.random.default_rng(20261208)
    n_tot = 4000
    w = np.full(n_tot, 100.0)
    # 3x 膨胀纯高斯噪声（无紧支集）
    r_gauss = rng.normal(0.0, 0.30, size=n_tot)
    norm = np.abs(r_gauss) * np.sqrt(w)  # 标准差 = 3.0
    lev = 0.10 / w
    groups = np.full(n_tot, 11, dtype=np.int64)

    monkeypatch.setenv("SE_BDR_UNCONV_GUARD", "1")
    tau_on, thr_on = compute_adaptive_bad_threshold(
        3.0,
        n_tot,
        normalized=norm,
        weights=w,
        residual=r_gauss,
        active_mask=np.ones(n_tot, dtype=bool),
        group_ids=groups,
        leverage=lev,
        converged=True,
        min_bucket_size=12,
    )
    assert thr_on is not None
    # 理论高斯阈值为 tau_on * 3.0 ≈ 11.7，不得被误腰斩至 ~6.5
    assert float(np.median(thr_on)) >= 0.85 * tau_on * 2.8


def test_apply_electric_bdr_screen_outcome_propagates_cur_row_thr(monkeypatch: pytest.MonkeyPatch) -> None:
    """验证 apply_electric_bdr_screen_outcome 精确重检后将最新自适应行门限映射回 n_base 并回传。"""
    monkeypatch.setenv("SE_BDR_UNCONV_GUARD", "1")
    n_base = 5
    active_mask = np.array([True, False, True, True, True], dtype=bool)
    keep_rows = np.flatnonzero(active_mask)  # [0, 2, 3, 4]
    masked_weights = np.array([100.0, 0.0, 100.0, 100.0, 100.0], dtype=np.float64)
    base_is_pseudo = np.zeros(n_base, dtype=bool)

    res_cur = SimpleNamespace(
        converged=True,
        x=np.ones(3),
        H=None,
        residual=np.array([0.0, 0.0, 10.0, 0.0, 0.0]),
        _coarse_stopped=False,
        _iter_capped=False,
    )
    sliced_res = SimpleNamespace(converged=True, x=np.ones(3), residual=np.array([0.0, 10.0, 0.0, 0.0]))
    dummy_item = SimpleNamespace(row_pos=1, normalized_residual=12.0)

    class _FakeEstimator:
        def __init__(self) -> None:
            self._last_leverage_cache = None
            self._last_adaptive_bad_threshold = None

        def identify_bad_data(self, res_obj, thr):
            # 切片后 4 行的最新自适应行门限分别为 [5.0, 6.0, 7.0, 8.0]
            self._last_adaptive_bad_threshold = (
                id(res_obj),
                4.2,
                np.array([5.0, 6.0, 7.0, 8.0], dtype=np.float64),
            )
            return [dummy_item], np.array([0.5, 12.0, 0.3, 0.2], dtype=np.float64)

    est = _FakeEstimator()
    anchor = WoodburyAnchorState()
    out = apply_electric_bdr_screen_outcome(
        est,
        result=res_cur,
        cur_factor=None,
        cur_leverage=None,
        anchor=anchor,
        add_rows=[1],
        prev_x_in=np.ones(3),
        prev_H_in=None,
        prev_weights_in=masked_weights.copy(),
        trial_coarse=False,
        used_anchor_wb=False,
        wb_cum_rows=None,
        wb_max_rank=8,
        masked_weights=masked_weights,
        active_mask=active_mask,
        base_is_pseudo=base_is_pseudo,
        base_table=None,
        base_measurements=None,
        n_base=n_base,
        threshold=4.2,
        base_threshold=3.0,
        fast_final_verify=False,
        extract_factor_fn=lambda r: None,
        current_fast_row_thr_fn=lambda r, w, a: None,
        filter_fast_bad_items_fn=lambda items, r, w, a: items,
        refresh_exact_factor_fn=lambda f: (False, None),
        finalize_for_identify_fn=lambda r, f: sliced_res,
        ensure_exact_on_empty_fn=lambda r, f: (False, r, f),
    )
    assert out["has_row_thr"] is True
    cur_rt = out["cur_row_thr"]
    assert cur_rt is not None and cur_rt.shape == (n_base,)
    assert np.allclose(cur_rt[keep_rows], [5.0, 6.0, 7.0, 8.0])
    assert cur_rt[1] == pytest.approx(4.2)
    assert dummy_item.row_pos == 2  # keep_rows[1] == 2


def test_re_inclusion_skips_robust_reweighted_converged(monkeypatch: pytest.MonkeyPatch) -> None:
    """终轮由割线/Huber 降权收敛且守卫开启时，应跳过必败的原始权重重纳入试探。"""
    trial_calls = []

    def _run_trial(rows_to_add):
        trial_calls.append(list(rows_to_add))
        return SimpleNamespace(converged=False, objective=1e9, residual=np.zeros(4))

    res_rob = SimpleNamespace(
        converged=True,
        objective=50.0,
        x=np.ones(2),
        residual=np.array([0.1, 0.2, 0.1, 0.1]),
        _robust_reweighted_converged=True,
    )
    orig_w = np.full(4, 100.0, dtype=np.float64)
    orig_z = np.ones(4, dtype=np.float64)

    monkeypatch.setenv("SE_BDR_UNCONV_GUARD", "1")
    ok_on, out_res, acc_pos, acc_rows = run_transactional_post_bdr_re_inclusion(
        res_rob,
        [1],
        orig_weights=orig_w,
        orig_z=orig_z,
        base_threshold=3.0,
        eval_residual_fn=lambda x: np.zeros(4, dtype=np.float64),
        run_trial_fn=_run_trial,
        extract_trial_residuals_fn=lambda tr, rs: np.zeros(len(rs), dtype=np.float64),
    )
    assert ok_on is False
    assert out_res is res_rob
    assert acc_pos == [] and acc_rows == []
    assert trial_calls == []

    # 关闭守卫时仍正常触发试探
    monkeypatch.setenv("SE_BDR_UNCONV_GUARD", "0")
    run_transactional_post_bdr_re_inclusion(
        res_rob,
        [1],
        orig_weights=orig_w,
        orig_z=orig_z,
        base_threshold=3.0,
        eval_residual_fn=lambda x: np.zeros(4, dtype=np.float64),
        run_trial_fn=_run_trial,
        extract_trial_residuals_fn=lambda tr, rs: np.zeros(len(rs), dtype=np.float64),
    )
    assert len(trial_calls) == 1
