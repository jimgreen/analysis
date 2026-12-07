"""Round 19 单元测试：BDR 终轮平启动重解与“未收敛不删除”实验开关。

覆盖：
1. SE_BDR_FINAL_RESTART 开关默认开启与关闭取值；
2. SE_BDR_DEFER_UNCONV 能域作用域（0 / 1 / electric / all）；
3. 未收敛不删除模式下尺度记忆只读（防止首次收敛时锁定被污染的背景尺度）；
4. 稳健收敛解上的明显粗差过滤（默认 k=3，可由 SE_BDR_DEFER_ROB_RATIO 覆盖）；
5. 稳健收敛终解的一致性直接重纳入（不重估，状态解不变，仅恢复残差很小的被删量测）。
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from secore.se_bdr_engine import run_post_bdr_re_inclusion_stage
from secore.se_math import (
    FrozenScaleMemory,
    bdr_defer_robust_gross_ratio,
    bdr_defer_unconv_enabled,
    bdr_final_restart_enabled,
    filter_robust_state_gross_candidates,
    new_bdr_scale_memory,
)


def test_final_restart_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SE_BDR_FINAL_RESTART", raising=False)
    assert bdr_final_restart_enabled() is True
    for v in ("0", "false", "off", "no"):
        monkeypatch.setenv("SE_BDR_FINAL_RESTART", v)
        assert bdr_final_restart_enabled() is False
    monkeypatch.setenv("SE_BDR_FINAL_RESTART", "1")
    assert bdr_final_restart_enabled() is True


def test_defer_unconv_domain_scope(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SE_BDR_DEFER_UNCONV", raising=False)
    assert bdr_defer_unconv_enabled() is False
    assert bdr_defer_unconv_enabled("me") is False
    for v in ("1", "electric", "on"):
        monkeypatch.setenv("SE_BDR_DEFER_UNCONV", v)
        assert bdr_defer_unconv_enabled() is True
        assert bdr_defer_unconv_enabled("me") is False
    monkeypatch.setenv("SE_BDR_DEFER_UNCONV", "all")
    assert bdr_defer_unconv_enabled() is True
    assert bdr_defer_unconv_enabled("me") is True


def test_scale_memory_frozen_only_in_defer_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SE_BDR_DEFER_UNCONV", "0")
    mem = new_bdr_scale_memory()
    assert not isinstance(mem, FrozenScaleMemory)
    mem[1] = 2.0
    assert mem[1] == 2.0

    monkeypatch.setenv("SE_BDR_DEFER_UNCONV", "1")
    mem_f = new_bdr_scale_memory()
    assert isinstance(mem_f, FrozenScaleMemory)
    mem_f[1] = 2.0
    mem_f.update({2: 3.0})
    assert mem_f.setdefault(3, 4.0) == 4.0
    assert len(mem_f) == 0 and mem_f.get(1) is None
    # 多能域在 "1" 下不受影响
    assert not isinstance(new_bdr_scale_memory("me"), FrozenScaleMemory)


def test_filter_robust_state_gross_candidates(monkeypatch: pytest.MonkeyPatch) -> None:
    items = [
        SimpleNamespace(row_pos=0, normalized_residual=10.0),  # 门限 4 -> 2.5 倍
        SimpleNamespace(row_pos=1, normalized_residual=13.0),  # 门限 4 -> 3.25 倍
        SimpleNamespace(row_pos=2, normalized_residual=30.0),  # 行门限 12 -> 2.5 倍
        SimpleNamespace(row_pos=9, normalized_residual=12.5),  # 越界行号回落基准门限 4 -> 3.1 倍
    ]
    row_thr = np.array([4.0, 4.0, 12.0], dtype=np.float64)
    monkeypatch.delenv("SE_BDR_DEFER_ROB_RATIO", raising=False)
    assert bdr_defer_robust_gross_ratio() == pytest.approx(3.0)
    kept = filter_robust_state_gross_candidates(items, row_thr, 4.0)
    assert [int(it.row_pos) for it in kept] == [1, 9]

    monkeypatch.setenv("SE_BDR_DEFER_ROB_RATIO", "1.0")
    assert len(filter_robust_state_gross_candidates(items, row_thr, 4.0)) == 4
    monkeypatch.setenv("SE_BDR_DEFER_ROB_RATIO", "bad")
    assert bdr_defer_robust_gross_ratio() == pytest.approx(3.0)


def test_robust_final_direct_re_inclusion_without_reestimate(monkeypatch: pytest.MonkeyPatch) -> None:
    """稳健收敛终解 + 未收敛不删除模式：残差很小的被删量测直接恢复，不调用重估。"""
    monkeypatch.setenv("SE_BDR_DEFER_UNCONV", "1")
    n = 5
    w_base = np.full(n, 100.0)
    z_base = np.array([1.0, 1.1, 0.9, 1.0, 1.0])
    masked_w = w_base.copy()
    masked_w[[1, 3]] = 0.0
    active = np.ones(n, dtype=bool)
    active[[1, 3]] = False
    # 终解处残差：行 1 = 0.10（sqrt(100)*0.10 = 1.0 <= 0.55*3 = 1.65，可恢复）；行 3 = 0.50（5.0，不恢复）
    r_post = np.array([0.0, 0.10, 0.0, 0.50, 0.0])
    res = SimpleNamespace(
        converged=True,
        x=np.ones(2),
        residual=np.zeros(n),
        objective=10.0,
        _robust_reweighted_converged=True,
    )
    removed = [SimpleNamespace(row_pos=1), SimpleNamespace(row_pos=3)]
    calls = []

    def _trial(*args):
        calls.append(args)
        raise AssertionError("稳健终解直接重纳入不应调用重估")

    ok, out_res, new_removed, w_out, v_out = run_post_bdr_re_inclusion_stage(
        res,
        removed,
        masked_weights=masked_w,
        masked_values=None,
        active_mask=active,
        effective_base_weights=w_base,
        z_meas_base=z_base,
        base_threshold=3.0,
        eval_residual_fn=lambda xv: r_post.copy(),
        estimate_trial_fn=_trial,
    )
    assert ok is True
    assert out_res is res
    assert calls == []
    assert [int(it.row_pos) for it in new_removed] == [3]
    assert bool(active[1]) is True and bool(active[3]) is False
    assert w_out[1] == pytest.approx(100.0) and w_out[3] == pytest.approx(0.0)
    assert res.residual[1] == pytest.approx(0.10)
    assert res.objective == pytest.approx(10.0 + 0.5 * 100.0 * 0.01)

    # 关闭未收敛不删除模式时不走直接恢复路径（沿用原事务路径，守卫开启下降权终解跳过重纳入）
    monkeypatch.setenv("SE_BDR_DEFER_UNCONV", "0")
    active2 = np.ones(n, dtype=bool)
    active2[[1, 3]] = False
    res2 = SimpleNamespace(converged=True, x=np.ones(2), residual=np.zeros(n), objective=10.0, _robust_reweighted_converged=True)
    ok2, _, rem2, _, _ = run_post_bdr_re_inclusion_stage(
        res2,
        [SimpleNamespace(row_pos=1), SimpleNamespace(row_pos=3)],
        masked_weights=masked_w.copy(),
        masked_values=None,
        active_mask=active2,
        effective_base_weights=w_base,
        z_meas_base=z_base,
        base_threshold=3.0,
        eval_residual_fn=lambda xv: r_post.copy(),
        estimate_trial_fn=_trial,
    )
    assert ok2 is False and len(rem2) == 2 and calls == []
