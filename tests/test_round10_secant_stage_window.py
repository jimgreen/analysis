"""第十轮：割线凸化中间同伦阶梯最小迭代数（交流缺省 18 步）的语义测试。"""

from __future__ import annotations

import numpy as np

from secore import ac_se, se_math


def _stall(it, *, convexified, cmin=None, min_iter=32, win=0.2, acc=1.0):
    r = np.full(50, 0.1)
    w = np.full(50, 1.0)
    return se_math.check_residual_curvature_damping_stall(
        it, 1.0, 1e-6, 0.01, acc, 0, win, r, w,
        min_iter=min_iter, already_convexified_stage=convexified, convexified_min_iter=cmin,
    )


def test_default_convexified_stage_keeps_legacy_32_step_window():
    # 缺省（未传 convexified_min_iter）严格保持原语义：第 31 步不触发、第 32 步触发
    assert not _stall(31, convexified=True)
    assert _stall(32, convexified=True)
    # 多能流调用方 min_iter=30：顶部门槛仍为 30，宽窗口阈值仍为 max(30+15, 45)=45
    assert not _stall(44, convexified=True, min_iter=30, win=0.4)
    assert _stall(45, convexified=True, min_iter=30, win=0.4)


def test_explicit_convexified_min_iter_shortens_stage_window():
    assert not _stall(17, convexified=True, cmin=18)
    assert _stall(18, convexified=True, cmin=18)
    assert _stall(33, convexified=True, cmin=18, win=0.4)  # 18+15 宽窗口
    assert not _stall(32, convexified=True, cmin=18, win=0.4)


def test_explicit_convexified_min_iter_does_not_touch_final_stage():
    # 非凸化终轮判据仍按 min_iter=32 门槛（无离群应力时恒为 False）
    assert not _stall(20, convexified=False, cmin=18)


def test_ac_secant_stage_min_iter_env(monkeypatch):
    monkeypatch.delenv("SE_AC_SECANT_STAGE_MIN_ITER", raising=False)
    assert ac_se._ac_secant_stage_min_iter() == 18
    monkeypatch.setenv("SE_AC_SECANT_STAGE_MIN_ITER", "0")
    assert ac_se._ac_secant_stage_min_iter() is None
    monkeypatch.setenv("SE_AC_SECANT_STAGE_MIN_ITER", "24")
    assert ac_se._ac_secant_stage_min_iter() == 24
    monkeypatch.setenv("SE_AC_SECANT_STAGE_MIN_ITER", "bad")
    assert ac_se._ac_secant_stage_min_iter() == 18
