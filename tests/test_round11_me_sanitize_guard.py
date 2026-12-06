"""第十一轮：多能 BDR 试探温启动净化守卫的语义测试。"""

from __future__ import annotations

import math

from secore import multi_energy_se as me


def test_prefer_raw_when_sanitization_blows_up_objective():
    assert me._prefer_raw_warm_start(4.4e10, 3.8e12)
    assert me._prefer_raw_warm_start(1.0, math.inf)
    assert me._prefer_raw_warm_start(1.0, math.nan)


def test_keep_sanitized_when_objective_not_much_worse():
    assert not me._prefer_raw_warm_start(1.0, 2.0)
    assert not me._prefer_raw_warm_start(1.0, 0.5)
    # 原始点目标非有限时（真空奇点等）必须保留净化点
    assert not me._prefer_raw_warm_start(math.inf, 1.0)
    assert not me._prefer_raw_warm_start(math.nan, 1.0)


def test_guard_env_switch(monkeypatch):
    monkeypatch.delenv("SE_ME_SANITIZE_GUARD", raising=False)
    assert me._me_sanitize_guard_enabled()
    monkeypatch.setenv("SE_ME_SANITIZE_GUARD", "0")
    assert not me._me_sanitize_guard_enabled()
    monkeypatch.setenv("SE_ME_SANITIZE_GUARD", "1")
    assert me._me_sanitize_guard_enabled()
