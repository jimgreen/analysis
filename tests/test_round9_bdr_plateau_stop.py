"""第九轮：BDR 中间轮次残差空间平台早停判据的语义测试。"""

from __future__ import annotations

import numpy as np

from secore import se_math


def _field(n=400, outlier_u=40.0, seed=0, shift=0.0):
    rng = np.random.default_rng(seed)
    w = np.full(n, 4.0)
    r = np.abs(rng.normal(0.0, 0.5, n)) / 2.0 + shift
    r[:5] = outlier_u / 2.0  # 5 个强离群：sqrt(w)*|r| = outlier_u
    return r, w


def _call(it, obj, r, w, state, **kw):
    # 关闭原有步长/信噪比判据的干扰：rel_max_dx 置大使其不可能触发
    return se_math.check_inexact_bdr_newton_stop(
        it, 1.0, 1.0, 0.0, obj, r, w, base_threshold=3.0, min_iter=99, plateau_state=state, **kw
    )


def test_plateau_fires_when_objective_flat_and_outliers_stable():
    r, w = _field()
    st: dict = {"domain": "ac"}
    fired = [_call(it, 1.0e6 * (1.0 - 1e-5 * it), r, w, st) for it in range(1, 8)]
    assert fired[:3] == [False, False, False]  # 迭代 < 4 不触发
    assert any(fired[3:])


def test_plateau_not_fired_without_strong_outlier():
    r, w = _field(outlier_u=4.0)  # 最大 sqrt(w)|r| = 4 < 2*3
    st: dict = {"domain": "ac"}
    assert not any(_call(it, 1.0e3, r, w, st) for it in range(1, 10))


def test_plateau_not_fired_while_objective_still_dropping():
    r, w = _field()
    st: dict = {"domain": "ac"}
    assert not any(_call(it, 1.0e6 * (0.9 ** it), r, w, st) for it in range(1, 10))


def test_plateau_not_fired_when_top_candidates_change():
    st: dict = {"domain": "ac"}
    out = []
    for it in range(1, 10):
        r, w = _field(seed=it)
        r[:5] = 0.0
        r[5 * it % 300 : 5 * it % 300 + 20] = 20.0  # 每次迭代前 20 候选集合不同
        out.append(_call(it, 1.0e6, r, w, st))
    assert not any(out)


def test_plateau_repeated_calls_in_same_iteration_are_deduplicated():
    r, w = _field()
    st: dict = {"domain": "ac"}
    for it in range(1, 6):
        _call(it, 1.0e6, r, w, st)
        _call(it, 1.0e6, r, w, st)  # 同一迭代第二个调用点
    assert len(st["hist"]) == 3 and [h[0] for h in st["hist"]] == [3, 4, 5]


def test_plateau_respects_env_switch_and_absent_state(monkeypatch):
    r, w = _field()
    st: dict = {"domain": "ac"}
    monkeypatch.setenv("SE_BDR_PLATEAU_STOP", "0")
    assert not any(_call(it, 1.0e6, r, w, st) for it in range(1, 8))
    monkeypatch.delenv("SE_BDR_PLATEAU_STOP")
    # 未传 plateau_state 时与原判据完全一致（此处原判据因 min_iter=99 不触发）
    assert not any(
        se_math.check_inexact_bdr_newton_stop(it, 1.0, 1.0, 0.0, 1.0e6, r, w, base_threshold=3.0, min_iter=99)
        for it in range(1, 8)
    )


def test_plateau_default_domains_and_global_switch(monkeypatch):
    """默认（auto）仅 AC / 多能流启用；SE_BDR_PLATEAU_STOP=1 全域启用；=0 全部关闭。"""
    r, w = _field()

    def fires(domain):
        st = {"domain": domain}
        return any(_call(it, 1.0e6, r, w, st) for it in range(1, 8))

    monkeypatch.delenv("SE_BDR_PLATEAU_STOP", raising=False)
    assert fires("ac") and fires("multi_energy")
    assert not fires("dc") and not fires("fluid") and not fires("hybrid_electric") and not fires(None)
    monkeypatch.setenv("SE_BDR_PLATEAU_STOP", "1")
    assert fires("dc") and fires("fluid") and fires("hybrid_electric")
    monkeypatch.setenv("SE_BDR_PLATEAU_STOP", "0")
    assert not fires("ac") and not fires("multi_energy")
