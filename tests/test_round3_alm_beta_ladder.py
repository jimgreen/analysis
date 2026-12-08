"""第三轮：ALM 阻尼阶梯记忆起点搜索的等价性与提效测试。"""

from __future__ import annotations

import numpy as np
import pytest

from secore.se_math import _alm_beta_ladder_search

LADDER = (1.0e-8, 1.0e-5, 1.0e-3, 1.0e-2, 1.0e-1, 1.0)


def _make_trial(norms, calls, fail_idx=()):
    """构造按档位返回指定无穷范数步长的试算函数，并记录调用档位。"""

    def trial(beta):
        idx = LADDER.index(beta)
        calls.append(idx)
        if idx in fail_idx:
            raise RuntimeError("分解失败")
        return np.array([norms[idx], -0.5 * norms[idx]], dtype=np.float64)

    return trial


def _reference_scan(norms, tr, fail_idx=()):
    """原实现语义：升序逐档，取首个落入信赖域的档；否则取严格最小范数档。"""
    best_idx, best_norm = None, np.inf
    for idx, n in enumerate(norms):
        if idx in fail_idx:
            continue
        if n <= tr:
            return idx, None
        if n < best_norm:
            best_norm, best_idx = n, idx
    return None, best_idx


@pytest.mark.parametrize("start", range(len(LADDER)))
@pytest.mark.parametrize("tr", [0.0, 0.05, 0.5, 3.0, 50.0, 1.0e9])
def test_ladder_search_matches_ascending_scan(start, tr):
    norms = [100.0, 40.0, 8.0, 2.0, 0.3, 0.01]  # 步长范数随阻尼单调减小
    calls = []
    mem = {"aat": start}
    ok, best, best_n = _alm_beta_ladder_search(LADDER, _make_trial(norms, calls), tr, mem, "aat")
    ref_ok, ref_best = _reference_scan(norms, tr)
    if ref_ok is not None:
        assert ok is not None and best is None
        assert float(np.max(np.abs(ok))) == norms[ref_ok]
        assert mem["aat"] == ref_ok
    else:
        assert ok is None and best is not None
        # 全部超界时最小范数档必为最高阻尼档；从任意起点向上搜索都会试到该档
        assert best_n == norms[ref_best]
    assert len(set(calls)) == len(calls)  # 同一档位不重复分解


def test_ladder_memory_reduces_factorizations():
    norms = [100.0, 40.0, 8.0, 2.0, 0.3, 0.01]
    mem = {}
    calls_first, calls_second = [], []
    _alm_beta_ladder_search(LADDER, _make_trial(norms, calls_first), 0.5, mem, "aat")
    _alm_beta_ladder_search(LADDER, _make_trial(norms, calls_second), 0.5, mem, "aat")
    assert calls_first == [0, 1, 2, 3, 4]
    # 第二次从记忆档位 4 起步，仅向下多验一档
    assert calls_second == [4, 3]
    assert mem["aat"] == 4


def test_ladder_all_exceed_and_failures():
    norms = [100.0, 40.0, 8.0, 2.0, 0.3, 0.2]
    calls = []
    mem = {"ne": 2}
    ok, best, best_n = _alm_beta_ladder_search(LADDER, _make_trial(norms, calls, fail_idx=(5,)), 0.1, mem, "ne")
    assert ok is None
    assert best_n == pytest.approx(0.3)
    assert mem["ne"] == 4
    # 全部失败时返回空结果
    calls2 = []
    ok2, best2, n2 = _alm_beta_ladder_search(LADDER, _make_trial(norms, calls2, fail_idx=tuple(range(6))), 0.1, {}, "x")
    assert ok2 is None and best2 is None and n2 == np.inf
    assert calls2 == list(range(6))


def test_ladder_memory_is_per_path():
    norms = [100.0, 40.0, 8.0, 2.0, 0.3, 0.01]
    mem = {"sub": 5}
    calls = []
    ok, _, _ = _alm_beta_ladder_search(LADDER, _make_trial(norms, calls), 50.0, mem, "aat")
    assert ok is not None and calls == [0, 1]  # "aat" 路径无记忆，从首档起步：档 0 超界，档 1 满足
    assert mem == {"sub": 5, "aat": 1}
