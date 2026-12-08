"""第六轮：伪电压锚点缺参、后验重纳入 masked_values 为空及无阻尼预判自修正的回归测试。"""

from __future__ import annotations

import os
import subprocess
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from secore import se_bdr_engine, se_math
from secore.ac_se import ACStateEstimator

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_se_reliability_upgrades import SE_PARAMS, _write_meas_file  # noqa: E402

_TWO_ISLAND_E = """<Model>
@ p_base u_unit p_unit i_unit
# 100.0 kV MW kA
</Model>

<ACNode>
@ idx name vbase voltage angle isl run_stat
# 1 n1 220.0 220.0 0.0 1 1
# 2 n2 220.0 220.0 0.0 1 1
# 3 n3 220.0 220.0 0.0 2 1
# 4 n4 220.0 220.0 0.0 2 1
</ACNode>

<ACBranch>
@ idx name i_node j_node r x b run_stat i_max
# 1 br1 1 2 0.01 0.06 0.0 1 5.0
# 2 br2 3 4 0.01 0.06 0.0 1 5.0
</ACBranch>

<ACGenerator>
@ idx name node control_type p_set q_set v_set alpha p_min p_max q_min q_max run_stat
# 1 g1 1 SLACK 20.0 5.0 220.0 1.0 -100.0 100.0 -50.0 50.0 1
# 2 g2 3 SLACK 20.0 5.0 220.0 1.0 -100.0 100.0 -50.0 50.0 1
</ACGenerator>

<ACLoad>
@ idx name node pbase pv0 pv1 pv2 qbase qv0 qv1 qv2 run_stat
# 1 ld1 2 15.0 1.0 0.0 0.0 5.0 1.0 0.0 0.0 1
# 2 ld2 4 15.0 1.0 0.0 0.0 5.0 1.0 0.0 0.0 1
</ACLoad>
"""


def test_ac_pure_power_island_anchor_runs_without_suppressed_exception(tmp_path: Path, monkeypatch):
    """副岛仅含纯功率量测时，伪电压锚点补充逻辑须完整执行，不得再因缺参 TypeError 被静默降级跳过。"""
    import secore.ac_se as ac_mod

    captured = []
    orig_warn = ac_mod.warn_suppressed_exception

    def _spy(context, exc):
        captured.append((str(context), type(exc).__name__))
        orig_warn(context, exc)

    monkeypatch.setattr(ac_mod, "warn_suppressed_exception", _spy)

    e_path = tmp_path / "ac_two_island.E"
    m_path = tmp_path / "ac_two_island.meas"
    e_path.write_text(_TWO_ISLAND_E, encoding="utf-8")
    _write_meas_file(
        m_path,
        [
            ("ACNode", "n1", "V", 1e4, 220.0),
            ("ACBranch", "br1", "P_FROM", 1e3, 15.0),
            ("ACBranch", "br1", "Q_FROM", 1e3, 5.0),
            ("ACBranch", "br2", "P_FROM", 1e3, 15.0),
            ("ACBranch", "br2", "Q_FROM", 1e3, 5.0),
            ("ACBranch", "br2", "P_TO", 1e3, -15.0),
            ("ACBranch", "br2", "Q_TO", 1e3, -5.0),
        ],
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        est = ACStateEstimator(e_path, m_path, parameters=SE_PARAMS, auto_prepare=True)
        res = est.estimate(verbose=False)
    assert res.converged
    assert not [c for c in captured if "伪电压锚点" in c[0]], captured


def test_post_bdr_re_inclusion_accepts_none_masked_values():
    """调用方 masked_values 惰性为 None 时，后验重纳入须以原始量测值为基底完成试算并回填。"""
    n = 6
    z = np.linspace(1.0, 2.0, n)
    w = np.full(n, 4.0)
    masked_w = w.copy()
    masked_w[2] = 0.0
    active = np.ones(n, dtype=bool)
    active[2] = False
    x_conv = np.zeros(3)
    result = SimpleNamespace(converged=True, x=x_conv, objective=0.1)
    removed = [SimpleNamespace(row_pos=2)]
    seen = {}

    def _trial(x_seed, w_t, v_t):
        seen["v"] = np.asarray(v_t).copy()
        seen["w"] = np.asarray(w_t).copy()
        return SimpleNamespace(converged=True, x=x_seed.copy(), objective=0.1, residual=np.zeros(n))

    ok, res_out, removed_out, w_out, v_out = se_bdr_engine.run_post_bdr_re_inclusion_stage(
        result,
        removed,
        masked_weights=masked_w,
        masked_values=None,
        active_mask=active,
        effective_base_weights=w,
        z_meas_base=z,
        base_threshold=3.0,
        eval_residual_fn=lambda xv: np.zeros(n),
        estimate_trial_fn=_trial,
    )
    assert ok is True
    assert removed_out == []
    assert bool(active[2]) is True
    assert np.array_equal(seen["v"], z)
    assert float(seen["w"][2]) == pytest.approx(4.0)
    assert np.array_equal(v_out, z) and float(w_out[2]) == pytest.approx(4.0)


def test_undamped_failure_prediction_limit_default_and_env_configurable():
    """无阻尼失败预判上限默认 4，可经 SE_UNDAMPED_FAIL_PREDICT_LIMIT 调整（0 为关闭），非法值回退默认。"""
    code = "from secore import se_math; print(se_math.CholmodAAtNormalEquationSolver._UNDAMPED_FAIL_PREDICT_LIMIT)"
    root = str(Path(__file__).resolve().parents[1])

    def _limit(env_val):
        env = dict(os.environ)
        env.pop("SE_UNDAMPED_FAIL_PREDICT_LIMIT", None)
        if env_val is not None:
            env["SE_UNDAMPED_FAIL_PREDICT_LIMIT"] = env_val
        out = subprocess.run([sys.executable, "-c", code], cwd=root, env=env, capture_output=True, text=True, check=True)
        return int(out.stdout.strip().splitlines()[-1])

    assert _limit(None) == 4
    assert _limit("0") == 0
    assert _limit("2") == 2
    assert _limit("-3") == 4
    assert _limit("abc") == 4
    assert se_math._env_nonneg_int("SE__NOT_SET__", 7) == 7


def _solver_with_limit(monkeypatch, limit: int = 4):
    monkeypatch.setattr(se_math.CholmodAAtNormalEquationSolver, "_UNDAMPED_FAIL_PREDICT_LIMIT", limit)
    return se_math.CholmodAAtNormalEquationSolver()


def test_undamped_prediction_self_corrects_after_proven_misprediction(monkeypatch):
    """同模式预判期满后的强制真实重试若成功（误判被证实），该求解器须永久停用预判。"""
    s = _solver_with_limit(monkeypatch, 4)
    key = ("pattern", 1)
    s._record_undamped_spd_outcome(True, key)
    assert [s._predict_undamped_failure(key) for _ in range(4)] == [True] * 4
    # 达到上限：本次放行真实重试
    assert s._predict_undamped_failure(key) is False
    # 真实重试成功 -> 误判被证实 -> 永久停用
    s._record_undamped_spd_outcome(False, key)
    assert s._undamped_spd_predict_disabled is True
    s._record_undamped_spd_outcome(True, key)
    assert s._undamped_spd_fail_streak == 1
    assert s._predict_undamped_failure(key) is False


def test_undamped_prediction_kept_when_retry_truly_fails_or_pattern_differs(monkeypatch):
    """强制重试仍失败时继续预判；不同模式的成功或未发出预判时的成功不构成误判证据。"""
    s = _solver_with_limit(monkeypatch, 2)
    key = ("pattern", 1)
    other = ("pattern", 2)
    s._record_undamped_spd_outcome(True, key)
    assert s._predict_undamped_failure(key) and s._predict_undamped_failure(key)
    assert s._predict_undamped_failure(key) is False
    s._record_undamped_spd_outcome(True, key)  # 强制重试真实失败
    assert s._undamped_spd_predict_disabled is False and s._undamped_spd_fail_streak == 2
    assert s._predict_undamped_failure(key) is True
    # 不同模式上的真实成功：不停用
    s._record_undamped_spd_outcome(False, other)
    assert s._undamped_spd_predict_disabled is False
    # 失败后未发出任何预判即成功（如上限为 0 的路径）：不停用
    s._record_undamped_spd_outcome(True, key)
    s._record_undamped_spd_outcome(False, key)
    assert s._undamped_spd_predict_disabled is False
    # 上限 0：完全关闭预判
    s0 = _solver_with_limit(monkeypatch, 0)
    s0._record_undamped_spd_outcome(True, key)
    assert s0._predict_undamped_failure(key) is False
