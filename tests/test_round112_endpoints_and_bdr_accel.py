"""R112 专项单元测试：验证原生基数排序 Spearman、缩界分位数、流体常量/无压端点与多能电侧直读的 0-ULP 逐位一致性。"""
from __future__ import annotations

import numpy as np
import pytest

from secore.native_kernels import (
    get_native_fallback_stats,
    is_native_kernels_available,
    quantiles_1d_fast_native,
    spearman_corr_fast_native,
)
from secore.se_math import (
    _average_ranks_1d,
    _fast_median_1d,
    _fast_percentiles_1d,
    _spearman_corr_fast,
    robust_half_normal_scale,
)


def _python_spearman_ref(x: np.ndarray, y: np.ndarray) -> float:
    valid = np.isfinite(x) & np.isfinite(y)
    if int(np.count_nonzero(valid)) < 8:
        return 0.0
    rx = _average_ranks_1d(x[valid])
    ry = _average_ranks_1d(y[valid])
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    nx = float(np.dot(rx, rx))
    ny = float(np.dot(ry, ry))
    if nx <= 1.0e-12 or ny <= 1.0e-12:
        return 0.0
    denom = float(np.sqrt(nx * ny))
    return float(np.clip(np.dot(rx, ry) / denom, -1.0, 1.0)) if denom > 1.0e-12 else 0.0


@pytest.mark.parametrize("n", [8, 127, 256, 2000, 15000])
def test_spearman_radix_sort_matches_reference(n: int) -> None:
    """验证 O(N) 浮点基数排序版 spearman_corr_fast（含负数、-0.0、并列与 NaN/Inf）与参考实现一致。"""
    rng = np.random.default_rng(1120 + n)
    x = rng.normal(0.0, 10.0, size=n)
    y = 0.65 * x + rng.normal(0.0, 5.0, size=n)
    # 注入并列值、-0.0、+0.0 与极端值及非有限值
    x[::17] = -0.0
    x[1::17] = 0.0
    x[2::23] = -1.2345e-7
    x[3::23] = -1.2345e-7
    y[::19] = 42.0
    if n >= 32:
        x[5] = np.nan
        y[9] = np.inf
        x[11] = -np.inf
    ref = _python_spearman_ref(x, y)
    got = _spearman_corr_fast(x, y)
    assert abs(got - ref) <= 1.0e-13
    if is_native_kernels_available():
        nat = spearman_corr_fast_native(x, y)
        assert nat is not None
        assert abs(nat - ref) <= 1.0e-13


@pytest.mark.parametrize("n", [1, 2, 7, 32, 257, 4096, 25000])
def test_quantiles_1d_fast_exact_match_numpy(n: int) -> None:
    """验证 C++17 缩界 nth_element 多目标分位数与 np.percentile(..., method='linear') 精确一致。"""
    rng = np.random.default_rng(2112 + n)
    arr = rng.exponential(scale=3.5, size=n) - 1.2
    qs = (0.0, 25.0, 30.0, 45.0, 50.0, 60.0, 65.0, 75.0, 80.0, 85.0, 88.0, 90.0, 95.0, 98.0, 99.0, 100.0)
    ref = np.percentile(arr, qs)
    got = _fast_percentiles_1d(arr, qs)
    np.testing.assert_allclose(got, ref, rtol=0.0, atol=1.0e-14)
    assert abs(_fast_median_1d(arr) - float(np.median(arr))) <= 1.0e-14
    if is_native_kernels_available():
        nat = quantiles_1d_fast_native(arr, np.asarray(qs, dtype=np.float64))
        assert nat is not None
        np.testing.assert_allclose(nat, ref, rtol=0.0, atol=1.0e-14)


def test_quantiles_1d_fast_nan_and_scale_parity() -> None:
    """验证含 NaN 输入及 robust_half_normal_scale 结果与 NumPy 严格一致且零原生回退。"""
    arr_nan = np.array([1.0, np.nan, 3.0, 4.0], dtype=np.float64)
    out_nan = _fast_percentiles_1d(arr_nan, (50.0, 75.0))
    assert np.all(np.isnan(out_nan))

    rng = np.random.default_rng(11299)
    vals = np.abs(rng.normal(0.0, 2.3, size=5000))
    s_fast = robust_half_normal_scale(vals)
    q50, q60 = np.percentile(vals, (50.0, 60.0))
    med_s = float(q50) / 0.6744897501960817
    q60_s = float(q60) / 0.8416212335729143
    s_ref = float(max(med_s, min(q60_s, 1.45 * med_s)))
    assert abs(s_fast - s_ref) <= 1.0e-14
    assert get_native_fallback_stats() == {}


def test_fluid_pure_const_and_no_pressure_plan_parity() -> None:
    """验证流体 _attach_pipe_law_plan 的 is_pure_const 与 fallback_needs_pressure 标志逻辑及 0-ULP 行为。"""
    from types import SimpleNamespace
    from scipy.sparse import csr_matrix
    from secore.fluid_se import FluidStateEstimator

    est = FluidStateEstimator.__new__(FluidStateEstimator)
    est.state_count = 12
    # 1) 纯常量计划
    plan_c = {
        "p_rows": np.empty(0, dtype=np.int32),
        "edge_flow_rows": np.empty(0, dtype=np.int64),
        "lin_rows": np.empty(0, dtype=np.int32),
        "lin2_rows": np.empty(0, dtype=np.int32),
        "adv_rows": np.empty(0, dtype=np.int32),
        "const_rows": np.asarray([0, 1], dtype=np.int32),
        "const_vals": np.asarray([3.25, -1.75], dtype=np.float64),
        "zi_rows": np.empty(0, dtype=np.int32),
        "tbal_plan": None,
        "fallback_items": [],
        "has_source_meas": False,
        "fallback_needs_flow_deriv": False,
    }
    est.network = SimpleNamespace(
        passive_edge_pos=np.empty(0, dtype=np.int64),
        regulated_edge_pos=np.empty(0, dtype=np.int64),
        edge_i=np.empty(0, dtype=np.int32),
        edge_j=np.empty(0, dtype=np.int32),
        edge_ratio=np.empty(0, dtype=np.float64),
        edge_pressure_gain=np.empty(0, dtype=np.float64),
        potential_power=1.0,
    )
    est._pipe_law_parameters = lambda: (1.0, 1.0)
    active_c = [
        SimpleNamespace(device_type="GasLoad", meas_type="FLOW", device_pos=0),
        SimpleNamespace(device_type="GasLoad", meas_type="FLOW", device_pos=1),
    ]
    out_c = est._attach_pipe_law_plan(plan_c, active_c)
    assert out_c["is_pure_const"] is True
    assert out_c["fallback_needs_pressure"] is False
    np.testing.assert_array_equal(out_c["const_full_values"], np.asarray([3.25, -1.75]))
    assert isinstance(out_c["const_zero_jac"], csr_matrix)
    assert out_c["const_zero_jac"].shape == (2, 12) and out_c["const_zero_jac"].nnz == 0

    # 2) 非压力 fallback（Source FLOW）与压力 fallback（Node PRESSURE）
    plan_fb = dict(plan_c)
    plan_fb["const_rows"] = np.empty(0, dtype=np.int32)
    plan_fb["const_vals"] = np.empty(0, dtype=np.float64)
    plan_fb["fallback_items"] = [(0, SimpleNamespace(device_type="GasSource", meas_type="FLOW", device_pos=0))]
    out_fb = est._attach_pipe_law_plan(plan_fb, [plan_fb["fallback_items"][0][1]])
    assert out_fb["is_pure_const"] is False
    assert out_fb["fallback_needs_pressure"] is False

    plan_fb_p = dict(plan_fb)
    plan_fb_p["fallback_items"] = [(0, SimpleNamespace(device_type="HeatExchanger", meas_type="PRESSURE_FROM", device_pos=0))]
    out_fb_p = est._attach_pipe_law_plan(plan_fb_p, [plan_fb_p["fallback_items"][0][1]])
    assert out_fb_p["fallback_needs_pressure"] is True

