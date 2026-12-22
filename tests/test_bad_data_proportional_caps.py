#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""坏数据上限纯比例自适应规则（方案 1）单元测试。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import algorithm_parameters
from secore.se_bdr_engine import resolve_electric_bdr_caps
from secore.se_math import compute_robust_outlier_norm_floor
from tests.test_se_consistency import SE_PARAMS


class TestBadDataProportionalCaps:
    """验证默认 1%/20% 纯比例缩放、自定义比例、se.para 解析与高置信度弹性扩展契约。"""

    def test_default_proportional_scaling_without_fixed_caps(self) -> None:
        """默认总上限按有效量测数 1%、单轮按总上限 20% 推导，且无固定硬封顶。"""
        assert algorithm_parameters.resolve_bad_data_limits(0) == (0, 0)
        assert algorithm_parameters.resolve_bad_data_limits(50) == (1, 1)
        assert algorithm_parameters.resolve_bad_data_limits(200) == (2, 1)
        assert algorithm_parameters.resolve_bad_data_limits(1000) == (10, 2)
        assert algorithm_parameters.resolve_bad_data_limits(10000) == (100, 20)
        assert algorithm_parameters.resolve_bad_data_limits(150000) == (1500, 300)
        assert algorithm_parameters.resolve_bad_data_limits(500000) == (5000, 1000)

        # 显式仅指定总上限时，单轮上限自动按总上限 20% 推导
        assert algorithm_parameters.resolve_bad_data_limits(50000, max_remove=100) == (100, 20)
        assert algorithm_parameters.resolve_bad_data_limits(50000, max_remove=3) == (3, 1)
        assert algorithm_parameters.resolve_bad_data_limits(50000, max_remove=0) == (0, 0)
        assert algorithm_parameters.resolve_bad_data_limits(50000, max_remove=-1) == (500, 100)

    def test_custom_ratios_and_validation(self, tmp_path: Path) -> None:
        """验证自定义总比例/单轮比例透传、se.para 加载与非法值拦截。"""
        assert algorithm_parameters.resolve_bad_data_limits(
            10000, total_ratio=0.02, per_round_ratio=0.25
        ) == (200, 50)
        # 调高常规比例时，自适应/突发上限不得低于常规基线
        assert algorithm_parameters.resolve_adaptive_bad_data_caps(
            1000, total_ratio=0.30, per_round_ratio=0.20
        ) == (300, 60)
        assert algorithm_parameters.resolve_severe_bad_data_burst_caps(
            1000, total_ratio=0.30, per_round_ratio=0.25
        ) == (300, 75)

        # resolve_electric_bdr_caps 完整透传
        mr, mpr, ext_mr, ext_mpr, burst_mr, burst_mpr = resolve_electric_bdr_caps(
            10000,
            max_remove=None,
            max_remove_per_round=None,
            param_max_remove=None,
            param_max_remove_per_round=None,
            total_ratio=0.02,
            per_round_ratio=0.25,
        )
        assert (mr, mpr) == (200, 50)
        assert ext_mr >= mr and ext_mpr >= mpr
        assert burst_mr >= ext_mr and burst_mpr >= ext_mpr

        # StateEstimationParameters.with_overrides & 边界校验
        p_custom = SE_PARAMS.with_overrides(max_remove_ratio=0.02, max_remove_per_round_ratio=0.30)
        assert p_custom.max_remove_ratio == pytest.approx(0.02)
        assert p_custom.max_remove_per_round_ratio == pytest.approx(0.30)

        for bad_val in (0.0, -0.01, 1.01, float("nan"), float("inf"), True):
            with pytest.raises(ValueError):
                SE_PARAMS.with_overrides(max_remove_ratio=bad_val)
            with pytest.raises(ValueError):
                SE_PARAMS.with_overrides(max_remove_per_round_ratio=bad_val)

        # se.para 加载默认与自定义比例
        para_file = tmp_path / "se_ratio.para"
        para_file.write_text(
            "<StateEstimationParameter>\n"
            "@ name value\n"
            "# tol 1e-6\n"
            "# diff_step 1e-6\n"
            "# flat_start true\n"
            "# bad_threshold 3.0\n"
            "# max_remove auto\n"
            "# max_remove_ratio 0.015\n"
            "# max_remove_per_round_ratio 0.25\n"
            "# targeted_pseudo_measurement_max 50\n"
            "# voltage_floor 0.1\n"
            "# min_current_voltage 0.1\n"
            "# power_flow_tol 1e-8\n"
            "# power_flow_max_iter 50\n"
            "# power_flow_min_voltage 0.1\n"
            "</StateEstimationParameter>\n",
            encoding="utf-8",
        )
        loaded = algorithm_parameters.load_se_parameters(para_file)
        assert loaded.max_remove is None
        assert loaded.max_remove_ratio == pytest.approx(0.015)
        assert loaded.max_remove_per_round_ratio == pytest.approx(0.25)

    def test_auto_extreme_and_burst_caps_scale_unbounded_for_mega_grids(self) -> None:
        """百万级测点下极端/自适应/突发弹性配额按纯比例线性增长，不再被 400/60000 等硬常数截断。"""
        ext_tot, ext_rnd = algorithm_parameters.resolve_auto_extreme_bad_data_caps(100000)
        assert (ext_tot, ext_rnd) == (3500, 700)

        adapt_tot, adapt_rnd = algorithm_parameters.resolve_adaptive_bad_data_caps(500000)
        assert adapt_tot == 110000
        assert adapt_rnd == 20000

        burst_tot, burst_rnd = algorithm_parameters.resolve_severe_bad_data_burst_caps(500000)
        assert burst_tot == 120000
        assert burst_rnd == 25000

        # 显式锁死 max_remove 时严格不突破
        assert algorithm_parameters.resolve_severe_bad_data_burst_caps(
            500000, max_remove=12, max_remove_per_round=4
        ) == (12, 4)

    def test_robust_floor_tight_eq_dof_and_clean_small_net(self) -> None:
        """验证 compute_robust_outlier_norm_floor 扣除紧等式约束自由度并防清洁小网过滤崩溃。"""
        # 1. 清洁小网（13 条实测中 5 条近零、中位数 0.001，余下少量行被未删粗差连坐）：门槛不得炸顶至 25.0
        r_clean_small = np.array(
            [0.0, 0.0, 0.0, 1e-8, 5e-8, 0.001, 0.002, 0.05, 0.40, 0.55, 0.70, 1.04, 1.40],
            dtype=np.float64,
        )
        w_clean_small = np.full(r_clean_small.size, 100.0, dtype=np.float64)
        fl_clean = compute_robust_outlier_norm_floor(r_clean_small, w_clean_small, 3.0, n_state=14)
        assert 5.5 <= fl_clean <= 6.5

        # 2. 含紧守恒等式约束行（w > 1e6）：扣除 n_eq 后 dof_scale 不被虚压，门槛显著低于未扣等式情形
        rng = np.random.default_rng(20261222)
        r_real = rng.normal(0.0, 0.14, size=24)
        w_real = np.full(24, 100.0, dtype=np.float64)
        r_eq = np.zeros(16, dtype=np.float64)
        w_eq = np.full(16, 1.0e8, dtype=np.float64)
        fl_no_eq = compute_robust_outlier_norm_floor(r_real, w_real, 3.0, n_state=33)
        fl_with_eq = compute_robust_outlier_norm_floor(
            np.concatenate([r_real, r_eq]),
            np.concatenate([w_real, w_eq]),
            3.0,
            n_state=33,
        )
        assert fl_with_eq < fl_no_eq

    def test_fluid_estimator_direct_bdr_no_unbound_local(self, tmp_path: Path) -> None:
        """验证直接调用 FluidStateEstimator.estimate_with_bad_data_removal(max_remove=None) 无局部变量缺失。"""
        from secore.hybrid_se import HybridStateEstimator
        from tests.test_round90_fluid_soc_and_me_bounds import _build_mini_electric_gas_case

        e_file, m_file = _build_mini_electric_gas_case(tmp_path)
        params = SE_PARAMS.with_overrides(max_remove=None, max_remove_per_round=None, tol=1e-6, max_iter=100)
        hyb = HybridStateEstimator(e_file, m_file, parameters=params, flat_start=True)
        fest = hyb.fluid_estimators["gas"]
        res, bad = fest.estimate_with_bad_data_removal(max_remove=None, max_remove_per_round=None, verbose=False)
        assert res is not None
        assert res.x is not None and np.all(np.isfinite(res.x))
        assert isinstance(bad, list)
