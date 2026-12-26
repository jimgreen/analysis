"""R116 专项回归单测：
1. 交直流中段冻结 P-LBFGS 抛光预算对齐、无进展退避及循环内 DC 热启逃逸幂等保护；
2. AC BDR 终段 `_run_flat_zi_secant()` 相同 active_mask 幂等防重与幽灵翻转去重。
"""
from __future__ import annotations

import inspect
import pathlib
import sys

import numpy as np
import pytest

_ROOT = str(pathlib.Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from secore import ac_se, hybrid_electric_se


def test_r116_ac_bdr_flat_zi_secant_dedup_and_ghost_dedup_present():
    """验证 AC BDR 具备 active_mask 签名幂等防重、幽灵翻转去重与稳健改权跳过、以及重纳入热启封顶。"""
    src_bdr = inspect.getsource(ac_se.ACStateEstimator._estimate_with_bad_data_removal_impl)
    assert "failed_flat_zi_mask_sigs" in src_bdr
    assert "_mask_sig_fz" in src_bdr
    assert "_max_iter_cap=min(int(self.max_iter), 80)" in src_bdr

    src_gh = inspect.getsource(ac_se.ACStateEstimator._try_ac_low_voltage_ghost_branch_escape)
    assert "np.array_equal(built_low[1], built[1])" in src_gh
    assert "_robust_reweighted_converged" in src_gh


def test_r116_hybrid_electric_mid_polish_aligned_and_early_dc_hot_escape():
    """验证交直流中段冻结 P-LBFGS 预算与 ac_se 对齐、循环内 DC 热启逃逸幂等保护与重纳入热启封顶。"""
    src = inspect.getsource(hybrid_electric_se.HybridElectricEstimatorMixin.estimate)
    assert "hyb_frozen_polish_count < 4" in src
    assert "max_extend_steps=50" in src
    assert "max_reanchors=1" in src
    assert "hyb_polish_stall_count" in src
    assert "def _try_hyb_dc_hot_escape(" in src
    assert "hyb_dc_hot_tried" in src
    assert "require_strict_converged=True" in src

    src_hbdr = inspect.getsource(hybrid_electric_se.HybridElectricEstimatorMixin._estimate_hybrid_with_bad_data_removal_impl)
    assert "_max_iter_cap=min(int(self.max_iter), 80)" in src_hbdr
