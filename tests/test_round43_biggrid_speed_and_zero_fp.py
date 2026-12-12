# -*- coding: utf-8 -*-
"""第 43 轮专项回归测试：超大网慢算消缺、异方差高权微偏因果序保护与欠标定 FWER 安全地板。"""

from __future__ import annotations

import math
from types import SimpleNamespace
import unittest

import numpy as np

from model.meas_model import BadDataItem, Measurement
from secore.se_bdr_engine import (
    collect_kkt_boundary_certificate_candidates,
    prioritize_electric_bdr_candidates,
)
from secore.se_math import compute_adaptive_bad_threshold


class TestRound43BigGridSpeedAndZeroFP(unittest.TestCase):
    """覆盖第 43 轮核心数学与工程防护机制的单元测试。"""

    def test_heteroscedastic_high_weight_micro_bias_deferred_behind_gross_outlier(self) -> None:
        """存在 100x 虚高权重的微偏测点 (<5%) 与真实大幅偏离粗差 (>=20%) 同轮竞争时，应优先剥离真实粗差。"""
        n_base = 24
        masked_weights = np.full(n_base, 2.0, dtype=np.float64)
        masked_weights[0] = 200.0  # 100x 虚高权重正常测点
        masked_weights[1] = 200.0
        residual = np.zeros(n_base, dtype=np.float64)
        residual[0] = 0.60   # rel = 0.6 / 100 = 0.6%，被 sqrt(200) 放大到 rn=80
        residual[1] = -0.30  # rel = 0.3 / 50 = 0.6%
        residual[2] = -200.0 # 真实反向巨型粗差，rel = 200%，w=2

        m_hw0 = Measurement(idx=1, name="hw0", device_type="ACBranch", device_name="L1", meas_type="P_FROM", weight=200.0, valid=True, value=100.0)
        m_hw1 = Measurement(idx=2, name="hw1", device_type="ACBranch", device_name="L2", meas_type="Q_TO", weight=200.0, valid=True, value=50.0)
        m_gross = Measurement(idx=3, name="gross", device_type="ACBranch", device_name="L3", meas_type="P_TO", weight=2.0, valid=True, value=-100.0)

        cands = [
            BadDataItem(measurement=m_hw0, residual=0.60, normalized_residual=80.0, estimated_value=99.4, measured_value=100.0, row_pos=0),
            BadDataItem(measurement=m_hw1, residual=-0.30, normalized_residual=30.0, estimated_value=50.3, measured_value=50.0, row_pos=1),
            BadDataItem(measurement=m_gross, residual=-200.0, normalized_residual=25.0, estimated_value=100.0, measured_value=-100.0, row_pos=2),
        ]
        res = SimpleNamespace(converged=True, residual=residual, _robust_reweighted_converged=False)
        out = prioritize_electric_bdr_candidates(cands, res, masked_weights, n_base, 4.0, None)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].row_pos, 2)

    def test_high_weight_micro_bias_kept_when_no_large_physical_gross_exists(self) -> None:
        """若本轮不存在大幅物理偏离粗差，仅存在高权超限点时，不应错误清空候选集。"""
        n_base = 20
        masked_weights = np.full(n_base, 2.0, dtype=np.float64)
        masked_weights[0] = 200.0
        masked_weights[1] = 200.0
        residual = np.zeros(n_base, dtype=np.float64)
        residual[0] = 0.50
        residual[1] = 0.40
        m0 = Measurement(idx=1, name="hw0", device_type="ACBranch", device_name="L1", meas_type="P_FROM", weight=200.0, valid=True, value=100.0)
        m1 = Measurement(idx=2, name="hw1", device_type="ACBranch", device_name="L2", meas_type="P_TO", weight=200.0, valid=True, value=100.0)
        cands = [
            BadDataItem(measurement=m0, residual=0.50, normalized_residual=10.0, estimated_value=99.5, measured_value=100.0, row_pos=0),
            BadDataItem(measurement=m1, residual=0.40, normalized_residual=8.0, estimated_value=99.6, measured_value=100.0, row_pos=1),
        ]
        res = SimpleNamespace(converged=True, residual=residual, _robust_reweighted_converged=False)
        out = prioritize_electric_bdr_candidates(cands, res, masked_weights, n_base, 4.0, None)
        self.assertEqual(len(out), 2)

    def test_underscaled_high_chi2_pollution_defers_downward_compression(self) -> None:
        """活跃实测全局均方加权残差密度 > 0.25 且仍有标称超限粗差未剥离时，欠标定不应提前下穿门限。"""
        rng = np.random.default_rng(43)
        n = 400
        # 构造欠标定底噪 + 2 条显著标称超限粗差使全局 chi2_mean > 0.25
        norm = np.abs(rng.normal(0.0, 0.05, size=n))
        w = np.full(n, 2.0, dtype=np.float64)
        res = norm / np.sqrt(w)
        # 2 条巨型粗差令 mean(w*r^2) > 0.25（单条贡献 ~60 -> mean ~ 0.3）
        norm[0] = 7.5
        res[0] = 7.5 / math.sqrt(2.0)
        norm[1] = 8.0
        res[1] = 8.0 / math.sqrt(2.0)
        # 1 条亚标称弱残差
        norm[2] = 1.2
        res[2] = 1.2 / math.sqrt(2.0)
        z = np.full(n, 1.0, dtype=np.float64)
        ze = z - res
        grp = np.full(n, 12, dtype=np.int64)  # 率通道

        sc_thr, per_row = compute_adaptive_bad_threshold(
            4.0,
            n,
            normalized=norm,
            weights=w,
            residual=res,
            group_ids=grp,
            z_values=z,
            z_est=ze,
            converged=True,
        )
        # 标称超限粗差未清零且全局 chi2 污染密度高时，绝不应把 row 2 门限压到 < 4.0
        if per_row is not None:
            self.assertGreaterEqual(float(per_row[2]), 4.0)
        self.assertGreaterEqual(float(sc_thr), 4.0)

    def test_underscaled_rate_fwer_spike_floor_blocks_sub_1_noise(self) -> None:
        """大样本欠标定率通道中，极值统计 FWER 孤峰地板应阻断 rn=0.75 这类微弱残留被当成极端孤峰。"""
        rng = np.random.default_rng(4302)
        n = 20000
        norm = np.abs(rng.normal(0.0, 0.015, size=n))
        w = np.full(n, 2.0, dtype=np.float64)
        res = norm / np.sqrt(w)
        # 构造 1 条 rn = 0.78、物理反号但绝对标称残差极微的测点
        norm[0] = 0.78
        res[0] = 0.78 / math.sqrt(2.0)
        z = np.full(n, 0.5, dtype=np.float64)
        ze = z - res
        grp = np.full(n, 12, dtype=np.int64)

        sc_thr, per_row = compute_adaptive_bad_threshold(
            4.0,
            n,
            normalized=norm,
            weights=w,
            residual=res,
            group_ids=grp,
            z_values=z,
            z_est=ze,
            converged=True,
        )
        row0_thr = float(per_row[0]) if per_row is not None else float(sc_thr)
        self.assertGreater(row0_thr, 0.78)


if __name__ == "__main__":
    unittest.main()
