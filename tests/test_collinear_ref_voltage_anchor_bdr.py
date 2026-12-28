# -*- coding: utf-8 -*-
"""回归测试：固定参考电压母线上的共线双电压表计（如 DCNode V + DCDCConverter V_TO）防双杀与满秩恢复。"""
from __future__ import annotations

import unittest
import numpy as np
from scipy import sparse

from secore.se_math import filter_batch_preserving_collinear_voltage_anchors


class TestCollinearRefVoltageAnchorBDR(unittest.TestCase):
    """验证共线电压表计在状态列与固定参考母线两类场景下均保留最接近 1.0 p.u. 的健康表计。"""

    def test_state_col_collinear_voltage_keeps_closest_to_nominal(self) -> None:
        # 2 条直接电压量测指向同一状态列 0：行 0 坏点 0.88，行 1 好点 0.998
        H = sparse.csr_matrix([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        active = np.array([True, True, True], dtype=bool)
        weights = np.array([100.0, 100.0, 100.0], dtype=np.float64)
        mt = np.array([1, 2, 1], dtype=np.int16)
        z = np.array([0.88, 0.998, 1.001], dtype=np.float64)
        safe, blocked = filter_batch_preserving_collinear_voltage_anchors(
            H, [0, 1], active, weights, mt, (1, 2), z_values=z
        )
        # 仅放行坏点行 0，保留好点行 1
        self.assertEqual(safe, [0])
        self.assertEqual(blocked, [1])

    def test_ref_voltage_zero_row_pair_keeps_healthy_and_blocks_last_one(self) -> None:
        # 行 0、1 挂载在固定参考母线（ref_voltages），雅可比 H 中均为全零行
        H = sparse.csr_matrix([[0.0, 0.0], [0.0, 0.0], [1.0, 0.0]])
        active = np.array([True, True, True], dtype=bool)
        weights = np.array([100.0, 100.0, 100.0], dtype=np.float64)
        mt = np.array([1, 2, 1], dtype=np.int16)
        z = np.array([0.88098, 0.99846, 1.002], dtype=np.float64)
        ref_groups = np.array([254, 254, -1], dtype=np.int64)

        # 第一轮：两条对称候选同批出现，应仅放行坏点 0.88098，保留好点 0.99846
        safe, blocked = filter_batch_preserving_collinear_voltage_anchors(
            H, [0, 1], active, weights, mt, (1, 2), z_values=z, ref_voltage_groups=ref_groups
        )
        self.assertEqual(safe, [0])
        self.assertEqual(blocked, [1])

        # 第二轮：删掉坏点后只剩最后 1 条好点，即使单条进入候选也禁止删光
        active_after = np.array([False, True, True], dtype=bool)
        weights_after = np.array([0.0, 100.0, 100.0], dtype=np.float64)
        safe2, blocked2 = filter_batch_preserving_collinear_voltage_anchors(
            H, [1], active_after, weights_after, mt, (1, 2), z_values=z, ref_voltage_groups=ref_groups
        )
        self.assertEqual(safe2, [])
        self.assertEqual(blocked2, [0])


if __name__ == "__main__":
    unittest.main()
