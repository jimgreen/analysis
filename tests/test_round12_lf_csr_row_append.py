"""第十二轮：潮流热力/蒸汽输运雅可比 CSR 行切片追加与 getrow 路径逐位一致性测试。"""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix

from lfcore.fluid_lf import FluidPowerFlowCalc


def _random_csr(seed: int) -> csr_matrix:
    rng = np.random.default_rng(seed)
    dense = rng.normal(size=(40, 25))
    dense[rng.random(dense.shape) < 0.8] = 0.0
    m = csr_matrix(dense)
    # 人为加入显式零，验证与 getrow 一样原样保留
    m.data[::7] = 0.0
    return m


def test_csr_row_append_matches_getrow_path_bitwise():
    helper_old = FluidPowerFlowCalc._append_scaled_sparse_row
    helper_new = FluidPowerFlowCalc._append_scaled_csr_row
    for seed in range(5):
        m = _random_csr(seed)
        ro, co, do = [], [], []
        rn, cn, dn = [], [], []
        for r in range(m.shape[0]):
            scale = np.float64((r - 13) * 0.37)
            helper_old(ro, co, do, r + 100, m.getrow(r), scale)
            helper_new(rn, cn, dn, r + 100, m, r, scale)
        assert ro == rn
        assert co == cn
        assert np.array_equal(np.asarray(do), np.asarray(dn))


def test_csr_row_append_zero_scale_and_empty_row():
    m = csr_matrix(np.array([[0.0, 1.0], [0.0, 0.0]]))
    rows, cols, data = [], [], []
    FluidPowerFlowCalc._append_scaled_csr_row(rows, cols, data, 0, m, 0, 0.0)
    FluidPowerFlowCalc._append_scaled_csr_row(rows, cols, data, 1, m, 1, 2.0)
    assert rows == [] and cols == [] and data == []
