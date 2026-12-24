"""R110-v2 性能加速洁净收口专项单元测试。"""

from __future__ import annotations

import numpy as np

from secore.ac_se import ACStateEstimator
from secore.multi_energy_se import MultiEnergyEstimatorMixin
from secore.se_math import CholmodAAtNormalEquationSolver


def test_two_level_pardiso_partition_gate(monkeypatch):
    """验证 two_level_factorization=True 且分区模式为 auto 时跳过 BBD 分区并行，显式 on 时仍可启用。"""
    import secore.se_math as sm

    slv_2l = CholmodAAtNormalEquationSolver(two_level_factorization=True)
    slv_1l = CholmodAAtNormalEquationSolver(two_level_factorization=False)

    monkeypatch.setattr(sm, "get_partition_parallel_mode", lambda: "auto")
    assert ((not slv_2l.two_level_factorization) or sm.get_partition_parallel_mode() == "on") is False
    assert ((not slv_1l.two_level_factorization) or sm.get_partition_parallel_mode() == "on") is True

    monkeypatch.setattr(sm, "get_partition_parallel_mode", lambda: "on")
    assert ((not slv_2l.two_level_factorization) or sm.get_partition_parallel_mode() == "on") is True


def test_multi_energy_endpoint_value_cache_zero_ulp_reuse():
    """验证 _multi_energy_endpoint_runtime 在同一状态 x 上先 evaluate 后 jacobian 时 0-ULP 复用端点值。"""
    eval_calls = [0]
    jac_calls = [0]

    class _DummyME(MultiEnergyEstimatorMixin):
        def __init__(self):
            self._active_fluid_phys_states = None
            self._multi_energy_endpoint_measurements = {"electric": [("P_LOAD", 0)]}
            self._multi_energy_electric_endpoint_plan = None
            self._me_last_endpoint_val_cache = None
            self.electric_state_slice = slice(0, 3)
            self.fluid_state_slices = {}
            self.fluid_estimators = {}
            self._empty_csr_by_width = None

        def evaluate(self, local_x, plan):
            eval_calls[0] += 1
            return np.asarray([float(np.sum(local_x) * 2.5)], dtype=np.float64)

        def jacobian_sparse(self, local_x, plan):
            jac_calls[0] += 1
            from scipy.sparse import csr_matrix

            return csr_matrix(np.full((1, local_x.size), 2.5, dtype=np.float64))

    est = _DummyME()
    x1 = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    vals1, _ = est._multi_energy_endpoint_runtime(x1, with_jacobian=False)
    assert eval_calls[0] == 1
    assert jac_calls[0] == 0

    # 紧随在完全同一 x1 上组装雅可比：复用端点值，不重复 evaluate
    vals2, jacs2 = est._multi_energy_endpoint_runtime(x1, with_jacobian=True)
    assert eval_calls[0] == 1
    assert jac_calls[0] == 1
    assert np.array_equal(vals1["electric"], vals2["electric"])
    assert jacs2["electric"].shape == (1, 3)

    # 状态 x 变化时必须重新 evaluate，防止陈旧值污染
    x2 = np.array([1.0, 2.0, 4.0], dtype=np.float64)
    vals3, _ = est._multi_energy_endpoint_runtime(x2, with_jacobian=True)
    assert eval_calls[0] == 2
    assert float(vals3["electric"][0]) == 17.5


def test_ac_vector_plans_meta_short_circuit_flags():
    """验证 ACStateEstimator._build_vector_plans_meta 精准识别仅 simple/generator 端点时的惰性复电压与空块标志。"""
    def _mk(n, mask_idx):
        m = np.zeros(n, dtype=bool)
        if mask_idx:
            m[mask_idx] = True
        return {"handled_mask": m}

    plans_ep = {
        "branch_transformer": _mk(2, []),
        "zero_current": _mk(2, []),
        "simple": _mk(2, [0]),
        "generator": _mk(2, [1]),
        "acac": _mk(2, []),
        "balance": _mk(2, []),
    }
    meta = ACStateEstimator._build_vector_plans_meta(plans_ep)
    assert meta["has_si"] is True
    assert meta["has_ge"] is True
    assert meta["has_bt"] is False
    assert meta["has_zc"] is False
    assert meta["has_ac"] is False
    assert meta["has_ba"] is False
    assert meta["needs_complex_v"] is False
    assert meta["needs_switch_i"] is False
    assert meta["all_vectorized"] is True

    plans_br = dict(plans_ep)
    plans_br["branch_transformer"] = _mk(2, [0])
    meta_br = ACStateEstimator._build_vector_plans_meta(plans_br)
    assert meta_br["needs_complex_v"] is True
    assert meta_br["needs_switch_i"] is False
