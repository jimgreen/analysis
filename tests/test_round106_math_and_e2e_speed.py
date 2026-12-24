"""R106 数学算法加速与高频底层工程优化专项回归单测。"""

from pathlib import Path
import numpy as np
import pytest
from scipy.sparse import csr_matrix

from secore.fluid_se import _csr_matvec_fast
from secore.native_kernels import (
    eval_fluid_classic_passive_flow_native,
    eval_fluid_upwind_mix_full_native,
    get_native_eval_fluid_classic_passive_fn,
    get_native_eval_fluid_upwind_mix_full_fn,
    is_native_kernels_available,
)


def test_csr_matvec_fast_matches_scipy_exact():
    """验证直调 `_sparsetools.csr_matvec` 与 SciPy `mat @ vec` 严格零误差一致。"""
    rng = np.random.default_rng(106)
    dense = rng.standard_normal((37, 53))
    dense[np.abs(dense) < 0.8] = 0.0
    mat = csr_matrix(dense)
    vec = rng.standard_normal(53)
    got = _csr_matvec_fast(mat, vec)
    ref = np.asarray(mat @ vec, dtype=np.float64)
    np.testing.assert_allclose(got, ref, rtol=0.0, atol=1e-14)
    # 非连续视图也能正确计算
    vec_noncontig = rng.standard_normal(106)[::2]
    got2 = _csr_matvec_fast(mat, vec_noncontig)
    ref2 = np.asarray(mat @ vec_noncontig, dtype=np.float64)
    np.testing.assert_allclose(got2, ref2, rtol=0.0, atol=1e-14)
    # 空矩阵与全零矩阵边界
    empty_mat = csr_matrix((0, 5), dtype=np.float64)
    assert _csr_matvec_fast(empty_mat, np.ones(5)).shape == (0,)
    zero_mat = csr_matrix((4, 5), dtype=np.float64)
    np.testing.assert_array_equal(_csr_matvec_fast(zero_mat, np.ones(5)), np.zeros(4))


def test_native_fluid_direct_fn_matches_wrappers():
    """验证零 wrapper 预绑定 C 函数指针与原生 wrapper 严格逐位一致。"""
    if not is_native_kernels_available():
        pytest.skip("原生扩展不可用")
    fn_pass = get_native_eval_fluid_classic_passive_fn()
    fn_upw = get_native_eval_fluid_upwind_mix_full_fn()
    assert fn_pass is not None
    assert fn_upw is not None

    rng = np.random.default_rng(2026106)
    pot = np.ascontiguousarray(rng.uniform(10.0, 200.0, size=20), dtype=np.float64)
    ei = np.ascontiguousarray(np.arange(0, 19, dtype=np.int32))
    ej = np.ascontiguousarray(np.arange(1, 20, dtype=np.int32))
    cond = np.ascontiguousarray(rng.uniform(0.5, 5.0, size=19), dtype=np.float64)

    for mixed in (False, True):
        q_ref, dq_ref = eval_fluid_classic_passive_flow_native(
            pot, ei, ej, cond, 1e-3, mixed, need_derivative=True
        )
        q_out = np.empty(19, dtype=np.float64)
        dq_out = np.empty(19, dtype=np.float64)
        ok = fn_pass(pot, ei, ej, cond, q_out, dq_out, 1e-3, 1 if mixed else 0)
        assert ok
        np.testing.assert_array_equal(q_out, q_ref)
        np.testing.assert_array_equal(dq_out, dq_ref)

    x = np.ascontiguousarray(rng.uniform(50.0, 120.0, size=10), dtype=np.float64)
    flow = np.ascontiguousarray(rng.uniform(-5.0, 5.0, size=6), dtype=np.float64)
    he_k = np.ascontiguousarray([0, 0, 1, 1, 2, 2], dtype=np.int32)
    he_edge = np.ascontiguousarray([0, 1, 2, 3, 4, 5], dtype=np.int32)
    he_sign = np.ascontiguousarray([1.0, -1.0, 1.0, -1.0, 1.0, -1.0], dtype=np.float64)
    self_col = np.ascontiguousarray([0, 1, 2], dtype=np.int32)
    other_col = np.ascontiguousarray([3, 4, 5, 6, 7, 8], dtype=np.int32)
    he_loss = np.ascontiguousarray(rng.uniform(0.01, 0.2, size=6), dtype=np.float64)
    he_amb = np.ascontiguousarray(np.full(6, 15.0), dtype=np.float64)
    row_ni = np.ascontiguousarray([True, False, True], dtype=np.bool_)

    ref_upw = eval_fluid_upwind_mix_full_native(
        x, flow, he_k, he_edge, he_sign, self_col, other_col, he_loss, he_amb, row_ni, 1e-3, 1e-4, 1e-3
    )
    out_upw = np.empty(3, dtype=np.float64)
    ok_upw = fn_upw(
        x, flow, he_k, he_edge, he_sign, self_col, other_col, he_loss, he_amb, row_ni, out_upw, 1e-3, 1e-4, 1e-3
    )
    assert ok_upw
    np.testing.assert_array_equal(out_upw, ref_upw)


def test_no_hot_loop_locals_in_core_solvers():
    """验证 R106 清除后核心求解主循环不再存在热循环 locals() 调用。"""
    root = Path(__file__).resolve().parents[1] / "secore"
    for fname in ("fluid_se.py", "hybrid_electric_se.py"):
        txt = (root / fname).read_text(encoding="utf-8")
        assert "locals()" not in txt, f"{fname} 仍残留 locals() 调用"
    me_txt = (root / "multi_energy_se.py").read_text(encoding="utf-8")
    # _estimate_multi_energy 范围内（L3500-L8100）严禁残留 locals()
    me_lines = me_txt.splitlines()[3500:8150]
    assert not any("locals()" in l for l in me_lines), "multi_energy_se._estimate_multi_energy 仍残留 locals()"
