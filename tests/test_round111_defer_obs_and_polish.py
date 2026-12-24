"""R111 单元测试：验证 BDR 延迟可观测性去重、盒约束曲率直通、多参考母线分段解包与 L-BFGS 全自由零拷贝。"""
import numpy as np
from scipy import sparse

from secore.se_math import solve_box_pinned_normal_equations
from secore.se_wls_solver import PreconditionedLBFGS


def test_box_pinned_extra_v_csc_matches_hstack():
    """验证 solve_box_pinned_normal_equations 透传 extra_v_csc 与手工 hstack 数学严格等价。"""
    rng = np.random.default_rng(111)
    n, m, k_v = 40, 80, 6
    A = sparse.random(n, m, density=0.15, format="csc", random_state=rng) + sparse.eye(n, m, format="csc") * 2.0
    V = sparse.random(n, k_v, density=0.25, format="csc", random_state=rng) * 0.5
    rhs = rng.standard_normal(n)
    pinned = np.array([2, 7, 19], dtype=np.intp)

    dx_ref, ok_ref = solve_box_pinned_normal_equations(
        sparse.hstack([A, V], format="csc"),
        None,
        rhs,
        pinned,
        damping=1.0e-3,
        auto_scale=True,
    )
    cache = {}
    dx_new, ok_new = solve_box_pinned_normal_equations(
        A,
        None,
        rhs,
        pinned,
        damping=1.0e-3,
        solver_cache=cache,
        auto_scale=True,
        extra_v_csc=V,
    )
    assert ok_ref and ok_new
    assert np.allclose(dx_new[pinned], 0.0)
    assert np.allclose(dx_new, dx_ref, rtol=1.0e-10, atol=1.0e-11)


def test_plbfgs_all_free_mask_matches_none():
    """验证 PreconditionedLBFGS 传入全 True 掩码与 None 数值逐位一致。"""
    rng = np.random.default_rng(222)
    n = 64
    lb_none = PreconditionedLBFGS(memory=6)
    lb_mask = PreconditionedLBFGS(memory=6)
    mask_all = np.ones(n, dtype=bool)
    x = np.zeros(n, dtype=np.float64)
    A = rng.standard_normal((n, n))
    H = A.T @ A + np.eye(n) * 2.0
    for _ in range(4):
        g = H @ x - 1.0
        lb_none.observe(x, g, active_mask=None)
        lb_mask.observe(x, g, active_mask=mask_all)
        x = x - 0.05 * g
    g_fin = H @ x - 1.0
    d1 = lb_none.compute_direction(g_fin, lambda q: q * 0.5, active_mask=None)
    d2 = lb_mask.compute_direction(g_fin, lambda q: q * 0.5, active_mask=mask_all)
    assert d1 is not None and d2 is not None
    assert np.array_equal(d1, d2)


def test_ac_unpack_state_multi_ref_segments():
    """验证 ACStateEstimator._unpack_state 多参考母线（mode=3）与通用花式索引逐位等价。"""
    from secore.ac_se import ACStateEstimator

    class _DummyAC:
        _unpack_state = ACStateEstimator._unpack_state

    ac = _DummyAC()
    ac.n_nodes = 12
    ac.n_angle = 10
    ac.base_switch_re = 20
    ac.voltage_floor = 0.05
    ac._angle_ref_nodes = np.array([3, 9], dtype=np.intp)
    ac._angle_ref_values = np.array([0.1, -0.2], dtype=np.float64)
    ac._angle_unpack_nodes = np.array([0, 1, 2, 4, 5, 6, 7, 8, 10, 11], dtype=np.intp)
    ac._angle_unpack_cols = np.arange(10, dtype=np.intp)
    ac._voltage_ref_nodes = np.array([2, 8], dtype=np.intp)
    ac._voltage_ref_values = np.array([1.05, 0.98], dtype=np.float64)
    ac._voltage_unpack_nodes = np.array([0, 1, 3, 4, 5, 6, 7, 9, 10, 11], dtype=np.intp)
    ac._voltage_unpack_cols = np.arange(10, dtype=np.intp)
    ac._unpack_state_fast_plan = None

    x = np.linspace(-0.3, 1.2, 20, dtype=np.float64)
    th, vm = ac._unpack_state(x)
    assert ac._unpack_state_fast_plan[1] == 3
    assert ac._unpack_state_fast_plan[3] == 3

    th_ref = np.zeros(12, dtype=np.float64)
    th_ref[ac._angle_ref_nodes] = ac._angle_ref_values
    th_ref[ac._angle_unpack_nodes] = x[ac._angle_unpack_cols]
    vm_ref = np.ones(12, dtype=np.float64)
    vm_ref[ac._voltage_ref_nodes] = ac._voltage_ref_values
    vm_ref[ac._voltage_unpack_nodes] = x[10:20][ac._voltage_unpack_cols]
    vm_ref = np.maximum(vm_ref, ac.voltage_floor)

    assert np.array_equal(th, th_ref)
    assert np.array_equal(vm, vm_ref)
