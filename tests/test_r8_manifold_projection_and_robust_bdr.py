"""专项回归测试：验证逐行刚度均衡守恒流形投影、50%崩溃点鲁棒阈值、先验标定粗差解封与非精确牛顿-BDR协同。"""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix

from algorithm_parameters import StateEstimationParameters
from model.heat_model import load_heat_network_from_e_file
from model.meas_model import Measurement
from secore.heat_se import HeatStateEstimator
from secore.se_math import (
    check_inexact_bdr_newton_stop,
    compute_adaptive_bad_threshold,
    compute_equilibrated_alm_weights,
    compute_normalized_residuals_for_bad_data,
    robust_half_normal_scale,
    run_equilibrated_alm_manifold_projection,
    unmask_pseudo_paired_gross_errors,
)


def test_equilibrated_alm_manifold_projection_across_extreme_scales():
    """跨 7 个数量级耦合刚度与盒约束边界下，逐行均衡 ALM 流形投影应在 4 轮内精确闭合等式守恒。"""
    # 4 状态变量：x0, x1 为强耦合低阻区 (stiffness ~ 1e6)，x2, x3 为极弱耦合高阻区 (stiffness ~ 1e-2)
    # 守恒约束 1: 100.0 * (x0 - x1) = 0
    # 守恒约束 2: 1e-3 * (x2 - x3) = 0
    z_target = np.array([1.05, 0.95, 20.0, 14.0, 0.0, 0.0], dtype=np.float64)
    w_base = np.array([5.0e4, 5.0e4, 10.0, 10.0, 100.0, 100.0], dtype=np.float64)
    eq_rows = np.array([4, 5], dtype=np.intp)
    state_scales = np.array([1.0, 1.0, 20.0, 20.0], dtype=np.float64)

    def _eval_fn(xv: np.ndarray):
        ze = np.array(
            [
                xv[0],
                xv[1],
                xv[2],
                xv[3],
                100.0 * (xv[0] - xv[1]) + 2.0 * (xv[0] ** 2 - xv[1] ** 2),
                1.0e-3 * (xv[2] - xv[3]),
            ],
            dtype=np.float64,
        )
        return ze, z_target - ze

    def _jac_fn(xv: np.ndarray):
        g0 = 100.0 + 4.0 * xv[0]
        g1 = -100.0 - 4.0 * xv[1]
        data = np.array([1.0, 1.0, 1.0, 1.0, g0, g1, 1.0e-3, -1.0e-3], dtype=np.float64)
        rows = np.array([0, 1, 2, 3, 4, 4, 5, 5], dtype=np.int32)
        cols = np.array([0, 1, 2, 3, 0, 1, 2, 3], dtype=np.int32)
        return csr_matrix((data, (rows, cols)), shape=(6, 4))

    x_init = np.array([1.048, 0.952, 19.8, 14.2], dtype=np.float64)
    ze0, r0 = _eval_fn(x_init)
    H0 = _jac_fn(x_init)
    w_alm = compute_equilibrated_alm_weights(H0, w_base, eq_rows, state_scales=state_scales, gamma=1.0e3)
    # 弱行 (h_pu ~ 2e-2) 获得的罚权重必须远高于强行 (h_pu ~ 100)，实现标幺刚度均衡
    assert w_alm[5] > w_alm[4] * 1.0e4

    lo = np.array([0.5, 0.5, 5.0, 5.0], dtype=np.float64)
    hi = np.array([1.5, 1.5, 30.0, 30.0], dtype=np.float64)
    x_p, _ze_p, r_p, did_update, final_err = run_equilibrated_alm_manifold_projection(
        x_init,
        ze0,
        r0,
        w_base,
        eq_rows,
        evaluate_fn=_eval_fn,
        jacobian_fn=_jac_fn,
        state_scales=state_scales,
        clip_bounds_fn=lambda _xb, raw: np.clip(raw, lo, hi),
        tol_eq=1.0e-6,
        gamma=1.0e3,
    )
    assert did_update is True
    assert final_err <= 1.0e-6
    assert np.all((x_p >= lo) & (x_p <= hi))
    assert float(np.max(np.abs(r_p[eq_rows]))) <= 1.0e-6


def test_fifty_percent_breakdown_scale_and_prior_calibrated_unmasking():
    """验证 50% 崩溃点尺度估计免疫 38% 粗差涂抹，且先验标定准则精准解封伪量测配对粗差而不误报零先验。"""
    rng = np.random.default_rng(20261129)
    clean_part = np.abs(rng.normal(0.0, 1.1, size=310))
    smeared_outliers = rng.uniform(18.0, 45.0, size=190)  # 38% 污染率（超过 Q75 的 25% 崩溃点！）
    mixed = np.concatenate([clean_part, smeared_outliers])
    w_same = np.full(mixed.size, 100.0, dtype=np.float64)
    groups = np.ones(mixed.size, dtype=np.int64)

    est_scale = robust_half_normal_scale(mixed)
    assert 1.0 <= est_scale <= 3.2  # Q75/1.1503 会飙升至 > 18.0，而 50% 崩溃点稳控在真实尺度附近

    scalar_thr, row_thr = compute_adaptive_bad_threshold(
        3.0,
        mixed.size,
        normalized=mixed,
        weights=w_same,
        group_ids=groups,
    )
    eff_thr = row_thr if row_thr is not None else np.full_like(mixed, scalar_thr)
    # 全部 190 个大粗差均不被自掩蔽漏检
    assert int(np.count_nonzero(mixed[310:] > eff_thr[310:])) == 190

    # 构造 3 列独立配对状态：
    # col 0: 高权真实电压大粗差 (z=0.42, w=100) + 低权标称电压伪量测 (z_p=1.0, w_p=1e-4) -> 必须解封
    # col 1: 高权真实正常电压 (z=0.92, w=100) + 低权标称电压伪量测 (z_p=1.0, w_p=1e-4) -> 绝不解封
    # col 2: 高权真实重载功率 (z=3.5, w=100) + 低权零功率伪量测 (z_p=0.0, w_p=1e-4) -> 绝不误报
    H = csr_matrix(
        (
            np.ones(6, dtype=np.float64),
            (np.arange(6, dtype=np.int32), np.array([0, 0, 1, 1, 2, 2], dtype=np.int32)),
        ),
        shape=(6, 3),
    )
    weights = np.array([100.0, 1.0e-4, 100.0, 1.0e-4, 100.0, 1.0e-4], dtype=np.float64)
    z_vals = np.array([0.42, 1.0, 0.92, 1.0, 3.5, 0.0], dtype=np.float64)
    g_diag = np.array([100.0001, 100.0001, 100.0001], dtype=np.float64)
    x_wls = np.array(
        [
            (100.0 * 0.42 + 1.0e-4 * 1.0) / g_diag[0],
            (100.0 * 0.92 + 1.0e-4 * 1.0) / g_diag[1],
            (100.0 * 3.5 + 1.0e-4 * 0.0) / g_diag[2],
        ],
        dtype=np.float64,
    )
    residual = z_vals - (H @ x_wls)
    leverage = np.array([1.0 / g_diag[0], 1.0 / g_diag[0], 1.0 / g_diag[1], 1.0 / g_diag[1], 1.0 / g_diag[2], 1.0 / g_diag[2]])
    normalized, crit_mask = compute_normalized_residuals_for_bad_data(residual, weights, leverage)
    assert bool(crit_mask[0]) and bool(crit_mask[2]) and bool(crit_mask[4])

    unmasked = unmask_pseudo_paired_gross_errors(
        H,
        residual,
        weights,
        leverage,
        normalized,
        crit_mask,
        z_values=z_vals,
    )
    assert unmasked.tolist() == [0]
    assert normalized[0] > 5.0
    assert normalized[2] == 0.0
    assert normalized[4] == 0.0


def test_inexact_bdr_newton_stop_only_fires_on_high_snr_outliers():
    """非精确牛顿-BDR 强迫项判据仅在局部步长平缓且存在高信噪比强粗差时触发，洁净噪声场恒不触发。"""
    rng = np.random.default_rng(77)
    w = np.full(200, 100.0, dtype=np.float64)
    r_clean = rng.normal(0.0, 0.12, size=200)
    assert (
        check_inexact_bdr_newton_stop(
            15,
            5.0e-3,
            1.0e-3,
            1.0e-4,
            50.0,
            r_clean,
            w,
            base_threshold=3.0,
        )
        is False
    )

    r_dirty = r_clean.copy()
    r_dirty[17] = 4.5  # sqrt(100)*4.5 = 45 >> 7.5 * sigma_bg (~12)
    assert (
        check_inexact_bdr_newton_stop(
            15,
            5.0e-3,
            1.0e-3,
            1.0e-4,
            2100.0,
            r_dirty,
            w,
            base_threshold=3.0,
        )
        is True
    )
    # 若步长仍处于宏观大步区，严禁过早截断
    assert (
        check_inexact_bdr_newton_stop(
            15,
            0.25,
            0.05,
            1.0e-4,
            2100.0,
            r_dirty,
            w,
            base_threshold=3.0,
        )
        is False
    )


def test_heat_bdr_terminal_projection_preserves_convergence_and_closes_zero_injection(tmp_path):
    """验证热网 BDR 结束时直接执行独立守恒流形投影，不丢弃平稳态收敛解并将纯零注入残差压至 < 1e-4。"""
    e_text = "\n".join(
        [
            "<HeatMedium>",
            "@ density heat_capacity ambient_temperature temperature flow_factor",
            "# 998.0 4.186 20.0 353.15 1.0",
            "</HeatMedium>",
            "<HeatNode>",
            "@ idx name pressure temperature supply_temperature return_temperature run_stat",
            "# 1 hn1 10.0 90.0 90.0 70.0 1",
            "# 2 hn2 8.5 89.0 89.0 70.0 1",
            "# 3 hn3 7.0 88.0 88.0 70.0 1",
            "</HeatNode>",
            "<HeatSource>",
            "@ idx name node supply_node return_node control_type pressure_set flow_set alpha flow_min flow_max supply_temperature run_stat",
            "# 1 hs1 1 - - PRESSURE 10.0 0.0 1.0 0.0 50.0 90.0 1",
            "</HeatSource>",
            "<HeatLoad>",
            "@ idx name node supply_node return_node mass_flow heat_power run_stat",
            "# 1 hl1 3 - - 1.5 50.0 1",
            "</HeatLoad>",
            "<HeatPipe>",
            "@ idx name i_node j_node conductance heat_loss run_stat",
            "# 1 hp1 1 2 15.0 1e-5 1",
            "# 2 hp2 2 3 15.0 1e-5 1",
            "</HeatPipe>",
        ]
    )
    e_file = tmp_path / "mini_heat.e"
    e_file.write_text(e_text + "\n", encoding="utf-8")
    net = load_heat_network_from_e_file(e_file)
    # 节点 2 为纯零注入汇流节点；叠加带噪声量测与 1 条强流量粗差
    meas = [
        Measurement(1, "m1", "HeatNode", "hn1", "PRESSURE", 100.0, True, 10.02, 0),
        Measurement(2, "m2", "HeatNode", "hn2", "PRESSURE", 100.0, True, 9.60, 0),
        Measurement(3, "m3", "HeatNode", "hn3", "PRESSURE", 100.0, True, 9.35, 0),
        Measurement(4, "m4", "HeatPipe", "hp1", "FLOW_FROM", 50.0, True, 1.52, 0),
        Measurement(5, "m5", "HeatPipe", "hp1", "FLOW_TO", 50.0, True, -12.0, 0),  # 强粗差点
        Measurement(6, "m6", "HeatPipe", "hp2", "FLOW_FROM", 50.0, True, 1.49, 0),
        Measurement(7, "m7", "HeatNode", "hn1", "TEMPERATURE", 25.0, True, 90.0, 0),
        Measurement(8, "m8", "HeatNode", "hn2", "TEMPERATURE", 25.0, True, 89.8, 0),
        Measurement(9, "m9", "HeatNode", "hn3", "TEMPERATURE", 25.0, True, 89.5, 0),
    ]
    se_params = StateEstimationParameters(
        tol=1e-5,
        max_iter=80,
        diff_step=1e-6,
        flat_start=True,
        bad_threshold=3.0,
        max_remove=None,
        targeted_pseudo_measurement_max=100,
        targeted_pseudo_measurement_redundancy_ratio=1.2,
        targeted_pseudo_measurement_step=1,
        voltage_floor=0.18,
        min_current_voltage=0.25,
        power_flow_tol=1e-6,
        power_flow_max_iter=50,
        power_flow_min_voltage=0.2,
    )
    est = HeatStateEstimator(net, measurements=meas, parameters=se_params, flat_start=True)
    est.prepare()
    res, removed = est.estimate_with_bad_data_removal(verbose=False)
    assert res.converged is True
    assert getattr(res, "_alm_skipped", False) is False
    assert any(it.measurement.idx == 5 for it in removed)
    _, flows, _ = est._flow_state_arrays(res.x, need_derivative=False)
    bal = np.asarray(net.incidence @ flows, dtype=np.float64)
    # 节点 2 (pos=1) 必须严格满足流量零注入守恒
    assert abs(float(bal[1])) <= 1.0e-4


def test_sublinear_sqrt_singularity_projection_avoids_reflection():
    """验证在 q = c*sign(dp)*sqrt(|dp| + eps) 次线性奇点处，流形投影不会因满步反射锁死而能精确闭合。"""
    eps = 1.0e-12
    c1, c2 = 20.0, 20.0
    z_target = np.array([10.0, 10.0, 9.998, 0.0], dtype=np.float64)
    w_base = np.array([1.5, 1.5, 1.5, 2.5e5], dtype=np.float64)
    eq_rows = np.array([3], dtype=np.intp)

    def _pipe_q(du: float, c: float) -> float:
        return float(c * np.sign(du) * (np.sqrt(abs(du) + eps) - np.sqrt(eps)))

    def _pipe_dq(du: float, c: float) -> float:
        return float(0.5 * c / np.sqrt(abs(du) + eps))

    def _eval_fn(xv: np.ndarray):
        q12 = _pipe_q(xv[0] - xv[1], c1)
        q23 = _pipe_q(xv[1] - xv[2], c2)
        ze = np.array([xv[0], xv[1], xv[2], q12 - q23], dtype=np.float64)
        return ze, z_target - ze

    def _jac_fn(xv: np.ndarray):
        g12 = _pipe_dq(xv[0] - xv[1], c1)
        g23 = _pipe_dq(xv[1] - xv[2], c2)
        data = np.array([1.0, 1.0, 1.0, g12, -(g12 + g23), g23], dtype=np.float64)
        rows = np.array([0, 1, 2, 3, 3, 3], dtype=np.int32)
        cols = np.array([0, 1, 2, 0, 1, 2], dtype=np.int32)
        return csr_matrix((data, (rows, cols)), shape=(4, 3))

    # 初值令 x0 - x1 = -1e-7（紧贴奇点且反向），产生 ~0.28 的流量守恒残差与 >3e4 的奇异切线斜率
    x0 = np.array([9.99960815, 9.99960825, 9.99940000], dtype=np.float64)
    ze0, r0 = _eval_fn(x0)
    assert abs(float(r0[3])) > 0.1
    _xp, _zep, rp, did_up, final_err = run_equilibrated_alm_manifold_projection(
        x0,
        ze0,
        r0,
        w_base,
        eq_rows,
        evaluate_fn=_eval_fn,
        jacobian_fn=_jac_fn,
        state_scales=np.full(3, 10.0, dtype=np.float64),
        tol_eq=1.0e-6,
        gamma=1.0e3,
        max_outer=6,
        max_inner=4,
    )
    assert did_up is True
    assert final_err <= 1.0e-6
    assert abs(float(rp[3])) <= 1.0e-6


def test_explicit_group_threshold_does_not_contaminate_calibrated_subbuckets():
    """显式物理分组下，高权微流膨胀桶不得通过组兜底循环覆盖已满足样本数的正常权值桶阈值。"""
    rng = np.random.default_rng(20261130)
    # 同属物理量组 group=2 (流量)：
    # 子桶 A (w=10.0, 60 条): 50 条正常背景 (~1.1) + 10 条真实粗差 (norm = 18 ~ 35)
    # 子桶 B (w=1e5,  50 条): 微流未收敛膨胀态 (norm ~ 8000 ~ 15000)
    # 子桶 C (w=0.2,   4 条): 样本不足 min_bucket_size=8 的稀疏桶 -> 应走组兜底
    norm_a = np.concatenate([np.abs(rng.normal(0.0, 1.05, size=50)), rng.uniform(18.0, 35.0, size=10)])
    w_a = np.full(60, 10.0, dtype=np.float64)
    norm_b = rng.uniform(8000.0, 15000.0, size=50)
    w_b = np.full(50, 1.0e5, dtype=np.float64)
    norm_c = np.array([2.0, 3.0, 4.0, 5.0], dtype=np.float64)
    w_c = np.full(4, 0.2, dtype=np.float64)

    norms = np.concatenate([norm_a, norm_b, norm_c])
    weights = np.concatenate([w_a, w_b, w_c])
    groups = np.full(norms.size, 2, dtype=np.int64)

    scalar_thr, row_thr = compute_adaptive_bad_threshold(
        3.0,
        norms.size,
        normalized=norms,
        weights=weights,
        group_ids=groups,
        min_bucket_size=8,
    )
    assert row_thr is not None
    # 子桶 A 已独立满额校准，其阈值必须保持在合理标度 (< 8.0)，10 条真实粗差必须 100% 检出！
    assert float(np.max(row_thr[:60])) < 8.0
    assert int(np.count_nonzero(norms[50:60] > row_thr[50:60])) == 10
    # 子桶 B 自身膨胀，阈值应上浮以抑制误删；稀疏子桶 C (<8) 走组兜底上浮
    assert float(np.min(row_thr[60:110])) > 1000.0
    assert float(np.min(row_thr[110:])) > scalar_thr


def test_incremental_alm_projection_immune_to_huge_background_objective():
    """当非等式量测背景目标高达 >1e11 时，逐元素增量拉格朗日判据仍能消除大数吃小数并精确闭合守恒。"""
    # row 0: 高背景常数残差 r=1e4, w=5e4 -> J_bg = 5e12 (双精度 ulp ~ 1e-3)
    # row 1, 2: x0, x1 轻先验
    # row 3: 零注入守恒 10*(x0 - x1) = 0
    z_target = np.array([1.0e4, 5.0, 4.98, 0.0], dtype=np.float64)
    w_base = np.array([5.0e4, 1.0, 1.0, 100.0], dtype=np.float64)
    eq_rows = np.array([3], dtype=np.intp)

    def _eval_fn(xv: np.ndarray):
        ze = np.array([0.0, xv[0], xv[1], 10.0 * (xv[0] - xv[1])], dtype=np.float64)
        return ze, z_target - ze

    def _jac_fn(_xv: np.ndarray):
        data = np.array([1.0, 1.0, 10.0, -10.0], dtype=np.float64)
        rows = np.array([1, 2, 3, 3], dtype=np.int32)
        cols = np.array([0, 1, 0, 1], dtype=np.int32)
        return csr_matrix((data, (rows, cols)), shape=(4, 2))

    x0 = np.array([5.0, 4.98], dtype=np.float64)
    ze0, r0 = _eval_fn(x0)
    _xp, _zep, rp, did_up, final_err = run_equilibrated_alm_manifold_projection(
        x0,
        ze0,
        r0,
        w_base,
        eq_rows,
        evaluate_fn=_eval_fn,
        jacobian_fn=_jac_fn,
        tol_eq=1.0e-7,
        gamma=5.0e3,
    )
    assert did_up is True
    assert final_err <= 1.0e-7
    assert abs(float(rp[3])) <= 1.0e-7


def test_inexact_bdr_stop_supports_per_unit_high_weights():
    """电力标幺制下真实电压测点权重达 2e7 (> 1e7) 时，非精确牛顿早停仍能正常识别强粗差信噪比。"""
    rng = np.random.default_rng(99)
    w = np.full(200, 2.0e7, dtype=np.float64)
    r = rng.normal(0.0, 2.0e-4, size=200)  # sqrt(2e7)*2e-4 ~ 0.89
    r[5] = 0.015  # sqrt(2e7)*0.015 ~ 67.1 >> 7.5 * sigma_bg
    assert (
        check_inexact_bdr_newton_stop(
            14,
            4.0e-3,
            8.0e-4,
            5.0e-4,
            4500.0,
            r,
            w,
            base_threshold=3.0,
        )
        is True
    )


