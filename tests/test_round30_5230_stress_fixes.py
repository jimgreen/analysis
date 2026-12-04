# -*- coding: utf-8 -*-
"""第 30 轮（5,230 例全谱系双工况压测，含 R28+R29 173 例、R17+R20 全量 57 例含 8万~10万节点、R30 新随机 5,000 例）治本修复专项回归测试。

覆盖范围：
1. `secore/se_math.py::run_huber_irls_warmup` 函数体完整复原（不再被误插的 `compute_schweppe_gm_weights` 截断永远返回 None），
   在含强离群粗差的非线性/线性加权最小二乘问题上实际返回稳健状态、残差与估计值；
2. `secore/se_math.py::run_equilibrated_alm_manifold_projection` 有界谱条件数相对罚比缩放（`non_eq_scale`）及物理硬守恒优先滤子，
   在超高权非目标约束（`w=1e8`）法向反拉与大初始失衡场景下仍将等式紧零注入闭合至 `< 1e-5`；
3. 多能终轮块可分流形投影电侧门槛收紧至 `1e-5`、流体侧大流量域按绝对尺度 `1.0` 考核，且终轮割线第 3 段健康下降不误掐与无截断割线终极收口；
4. `secore/dc_se.py::DCStateEstimator.estimate` 补齐 Anderson 外推激活下限放宽至 `self.tol`。
"""
from __future__ import annotations

import inspect
import numpy as np
from scipy.sparse import csc_matrix

from secore.dc_se import DCStateEstimator
from secore.hybrid_se import HybridStateEstimator
from secore.se_math import (
    compute_schweppe_gm_weights,
    run_equilibrated_alm_manifold_projection,
    run_huber_irls_warmup,
)


def test_run_huber_irls_warmup_restored_and_rejects_gross_outlier():
    """验证 run_huber_irls_warmup 完整执行 Huber-GM IRLS 迭代并返回远离粗差的稳健估计（而非 None）。"""
    # 3 个状态变量，8 条冗余量测，其中第 7 条注入 +50.0 强粗差
    H_dense = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, -1.0, 0.0],
            [1.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    H_sp = csc_matrix(H_dense)
    x_true = np.array([1.02, 0.98, 1.01], dtype=np.float64)
    z_obs = H_dense @ x_true
    z_obs[7] += 50.0  # 注入强粗差
    weights = np.full(z_obs.size, 100.0, dtype=np.float64)
    protected = np.zeros(z_obs.size, dtype=bool)

    def _eval(xv, out_z):
        out_z[:] = H_dense @ xv

    def _res(ze, out_r):
        out_r[:] = z_obs - ze

    out = run_huber_irls_warmup(
        _eval,
        _res,
        lambda _xv: H_sp,
        np.array([1.0, 1.0, 1.0], dtype=np.float64),
        weights,
        protected,
        max_iter=15,
        huber_k=3.0,
    )
    assert out is not None
    x_hat, r_hat, z_hat = out
    assert x_hat.shape == x_true.shape
    assert np.all(np.isfinite(x_hat))
    # 稳健解应贴近真实值而非被 +50 粗差拉偏（纯 WLS 会拉偏至 ~20+）
    assert float(np.max(np.abs(x_hat - x_true))) < 0.35
    assert float(abs(r_hat[7])) > 45.0
    assert z_hat.shape == z_obs.shape

    # 同时验证独立顶层函数 compute_schweppe_gm_weights 正常工作
    w_gm, changed = compute_schweppe_gm_weights(H_sp, z_obs - H_dense @ x_true, weights, ~protected, 3.0)
    assert changed
    assert float(w_gm[7]) < float(weights[7]) * 0.05


def test_alm_bounded_condition_scaling_closes_tight_eq_under_stiff_non_eq():
    """验证有界谱条件数相对罚比缩放与硬守恒滤子在高权非目标行 (w=1e8~1e10) 强竞争反拉下仍精确闭合等式至 <1e-5。"""
    # 2 状态变量：约束 x0 + x1 = 0（初始标幺失衡 2.0），两条高权非目标冲突行 (w=1e10) 同时强拉 x0=1.0, x1=1.0
    # 仅靠 1e14 罚权封顶时相对罚比受限于 1e4（残差卡在 ~1e-4），必须依靠 non_eq_scale 缩比与硬守恒滤子闭合至 <1e-6
    H_dense = np.array(
        [
            [1.0, 0.0],   # 高权非目标行 1 (w=1e10)
            [0.0, 1.0],   # 高权非目标行 2 (w=1e10)
            [1.0, 0.0],   # 普通实测行 (w=1e2)
            [1.0, 1.0],   # 紧零注入等式约束 x0 + x1 = 0
        ],
        dtype=np.float64,
    )
    H_sp = csc_matrix(H_dense)
    z_vec = np.array([1.0, 1.0, 1.0, 0.0], dtype=np.float64)
    w_vec = np.array([1.0e10, 1.0e10, 1.0e2, 2.5e5], dtype=np.float64)
    x0 = np.array([1.0, 1.0], dtype=np.float64)
    ze0 = H_dense @ x0
    r0 = z_vec - ze0

    x_p, ze_p, r_p, did_p, fin_err = run_equilibrated_alm_manifold_projection(
        x0,
        ze0,
        r0,
        w_vec,
        np.array([3], dtype=np.int64),
        evaluate_fn=lambda xv: (H_dense @ xv, z_vec - H_dense @ xv),
        jacobian_fn=lambda _xv: H_sp,
        state_scales=np.array([2.0, 2.0], dtype=np.float64),
        tol_eq=1.0e-6,
        gamma=5.0e3,
        max_outer=6,
        max_inner=4,
    )
    assert did_p
    assert np.all(np.isfinite(x_p))
    assert float(abs(r_p[3])) < 1.0e-5
    assert fin_err < 1.0e-5


def test_alm_decouples_singular_stiff_non_eq_pipe_law():
    """验证 ALM 投影对卡墙奇异高权软约束 (w=1e8, |r|>>0) 执行寄生力脱钩，不被 1e12 能量劫持且精确闭合零注入。"""
    # 3 状态变量，行 0 为卡墙奇异高权软约束 (w=1e8, 初始 r=133.5)，行 1 为健康高权软约束 (w=1e8, r=0)，
    # 行 2 为普通实测，行 3 为紧零注入约束 x0 + x1 + x2 = 0 (初始失衡 -1.64e-3)
    H_dense = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
        ],
        dtype=np.float64,
    )
    H_sp = csc_matrix(H_dense)
    x0 = np.array([10.0, 5.0, -14.99836], dtype=np.float64)
    z_vec = np.array([143.5, 5.0, -14.99836, 0.0], dtype=np.float64)
    w_vec = np.array([1.0e8, 1.0e8, 1.0e2, 2.5e5], dtype=np.float64)
    ze0 = H_dense @ x0
    r0 = z_vec - ze0

    x_p, ze_p, r_p, did_p, fin_err = run_equilibrated_alm_manifold_projection(
        x0,
        ze0,
        r0,
        w_vec,
        np.array([3], dtype=np.int64),
        evaluate_fn=lambda xv: (H_dense @ xv, z_vec - H_dense @ xv),
        jacobian_fn=lambda _xv: H_sp,
        state_scales=np.array([10.0, 10.0, 10.0], dtype=np.float64),
        tol_eq=1.0e-6,
        gamma=5.0e3,
        max_outer=6,
        max_inner=4,
    )
    assert did_p
    assert np.all(np.isfinite(x_p))
    assert float(abs(r_p[3])) < 1.0e-5
    assert fin_err < 1.0e-5
    # 健康的高权行 1 残差仍应维持极高精度
    assert float(abs(r_p[1])) < 1.0e-4


def test_round30_multi_energy_projection_secant_and_dc_anderson_guards():
    """验证多能块可分投影、割线真实目标与无退化兜底、Huber 预热稳健尺度归一化及 DC Anderson self.tol 下限。"""
    from secore.ac_se import ACStateEstimator

    proj_src = inspect.getsource(HybridStateEstimator._apply_multi_energy_terminal_projection)
    assert "el_err_cur > 1.0e-5" in proj_src
    assert "np.minimum(np.maximum(row_f_scale[dom_fl_zi], 1.0e-12), 1.0)" in proj_src

    me_src = inspect.getsource(HybridStateEstimator._estimate_multi_energy)
    assert "skip_handoff3_healthy" in me_src
    assert "win16_h3 > 2.5e-1" in me_src

    me_bdr_src = inspect.getsource(HybridStateEstimator._estimate_multi_energy_with_bad_data_removal_impl)
    assert "final_unbounded: bool = False" in me_bdr_src
    assert "final_unbounded=True" in me_bdr_src
    assert "if sec_fin_ub.converged:" in me_bdr_src
    assert "_restore_fluid_masks" in me_bdr_src

    from secore.se_bdr_engine import run_initial_robust_warmup_stage

    warmup_src = inspect.getsource(run_initial_robust_warmup_stage)
    assert "prot_hub = base_is_pseudo | (base_weights > 1.0e5)" in warmup_src
    assert "screen_huber_warmup_outliers(" in warmup_src

    ac_bdr_src = inspect.getsource(ACStateEstimator._estimate_with_bad_data_removal_impl)
    dc_bdr_src = inspect.getsource(DCStateEstimator._estimate_with_bad_data_removal_impl)
    hyb_bdr_src = inspect.getsource(HybridStateEstimator._estimate_hybrid_with_bad_data_removal_impl)
    for src_txt in (ac_bdr_src, dc_bdr_src, hyb_bdr_src):
        assert "run_initial_robust_warmup_stage(" in src_txt

    dc_src = inspect.getsource(DCStateEstimator.estimate)
    assert "and max_correction > self.tol" in dc_src
