"""第 38 轮 4,000 基准断面五大异常维度数学治本修复专项回归单测。"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from scipy.sparse import csr_matrix

from secore.se_bdr_engine import run_transactional_post_bdr_re_inclusion
from secore.se_math import (
    apply_ac_jacobian_potential_to_flow_envelope,
    compute_adaptive_bad_threshold,
    run_equilibrated_alm_manifold_projection,
)


def test_underscaled_extreme_spike_threshold_floor_self_consistent():
    """欠标定 extreme_spike 写入门限不得跌穿 0.95 * tau_nom_floor（消灭 0.026 级伪小数）。"""
    rng = np.random.default_rng(2026)
    n = 120
    # 构造极低噪（sigma ~ 0.01）桶 + 2 个大幅相对偏离孤峰
    res = rng.normal(0.0, 0.005, size=n)
    w = np.full(n, 2.0, dtype=np.float64)
    z_est = np.full(n, 1.0, dtype=np.float64)
    res[0] = 0.80
    res[1] = -0.65
    z_val = z_est + res
    lev = np.full(n, 0.1 / 2.0, dtype=np.float64)  # S_ii = 0.9
    norm = np.sqrt(w) * np.abs(res) / np.sqrt(1.0 - w * lev)
    gids = np.full(n, 12, dtype=np.int64)
    tau_s, per_row = compute_adaptive_bad_threshold(
        3.0,
        n,
        normalized=norm,
        weights=w,
        residual=res,
        leverage=lev,
        group_ids=gids,
        z_values=z_val,
        z_est=z_est,
    )
    assert tau_s >= 3.0
    assert per_row is not None
    # tau_nom_floor = max(0.45, 0.15 * 3.0) = 0.45 -> 下界 >= 0.95 * 0.45 = 0.4275
    assert float(np.min(per_row)) >= 0.4275 - 1.0e-12
    # 两个真实大粗差仍被稳定检出
    assert norm[0] > per_row[0] and norm[1] > per_row[1]


def test_ac_potential_to_flow_jacobian_error_propagation_on_underscaled_rate():
    """一阶高斯误差传播定律：低阻抗高导纳支路在欠标定率通道上按 ||H_{e,V}||*sigma_V 精确抬升门限。"""
    n_v = 20
    n_r = 20
    n_tot = n_v + n_r
    # 前 20 行电压测点（单位矩阵），后 20 行率测点（第 20 行低阻抗导纳 500，其余常规导纳 2）
    rows_h = list(range(n_v))
    cols_h = list(range(n_v))
    vals_h = [1.0] * n_v
    for k in range(n_r):
        rows_h.append(n_v + k)
        cols_h.append(k)
        vals_h.append(500.0 if k == 0 else 2.0)
    H = csr_matrix((vals_h, (rows_h, cols_h)), shape=(n_tot, n_v))

    # 电压通道背景处于常规标称噪声水平 (sigma_v ~ 0.02 p.u., s_v_bg >= 0.15)，但率通道被欠标定缩紧至 0.45
    rng = np.random.default_rng(7)
    res = np.zeros(n_tot, dtype=np.float64)
    res[:n_v] = rng.normal(0.0, 0.02, size=n_v)
    res[n_v:] = rng.normal(0.0, 0.01, size=n_r)
    w = np.concatenate([np.full(n_v, 100.0), np.full(n_r, 2.0)])
    norm = np.sqrt(w) * np.abs(res)
    per_row = np.full(n_tot, 4.0, dtype=np.float64)
    per_row[n_v:] = 0.45  # 模拟欠标定缩紧的率通道

    out = apply_ac_jacobian_potential_to_flow_envelope(
        per_row,
        4.0,
        H,
        ac_v_mask=np.arange(n_tot) < n_v,
        ac_rate_rows=np.arange(n_v, n_tot, dtype=np.intp),
        v_state_cols=np.arange(n_v, dtype=np.intp),
        theta_state_cols=None,
        residual=res,
        normalized=norm,
        weights=w,
        z_values=np.ones(n_tot),
        z_est=np.ones(n_tot) - res,
        leverage=np.full(n_tot, 0.05) / w,
    )
    assert out is not None
    # 低阻抗支路 row 20 (||H||=500, sigma_v~0.02) 门限被精确抬升至 eff_threshold=4.0
    assert float(out[n_v]) >= 3.5
    # 常规支路 row 21 (||H||=2) 抬升显著低于低阻抗支路
    assert float(out[n_v + 1]) < float(out[n_v]) - 1.0


def test_small_sample_potential_smearing_antimasking():
    """小样本势场被少数极端电压坏数据拓扑涂抹时，75% 崩溃点 Q25 证伪涂抹并释放顶峰坏数据。"""
    n = 30
    # 模拟 30 节点电网：前 10 个点正常低残差 (0.2~0.5)，中间 18 个点受拓扑涂抹 (2.0~4.5)，2 个强粗差 (8.6, 6.8)
    norm = np.concatenate(
        [
            np.linspace(0.15, 0.45, 10),
            np.linspace(2.2, 4.5, 18),
            np.array([6.8, 8.65]),
        ]
    )
    w = np.full(n, 1000.0, dtype=np.float64)
    res = norm / np.sqrt(w)
    res[-1] = -0.15  # 严重电压塌陷 (15% 相对偏离)
    z_est = np.full(n, 1.0, dtype=np.float64)
    z_est[-1] = 0.58
    z_val = z_est + res
    lev = np.full(n, 0.0005, dtype=np.float64)
    gids = np.full(n, 11, dtype=np.int64)

    _, per_row = compute_adaptive_bad_threshold(
        3.0,
        n,
        normalized=norm,
        weights=w,
        residual=res,
        leverage=lev,
        group_ids=gids,
        z_values=z_val,
        z_est=z_est,
    )
    assert per_row is not None
    # 顶峰真实强粗差 (norm=8.65, 电压相对偏离 > 12%) 不得被涂抹抬高的 MAD 门限掩蔽
    assert norm[-1] > float(per_row[-1])


def test_reinclusion_frozen_threshold_does_not_block_healthy_rows_below_tau():
    """终解重纳入：膨胀桶冻结门限继续防坏点回流，而历史瞬态极小缩紧门限不得封杀健康点。"""
    w = np.array([2.0, 2.0, 2.0], dtype=np.float64)
    z = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    res_base = SimpleNamespace(converged=True, x=np.array([1.0]), objective=1.0)

    def eval_res(_x):
        # row 0 终解 u = sqrt(2)*0.5 = 0.707（健康点）
        return np.array([0.5, 0.0, 0.0], dtype=np.float64)

    def run_trial(_sub_rows):
        return SimpleNamespace(converged=True, x=np.array([1.0]), objective=1.25, residual=np.array([0.5, 0.0, 0.0]))

    # 模拟中间轮次瞬态冻结门限 0.05，而终解稳态门限已恢复至 4.0
    ok, _, ra_pos, ra_rows = run_transactional_post_bdr_re_inclusion(
        res_base,
        [0],
        orig_weights=w,
        orig_z=z,
        base_threshold=4.0,
        eval_z_post_fn=None,
        eval_residual_fn=eval_res,
        run_trial_fn=run_trial,
        extract_trial_residuals_fn=lambda tr, rr: tr.residual[rr],
        row_thresholds=np.array([4.0, 4.0, 4.0]),
        removed_row_thresholds={0: 0.05},
    )
    assert ok is True
    assert ra_rows == [0] and ra_pos == [0]


def test_alm_filter_rejects_pipe_law_explosion_when_eq_already_tiny():
    """ALM 投影滤子在初始等式违背已极小 (<= 5e-5) 时，拒绝以撕裂高权本构 PIPE_LAW 为代价的破坏性投影。"""
    # 2 状态变量：row 0 为等式 (FLOW_BALANCE)，row 1 为高权 PIPE_LAW (w=1e8)，row 2 为常规量测
    # 构造非线性耦合使把 row 0 从 1e-5 压到 0 时必须把 row 1 撕裂至 1e-2 (contrib = 1e4)
    x0 = np.array([0.0, 0.0], dtype=np.float64)
    w = np.array([5.0e4, 1.0e8, 1.0], dtype=np.float64)

    def eval_fn(x):
        # r0 = 1e-5 - x[0]; r1 = 1e3 * x[0] (强冲突本构); r2 = x[1]
        ze = np.array([x[0], -1.0e3 * x[0], x[1]], dtype=np.float64)
        z = np.array([1.0e-5, 0.0, 0.0], dtype=np.float64)
        return ze, z - ze

    def jac_fn(_x):
        return csr_matrix(np.array([[1.0, 0.0], [-1.0e3, 0.0], [0.0, 1.0]], dtype=np.float64))

    ze0, r0 = eval_fn(x0)
    _, _, r_out, _, _ = run_equilibrated_alm_manifold_projection(
        x0,
        ze0,
        r0,
        w,
        np.array([0], dtype=np.int64),
        evaluate_fn=eval_fn,
        jacobian_fn=jac_fn,
        tol_eq=1.0e-7,
    )
    # 无论是否微调，高权 PIPE_LAW 能量严禁因压榨 1e-5 等式残差而被撕裂暴涨 (> 50.0)
    assert float(w[1] * r_out[1] * r_out[1]) <= 50.0
