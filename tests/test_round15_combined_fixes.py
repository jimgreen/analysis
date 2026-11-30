"""第十五轮跨五档数量级（6 ~ 60,000 节点）及 R11~R14 合并验证集三维代码完善专项回归测试。"""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from secore.se_math import (
    check_inexact_bdr_newton_stop,
    check_residual_curvature_damping_stall,
    compute_adaptive_bad_threshold,
)


def test_terminal_solvers_have_no_hardcoded_max_iter_caps():
    """验证终轮精确求解与割线凸化路径严格遵守用户 max_iter，不存在 48/56/64/80 硬编码步数截断。"""
    ac_src = (ROOT / "secore" / "ac_se.py").read_text(encoding="utf-8")
    hyb_src = (ROOT / "secore" / "hybrid_se.py").read_text(encoding="utf-8")
    fl_src = (ROOT / "secore" / "fluid_se.py").read_text(encoding="utf-8")

    assert "fin_ac_cap = min(int(self.max_iter), 80)" not in ac_src
    assert "_max_iter_cap=min(int(self.max_iter), 48)" not in ac_src

    assert "fin_hyb_cap = min(int(self.max_iter), 80)" not in hyb_src
    assert "_max_iter_cap=min(int(self.max_iter), 48)" not in hyb_src

    assert "_max_iter_cap=min(int(self.max_iter), 56)" not in fl_src


def test_inexact_bdr_newton_stop_covers_small_and_low_weight_flow_channels():
    """验证 Eisenstat-Walker 非精确早停在中小网络（<150 实测）及低权重流量通道上安全生效，且洁净态恒不误停。"""
    rng = np.random.default_rng(20261501)
    n_p = 18
    n_f = 18
    weights = np.concatenate([np.full(n_p, 100.0), np.full(n_f, 0.04)])  # 压力高权 + 流量中低权 (sigma=5.0)
    clean_res = np.concatenate(
        [
            rng.normal(0.0, 0.10, size=n_p),
            rng.normal(0.0, 5.0, size=n_f),
        ]
    )
    # 洁净高斯态下，即使步长微弱也绝不早停
    assert not check_inexact_bdr_newton_stop(
        16,
        rel_max_dx=1.0e-3,
        rel_rms_dx=2.0e-4,
        obj_change=1.0e-5,
        current_obj=25.0,
        residual=clean_res,
        weights=weights,
        base_threshold=3.0,
        min_iter=10,
    )

    # 在低权重流量通道注入单点强粗差 (u_i = 0.2 * 95 = 19.0 >> 9.5 * sigma_bg)
    gross_res = clean_res.copy()
    gross_res[n_p + 3] = 95.0
    assert check_inexact_bdr_newton_stop(
        16,
        rel_max_dx=5.0e-3,
        rel_rms_dx=1.2e-3,
        obj_change=2.0e-4,
        current_obj=420.0,
        residual=gross_res,
        weights=weights,
        base_threshold=3.0,
        min_iter=10,
    )


def test_residual_curvature_damping_stall_detector():
    """验证终轮二阶负曲率阻尼停滞判据仅在确有极端残余离群点且长期阻尼慢爬时触发，良定洁净网络恒返回 False。"""
    rng = np.random.default_rng(20261502)
    n = 60
    weights = np.full(n, 25.0)
    clean_res = rng.normal(0.0, 0.22, size=n)

    # 无极端残余离群点时，即使带阻尼慢爬也不得提前退出纯二次迭代
    assert not check_residual_curvature_damping_stall(
        iteration=48,
        rel_max_dx=8.0e-3,
        tol=1.0e-6,
        step_damping=0.5,
        accepted_step=0.5,
        stall_streak=14,
        window_rel_obj_drop=3.0e-3,
        residual=clean_res,
        weights=weights,
        min_iter=32,
        min_streak=10,
    )

    # 存在受保护关键量测携带极端残余粗差 (u = 5 * 11 = 55) 且连续阻尼停滞时，精准返回 True 移交割线凸化
    outlier_res = clean_res.copy()
    outlier_res[7] = 11.0
    assert check_residual_curvature_damping_stall(
        iteration=38,
        rel_max_dx=8.0e-3,
        tol=1.0e-6,
        step_damping=0.25,
        accepted_step=0.5,
        stall_streak=12,
        window_rel_obj_drop=4.0e-3,
        residual=outlier_res,
        weights=weights,
        min_iter=32,
        min_streak=10,
    )
    # 低阻抗开关网负曲率引起未缩放线性步偏大 (rel_max_dx > 5.0) 但被线搜索深回溯压制时，同样不得漏检
    assert check_residual_curvature_damping_stall(
        iteration=38,
        rel_max_dx=12.5,
        tol=1.0e-6,
        step_damping=1.0e-3,
        accepted_step=0.03125,
        stall_streak=12,
        window_rel_obj_drop=3.5e-3,
        residual=outlier_res,
        weights=weights,
        min_iter=32,
        min_streak=10,
    )


def test_jacobian_induced_tail_cluster_envelope_protects_high_admittance_valves():
    """验证局部 8% 高导纳减压/微压差支路尾部簇 (Q95/Q50 >= 4.0) 获正交门限补偿，而常规导纳支路门限不变。"""
    rng = np.random.default_rng(20261503)
    n = 120
    weights = np.ones(n, dtype=np.float64)
    jac_norms = np.ones(n, dtype=np.float64)
    # 仅后 10 个测点（8.3%，即 Q92~Q100）为高导纳微压差支路，Q88 仍等于 1.0 (< 2.5)，但 Q95 = 25.0 (>= 4.0)
    jac_norms[-10:] = 25.0

    state_jitter_sigma = 0.35
    residuals = rng.normal(0.0, 1.0, size=n) + state_jitter_sigma * jac_norms * rng.normal(0.0, 1.0, size=n)
    residuals[-10:] = state_jitter_sigma * 25.0 * np.array([0.8, -1.1, 0.9, -0.7, 1.2, -1.0, 0.85, -0.95, 1.05, -0.9])
    normalized = np.abs(residuals) * np.sqrt(weights)
    groups = np.full(n, 2, dtype=np.int32)  # 率通道组

    eff_thr, per_row = compute_adaptive_bad_threshold(
        3.0,
        n,
        normalized=normalized,
        weights=weights,
        residual=residuals,
        active_mask=np.ones(n, dtype=bool),
        protected_mask=np.zeros(n, dtype=bool),
        critical_mask=np.zeros(n, dtype=bool),
        group_ids=groups,
        rate_group_ids=(2,),
        jacobian_row_norms=jac_norms,
    )
    assert per_row is not None
    # 常规支路 (nu=1.0 < 2.5 * med_nu) 严格不受尾部簇补偿影响，高导纳尾部簇支路门限显著抬升避免假阳性误删
    assert float(np.median(per_row[:-10])) <= eff_thr * 1.15
    assert float(np.min(per_row[-10:])) > eff_thr * 2.0
