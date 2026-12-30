# -*- coding: utf-8 -*-
"""多能流高可靠潮流统一对比基线求解器（与 ME-ESPR-Newton 共享完全一致的物理方程与残差判据）。

涵盖 7 种多能流潮流求解算法：
1. NR-Unified      : 经典统一多能流全步牛顿法（Martinez-Mares 2012 / Liu 2016）
2. Seq-Decoupled   : 顺序解耦交替迭代法（电侧与各流体域逐块交替求解，Liu 2016 / Pan 2016）
3. NR-Damped       : 带单调回溯阻尼的统一多能牛顿法（无物理预热、无 Ruiz 均衡）
4. CN-RK4          : 连续牛顿 4 阶 Runge-Kutta 多能扩展（Milano 2009）
5. LM-Normal       : 经典正规方程 (J^T J + mu I) Levenberg-Marquardt
6. CPF-ME          : 多能协同物理连续同伦延拓法
7. ME-ESPR-Newton  : 本文提出（多能预热 + Ruiz 均衡 + 非单调大踏步/VP/Shamanskii + 2步精修 + SQD-LM/SOC）
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Dict, Optional, Tuple
import warnings

import numpy as np
from scipy.sparse import csc_matrix, eye as speye
from scipy.sparse.linalg import MatrixRankWarning, splu, spsolve

from lfcore.multi_energy_ill_solver import (
    MEESPRConfig,
    MultiEnergyLoadScaler,
    _apply_me_controls,
    _build_masks,
    _check_multi_energy_physical_valid,
    _collect_me_controls,
    _compute_control_jacobian_Bu,
    _compute_row_scaling_and_fp_floor,
    _get_kw_to_pu_scale,
    _is_me_converged,
    _project_multi_energy_state,
    _run_me_adaptive_physical_homotopy,
    run_me_espr_newton,
    screen_multi_energy_solvability,
)


@dataclass
class MESolverRunResult:
    algorithm: str
    converged: bool
    iterations: int
    factorizations: int
    elapsed_ms: float
    residual_inf: float
    eq_residual_inf: float
    stage_used: str = ""
    failure_reason: str = ""


def _eval_me_conv(calc, x: np.ndarray, F: np.ndarray, row_inv: np.ndarray, fp_floor: np.ndarray, tol: float, t_mask: np.ndarray, h_mask: np.ndarray, kw_pu: float) -> Tuple[bool, float, float]:
    raw_inf = float(np.linalg.norm(F, np.inf)) if F.size else 0.0
    eq_inf = float(np.linalg.norm(F * row_inv, np.inf)) if F.size else 0.0
    ok = _is_me_converged(
        F, tol, row_inv_scale=row_inv,
        thermal_kw_mask=t_mask, fluid_hyd_mask=h_mask,
        kw_to_pu_scale=kw_pu, row_fp_floor=fp_floor,
    ) and _check_multi_energy_physical_valid(calc, x)
    return ok, raw_inf, eq_inf


def solve_nr_unified(calc, x0: np.ndarray, *, tol: float = 1e-8, max_iter: int = 40) -> MESolverRunResult:
    """基线 1：经典统一多能流全步牛顿法（无预热、无均衡、无回溯线搜索）。"""
    t0 = time.perf_counter()
    x = np.asarray(x0, dtype=np.float64).copy()
    _, _, t_m, h_m = _build_masks(calc)
    kw_pu = _get_kw_to_pu_scale(calc)
    facs = 0
    iters = 0
    row_inv = np.ones_like(x)
    fp_floor = np.zeros_like(x)
    raw_inf = eq_inf = np.inf

    for it in range(max_iter):
        iters = it + 1
        F, J = calc._build_newton_system(x, return_jacobian=True, jacobian_format="csc")
        F = np.asarray(F, dtype=np.float64).copy()
        row_inv, fp_floor = _compute_row_scaling_and_fp_floor(J, x, h_m, tol)
        ok, raw_inf, eq_inf = _eval_me_conv(calc, x, F, row_inv, fp_floor, tol, t_m, h_m, kw_pu)
        if ok:
            return MESolverRunResult("NR-Unified", True, iters - 1, facs, (time.perf_counter() - t0) * 1000.0, raw_inf, eq_inf, "nr_unified")
        if not np.isfinite(eq_inf) or eq_inf > 1e8:
            return MESolverRunResult("NR-Unified", False, iters, facs, (time.perf_counter() - t0) * 1000.0, raw_inf, eq_inf, "diverged", "diverged")
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", MatrixRankWarning)
                dx = np.asarray(spsolve(J, -F), dtype=np.float64)
                facs += 1
        except Exception as exc:
            return MESolverRunResult("NR-Unified", False, iters, facs, (time.perf_counter() - t0) * 1000.0, raw_inf, eq_inf, "singular", str(exc))
        if not np.all(np.isfinite(dx)):
            return MESolverRunResult("NR-Unified", False, iters, facs, (time.perf_counter() - t0) * 1000.0, raw_inf, eq_inf, "nonfinite", "non-finite step")
        x = _project_multi_energy_state(calc, x + dx)

    return MESolverRunResult("NR-Unified", False, iters, facs, (time.perf_counter() - t0) * 1000.0, raw_inf, eq_inf, "max_iter", "max_iter")


def solve_seq_decoupled(calc, x0: np.ndarray, *, tol: float = 1e-8, max_outer: int = 25) -> MESolverRunResult:
    """基线 2：多能流顺序解耦交替迭代法（Gauss-Seidel 分块更新电侧、各流体域与耦合变量）。"""
    t0 = time.perf_counter()
    x = _project_multi_energy_state(calc, x0)
    _, _, t_m, h_m = _build_masks(calc)
    kw_pu = _get_kw_to_pu_scale(calc)
    facs = 0
    iters = 0

    blocks = []
    if calc.electric_vars > 0:
        blocks.append(slice(0, int(calc.electric_vars)))
    for fn in calc.fluid_calcs:
        sl = calc.fluid_state_slices[fn]
        if sl.stop > sl.start:
            blocks.append(sl)
    cpl_sl = calc.energy_coupling_state_slice
    if cpl_sl.stop > cpl_sl.start:
        blocks.append(cpl_sl)

    raw_inf = eq_inf = np.inf
    for it in range(max_outer):
        iters = it + 1
        F, J = calc._build_newton_system(x, return_jacobian=True, jacobian_format="csc")
        F = np.asarray(F, dtype=np.float64).copy()
        row_inv, fp_floor = _compute_row_scaling_and_fp_floor(J, x, h_m, tol)
        ok, raw_inf, eq_inf = _eval_me_conv(calc, x, F, row_inv, fp_floor, tol, t_m, h_m, kw_pu)
        if ok:
            return MESolverRunResult("Seq-Decoupled", True, iters - 1, facs, (time.perf_counter() - t0) * 1000.0, raw_inf, eq_inf, "seq_decoupled")
        if not np.isfinite(eq_inf) or eq_inf > 1e8:
            return MESolverRunResult("Seq-Decoupled", False, iters, facs, (time.perf_counter() - t0) * 1000.0, raw_inf, eq_inf, "diverged", "diverged")

        # 逐物理子域高斯-赛德尔单步块牛顿更新（首块复用外层 J，后续块按更新后状态重算）
        J_cur_csr = J.tocsr()
        F_cur = F
        for b_idx, sl in enumerate(blocks):
            if b_idx > 0:
                F_b, J_b = calc._build_newton_system(x, return_jacobian=True, jacobian_format="csr")
                F_cur = np.asarray(F_b, dtype=np.float64)
                J_cur_csr = J_b
            F_sub = F_cur[sl]
            if F_sub.size == 0 or float(np.linalg.norm(F_sub, np.inf)) < tol * 0.5:
                continue
            J_sub = J_cur_csr[sl, sl].tocsc()
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", MatrixRankWarning)
                    dx_sub = np.asarray(spsolve(J_sub, -F_sub), dtype=np.float64)
                    facs += 1
            except Exception:
                continue
            if not np.all(np.isfinite(dx_sub)):
                continue
            alp = 1.0
            n_old = float(np.linalg.norm(F_sub))
            for _ls in range(5):
                x_try = x.copy()
                x_try[sl] = x[sl] + alp * dx_sub
                x_try = _project_multi_energy_state(calc, x_try)
                F_try, _ = calc._build_newton_system(x_try, return_jacobian=False)
                if np.all(np.isfinite(F_try[sl])) and float(np.linalg.norm(F_try[sl])) < n_old:
                    x = x_try
                    break
                alp *= 0.5

    return MESolverRunResult("Seq-Decoupled", False, iters, facs, (time.perf_counter() - t0) * 1000.0, raw_inf, eq_inf, "max_iter", "max_outer")


def solve_nr_damped(calc, x0: np.ndarray, *, tol: float = 1e-8, max_iter: int = 45) -> MESolverRunResult:
    """基线 3：常规单调回溯阻尼统一多能牛顿法（无预热、无 Ruiz 均衡、无热力投影）。"""
    t0 = time.perf_counter()
    x = _project_multi_energy_state(calc, x0)
    _, _, t_m, h_m = _build_masks(calc)
    kw_pu = _get_kw_to_pu_scale(calc)
    facs = 0
    iters = 0
    raw_inf = eq_inf = np.inf

    for it in range(max_iter):
        iters = it + 1
        F, J = calc._build_newton_system(x, return_jacobian=True, jacobian_format="csc")
        F = np.asarray(F, dtype=np.float64).copy()
        row_inv, fp_floor = _compute_row_scaling_and_fp_floor(J, x, h_m, tol)
        ok, raw_inf, eq_inf = _eval_me_conv(calc, x, F, row_inv, fp_floor, tol, t_m, h_m, kw_pu)
        if ok:
            return MESolverRunResult("NR-Damped", True, iters - 1, facs, (time.perf_counter() - t0) * 1000.0, raw_inf, eq_inf, "nr_damped")
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", MatrixRankWarning)
                dx = np.asarray(spsolve(J, -F), dtype=np.float64)
                facs += 1
        except Exception as exc:
            return MESolverRunResult("NR-Damped", False, iters, facs, (time.perf_counter() - t0) * 1000.0, raw_inf, eq_inf, "singular", str(exc))
        if not np.all(np.isfinite(dx)):
            return MESolverRunResult("NR-Damped", False, iters, facs, (time.perf_counter() - t0) * 1000.0, raw_inf, eq_inf, "nonfinite", "nonfinite")

        m_old = float(np.linalg.norm(F * row_inv))
        acc = False
        alp = 1.0
        for _ls in range(14):
            cand = _project_multi_energy_state(calc, x + alp * dx)
            Fc, _ = calc._build_newton_system(cand, return_jacobian=False)
            mc = float(np.linalg.norm(np.asarray(Fc, dtype=np.float64) * row_inv))
            if np.isfinite(mc) and mc < m_old:
                x = cand
                acc = True
                break
            alp *= 0.5
        if not acc:
            return MESolverRunResult("NR-Damped", False, iters, facs, (time.perf_counter() - t0) * 1000.0, raw_inf, eq_inf, "ls_stall", "line search stall")

    return MESolverRunResult("NR-Damped", False, iters, facs, (time.perf_counter() - t0) * 1000.0, raw_inf, eq_inf, "max_iter", "max_iter")


def solve_cn_rk4(calc, x0: np.ndarray, *, tol: float = 1e-8, max_iter: int = 25) -> MESolverRunResult:
    """基线 4：连续牛顿 4 阶 Runge-Kutta 多能流扩展（Milano 2009）。"""
    t0 = time.perf_counter()
    x = _project_multi_energy_state(calc, x0)
    _, _, t_m, h_m = _build_masks(calc)
    kw_pu = _get_kw_to_pu_scale(calc)
    facs = 0
    iters = 0
    dt = 0.65
    raw_inf = eq_inf = np.inf

    def _solve_step(Fv: np.ndarray, Jv) -> Optional[np.ndarray]:
        nonlocal facs
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", MatrixRankWarning)
                kv = np.asarray(spsolve(Jv, -np.asarray(Fv, dtype=np.float64)), dtype=np.float64)
                facs += 1
            return kv if np.all(np.isfinite(kv)) else None
        except Exception:
            return None

    def _rhs(xv: np.ndarray) -> Optional[np.ndarray]:
        Fv, Jv = calc._build_newton_system(xv, return_jacobian=True, jacobian_format="csc")
        return _solve_step(Fv, Jv)

    for it in range(max_iter):
        iters = it + 1
        F, J = calc._build_newton_system(x, return_jacobian=True, jacobian_format="csc")
        F = np.asarray(F, dtype=np.float64).copy()
        row_inv, fp_floor = _compute_row_scaling_and_fp_floor(J, x, h_m, tol)
        ok, raw_inf, eq_inf = _eval_me_conv(calc, x, F, row_inv, fp_floor, tol, t_m, h_m, kw_pu)
        if ok:
            return MESolverRunResult("CN-RK4", True, iters - 1, facs, (time.perf_counter() - t0) * 1000.0, raw_inf, eq_inf, "cn_rk4")

        k1 = _solve_step(F, J)
        if k1 is None:
            return MESolverRunResult("CN-RK4", False, iters, facs, (time.perf_counter() - t0) * 1000.0, raw_inf, eq_inf, "singular", "k1 fail")
        x2 = _project_multi_energy_state(calc, x + 0.5 * dt * k1)
        k2 = _rhs(x2)
        if k2 is None:
            dt *= 0.5
            continue
        x3 = _project_multi_energy_state(calc, x + 0.5 * dt * k2)
        k3 = _rhs(x3)
        if k3 is None:
            dt *= 0.5
            continue
        x4 = _project_multi_energy_state(calc, x + dt * k3)
        k4 = _rhs(x4)
        if k4 is None:
            dt *= 0.5
            continue

        x_new = _project_multi_energy_state(calc, x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4))
        Fn, _ = calc._build_newton_system(x_new, return_jacobian=False)
        en_old = float(np.linalg.norm(F * row_inv))
        en_new = float(np.linalg.norm(np.asarray(Fn, dtype=np.float64) * row_inv))
        if np.isfinite(en_new) and en_new < en_old * 1.05:
            x = x_new
            dt = min(1.0, dt * 1.25)
        else:
            dt *= 0.5
            if dt < 1e-3:
                return MESolverRunResult("CN-RK4", False, iters, facs, (time.perf_counter() - t0) * 1000.0, raw_inf, eq_inf, "dt_min", "dt underflow")

    return MESolverRunResult("CN-RK4", False, iters, facs, (time.perf_counter() - t0) * 1000.0, raw_inf, eq_inf, "max_iter", "max_iter")


def solve_lm_normal(calc, x0: np.ndarray, *, tol: float = 1e-8, max_iter: int = 55) -> MESolverRunResult:
    """基线 5：正规方程 (J^T J + mu I) 多能 Levenberg-Marquardt（行缩放，不免平方化）。"""
    t0 = time.perf_counter()
    x = _project_multi_energy_state(calc, x0)
    n = x.size
    _, _, t_m, h_m = _build_masks(calc)
    kw_pu = _get_kw_to_pu_scale(calc)
    facs = 0
    iters = 0
    mu = 1e-3
    nu = 2.0
    raw_inf = eq_inf = np.inf
    In = speye(n, format="csc")

    for it in range(max_iter):
        iters = it + 1
        F, J = calc._build_newton_system(x, return_jacobian=True, jacobian_format="csc")
        F = np.asarray(F, dtype=np.float64).copy()
        row_inv, fp_floor = _compute_row_scaling_and_fp_floor(J, x, h_m, tol)
        ok, raw_inf, eq_inf = _eval_me_conv(calc, x, F, row_inv, fp_floor, tol, t_m, h_m, kw_pu)
        if ok:
            return MESolverRunResult("LM-Normal", True, iters - 1, facs, (time.perf_counter() - t0) * 1000.0, raw_inf, eq_inf, "lm_normal")

        # 仅按行范数缩放，构造显式正规方程 J_r^T J_r + mu I
        J_r = J.copy()
        if J_r.nnz:
            J_r.data *= row_inv[J_r.indices]
        f_r = F * row_inv
        phi_cur = 0.5 * float(np.dot(f_r, f_r))
        JTJ = (J_r.T @ J_r).tocsc()
        g = np.asarray(J_r.T @ f_r, dtype=np.float64)

        acc = False
        for _tr in range(8):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", MatrixRankWarning)
                    dx = np.asarray(spsolve(JTJ + mu * In, -g), dtype=np.float64)
                    facs += 1
            except Exception:
                mu = min(mu * 10.0, 1e8)
                continue
            if not np.all(np.isfinite(dx)):
                mu = min(mu * 10.0, 1e8)
                continue
            cand = _project_multi_energy_state(calc, x + dx)
            Fc, _ = calc._build_newton_system(cand, return_jacobian=False)
            f_rc = np.asarray(Fc, dtype=np.float64) * row_inv
            phi_c = 0.5 * float(np.dot(f_rc, f_rc))
            if np.isfinite(phi_c) and phi_c < phi_cur:
                pred = 0.5 * float(np.dot(dx, mu * dx - g))
                rho = (phi_cur - phi_c) / max(pred, 1e-18)
                x = cand
                mu = max(1e-11, mu * max(1.0 / 3.0, 1.0 - (2.0 * rho - 1.0) ** 3))
                nu = 2.0
                acc = True
                break
            mu = min(1e8, mu * nu)
            nu = min(nu * 2.0, 64.0)
        if not acc:
            return MESolverRunResult("LM-Normal", False, iters, facs, (time.perf_counter() - t0) * 1000.0, raw_inf, eq_inf, "stalled", "lm stall")

    return MESolverRunResult("LM-Normal", False, iters, facs, (time.perf_counter() - t0) * 1000.0, raw_inf, eq_inf, "max_iter", "max_iter")


def solve_cpf_me(calc, x0: np.ndarray, *, tol: float = 1e-8) -> MESolverRunResult:
    """基线 6：统一多能流连续物理同伦延拓法（全程从轻载 t=0.15 推至 t=1.0）。"""
    t0 = time.perf_counter()
    cfg = MEESPRConfig(tol=tol, max_homotopy_steps=30)
    ok, _x, _F, raw_inf, eq_inf, iters, facs, h_stat, _tmax = _run_me_adaptive_physical_homotopy(
        calc, x0, cfg, max_steps=30
    )
    return MESolverRunResult(
        "CPF-ME",
        bool(ok),
        int(iters),
        int(facs),
        (time.perf_counter() - t0) * 1000.0,
        float(raw_inf),
        float(eq_inf),
        h_stat,
        ("" if ok else h_stat),
    )


def solve_me_espr(calc, x0: np.ndarray, *, tol: float = 1e-8, config: Optional[MEESPRConfig] = None) -> MESolverRunResult:
    """本文提出：ME-ESPR-Newton 高可靠多能流求解器。"""
    ok, _x, _F, raw_inf, diag = run_me_espr_newton(calc, x0, tol=tol, config=config)
    return MESolverRunResult(
        "ME-ESPR-Newton",
        bool(ok),
        int(diag.iterations),
        int(diag.factorizations),
        float(diag.elapsed_ms),
        float(raw_inf),
        float(diag.eq_residual_inf),
        diag.stage_used,
        diag.failure_reason,
    )


def run_uniform_me_shedding_baseline(calc, x0: np.ndarray, *, tol: float = 1e-8) -> dict:
    """恢复基线 A：全多能等比例均匀切负荷二分恢复（不调动柔性设备与跨能域替代）。"""
    t0 = time.perf_counter()
    ctrls, snapshot = _collect_me_controls(calc)
    m = len(ctrls)
    is_shed = np.array([c.is_shed for c in ctrls], dtype=bool)
    u_hi = np.array([c.u_hi for c in ctrls], dtype=np.float64)
    mw_fac = np.array([c.mw_equiv_factor for c in ctrls], dtype=np.float64)
    cfg_ck = MEESPRConfig(tol=tol, max_iter_damped=18, max_iter_sqd_lm=18, use_homotopy=False)

    try:
        lo, hi = 0.0, 1.0
        best_r = None
        best_x = x0
        # 先验证 100% 上限（所有负荷切至 85% 上限）可解
        u_max = np.where(is_shed, u_hi, 0.0)
        _apply_me_controls(calc, ctrls, snapshot, u_max)
        ok_hi, x_hi, _, _, _ = run_me_espr_newton(calc, x0, tol=tol, config=cfg_ck)
        if not ok_hi:
            return {"restored": False, "eq_shed_mw": float("nan"), "post_nr_ok": False, "post_nr_iters": 0, "elapsed_ms": (time.perf_counter() - t0) * 1000.0}
        best_r = 1.0
        best_x = x_hi
        for _ in range(9):
            mid = 0.5 * (lo + hi)
            u_m = np.where(is_shed, mid * u_hi, 0.0)
            _apply_me_controls(calc, ctrls, snapshot, u_m)
            ok_m, x_m, _, _, _ = run_me_espr_newton(calc, best_x, tol=tol, config=cfg_ck)
            if ok_m:
                hi = mid
                best_r = mid
                best_x = x_m
            else:
                lo = mid
        r_use = min(1.0, best_r * 1.04)
        u_fin = np.where(is_shed, r_use * u_hi, 0.0)
        _apply_me_controls(calc, ctrls, snapshot, u_fin)
        nr_res = solve_nr_damped(calc, x0, tol=tol, max_iter=30)
        eq_shed = float(np.sum(u_fin[is_shed] * mw_fac[is_shed]))
        return {
            "restored": True,
            "eq_shed_mw": eq_shed,
            "shed_ratio_pct": r_use * 85.0,
            "post_nr_ok": bool(nr_res.converged),
            "post_nr_iters": int(nr_res.iterations),
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
        }
    finally:
        _apply_me_controls(calc, ctrls, snapshot, np.zeros(m, dtype=np.float64))


def run_single_step_sens_baseline(calc, x0: np.ndarray, *, tol: float = 1e-8) -> dict:
    """恢复基线 B：Overbye 风格单步线性边界法向切负荷（仅靠边界法向一阶线性投影，无 VSC/跨能域替代）。"""
    t0 = time.perf_counter()
    scr = screen_multi_energy_solvability(calc, x0, tol=tol, enable_homotopy_verify=False)
    if scr.closest_state is None or scr.boundary_normal is None:
        return {"restored": False, "eq_shed_mw": float("nan"), "post_nr_ok": False, "post_nr_iters": 0, "elapsed_ms": (time.perf_counter() - t0) * 1000.0}
    ctrls, snapshot = _collect_me_controls(calc)
    m = len(ctrls)
    is_shed = np.array([c.is_shed for c in ctrls], dtype=bool)
    u_hi = np.array([c.u_hi for c in ctrls], dtype=np.float64)
    mw_fac = np.array([c.mw_equiv_factor for c in ctrls], dtype=np.float64)
    try:
        x_star = scr.closest_state
        w_star = scr.boundary_normal
        F_star, _ = calc._build_newton_system(x_star, return_jacobian=False)
        F_star = np.asarray(F_star, dtype=np.float64).copy()
        B0 = _compute_control_jacobian_Bu(calc, ctrls, snapshot, x_star, np.zeros(m), F_star)
        sens = np.asarray(B0.T @ w_star, dtype=np.float64)
        # 仅在切负荷变量上按单步牛顿法向投影 u = -(F*^T w* / ||B_shed^T w*||^2) * (B_shed^T w*)
        s_shed = np.where(is_shed & (sens < 0.0), sens, 0.0)
        denom = float(np.dot(s_shed, s_shed))
        u_step = np.zeros(m, dtype=np.float64)
        if denom > 1e-18:
            alpha = float(np.dot(F_star, w_star)) / denom
            u_step = np.clip(-alpha * s_shed, 0.0, u_hi)
        _apply_me_controls(calc, ctrls, snapshot, u_step)
        cfg_ck = MEESPRConfig(tol=tol, max_iter_damped=18, max_iter_sqd_lm=18, use_homotopy=False)
        ok_r, _, _, _, _ = run_me_espr_newton(calc, x_star, tol=tol, config=cfg_ck)
        nr_res = solve_nr_damped(calc, x0, tol=tol, max_iter=30) if ok_r else MESolverRunResult("NR", False, 30, 30, 0.0, np.inf, np.inf)
        eq_shed = float(np.sum(u_step[is_shed] * mw_fac[is_shed]))
        return {
            "restored": bool(ok_r),
            "eq_shed_mw": eq_shed,
            "post_nr_ok": bool(nr_res.converged),
            "post_nr_iters": int(nr_res.iterations),
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
        }
    finally:
        _apply_me_controls(calc, ctrls, snapshot, np.zeros(m, dtype=np.float64))
