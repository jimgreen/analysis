# -*- coding: utf-8 -*-
"""国内外 7 种代表性先进交直流潮流算法统一公平对比评测实现。

所有算法均基于完全一致的底层 HybridPowerFlowCalc 物理方程 F(x) 与稀疏雅可比 J(x)，
采用严格统一的收敛判据（||F(x)||_inf < tol 且 V_ac, V_dc > min_voltage 且无不可行 DCDC 损耗）：

1. NR-Std       : 标准统一交直流极坐标牛顿-拉夫逊法（带基本电压正界保护）
2. NR-Iwamoto   : Iwamoto 最优乘子阻尼牛顿法 (Iwamoto & Tamura, IEEE TPAS 1981)
3. CN-RK4       : 连续牛顿流四阶 Runge-Kutta 积分法 (Milano, IEEE TPS 2009; Tostado-Véliz et al., IEEE TPS 2019)
4. LM-Normal    : 行均衡正规方程 Levenberg-Marquardt 信赖域法 (仓库既有基线 run_sparse_lm_fallback)
5. LM-NM-HO     : 非单调高阶修正正规方程 LM 法 (Pourbagher & Derakhshandeh, IJEPES 2018)
6. CPF-Unified  : 全程统一交直流预测-校正连续潮流同伦法 (Ajjarapu & Christy, IEEE TPS 1992 交直流推广)
7. ESPR-Newton  : 本文提出的交直流双侧物理预热 + Ruiz 双侧均衡 + 非单调阻尼/Shamanskii +
                  免平方化 SQD 增广正则化牛顿与 SOC + 按需协同同伦延拓统一架构

附加：
- Pade-HELM (AC): 全纯嵌入 + Padé 逼近对比模块 (Trias 2012; Rao et al., IEEE TPS 2016)，
  用于交流子网非迭代基准对照。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import time

import numpy as np
from scipy.sparse import coo_matrix, csc_matrix, diags
from scipy.sparse.linalg import splu

from lfcore.hybrid_lf import HybridPowerFlowCalc
from lfcore.ill_conditioned_solver import (
    ESPRConfig,
    ESPRDiagnostics,
    _hybrid_voltage_and_angle_indices,
    _run_hybrid_physical_homotopy,
    run_espr_newton_hybrid,
)
from lfcore.solver_common import as_solver_csc, run_sparse_lm_fallback


@dataclass
class SolverRunMetrics:
    algorithm: str
    converged: bool
    iterations: int
    factorizations: int
    elapsed_ms: float
    residual_norm: float
    min_v_ac: float
    min_v_dc: float
    stage_used: str = ""
    homotopy_status: str = "not_triggered"
    homotopy_max_loading: Optional[float] = None
    failure_reason: str = ""


def _extract_min_voltages(calc: HybridPowerFlowCalc, x: np.ndarray) -> Tuple[float, float]:
    v_ac_min = float("nan")
    v_dc_min = float("nan")
    if calc.ac_calc is not None and calc.ac_size > 0:
        _, v_ac, _, _ = calc.ac_calc._extract_state_vars(x[: calc.ac_size], update_cache=False)
        if v_ac.size:
            v_ac_min = float(np.min(v_ac))
    if calc.dc_calc is not None and calc.dc_size > 0:
        v_dc = x[calc.ac_size : calc.ac_size + calc.dc_calc.N]
        if v_dc.size:
            v_dc_min = float(np.min(v_dc))
    return v_ac_min, v_dc_min


def _is_valid_physical(calc: HybridPowerFlowCalc, x: np.ndarray, norm_f: float, tol: float, v_floor: float) -> bool:
    if not (np.isfinite(norm_f) and norm_f < tol):
        return False
    v_idx, _ = _hybrid_voltage_and_angle_indices(calc)
    if v_idx.size and (not np.all(np.isfinite(x[v_idx])) or bool(np.any(x[v_idx] <= v_floor))):
        return False
    calc._build_newton_system(x, return_jacobian=False)
    if calc._has_dcdc_loss_infeasible():
        return False
    return True


def _eval_res_copy(calc: HybridPowerFlowCalc, x: np.ndarray) -> np.ndarray:
    f, _ = calc._build_newton_system(x, return_jacobian=False)
    return np.array(f, dtype=np.float64, copy=True)


def _eval_sys_copy(calc: HybridPowerFlowCalc, x: np.ndarray) -> Tuple[np.ndarray, csc_matrix]:
    f, j = calc._build_newton_system(x, return_jacobian=True)
    return np.array(f, dtype=np.float64, copy=True), as_solver_csc(j).copy()


def _clip_v_positive(x: np.ndarray, dx: np.ndarray, v_idx: np.ndarray, v_floor: float) -> float:
    scale = 1.0
    if v_idx.size:
        vc = x[v_idx]
        dv = dx[v_idx]
        cr = (vc > v_floor) & ((vc + dv) <= v_floor) & (dv < 0.0)
        if np.any(cr):
            scale = float(np.clip(0.85 * float(np.min((vc[cr] - v_floor) / (-dv[cr]))), 1.0e-12, 1.0))
    return scale


def run_nr_std(calc: HybridPowerFlowCalc, *, tol: float = 1e-8, max_iter: int = 50) -> SolverRunMetrics:
    t0 = time.perf_counter()
    x = calc.x.copy()
    v_idx, _ = _hybrid_voltage_and_angle_indices(calc)
    v_floor = max(float(calc.min_voltage), 1e-4)
    facs = 0
    iters = 0
    norm_f = float("inf")
    reason = ""
    for it in range(1, max_iter + 1):
        iters = it
        F, J = _eval_sys_copy(calc, x)
        norm_f = float(np.linalg.norm(F, np.inf)) if F.size else 0.0
        if not np.isfinite(norm_f) or norm_f > 1e6:
            reason = f"diverged at iter {it} (|F|={norm_f:.2e})"
            break
        if _is_valid_physical(calc, x, norm_f, tol, v_floor):
            va, vd = _extract_min_voltages(calc, x)
            return SolverRunMetrics("NR-Std", True, it, facs, (time.perf_counter() - t0) * 1000.0, norm_f, va, vd, "nr_std")
        try:
            permc = "MMD_AT_PLUS_A" if J.shape[0] >= 512 else "COLAMD"
            dx = -np.asarray(splu(J, permc_spec=permc).solve(F), dtype=np.float64)
            facs += 1
        except Exception as exc:
            reason = f"singular J: {exc}"
            break
        if not np.all(np.isfinite(dx)):
            reason = "non-finite step"
            break
        s = _clip_v_positive(x, dx, v_idx, v_floor)
        x = x + s * dx
    else:
        F = _eval_res_copy(calc, x)
        norm_f = float(np.linalg.norm(F, np.inf)) if F.size else 0.0
        if _is_valid_physical(calc, x, norm_f, tol, v_floor):
            va, vd = _extract_min_voltages(calc, x)
            return SolverRunMetrics("NR-Std", True, iters, facs, (time.perf_counter() - t0) * 1000.0, norm_f, va, vd, "nr_std")
        reason = f"max_iter={max_iter} reached (|F|={norm_f:.2e})"

    va, vd = _extract_min_voltages(calc, x)
    return SolverRunMetrics("NR-Std", False, iters, facs, (time.perf_counter() - t0) * 1000.0, norm_f, va, vd, "failed", failure_reason=reason)


def run_nr_iwamoto(calc: HybridPowerFlowCalc, *, tol: float = 1e-8, max_iter: int = 80) -> SolverRunMetrics:
    t0 = time.perf_counter()
    x = calc.x.copy()
    v_idx, _ = _hybrid_voltage_and_angle_indices(calc)
    v_floor = max(float(calc.min_voltage), 1e-4)
    facs = 0
    iters = 0
    norm_f = float("inf")
    reason = ""
    stagnation = 0
    prev_f2 = float("inf")

    for it in range(1, max_iter + 1):
        iters = it
        F, J = _eval_sys_copy(calc, x)
        norm_f = float(np.linalg.norm(F, np.inf)) if F.size else 0.0
        if not np.isfinite(norm_f) or norm_f > 1e7:
            reason = f"diverged (|F|={norm_f:.2e})"
            break
        if _is_valid_physical(calc, x, norm_f, tol, v_floor):
            va, vd = _extract_min_voltages(calc, x)
            return SolverRunMetrics("NR-Iwamoto", True, it, facs, (time.perf_counter() - t0) * 1000.0, norm_f, va, vd, "iwamoto")
        try:
            permc = "MMD_AT_PLUS_A" if J.shape[0] >= 512 else "COLAMD"
            dx = -np.asarray(splu(J, permc_spec=permc).solve(F), dtype=np.float64)
            facs += 1
        except Exception as exc:
            reason = f"singular J: {exc}"
            break
        if not np.all(np.isfinite(dx)):
            reason = "non-finite step"
            break

        s_max = _clip_v_positive(x, dx, v_idx, v_floor)
        if s_max <= 1e-10:
            reason = "voltage boundary lock"
            break
        f0_sq = float(np.dot(F, F))
        s_probe = min(1.0, s_max)
        F_probe = _eval_res_copy(calc, x + s_probe * dx)
        if np.all(np.isfinite(F_probe)):
            a_vec = F
            b_vec = -F
            c_vec = (F_probe - (1.0 - s_probe) * F) / (s_probe * s_probe)
            g0 = float(np.dot(a_vec, b_vec))
            g1 = float(np.dot(b_vec, b_vec) + 2.0 * np.dot(a_vec, c_vec))
            g2 = float(3.0 * np.dot(b_vec, c_vec))
            g3 = float(2.0 * np.dot(c_vec, c_vec))
            mu_cands = [s_probe, 0.5 * s_probe, 0.25 * s_probe]
            if g3 > 1e-24:
                roots = np.roots([g3, g2, g1, g0])
                for r_val in roots:
                    if abs(r_val.imag) < 1e-9 and 1e-6 < r_val.real <= s_max:
                        mu_cands.append(float(r_val.real))
        else:
            mu_cands = [0.5 * s_max, 0.25 * s_max, 0.1 * s_max, 0.02 * s_max]

        best_mu = None
        best_f2 = f0_sq
        for mu in mu_cands:
            x_t = x + mu * dx
            if v_idx.size and bool(np.any(x_t[v_idx] <= v_floor * 0.5)):
                continue
            Ft = _eval_res_copy(calc, x_t)
            if np.all(np.isfinite(Ft)):
                f2 = float(np.dot(Ft, Ft))
                if f2 < best_f2:
                    best_f2 = f2
                    best_mu = mu
        if best_mu is None:
            mu = 0.25 * s_max
            for _ in range(10):
                x_t = x + mu * dx
                if not (v_idx.size and bool(np.any(x_t[v_idx] <= v_floor * 0.5))):
                    Ft = _eval_res_copy(calc, x_t)
                    if np.all(np.isfinite(Ft)) and float(np.dot(Ft, Ft)) < f0_sq:
                        best_mu = mu
                        best_f2 = float(np.dot(Ft, Ft))
                        break
                mu *= 0.5

        if best_mu is None:
            reason = f"optimal multiplier stalled at |F|={norm_f:.2e}"
            break
        x = x + best_mu * dx
        if (prev_f2 - best_f2) / max(prev_f2, 1e-30) < 1e-5:
            stagnation += 1
        else:
            stagnation = 0
        prev_f2 = best_f2
        if stagnation >= 8:
            reason = f"stagnated near singularity (|F|={norm_f:.2e})"
            break

    F = _eval_res_copy(calc, x)
    norm_f = float(np.linalg.norm(F, np.inf)) if F.size else 0.0
    if _is_valid_physical(calc, x, norm_f, tol, v_floor):
        va, vd = _extract_min_voltages(calc, x)
        return SolverRunMetrics("NR-Iwamoto", True, iters, facs, (time.perf_counter() - t0) * 1000.0, norm_f, va, vd, "iwamoto")
    va, vd = _extract_min_voltages(calc, x)
    return SolverRunMetrics("NR-Iwamoto", False, iters, facs, (time.perf_counter() - t0) * 1000.0, norm_f, va, vd, "failed", failure_reason=reason or f"max_iter={max_iter}")


def run_cn_rk4(calc: HybridPowerFlowCalc, *, tol: float = 1e-8, max_iter: int = 70) -> SolverRunMetrics:
    t0 = time.perf_counter()
    x = calc.x.copy()
    v_idx, _ = _hybrid_voltage_and_angle_indices(calc)
    v_floor = max(float(calc.min_voltage), 1e-4)
    facs = 0
    iters = 0
    h = 0.8
    h_min = 1e-4
    h_max = 1.5
    norm_f = float("inf")
    reason = ""

    def _rhs_ode(xv: np.ndarray) -> Optional[np.ndarray]:
        nonlocal facs
        if not np.all(np.isfinite(xv)):
            return None
        if v_idx.size and bool(np.any(xv[v_idx] <= v_floor * 0.4)):
            return None
        Fv, Jv = _eval_sys_copy(calc, xv)
        if not np.all(np.isfinite(Fv)):
            return None
        try:
            permc = "MMD_AT_PLUS_A" if Jv.shape[0] >= 512 else "COLAMD"
            k_vec = -np.asarray(splu(Jv, permc_spec=permc).solve(Fv), dtype=np.float64)
            facs += 1
        except Exception:
            return None
        return k_vec if np.all(np.isfinite(k_vec)) else None

    F = _eval_res_copy(calc, x)
    norm_f = float(np.linalg.norm(F, np.inf)) if F.size else 0.0
    if _is_valid_physical(calc, x, norm_f, tol, v_floor):
        va, vd = _extract_min_voltages(calc, x)
        return SolverRunMetrics("CN-RK4", True, 0, 0, (time.perf_counter() - t0) * 1000.0, norm_f, va, vd, "cn_rk4")

    for it in range(1, max_iter + 1):
        iters = it
        accepted = False
        f2_cur = float(np.dot(F, F))
        for _ in range(10):
            k1 = _rhs_ode(x)
            if k1 is None:
                h *= 0.5
                if h < h_min:
                    break
                continue
            k2 = _rhs_ode(x + 0.5 * h * k1)
            if k2 is None:
                h *= 0.5
                continue
            k3 = _rhs_ode(x + 0.5 * h * k2)
            if k3 is None:
                h *= 0.5
                continue
            k4 = _rhs_ode(x + h * k3)
            if k4 is None:
                h *= 0.5
                continue
            x_try = x + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            if not np.all(np.isfinite(x_try)) or (v_idx.size and bool(np.any(x_try[v_idx] <= v_floor * 0.5))):
                h *= 0.5
                continue
            F_try = _eval_res_copy(calc, x_try)
            if not np.all(np.isfinite(F_try)):
                h *= 0.5
                continue
            nf_try = float(np.linalg.norm(F_try, np.inf))
            f2_try = float(np.dot(F_try, F_try))
            if f2_try < 1.05 * f2_cur or nf_try < norm_f:
                x, F, norm_f = x_try, F_try, nf_try
                diff_k = float(np.linalg.norm(k1 - k4, np.inf))
                if diff_k < 0.2:
                    h = min(h * 1.25, h_max)
                elif diff_k > 1.5:
                    h = max(h * 0.7, h_min)
                accepted = True
                break
            h *= 0.5
            if h < h_min:
                break

        if not accepted:
            reason = f"RK4 step-size collapse at |F|={norm_f:.2e}"
            break
        if _is_valid_physical(calc, x, norm_f, tol, v_floor):
            va, vd = _extract_min_voltages(calc, x)
            return SolverRunMetrics("CN-RK4", True, it, facs, (time.perf_counter() - t0) * 1000.0, norm_f, va, vd, "cn_rk4")

    va, vd = _extract_min_voltages(calc, x)
    return SolverRunMetrics("CN-RK4", False, iters, facs, (time.perf_counter() - t0) * 1000.0, norm_f, va, vd, "failed", failure_reason=reason or f"max_iter={max_iter}")


def run_lm_normal(calc: HybridPowerFlowCalc, *, tol: float = 1e-8, max_iter: int = 80) -> SolverRunMetrics:
    t0 = time.perf_counter()
    v_idx, a_idx = _hybrid_voltage_and_angle_indices(calc)
    v_floor = max(float(calc.min_voltage), 1e-4)
    jac_calls = [0]

    def _er(xv: np.ndarray) -> np.ndarray:
        return _eval_res_copy(calc, xv)

    def _ej(xv: np.ndarray):
        jac_calls[0] += 1
        _, j = calc._build_newton_system(xv, return_jacobian=True)
        return as_solver_csc(j).copy()

    ok, x_out, _F_out, nf_out, iters = run_sparse_lm_fallback(
        calc.x.copy(),
        _er,
        _ej,
        tol=tol,
        max_iter=max_iter,
        voltage_indices=v_idx,
        angle_indices=a_idx,
        min_voltage=v_floor,
        verbose=False,
        tag="lm_normal",
    )
    ok = bool(ok) and _is_valid_physical(calc, x_out, nf_out, tol, v_floor)
    va, vd = _extract_min_voltages(calc, x_out)
    return SolverRunMetrics(
        "LM-Normal",
        ok,
        int(iters),
        int(jac_calls[0]),
        (time.perf_counter() - t0) * 1000.0,
        float(nf_out),
        va,
        vd,
        "lm_normal" if ok else "failed",
        failure_reason="" if ok else f"stalled/max_iter (|F|={nf_out:.2e})",
    )


def run_lm_nm_ho(calc: HybridPowerFlowCalc, *, tol: float = 1e-8, max_iter: int = 80) -> SolverRunMetrics:
    t0 = time.perf_counter()
    x = calc.x.copy()
    v_idx, a_idx = _hybrid_voltage_and_angle_indices(calc)
    v_floor = max(float(calc.min_voltage), 1e-4)

    F = _eval_res_copy(calc, x)
    norm_f = float(np.linalg.norm(F, np.inf)) if F.size else 0.0
    if _is_valid_physical(calc, x, norm_f, tol, v_floor):
        va, vd = _extract_min_voltages(calc, x)
        return SolverRunMetrics("LM-NM-HO", True, 0, 0, (time.perf_counter() - t0) * 1000.0, norm_f, va, vd, "lm_nm_ho")

    lam = 1e-2
    eta = 0.85
    C_k = 0.5 * float(np.dot(F, F))
    Q_k = 1.0
    facs = 0
    iters = 0
    stagnation = 0
    best_x, best_norm = x.copy(), norm_f

    for it in range(1, max_iter + 1):
        iters = it
        F, J = _eval_sys_copy(calc, x)
        n = int(J.shape[0])
        r_max = np.zeros(n, dtype=np.float64)
        np.maximum.at(r_max, J.indices, np.abs(J.data))
        r_inv = 1.0 / np.maximum(r_max, 1e-6)
        J_s = J.copy()
        J_s.data *= r_inv[J_s.indices]
        F_s = F * r_inv
        JTJ = (J_s.T @ J_s).tocsc()
        grad = np.asarray(J_s.T.dot(F_s), dtype=np.float64)
        diag_d = np.maximum(np.asarray(JTJ.diagonal(), dtype=np.float64), 1.0)
        f2_cur = 0.5 * float(np.dot(F, F))

        accepted = False
        for _ in range(12):
            A = (JTJ + diags(lam * diag_d, format="csc")).tocsc()
            try:
                lu = splu(A, permc_spec="MMD_AT_PLUS_A")
                facs += 1
                d1 = -np.asarray(lu.solve(grad), dtype=np.float64)
            except Exception:
                lam = min(lam * 10.0, 1e10)
                continue
            if not np.all(np.isfinite(d1)):
                lam = min(lam * 10.0, 1e10)
                continue

            s1 = _clip_v_positive(x, d1, v_idx, v_floor)
            if a_idx.size:
                mda = float(np.max(np.abs(d1[a_idx])))
                if mda > 1.0:
                    s1 = min(s1, 1.0 / mda)
            x1 = x + s1 * d1
            if v_idx.size and bool(np.any(x1[v_idx] <= v_floor * 0.5)):
                lam = min(lam * 5.0, 1e10)
                continue
            F1 = _eval_res_copy(calc, x1)
            if not np.all(np.isfinite(F1)):
                lam = min(lam * 5.0, 1e10)
                continue
            nf1 = float(np.linalg.norm(F1, np.inf))
            if _is_valid_physical(calc, x1, nf1, tol, v_floor):
                va, vd = _extract_min_voltages(calc, x1)
                return SolverRunMetrics("LM-NM-HO", True, it, facs, (time.perf_counter() - t0) * 1000.0, nf1, va, vd, "lm_nm_ho")

            x_cand, F_cand, nf_cand = x1, F1, nf1
            if s1 >= 0.8:
                grad2 = np.asarray(J_s.T.dot(F1 * r_inv), dtype=np.float64)
                d2 = -np.asarray(lu.solve(grad2), dtype=np.float64)
                if np.all(np.isfinite(d2)):
                    s2 = _clip_v_positive(x1, d2, v_idx, v_floor)
                    x2 = x1 + s2 * d2
                    if not (v_idx.size and bool(np.any(x2[v_idx] <= v_floor * 0.5))):
                        F2 = _eval_res_copy(calc, x2)
                        if np.all(np.isfinite(F2)):
                            nf2 = float(np.linalg.norm(F2, np.inf))
                            if _is_valid_physical(calc, x2, nf2, tol, v_floor):
                                va, vd = _extract_min_voltages(calc, x2)
                                return SolverRunMetrics("LM-NM-HO", True, it, facs, (time.perf_counter() - t0) * 1000.0, nf2, va, vd, "lm_nm_ho")
                            if float(np.dot(F2, F2)) < float(np.dot(F1, F1)):
                                x_cand, F_cand, nf_cand = x2, F2, nf2

            f2_try = 0.5 * float(np.dot(F_cand, F_cand))
            if f2_try <= max(C_k, f2_cur) * (1.0 - 1e-4) or nf_cand < 0.95 * norm_f:
                rel_impr = (best_norm - nf_cand) / max(best_norm, 1e-30)
                x, F, norm_f = x_cand, F_cand, nf_cand
                if nf_cand < best_norm:
                    best_x, best_norm = x.copy(), nf_cand
                Q_new = eta * Q_k + 1.0
                C_k = (eta * Q_k * C_k + f2_try) / Q_new
                Q_k = Q_new
                lam = max(lam * (0.25 if s1 >= 0.8 else 0.7), 1e-12)
                stagnation = 0 if rel_impr > 1e-4 else (stagnation + 1)
                accepted = True
                break
            lam = min(lam * 5.0, 1e10)

        if not accepted or stagnation >= 8:
            break

    va, vd = _extract_min_voltages(calc, best_x)
    return SolverRunMetrics("LM-NM-HO", False, iters, facs, (time.perf_counter() - t0) * 1000.0, best_norm, va, vd, "failed", failure_reason=f"stalled (|F|={best_norm:.2e})")


def run_cpf_unified(calc: HybridPowerFlowCalc, *, tol: float = 1e-8) -> SolverRunMetrics:
    t0 = time.perf_counter()
    v_idx, a_idx = _hybrid_voltage_and_angle_indices(calc)
    v_floor = max(float(calc.min_voltage), 1e-4)
    cfg = ESPRConfig(min_voltage=v_floor, max_homotopy_steps=150)
    diag = ESPRDiagnostics()
    ok, x_h, nf_h = _run_hybrid_physical_homotopy(calc, tol=tol, v_idx=v_idx, a_idx=a_idx, config=cfg, diag=diag)
    elapsed = (time.perf_counter() - t0) * 1000.0
    if ok and x_h is not None and _is_valid_physical(calc, x_h, nf_h, tol, v_floor):
        va, vd = _extract_min_voltages(calc, x_h)
        return SolverRunMetrics(
            "CPF-Unified", True, diag.iterations, diag.factorizations, elapsed, float(nf_h),
            va, vd, "cpf_unified", diag.homotopy_status, diag.homotopy_max_loading,
        )
    va, vd = _extract_min_voltages(calc, calc.x)
    return SolverRunMetrics(
        "CPF-Unified", False, diag.iterations, diag.factorizations, elapsed, float(nf_h),
        va, vd, "failed", diag.homotopy_status, diag.homotopy_max_loading, diag.failure_reason,
    )


def run_espr_variant(
    calc: HybridPowerFlowCalc,
    *,
    name: str = "ESPR-Newton",
    tol: float = 1e-8,
    config: Optional[ESPRConfig] = None,
) -> SolverRunMetrics:
    t0 = time.perf_counter()
    cfg = config if config is not None else ESPRConfig(min_voltage=float(calc.min_voltage))
    ok, x_out, _F_out, nf_out, diag = run_espr_newton_hybrid(calc, calc.x.copy(), tol=tol, config=cfg)
    elapsed = (time.perf_counter() - t0) * 1000.0
    va, vd = _extract_min_voltages(calc, x_out)
    return SolverRunMetrics(
        name,
        bool(ok),
        int(diag.iterations),
        int(diag.factorizations),
        elapsed,
        float(nf_out),
        va,
        vd,
        diag.stage_used,
        diag.homotopy_status,
        diag.homotopy_max_loading,
        diag.failure_reason,
    )


def _pade_approximant_at_one(coeffs: np.ndarray) -> complex:
    n = len(coeffs)
    if n == 0:
        return 0.0 + 0.0j
    S = np.cumsum(coeffs)
    if n < 3:
        return complex(S[-1])
    eps_prev = np.zeros(n + 1, dtype=np.complex128)
    eps_curr = S.astype(np.complex128).copy()
    best = complex(S[-1])
    for k in range(1, n):
        m = n - k
        if m <= 0:
            break
        eps_next = np.empty(m, dtype=np.complex128)
        for j in range(m):
            diff = eps_curr[j + 1] - eps_curr[j]
            if abs(diff) < 1e-18:
                return best
            eps_next[j] = eps_prev[j + 1] + 1.0 / diff
        eps_prev = eps_curr
        eps_curr = eps_next
        if k % 2 == 0 and np.isfinite(eps_curr[-1]):
            best = complex(eps_curr[-1])
    return best


def run_helm_ac(ac_calc, *, max_order: int = 36, tol: float = 1e-8) -> Dict[str, object]:
    """在标准 AC 子网上运行全纯嵌入潮流法（HELM + Wynn-Padé 解析延拓）。"""
    t0 = time.perf_counter()
    N = int(ac_calc.N)
    Y = as_solver_csc(ac_calc.Y).tocsc()
    slack_mask = np.asarray(ac_calc._slack_mask, dtype=bool)
    pv_mask = np.asarray(ac_calc._fixed_voltage_mask, dtype=bool) & (~slack_mask)
    pq_mask = (~slack_mask) & (~pv_mask)

    s_idx = np.flatnonzero(slack_mask)
    pv_idx = np.flatnonzero(pv_mask)
    pq_idx = np.flatnonzero(pq_mask)
    u_idx = np.flatnonzero(~slack_mask)
    n_u = u_idx.size

    row_sums = np.asarray(Y.sum(axis=1)).ravel()
    Y_sh = row_sums.copy()
    Y_tr = (Y - diags(Y_sh, format="csc")).tocsc()

    V_s_spec = ac_calc.V_spec[s_idx] * np.exp(1j * ac_calc.theta_spec[s_idx])
    V_pv_sq = ac_calc.V_spec[pv_idx] ** 2
    P_load, Q_load = ac_calc._calc_load_power(np.ones(N, dtype=np.float64))
    P_net = ac_calc.P_spec - P_load
    Q_net = ac_calc.Q_spec - Q_load

    V_series = np.zeros((max_order + 1, N), dtype=np.complex128)
    W_series = np.zeros((max_order + 1, N), dtype=np.complex128)
    Q_pv_series = np.zeros((max_order + 1, pv_idx.size), dtype=np.float64)

    V_series[0, s_idx] = V_s_spec
    Y_tr_uu = Y_tr[u_idx, :][:, u_idx].tocsc()
    Y_tr_us = Y_tr[u_idx, :][:, s_idx].tocsc()
    try:
        v0_u = -np.asarray(splu(Y_tr_uu, permc_spec="COLAMD").solve(Y_tr_us.dot(V_s_spec)), dtype=np.complex128)
        if not np.all(np.isfinite(v0_u)):
            v0_u = np.ones(n_u, dtype=np.complex128)
    except Exception:
        v0_u = np.ones(n_u, dtype=np.complex128)
    V_series[0, u_idx] = v0_u
    W_series[0, :] = 1.0 / np.where(np.abs(V_series[0, :]) > 1e-8, V_series[0, :], 1.0)

    n_pv = pv_idx.size
    dim = 2 * n_u + n_pv
    G_uu = Y_tr_uu.real.tocsc()
    B_uu = Y_tr_uu.imag.tocsc()
    u_pos_map = np.full(N, -1, dtype=np.int32)
    u_pos_map[u_idx] = np.arange(n_u, dtype=np.int32)
    pv_u_pos = u_pos_map[pv_idx]

    rows_a, cols_a, vals_a = [], [], []
    G_coo = G_uu.tocoo()
    B_coo = B_uu.tocoo()
    rows_a.extend([G_coo.row, G_coo.row + n_u, B_coo.row, B_coo.row + n_u])
    cols_a.extend([G_coo.col, G_coo.col + n_u, B_coo.col + n_u, B_coo.col])
    vals_a.extend([G_coo.data, G_coo.data, -B_coo.data, B_coo.data])

    if n_pv > 0:
        w0_pv = np.conj(W_series[0, pv_idx])
        pv_q_cols = 2 * n_u + np.arange(n_pv, dtype=np.int32)
        rows_a.extend([pv_u_pos, pv_u_pos + n_u])
        cols_a.extend([pv_q_cols, pv_q_cols])
        vals_a.extend([-w0_pv.imag, w0_pv.real])
        v0_pv = V_series[0, pv_idx]
        mag_rows = 2 * n_u + np.arange(n_pv, dtype=np.int32)
        rows_a.extend([mag_rows, mag_rows])
        cols_a.extend([pv_u_pos, pv_u_pos + n_u])
        vals_a.extend([2.0 * v0_pv.real, 2.0 * v0_pv.imag])

    A_helm = coo_matrix(
        (np.concatenate(vals_a), (np.concatenate(rows_a), np.concatenate(cols_a))),
        shape=(dim, dim),
    ).tocsc()

    try:
        lu_helm = splu(A_helm, permc_spec="COLAMD")
    except Exception as exc:
        return dict(converged=False, order=0, elapsed_ms=(time.perf_counter() - t0) * 1000.0, residual=float("inf"), reason=str(exc))

    best_res = float("inf")
    best_v = None
    conv_order = max_order
    converged = False

    for k in range(1, max_order + 1):
        rhs_c = np.zeros(n_u, dtype=np.complex128)
        rhs_c -= Y_sh[u_idx] * V_series[k - 1, u_idx]
        if pq_idx.size:
            pq_u = u_pos_map[pq_idx]
            rhs_c[pq_u] += (P_net[pq_idx] - 1j * Q_net[pq_idx]) * np.conj(W_series[k - 1, pq_idx])
        if n_pv > 0:
            conv_qw = np.zeros(n_pv, dtype=np.complex128)
            for m in range(1, k):
                conv_qw += Q_pv_series[m, :] * np.conj(W_series[k - m, pv_idx])
            rhs_c[pv_u_pos] += P_net[pv_idx] * np.conj(W_series[k - 1, pv_idx]) - 1j * conv_qw

        rhs_mag = np.zeros(n_pv, dtype=np.float64)
        if n_pv > 0:
            if k == 1:
                rhs_mag = V_pv_sq - (np.abs(V_series[0, pv_idx]) ** 2)
            else:
                conv_vv = np.zeros(n_pv, dtype=np.complex128)
                for m in range(1, k):
                    conv_vv += V_series[m, pv_idx] * np.conj(V_series[k - m, pv_idx])
                rhs_mag = -conv_vv.real

        rhs_full = np.concatenate([rhs_c.real, rhs_c.imag, rhs_mag])
        sol_k = np.asarray(lu_helm.solve(rhs_full), dtype=np.float64)
        if not np.all(np.isfinite(sol_k)):
            break

        V_series[k, u_idx] = sol_k[:n_u] + 1j * sol_k[n_u : 2 * n_u]
        if n_pv > 0:
            Q_pv_series[k, :] = sol_k[2 * n_u :]

        conv_vw = np.zeros(N, dtype=np.complex128)
        for m in range(1, k + 1):
            conv_vw += V_series[m, :] * W_series[k - m, :]
        W_series[k, :] = -conv_vw * W_series[0, :]

        if k >= 6 and (k % 2 == 0 or k == max_order):
            V_eval = np.array([_pade_approximant_at_one(V_series[: k + 1, i]) for i in range(N)], dtype=np.complex128)
            if np.all(np.isfinite(V_eval)) and np.all(np.abs(V_eval) > ac_calc.min_voltage):
                S_calc = V_eval * np.conj(Y.dot(V_eval))
                dP = S_calc.real[u_idx] - P_net[u_idx]
                dQ = S_calc.imag[pq_idx] - Q_net[pq_idx] if pq_idx.size else np.empty(0)
                dV = np.abs(V_eval[pv_idx]) - ac_calc.V_spec[pv_idx] if n_pv else np.empty(0)
                res_k = float(max(np.max(np.abs(dP), initial=0.0), np.max(np.abs(dQ), initial=0.0), np.max(np.abs(dV), initial=0.0)))
                if res_k < best_res:
                    best_res = res_k
                    best_v = V_eval
                if res_k < tol:
                    converged = True
                    conv_order = k
                    break

    return dict(
        converged=converged,
        order=conv_order,
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        residual=best_res,
        min_v=float(np.min(np.abs(best_v))) if best_v is not None else float("nan"),
    )
