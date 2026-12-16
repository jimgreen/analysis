import importlib
import importlib.util

import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import splu, spsolve


OPTIONAL_SPARSE_SOLVERS = {}
OPTIONAL_SPARSE_MISSING = set()
OPTIONAL_SOLVER_CANDIDATES = {
    "pypardiso": ("pypardiso", "spsolve"),
    "umfpack": ("scikits.umfpack", "spsolve"),
    "sksparse.klu.klu_solve": ("sksparse.klu", "klu_solve"),
    "klu_solve": ("sksparse.klu", "klu_solve"),
    "pyklu": ("PyKLU", "Klu"),
    "klu": ("sksparse.klu", "spsolve"),
    "klu_alt": ("klu", "solve"),
}


def as_solver_csc(matrix):
    return matrix if getattr(matrix, "format", None) == "csc" else matrix.tocsc()


def load_named_sparse_solver(solver_name):
    """Return a named optional sparse solver when installed."""
    solver_name = str(solver_name).strip().lower()
    if solver_name in OPTIONAL_SPARSE_SOLVERS:
        return OPTIONAL_SPARSE_SOLVERS[solver_name]
    if solver_name in OPTIONAL_SPARSE_MISSING:
        return None

    candidate_names = (
        ("pyklu", "sksparse.klu.klu_solve", "klu", "klu_alt", "pypardiso")
        if solver_name == "auto"
        else (solver_name,)
    )
    for candidate_name in candidate_names:
        module_name, func_name = OPTIONAL_SOLVER_CANDIDATES.get(candidate_name, (None, None))
        if module_name is None:
            continue
        try:
            if importlib.util.find_spec(module_name) is None:
                continue
        except (ImportError, ValueError):
            continue
        try:
            module = importlib.import_module(module_name)
            solver = getattr(module, func_name, None)
        except Exception:
            continue
        if solver is not None:
            if candidate_name == "pyklu":
                klu_cls = solver

                def solver(matrix, rhs, _klu_cls=klu_cls):
                    return _klu_cls(as_solver_csc(matrix)).solve(rhs)

            OPTIONAL_SPARSE_SOLVERS[solver_name] = solver
            return solver

    OPTIONAL_SPARSE_MISSING.add(solver_name)
    return None


def resolve_linear_solver(solver_name):
    """Return (resolved_name, callable) for a requested linear solver."""
    name = str(solver_name or "scipy").strip().lower()
    if name in {"scipy", "superlu", "default"}:
        return "scipy", spsolve
    solver = load_named_sparse_solver(name)
    if solver is None:
        return "scipy", spsolve
    return name, solver


class CallableFactor:
    """Wrap a (matrix, rhs)->solution callable into a .solve(rhs) factor object."""

    __slots__ = ("_matrix", "_fn")

    def __init__(self, matrix, fn):
        self._matrix = matrix
        self._fn = fn

    def solve(self, rhs):
        return self._fn(self._matrix, rhs)


class ReusableUmfpackFactor:
    """Reuse UMFPACK symbolic analysis when repeated matrices share a pattern."""

    __slots__ = ("_ctx", "_matrix", "_umfpack", "_family", "_shape", "_indptr_ref", "_indices_ref")

    def __init__(self, matrix):
        self._umfpack = importlib.import_module("scikits.umfpack")
        matrix = as_solver_csc(matrix)
        self._init_symbolic(matrix)

    def _init_symbolic(self, matrix):
        family = self._family_for_matrix(matrix)
        self._family = family
        self._shape = matrix.shape
        self._indptr_ref = matrix.indptr.copy()
        self._indices_ref = matrix.indices.copy()
        self._ctx = self._umfpack.UmfpackContext(family)
        self._matrix = None
        self._ctx.symbolic(matrix)

    @staticmethod
    def _family_for_matrix(matrix):
        real = not np.iscomplexobj(matrix.data)
        int32_index = matrix.indices.dtype == np.int32 and matrix.indptr.dtype == np.int32
        if real:
            return "di" if int32_index else "dl"
        return "zi" if int32_index else "zl"

    def factor(self, matrix):
        matrix = as_solver_csc(matrix)
        family = self._family_for_matrix(matrix)
        pattern_ok = (
            family == self._family
            and matrix.shape == self._shape
            and matrix.indptr.shape == self._indptr_ref.shape
            and matrix.indices.shape == self._indices_ref.shape
            and np.array_equal(matrix.indptr, self._indptr_ref)
            and np.array_equal(matrix.indices, self._indices_ref)
        )
        if not pattern_ok:
            self._init_symbolic(matrix)
        self._ctx.numeric(matrix)
        self._matrix = matrix
        return self

    def solve(self, rhs):
        return self._ctx.solve(self._umfpack.UMFPACK_A, self._matrix, rhs, autoTranspose=True)


def make_reusable_factorizer(matrix, resolved_name):
    """Return a reusable factorizer for solvers that support fixed-pattern reuse."""
    if resolved_name != "umfpack":
        return None
    return ReusableUmfpackFactor(matrix)


def get_pyklu_cls():
    """Lazily import PyKLU.Klu and cache the class, or None when unavailable."""
    cache = OPTIONAL_SPARSE_SOLVERS
    if "__pyklu_cls__" in cache:
        return cache["__pyklu_cls__"]
    try:
        from PyKLU import Klu as klu_cls  # type: ignore
    except Exception:
        klu_cls = None
    cache["__pyklu_cls__"] = klu_cls
    return klu_cls


def factor_jacobian(matrix, resolved_name, solver_fn, *, permc_spec=None):
    """构建支持 `.solve(b)` 的稀疏矩阵分解器。"""
    if resolved_name in {"scipy", "superlu", "default"}:
        csc = as_solver_csc(matrix)
        if permc_spec is not None:
            return splu(csc, permc_spec=permc_spec)
        return splu(csc)
    if resolved_name in {"pyklu", "auto"}:
        klu_cls = get_pyklu_cls()
        if klu_cls is not None:
            return klu_cls(as_solver_csc(matrix))
    return CallableFactor(matrix, solver_fn)


class AdaptiveNewtonFactor:
    """牛顿-拉夫逊潮流循环的安全自适应 Shamanskii LU 因子复用器。

    当残差较小且保持快速单调收缩时，复用已缓存的 LU 因子执行低开销回代；
    当收缩变慢、达到最大复用次数，或复用步未能降低残差范数时，自动回滚并重新分解。
    """

    __slots__ = (
        "_factor",
        "_reuses",
        "_prev_norm",
        "_last_was_reuse",
        "_x_before_reuse",
        "_norm_before_reuse",
        "_reuse_threshold",
        "_contract_ratio",
        "_max_reuses",
        "_fast_tail_max_reuses",
        "_fast_tail_ratio",
        "_min_size",
    )

    def __init__(
        self,
        *,
        reuse_threshold: float = 0.10,
        contract_ratio: float = 0.50,
        max_reuses: int = 6,
        fast_tail_max_reuses: int = 10,
        fast_tail_ratio: float = 0.25,
        min_size: int = 128,
    ) -> None:
        self._factor = None
        self._reuses = 0
        self._prev_norm = np.inf
        self._last_was_reuse = False
        self._x_before_reuse = None
        self._norm_before_reuse = np.inf
        self._reuse_threshold = float(reuse_threshold)
        self._contract_ratio = float(contract_ratio)
        self._max_reuses = int(max_reuses)
        self._fast_tail_max_reuses = max(int(max_reuses), int(fast_tail_max_reuses))
        self._fast_tail_ratio = float(fast_tail_ratio)
        self._min_size = int(min_size)

    def reset(self) -> None:
        self._factor = None
        self._reuses = 0
        self._prev_norm = np.inf
        self._last_was_reuse = False
        self._x_before_reuse = None
        self._norm_before_reuse = np.inf

    def check_rollback(self, norm_f: float):
        """Return backup x to restore if the previous reused step failed to reduce norm_f."""
        if self._last_was_reuse and (not np.isfinite(norm_f) or norm_f >= self._norm_before_reuse):
            backup = self._x_before_reuse
            self.reset()
            return backup
        return None

    def can_reuse(self, norm_f: float, n_vars: int) -> bool:
        if self._factor is None or n_vars < self._min_size:
            return False
        if not np.isfinite(norm_f) or norm_f >= self._reuse_threshold:
            return False
        if self._reuses < self._max_reuses:
            return norm_f < self._contract_ratio * self._prev_norm
        # 达到常规上限后，仅在尾部保持高速收缩时继续复用，避免在临近收敛时重做整次 LU 分解
        if self._reuses < self._fast_tail_max_reuses:
            return norm_f < self._fast_tail_ratio * self._prev_norm
        return False

    def solve_reused(self, rhs: np.ndarray, x_current: np.ndarray, norm_f: float) -> np.ndarray:
        sol = self._factor.solve(rhs)
        self._x_before_reuse = x_current.copy()
        self._norm_before_reuse = float(norm_f)
        self._last_was_reuse = True
        self._reuses += 1
        self._prev_norm = float(norm_f)
        return sol

    def update_factor(self, factor, norm_f: float) -> None:
        self._factor = None if isinstance(factor, CallableFactor) else factor
        self._reuses = 0
        self._prev_norm = float(norm_f)
        self._last_was_reuse = False
        self._x_before_reuse = None
        self._norm_before_reuse = np.inf


def _solve_damped_normal(matrix, rhs):
    """Solve only the SPD system J_s.T J_s + lambda D with lambda,D > 0."""
    if matrix.shape[0] >= 512:
        # Row pivoting on the weak columns of a network normal matrix can
        # destroy sparsity. Keep the symmetric ordering, but check the actual
        # linear residual before using the trial direction.
        try:
            factor = splu(matrix, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
                          options={"SymmetricMode": True})
            step = np.asarray(factor.solve(rhs), dtype=np.float64)
            if np.all(np.isfinite(step)):
                error = np.abs(matrix @ step - rhs)
                scale = np.abs(matrix) @ np.abs(step) + np.abs(rhs)
                if np.all(np.isfinite(scale)) and np.all(error <= 1.0e-9 * scale):
                    return step
        except (ValueError, RuntimeError, ArithmeticError):
            pass
    # Retain pivoting for small systems and when rounding defeats the SPD solve.
    try:
        return np.asarray(splu(matrix, permc_spec="MMD_AT_PLUS_A").solve(rhs), dtype=np.float64)
    except (ValueError, RuntimeError, ArithmeticError):
        return np.asarray(spsolve(matrix, rhs), dtype=np.float64)


def run_sparse_lm_fallback(
    x0: np.ndarray,
    eval_residual,
    eval_jacobian,
    *,
    tol: float,
    max_iter: int = 80,
    voltage_indices=None,
    angle_indices=None,
    min_voltage: float = 0.05,
    max_angle_step: float = 1.0,
    candidate_projector=None,
    is_converged_fn=None,
    verbose: bool = False,
    tag: str = "lf",
):
    """通用稀疏行均衡 Levenberg-Marquardt 信赖域 + 末期牛顿精修回退求解器。

    数学原理：
    1. 对非线性方程组 F(x) = 0 施加行二范数均衡 D_r，消除大移相器/极小阻抗/零阻抗拉格朗日乘子
       及多能跨量纲方程间的尺度失配：J_s = D_r J, F_s = D_r F；
    2. 求解 Marquardt 自适应对角缩放信赖域正规方程 (J_s^T J_s + lam * D) dx = -J_s^T F_s，
       在高曲率窄谷内平滑插值于缩放最速下降与高斯-牛顿方向之间；
    3. 对电压幅值变量施加 fraction-to-the-boundary 正界护栏，严防一步穿零落入非物理负电压分支；
    4. 当进入局部吸引域（||F||_inf 足够小或连续接受步且 lam 极小）时切入纯牛顿二次精修步，
       绕开 J^T J 条件数平方的末期舍入误差，直达 ||F||_inf < tol。

    Returns:
        (converged, x, F, norm_f, iterations)
    """
    x = np.asarray(x0, dtype=np.float64).copy()
    if candidate_projector is not None:
        x = np.asarray(candidate_projector(x), dtype=np.float64).copy()

    n = int(x.size)
    if n == 0:
        f_empty = np.zeros(0, dtype=np.float64)
        return True, x, f_empty, 0.0, 0

    v_idx = (
        np.asarray(voltage_indices, dtype=np.int64).ravel()
        if voltage_indices is not None
        else np.empty(0, dtype=np.int64)
    )
    a_idx = (
        np.asarray(angle_indices, dtype=np.int64).ravel()
        if angle_indices is not None
        else np.empty(0, dtype=np.int64)
    )
    v_floor = float(min_voltage) if (np.isfinite(float(min_voltage)) and float(min_voltage) > 0.0) else 0.05

    def _check_conv(f_vec: np.ndarray, nf: float) -> bool:
        if not np.isfinite(nf):
            return False
        if is_converged_fn is not None:
            return bool(is_converged_fn(f_vec))
        return nf < tol

    def _safe_eval_f(cand: np.ndarray) -> np.ndarray:
        return np.asarray(eval_residual(cand), dtype=np.float64).copy()

    def _clip_step_to_domain(x_cur: np.ndarray, dx: np.ndarray) -> float:
        scale = 1.0
        if v_idx.size:
            v_cur = x_cur[v_idx]
            dv = dx[v_idx]
            viol = (v_cur + dv) < v_floor
            if np.any(viol):
                dec = viol & (dv < 0.0)
                if np.any(dec):
                    # 若个别电压节点已贴边/低于下界且仍向负方向移动，仅投影清零该分量，避免全局 step_scale=0 锁死其余节点
                    margin = v_cur - v_floor
                    pinned_dec = dec & (margin <= 0.0)
                    if np.any(pinned_dec):
                        dx[v_idx[pinned_dec]] = 0.0
                        dv = dx[v_idx]
                        dec = dec & (~pinned_dec)
                    if np.any(dec):
                        cand_s = 0.8 * float(np.min(margin[dec] / (-dv[dec])))
                        scale = min(scale, max(cand_s, 0.0))
                    elif not np.any(np.abs(dx) > 0.0):
                        return 0.0
        if a_idx.size and max_angle_step > 0.0:
            max_da = float(np.max(np.abs(dx[a_idx])))
            if max_da > max_angle_step:
                scale = min(scale, float(max_angle_step) / max_da)
        return scale

    def _voltage_step_forbidden(x_cur: np.ndarray, x_try: np.ndarray) -> bool:
        if not v_idx.size:
            return False
        v_try = x_try[v_idx]
        if np.any(~np.isfinite(v_try)) or np.any(v_try <= 0.0):
            return True
        low_mask = v_try < v_floor * 0.5
        if not np.any(low_mask):
            return False
        # 若该节点原本就低于 v_floor*0.5 但本步正向抬高朝可行域恢复，则放行；否则拒绝
        v_old = x_cur[v_idx]
        return bool(np.any(v_try[low_mask] <= v_old[low_mask]))

    F = _safe_eval_f(x)
    norm_f = float(np.linalg.norm(F, np.inf)) if F.size else 0.0
    if _check_conv(F, norm_f):
        return True, x, F, norm_f, 0
    if not np.all(np.isfinite(F)):
        return False, x, F, norm_f, 0

    best_x = x.copy()
    best_F = F.copy()
    best_norm = norm_f

    lam = 1.0e-2
    lam_min = 1.0e-12
    lam_max = 1.0e12
    stagnation_steps = 0
    iters_done = 0

    for it in range(1, int(max_iter) + 1):
        iters_done = it
        J = eval_jacobian(x)
        if J is None:
            break
        J_csc = as_solver_csc(J)

        # 1) 进入局部收敛邻域且阻尼已充分放松时，优先尝试 1 步精确纯牛顿二次精修，
        #    避开正规方程条件数平方瓶颈，实现 1e-10~1e-12 级精确收敛。
        if norm_f < max(5.0e-2, 1.0e4 * tol) and lam <= 1.0e-4:
            try:
                dx_nr = -np.asarray(spsolve(J_csc, F), dtype=np.float64)
                if np.all(np.isfinite(dx_nr)):
                    s_nr = _clip_step_to_domain(x, dx_nr)
                    nr_accepted = False
                    alpha = s_nr
                    f2_cur = float(np.dot(F, F))
                    if s_nr > 0.0:
                        for _ in range(5):
                            x_try = x + alpha * dx_nr
                            if candidate_projector is not None:
                                x_try = np.asarray(candidate_projector(x_try), dtype=np.float64)
                            if _voltage_step_forbidden(x, x_try):
                                alpha *= 0.5
                                continue
                            F_try = _safe_eval_f(x_try)
                            nf_try = float(np.linalg.norm(F_try, np.inf)) if F_try.size else 0.0
                            if _check_conv(F_try, nf_try):
                                if verbose:
                                    print(f"[{tag} LM-NR] 收敛于第 {it} 次迭代 (|F|={nf_try:.2e})")
                                return True, x_try, F_try, nf_try, it
                            f2_try = float(np.dot(F_try, F_try)) if np.all(np.isfinite(F_try)) else np.inf
                            if np.isfinite(f2_try) and f2_try < 0.9 * f2_cur:
                                x, F, norm_f = x_try, F_try, nf_try
                                if nf_try < best_norm:
                                    best_x, best_F, best_norm = x.copy(), F.copy(), norm_f
                                lam = max(lam * 0.25, lam_min)
                                stagnation_steps = 0
                                nr_accepted = True
                                break
                            alpha *= 0.5
                    if nr_accepted:
                        continue
            except Exception:
                pass

        # 2) 缩放行二范数均衡（先按行最大绝对值缩放再求 L2，消除量纲跨度同时防 >=1e155 平方上溢归零）
        n_rows_j = int(J_csc.shape[0])
        if J_csc.nnz > 0:
            abs_jd = np.abs(J_csc.data)
            r_max = np.zeros(n_rows_j, dtype=np.float64)
            np.maximum.at(r_max, J_csc.indices, abs_jd)
            r_scale = np.where(r_max > 0.0, r_max, 1.0)
            r_u = abs_jd / r_scale[J_csc.indices]
            row_norm = r_scale * np.sqrt(np.bincount(J_csc.indices, weights=r_u * r_u, minlength=n_rows_j))
        else:
            row_norm = np.zeros(n_rows_j, dtype=np.float64)
        r_inv = 1.0 / np.maximum(np.where(np.isfinite(row_norm), row_norm, 0.0), 1.0e-6)
        # 在局部残差已经很小时逐步混合未缩放代价函数，确保压低真实残差范数
        J_s = J_csc.copy()
        if J_s.nnz > 0:
            J_s.data *= r_inv[J_s.indices]
        F_s = F * r_inv
        cost_s = 0.5 * float(np.dot(F_s, F_s))
        if not np.isfinite(cost_s):
            break

        JTJ = (J_s.T @ J_s).tocsc()
        grad = np.asarray(J_s.T @ F_s, dtype=np.float64).ravel()
        diag_scale = np.maximum(np.asarray(JTJ.diagonal(), dtype=np.float64), 1.0)

        accepted = False
        for _ in range(16):
            A = (JTJ + diags(lam * diag_scale, format="csc")).tocsc()
            try:
                dx = -_solve_damped_normal(A, grad)
            except Exception:
                lam = min(lam * 10.0, lam_max)
                if lam >= lam_max:
                    break
                continue
            if not np.all(np.isfinite(dx)):
                lam = min(lam * 10.0, lam_max)
                if lam >= lam_max:
                    break
                continue

            step_scale = _clip_step_to_domain(x, dx)
            if step_scale <= 0.0:
                lam = min(lam * 5.0, lam_max)
                if lam >= lam_max:
                    break
                continue
            x_try = x + step_scale * dx
            if candidate_projector is not None:
                x_try = np.asarray(candidate_projector(x_try), dtype=np.float64)
            if _voltage_step_forbidden(x, x_try):
                lam = min(lam * 5.0, lam_max)
                if lam >= lam_max:
                    break
                continue

            F_try = _safe_eval_f(x_try)
            if not np.all(np.isfinite(F_try)):
                lam = min(lam * 5.0, lam_max)
                if lam >= lam_max:
                    break
                continue

            nf_try = float(np.linalg.norm(F_try, np.inf)) if F_try.size else 0.0
            if _check_conv(F_try, nf_try):
                if verbose:
                    print(f"[{tag} LM] 收敛于第 {it} 次迭代 (|F|={nf_try:.2e})")
                return True, x_try, F_try, nf_try, it

            F_s_try = F_try * r_inv
            cost_try = 0.5 * float(np.dot(F_s_try, F_s_try))
            if np.isfinite(cost_try) and (cost_try < cost_s or nf_try < 0.95 * norm_f):
                rel_drop = (cost_s - cost_try) / max(cost_s, 1.0e-30)
                nf_rel_drop = (norm_f - nf_try) / max(norm_f, 1.0e-30)
                dx_eff = step_scale * dx
                pred_drop = -float(np.dot(grad, dx_eff)) - 0.5 * float(np.dot(dx_eff, JTJ.dot(dx_eff)))
                rho = (cost_s - cost_try) / pred_drop if (np.isfinite(pred_drop) and pred_drop > 1.0e-30) else 0.0
                x, F, norm_f = x_try, F_try, nf_try
                if nf_try < best_norm or (
                    nf_try <= best_norm + 1.0e-12
                    and float(np.dot(F_try, F_try)) < float(np.dot(best_F, best_F))
                ):
                    best_x, best_F, best_norm = x.copy(), F.copy(), norm_f
                # 结合步长截断与信赖域增益比 rho 更新阻尼 lam
                if step_scale >= 0.8 and (rho >= 0.25 or nf_rel_drop >= 0.05):
                    lam = max(lam * 0.3, lam_min)
                elif step_scale >= 0.25 and (rho >= 0.05 or nf_rel_drop >= 0.02):
                    lam = max(lam * 0.7, lam_min)
                else:
                    lam = min(max(lam * 2.0, 1.0e-3), lam_max)
                stagnation_steps = 0 if (rel_drop > 1.0e-4 or nf_rel_drop > 1.0e-3) else (stagnation_steps + 1)
                accepted = True
                if verbose:
                    print(f"[{tag} LM] Iter {it}: |F| = {norm_f:.2e}, lam = {lam:.1e}")
                break

            lam = min(lam * 5.0, lam_max)
            if lam >= lam_max:
                break

        if not accepted or stagnation_steps >= 8:
            break

    return _check_conv(best_F, best_norm), best_x, best_F, best_norm, iters_done
