# -*- coding: utf-8 -*-
"""面向畸形电网与畸形潮流的高可靠收敛求解引擎（ESPR-Newton）。

ESPR-Newton（Equilibrated Saddle-Point Regularized Newton with Physics-Guided Continuation）
针对高 R/X 比、长短线极端阻抗跨度、负电抗串补、大移相角/非标变比、重负荷临近电压崩溃（SNB）、
显式零阻抗支路耦合及恶劣初值等畸形电网与畸形潮流痛点，集成五个可独立配置的物理与数值模块：

1. 复导纳线性预热（Complex-Admittance Linearized Warm-Start）：
   利用完整复导纳矩阵 Y_bus（保留 R 与 X、移相角与变比），经单次稀疏复 LU 分解与 2 步电流回代，
   快速生成锁定上电压分支的高质量初值，克服传统 DC 潮流在高 R/X 网中失效与平启动盲跳的问题。
2. 轻量迭代 Ruiz 双侧行列均衡（Ruiz Bilateral Equilibration）：
   以 O(nnz) 开销同步均衡稀疏雅可比矩阵的行与列范数（D_r J D_c），压缩多尺度阻抗与拉格朗日乘子导致的病态条件数。
3. 物理护栏与非单调 Zhang-Hager 步长牛顿 + Shamanskii LU 复用：
   结合极坐标电压正界护栏、相角跨度限制、非单调线搜索与安全因子复用，在保持高收敛可靠性的同时兼顾大网计算速度。
4. 免条件数平方的稀疏对称准定增广正则化牛顿（Square-Free SQD Augmented LM + SOC）：
   直接构造 (2n x 2n) 对称准定增广系统 [sqrt(lam)I, J_s; J_s^T, -sqrt(lam)I]，避免形成 J^T J
   带来的条件数平方恶化与 2 跳填充元爆炸；优先复用 MKL PARDISO 对称不定 (mtype=-2) 单次符号分析，
   并在同因子下零分解开销执行二阶校正步（Second-Order Correction, SOC），末期无缝切入纯牛顿精修。
5. 按需自适应物理同伦延拓与不可解性证书（On-Demand Adaptive Homotopy & SNB Certification）：
   仅在前述阶段停滞于非零残差平台时触发，沿物理负荷缩放同伦路径以伪弧长预测-校正穿越极窄 SNB 临界区；
   对超过静态电压稳定极限的真无解工况，精确检测折返点并输出最大可承载负荷系数作为不可解性证书。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional, Tuple
import math
import time

import numpy as np
from scipy.sparse import bmat, csc_matrix, csr_matrix, diags, eye
from scipy.sparse.linalg import splu, spsolve

try:
    from lfcore.solver_common import AdaptiveNewtonFactor, as_solver_csc
except ImportError:  # pragma: no cover
    from solver_common import AdaptiveNewtonFactor, as_solver_csc

try:
    from secore import mkl_pardiso as _mkl_pardiso
except Exception:  # pragma: no cover
    _mkl_pardiso = None


@dataclass
class ESPRConfig:
    """ESPR-Newton 求解器配置（支持消融实验逐项开关各模块）。"""

    use_complex_warm_start: bool = True
    use_ruiz_equilibration: bool = True
    ruiz_iters: int = 3
    use_nonmonotone_damped_nr: bool = True
    use_shamanskii_reuse: bool = True
    use_sqd_augmented_lm: bool = True
    use_second_order_correction: bool = True
    use_homotopy_continuation: bool = True
    use_mkl_sym_indef: bool = True
    nonmonotone_eta: float = 0.85
    max_damped_nr_iter: int = 35
    max_sqd_lm_iter: int = 60
    max_homotopy_steps: int = 120
    max_angle_step: float = 0.85
    min_voltage: float = 0.05


@dataclass
class ESPRDiagnostics:
    """ESPR-Newton 求解过程诊断信息。"""

    converged: bool = False
    stage_used: str = "none"
    iterations: int = 0
    factorizations: int = 0
    backsolves: int = 0
    residual_norm: float = float("inf")
    equil_row_col_ratio_before: float = 1.0
    equil_row_col_ratio_after: float = 1.0
    used_warm_start: bool = False
    used_sqd_mkl: bool = False
    homotopy_status: str = "not_triggered"
    homotopy_max_loading: Optional[float] = None
    elapsed_ms: float = 0.0
    failure_reason: str = ""


# ---------------------------------------------------------------------------
# 模块 1：轻量迭代 Ruiz 双侧行列均衡
# ---------------------------------------------------------------------------


def ruiz_equilibrate_csc(
    J_csc: csc_matrix,
    *,
    num_iters: int = 3,
    eps_floor: float = 1.0e-10,
    scale_clip: float = 1.0e8,
    skip_threshold: float = 20.0,
) -> Tuple[csc_matrix, np.ndarray, np.ndarray, float, float]:
    """对稀疏方阵执行轻量迭代 Ruiz 双侧行列无穷范数均衡：J_eq = diag(d_r) @ J @ diag(d_c)。

    计算复杂度严格为 O(num_iters * nnz)，不改变矩阵稀疏结构。
    当原矩阵行列最大范数跨度已小于 skip_threshold 时，零拷贝直接跳过缩放以消除良态场景额外开销。

    Returns:
        (J_eq_csc, d_r, d_c, spread_before, spread_after)
    """
    n_rows, n_cols = J_csc.shape
    if n_rows == 0 or n_cols == 0 or J_csc.nnz == 0:
        return (
            J_csc,
            np.ones(n_rows, dtype=np.float64),
            np.ones(n_cols, dtype=np.float64),
            1.0,
            1.0,
        )

    raw_data = np.asarray(J_csc.data, dtype=np.float64)
    abs_raw = np.abs(raw_data)
    indptr = J_csc.indptr
    indices = J_csc.indices
    # 单趟 O(nnz) 零拷贝扫描初始行列无穷范数
    r_max = np.zeros(n_rows, dtype=np.float64)
    np.maximum.at(r_max, indices, abs_raw)
    # 利用 indptr 按列最大规约（避免在跳过路径上构造 col_ids 数组）
    c_max = np.zeros(n_cols, dtype=np.float64)
    non_empty = np.flatnonzero(np.diff(indptr) > 0)
    if non_empty.size:
        c_max[non_empty] = np.maximum.reduceat(abs_raw, indptr[non_empty])

    def _spread(rm: np.ndarray, cm: np.ndarray) -> float:
        pos_r = rm[rm > eps_floor]
        pos_c = cm[cm > eps_floor]
        sp_r = float(np.max(pos_r) / np.min(pos_r)) if pos_r.size > 1 else 1.0
        sp_c = float(np.max(pos_c) / np.min(pos_c)) if pos_c.size > 1 else 1.0
        return max(sp_r, sp_c)

    spread_before = _spread(r_max, c_max)
    if skip_threshold > 1.0 and spread_before < skip_threshold:
        ones_r = np.ones(n_rows, dtype=np.float64)
        ones_c = np.ones(n_cols, dtype=np.float64)
        return J_csc, ones_r, ones_c, spread_before, spread_before

    J_eq = J_csc.copy()
    J_eq.data = raw_data.copy()
    data = J_eq.data

    # 仅在确实需要迭代均衡时才构造 col_ids
    col_counts = np.diff(indptr)
    col_ids = np.repeat(np.arange(n_cols, dtype=np.int32), col_counts)

    d_r = np.ones(n_rows, dtype=np.float64)
    d_c = np.ones(n_cols, dtype=np.float64)
    inv_clip = 1.0 / float(scale_clip)

    for _ in range(max(1, int(num_iters))):
        sr = np.where(r_max > eps_floor, 1.0 / np.sqrt(r_max), 1.0)
        sc = np.where(c_max > eps_floor, 1.0 / np.sqrt(c_max), 1.0)
        # 防止极端奇异行/列造成累积缩放越界
        d_r_new = np.clip(d_r * sr, inv_clip, scale_clip)
        d_c_new = np.clip(d_c * sc, inv_clip, scale_clip)
        sr_eff = d_r_new / d_r
        sc_eff = d_c_new / d_c
        data *= sr_eff[indices] * sc_eff[col_ids]
        d_r = d_r_new
        d_c = d_c_new
        abs_v = np.abs(data)
        r_max.fill(0.0)
        np.maximum.at(r_max, indices, abs_v)
        c_max.fill(0.0)
        if non_empty.size:
            c_max[non_empty] = np.maximum.reduceat(abs_v, indptr[non_empty])

    spread_after = _spread(r_max, c_max)
    return J_eq, d_r, d_c, spread_before, spread_after


# ---------------------------------------------------------------------------
# 模块 2：面向高 R/X 与大移相角的复导纳线性预热
# ---------------------------------------------------------------------------


def compute_complex_admittance_warm_start(
    calc,
    *,
    n_sweeps: int = 3,
    min_voltage: float = 0.55,
    max_voltage: float = 1.35,
) -> Optional[np.ndarray]:
    """基于完整复导纳矩阵 Y_bus 的多扫次线性复电流预热（保持 R/X 耦合、移相角与变比特性）。

    物理机理：
    1. 固定平衡节点复电压 V_S（PV 节点按设定幅值先保留自由相角或参与电流平衡）；
    2. 求解空载复电压 V_nl = -Y_UU^{-1} (Y_US V_S)，一步解析传播全部非标变比、大移相角与线路充电压升；
    3. 复用同一份稀疏复数 LU 因子执行 2~3 次负荷电流回代 I_i = (S_i / V_i)^*，
       并按 PV 电压幅值设定值进行幅值投影与 PQ 安全下界护栏，得到锁定高电压上分支的初值向量。
    """
    N = int(getattr(calc, "N", 0))
    if N <= 1 or getattr(calc, "Y", None) is None:
        return None
    slack_mask = np.asarray(calc._slack_mask, dtype=bool)
    fixed_v_mask = np.asarray(calc._fixed_voltage_mask, dtype=bool)
    pv_mask = fixed_v_mask & (~slack_mask)
    if not np.any(slack_mask):
        return None

    u_nodes = np.flatnonzero(~slack_mask)
    s_nodes = np.flatnonzero(slack_mask)
    if u_nodes.size == 0:
        return None

    Y_csc = as_solver_csc(calc.Y)
    # 若存在显式零阻抗支路，给其两端加上高电纳虚拟耦合，使复预热在开关两侧近似等电位
    n_phi = int(getattr(calc, "N_phi", 0))
    if n_phi > 0 and hasattr(calc, "zero_a") and hasattr(calc, "zero_b"):
        zi = np.asarray(calc.zero_a, dtype=np.int64)
        zj = np.asarray(calc.zero_b, dtype=np.int64)
        if zi.size > 0:
            y_tie = np.full(zi.size, 1.0e3 - 1.0e4j, dtype=np.complex128)
            rows = np.concatenate([zi, zj, zi, zj])
            cols = np.concatenate([zi, zj, zj, zi])
            vals = np.concatenate([y_tie, y_tie, -y_tie, -y_tie])
            Y_csc = (Y_csc + csc_matrix((vals, (rows, cols)), shape=(N, N))).tocsc()

    Y_uu = Y_csc[u_nodes, :][:, u_nodes].tocsc()
    Y_us = Y_csc[u_nodes, :][:, s_nodes].tocsc()

    V_init = np.asarray(calc.V_spec, dtype=np.float64)
    th_init = np.asarray(calc.theta_spec, dtype=np.float64)
    V_s = np.where(np.isfinite(V_init[s_nodes]) & (V_init[s_nodes] > 0.1), V_init[s_nodes], 1.0) * np.exp(
        1j * np.where(np.isfinite(th_init[s_nodes]), th_init[s_nodes], 0.0)
    )

    try:
        lu_y = splu(Y_uu, permc_spec="MMD_AT_PLUS_A")
    except Exception:
        try:
            Y_uu_reg = (Y_uu + (1.0e-7 + 1.0e-7j) * eye(u_nodes.size, format="csc", dtype=np.complex128)).tocsc()
            lu_y = splu(Y_uu_reg, permc_spec="MMD_AT_PLUS_A")
        except Exception:
            return None

    rhs_nl = -Y_us.dot(V_s)
    V_nl = np.asarray(lu_y.solve(rhs_nl), dtype=np.complex128)
    if not np.all(np.isfinite(V_nl)):
        return None

    # 汇总各节点的净指定注入功率（近似以名义电压估算 ZIP 负荷）
    V_nom = np.where(np.isfinite(V_init) & (V_init > 0.1), V_init, 1.0)
    P_load, Q_load = calc._calc_load_power(V_nom)
    P_spec = np.asarray(calc.P_spec, dtype=np.float64) - np.asarray(P_load, dtype=np.float64)
    Q_spec = np.asarray(calc.Q_spec, dtype=np.float64) - np.asarray(Q_load, dtype=np.float64)

    V_full = np.ones(N, dtype=np.complex128)
    V_full[s_nodes] = V_s
    V_full[u_nodes] = V_nl

    # 限制空载异常幅值，保持物理合理性
    mag_u = np.abs(V_full[u_nodes])
    ang_u = np.angle(V_full[u_nodes])
    mag_u = np.clip(np.where(mag_u > 1.0e-6, mag_u, 1.0), min_voltage, max_voltage)
    V_full[u_nodes] = mag_u * np.exp(1j * ang_u)
    if np.any(pv_mask):
        pv_idx = np.flatnonzero(pv_mask)
        V_full[pv_idx] = V_init[pv_idx] * np.exp(1j * np.angle(V_full[pv_idx]))

    # 复用 lu_y 执行若干次带阻尼的复电流注入回代（处理重负荷与高 R/X 压降）
    u_is_pv = pv_mask[u_nodes]
    for sweep in range(max(1, int(n_sweeps))):
        # PV 节点无功由当前网络电流估算，以保持其幅值在设定值附近
        if np.any(u_is_pv):
            S_calc_all = V_full * np.conj(Y_csc.dot(V_full))
            Q_eff = Q_spec.copy()
            Q_eff[pv_mask] = np.imag(S_calc_all[pv_mask])
        else:
            Q_eff = Q_spec
        S_u = P_spec[u_nodes] + 1j * Q_eff[u_nodes]
        V_u_safe = np.where(np.abs(V_full[u_nodes]) > 0.2, V_full[u_nodes], 0.2 * np.exp(1j * np.angle(V_full[u_nodes])))
        I_u = np.conj(S_u / V_u_safe)
        V_u_new = V_nl + np.asarray(lu_y.solve(I_u), dtype=np.complex128)
        if not np.all(np.isfinite(V_u_new)):
            break
        # 适度松弛避免超重载工况一步拉入下分支
        omega = 0.7 if sweep == 0 else 0.85
        V_u_blend = (1.0 - omega) * V_full[u_nodes] + omega * V_u_new
        mag = np.abs(V_u_blend)
        ang = np.angle(V_u_blend)
        mag = np.clip(np.where(mag > 1.0e-6, mag, min_voltage), min_voltage, max_voltage)
        V_full[u_nodes] = mag * np.exp(1j * ang)
        if np.any(pv_mask):
            pv_idx = np.flatnonzero(pv_mask)
            V_full[pv_idx] = V_init[pv_idx] * np.exp(1j * np.angle(V_full[pv_idx]))

    x_warm = np.zeros(int(calc.total_vars), dtype=np.float64)
    if calc.n_theta > 0:
        x_warm[: calc.n_theta] = np.angle(V_full[calc.theta_unknown])
    if calc.n_V > 0:
        x_warm[calc.n_theta : calc.n_theta + calc.n_V] = np.abs(V_full[calc.V_unknown])
    if getattr(calc, "N_acac", 0) > 0:
        x_warm[calc.acac_start : calc.acac_start + calc.N_acac * 4] = calc._initial_acac_x()
    if not np.all(np.isfinite(x_warm)):
        return None
    return x_warm


# ---------------------------------------------------------------------------
# 模块 3：免条件数平方的稀疏对称准定（SQD）增广求解器
# ---------------------------------------------------------------------------


def _build_sqd_upper_csr_structure(J_csr: csr_matrix) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """根据均衡雅可比 J (CSR, n x n) 构建对称准定增广矩阵 K(delta) 的上三角 CSR 骨架。

    K(delta) = [[ +delta * I_n,    J       ],
                [  J^T,          -delta * I_n ]]

    上三角仅含 2n + nnz(J) 个非零元：
      - 前 n 行：行 i 包含 (i, i) 与 J 第 i 行全部元素 (i, n + j)；
      - 后 n 行：行 n + j 仅包含单个对角元 (n + j, n + j)。
    """
    n = int(J_csr.shape[0])
    j_indptr = np.asarray(J_csr.indptr, dtype=np.int32)
    j_indices = np.asarray(J_csr.indices, dtype=np.int32)
    j_nnz = int(J_csr.nnz)

    ia = np.empty(2 * n + 1, dtype=np.int32)
    # 前 n 行每行比 J 多 1 个对角元
    row_counts_top = np.diff(j_indptr) + 1
    ia[0] = 0
    np.cumsum(row_counts_top, out=ia[1 : n + 1])
    top_nnz = int(ia[n])
    ia[n + 1 :] = top_nnz + np.arange(1, n + 1, dtype=np.int32)

    total_nnz = top_nnz + n
    ja = np.empty(total_nnz, dtype=np.int32)

    # 顶块对角元位置恰为 ia[:n]
    diag_top_pos = ia[:n].copy()
    diag_bot_pos = top_nnz + np.arange(n, dtype=np.int32)
    ja[diag_top_pos] = np.arange(n, dtype=np.int32)
    ja[diag_bot_pos] = n + np.arange(n, dtype=np.int32)

    # 非对角元素（即 J 的元素）在顶块中的位置
    j_pos_in_upper = np.empty(j_nnz, dtype=np.int32)
    if j_nnz > 0:
        # 每行 J 元素排在该行对角元之后：j_pos = j_idx_flat + row_of_entry + 1
        row_of_j = np.repeat(np.arange(n, dtype=np.int32), np.diff(j_indptr))
        j_pos_in_upper = np.arange(j_nnz, dtype=np.int32) + row_of_j + 1
        ja[j_pos_in_upper] = j_indices + n

    return ia, ja, diag_top_pos, diag_bot_pos, j_pos_in_upper


class SquareFreeAugmentedSolver:
    """免 J^T J 平方化的稀疏对称准定（SQD）增广正则化求解器。

    特性：
    - 求解 [delta I, J_eq; J_eq^T, -delta I] [r; dx_eq] = [-F_eq; 0]，代数精确等价于
      (J_eq^T J_eq + delta^2 I) dx_eq = -J_eq^T F_eq，但条件数保持 O(kappa(J_eq)) 而非 O(kappa^2)；
    - 优先调用 MKL PARDISO 对称不定分解器 (mtype=-2)，同稀疏结构仅做 1 次符号分析；
    - 同一分解因子可立即以零分解开销复用回代（用于二阶校正步 SOC）。
    """

    def __init__(self, *, use_mkl: bool = True) -> None:
        self._use_mkl = bool(use_mkl) and (_mkl_pardiso is not None) and bool(_mkl_pardiso.is_mkl_pardiso_available())
        self._mkl_factor = None
        self._n = 0
        self._ia: Optional[np.ndarray] = None
        self._ja: Optional[np.ndarray] = None
        self._diag_top: Optional[np.ndarray] = None
        self._diag_bot: Optional[np.ndarray] = None
        self._j_pos: Optional[np.ndarray] = None
        self._a_buf: Optional[np.ndarray] = None
        self._last_a: Optional[np.ndarray] = None
        self._last_lu = None
        self._last_j_indptr: Optional[np.ndarray] = None
        self._last_j_indices: Optional[np.ndarray] = None
        self._last_J_csr: Optional[csr_matrix] = None
        self.used_mkl: bool = False
        self.factorizations: int = 0
        self.backsolves: int = 0

    def close(self) -> None:
        if self._mkl_factor is not None:
            try:
                self._mkl_factor.close()
            except Exception:
                pass
            self._mkl_factor = None
        self._last_lu = None

    def update_jacobian(self, J_eq_csc: csc_matrix) -> None:
        """装载新一轮均衡后的雅可比 J_eq；若稀疏模式未变，直接复用 MKL 符号分析句柄。"""
        J_csr = J_eq_csc.tocsr()
        J_csr.sort_indices()
        n = int(J_csr.shape[0])
        self._last_J_csr = J_csr
        self._last_lu = None

        same_pattern = (
            self._n == n
            and self._last_j_indptr is not None
            and self._last_j_indices is not None
            and J_csr.indptr.shape == self._last_j_indptr.shape
            and J_csr.indices.shape == self._last_j_indices.shape
            and np.array_equal(J_csr.indptr, self._last_j_indptr)
            and np.array_equal(J_csr.indices, self._last_j_indices)
        )
        if not same_pattern:
            self.close()
            self._n = n
            self._last_j_indptr = J_csr.indptr.copy()
            self._last_j_indices = J_csr.indices.copy()
            ia, ja, d_top, d_bot, j_pos = _build_sqd_upper_csr_structure(J_csr)
            self._ia = ia
            self._ja = ja
            self._diag_top = d_top
            self._diag_bot = d_bot
            self._j_pos = j_pos
            self._a_buf = np.zeros(ja.size, dtype=np.float64)

        assert self._a_buf is not None and self._j_pos is not None
        if J_csr.nnz > 0:
            self._a_buf[self._j_pos] = J_csr.data

    def factor_and_solve(self, delta: float, rhs_top: np.ndarray) -> Optional[np.ndarray]:
        """对给定阻尼 delta = sqrt(lambda) 执行数值分解并求解 dx_eq（仅返回下半部解向量）。"""
        n = self._n
        if n == 0 or self._last_J_csr is None:
            return np.zeros(0, dtype=np.float64)
        d_val = float(delta)
        rhs = np.zeros(2 * n, dtype=np.float64)
        rhs[:n] = rhs_top

        if self._use_mkl and self._ia is not None and self._ja is not None and self._a_buf is not None:
            self._a_buf[self._diag_top] = d_val
            self._a_buf[self._diag_bot] = -d_val
            try:
                if self._mkl_factor is None:
                    self._mkl_factor = _mkl_pardiso.MKLPardisoSymIndefFactor(
                        2 * n, self._ia, self._ja, a_init=self._a_buf
                    )
                sol = self._mkl_factor.factorize_and_solve(self._a_buf, rhs)
                if sol is not None and np.all(np.isfinite(sol)):
                    self._last_a = self._a_buf.copy()
                    self.used_mkl = True
                    self.factorizations += 1
                    self.backsolves += 1
                    return sol[n:].copy()
            except Exception:
                self.close()
                self._use_mkl = False

        # 纯 SciPy 稀疏 LU 回退（同样构建 2n x 2n 增广矩阵，绝不形成 J^T J）
        I_n = eye(n, format="csc", dtype=np.float64)
        J_csc = self._last_J_csr.tocsc()
        K_csc = bmat([[d_val * I_n, J_csc], [J_csc.T, -d_val * I_n]], format="csc")
        try:
            lu = splu(K_csc, permc_spec="MMD_AT_PLUS_A")
            sol = np.asarray(lu.solve(rhs), dtype=np.float64)
            if np.all(np.isfinite(sol)):
                self._last_lu = lu
                self.factorizations += 1
                self.backsolves += 1
                return sol[n:].copy()
        except Exception:
            self._last_lu = None
        return None

    def solve_reused(self, rhs_top: np.ndarray) -> Optional[np.ndarray]:
        """零额外分解成本复用上一次 SQD 数值因子回代新右端项（用于二阶校正步 SOC）。"""
        n = self._n
        if n == 0:
            return np.zeros(0, dtype=np.float64)
        rhs = np.zeros(2 * n, dtype=np.float64)
        rhs[:n] = rhs_top

        if self._mkl_factor is not None and self._last_a is not None:
            try:
                x_out = np.empty(2 * n, dtype=np.float64)
                err = self._mkl_factor._call(33, self._last_a, rhs, x_out)
                if err == 0 and np.all(np.isfinite(x_out)):
                    self.backsolves += 1
                    return x_out[n:].copy()
            except Exception:
                pass

        if self._last_lu is not None:
            try:
                sol = np.asarray(self._last_lu.solve(rhs), dtype=np.float64)
                if np.all(np.isfinite(sol)):
                    self.backsolves += 1
                    return sol[n:].copy()
            except Exception:
                pass
        return None


# ---------------------------------------------------------------------------
# 通用物理护栏辅助函数
# ---------------------------------------------------------------------------


def _clip_step_physical(
    x_cur: np.ndarray,
    dx: np.ndarray,
    v_idx: np.ndarray,
    a_idx: np.ndarray,
    v_floor: float,
    max_angle_step: float,
) -> float:
    """计算满足电压正界 fraction-to-the-boundary 与相角单步上限的最大安全缩放比例。"""
    scale = 1.0
    if v_idx.size:
        v_cur = x_cur[v_idx]
        dv = dx[v_idx]
        viol = (v_cur + dv) < v_floor
        if np.any(viol):
            dec = viol & (dv < 0.0)
            if np.any(dec):
                margin = v_cur - v_floor
                pinned = dec & (margin <= 0.0)
                if np.any(pinned):
                    dx[v_idx[pinned]] = 0.0
                    dv = dx[v_idx]
                    dec = dec & (~pinned)
                if np.any(dec):
                    cand_s = 0.85 * float(np.min(margin[dec] / (-dv[dec])))
                    scale = min(scale, max(cand_s, 0.0))
                elif not np.any(np.abs(dx) > 0.0):
                    return 0.0
    if a_idx.size and max_angle_step > 0.0:
        max_da = float(np.max(np.abs(dx[a_idx])))
        if max_da > max_angle_step:
            scale = min(scale, float(max_angle_step) / max_da)
    return scale


def _voltage_invalid(x_cur: np.ndarray, x_try: np.ndarray, v_idx: np.ndarray, v_floor: float) -> bool:
    """检查试探态是否越界、非有限或落入非物理负/超低电压区。"""
    if not np.all(np.isfinite(x_try)):
        return True
    if not v_idx.size:
        return False
    v_try = x_try[v_idx]
    if np.any(v_try <= 0.0):
        return True
    low = v_try < v_floor * 0.5
    if not np.any(low):
        return False
    v_old = x_cur[v_idx]
    return bool(np.any(v_try[low] <= v_old[low]))


# ---------------------------------------------------------------------------
# 阶段 A：双侧均衡非单调物理阻尼牛顿 + Shamanskii LU 复用
# ---------------------------------------------------------------------------


def _run_equilibrated_damped_nr(
    x0: np.ndarray,
    eval_res: Callable[[np.ndarray], np.ndarray],
    eval_jac: Callable[[np.ndarray], csc_matrix],
    *,
    tol: float,
    v_idx: np.ndarray,
    a_idx: np.ndarray,
    config: ESPRConfig,
    diag: ESPRDiagnostics,
    eval_sys: Optional[Callable[[np.ndarray], Tuple[np.ndarray, csc_matrix]]] = None,
) -> Tuple[bool, np.ndarray, np.ndarray, float]:
    """执行双侧 Ruiz 均衡 + Zhang-Hager 非单调二次插值线搜索 + Shamanskii LU 复用牛顿求解。"""
    x = x0.copy()
    J_cached: Optional[csc_matrix] = None
    if eval_sys is not None:
        F, J_cached = eval_sys(x)
        F = np.asarray(F, dtype=np.float64).copy()
    else:
        F = np.asarray(eval_res(x), dtype=np.float64).copy()
    norm_f = float(np.linalg.norm(F, np.inf)) if F.size else 0.0
    if not np.all(np.isfinite(F)):
        return False, x, F, float("inf")
    if norm_f < tol and not _voltage_invalid(x, x, v_idx, config.min_voltage):
        return True, x, F, norm_f

    best_x, best_F, best_norm = x.copy(), F.copy(), norm_f
    phi_cur = 0.5 * float(np.dot(F, F))
    C_k = phi_cur
    Q_k = 1.0
    eta = float(config.nonmonotone_eta) if config.use_nonmonotone_damped_nr else 0.0
    v_floor = max(float(config.min_voltage), 1.0e-4)

    adaptive_lu = AdaptiveNewtonFactor(min_size=150) if config.use_shamanskii_reuse else None
    last_d_r: Optional[np.ndarray] = None
    last_d_c: Optional[np.ndarray] = None
    last_scaled = False
    stagnation = 0
    n = int(x.size)

    for _ in range(int(config.max_damped_nr_iter)):
        diag.iterations += 1
        used_reuse = False

        if adaptive_lu is not None and J_cached is None and adaptive_lu.can_reuse(norm_f, n) and (not last_scaled or (last_d_r is not None and last_d_c is not None)):
            try:
                rhs_eq = -(last_d_r * F) if last_scaled else -F
                dx_eq = adaptive_lu.solve_reused(rhs_eq, x, norm_f)
                dx = (last_d_c * dx_eq) if last_scaled else dx_eq
                if np.all(np.isfinite(dx)):
                    used_reuse = True
                    diag.backsolves += 1
            except Exception:
                adaptive_lu.reset()
                used_reuse = False

        if not used_reuse:
            if J_cached is not None:
                J = as_solver_csc(J_cached)
                J_cached = None
            else:
                J = as_solver_csc(eval_jac(x))
            if config.use_ruiz_equilibration:
                J_eq, d_r, d_c, sp_b, sp_a = ruiz_equilibrate_csc(J, num_iters=config.ruiz_iters)
                is_scaled = J_eq is not J
                if diag.equil_row_col_ratio_before == 1.0:
                    diag.equil_row_col_ratio_before = sp_b
                    diag.equil_row_col_ratio_after = sp_a
            else:
                J_eq = J
                d_r = None
                d_c = None
                is_scaled = False

            try:
                lu = splu(J_eq, permc_spec="COLAMD")
                rhs_eq = -(d_r * F) if is_scaled else -F
                dx_eq = np.asarray(lu.solve(rhs_eq), dtype=np.float64)
                dx = (d_c * dx_eq) if is_scaled else dx_eq
                diag.factorizations += 1
                diag.backsolves += 1
            except Exception:
                break
            if not np.all(np.isfinite(dx)):
                break
            last_d_r, last_d_c, last_scaled = d_r, d_c, is_scaled
            if adaptive_lu is not None:
                adaptive_lu.update_factor(lu, norm_f)

        s0 = _clip_step_physical(x, dx, v_idx, a_idx, v_floor, config.max_angle_step)
        if s0 <= 1.0e-8:
            if used_reuse and adaptive_lu is not None:
                adaptive_lu.reset()
                continue
            break

        # 局部收敛盆地（norm_f <= 0.08 且满步安全）：直接走纯牛顿步 + 复用当前 LU 零分解滑行收口
        if norm_f <= 0.08 and s0 >= 0.999:
            x_q = x + dx
            if not _voltage_invalid(x, x_q, v_idx, v_floor):
                F_q = np.asarray(eval_res(x_q), dtype=np.float64).copy()
                if np.all(np.isfinite(F_q)):
                    nf_q = float(np.linalg.norm(F_q, np.inf)) if F_q.size else 0.0
                    if nf_q < tol and (not v_idx.size or bool(np.all(x_q[v_idx] > v_floor))):
                        return True, x_q, F_q, nf_q
                    if nf_q < 0.55 * norm_f:
                        x, F, norm_f = x_q, F_q, nf_q
                        phi_cur = 0.5 * float(np.dot(F, F))
                        if nf_q < best_norm:
                            best_x, best_F, best_norm = x.copy(), F.copy(), norm_f
                        stagnation = 0
                        # 零分解 Shamanskii 连续滑行封口（全规模通用，每次仅 1 次残差 + 三角回代）
                        if (not used_reuse) and config.use_shamanskii_reuse:
                            for _gl in range(4):
                                try:
                                    rhs_g = -(last_d_r * F) if last_scaled else -F
                                    dx_g = np.asarray(lu.solve(rhs_g), dtype=np.float64)
                                    if last_scaled:
                                        dx_g = last_d_c * dx_g
                                    diag.backsolves += 1
                                    if not np.all(np.isfinite(dx_g)):
                                        break
                                    s_g = _clip_step_physical(x, dx_g, v_idx, a_idx, v_floor, config.max_angle_step)
                                    if s_g < 0.85:
                                        break
                                    x_g = x + s_g * dx_g
                                    if _voltage_invalid(x, x_g, v_idx, v_floor):
                                        break
                                    F_g = np.asarray(eval_res(x_g), dtype=np.float64).copy()
                                    if not np.all(np.isfinite(F_g)):
                                        break
                                    nf_g = float(np.linalg.norm(F_g, np.inf)) if F_g.size else 0.0
                                    if nf_g < tol and (not v_idx.size or bool(np.all(x_g[v_idx] > v_floor))):
                                        return True, x_g, F_g, nf_g
                                    if nf_g < 0.30 * norm_f:
                                        x, F, norm_f = x_g, F_g, nf_g
                                        phi_cur = 0.5 * float(np.dot(F, F))
                                        if nf_g < best_norm:
                                            best_x, best_F, best_norm = x.copy(), F.copy(), norm_f
                                    else:
                                        break
                                except Exception:
                                    break
                        continue

        # 远解大踏步阶段：首试满步同步构造 (F, J) 消除下一轮重复装配；遇过冲则二次插值安全回溯
        slope = -2.0 * phi_cur
        alpha = s0
        accepted = False
        ref_merit = C_k if config.use_nonmonotone_damped_nr else phi_cur
        c1 = 1.0e-4

        for ls_it in range(8):
            x_try = x + alpha * dx
            if _voltage_invalid(x, x_try, v_idx, v_floor):
                alpha *= 0.5
                continue
            J_try: Optional[csc_matrix] = None
            if ls_it == 0 and eval_sys is not None and norm_f > 0.08:
                F_try, J_try = eval_sys(x_try)
                F_try = np.asarray(F_try, dtype=np.float64).copy()
            else:
                F_try = np.asarray(eval_res(x_try), dtype=np.float64).copy()
            if not np.all(np.isfinite(F_try)):
                alpha *= 0.5
                continue
            nf_try = float(np.linalg.norm(F_try, np.inf)) if F_try.size else 0.0
            phi_try = 0.5 * float(np.dot(F_try, F_try))

            if nf_try < tol and (not v_idx.size or bool(np.all(x_try[v_idx] > v_floor))):
                return True, x_try, F_try, nf_try

            if phi_try <= ref_merit + c1 * alpha * slope or nf_try < 0.92 * norm_f:
                accepted = True
                prev_best = best_norm
                x, F, norm_f, phi_cur = x_try, F_try, nf_try, phi_try
                J_cached = J_try
                if nf_try < best_norm:
                    best_x, best_F, best_norm = x.copy(), F.copy(), norm_f
                # 大网且未缓存 J_try 时复用 LU 追加零分解追步
                if (
                    (not used_reuse)
                    and J_cached is None
                    and config.use_shamanskii_reuse
                    and adaptive_lu is not None
                    and alpha >= 0.95
                    and nf_try < 0.45 * prev_best
                    and (not last_scaled or (last_d_r is not None and last_d_c is not None))
                ):
                    try:
                        rhs_ex = -(last_d_r * F) if last_scaled else -F
                        dx_ex_eq = adaptive_lu.solve_reused(rhs_ex, x, norm_f)
                        dx_extra = (last_d_c * dx_ex_eq) if last_scaled else dx_ex_eq
                        diag.backsolves += 1
                        if np.all(np.isfinite(dx_extra)):
                            s_ex = _clip_step_physical(x, dx_extra, v_idx, a_idx, v_floor, config.max_angle_step)
                            if s_ex >= 0.8:
                                x_ex = x + s_ex * dx_extra
                                if not _voltage_invalid(x, x_ex, v_idx, v_floor):
                                    F_ex = np.asarray(eval_res(x_ex), dtype=np.float64).copy()
                                    if np.all(np.isfinite(F_ex)):
                                        nf_ex = float(np.linalg.norm(F_ex, np.inf))
                                        if nf_ex < tol and (not v_idx.size or bool(np.all(x_ex[v_idx] > v_floor))):
                                            return True, x_ex, F_ex, nf_ex
                                        if nf_ex < 0.75 * norm_f:
                                            x, F, norm_f = x_ex, F_ex, nf_ex
                                            phi_cur = 0.5 * float(np.dot(F, F))
                                            if nf_ex < best_norm:
                                                best_x, best_F, best_norm = x.copy(), F.copy(), norm_f
                                        else:
                                            adaptive_lu.reset()
                    except Exception:
                        adaptive_lu.reset()
                elif used_reuse and adaptive_lu is not None:
                    rb = adaptive_lu.check_rollback(norm_f)
                    if rb is not None:
                        adaptive_lu.reset()
                if config.use_nonmonotone_damped_nr:
                    Q_new = eta * Q_k + 1.0
                    C_k = (eta * Q_k * C_k + phi_cur) / Q_new
                    Q_k = Q_new
                else:
                    C_k = phi_cur
                if (prev_best - best_norm) / max(prev_best, 1.0e-30) < 1.0e-3 and nf_try >= 0.98 * prev_best:
                    stagnation += 1
                else:
                    stagnation = 0
                break

            # 二次插值缩步（比盲目折半更快定位最优乘子，类似极坐标广义 Iwamoto）
            denom = 2.0 * (phi_try - phi_cur - alpha * slope)
            if denom > 1.0e-30 and ls_it < 5:
                alpha_quad = -(slope * alpha * alpha) / denom
                alpha = float(np.clip(alpha_quad, 0.15 * alpha, 0.65 * alpha))
            else:
                alpha *= 0.5

        if not accepted:
            if used_reuse and adaptive_lu is not None:
                adaptive_lu.reset()
                continue
            break
        if stagnation >= 5:
            break

    return False, best_x, best_F, best_norm


# ---------------------------------------------------------------------------
# 阶段 B：免条件数平方的稀疏对称准定增广 LM + 二阶校正（SOC）+ 末期纯牛顿精修
# ---------------------------------------------------------------------------


def _run_sqd_augmented_lm(
    x0: np.ndarray,
    eval_res: Callable[[np.ndarray], np.ndarray],
    eval_jac: Callable[[np.ndarray], csc_matrix],
    *,
    tol: float,
    v_idx: np.ndarray,
    a_idx: np.ndarray,
    config: ESPRConfig,
    diag: ESPRDiagnostics,
) -> Tuple[bool, np.ndarray, np.ndarray, float]:
    """免 J^T J 平方化的双侧均衡对称准定增广 Levenberg-Marquardt 信赖域求解器。"""
    x = x0.copy()
    F = np.asarray(eval_res(x), dtype=np.float64).copy()
    norm_f = float(np.linalg.norm(F, np.inf)) if F.size else 0.0
    if not np.all(np.isfinite(F)):
        return False, x, F, float("inf")
    v_floor = max(float(config.min_voltage), 1.0e-4)
    if norm_f < tol and not _voltage_invalid(x, x, v_idx, v_floor):
        return True, x, F, norm_f

    best_x, best_F, best_norm = x.copy(), F.copy(), norm_f
    n = int(x.size)

    lam = 1.0e-3
    lam_min = 1.0e-13
    lam_max = 1.0e10
    nu = 2.0  # Nielsen 平滑扩张系数
    stagnation = 0

    sqd_solver = SquareFreeAugmentedSolver(use_mkl=config.use_mkl_sym_indef)
    try:
        for _ in range(int(config.max_sqd_lm_iter)):
            diag.iterations += 1
            J = as_solver_csc(eval_jac(x))
            if config.use_ruiz_equilibration:
                J_eq, d_r, d_c, sp_b, sp_a = ruiz_equilibrate_csc(J, num_iters=config.ruiz_iters)
                if diag.equil_row_col_ratio_before == 1.0:
                    diag.equil_row_col_ratio_before = sp_b
                    diag.equil_row_col_ratio_after = sp_a
            else:
                J_eq = J
                d_r = np.ones(n, dtype=np.float64)
                d_c = np.ones(n, dtype=np.float64)

            # 进入局部二次吸引域且阻尼极小时，优先走 1 步均衡纯牛顿精修
            if norm_f < max(5.0e-2, 1.0e4 * tol) and lam <= 1.0e-5:
                try:
                    dx_eq_nr = np.asarray(splu(J_eq, permc_spec="COLAMD").solve(-(d_r * F)), dtype=np.float64)
                    diag.factorizations += 1
                    diag.backsolves += 1
                    dx_nr = d_c * dx_eq_nr
                    if np.all(np.isfinite(dx_nr)):
                        s_nr = _clip_step_physical(x, dx_nr, v_idx, a_idx, v_floor, config.max_angle_step)
                        if s_nr > 0.0:
                            f2_cur = float(np.dot(F, F))
                            alpha = s_nr
                            nr_ok = False
                            for _ls in range(4):
                                x_try = x + alpha * dx_nr
                                if _voltage_invalid(x, x_try, v_idx, v_floor):
                                    alpha *= 0.5
                                    continue
                                F_try = np.asarray(eval_res(x_try), dtype=np.float64).copy()
                                if not np.all(np.isfinite(F_try)):
                                    alpha *= 0.5
                                    continue
                                nf_try = float(np.linalg.norm(F_try, np.inf))
                                if nf_try < tol and (not v_idx.size or bool(np.all(x_try[v_idx] > v_floor))):
                                    diag.used_sqd_mkl = sqd_solver.used_mkl
                                    diag.factorizations += sqd_solver.factorizations
                                    diag.backsolves += sqd_solver.backsolves
                                    return True, x_try, F_try, nf_try
                                if float(np.dot(F_try, F_try)) < 0.85 * f2_cur:
                                    x, F, norm_f = x_try, F_try, nf_try
                                    if nf_try < best_norm:
                                        best_x, best_F, best_norm = x.copy(), F.copy(), norm_f
                                    lam = max(lam * 0.2, lam_min)
                                    nu = 2.0
                                    stagnation = 0
                                    nr_ok = True
                                    break
                                alpha *= 0.5
                            if nr_ok:
                                continue
                except Exception:
                    pass

            F_eq = d_r * F
            cost_eq = 0.5 * float(np.dot(F_eq, F_eq))
            if not np.isfinite(cost_eq):
                break

            sqd_solver.update_jacobian(J_eq)
            accepted = False

            for _trial in range(14):
                delta = math.sqrt(max(lam, 1.0e-18))
                dx_eq = sqd_solver.factor_and_solve(delta, -F_eq)
                if dx_eq is None:
                    lam = min(lam * nu, lam_max)
                    nu = min(nu * 2.0, 16.0)
                    if lam >= lam_max:
                        break
                    continue

                dx = d_c * dx_eq
                if not np.all(np.isfinite(dx)):
                    lam = min(lam * nu, lam_max)
                    nu = min(nu * 2.0, 16.0)
                    if lam >= lam_max:
                        break
                    continue

                step_scale = _clip_step_physical(x, dx, v_idx, a_idx, v_floor, config.max_angle_step)
                if step_scale <= 0.0:
                    lam = min(lam * nu, lam_max)
                    nu = min(nu * 2.0, 16.0)
                    if lam >= lam_max:
                        break
                    continue

                x_try = x + step_scale * dx
                if _voltage_invalid(x, x_try, v_idx, v_floor):
                    lam = min(lam * nu, lam_max)
                    nu = min(nu * 2.0, 16.0)
                    if lam >= lam_max:
                        break
                    continue

                F_try = np.asarray(eval_res(x_try), dtype=np.float64).copy()
                if not np.all(np.isfinite(F_try)):
                    lam = min(lam * nu, lam_max)
                    nu = min(nu * 2.0, 16.0)
                    if lam >= lam_max:
                        break
                    continue

                nf_try = float(np.linalg.norm(F_try, np.inf))
                if nf_try < tol and (not v_idx.size or bool(np.all(x_try[v_idx] > v_floor))):
                    diag.used_sqd_mkl = sqd_solver.used_mkl
                    diag.factorizations += sqd_solver.factorizations
                    diag.backsolves += sqd_solver.backsolves
                    return True, x_try, F_try, nf_try

                F_eq_try = d_r * F_try
                cost_try = 0.5 * float(np.dot(F_eq_try, F_eq_try))

                # 零额外分解开销的二阶校正步（Second-Order Correction, SOC）：
                # 复用同一份 SQD 因子求解一阶点处的新残差，加速穿越高曲率窄谷！
                if (
                    config.use_second_order_correction
                    and step_scale >= 0.8
                    and np.isfinite(cost_try)
                    and cost_try < 1.2 * cost_eq
                ):
                    dx_eq_soc = sqd_solver.solve_reused(-F_eq_try)
                    if dx_eq_soc is not None:
                        dx_soc = d_c * dx_eq_soc
                        if np.all(np.isfinite(dx_soc)):
                            s_soc = _clip_step_physical(x_try, dx_soc, v_idx, a_idx, v_floor, config.max_angle_step)
                            if s_soc > 0.0:
                                x_soc = x_try + s_soc * dx_soc
                                if not _voltage_invalid(x_try, x_soc, v_idx, v_floor):
                                    F_soc = np.asarray(eval_res(x_soc), dtype=np.float64).copy()
                                    if np.all(np.isfinite(F_soc)):
                                        nf_soc = float(np.linalg.norm(F_soc, np.inf))
                                        if nf_soc < tol and (not v_idx.size or bool(np.all(x_soc[v_idx] > v_floor))):
                                            diag.used_sqd_mkl = sqd_solver.used_mkl
                                            diag.factorizations += sqd_solver.factorizations
                                            diag.backsolves += sqd_solver.backsolves
                                            return True, x_soc, F_soc, nf_soc
                                        F_eq_soc = d_r * F_soc
                                        cost_soc = 0.5 * float(np.dot(F_eq_soc, F_eq_soc))
                                        if np.isfinite(cost_soc) and (cost_soc < cost_try or nf_soc < nf_try):
                                            x_try, F_try, nf_try, cost_try = x_soc, F_soc, nf_soc, cost_soc

                if np.isfinite(cost_try) and (cost_try < cost_eq or nf_try < 0.95 * norm_f):
                    # 计算信赖域预测降幅（无需显式组装 J^T J，仅 1 次稀疏矩阵-向量乘 J_eq @ dx_eff！）
                    dx_eff_eq = step_scale * dx_eq
                    J_dx = J_eq.dot(dx_eff_eq)
                    pred_drop = -float(np.dot(F_eq, J_dx)) - 0.5 * float(np.dot(J_dx, J_dx))
                    actual_drop = cost_eq - cost_try
                    rho = actual_drop / pred_drop if (np.isfinite(pred_drop) and pred_drop > 1.0e-30) else 0.0

                    rel_drop = actual_drop / max(cost_eq, 1.0e-30)
                    nf_rel = (norm_f - nf_try) / max(norm_f, 1.0e-30)

                    x, F, norm_f = x_try, F_try, nf_try
                    if nf_try < best_norm:
                        best_x, best_F, best_norm = x.copy(), F.copy(), norm_f

                    # Nielsen 连续平滑阻尼策略
                    if step_scale >= 0.8 and rho > 0.0:
                        factor_nielsen = max(1.0 / 3.0, 1.0 - (2.0 * rho - 1.0) ** 3)
                        lam = max(lam * factor_nielsen, lam_min)
                        nu = 2.0
                    elif nf_rel >= 0.05:
                        lam = max(lam * 0.5, lam_min)
                        nu = 2.0
                    else:
                        lam = min(max(lam * 1.5, 1.0e-4), lam_max)

                    stagnation = 0 if (rel_drop > 1.0e-4 or nf_rel > 1.0e-3) else (stagnation + 1)
                    accepted = True
                    break

                lam = min(lam * nu, lam_max)
                nu = min(nu * 2.0, 16.0)
                if lam >= lam_max:
                    break

            if not accepted or stagnation >= 8:
                break
    finally:
        diag.used_sqd_mkl = sqd_solver.used_mkl
        diag.factorizations += sqd_solver.factorizations
        diag.backsolves += sqd_solver.backsolves
        sqd_solver.close()

    return False, best_x, best_F, best_norm


# ---------------------------------------------------------------------------
# 阶段 C：按需自适应物理负荷同伦延拓与 SNB 不可解性证书
# ---------------------------------------------------------------------------


def _bordered_solve_equilibrated(
    J_csc: csc_matrix,
    delta_vec: np.ndarray,
    plane: np.ndarray,
    rhs: np.ndarray,
    offset: float,
    diag: ESPRDiagnostics,
) -> Optional[np.ndarray]:
    """求解增广伪弧长边界线性方程：[J, delta; plane_x^T, plane_t] [dx; dt] = [rhs; offset]。"""
    n = int(J_csc.shape[0])
    # 常规点先用单次均衡 LU 消元（速度最快），近折返点回退完整 (n+1)x(n+1) 增广矩阵
    try:
        J_eq, d_r, d_c, _, _ = ruiz_equilibrate_csc(J_csc, num_iters=2)
        permc = "MMD_AT_PLUS_A" if n >= 256 else "COLAMD"
        lu = splu(J_eq, permc_spec=permc)
        diag.factorizations += 1
        v = d_c * np.asarray(lu.solve(-(d_r * delta_vec)), dtype=np.float64)
        diag.backsolves += 1
        if np.any(rhs):
            u = d_c * np.asarray(lu.solve(d_r * rhs), dtype=np.float64)
            diag.backsolves += 1
        else:
            u = np.zeros(n, dtype=np.float64)
        denom = float(plane[-1] + np.dot(plane[:-1], v))
        if abs(denom) > 1.0e-12:
            dt = float(offset - np.dot(plane[:-1], u)) / denom
            step = np.empty(n + 1, dtype=np.float64)
            step[:-1] = u + dt * v
            step[-1] = dt
            if np.all(np.isfinite(step)):
                err = J_csc.dot(step[:-1]) + delta_vec * dt - rhs
                err_inf = float(np.max(np.abs(err), initial=0.0))
                rhs_inf = max(1.0, float(np.max(np.abs(rhs), initial=0.0)))
                if err_inf <= 1.0e-7 * rhs_inf and abs(float(np.dot(plane, step)) - offset) <= 1.0e-7 * max(1.0, abs(offset)):
                    return step
    except Exception:
        pass

    # 近鞍结分岔点（J 接近奇异）构建完整 (n+1)x(n+1) 增广非奇异系统
    try:
        aug = bmat(
            [
                [J_csc, csc_matrix(delta_vec[:, None])],
                [csc_matrix(plane[None, :-1]), csc_matrix(np.array([[plane[-1]]], dtype=np.float64))],
            ],
            format="csc",
        )
        aug_eq, dr_a, dc_a, _, _ = ruiz_equilibrate_csc(aug, num_iters=2)
        b_aug = np.empty(n + 1, dtype=np.float64)
        b_aug[:-1] = rhs
        b_aug[-1] = offset
        lu_a = splu(aug_eq, permc_spec="COLAMD")
        diag.factorizations += 1
        diag.backsolves += 1
        step = dc_a * np.asarray(lu_a.solve(dr_a * b_aug), dtype=np.float64)
        if np.all(np.isfinite(step)):
            return step
    except Exception:
        pass
    return None


def _run_adaptive_physical_homotopy(
    calc,
    *,
    tol: float,
    v_idx: np.ndarray,
    config: ESPRConfig,
    diag: ESPRDiagnostics,
) -> Tuple[bool, Optional[np.ndarray], float]:
    """按需自适应物理负荷缩放同伦延拓（从空载上分支沿伪弧长推进至 t=1，或精确输出 SNB 裕度证书）。

    构造方式：
    - 保持拓扑、平衡/PV 电压幅值、移相角与并联元件完全不变；
    - 定义恒定净注入向量 delta_b = F_target(x) - F_noload(x)（对恒功率注入严格与状态无关，
      若存在 ZIP 负荷则同步随 t 缩放负荷功率基准，保证 t=0 为物理空载态、t=1 为精确目标态）。
    """
    n = int(calc.total_vars)
    if n == 0 or getattr(calc, "N_acac", 0) > 0:
        diag.homotopy_status = "unsupported_topology"
        return False, None, float("inf")

    # 保存原始注入与负荷参数，确保无论成败都在 finally 中完整恢复
    orig_P_spec = calc.P_spec.copy()
    orig_Q_spec = calc.Q_spec.copy()
    orig_const_p = calc._const_p_load.copy()
    orig_const_q = calc._const_q_load.copy()
    orig_pv0 = calc.load_pv0.copy()
    orig_pv1 = calc.load_pv1.copy()
    orig_pv2 = calc.load_pv2.copy()
    orig_qv0 = calc.load_qv0.copy()
    orig_qv1 = calc.load_qv1.copy()
    orig_qv2 = calc.load_qv2.copy()

    has_zip = bool(getattr(calc, "_has_voltage_dependent_load", False))

    def _set_load_scale(t_val: float) -> None:
        calc.P_spec = t_val * orig_P_spec
        calc.Q_spec = t_val * orig_Q_spec
        calc._const_p_load = t_val * orig_const_p
        calc._const_q_load = t_val * orig_const_q
        if has_zip:
            calc.load_pv0 = t_val * orig_pv0
            calc.load_pv1 = t_val * orig_pv1
            calc.load_pv2 = t_val * orig_pv2
            calc.load_qv0 = t_val * orig_qv0
            calc.load_qv1 = t_val * orig_qv1
            calc.load_qv2 = t_val * orig_qv2

    def _eval_scaled(x_vec: np.ndarray, t_val: float, need_jac: bool = False):
        _set_load_scale(t_val)
        if need_jac:
            F_t, J_t = calc._build_newton_system(x_vec, return_jacobian=True, jacobian_format="csc")
            F_t = np.array(F_t, dtype=np.float64, copy=True)
            J_t = J_t.copy()
            # dF/dt：对恒功率与缩放 ZIP 负荷，F(x, t) 对 t 线性！故 dF/dt = F(x, 1) - F(x, 0)
            _set_load_scale(1.0)
            th, v, pr, pi = calc._extract_state_vars(x_vec, update_cache=True)
            dp1, dq1 = calc._calc_power_balance(th, v, pr, pi)
            F1 = np.array(calc._fill_residual(th, v, pr, pi, dp1, dq1), dtype=np.float64, copy=True)

            _set_load_scale(0.0)
            dp0, dq0 = calc._calc_power_balance(th, v, pr, pi)
            F0 = np.array(calc._fill_residual(th, v, pr, pi, dp0, dq0), dtype=np.float64, copy=True)
            dF_dt = F1 - F0
            _set_load_scale(t_val)
            return F_t, J_t, dF_dt
        th, v, pr, pi = calc._extract_state_vars(x_vec, update_cache=True)
        dp, dq = calc._calc_power_balance(th, v, pr, pi)
        return np.array(calc._fill_residual(th, v, pr, pi, dp, dq), dtype=np.float64, copy=True)

    # 非 ZIP 时可一次预计算常量 dF/dt（极大提速！）
    const_dF_dt: Optional[np.ndarray] = None
    v_floor = max(float(config.min_voltage), 1.0e-4)
    a_idx = np.arange(0, int(calc.n_theta), dtype=np.int64)
    n_active_arc = int(calc.n_theta + calc.n_V)

    def _plane_mask(vec: np.ndarray) -> np.ndarray:
        p = vec.copy()
        if n_active_arc < n:
            p[n_active_arc:n] = 0.0
        return p

    try:
        # Step 1: 精确求解 t = 0 空载上分支锚点
        _set_load_scale(0.0)

        x_nl = compute_complex_admittance_warm_start(calc, n_sweeps=1, min_voltage=max(v_floor, 0.3))
        if x_nl is None:
            x_nl = np.zeros(n, dtype=np.float64)
            if calc.n_V > 0:
                x_nl[calc.n_theta : calc.n_theta + calc.n_V] = 1.0

        def _res0(xv: np.ndarray) -> np.ndarray:
            return _eval_scaled(xv, 0.0, need_jac=False)

        def _jac0(xv: np.ndarray) -> csc_matrix:
            _, J0, _ = _eval_scaled(xv, 0.0, need_jac=True)
            return J0

        ok0, x0_sol, _, _ = _run_equilibrated_damped_nr(
            x_nl,
            _res0,
            _jac0,
            tol=min(tol, 1.0e-9),
            v_idx=v_idx,
            a_idx=a_idx,
            config=ESPRConfig(
                use_ruiz_equilibration=True,
                use_nonmonotone_damped_nr=True,
                use_shamanskii_reuse=False,
                max_damped_nr_iter=20,
                min_voltage=v_floor,
            ),
            diag=diag,
        )
        if not ok0:
            ok0, x0_sol, _, _ = _run_sqd_augmented_lm(
                x_nl,
                _res0,
                _jac0,
                tol=min(tol, 1.0e-9),
                v_idx=v_idx,
                a_idx=a_idx,
                config=ESPRConfig(
                    use_ruiz_equilibration=True,
                    use_second_order_correction=True,
                    use_mkl_sym_indef=config.use_mkl_sym_indef,
                    max_sqd_lm_iter=30,
                    min_voltage=v_floor,
                ),
                diag=diag,
            )
        if not ok0:
            diag.homotopy_status = "noload_failed"
            return False, None, float("inf")

        if not has_zip:
            _, _, const_dF_dt = _eval_scaled(x0_sol, 0.0, need_jac=True)

        def _sys_at(x_vec: np.ndarray, t_val: float):
            if const_dF_dt is not None:
                _set_load_scale(t_val)
                F_t, J_t = calc._build_newton_system(x_vec, return_jacobian=True, jacobian_format="csc")
                return F_t, J_t, const_dF_dt
            return _eval_scaled(x_vec, t_val, need_jac=True)

        fixed_plane = np.zeros(n + 1, dtype=np.float64)
        fixed_plane[-1] = 1.0
        corr_tol = min(tol, 1.0e-8)

        def _correct(pred: np.ndarray, plane: np.ndarray, radius: float):
            y = pred.copy()
            for k in range(10):
                if not np.all(np.isfinite(y)):
                    return None
                if v_idx.size and bool(np.any(y[v_idx] <= v_floor * 0.5)):
                    return None
                if np.isfinite(radius) and float(np.linalg.norm(_plane_mask(y - pred))) > radius:
                    return None
                F_y, J_y, dF_dt = _sys_at(y[:-1], float(y[-1]))
                gap = float(np.dot(plane, pred - y))
                err = float(np.max(np.abs(F_y), initial=0.0))
                if err < corr_tol and abs(gap) < corr_tol:
                    tang = _bordered_solve_equilibrated(J_y, dF_dt, plane, np.zeros(n, dtype=np.float64), 1.0, diag)
                    if tang is None:
                        return None
                    tnorm = float(np.linalg.norm(_plane_mask(tang)))
                    if tnorm <= 1.0e-15 or not np.isfinite(tnorm):
                        return None
                    tang /= tnorm
                    return y, tang, k
                step = _bordered_solve_equilibrated(J_y, dF_dt, plane, -F_y, gap, diag)
                if step is None:
                    return None
                diag.iterations += 1
                y = y + step
            return None

        # 计算起点切向量
        start = _correct(np.r_[x0_sol, 0.0], fixed_plane, float("inf"))
        if start is None:
            diag.homotopy_status = "start_tangent_failed"
            return False, None, float("inf")
        z, tang, _ = start
        max_t_seen = float(z[-1])

        # 自适应步长伪弧长推进
        step_cap = 0.65
        step = 0.25 / max(float(np.linalg.norm(_plane_mask(tang))), 1.0e-8)

        def _polish_target(z_left: np.ndarray, z_right: np.ndarray) -> Tuple[bool, Optional[np.ndarray], float]:
            """在跨越 t=1 后插值并精确校正至 t=1，随后在原目标系统上做纯牛顿精修。"""
            denom = float(z_right[-1] - z_left[-1])
            if abs(denom) > 1.0e-15:
                alpha = float(np.clip((1.0 - z_left[-1]) / denom, 0.0, 1.0))
                guess = z_left + alpha * (z_right - z_left)
            else:
                guess = z_right.copy()
            guess[-1] = 1.0

            # 恢复完整目标参数做最终精修
            _set_load_scale(1.0)

            def _res_t1(xv: np.ndarray) -> np.ndarray:
                th, v, pr, pi = calc._extract_state_vars(xv, update_cache=True)
                dp, dq = calc._calc_power_balance(th, v, pr, pi)
                return calc._fill_residual(th, v, pr, pi, dp, dq)

            def _jac_t1(xv: np.ndarray) -> csc_matrix:
                _, J1 = calc._build_newton_system(xv, return_jacobian=True, jacobian_format="csc")
                return J1

            ok_fin, x_fin, _, nf_fin = _run_equilibrated_damped_nr(
                guess[:-1],
                _res_t1,
                _jac_t1,
                tol=tol,
                v_idx=v_idx,
                a_idx=a_idx,
                config=ESPRConfig(
                    use_ruiz_equilibration=True,
                    use_nonmonotone_damped_nr=True,
                    use_shamanskii_reuse=False,
                    max_damped_nr_iter=15,
                    min_voltage=v_floor,
                ),
                diag=diag,
            )
            if ok_fin:
                diag.homotopy_status = "target_reached"
                diag.homotopy_max_loading = 1.0
                return True, x_fin, nf_fin
            ok_fin2, x_fin2, _, nf_fin2 = _run_sqd_augmented_lm(
                guess[:-1],
                _res_t1,
                _jac_t1,
                tol=tol,
                v_idx=v_idx,
                a_idx=a_idx,
                config=ESPRConfig(
                    use_ruiz_equilibration=True,
                    use_second_order_correction=True,
                    use_mkl_sym_indef=config.use_mkl_sym_indef,
                    max_sqd_lm_iter=20,
                    min_voltage=v_floor,
                ),
                diag=diag,
            )
            if ok_fin2:
                diag.homotopy_status = "target_reached"
                diag.homotopy_max_loading = 1.0
                return True, x_fin2, nf_fin2
            return False, x_fin2, nf_fin2

        for _ in range(int(config.max_homotopy_steps)):
            plane = _plane_mask(tang)
            p_norm = float(np.linalg.norm(plane))
            if p_norm <= 1.0e-15:
                break
            plane_unit = plane / p_norm
            step = min(step, step_cap)

            cand = None
            for _halve in range(12):
                # 若预测显著超出 t=1，先试探直达 t=1 附近
                s_try = step
                if tang[-1] > 1.0e-6 and z[-1] + s_try * tang[-1] > 1.05:
                    s_try = (1.02 - z[-1]) / tang[-1]
                cand = _correct(z + s_try * tang, plane_unit, max(0.8 * s_try, 0.25))
                if cand is not None:
                    step = s_try
                    break
                step *= 0.5

            if cand is None:
                diag.homotopy_status = "correction_failed"
                diag.homotopy_max_loading = max_t_seen
                return False, None, float("inf")

            y, tang_new, n_corr = cand
            max_t_seen = max(max_t_seen, float(y[-1]))

            # 情况 1：顺利跨过或抵达 t = 1
            if y[-1] >= 1.0 - 1.0e-12:
                ok_t, x_t, nf_t = _polish_target(z, y)
                if ok_t:
                    return True, x_t, nf_t

            # 情况 2：切向量 t 分量翻负，检测到鞍结分岔点（SNB 电压崩溃折返点）
            if tang_new[-1] <= 0.0:
                left, right = z, y
                t_up, t_dn = float(tang[-1]), float(tang_new[-1])
                peak_t = max(float(left[-1]), float(right[-1]))
                # 二分/割线精确定位 SNB 折返点，检查顶点是否已 >= 1.0
                for _ref in range(14):
                    chord = _plane_mask(right - left)
                    c_len = float(np.linalg.norm(chord))
                    if c_len <= 1.0e-6:
                        break
                    alpha = float(np.clip(t_up / max(t_up - t_dn, 1.0e-12), 0.15, 0.85))
                    mid = _correct(left + alpha * (right - left), chord / c_len, 0.6 * c_len)
                    if mid is None:
                        mid = _correct(0.5 * (left + right), chord / c_len, 0.6 * c_len)
                    if mid is None:
                        break
                    y_m, tm, _ = mid
                    peak_t = max(peak_t, float(y_m[-1]))
                    if y_m[-1] >= 1.0 - 1.0e-10:
                        ok_t, x_t, nf_t = _polish_target(left, y_m)
                        if ok_t:
                            return True, x_t, nf_t
                    if tm[-1] > 0.0:
                        left, t_up = y_m, float(tm[-1])
                    else:
                        right, t_dn = y_m, float(tm[-1])

                diag.homotopy_status = "unsolvable_snb"
                diag.homotopy_max_loading = peak_t
                diag.failure_reason = (
                    f"物理同伦延拓检测到鞍结分岔崩溃极限 (SNB)，最大可承载负荷系数 t_max={peak_t:.5f} < 1.0"
                )
                return False, None, float("inf")

            # 自适应步长增长控制
            turn = float(np.linalg.norm(_plane_mask(tang_new - tang)))
            growth = min(2.0, max(0.5, 0.18 / max(turn, 1.0e-12)))
            if n_corr > 4:
                growth = min(growth, 0.7)
            drop = float(tang[-1] - tang_new[-1])
            if drop > 0.0:
                growth = min(growth, max(0.2, 1.15 * float(tang_new[-1]) / drop))
            step = min(step_cap, max(1.0e-5, step * growth))
            z, tang = y, tang_new

        diag.homotopy_status = "step_limit"
        diag.homotopy_max_loading = max_t_seen
        return False, None, float("inf")
    finally:
        calc.P_spec = orig_P_spec
        calc.Q_spec = orig_Q_spec
        calc._const_p_load = orig_const_p
        calc._const_q_load = orig_const_q
        calc.load_pv0 = orig_pv0
        calc.load_pv1 = orig_pv1
        calc.load_pv2 = orig_pv2
        calc.load_qv0 = orig_qv0
        calc.load_qv1 = orig_qv1
        calc.load_qv2 = orig_qv2


# ---------------------------------------------------------------------------
# 顶层统一入口：ESPR-Newton 求解器
# ---------------------------------------------------------------------------


def run_espr_newton_ac(
    calc,
    x_start: np.ndarray,
    *,
    tol: Optional[float] = None,
    config: Optional[ESPRConfig] = None,
    x_warm_hint: Optional[np.ndarray] = None,
) -> Tuple[bool, np.ndarray, float, ESPRDiagnostics]:
    """在 ACPowerFlowCalc 实例上运行 ESPR-Newton 高可靠潮流求解流程。

    流程阶梯（兼顾速度与极端畸形可靠性）：
    1. 复导纳线性预热（可选，锁定上电压分支）；
    2. 双侧 Ruiz 均衡 + Zhang-Hager 非单调物理阻尼牛顿 + Shamanskii LU 复用；
    3. 免条件数平方的稀疏对称准定（SQD）增广正则化牛顿 + 二阶校正（SOC）+ 末期纯牛顿精修；
    4. 按需自适应物理负荷同伦延拓 + SNB 不可解性证书。
    """
    t0 = time.perf_counter()
    cfg = config if config is not None else ESPRConfig(min_voltage=float(calc.min_voltage))
    eff_tol = float(calc.tol if tol is None else tol)
    v_floor = max(float(calc.min_voltage), float(cfg.min_voltage), 1.0e-4)
    v_idx = np.arange(int(calc.n_theta), int(calc.n_theta + calc.n_V), dtype=np.int64)
    a_idx = np.arange(0, int(calc.n_theta), dtype=np.int64)

    diag = ESPRDiagnostics()

    def _eval_res(cand_x: np.ndarray) -> np.ndarray:
        th, v, pr, pi = calc._extract_state_vars(cand_x, update_cache=True)
        dp, dq = calc._calc_power_balance(th, v, pr, pi)
        return calc._fill_residual(th, v, pr, pi, dp, dq)

    def _eval_jac(cand_x: np.ndarray) -> csc_matrix:
        _, jac = calc._build_newton_system(cand_x, return_jacobian=True, jacobian_format="csc")
        return jac

    def _eval_sys(cand_x: np.ndarray) -> Tuple[np.ndarray, csc_matrix]:
        f_v, jac = calc._build_newton_system(cand_x, return_jacobian=True, jacobian_format="csc")
        return np.asarray(f_v, dtype=np.float64).copy(), as_solver_csc(jac)

    def _valid_solution(x_cand: np.ndarray, nf: float) -> bool:
        if not (np.isfinite(nf) and nf < eff_tol):
            return False
        _, v_chk, _, _ = calc._extract_state_vars(x_cand, update_cache=False)
        if v_chk.size and (not np.all(np.isfinite(v_chk)) or bool(np.any(v_chk <= float(calc.min_voltage)))):
            return False
        return True

    # 常规初值延迟复导纳预热；中小网高失配（||F||>1.0）按残差择优；恶劣初值比较复导纳预热与干净平启动择优
    x0_arr = np.asarray(x_start, dtype=np.float64).copy()
    has_poor_init = False
    if v_idx.size and bool(np.any(np.abs(x0_arr[v_idx] - 1.0) > 0.18)):
        has_poor_init = True
    if a_idx.size and bool(np.any(np.abs(x0_arr[a_idx]) > 0.25)):
        has_poor_init = True

    candidates = []
    defer_warm = not has_poor_init
    if cfg.use_complex_warm_start and (not defer_warm):
        x_flat = np.zeros_like(x0_arr)
        if v_idx.size:
            x_flat[v_idx] = 1.0
        x_cw = compute_complex_admittance_warm_start(calc, n_sweeps=3, min_voltage=max(v_floor, 0.50))
        if x_cw is not None:
            diag.used_warm_start = True
            nf_cw = float(np.linalg.norm(_eval_res(x_cw), np.inf))
            nf_fl = float(np.linalg.norm(_eval_res(x_flat), np.inf))
            if np.isfinite(nf_fl) and (not np.isfinite(nf_cw) or nf_fl < 0.85 * nf_cw):
                candidates.append(("flat_clean", x_flat))
                candidates.append(("complex_warm", x_cw))
            else:
                candidates.append(("complex_warm", x_cw))
                candidates.append(("flat_clean", x_flat))
        else:
            candidates.append(("flat_clean", x_flat))
        candidates.append(("given_start", x0_arr))
    elif cfg.use_complex_warm_start and x0_arr.size < 400:
        nf_g = float(np.linalg.norm(_eval_res(x0_arr), np.inf))
        if (not np.isfinite(nf_g)) or nf_g > 1.2:
            x_cw = compute_complex_admittance_warm_start(calc, n_sweeps=3, min_voltage=max(v_floor, 0.50))
            if x_cw is not None:
                diag.used_warm_start = True
                defer_warm = False
                nf_cw = float(np.linalg.norm(_eval_res(x_cw), np.inf))
                if np.isfinite(nf_cw) and nf_cw < nf_g:
                    candidates.append(("complex_warm", x_cw))
                    candidates.append(("given_start", x0_arr))
                else:
                    candidates.append(("given_start", x0_arr))
                    candidates.append(("complex_warm", x_cw))
            else:
                candidates.append(("given_start", x0_arr))
        else:
            candidates.append(("given_start", x0_arr))
    else:
        candidates.append(("given_start", x0_arr))
    if x_warm_hint is not None:
        candidates.append(("ppc_warm", np.asarray(x_warm_hint, dtype=np.float64).copy()))

    best_x = x0_arr.copy()
    best_norm = float("inf")

    # 阶段 1：双侧均衡非单调物理阻尼牛顿（极速通道）
    if cfg.use_nonmonotone_damped_nr:
        for label, x_init in candidates:
            ok, x_out, _, nf_out = _run_equilibrated_damped_nr(
                x_init,
                _eval_res,
                _eval_jac,
                tol=eff_tol,
                v_idx=v_idx,
                a_idx=a_idx,
                config=cfg,
                diag=diag,
                eval_sys=_eval_sys,
            )
            if ok and _valid_solution(x_out, nf_out):
                # 延迟预热求得低压解（min V < 0.62）时，用复导纳预热复验以防误落低电压下分支
                if defer_warm and cfg.use_complex_warm_start and label == "given_start" and v_idx.size and float(np.min(x_out[v_idx])) < 0.62:
                    x_cw = compute_complex_admittance_warm_start(calc, n_sweeps=3, min_voltage=max(v_floor, 0.50))
                    if x_cw is not None:
                        diag.used_warm_start = True
                        ok_u, x_u, _, nf_u = _run_equilibrated_damped_nr(
                            x_cw, _eval_res, _eval_jac, tol=eff_tol, v_idx=v_idx, a_idx=a_idx, config=cfg, diag=diag, eval_sys=_eval_sys
                        )
                        if ok_u and _valid_solution(x_u, nf_u) and float(np.mean(x_u[v_idx])) > float(np.mean(x_out[v_idx])) + 1.0e-3:
                            x_out, nf_out, label = x_u, nf_u, "complex_warm"
                diag.converged = True
                diag.stage_used = f"equil_damped_nr({label})"
                diag.residual_norm = float(nf_out)
                diag.elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return True, x_out, float(nf_out), diag
            if np.isfinite(nf_out) and nf_out < best_norm:
                best_x, best_norm = x_out.copy(), float(nf_out)
        if defer_warm and cfg.use_complex_warm_start:
            x_cw = compute_complex_admittance_warm_start(calc, n_sweeps=3, min_voltage=max(v_floor, 0.50))
            if x_cw is not None:
                diag.used_warm_start = True
                candidates.insert(0, ("complex_warm", x_cw))
                ok, x_out, _, nf_out = _run_equilibrated_damped_nr(
                    x_cw,
                    _eval_res,
                    _eval_jac,
                    tol=eff_tol,
                    v_idx=v_idx,
                    a_idx=a_idx,
                    config=cfg,
                    diag=diag,
                    eval_sys=_eval_sys,
                )
                if ok and _valid_solution(x_out, nf_out):
                    diag.converged = True
                    diag.stage_used = "equil_damped_nr(complex_warm)"
                    diag.residual_norm = float(nf_out)
                    diag.elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    return True, x_out, float(nf_out), diag
                if np.isfinite(nf_out) and nf_out < best_norm:
                    best_x, best_norm = x_out.copy(), float(nf_out)

    # 阶段 2：免条件数平方的稀疏对称准定增广 LM + 二阶校正
    if cfg.use_sqd_augmented_lm:
        sqd_starts = []
        if best_norm < float("inf"):
            sqd_starts.append(("best_after_nr", best_x))
        # 追加复导纳预热初值（若与 best_x 不同）
        if candidates and float(np.linalg.norm(candidates[0][1] - best_x, np.inf)) > 0.05:
            sqd_starts.append(candidates[0])
        for label, x_init in sqd_starts:
            ok, x_out, _, nf_out = _run_sqd_augmented_lm(
                x_init,
                _eval_res,
                _eval_jac,
                tol=eff_tol,
                v_idx=v_idx,
                a_idx=a_idx,
                config=cfg,
                diag=diag,
            )
            if ok and _valid_solution(x_out, nf_out):
                diag.converged = True
                diag.stage_used = f"sqd_augmented_lm({label})"
                diag.residual_norm = float(nf_out)
                diag.elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return True, x_out, float(nf_out), diag
            if np.isfinite(nf_out) and nf_out < best_norm:
                best_x, best_norm = x_out.copy(), float(nf_out)

    # 阶段 3：按需自适应物理同伦延拓 + SNB 不可解性证书
    if cfg.use_homotopy_continuation:
        ok_h, x_h, nf_h = _run_adaptive_physical_homotopy(
            calc,
            tol=eff_tol,
            v_idx=v_idx,
            config=cfg,
            diag=diag,
        )
        if ok_h and x_h is not None and _valid_solution(x_h, nf_h):
            diag.converged = True
            diag.stage_used = "adaptive_physical_homotopy"
            diag.residual_norm = float(nf_h)
            diag.elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return True, x_h, float(nf_h), diag

    diag.converged = False
    diag.residual_norm = float(best_norm)
    diag.elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if not diag.failure_reason:
        diag.failure_reason = f"ESPR-Newton 未收敛，最佳残差 |F|={best_norm:.2e}"
    return False, best_x, float(best_norm), diag


# ---------------------------------------------------------------------------
# 交直流混联电网（Hybrid AC/DC + VSC-MTDC）统一高可靠求解扩展
# ---------------------------------------------------------------------------


def compute_hybrid_physical_warm_start(
    hybrid_calc,
    *,
    n_sweeps: int = 3,
    min_voltage: float = 0.50,
    max_voltage: float = 1.35,
) -> Optional[np.ndarray]:
    """交直流双侧物理线性预热（AC 复导纳 + DC 电导网络 + VSC 功率状态协同估算）。

    物理机理：
    1. 交流侧：基于完整复导纳矩阵 Y_ac（保留高 R/X、移相角、非标变比），并叠加上已知定功率换流器
       （P_ac/Q_ac 控制站）的近似注入，经单次复 LU 与 2~3 次电流回代获得上分支交流电压相角；
    2. 直流侧：基于直流电导矩阵 G_dc，将直流平衡节点与定直流电压（V_dc 控制）换流器端节点共同作为
       电压锚点，经单次稀疏实 LU 与 2~3 次恒功率电流回代获得锁定上分支的直流电压分布；
    3. 换流器状态：定功率站取设定值，定压站由直流网络计算电流反推净功率并初始化非零微幅值，
       规避冷平启动零流点 I_ac = sqrt(P^2+Q^2)/V 的不可微奇异性。
    """
    n_tot = int(getattr(hybrid_calc, "total_vars", 0))
    if n_tot <= 0 or getattr(hybrid_calc, "fluid_calcs", None):
        return None
    ac = getattr(hybrid_calc, "ac_calc", None)
    dc = getattr(hybrid_calc, "dc_calc", None)
    x_warm = np.asarray(hybrid_calc.x, dtype=np.float64).copy()

    # 1) 直流侧物理电导预热
    V_dc_est = None
    if dc is not None and int(getattr(hybrid_calc, "dc_size", 0)) > 0 and getattr(dc, "G", None) is not None:
        N_dc = int(dc.N)
        G_csc = as_solver_csc(dc.G).astype(np.float64)
        # 收集全部直流定压锚点：DC 平衡节点 + DCAC 定 V_dc 换流器节点
        anchor_v = {}
        if hasattr(dc, "slack_node_arr") and dc.slack_node_arr.size:
            for pos_i, val_i in zip(dc.slack_node_arr.tolist(), dc.slack_value_arr.tolist()):
                anchor_v[int(pos_i)] = float(val_i)
        n_dcac = int(getattr(hybrid_calc, "N_dcac", 0))
        if n_dcac > 0 and hasattr(hybrid_calc, "dcac_ctrl_dc_v_mask"):
            for k in np.flatnonzero(hybrid_calc.dcac_ctrl_dc_v_mask).tolist():
                pos_d = int(hybrid_calc.dcac_dc_pos[k])
                val_d = float(hybrid_calc.dcac_v_dc_set[k])
                if np.isfinite(val_d) and val_d > 0.1:
                    anchor_v[pos_d] = val_d
        # 若存在直流零阻抗支路，添加高电导虚拟耦合以在预热中维持等电位
        if hasattr(dc, "zero_i") and hasattr(dc, "zero_j") and dc.zero_i.size > 0:
            zi = np.asarray(dc.zero_i, dtype=np.int64)
            zj = np.asarray(dc.zero_j, dtype=np.int64)
            g_tie = np.full(zi.size, 1.0e4, dtype=np.float64)
            rows = np.concatenate([zi, zj, zi, zj])
            cols = np.concatenate([zi, zj, zj, zi])
            vals = np.concatenate([g_tie, g_tie, -g_tie, -g_tie])
            G_csc = (G_csc + csc_matrix((vals, (rows, cols)), shape=(N_dc, N_dc))).tocsc()

        if anchor_v:
            s_dc = np.array(sorted(anchor_v.keys()), dtype=np.int64)
            v_s_dc = np.array([anchor_v[i] for i in s_dc], dtype=np.float64)
            s_mask = np.zeros(N_dc, dtype=bool)
            s_mask[s_dc] = True
            u_dc = np.flatnonzero(~s_mask)

            V_dc_est = np.ones(N_dc, dtype=np.float64)
            V_dc_est[s_dc] = v_s_dc

            if u_dc.size > 0:
                G_uu = G_csc[u_dc, :][:, u_dc].tocsc()
                G_us = G_csc[u_dc, :][:, s_dc].tocsc()
                lu_g = None
                try:
                    lu_g = splu(G_uu, permc_spec="MMD_AT_PLUS_A")
                except Exception:
                    try:
                        lu_g = splu((G_uu + 1.0e-7 * eye(u_dc.size, format="csc")).tocsc(), permc_spec="MMD_AT_PLUS_A")
                    except Exception:
                        lu_g = None
                if lu_g is not None:
                    # 构造直流侧恒功率净注入（原 P_const 叠加定功率换流器直流注入近似）
                    P_dc_net = np.asarray(dc.P_const, dtype=np.float64).copy()
                    I_sh = np.asarray(dc.I_shunt, dtype=np.float64).copy()
                    if n_dcac > 0:
                        for k in range(n_dcac):
                            pos_d = int(hybrid_calc.dcac_dc_pos[k])
                            if bool(hybrid_calc.dcac_ctrl_dc_p_mask[k]):
                                P_dc_net[pos_d] -= float(hybrid_calc.dcac_p_dc_set[k])
                            elif bool(hybrid_calc.dcac_ctrl_ac_p_mask[k]):
                                # 忽略损耗一阶近似：P_dc ≈ -P_ac
                                P_dc_net[pos_d] += float(hybrid_calc.dcac_p_ac_set[k])
                    rhs_nl = -G_us.dot(v_s_dc) - I_sh[u_dc]
                    v_nl = np.asarray(lu_g.solve(rhs_nl), dtype=np.float64)
                    if np.all(np.isfinite(v_nl)):
                        V_dc_est[u_dc] = np.clip(v_nl, min_voltage, max_voltage)
                        for sw in range(max(1, int(n_sweeps))):
                            v_safe = np.maximum(V_dc_est[u_dc], 0.25)
                            i_inj = P_dc_net[u_dc] / v_safe
                            v_new = v_nl + np.asarray(lu_g.solve(i_inj), dtype=np.float64)
                            if not np.all(np.isfinite(v_new)):
                                break
                            omega = 0.65 if sw == 0 else 0.85
                            V_dc_est[u_dc] = np.clip((1.0 - omega) * V_dc_est[u_dc] + omega * v_new, min_voltage, max_voltage)
            x_warm[hybrid_calc.ac_size : hybrid_calc.ac_size + N_dc] = V_dc_est

    # 2) 交流侧复导纳预热（含定功率换流器交流注入近似）
    if ac is not None and int(getattr(hybrid_calc, "ac_size", 0)) > 0:
        orig_P_spec = ac.P_spec.copy()
        orig_Q_spec = ac.Q_spec.copy()
        try:
            n_dcac = int(getattr(hybrid_calc, "N_dcac", 0))
            if n_dcac > 0:
                for k in range(n_dcac):
                    pos_a = int(hybrid_calc.dcac_ac_pos[k])
                    if bool(hybrid_calc.dcac_ctrl_ac_p_mask[k]):
                        ac.P_spec[pos_a] -= float(hybrid_calc.dcac_p_ac_set[k])
                    elif bool(hybrid_calc.dcac_ctrl_dc_p_mask[k]):
                        ac.P_spec[pos_a] += float(hybrid_calc.dcac_p_dc_set[k])
                    if bool(hybrid_calc.dcac_ctrl_q_mask[k]):
                        ac.Q_spec[pos_a] -= float(hybrid_calc.dcac_q_ac_set[k])
            x_ac_w = compute_complex_admittance_warm_start(ac, n_sweeps=n_sweeps, min_voltage=min_voltage, max_voltage=max_voltage)
            if x_ac_w is not None and x_ac_w.size == hybrid_calc.ac_size:
                x_warm[: hybrid_calc.ac_size] = x_ac_w
        finally:
            ac.P_spec = orig_P_spec
            ac.Q_spec = orig_Q_spec

    # 3) 换流器功率状态 [P_dc, P_ac, Q_ac] 协同初始化
    n_dcac = int(getattr(hybrid_calc, "N_dcac", 0))
    if n_dcac > 0:
        dcac_slice = x_warm[hybrid_calc.dcac_start : hybrid_calc.dcac_start + n_dcac * 3].reshape(n_dcac, 3)
        dc_net_p = None
        if dc is not None and V_dc_est is not None and getattr(dc, "G", None) is not None:
            dc_net_p = V_dc_est * (dc.G.dot(V_dc_est) + dc.I_shunt) - dc.P_const
        for k in range(n_dcac):
            if bool(hybrid_calc.dcac_ctrl_dc_p_mask[k]):
                p_dc_0 = float(hybrid_calc.dcac_p_dc_set[k])
                p_ac_0 = -p_dc_0
            elif bool(hybrid_calc.dcac_ctrl_ac_p_mask[k]):
                p_ac_0 = float(hybrid_calc.dcac_p_ac_set[k])
                p_dc_0 = -p_ac_0
            elif dc_net_p is not None and bool(hybrid_calc.dcac_ctrl_dc_v_mask[k]):
                pos_d = int(hybrid_calc.dcac_dc_pos[k])
                p_dc_0 = float(-dc_net_p[pos_d])
                p_ac_0 = -p_dc_0
            else:
                p_dc_0 = float(dcac_slice[k, 0])
                p_ac_0 = float(dcac_slice[k, 1])
            q_ac_0 = float(hybrid_calc.dcac_q_ac_set[k]) if bool(hybrid_calc.dcac_ctrl_q_mask[k]) else float(dcac_slice[k, 2])
            # 防止零流原点不可微奇异，加 1e-4 微幅初值偏置（不改变目标方程）
            if abs(p_ac_0) < 1.0e-5 and abs(q_ac_0) < 1.0e-5:
                p_ac_0 = 1.0e-4
                p_dc_0 = -1.0e-4
            dcac_slice[k, 0] = p_dc_0
            dcac_slice[k, 1] = p_ac_0
            dcac_slice[k, 2] = q_ac_0
        x_warm[hybrid_calc.dcac_start : hybrid_calc.dcac_start + n_dcac * 3] = dcac_slice.ravel()

    if not np.all(np.isfinite(x_warm)):
        return None
    return x_warm


def _hybrid_voltage_and_angle_indices(hybrid_calc) -> Tuple[np.ndarray, np.ndarray]:
    """提取交直流混联全局状态向量中的交流/直流电压索引与交流相角索引。"""
    v_parts = []
    a_parts = []
    ac = getattr(hybrid_calc, "ac_calc", None)
    dc = getattr(hybrid_calc, "dc_calc", None)
    ac_size = int(getattr(hybrid_calc, "ac_size", 0))
    dc_size = int(getattr(hybrid_calc, "dc_size", 0))
    if ac is not None and ac_size > 0:
        if ac.n_theta > 0:
            a_parts.append(np.arange(0, ac.n_theta, dtype=np.int64))
        if ac.n_V > 0:
            v_parts.append(np.arange(ac.n_theta, ac.n_theta + ac.n_V, dtype=np.int64))
    if dc is not None and dc_size > 0 and dc.N > 0:
        dc_v = (
            np.asarray(dc.unknown_nodes, dtype=np.int64)
            if hasattr(dc, "unknown_nodes") and dc.unknown_nodes.size > 0
            else np.arange(dc.N, dtype=np.int64)
        )
        if dc_v.size:
            v_parts.append(ac_size + dc_v)
    v_idx = np.concatenate(v_parts) if v_parts else np.empty(0, dtype=np.int64)
    a_idx = np.concatenate(a_parts) if a_parts else np.empty(0, dtype=np.int64)
    return v_idx, a_idx


def _run_hybrid_physical_homotopy(
    hybrid_calc,
    *,
    tol: float,
    v_idx: np.ndarray,
    a_idx: np.ndarray,
    config: ESPRConfig,
    diag: ESPRDiagnostics,
) -> Tuple[bool, Optional[np.ndarray], float]:
    """交直流协同物理负荷/功率传输缩放同伦延拓与双侧 SNB 不可解性证书。

    同步缩放：
    - 交流侧净注入与负荷（P_spec, Q_spec, _const_p_load, _const_q_load, ZIP）；
    - 直流侧净注入与恒流负荷（P_const, I_shunt）；
    - VSC/DCAC 换流器有功/无功功率设定值（dcac_p_ac_set, dcac_p_dc_set, dcac_q_ac_set）；
    保持拓扑、交流平衡/PV 电压、直流定压设定值及移相角/变比完全不变。
    """
    n = int(hybrid_calc.total_vars)
    if n == 0 or getattr(hybrid_calc, "fluid_calcs", None):
        diag.homotopy_status = "unsupported_topology"
        return False, None, float("inf")

    ac = hybrid_calc.ac_calc
    dc = hybrid_calc.dc_calc
    n_dcac = int(getattr(hybrid_calc, "N_dcac", 0))

    # 备份原始参数
    ac_bak = None
    if ac is not None and hybrid_calc.ac_size > 0:
        ac_bak = (
            ac.P_spec.copy(),
            ac.Q_spec.copy(),
            ac._const_p_load.copy(),
            ac._const_q_load.copy(),
            ac.load_pv0.copy(),
            ac.load_pv1.copy(),
            ac.load_pv2.copy(),
            ac.load_qv0.copy(),
            ac.load_qv1.copy(),
            ac.load_qv2.copy(),
            bool(getattr(ac, "_has_voltage_dependent_load", False)),
        )
    dc_bak = None
    if dc is not None and hybrid_calc.dc_size > 0:
        dc_bak = (dc.P_const.copy(), dc.I_shunt.copy())
    dcac_bak = None
    if n_dcac > 0:
        dcac_bak = (
            hybrid_calc.dcac_p_ac_set.copy(),
            hybrid_calc.dcac_p_dc_set.copy(),
            hybrid_calc.dcac_q_ac_set.copy(),
        )

    def _set_scale(t_val: float) -> None:
        if ac_bak is not None:
            p_s, q_s, cp, cq, pv0, pv1, pv2, qv0, qv1, qv2, has_zip = ac_bak
            ac.P_spec = t_val * p_s
            ac.Q_spec = t_val * q_s
            ac._const_p_load = t_val * cp
            ac._const_q_load = t_val * cq
            if has_zip:
                ac.load_pv0 = t_val * pv0
                ac.load_pv1 = t_val * pv1
                ac.load_pv2 = t_val * pv2
                ac.load_qv0 = t_val * qv0
                ac.load_qv1 = t_val * qv1
                ac.load_qv2 = t_val * qv2
        if dc_bak is not None:
            p_c, i_sh = dc_bak
            dc.P_const = t_val * p_c
            dc.I_shunt = t_val * i_sh
        if dcac_bak is not None:
            pa_s, pd_s, qa_s = dcac_bak
            hybrid_calc.dcac_p_ac_set = t_val * pa_s
            hybrid_calc.dcac_p_dc_set = t_val * pd_s
            hybrid_calc.dcac_q_ac_set = t_val * qa_s

    v_floor = max(float(config.min_voltage), 1.0e-4)

    # 伪弧长仅度量物理电压/相角与换流器功率，跳过零阻抗辅助乘子
    arc_mask = np.zeros(n, dtype=bool)
    if v_idx.size:
        arc_mask[v_idx] = True
    if a_idx.size:
        arc_mask[a_idx] = True
    if n_dcac > 0:
        arc_mask[hybrid_calc.dcac_start : hybrid_calc.dcac_start + n_dcac * 3] = True
    if not np.any(arc_mask):
        arc_mask[:] = True

    def _plane_mask(vec: np.ndarray) -> np.ndarray:
        out = vec.copy()
        out[:-1] = np.where(arc_mask, out[:-1], 0.0)
        return out

    def _eval_sys(x_vec: np.ndarray, t_val: float):
        _set_scale(t_val)
        F_t, J_t = hybrid_calc._build_newton_system(x_vec, return_jacobian=True)
        F_t = np.array(F_t, dtype=np.float64, copy=True)
        J_csc = as_solver_csc(J_t).copy()
        # 精确求 dF/dt（所有被缩放项均对 t 线性：dF/dt = F(x, 1) - F(x, 0)；注意 _residual_work 原地复用必须 copy）
        _set_scale(1.0)
        F1, _ = hybrid_calc._build_newton_system(x_vec, return_jacobian=False)
        F1 = np.array(F1, dtype=np.float64, copy=True)
        _set_scale(0.0)
        F0, _ = hybrid_calc._build_newton_system(x_vec, return_jacobian=False)
        F0 = np.array(F0, dtype=np.float64, copy=True)
        _set_scale(t_val)
        return F_t, J_csc, (F1 - F0)

    try:
        # 1) 求解 t = 0 交直流空载上分支锚点（优先限制电压在 0.55 以上锁定高压上分支）
        _set_scale(0.0)
        x_nl = compute_hybrid_physical_warm_start(hybrid_calc, n_sweeps=1, min_voltage=max(v_floor, 0.55))
        if x_nl is None:
            x_nl = hybrid_calc.x.copy()
            if v_idx.size:
                x_nl[v_idx] = 1.0
            if a_idx.size:
                x_nl[a_idx] = 0.0

        def _res0(xv: np.ndarray) -> np.ndarray:
            _set_scale(0.0)
            f0, _ = hybrid_calc._build_newton_system(xv, return_jacobian=False)
            return np.array(f0, dtype=np.float64, copy=True)

        def _jac0(xv: np.ndarray) -> csc_matrix:
            _set_scale(0.0)
            _, j0 = hybrid_calc._build_newton_system(xv, return_jacobian=True)
            return as_solver_csc(j0)

        ok0, x0_sol, _, _ = _run_equilibrated_damped_nr(
            x_nl,
            _res0,
            _jac0,
            tol=min(tol, 1.0e-8),
            v_idx=v_idx,
            a_idx=a_idx,
            config=ESPRConfig(
                use_ruiz_equilibration=True,
                use_nonmonotone_damped_nr=False,
                use_shamanskii_reuse=False,
                max_damped_nr_iter=20,
                min_voltage=max(v_floor, 0.55),
            ),
            diag=diag,
        )
        if not ok0:
            ok0, x0_sol, _, _ = _run_equilibrated_damped_nr(
                x_nl,
                _res0,
                _jac0,
                tol=min(tol, 1.0e-8),
                v_idx=v_idx,
                a_idx=a_idx,
                config=ESPRConfig(
                    use_ruiz_equilibration=True,
                    use_nonmonotone_damped_nr=True,
                    use_shamanskii_reuse=False,
                    max_damped_nr_iter=20,
                    min_voltage=v_floor,
                ),
                diag=diag,
            )
        if not ok0:
            ok0, x0_sol, _, _ = _run_sqd_augmented_lm(
                x_nl,
                _res0,
                _jac0,
                tol=min(tol, 1.0e-8),
                v_idx=v_idx,
                a_idx=a_idx,
                config=ESPRConfig(
                    use_ruiz_equilibration=True,
                    use_second_order_correction=True,
                    use_mkl_sym_indef=config.use_mkl_sym_indef,
                    max_sqd_lm_iter=35,
                    min_voltage=v_floor,
                ),
                diag=diag,
            )
        if not ok0:
            diag.homotopy_status = "noload_failed"
            return False, None, float("inf")

        fixed_plane = np.zeros(n + 1, dtype=np.float64)
        fixed_plane[-1] = 1.0
        corr_tol = min(tol, 1.0e-8)

        def _correct(pred: np.ndarray, plane: np.ndarray, radius: float):
            y = pred.copy()
            for k in range(10):
                if not np.all(np.isfinite(y)):
                    return None
                if v_idx.size and bool(np.any(y[v_idx] <= v_floor * 0.5)):
                    return None
                if np.isfinite(radius) and float(np.linalg.norm(_plane_mask(y - pred))) > radius:
                    return None
                F_y, J_y, dF_dt = _eval_sys(y[:-1], float(y[-1]))
                gap = float(np.dot(plane, pred - y))
                err = float(np.max(np.abs(F_y), initial=0.0))
                if err < corr_tol and abs(gap) < corr_tol:
                    tang = _bordered_solve_equilibrated(J_y, dF_dt, plane, np.zeros(n, dtype=np.float64), 1.0, diag)
                    if tang is None:
                        return None
                    tnorm = float(np.linalg.norm(_plane_mask(tang)))
                    if tnorm <= 1.0e-15 or not np.isfinite(tnorm):
                        return None
                    tang /= tnorm
                    return y, tang, k
                step = _bordered_solve_equilibrated(J_y, dF_dt, plane, -F_y, gap, diag)
                if step is None:
                    return None
                diag.iterations += 1
                y = y + step
            return None

        start = _correct(np.r_[x0_sol, 0.0], fixed_plane, float("inf"))
        if start is None:
            diag.homotopy_status = "start_tangent_failed"
            return False, None, float("inf")
        z, tang, _ = start
        max_t_seen = float(z[-1])

        step_cap = 0.65
        step = 0.25 / max(float(np.linalg.norm(_plane_mask(tang))), 1.0e-8)

        def _polish_target(z_left: np.ndarray, z_right: np.ndarray) -> Tuple[bool, Optional[np.ndarray], float]:
            denom = float(z_right[-1] - z_left[-1])
            if abs(denom) > 1.0e-15:
                alpha = float(np.clip((1.0 - z_left[-1]) / denom, 0.0, 1.0))
                guess = z_left + alpha * (z_right - z_left)
            else:
                guess = z_right.copy()
            _set_scale(1.0)

            def _res1(xv: np.ndarray) -> np.ndarray:
                f1, _ = hybrid_calc._build_newton_system(xv, return_jacobian=False)
                return np.array(f1, dtype=np.float64, copy=True)

            def _jac1(xv: np.ndarray) -> csc_matrix:
                _, j1 = hybrid_calc._build_newton_system(xv, return_jacobian=True)
                return as_solver_csc(j1)

            ok1, xf1, _, nf1 = _run_equilibrated_damped_nr(
                guess[:-1],
                _res1,
                _jac1,
                tol=tol,
                v_idx=v_idx,
                a_idx=a_idx,
                config=ESPRConfig(
                    use_ruiz_equilibration=True,
                    use_nonmonotone_damped_nr=True,
                    use_shamanskii_reuse=False,
                    max_damped_nr_iter=15,
                    min_voltage=v_floor,
                ),
                diag=diag,
            )
            if ok1:
                diag.homotopy_status = "target_reached"
                diag.homotopy_max_loading = 1.0
                return True, xf1, nf1
            ok2, xf2, _, nf2 = _run_sqd_augmented_lm(
                guess[:-1],
                _res1,
                _jac1,
                tol=tol,
                v_idx=v_idx,
                a_idx=a_idx,
                config=ESPRConfig(
                    use_ruiz_equilibration=True,
                    use_second_order_correction=True,
                    use_mkl_sym_indef=config.use_mkl_sym_indef,
                    max_sqd_lm_iter=20,
                    min_voltage=v_floor,
                ),
                diag=diag,
            )
            if ok2:
                diag.homotopy_status = "target_reached"
                diag.homotopy_max_loading = 1.0
                return True, xf2, nf2
            return False, xf2, nf2

        for _ in range(int(config.max_homotopy_steps)):
            plane = _plane_mask(tang)
            p_norm = float(np.linalg.norm(plane))
            if p_norm <= 1.0e-15:
                break
            plane_unit = plane / p_norm
            step = min(step, step_cap)

            cand = None
            for _halve in range(12):
                s_try = step
                if tang[-1] > 1.0e-6 and z[-1] + s_try * tang[-1] > 1.05:
                    s_try = (1.02 - z[-1]) / tang[-1]
                cand = _correct(z + s_try * tang, plane_unit, max(0.8 * s_try, 0.25))
                if cand is not None:
                    step = s_try
                    break
                step *= 0.5

            if cand is None:
                diag.homotopy_status = "correction_failed"
                diag.homotopy_max_loading = max_t_seen
                return False, None, float("inf")

            y, tang_new, n_corr = cand
            max_t_seen = max(max_t_seen, float(y[-1]))

            if y[-1] >= 1.0 - 1.0e-12:
                ok_t, x_t, nf_t = _polish_target(z, y)
                if ok_t:
                    return True, x_t, nf_t

            if tang_new[-1] <= 0.0:
                left, right = z, y
                t_up, t_dn = float(tang[-1]), float(tang_new[-1])
                peak_t = max(float(left[-1]), float(right[-1]))
                for _ref in range(14):
                    chord = _plane_mask(right - left)
                    c_len = float(np.linalg.norm(chord))
                    if c_len <= 1.0e-6:
                        break
                    alpha = float(np.clip(t_up / max(t_up - t_dn, 1.0e-12), 0.15, 0.85))
                    mid = _correct(left + alpha * (right - left), chord / c_len, 0.6 * c_len)
                    if mid is None:
                        mid = _correct(0.5 * (left + right), chord / c_len, 0.6 * c_len)
                    if mid is None:
                        break
                    y_m, tm, _ = mid
                    peak_t = max(peak_t, float(y_m[-1]))
                    if y_m[-1] >= 1.0 - 1.0e-10:
                        ok_t, x_t, nf_t = _polish_target(left, y_m)
                        if ok_t:
                            return True, x_t, nf_t
                    if tm[-1] > 0.0:
                        left, t_up = y_m, float(tm[-1])
                    else:
                        right, t_dn = y_m, float(tm[-1])

                diag.homotopy_status = "unsolvable_snb"
                diag.homotopy_max_loading = peak_t
                diag.failure_reason = (
                    f"交直流协同同伦延拓检测到鞍结分岔崩溃极限 (SNB)，最大可承载联合负荷系数 t_max={peak_t:.5f} < 1.0"
                )
                return False, None, float("inf")

            turn = float(np.linalg.norm(_plane_mask(tang_new - tang)))
            growth = min(2.0, max(0.5, 0.18 / max(turn, 1.0e-12)))
            if n_corr > 4:
                growth = min(growth, 0.7)
            drop = float(tang[-1] - tang_new[-1])
            if drop > 0.0:
                growth = min(growth, max(0.2, 1.15 * float(tang_new[-1]) / drop))
            step = min(step_cap, max(1.0e-5, step * growth))
            z, tang = y, tang_new

        diag.homotopy_status = "step_limit"
        diag.homotopy_max_loading = max_t_seen
        return False, None, float("inf")
    finally:
        _set_scale(1.0)


def run_espr_newton_hybrid(
    hybrid_calc,
    x_start: np.ndarray,
    *,
    tol: Optional[float] = None,
    config: Optional[ESPRConfig] = None,
) -> Tuple[bool, np.ndarray, np.ndarray, float, ESPRDiagnostics]:
    """在交直流混联统一潮流 HybridPowerFlowCalc 实例上运行 ESPR-Newton 高可靠求解链。"""
    t0 = time.perf_counter()
    cfg = config if config is not None else ESPRConfig(min_voltage=float(getattr(hybrid_calc.params, "min_voltage", 0.05)))
    eff_tol = float(hybrid_calc.tol if tol is None else tol)
    v_floor = max(float(getattr(hybrid_calc.params, "min_voltage", 0.05)), float(cfg.min_voltage), 1.0e-4)
    v_idx, a_idx = _hybrid_voltage_and_angle_indices(hybrid_calc)
    diag = ESPRDiagnostics()

    def _eval_res(cand_x: np.ndarray) -> np.ndarray:
        f_vec, _ = hybrid_calc._build_newton_system(cand_x, return_jacobian=False)
        return np.array(f_vec, dtype=np.float64, copy=True)

    def _eval_jac(cand_x: np.ndarray) -> csc_matrix:
        _, j_mat = hybrid_calc._build_newton_system(cand_x, return_jacobian=True)
        return as_solver_csc(j_mat)

    def _eval_sys(cand_x: np.ndarray) -> Tuple[np.ndarray, csc_matrix]:
        f_vec, j_mat = hybrid_calc._build_newton_system(cand_x, return_jacobian=True)
        return np.array(f_vec, dtype=np.float64, copy=True), as_solver_csc(j_mat)

    has_dcdc = bool(getattr(hybrid_calc, "N_dcdc", 0) > 0)

    def _valid_solution(x_cand: np.ndarray, nf: float) -> bool:
        if not (np.isfinite(nf) and nf < eff_tol):
            return False
        if v_idx.size and (not np.all(np.isfinite(x_cand[v_idx])) or bool(np.any(x_cand[v_idx] <= v_floor))):
            return False
        if has_dcdc:
            _eval_res(x_cand)
            if hybrid_calc._has_dcdc_loss_infeasible():
                return False
        return True

    # 常规初值延迟预热 + 恶劣初值无记忆择优启动：
    # - 初值处于正常物理区间时跳过额外线性分解，直接进入均衡 Shamanskii 极速通道；
    # - 检测到不良初值（低电压/大相角）时，比较物理线性预热与无记忆干净平启动的初始残差择优起跑；
    # - 若延迟预热通道求得低压解（min V < 0.62 p.u.），自动触发 1 次物理预热复验锁定高压上分支。
    x0_arr = np.asarray(x_start, dtype=np.float64).copy()
    has_poor_init = False
    if v_idx.size and bool(np.any(np.abs(x0_arr[v_idx] - 1.0) > 0.18)):
        has_poor_init = True
    if a_idx.size and bool(np.any(np.abs(x0_arr[a_idx]) > 0.25)):
        has_poor_init = True

    best_x = x0_arr.copy()
    best_F = np.empty(0, dtype=np.float64)
    best_norm = float("inf")

    candidates = []
    defer_warm = not has_poor_init
    if cfg.use_complex_warm_start and (not defer_warm):
        x_flat = x0_arr.copy()
        if v_idx.size:
            x_flat[v_idx] = 1.0
        if a_idx.size:
            x_flat[a_idx] = 0.0
        x_hw = compute_hybrid_physical_warm_start(hybrid_calc, n_sweeps=3, min_voltage=max(v_floor, 0.50))
        if x_hw is not None:
            diag.used_warm_start = True
            nf_hw = float(np.linalg.norm(_eval_res(x_hw), np.inf))
            nf_fl = float(np.linalg.norm(_eval_res(x_flat), np.inf))
            if np.isfinite(nf_fl) and (not np.isfinite(nf_hw) or nf_fl < 0.85 * nf_hw):
                candidates.append(("flat_clean", x_flat))
                candidates.append(("hybrid_phys_warm", x_hw))
            else:
                candidates.append(("hybrid_phys_warm", x_hw))
                candidates.append(("flat_clean", x_flat))
            candidates.append(("given_start", x0_arr))
        else:
            candidates.append(("flat_clean", x_flat))
            candidates.append(("given_start", x0_arr))
    elif cfg.use_complex_warm_start and x0_arr.size < 400:
        # 中小网若初始失配较大（如大移相角/负电抗/重载），先比较物理预热与给定初值残差择优起跑
        nf_g = float(np.linalg.norm(_eval_res(x0_arr), np.inf))
        if (not np.isfinite(nf_g)) or nf_g > 1.2:
            x_hw = compute_hybrid_physical_warm_start(hybrid_calc, n_sweeps=3, min_voltage=max(v_floor, 0.50))
            if x_hw is not None:
                diag.used_warm_start = True
                defer_warm = False
                nf_hw = float(np.linalg.norm(_eval_res(x_hw), np.inf))
                if np.isfinite(nf_hw) and nf_hw < nf_g:
                    candidates.append(("hybrid_phys_warm", x_hw))
                    candidates.append(("given_start", x0_arr))
                else:
                    candidates.append(("given_start", x0_arr))
                    candidates.append(("hybrid_phys_warm", x_hw))
            else:
                candidates.append(("given_start", x0_arr))
        else:
            candidates.append(("given_start", x0_arr))
    else:
        candidates.append(("given_start", x0_arr))

    # 阶段 1：跨子网 Ruiz 双侧均衡 + 大踏步前进 + 近解 2 次纯牛顿二次修正 + Shamanskii LU 复用
    if cfg.use_nonmonotone_damped_nr:
        for label, x_init in candidates:
            ok, x_out, F_out, nf_out = _run_equilibrated_damped_nr(
                x_init,
                _eval_res,
                _eval_jac,
                tol=eff_tol,
                v_idx=v_idx,
                a_idx=a_idx,
                config=cfg,
                diag=diag,
                eval_sys=_eval_sys,
            )
            if ok and _valid_solution(x_out, nf_out):
                # 延迟预热若求得低压解（min V < 0.62），立即以双侧物理预热核验并锁定高电压物理上分支
                if defer_warm and cfg.use_complex_warm_start and label == "given_start" and v_idx.size and float(np.min(x_out[v_idx])) < 0.62:
                    x_hw = compute_hybrid_physical_warm_start(hybrid_calc, n_sweeps=3, min_voltage=max(v_floor, 0.50))
                    if x_hw is not None:
                        diag.used_warm_start = True
                        ok_u, x_u, F_u, nf_u = _run_equilibrated_damped_nr(
                            x_hw, _eval_res, _eval_jac, tol=eff_tol, v_idx=v_idx, a_idx=a_idx, config=cfg, diag=diag, eval_sys=_eval_sys
                        )
                        if ok_u and _valid_solution(x_u, nf_u) and float(np.mean(x_u[v_idx])) > float(np.mean(x_out[v_idx])) + 1.0e-3:
                            x_out, F_out, nf_out, label = x_u, F_u, nf_u, "hybrid_phys_warm"
                diag.converged = True
                diag.stage_used = f"equil_damped_nr({label})"
                diag.residual_norm = float(nf_out)
                diag.elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return True, x_out, F_out, float(nf_out), diag
            if np.isfinite(nf_out) and nf_out < best_norm:
                best_x, best_F, best_norm = x_out.copy(), F_out.copy(), float(nf_out)
        # 常规启动受阻时，即时补算双侧物理预热锁定高电压上分支
        if defer_warm and cfg.use_complex_warm_start:
            x_hw = compute_hybrid_physical_warm_start(hybrid_calc, n_sweeps=3, min_voltage=max(v_floor, 0.50))
            if x_hw is not None:
                diag.used_warm_start = True
                candidates.insert(0, ("hybrid_phys_warm", x_hw))
                ok, x_out, F_out, nf_out = _run_equilibrated_damped_nr(
                    x_hw,
                    _eval_res,
                    _eval_jac,
                    tol=eff_tol,
                    v_idx=v_idx,
                    a_idx=a_idx,
                    config=cfg,
                    diag=diag,
                    eval_sys=_eval_sys,
                )
                if ok and _valid_solution(x_out, nf_out):
                    diag.converged = True
                    diag.stage_used = "equil_damped_nr(hybrid_phys_warm)"
                    diag.residual_norm = float(nf_out)
                    diag.elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    return True, x_out, F_out, float(nf_out), diag
                if np.isfinite(nf_out) and nf_out < best_norm:
                    best_x, best_F, best_norm = x_out.copy(), F_out.copy(), float(nf_out)

    # 阶段 2：免条件数平方的稀疏对称准定 SQD 增广正则化牛顿 + 二阶校正 SOC
    if cfg.use_sqd_augmented_lm:
        sqd_starts = [("best_after_nr", best_x)]
        if candidates and float(np.linalg.norm(candidates[0][1] - best_x, np.inf)) > 0.05:
            sqd_starts.append(candidates[0])
        for label, x_init in sqd_starts:
            ok, x_out, F_out, nf_out = _run_sqd_augmented_lm(
                x_init,
                _eval_res,
                _eval_jac,
                tol=eff_tol,
                v_idx=v_idx,
                a_idx=a_idx,
                config=cfg,
                diag=diag,
            )
            if ok and _valid_solution(x_out, nf_out):
                diag.converged = True
                diag.stage_used = f"sqd_augmented_lm({label})"
                diag.residual_norm = float(nf_out)
                diag.elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return True, x_out, F_out, float(nf_out), diag
            if np.isfinite(nf_out) and nf_out < best_norm:
                best_x, best_F, best_norm = x_out.copy(), F_out.copy(), float(nf_out)

    # 阶段 3：按需交直流协同物理同伦延拓 + SNB 不可解性证书
    if cfg.use_homotopy_continuation:
        ok_h, x_h, nf_h = _run_hybrid_physical_homotopy(
            hybrid_calc,
            tol=eff_tol,
            v_idx=v_idx,
            a_idx=a_idx,
            config=cfg,
            diag=diag,
        )
        if ok_h and x_h is not None and _valid_solution(x_h, nf_h):
            F_h = _eval_res(x_h)
            diag.converged = True
            diag.stage_used = "adaptive_hybrid_homotopy"
            diag.residual_norm = float(nf_h)
            diag.elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return True, x_h, F_h, float(nf_h), diag

    diag.converged = False
    diag.residual_norm = float(best_norm)
    diag.elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if not diag.failure_reason:
        diag.failure_reason = f"交直流 ESPR-Newton 未收敛，最佳残差 |F|={best_norm:.2e}"
    return False, best_x, best_F, float(best_norm), diag


# =============================================================================
# 柱石 I：高精度快速可解性两级分层判据（Fast Two-Tier Solvability Screening）
# =============================================================================


@dataclass
class SolvabilityScreenResult:
    """交直流混联潮流快速可解性判别结果。"""

    verdict: str  # "solvable" | "unsolvable" | "borderline"
    tier_decided: str  # "tier1_analytic_contraction" | "tier2_sqd_boundary_normal" | "tier2_fast_homotopy"
    eta_ac: float = 0.0
    eta_dc: float = 0.0
    fp_contraction_ratio: float = 0.0
    min_v_est: float = 1.0
    stationary_orthogonality: float = 1.0
    boundary_residual_norm: float = float("inf")
    estimated_snb_loading: Optional[float] = None
    elapsed_ms: float = 0.0
    factorizations: int = 0
    boundary_x: Optional[np.ndarray] = None
    boundary_residual: Optional[np.ndarray] = None
    boundary_normal: Optional[np.ndarray] = None
    warm_start_x: Optional[np.ndarray] = None
    local_regularity_ok: bool = True
    est_kantorovich_h: float = 0.0


def _verify_local_regularity_hybrid(
    hybrid_calc,
    x_cand: np.ndarray,
    *,
    tol: float = 1e-8,
) -> Tuple[bool, float]:
    """基于 Ruiz 缩放雅可比执行轻量后验 Newton-Kantorovich 局部正则校验。

    利用候选点处的单次稀疏 LU 分解计算首步修正量 ||dx_0||_inf 与一步弦截修正 ||dx_1||_inf，
    以经验收缩量 h_est 检验缩放雅可比非奇异且满足局部二次收缩邻域条件。
    """
    try:
        F0, J0 = hybrid_calc._build_newton_system(x_cand, return_jacobian=True)
        F0 = np.asarray(F0, dtype=np.float64)
        J0 = as_solver_csc(J0)
        J_eq, d_r, d_c, _, _ = ruiz_equilibrate_csc(J0, num_iters=3)
        lu = splu(J_eq, permc_spec="COLAMD")
        dx0_s = -np.asarray(lu.solve(d_r * F0), dtype=np.float64)
        if not np.all(np.isfinite(dx0_s)):
            return False, float("inf")
        n0 = float(np.linalg.norm(dx0_s, np.inf))
        if n0 <= 1e-13:
            return True, 0.0
        if n0 > 1e-2:
            return False, float(n0)
        x1 = x_cand + d_c * dx0_s
        F1, _ = hybrid_calc._build_newton_system(x1, return_jacobian=False)
        dx1_s = -np.asarray(lu.solve(d_r * np.asarray(F1, dtype=np.float64)), dtype=np.float64)
        if not np.all(np.isfinite(dx1_s)):
            return False, float("inf")
        n1 = float(np.linalg.norm(dx1_s, np.inf))
        # 由 Kantorovich 误差递推估计无量纲参数 h_est ≈ n1 / (2 * n0)
        h_est = min(n1 / max(2.0 * n0, 1e-16), 1.0)
        ok = (n0 < max(1e-3, 1e4 * tol)) and (n1 <= 0.5 * n0 + 1e-12)
        return bool(ok), float(h_est)
    except Exception:
        return False, float("inf")


def _compute_tier1_contraction_metrics(hybrid_calc) -> Tuple[float, float, float, float, Optional[np.ndarray], int]:
    """Tier-1：基于单次稀疏复/实 LU 分解与 3 步固定点扫次的交直流双侧物理压缩指标。

    物理机理（推广 Bolognani-Zampieri / Simpson-Porco 收缩映射至交直流混联网络）：
    - 戴维南等效单支路静态电压崩溃点对应一阶空载压降比 eta = |dV^(1)| / |V_nl| = 0.25；
    - 结合 3 步定压投影固定点扫次的收缩率 rho_fp = ||V^(3)-V^(2)|| / ||V^(2)-V^(1)|| 与最低估算电压 V_min_est，
      以 1 次稀疏线性分解（毫秒级）即可快速筛分“明显可解”与“高危不可解”工况，并同步输出上分支预热初值。
    """
    facs = 0
    eta_ac = 0.0
    eta_dc = 0.0
    rho_ac = 0.0
    rho_dc = 0.0
    min_v_est = 1.0

    n_tot = int(getattr(hybrid_calc, "total_vars", 0))
    x_warm = np.asarray(hybrid_calc.x, dtype=np.float64).copy()
    ac = getattr(hybrid_calc, "ac_calc", None)
    dc = getattr(hybrid_calc, "dc_calc", None)
    n_dcac = int(getattr(hybrid_calc, "N_dcac", 0))

    # --- 直流侧压缩指标 ---
    V_dc_est = None
    if dc is not None and int(getattr(hybrid_calc, "dc_size", 0)) > 0 and getattr(dc, "G", None) is not None:
        N_dc = int(dc.N)
        G_csc = as_solver_csc(dc.G).astype(np.float64)
        anchor_v = {}
        if hasattr(dc, "slack_node_arr") and dc.slack_node_arr.size:
            for pos_i, val_i in zip(dc.slack_node_arr.tolist(), dc.slack_value_arr.tolist()):
                anchor_v[int(pos_i)] = float(val_i)
        if n_dcac > 0 and hasattr(hybrid_calc, "dcac_ctrl_dc_v_mask"):
            for k in np.flatnonzero(hybrid_calc.dcac_ctrl_dc_v_mask).tolist():
                pos_d = int(hybrid_calc.dcac_dc_pos[k])
                val_d = float(hybrid_calc.dcac_v_dc_set[k])
                if np.isfinite(val_d) and val_d > 0.1:
                    anchor_v[pos_d] = val_d
        if hasattr(dc, "zero_i") and hasattr(dc, "zero_j") and dc.zero_i.size > 0:
            zi = np.asarray(dc.zero_i, dtype=np.int64)
            zj = np.asarray(dc.zero_j, dtype=np.int64)
            g_tie = np.full(zi.size, 1.0e4, dtype=np.float64)
            rows = np.concatenate([zi, zj, zi, zj])
            cols = np.concatenate([zi, zj, zj, zi])
            vals = np.concatenate([g_tie, g_tie, -g_tie, -g_tie])
            G_csc = (G_csc + csc_matrix((vals, (rows, cols)), shape=(N_dc, N_dc))).tocsc()

        if anchor_v:
            s_dc = np.array(sorted(anchor_v.keys()), dtype=np.int64)
            v_s_dc = np.array([anchor_v[i] for i in s_dc], dtype=np.float64)
            s_mask = np.zeros(N_dc, dtype=bool)
            s_mask[s_dc] = True
            u_dc = np.flatnonzero(~s_mask)
            V_dc_est = np.ones(N_dc, dtype=np.float64)
            V_dc_est[s_dc] = v_s_dc

            if u_dc.size > 0:
                G_uu = G_csc[u_dc, :][:, u_dc].tocsc()
                G_us = G_csc[u_dc, :][:, s_dc].tocsc()
                try:
                    lu_g = splu(G_uu, permc_spec="MMD_AT_PLUS_A")
                    facs += 1
                    P_dc_net = np.asarray(dc.P_const, dtype=np.float64).copy()
                    I_sh = np.asarray(dc.I_shunt, dtype=np.float64).copy()
                    if n_dcac > 0:
                        for k in range(n_dcac):
                            pos_d = int(hybrid_calc.dcac_dc_pos[k])
                            if bool(hybrid_calc.dcac_ctrl_dc_p_mask[k]):
                                P_dc_net[pos_d] -= float(hybrid_calc.dcac_p_dc_set[k])
                            elif bool(hybrid_calc.dcac_ctrl_ac_p_mask[k]):
                                P_dc_net[pos_d] += float(hybrid_calc.dcac_p_ac_set[k])
                    v_nl = np.asarray(lu_g.solve(-G_us.dot(v_s_dc) - I_sh[u_dc]), dtype=np.float64)
                    if np.all(np.isfinite(v_nl)) and np.all(v_nl > 0.1):
                        v_prev = v_nl.copy()
                        steps_dc = []
                        for sw in range(3):
                            i_inj = P_dc_net[u_dc] / np.maximum(v_prev, 0.15)
                            v_next = v_nl + np.asarray(lu_g.solve(i_inj), dtype=np.float64)
                            if not np.all(np.isfinite(v_next)):
                                eta_dc = 1.0
                                rho_dc = 2.0
                                break
                            dv = v_next - v_prev
                            if sw == 0:
                                eta_dc = float(np.max(np.abs(dv) / np.maximum(v_nl, 0.2)))
                            steps_dc.append(float(np.max(np.abs(dv))))
                            v_prev = np.clip(v_next, 0.15, 1.45)
                        if len(steps_dc) >= 3 and steps_dc[1] > 1e-12:
                            rho_dc = steps_dc[2] / steps_dc[1]
                        min_v_est = min(min_v_est, float(np.min(v_prev)))
                        V_dc_est[u_dc] = np.clip(v_prev, 0.50, 1.35)
                except Exception:
                    pass
            x_warm[hybrid_calc.ac_size : hybrid_calc.ac_size + N_dc] = V_dc_est

    # --- 交流侧复导纳压缩指标 ---
    if ac is not None and int(getattr(hybrid_calc, "ac_size", 0)) > 0 and getattr(ac, "Y", None) is not None:
        N_ac = int(ac.N)
        slack_mask = np.asarray(ac._slack_mask, dtype=bool)
        fixed_v_mask = np.asarray(ac._fixed_voltage_mask, dtype=bool)
        pv_mask = fixed_v_mask & (~slack_mask)
        u_nodes = np.flatnonzero(~slack_mask)
        s_nodes = np.flatnonzero(slack_mask)
        if u_nodes.size > 0 and s_nodes.size > 0:
            Y_csc = as_solver_csc(ac.Y)
            if int(getattr(ac, "N_phi", 0)) > 0 and hasattr(ac, "zero_a") and ac.zero_a.size > 0:
                zi = np.asarray(ac.zero_a, dtype=np.int64)
                zj = np.asarray(ac.zero_b, dtype=np.int64)
                y_tie = np.full(zi.size, 1.0e3 - 1.0e4j, dtype=np.complex128)
                rows = np.concatenate([zi, zj, zi, zj])
                cols = np.concatenate([zi, zj, zj, zi])
                vals = np.concatenate([y_tie, y_tie, -y_tie, -y_tie])
                Y_csc = (Y_csc + csc_matrix((vals, (rows, cols)), shape=(N_ac, N_ac))).tocsc()

            Y_uu = Y_csc[u_nodes, :][:, u_nodes].tocsc()
            Y_us = Y_csc[u_nodes, :][:, s_nodes].tocsc()
            V_sp = np.asarray(ac.V_spec, dtype=np.float64)
            th_sp = np.asarray(ac.theta_spec, dtype=np.float64)
            V_s = np.where(np.isfinite(V_sp[s_nodes]) & (V_sp[s_nodes] > 0.1), V_sp[s_nodes], 1.0) * np.exp(
                1j * np.where(np.isfinite(th_sp[s_nodes]), th_sp[s_nodes], 0.0)
            )
            try:
                lu_y = splu(Y_uu, permc_spec="MMD_AT_PLUS_A")
                facs += 1
                V_nl = np.asarray(lu_y.solve(-Y_us.dot(V_s)), dtype=np.complex128)
                if np.all(np.isfinite(V_nl)):
                    V_nom = np.where(np.isfinite(V_sp) & (V_sp > 0.1), V_sp, 1.0)
                    P_load, Q_load = ac._calc_load_power(V_nom)
                    P_spec = np.asarray(ac.P_spec, dtype=np.float64) - np.asarray(P_load, dtype=np.float64)
                    Q_spec = np.asarray(ac.Q_spec, dtype=np.float64) - np.asarray(Q_load, dtype=np.float64)
                    if n_dcac > 0:
                        for k in range(n_dcac):
                            pos_a = int(hybrid_calc.dcac_ac_pos[k])
                            if bool(hybrid_calc.dcac_ctrl_ac_p_mask[k]):
                                P_spec[pos_a] -= float(hybrid_calc.dcac_p_ac_set[k])
                            elif bool(hybrid_calc.dcac_ctrl_dc_p_mask[k]):
                                P_spec[pos_a] += float(hybrid_calc.dcac_p_dc_set[k])
                            if bool(hybrid_calc.dcac_ctrl_q_mask[k]):
                                Q_spec[pos_a] -= float(hybrid_calc.dcac_q_ac_set[k])

                    V_full = np.ones(N_ac, dtype=np.complex128)
                    V_full[s_nodes] = V_s
                    V_full[u_nodes] = V_nl
                    if np.any(pv_mask):
                        pv_i = np.flatnonzero(pv_mask)
                        V_full[pv_i] = V_sp[pv_i] * np.exp(1j * np.angle(V_full[pv_i]))

                    V_nl_ref = np.abs(V_full[u_nodes])
                    u_is_pv = pv_mask[u_nodes]
                    pq_in_u = ~u_is_pv
                    steps_ac = []
                    for sw in range(3):
                        if np.any(u_is_pv):
                            S_calc = V_full * np.conj(Y_csc.dot(V_full))
                            Q_eff = Q_spec.copy()
                            Q_eff[pv_mask] = np.imag(S_calc[pv_mask])
                        else:
                            Q_eff = Q_spec
                        S_u = P_spec[u_nodes] + 1j * Q_eff[u_nodes]
                        v_prev = V_full[u_nodes].copy()
                        v_safe = np.where(np.abs(v_prev) > 0.15, v_prev, 0.15 * np.exp(1j * np.angle(v_prev)))
                        V_new = V_nl + np.asarray(lu_y.solve(np.conj(S_u / v_safe)), dtype=np.complex128)
                        if not np.all(np.isfinite(V_new)):
                            eta_ac = 1.0
                            rho_ac = 2.0
                            break
                        if np.any(u_is_pv):
                            V_new[u_is_pv] = V_sp[u_nodes[u_is_pv]] * np.exp(1j * np.angle(V_new[u_is_pv]))
                        dv = V_new - v_prev
                        if sw == 0:
                            if np.any(pq_in_u):
                                eta_ac = float(np.max(np.abs(dv[pq_in_u]) / np.maximum(V_nl_ref[pq_in_u], 0.2)))
                            else:
                                eta_ac = float(np.max(np.abs(dv) / np.maximum(V_nl_ref, 0.2)))
                        steps_ac.append(float(np.max(np.abs(dv))))
                        # 轻微阻尼防止剧烈振荡影响 warm start
                        omega = 0.75 if sw == 0 else 0.90
                        V_blend = (1.0 - omega) * v_prev + omega * V_new
                        mag = np.clip(np.abs(V_blend), 0.15, 1.45)
                        ang = np.angle(V_blend)
                        V_full[u_nodes] = mag * np.exp(1j * ang)
                        if np.any(pv_mask):
                            pv_i = np.flatnonzero(pv_mask)
                            V_full[pv_i] = V_sp[pv_i] * np.exp(1j * np.angle(V_full[pv_i]))

                    if len(steps_ac) >= 3 and steps_ac[1] > 1e-12:
                        rho_ac = steps_ac[2] / steps_ac[1]
                    min_v_est = min(min_v_est, float(np.min(np.abs(V_full[u_nodes]))))

                    if ac.n_theta > 0:
                        x_warm[: ac.n_theta] = np.angle(V_full[ac.theta_unknown])
                    if ac.n_V > 0:
                        x_warm[ac.n_theta : ac.n_theta + ac.n_V] = np.clip(np.abs(V_full[ac.V_unknown]), 0.50, 1.35)
            except Exception:
                pass

    # 换流器初值同步
    if n_dcac > 0 and x_warm.size == n_tot:
        dcac_slice = x_warm[hybrid_calc.dcac_start : hybrid_calc.dcac_start + n_dcac * 3].reshape(n_dcac, 3)
        dc_net_p = None
        if dc is not None and V_dc_est is not None and getattr(dc, "G", None) is not None:
            dc_net_p = V_dc_est * (dc.G.dot(V_dc_est) + dc.I_shunt) - dc.P_const
        for k in range(n_dcac):
            if bool(hybrid_calc.dcac_ctrl_dc_p_mask[k]):
                p_dc_0 = float(hybrid_calc.dcac_p_dc_set[k])
                p_ac_0 = -p_dc_0
            elif bool(hybrid_calc.dcac_ctrl_ac_p_mask[k]):
                p_ac_0 = float(hybrid_calc.dcac_p_ac_set[k])
                p_dc_0 = -p_ac_0
            elif dc_net_p is not None and bool(hybrid_calc.dcac_ctrl_dc_v_mask[k]):
                p_dc_0 = float(-dc_net_p[int(hybrid_calc.dcac_dc_pos[k])])
                p_ac_0 = -p_dc_0
            else:
                p_dc_0, p_ac_0 = float(dcac_slice[k, 0]), float(dcac_slice[k, 1])
            q_ac_0 = float(hybrid_calc.dcac_q_ac_set[k]) if bool(hybrid_calc.dcac_ctrl_q_mask[k]) else float(dcac_slice[k, 2])
            if abs(p_ac_0) < 1e-5 and abs(q_ac_0) < 1e-5:
                p_ac_0, p_dc_0 = 1e-4, -1e-4
            dcac_slice[k, 0], dcac_slice[k, 1], dcac_slice[k, 2] = p_dc_0, p_ac_0, q_ac_0
        x_warm[hybrid_calc.dcac_start : hybrid_calc.dcac_start + n_dcac * 3] = dcac_slice.ravel()

    return eta_ac, eta_dc, max(rho_ac, rho_dc), min_v_est, (x_warm if np.all(np.isfinite(x_warm)) else None), facs


def screen_hybrid_solvability(
    hybrid_calc,
    *,
    tol: float = 1e-8,
    fast_probe_iters: int = 18,
    enable_homotopy_verify: bool = True,
    use_mkl: bool = True,
    allow_tier1_direct_accept: bool = False,
) -> SolvabilityScreenResult:
    """两级高精度快速交直流潮流可解性判别器（Fast High-Accuracy Solvability Screening）。

    工作流程：
    1. Tier-1（毫秒级线性物理指标与初值路由，1~2 次线性稀疏分解）：
       计算交直流双侧一阶空载压降比 (eta_ac, eta_dc)、3 步固定点压缩率 rho_fp 与最低估算电压 V_min_est，
       默认仅做风险评估与初值路由（避免在含 PV 与 VSC 损耗的混联系统上跳过残差校验导致理论缺口）；
    2. Tier-2A（均衡快速牛顿试探）与 Tier-2B（免平方化 SQD 边界驻点判别）：
       - 任何输出 "solvable" 的分支均返回满足物理界与残差容差的显式解，并附轻量后验正则校验；
       - 停滞于非零残差正交驻点时立即判定 "unsolvable"，导出最近边界点 x* 与外法向量 w* = D_r^2 F(x*)；
       - 仅极窄临界灰区按需触发自适应物理同伦。
    """
    t0 = time.perf_counter()
    v_floor = max(float(getattr(hybrid_calc.params, "min_voltage", 0.05)), 1e-4)
    v_idx, a_idx = _hybrid_voltage_and_angle_indices(hybrid_calc)

    eta_ac, eta_dc, rho_fp, min_v_est, x_warm, facs = _compute_tier1_contraction_metrics(hybrid_calc)
    eta_max = max(eta_ac, eta_dc)

    # 仅在调用方显式允许（如纯 PQ 无 VSC 场景或兼容模式）时启用 Tier-1 直接放行
    if allow_tier1_direct_accept and eta_max < 0.16 and rho_fp < 0.50 and min_v_est > 0.80 and x_warm is not None:
        try:
            f_t1, _ = hybrid_calc._build_newton_system(x_warm, return_jacobian=False)
            nf_t1 = float(np.linalg.norm(np.asarray(f_t1, dtype=np.float64), np.inf))
        except Exception:
            nf_t1 = float("inf")
        if np.isfinite(nf_t1) and nf_t1 < 0.05 and (not v_idx.size or bool(np.all(x_warm[v_idx] > max(v_floor, 0.70)))):
            return SolvabilityScreenResult(
                verdict="solvable",
                tier_decided="tier1_analytic_contraction",
                eta_ac=eta_ac,
                eta_dc=eta_dc,
                fp_contraction_ratio=rho_fp,
                min_v_est=min_v_est,
                stationary_orthogonality=1.0,
                boundary_residual_norm=nf_t1,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                factorizations=facs,
                warm_start_x=x_warm,
            )

    # Tier-2A：极速均衡大踏步 NR 探针（仅 10 步 n x n 稀疏求解，大网同样毫秒/亚秒级！
    # 对大网优先从原初值试探，避免预热开销；小中网先试物理预热再试原初值）
    x_orig = np.asarray(hybrid_calc.x, dtype=np.float64).copy()
    probe_starts = []
    if x_orig.size >= 1500:
        probe_starts.append(x_orig)
        if x_warm is not None:
            probe_starts.append(x_warm.copy())
    else:
        if x_warm is not None:
            probe_starts.append(x_warm.copy())
        probe_starts.append(x_orig)

    def _eval_res(xv: np.ndarray) -> np.ndarray:
        f, _ = hybrid_calc._build_newton_system(xv, return_jacobian=False)
        return np.array(f, dtype=np.float64, copy=True)

    def _eval_jac(xv: np.ndarray) -> csc_matrix:
        _, j = hybrid_calc._build_newton_system(xv, return_jacobian=True)
        return as_solver_csc(j).copy()

    probe_diag = ESPRDiagnostics()
    probe_cfg = ESPRConfig(
        use_ruiz_equilibration=True,
        use_nonmonotone_damped_nr=True,
        use_shamanskii_reuse=True,
        max_damped_nr_iter=10,
        min_voltage=v_floor,
    )
    best_p_x = probe_starts[0]
    best_p_nf = float("inf")
    for xp0 in probe_starts:
        ok_p, x_p, F_p, nf_p = _run_equilibrated_damped_nr(
            xp0, _eval_res, _eval_jac, tol=max(tol, 1.0e-5), v_idx=v_idx, a_idx=a_idx, config=probe_cfg, diag=probe_diag
        )
        if ok_p and (not v_idx.size or bool(np.all(x_p[v_idx] > v_floor))):
            facs += probe_diag.factorizations
            return SolvabilityScreenResult(
                verdict="solvable",
                tier_decided="tier2a_fast_equil_probe",
                eta_ac=eta_ac,
                eta_dc=eta_dc,
                fp_contraction_ratio=rho_fp,
                min_v_est=min_v_est,
                stationary_orthogonality=1.0,
                boundary_residual_norm=float(nf_p),
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                factorizations=facs,
                boundary_x=x_p,
                boundary_residual=F_p,
                warm_start_x=x_p,
            )
        if np.isfinite(nf_p) and nf_p < best_p_nf:
            best_p_nf = float(nf_p)
            best_p_x = x_p.copy()
    facs += probe_diag.factorizations

    # Tier-2B：轻量免平方化 SQD 增广最小残差边界驻点探测（仅当 Tier-2A 受阻时触发）
    x = best_p_x.copy() if (np.isfinite(best_p_nf) and best_p_nf < 10.0) else probe_starts[0].copy()
    F = _eval_res(x)
    norm_f = float(np.linalg.norm(F, np.inf)) if F.size else 0.0

    best_x, best_F, best_norm = x.copy(), F.copy(), norm_f
    best_dr = np.ones(x.size, dtype=np.float64)
    gamma_stat = 1.0
    lam = 1.0e-3
    nu = 2.0
    stagnation = 0
    sqd = SquareFreeAugmentedSolver(use_mkl=use_mkl)
    try:
        for _it in range(int(fast_probe_iters)):
            J = _eval_jac(x)
            J_eq, d_r, d_c, _, _ = ruiz_equilibrate_csc(J, num_iters=3)
            F_eq = d_r * F
            f_eq_2 = float(np.linalg.norm(F_eq))
            grad_eq = np.asarray(J_eq.T.dot(F_eq), dtype=np.float64)
            g_norm = float(np.linalg.norm(grad_eq))
            gamma_stat = g_norm / max(f_eq_2, 1.0e-30)

            # 严格边界正交驻点判据：必须同时满足“已实质停滞 (stagnation>=2) + 正交度极小 + 真实残差显著非零”
            # 防止把仍在稳步下降的可解大网误判为无解！
            if stagnation >= 2 and norm_f > max(5.0e-4, 1.0e4 * tol) and gamma_stat < 6.0e-3:
                w_normal = (d_r * d_r) * F
                w_norm = float(np.linalg.norm(w_normal))
                if w_norm > 1e-30:
                    w_normal = w_normal / w_norm
                return SolvabilityScreenResult(
                    verdict="unsolvable",
                    tier_decided="tier2_sqd_boundary_normal",
                    eta_ac=eta_ac,
                    eta_dc=eta_dc,
                    fp_contraction_ratio=rho_fp,
                    min_v_est=min_v_est,
                    stationary_orthogonality=gamma_stat,
                    boundary_residual_norm=norm_f,
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    factorizations=facs + sqd.factorizations,
                    boundary_x=x.copy(),
                    boundary_residual=F.copy(),
                    boundary_normal=w_normal,
                    warm_start_x=x_warm,
                )

            sqd.update_jacobian(J_eq)
            cost_eq = 0.5 * f_eq_2 * f_eq_2
            accepted = False
            for _tr in range(8):
                dx_eq = sqd.factor_and_solve(math.sqrt(max(lam, 1e-16)), -F_eq)
                if dx_eq is None:
                    lam = min(lam * nu, 1e8)
                    nu = min(nu * 2.0, 16.0)
                    continue
                dx = d_c * dx_eq
                if not np.all(np.isfinite(dx)):
                    lam = min(lam * nu, 1e8)
                    continue
                s = _clip_step_physical(x, dx, v_idx, a_idx, v_floor, 0.85)
                if s <= 0.0:
                    lam = min(lam * nu, 1e8)
                    continue
                x_try = x + s * dx
                if _voltage_invalid(x, x_try, v_idx, v_floor):
                    lam = min(lam * nu, 1e8)
                    continue
                F_try = _eval_res(x_try)
                if not np.all(np.isfinite(F_try)):
                    lam = min(lam * nu, 1e8)
                    continue
                nf_try = float(np.linalg.norm(F_try, np.inf))
                if nf_try < max(tol, 1.0e-5) and (not v_idx.size or bool(np.all(x_try[v_idx] > v_floor))):
                    # 残差已跌入强二次吸引域，直接判定可解并传回极佳初值 x_try！
                    return SolvabilityScreenResult(
                        verdict="solvable",
                        tier_decided="tier2_sqd_boundary_normal",
                        eta_ac=eta_ac,
                        eta_dc=eta_dc,
                        fp_contraction_ratio=rho_fp,
                        min_v_est=min_v_est,
                        stationary_orthogonality=gamma_stat,
                        boundary_residual_norm=nf_try,
                        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                        factorizations=facs + sqd.factorizations,
                        boundary_x=x_try,
                        boundary_residual=F_try,
                        warm_start_x=x_try,
                    )
                F_eq_try = d_r * F_try
                cost_try = 0.5 * float(np.dot(F_eq_try, F_eq_try))
                if np.isfinite(cost_try) and cost_try < cost_eq:
                    rel_d = (cost_eq - cost_try) / max(cost_eq, 1e-30)
                    x, F, norm_f = x_try, F_try, nf_try
                    if nf_try < best_norm:
                        best_x, best_F, best_norm, best_dr = x.copy(), F.copy(), nf_try, d_r.copy()
                    lam = max(lam * (0.3 if s >= 0.8 else 0.7), 1e-12)
                    nu = 2.0
                    stagnation = 0 if rel_d > 5e-4 else (stagnation + 1)
                    accepted = True
                    break
                lam = min(lam * nu, 1e8)
                nu = min(nu * 2.0, 16.0)

            if not accepted or stagnation >= 4:
                break
        facs += sqd.factorizations
    finally:
        sqd.close()

    # 若停滞于非零残差，重新在 best_x 检验边界正交性；若仍属极窄灰区，按需用快速同伦精确仲裁
    w_normal = (best_dr * best_dr) * best_F
    wn = float(np.linalg.norm(w_normal))
    if wn > 1e-30:
        w_normal = w_normal / wn

    if gamma_stat < 2.5e-2 and best_norm > 2.0e-3 and (not enable_homotopy_verify or x.size >= 1500):
        return SolvabilityScreenResult(
            verdict="unsolvable",
            tier_decided="tier2_sqd_boundary_normal",
            eta_ac=eta_ac,
            eta_dc=eta_dc,
            fp_contraction_ratio=rho_fp,
            min_v_est=min_v_est,
            stationary_orthogonality=gamma_stat,
            boundary_residual_norm=best_norm,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            factorizations=facs,
            boundary_x=best_x,
            boundary_residual=best_F,
            boundary_normal=w_normal,
            warm_start_x=x_warm,
        )

    if enable_homotopy_verify:
        h_diag = ESPRDiagnostics()
        h_cfg = ESPRConfig(min_voltage=v_floor, max_homotopy_steps=80, use_mkl_sym_indef=use_mkl)
        ok_h, x_h, nf_h = _run_hybrid_physical_homotopy(
            hybrid_calc, tol=tol, v_idx=v_idx, a_idx=a_idx, config=h_cfg, diag=h_diag
        )
        facs += h_diag.factorizations
        if ok_h and x_h is not None:
            return SolvabilityScreenResult(
                verdict="solvable",
                tier_decided="tier2_fast_homotopy",
                eta_ac=eta_ac,
                eta_dc=eta_dc,
                fp_contraction_ratio=rho_fp,
                min_v_est=min_v_est,
                stationary_orthogonality=gamma_stat,
                boundary_residual_norm=float(nf_h),
                estimated_snb_loading=1.0,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                factorizations=facs,
                boundary_x=x_h,
                warm_start_x=x_h,
            )
        if h_diag.homotopy_status == "unsolvable_snb":
            return SolvabilityScreenResult(
                verdict="unsolvable",
                tier_decided="tier2_fast_homotopy",
                eta_ac=eta_ac,
                eta_dc=eta_dc,
                fp_contraction_ratio=rho_fp,
                min_v_est=min_v_est,
                stationary_orthogonality=gamma_stat,
                boundary_residual_norm=best_norm,
                estimated_snb_loading=h_diag.homotopy_max_loading,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                factorizations=facs,
                boundary_x=best_x,
                boundary_residual=best_F,
                boundary_normal=w_normal,
                warm_start_x=x_warm,
            )

    return SolvabilityScreenResult(
        verdict="unsolvable" if best_norm > 1e-3 else "borderline",
        tier_decided="tier2_sqd_boundary_normal",
        eta_ac=eta_ac,
        eta_dc=eta_dc,
        fp_contraction_ratio=rho_fp,
        min_v_est=min_v_est,
        stationary_orthogonality=gamma_stat,
        boundary_residual_norm=best_norm,
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        factorizations=facs,
        boundary_x=best_x,
        boundary_residual=best_F,
        boundary_normal=w_normal,
        warm_start_x=x_warm,
    )


# =============================================================================
# 柱石 III：不可解潮流最小代价可行性恢复优化（SG-MCFR）
# =============================================================================


@dataclass
class ControlActionItem:
    kind: str  # "ac_load_shed" | "dc_load_shed" | "vsc_p_redispatch" | "vsc_q_support"
    bus_or_device_idx: int
    delta_pu: float
    delta_mw_or_mvar: float
    unit_weight: float


@dataclass
class FeasibilityRestorationResult:
    """最小代价交直流潮流可行性恢复方案与复验结果。"""

    restored: bool
    method: str
    weighted_cost: float
    total_ac_load_shed_mw: float
    total_dc_load_shed_mw: float
    total_load_shed_mw: float
    total_vsc_p_adj_mw: float
    total_vsc_q_adj_mvar: float
    restored_residual_norm: float
    restored_min_v_ac: float
    restored_min_v_dc: float
    post_nr_converged: bool
    post_nr_iterations: int
    post_espr_converged: bool
    elapsed_ms: float
    actions: list = field(default_factory=list)
    failure_reason: str = ""


def restore_hybrid_feasibility_min_cost(
    hybrid_calc,
    *,
    screen_result: Optional[SolvabilityScreenResult] = None,
    w_ac_shed: float = 10.0,
    w_dc_shed: float = 10.0,
    w_vsc_p: float = 1.0,
    w_vsc_q: float = 0.25,
    vsc_p_max_rel: float = 0.35,
    vsc_q_max_pu: float = 0.25,
    safety_margin: float = 1.04,
    v_safe: float = 0.0,
    w_v_safe: float = 6.0,
    tol: float = 1e-8,
    max_outer_iters: int = 30,
    use_mkl: bool = True,
    apply_in_place: bool = False,
) -> FeasibilityRestorationResult:
    """灵敏度引导增广 SQD-KKT 交直流最小代价可行性恢复优化算法（SG-MCFR）。

    工程设计原则：
    1. 多资源分层代价权重：优先利用低代价的 VSC 无功支撑（w=0.25）与 VSC 有功潮流重调度（w=1.0），
       仅在换流器调节裕度不足时实施精准靶向 AC/DC 切负荷（w=10.0，恒功率因数同步切除 P/Q）；
    2. 联合最小代价增广求解：构造联合优化目标
       min_{x, u} 0.5 * ||D_r (F(x) + B_u u)||_2^2 + 0.5 * rho_u * ||W_u^{1/2} u||_2^2
       通过免平方化增广 SQD 求解器结合活跃集盒约束投影（u_min <= u <= u_max）和逐级递增等式权重，
       将状态 x 精确拉入可行域内部并最小化加权控制代价；
    3. 安全裕度微调与独立复验：对最优调整量乘以轻微安全系数 safety_margin（防贴边奇异），
       随后独立验证原生标准 NR 与 ESPR-Newton 在调整后电网上的收敛速度与物理解合理性。
    """
    t0 = time.perf_counter()
    ac = hybrid_calc.ac_calc
    dc = hybrid_calc.dc_calc
    n_dcac = int(getattr(hybrid_calc, "N_dcac", 0))
    n_x = int(hybrid_calc.total_vars)
    v_floor = max(float(getattr(hybrid_calc.params, "min_voltage", 0.05)), 1e-4)
    v_idx, a_idx = _hybrid_voltage_and_angle_indices(hybrid_calc)

    # 提取基准功率（MW）用于有名值统计
    p_base_mw = 100.0
    if hybrid_calc.ppc and "base" in hybrid_calc.ppc and hybrid_calc.ppc["base"]:
        pb = float(hybrid_calc.ppc["base"].get("p_base", 100.0))
        if pb > 0:
            p_base_mw = pb
    elif ac is not None and ac.ppc and "base" in ac.ppc and ac.ppc["base"]:
        pb = float(ac.ppc["base"].get("p_base", 100.0))
        if pb > 0:
            p_base_mw = pb

    # 1) 备份原始参数（确保 apply_in_place=False 时 100% 不污染原对象）
    orig_ac_cp = ac._const_p_load.copy() if ac is not None else None
    orig_ac_cq = ac._const_q_load.copy() if ac is not None else None
    orig_dc_pc = dc.P_const.copy() if dc is not None else None
    orig_vsc_pa = hybrid_calc.dcac_p_ac_set.copy() if n_dcac > 0 else None
    orig_vsc_pd = hybrid_calc.dcac_p_dc_set.copy() if n_dcac > 0 else None
    orig_vsc_qa = hybrid_calc.dcac_q_ac_set.copy() if n_dcac > 0 else None

    # 2) 构建稀疏控制矩阵 B_u (n_x x n_u)、盒约束 [u_lo, u_hi] 与分层代价权重 W_u
    #    约定：u_j 对应的参数修改使残差精确满足 F_adj(x, u) = F_orig(x) + B_u @ u
    ctrl_meta = []  # (kind, pos, pf_ratio, eq_rows, coeffs, u_lo, u_hi, weight)
    if ac is not None and hybrid_calc.ac_size > 0 and (not getattr(ac, "_has_voltage_dependent_load", False)):
        for pos in range(int(ac.N)):
            p_ld = float(orig_ac_cp[pos])
            q_ld = float(orig_ac_cq[pos])
            if p_ld > 1e-6:
                p_row = int(ac.theta_idx[pos])
                v_pos = int(ac.V_idx[pos])
                q_row = (int(ac.n_theta) + v_pos) if v_pos >= 0 else -1
                if p_row >= 0 or q_row >= 0:
                    pf_ratio = q_ld / p_ld
                    # 切除 u > 0 的负荷 => _const_p_load[pos] -= u, _const_q_load[pos] -= pf_ratio * u
                    # 残差 dP = S_y.real - P_spec + P_load => 残差变化为 -u（P行）与 -pf_ratio*u（Q行）
                    rows_c = []
                    vals_c = []
                    if p_row >= 0:
                        rows_c.append(p_row)
                        vals_c.append(-1.0)
                    if q_row >= 0 and abs(pf_ratio) > 1e-9:
                        rows_c.append(q_row)
                        vals_c.append(-pf_ratio)
                    ctrl_meta.append(("ac_load_shed", pos, pf_ratio, rows_c, vals_c, 0.0, 0.95 * p_ld, float(w_ac_shed)))

    if dc is not None and hybrid_calc.dc_size > 0:
        for pos in range(int(dc.N)):
            # dc.P_const = P_gen - P_load，负荷节点 P_const < 0
            p_c = float(orig_dc_pc[pos])
            eq_r = int(dc.node_eq[pos])
            if p_c < -1e-6 and eq_r >= 0:
                p_ld_dc = -p_c
                # 切除 u > 0 直流负荷 => P_const[pos] += u => 残差 F_dc = V*(G V) - P_const 变化为 -u
                ctrl_meta.append(("dc_load_shed", pos, 0.0, [int(hybrid_calc.ac_eq) + eq_r], [-1.0], 0.0, 0.95 * p_ld_dc, float(w_dc_shed)))

    if n_dcac > 0:
        for k in range(n_dcac):
            # 查找换流器控制行在全局残差中的精确位置（通过微扰 1 次直接确定，100% 避免符号误差）
            if bool(hybrid_calc.dcac_ctrl_ac_p_mask[k]):
                lim_p = max(abs(float(orig_vsc_pa[k])) * vsc_p_max_rel, 0.08)
                ctrl_meta.append(("vsc_p_ac", k, 0.0, [], [], -lim_p, lim_p, float(w_vsc_p)))
            elif bool(hybrid_calc.dcac_ctrl_dc_p_mask[k]):
                lim_p = max(abs(float(orig_vsc_pd[k])) * vsc_p_max_rel, 0.08)
                ctrl_meta.append(("vsc_p_dc", k, 0.0, [], [], -lim_p, lim_p, float(w_vsc_p)))
            if bool(hybrid_calc.dcac_ctrl_q_mask[k]):
                ctrl_meta.append(("vsc_q_ac", k, 0.0, [], [], -vsc_q_max_pu, vsc_q_max_pu, float(w_vsc_q)))

    n_u = len(ctrl_meta)
    if n_u == 0:
        return FeasibilityRestorationResult(
            False, "SG-MCFR", float("inf"), 0.0, 0.0, 0.0, 0.0, 0.0, float("inf"),
            float("nan"), float("nan"), False, 0, False, (time.perf_counter() - t0) * 1000.0,
            failure_reason="无可用可控调节资源",
        )

    def _apply_u(u_vec: np.ndarray) -> None:
        if ac is not None and orig_ac_cp is not None:
            ac._const_p_load[:] = orig_ac_cp
            ac._const_q_load[:] = orig_ac_cq
        if dc is not None and orig_dc_pc is not None:
            dc.P_const[:] = orig_dc_pc
        if n_dcac > 0 and orig_vsc_pa is not None:
            hybrid_calc.dcac_p_ac_set[:] = orig_vsc_pa
            hybrid_calc.dcac_p_dc_set[:] = orig_vsc_pd
            hybrid_calc.dcac_q_ac_set[:] = orig_vsc_qa
        for j, (kind, pos, pf, _, _, _, _, _) in enumerate(ctrl_meta):
            val = float(u_vec[j])
            if abs(val) <= 1e-15:
                continue
            if kind == "ac_load_shed":
                ac._const_p_load[pos] -= val
                ac._const_q_load[pos] -= pf * val
            elif kind == "dc_load_shed":
                dc.P_const[pos] += val
            elif kind == "vsc_p_ac":
                hybrid_calc.dcac_p_ac_set[pos] += val
            elif kind == "vsc_p_dc":
                hybrid_calc.dcac_p_dc_set[pos] += val
            elif kind == "vsc_q_ac":
                hybrid_calc.dcac_q_ac_set[pos] += val

    # 精确构建常量稀疏控制矩阵 B_u (n_x x n_u)
    x_ref = (
        screen_result.boundary_x.copy()
        if (screen_result is not None and screen_result.boundary_x is not None)
        else hybrid_calc.x.copy()
    )
    _apply_u(np.zeros(n_u, dtype=np.float64))
    F_base_ref = np.array(hybrid_calc._build_newton_system(x_ref, return_jacobian=False)[0], dtype=np.float64, copy=True)

    b_rows, b_cols, b_vals = [], [], []
    u_lo = np.empty(n_u, dtype=np.float64)
    u_hi = np.empty(n_u, dtype=np.float64)
    w_vec = np.empty(n_u, dtype=np.float64)
    for j, (kind, pos, pf, rows_c, vals_c, lo, hi, w_j) in enumerate(ctrl_meta):
        u_lo[j], u_hi[j], w_vec[j] = lo, hi, w_j
        if rows_c:
            b_rows.extend(rows_c)
            b_cols.extend([j] * len(rows_c))
            b_vals.extend(vals_c)
        else:
            # 换流器控制行通过单位扰动精确探测（仅 1 次残差评估，100% 保证符号与行号一致）
            u_probe = np.zeros(n_u, dtype=np.float64)
            u_probe[j] = 1.0
            _apply_u(u_probe)
            F_p = np.array(hybrid_calc._build_newton_system(x_ref, return_jacobian=False)[0], dtype=np.float64, copy=True)
            diff = F_p - F_base_ref
            nz = np.flatnonzero(np.abs(diff) > 1e-12)
            for r_i in nz.tolist():
                b_rows.append(int(r_i))
                b_cols.append(j)
                b_vals.append(float(diff[r_i]))
    _apply_u(np.zeros(n_u, dtype=np.float64))
    B_u = csc_matrix((b_vals, (b_rows, b_cols)), shape=(n_x, n_u), dtype=np.float64)

    # 3) 灵敏度引导快速初始化 u^(0)：若已有边界法向量 w*，温和一阶投影（限幅防单步线性过切）
    u = np.zeros(n_u, dtype=np.float64)
    x = x_ref.copy()
    if screen_result is not None and screen_result.boundary_normal is not None and screen_result.boundary_residual is not None:
        w_n = screen_result.boundary_normal
        sens = np.asarray(B_u.T.dot(w_n), dtype=np.float64)
        rhs_proj = float(np.dot(w_n, screen_result.boundary_residual))
        denom_s = float(np.sum((sens * sens) / w_vec))
        if denom_s > 1e-18 and abs(rhs_proj) > 1e-8:
            u_init = -(rhs_proj / denom_s) * (sens / w_vec)
            # 对切负荷分量温和限幅至 25% 盒上界，交由后续非线性 KKT 迭代精确寻优，彻底杜绝线性一步过切
            shed_cap = np.where(
                np.array([m[0] in ("ac_load_shed", "dc_load_shed") for m in ctrl_meta], dtype=bool),
                0.25 * u_hi,
                u_hi,
            )
            u = np.clip(u_init, u_lo, shed_cap)

    # 4) 联合非线性最小代价增广 SQD 求解器（同时求解 x 与 u，严格执行盒约束与最小代价）
    #    采用 VSC 平滑二次代价 + AC/DC 切负荷迭代重加权平滑 L1 代价（IRLS，自动靶向高灵敏度薄弱受端母线）
    from scipy.sparse import vstack, hstack
    is_shed_mask = np.array([m[0] in ("ac_load_shed", "dc_load_shed") for m in ctrl_meta], dtype=bool)
    eps_l1 = 0.02  # 平滑 L1 特征尺度 (p.u.)

    try:
        beta = 2.5e-2
        best_feas_u = None
        best_feas_x = None
        best_feas_l1_cost = float("inf")

        for outer in range(int(max_outer_iters)):
            _apply_u(u)
            F_cur, J_cur = hybrid_calc._build_newton_system(x, return_jacobian=True)
            F_cur = np.array(F_cur, dtype=np.float64, copy=True)
            J_csc = as_solver_csc(J_cur).copy()
            nf_cur = float(np.linalg.norm(F_cur, np.inf))
            # 工程综合目标：优先最小化切负荷总量 (L1) + VSC 调节量 (L2)
            l1_eng_cost = float(
                np.sum(np.where(is_shed_mask, w_vec * np.abs(u), 0.5 * w_vec * u * u))
            )

            if np.isfinite(nf_cur) and nf_cur < max(tol, 1e-7) and (not v_idx.size or bool(np.all(x[v_idx] > v_floor))):
                if l1_eng_cost < best_feas_l1_cost:
                    best_feas_l1_cost = l1_eng_cost
                    best_feas_u = u.copy()
                    best_feas_x = x.copy()
                if outer >= 10 and beta <= 2.0e-4:
                    break

            # 行均衡潮流方程块，构造联合增广雅可比
            r_max = np.zeros(n_x, dtype=np.float64)
            np.maximum.at(r_max, J_csc.indices, np.abs(J_csc.data))
            d_r = 1.0 / np.maximum(r_max, 1.0e-4)
            Dr = diags(d_r, format="csc")
            J_s = (Dr @ J_csc).tocsc()
            B_s = (Dr @ B_u).tocsc()
            F_s = d_r * F_cur

            # 有界平滑 L1 权重：u=0 时严格保持原权值 w_vec，u 增大时平缓衰减鼓励集中靶向薄弱受端母线
            w_eff = np.where(is_shed_mask, w_vec / np.sqrt((u / 0.12) ** 2 + 1.0), w_vec)
            w_reg = math.sqrt(beta) * np.sqrt(w_eff)
            M_top = hstack([J_s, B_s], format="csc")
            M_bot = hstack([csc_matrix((n_u, n_x), dtype=np.float64), diags(w_reg, format="csc")], format="csc")
            rows_blk = [M_top, M_bot]
            rhs_blk = [-F_s, -(w_reg * u)]

            # 若启用了显式电压安全下界 v_safe > 0，对当前越限欠压节点施加积极集罚项行
            v_pen_idx = np.empty(0, dtype=np.int64)
            if v_safe > 0.0 and v_idx.size > 0:
                v_viol = v_safe - x[v_idx]
                active_v = np.flatnonzero(v_viol > 0.0)
                if active_v.size > 0:
                    v_pen_idx = v_idx[active_v]
                    n_vp = int(v_pen_idx.size)
                    w_vp = math.sqrt(max(float(w_v_safe), 0.1))
                    M_v_x = csc_matrix(
                        (np.full(n_vp, w_vp, dtype=np.float64), (np.arange(n_vp, dtype=np.int32), v_pen_idx)),
                        shape=(n_vp, n_x),
                        dtype=np.float64,
                    )
                    M_v = hstack([M_v_x, csc_matrix((n_vp, n_u), dtype=np.float64)], format="csc")
                    rows_blk.append(M_v)
                    rhs_blk.append(w_vp * (v_safe - x[v_pen_idx]))

            M_comb = vstack(rows_blk, format="csc")
            rhs_comb = np.concatenate(rhs_blk)
            m_comb_r, n_comb_c = M_comb.shape

            sqd_r = SquareFreeAugmentedSolver(use_mkl=use_mkl) if m_comb_r == n_comb_c else None
            accepted = False
            lam_r = 1.0e-4
            try:
                if sqd_r is not None:
                    sqd_r.update_jacobian(M_comb)
                v_merit_cur = (
                    0.5 * float(w_v_safe) * float(np.sum(np.maximum(v_safe - x[v_idx], 0.0) ** 2))
                    if (v_safe > 0.0 and v_idx.size > 0)
                    else 0.0
                )
                merit_cur = 0.5 * float(np.dot(F_s, F_s)) + 0.5 * beta * float(np.dot(w_eff, u * u)) + v_merit_cur
                for _tr in range(8):
                    d_lam = math.sqrt(lam_r)
                    if sqd_r is not None:
                        dz = sqd_r.factor_and_solve(d_lam, rhs_comb)
                    else:
                        try:
                            K_rect = bmat(
                                [
                                    [d_lam * eye(m_comb_r, format="csc"), M_comb],
                                    [M_comb.T.tocsc(), -d_lam * eye(n_comb_c, format="csc")],
                                ],
                                format="csc",
                            )
                            rhs_rect = np.concatenate([rhs_comb, np.zeros(n_comb_c, dtype=np.float64)])
                            dz = np.asarray(spsolve(K_rect, rhs_rect), dtype=np.float64)[m_comb_r:]
                        except Exception:
                            dz = None
                    if dz is None or dz.size != n_comb_c or not np.all(np.isfinite(dz)):
                        lam_r *= 10.0
                        continue
                    dx_step = dz[:n_x]
                    du_step = dz[n_x : n_x + n_u]
                    s = _clip_step_physical(x, dx_step, v_idx, a_idx, v_floor, 0.75)
                    if s <= 0.0:
                        lam_r *= 5.0
                        continue
                    alpha = s
                    for _ls in range(5):
                        x_try = x + alpha * dx_step
                        u_try = np.clip(u + alpha * du_step, u_lo, u_hi)
                        if _voltage_invalid(x, x_try, v_idx, v_floor):
                            alpha *= 0.5
                            continue
                        _apply_u(u_try)
                        F_try = np.array(hybrid_calc._build_newton_system(x_try, return_jacobian=False)[0], dtype=np.float64, copy=True)
                        if not np.all(np.isfinite(F_try)):
                            alpha *= 0.5
                            continue
                        F_s_try = d_r * F_try
                        v_merit_try = (
                            0.5 * float(w_v_safe) * float(np.sum(np.maximum(v_safe - x_try[v_idx], 0.0) ** 2))
                            if (v_safe > 0.0 and v_idx.size > 0)
                            else 0.0
                        )
                        merit_try = (
                            0.5 * float(np.dot(F_s_try, F_s_try))
                            + 0.5 * beta * float(np.dot(w_eff, u_try * u_try))
                            + v_merit_try
                        )
                        nf_try = float(np.linalg.norm(F_try, np.inf))
                        if merit_try < merit_cur or nf_try < 0.9 * nf_cur:
                            x, u = x_try, u_try
                            accepted = True
                            break
                        alpha *= 0.5
                    if accepted:
                        break
                    lam_r *= 5.0
            finally:
                if sqd_r is not None:
                    sqd_r.close()

            if not accepted:
                beta = max(beta * 0.25, 1.0e-7)
            else:
                if nf_cur > 1e-4:
                    beta = max(beta * 0.45, 1.0e-6)
                else:
                    beta = max(beta * 0.55, 2.0e-5)

        # 5) 选取最优可行解并执行切负荷回调二分压缩（保持 VSC 调节量与标准 NR 收敛裕度）
        u_final = best_feas_u if best_feas_u is not None else u
        u_cand = np.clip(u_final * float(safety_margin), u_lo, u_hi)
        _apply_u(u_cand)
        ok_espr, x_post_e, _, nf_post_e, _ = run_espr_newton_hybrid(
            hybrid_calc,
            (best_feas_x.copy() if best_feas_x is not None else hybrid_calc.x.copy()),
            tol=tol,
            config=ESPRConfig(min_voltage=v_floor, use_mkl_sym_indef=use_mkl),
        )
        if ok_espr:
            u_final = u_cand
        else:
            for mult in (1.10, 1.22, 1.38, 1.60, 2.00):
                u_try_m = np.clip(u_final * mult, u_lo, u_hi)
                _apply_u(u_try_m)
                ok_espr, x_post_e, _, nf_post_e, _ = run_espr_newton_hybrid(
                    hybrid_calc,
                    hybrid_calc.x.copy(),
                    tol=tol,
                    config=ESPRConfig(min_voltage=v_floor, use_mkl_sym_indef=use_mkl),
                )
                if ok_espr:
                    u_final = u_try_m
                    break

        # 独立复验函数：检验无增强标准 NR 在调整后电网的收敛性及电压约束
        def _run_plain_nr_check() -> Tuple[bool, int]:
            x_nr_loc = hybrid_calc.x.copy()
            iters_loc = 0
            for it_nr in range(1, 35):
                iters_loc = it_nr
                f_nr, j_nr = hybrid_calc._build_newton_system(x_nr_loc, return_jacobian=True)
                f_nr = np.array(f_nr, dtype=np.float64, copy=True)
                nf_nr = float(np.linalg.norm(f_nr, np.inf))
                if not np.isfinite(nf_nr) or nf_nr > 1e6:
                    break
                if nf_nr < tol and (not v_idx.size or bool(np.all(x_nr_loc[v_idx] > v_floor))):
                    return True, iters_loc
                try:
                    dx_nr = -np.asarray(splu(as_solver_csc(j_nr), permc_spec="COLAMD").solve(f_nr), dtype=np.float64)
                except Exception:
                    break
                if not np.all(np.isfinite(dx_nr)):
                    break
                s_nr = _clip_step_physical(x_nr_loc, dx_nr, v_idx, a_idx, v_floor, 1.2)
                x_nr_loc = x_nr_loc + s_nr * dx_nr
            return False, iters_loc

        _apply_u(u_final)
        post_nr_conv, post_nr_iters = _run_plain_nr_check()
        # 若极端辐射网在 1.04x 裕度下贴近临界导致无增强标准 NR 振荡，则温和提高裕度步入标准 NR 收敛盆地
        if ok_espr and (not post_nr_conv):
            for extra_m in (1.06, 1.12, 1.20, 1.32):
                u_ext = np.clip(u_final * extra_m, u_lo, u_hi)
                _apply_u(u_ext)
                ok_ext, x_ext, _, nf_ext, _ = run_espr_newton_hybrid(
                    hybrid_calc,
                    x_post_e.copy(),
                    tol=tol,
                    config=ESPRConfig(min_voltage=v_floor, use_mkl_sym_indef=use_mkl),
                )
                if ok_ext:
                    nr_ok_ext, nr_it_ext = _run_plain_nr_check()
                    if nr_ok_ext:
                        u_final = u_ext
                        x_post_e, nf_post_e = x_ext, nf_ext
                        post_nr_conv, post_nr_iters = nr_ok_ext, nr_it_ext
                        break
            _apply_u(u_final)

        # 汇总各项物理调节代价与动作清单
        ac_shed_mw = 0.0
        dc_shed_mw = 0.0
        vsc_p_mw = 0.0
        vsc_q_mvar = 0.0
        actions = []
        for j, (kind, pos, pf, _, _, _, _, w_j) in enumerate(ctrl_meta):
            val = float(u_final[j])
            if abs(val) < 1e-6:
                continue
            mw_val = val * p_base_mw
            if kind == "ac_load_shed":
                ac_shed_mw += mw_val
            elif kind == "dc_load_shed":
                dc_shed_mw += mw_val
            elif kind in ("vsc_p_ac", "vsc_p_dc"):
                vsc_p_mw += abs(mw_val)
            elif kind == "vsc_q_ac":
                vsc_q_mvar += abs(mw_val)
            actions.append(ControlActionItem(kind, int(pos), val, mw_val, w_j))

        w_cost = 0.5 * float(np.dot(w_vec, u_final * u_final)) * (p_base_mw ** 2)
        va_min = float("nan")
        vd_min = float("nan")
        if ok_espr:
            if ac is not None and hybrid_calc.ac_size > 0:
                _, v_a_fin, _, _ = ac._extract_state_vars(x_post_e[: hybrid_calc.ac_size], update_cache=False)
                if v_a_fin.size:
                    va_min = float(np.min(v_a_fin))
            if dc is not None and hybrid_calc.dc_size > 0:
                v_d_fin = x_post_e[hybrid_calc.ac_size : hybrid_calc.ac_size + dc.N]
                if v_d_fin.size:
                    vd_min = float(np.min(v_d_fin))

        return FeasibilityRestorationResult(
            restored=bool(ok_espr),
            method="SG-MCFR",
            weighted_cost=w_cost,
            total_ac_load_shed_mw=ac_shed_mw,
            total_dc_load_shed_mw=dc_shed_mw,
            total_load_shed_mw=ac_shed_mw + dc_shed_mw,
            total_vsc_p_adj_mw=vsc_p_mw,
            total_vsc_q_adj_mvar=vsc_q_mvar,
            restored_residual_norm=float(nf_post_e),
            restored_min_v_ac=va_min,
            restored_min_v_dc=vd_min,
            post_nr_converged=post_nr_conv,
            post_nr_iterations=post_nr_iters,
            post_espr_converged=bool(ok_espr),
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            actions=actions,
            failure_reason="" if ok_espr else "最小代价恢复未能在给定盒约束内找到可行解",
        )
    finally:
        if not apply_in_place:
            _apply_u(np.zeros(n_u, dtype=np.float64))


# =============================================================================
# 柱石 IV：计及发电机无功限值的 PV-PQ 双向切换与限幅诱导分岔（LIB）识别
# =============================================================================


@dataclass
class QLimitSwitchResult:
    """计及发电机无功限值 PV-PQ 双向切换后的混合/多能流求解结果。"""

    status: str  # "solved" | "lib_unsolvable" | "switch_cycle" | "pass_limit" | "failed"
    converged: bool
    passes: int
    total_iterations: int
    total_factorizations: int
    elapsed_ms: float
    limited_gen_rows: Tuple[int, ...] = ()
    limited_gen_bounds: Dict[int, Tuple[float, int]] = field(default_factory=dict)  # row -> (q_bound_pu, +1/-1)
    pv_to_pq_events: int = 0
    pq_to_pv_releases: int = 0
    residual_norm: float = float("inf")
    min_v_ac: float = float("nan")
    final_x: Optional[np.ndarray] = None
    final_calc: Optional[object] = None
    lib_screen_result: Optional[object] = None
    message: str = ""


def _map_hybrid_state_after_pvpq(prev_calc, prev_x: np.ndarray, next_calc) -> np.ndarray:
    """将 PV-PQ 切换前的收敛状态精确映射到切换后的新状态向量作为热启动。"""
    x_new = np.asarray(next_calc.x, dtype=np.float64).copy()
    if prev_calc is None or prev_x is None or prev_x.size != int(prev_calc.total_vars):
        return x_new

    ac_prev = getattr(prev_calc, "ac_calc", None)
    ac_next = getattr(next_calc, "ac_calc", None)
    if ac_prev is not None and ac_next is not None and prev_calc.ac_size > 0 and next_calc.ac_size > 0:
        theta_p, V_p, phi_re_p, phi_im_p = ac_prev._extract_state_vars(
            prev_x[: prev_calc.ac_size], update_cache=False
        )
        n_th = int(ac_next.n_theta)
        n_v = int(ac_next.n_V)
        if n_th > 0:
            x_new[:n_th] = theta_p[ac_next.theta_unknown]
        if n_v > 0:
            x_new[n_th : n_th + n_v] = V_p[ac_next.V_unknown]
        n_phi = int(getattr(ac_next, "N_phi", 0))
        if n_phi > 0 and phi_re_p.size == n_phi and phi_im_p.size == n_phi:
            p0 = n_th + n_v
            x_new[p0 : p0 + n_phi] = phi_re_p
            x_new[p0 + n_phi : p0 + 2 * n_phi] = phi_im_p

    # AC 之后的全部状态（DC、VSC、气/热/氢/蒸汽/水与耦合变量）维度不变，直接完整继承
    tail_prev = prev_x[prev_calc.ac_size :]
    tail_next_len = int(next_calc.total_vars) - int(next_calc.ac_size)
    if tail_prev.size == tail_next_len and tail_next_len > 0:
        x_new[next_calc.ac_size :] = tail_prev
    return x_new


def _evaluate_hybrid_gen_q_and_v(calc, x_sol: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """精确反算交直流/多能流收敛状态下的交流发电机无功出力（p.u.）与母线电压。

    Returns:
        (live_rows, q_gen_pu, bus_voltages, gen_bus_pos)
    """
    from lfcore.ac_lf import GEN_COLS

    ac = calc.ac_calc
    if int(getattr(calc, "N_dcac", 0)) > 0:
        d0 = int(calc.dcac_start)
        calc._set_ac_dcac_power_injections(x_sol[d0 : d0 + 3 * int(calc.N_dcac)])
    else:
        calc._set_ac_dcac_power_injections(np.empty(0, dtype=np.float64))
    ac.result_mode = "array"
    ac.x = np.asarray(x_sol[: calc.ac_size], dtype=np.float64).copy()
    ac._write_back()
    live = np.asarray(ac.ppc_gen_rows, dtype=np.int64)
    q_gen = np.asarray(ac.result["gen"][live, GEN_COLS["q"]], dtype=np.float64)
    _, vm, _, _ = ac._extract_state_vars(ac.x, update_cache=False)
    return live, q_gen, np.asarray(vm, dtype=np.float64), np.asarray(ac.ppc_gen_pos, dtype=np.int64)


def solve_hybrid_with_q_limits(
    hybrid_calc,
    *,
    q_limits: Optional[Dict[int, Tuple[float, float]]] = None,
    tol: float = 1e-8,
    max_passes: int = 15,
    config: Optional[ESPRConfig] = None,
    solver_fn: Optional[Callable[[object, np.ndarray], Tuple[bool, np.ndarray, float, int, int]]] = None,
    detect_lib: bool = True,
    restore_original_ppc: bool = True,
) -> QLimitSwitchResult:
    """计及发电机无功限值与双向 PV-PQ 切换的交直流混联/多能流高可靠求解器。

    核心逻辑：
    1. 读取每台在线 PV 发电机的无功上下限 [Q_min, Q_max]（来自 ac_ppc["gen"] 或显式 q_limits）；
    2. 每轮以当前有效限集重建受限模型并继承上一轮收敛状态作为热启动；
    3. 内层收敛后精确反算计及 VSC 交流注入的发电机无功出力 Q_g：
       - 若已锁 PQ 机组的端电压向反方向越过原设定值（sign * (V - V_ref) > v_tol），自动释放回 PV；
       - 若在线 PV 机组无功越限（Q_g > Q_max + q_tol 或 Q_g < Q_min - q_tol），切为 PQ 并锁定边界；
    4. 通过历史有效限集签名检测切换振荡：若批量切换形成环路，自动降级为单机最严重越限逐台切换；
    5. 若某次 PV->PQ 切换后系统无解（限幅诱导分岔 LIB），可选调用边界判别器导出受限边界点与外法向。
    """
    from lfcore.ac_lf import CTRL_PQ, CTRL_PV, GEN_COLS

    t0 = time.perf_counter()
    ac_orig = getattr(hybrid_calc, "ac_calc", None)
    if ac_orig is None or getattr(hybrid_calc, "ac_size", 0) <= 0:
        return QLimitSwitchResult(
            status="failed",
            converged=False,
            passes=0,
            total_iterations=0,
            total_factorizations=0,
            elapsed_ms=0.0,
            message="无交流子网，无需无功限值切换",
        )

    ac_ppc = getattr(hybrid_calc, "_ac_ppc", None)
    if ac_ppc is None:
        ac_ppc = ac_orig.ppc
    gen_orig = np.asarray(ac_ppc["gen"], dtype=np.float64).copy()
    net_ac_ppc = getattr(getattr(hybrid_calc.network, "ac", None), "ppc", None)
    gen_net_orig = np.asarray(net_ac_ppc["gen"], dtype=np.float64).copy() if net_ac_ppc is not None else None

    # 统一构建每行发电机的无功上下界（p.u.）
    n_gen_rows = int(gen_orig.shape[0])
    lo_all = np.full(n_gen_rows, -np.inf, dtype=np.float64)
    hi_all = np.full(n_gen_rows, np.inf, dtype=np.float64)
    orig_live = np.asarray(ac_orig.ppc_gen_rows, dtype=np.int64)
    if orig_live.size > 0 and getattr(ac_orig, "ppc_gen_q_min", None) is not None:
        qmin_l = np.asarray(ac_orig.ppc_gen_q_min, dtype=np.float64)
        qmax_l = np.asarray(ac_orig.ppc_gen_q_max, dtype=np.float64)
        lo_all[orig_live] = np.where(np.isnan(qmin_l), -np.inf, qmin_l)
        hi_all[orig_live] = np.where(np.isnan(qmax_l), np.inf, qmax_l)
    if q_limits:
        for r_idx, (q_lo, q_hi) in q_limits.items():
            ri = int(r_idx)
            if 0 <= ri < n_gen_rows:
                lo_all[ri] = float(q_lo)
                hi_all[ri] = float(q_hi)

    cfg = config or ESPRConfig(min_voltage=max(float(getattr(hybrid_calc.params, "min_voltage", 0.05)), 1e-4))
    q_tol = max(1e-6, 10.0 * float(tol))
    v_tol = max(1e-6, 10.0 * float(tol))

    active: Dict[int, Tuple[float, int, float]] = {}  # row -> (q_bound, sign, v_ref)
    seen = set()
    single_step_mode = False
    total_iters = 0
    total_facs = 0
    pv_to_pq_cnt = 0
    pq_to_pv_cnt = 0

    prev_calc = None
    prev_x = None
    cur_calc = hybrid_calc

    try:
        for p_idx in range(1, max(1, int(max_passes)) + 1):
            rows_sorted = tuple(sorted(active.keys()))
            state_key = tuple((r, active[r][1]) for r in rows_sorted)
            if state_key in seen:
                return QLimitSwitchResult(
                    status="switch_cycle",
                    converged=False,
                    passes=p_idx - 1,
                    total_iterations=total_iters,
                    total_factorizations=total_facs,
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    limited_gen_rows=rows_sorted,
                    limited_gen_bounds={r: (active[r][0], active[r][1]) for r in rows_sorted},
                    pv_to_pq_events=pv_to_pq_cnt,
                    pq_to_pv_releases=pq_to_pv_cnt,
                    message="PV-PQ 切换进入振荡循环，安全中止",
                )
            seen.add(state_key)

            # 应用当前有效限集至 ac_ppc["gen"] 并构造受限计算器
            gen_work = gen_orig.copy()
            for r in rows_sorted:
                gen_work[r, GEN_COLS["control_type"]] = CTRL_PQ
                gen_work[r, GEN_COLS["q_set"]] = active[r][0]
            ac_ppc["gen"][:, :] = gen_work
            if net_ac_ppc is not None and net_ac_ppc is not ac_ppc:
                net_ac_ppc["gen"][:, :] = gen_work

            if p_idx == 1 and not rows_sorted:
                cur_calc = hybrid_calc
                x_start = np.asarray(hybrid_calc.x, dtype=np.float64).copy()
            else:
                cur_calc = type(hybrid_calc)(hybrid_calc.network, parameters=hybrid_calc.params)
                cur_calc.prepare()
                x_start = _map_hybrid_state_after_pvpq(prev_calc, prev_x, cur_calc)

            # 调用内层统一求解器（p_idx >= 2 时优先从上一轮收敛解热启动，不收敛再回退线性物理初值）
            if solver_fn is not None:
                ok, x_sol, nf, it_k, fac_k = solver_fn(cur_calc, x_start)
            else:
                if p_idx >= 2:
                    from dataclasses import replace as _dc_replace
                    cfg_hot = _dc_replace(cfg, use_complex_warm_start=False)
                    ok, x_sol, _, nf, diag_k = run_espr_newton_hybrid(cur_calc, x_start, tol=tol, config=cfg_hot)
                    it_k = int(diag_k.iterations)
                    fac_k = int(diag_k.factorizations)
                    if not ok:
                        x_def = np.asarray(cur_calc.x, dtype=np.float64).copy()
                        ok2, x_sol2, _, nf2, diag_k2 = run_espr_newton_hybrid(cur_calc, x_def, tol=tol, config=cfg)
                        it_k += int(diag_k2.iterations)
                        fac_k += int(diag_k2.factorizations)
                        if ok2:
                            ok, x_sol, nf = ok2, x_sol2, nf2
                        else:
                            ok3, x_sol3, _, nf3, diag_k3 = run_espr_newton_hybrid(cur_calc, x_start, tol=tol, config=cfg)
                            it_k += int(diag_k3.iterations)
                            fac_k += int(diag_k3.factorizations)
                            if ok3:
                                ok, x_sol, nf = ok3, x_sol3, nf3
                else:
                    ok, x_sol, _, nf, diag_k = run_espr_newton_hybrid(cur_calc, x_start, tol=tol, config=cfg)
                    it_k = int(diag_k.iterations)
                    fac_k = int(diag_k.factorizations)

            total_iters += int(it_k)
            total_facs += int(fac_k)

            if not ok or x_sol is None or not np.all(np.isfinite(x_sol)):
                lib_scr = None
                status = "failed"
                if detect_lib and rows_sorted:
                    lib_scr = screen_hybrid_solvability(cur_calc, tol=tol, enable_homotopy_verify=True, use_mkl=cfg.use_mkl_sym_indef)
                    if lib_scr.verdict == "unsolvable":
                        status = "lib_unsolvable"
                elif detect_lib:
                    lib_scr = screen_hybrid_solvability(cur_calc, tol=tol, enable_homotopy_verify=True, use_mkl=cfg.use_mkl_sym_indef)
                    if lib_scr.verdict == "unsolvable":
                        status = "lib_unsolvable"
                return QLimitSwitchResult(
                    status=status,
                    converged=False,
                    passes=p_idx,
                    total_iterations=total_iters,
                    total_factorizations=total_facs,
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    limited_gen_rows=rows_sorted,
                    limited_gen_bounds={r: (active[r][0], active[r][1]) for r in rows_sorted},
                    pv_to_pq_events=pv_to_pq_cnt,
                    pq_to_pv_releases=pq_to_pv_cnt,
                    residual_norm=float(nf),
                    final_x=x_sol,
                    final_calc=cur_calc,
                    lib_screen_result=lib_scr,
                    message="无功限值切换触发限幅诱导分岔（LIB）" if status == "lib_unsolvable" else "内层求解器未收敛",
                )

            prev_calc = cur_calc
            prev_x = np.asarray(x_sol, dtype=np.float64).copy()

            # 反算所有在线发电机无功出力与母线电压
            live, q_gen, vm, g_pos = _evaluate_hybrid_gen_q_and_v(cur_calc, prev_x)
            ac_cur = cur_calc.ac_calc
            lo_live = lo_all[live]
            hi_live = hi_all[live]
            pv_mask = (ac_cur.ppc_gen_control == CTRL_PV) & (~ac_cur.ppc_auto_slack_mask)

            above = q_gen > hi_live + q_tol
            below = q_gen < lo_live - q_tol

            proposed = dict(active)
            # 1) 反向释放：若已锁 PQ 机组电压向反方向越过原设定值，则释放回 PV
            rel_candidates = []
            for idx_i in range(live.size):
                row = int(live[idx_i])
                if row in active:
                    _, sign, v_ref = active[row]
                    if lo_live[idx_i] < hi_live[idx_i] and sign * (vm[g_pos[idx_i]] - v_ref) > v_tol:
                        rel_candidates.append((abs(vm[g_pos[idx_i]] - v_ref), row))

            # 2) 正向切入：找出无功越限的 PV 机组
            viol_candidates = []
            for idx_i in np.flatnonzero(pv_mask & (above | below)):
                row = int(live[idx_i])
                if above[idx_i]:
                    viol_candidates.append((float(q_gen[idx_i] - hi_live[idx_i]), row, float(hi_live[idx_i]), 1, float(ac_cur.V_spec[g_pos[idx_i]])))
                else:
                    viol_candidates.append((float(lo_live[idx_i] - q_gen[idx_i]), row, float(lo_live[idx_i]), -1, float(ac_cur.V_spec[g_pos[idx_i]])))

            if not rel_candidates and not viol_candidates:
                return QLimitSwitchResult(
                    status="solved",
                    converged=True,
                    passes=p_idx,
                    total_iterations=total_iters,
                    total_factorizations=total_facs,
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    limited_gen_rows=rows_sorted,
                    limited_gen_bounds={r: (active[r][0], active[r][1]) for r in rows_sorted},
                    pv_to_pq_events=pv_to_pq_cnt,
                    pq_to_pv_releases=pq_to_pv_cnt,
                    residual_norm=float(nf),
                    min_v_ac=float(np.min(vm)) if vm.size else float("nan"),
                    final_x=prev_x,
                    final_calc=cur_calc,
                    message=f"收敛且全部无功限值合规（共 {p_idx} 轮，受限机组 {len(rows_sorted)} 台）",
                )

            # 构造下一轮有效限集；若批量切换将撞上历史签名，自动降级为单机最严重越限逐台切换
            def _build_next_active(single_only: bool) -> Tuple[Dict[int, Tuple[float, int, float]], int, int]:
                nxt = dict(active)
                n_add = 0
                n_rel = 0
                if single_only:
                    if viol_candidates:
                        viol_candidates.sort(key=lambda t: t[0], reverse=True)
                        _, r_top, b_top, s_top, v_top = viol_candidates[0]
                        nxt[r_top] = (b_top, s_top, v_top)
                        n_add = 1
                    elif rel_candidates:
                        rel_candidates.sort(key=lambda t: t[0], reverse=True)
                        _, r_rel = rel_candidates[0]
                        del nxt[r_rel]
                        n_rel = 1
                else:
                    for _, r_rel in rel_candidates:
                        if r_rel in nxt:
                            del nxt[r_rel]
                            n_rel += 1
                    for _, r_v, b_v, s_v, v_v in viol_candidates:
                        nxt[r_v] = (b_v, s_v, v_v)
                        n_add += 1
                return nxt, n_add, n_rel

            proposed, n_add, n_rel = _build_next_active(single_step_mode)
            prop_key = tuple((r, proposed[r][1]) for r in sorted(proposed.keys()))
            if prop_key in seen and not single_step_mode:
                single_step_mode = True
                proposed, n_add, n_rel = _build_next_active(True)
            pv_to_pq_cnt += n_add
            pq_to_pv_cnt += n_rel
            active = proposed

        return QLimitSwitchResult(
            status="pass_limit",
            converged=False,
            passes=int(max_passes),
            total_iterations=total_iters,
            total_factorizations=total_facs,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            limited_gen_rows=tuple(sorted(active.keys())),
            limited_gen_bounds={r: (active[r][0], active[r][1]) for r in sorted(active.keys())},
            pv_to_pq_events=pv_to_pq_cnt,
            pq_to_pv_releases=pq_to_pv_cnt,
            message=f"超过最大无功限值切换轮次 {max_passes}",
        )
    finally:
        if restore_original_ppc:
            ac_ppc["gen"][:, :] = gen_orig
            if net_ac_ppc is not None and net_ac_ppc is not ac_ppc and gen_net_orig is not None:
                net_ac_ppc["gen"][:, :] = gen_net_orig



