import hashlib
import itertools
import math
import os
import threading
import warnings
import weakref
import zlib
from array import array
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from scipy.linalg import cho_factor as CHO_FACTOR
from scipy.linalg import cho_solve as CHO_SOLVE
from scipy.linalg import lu_factor as LU_FACTOR
from scipy.linalg import lu_solve as LU_SOLVE
from scipy.linalg import solve_triangular as SOLVE_TRIANGULAR
from scipy.linalg.lapack import dposv as DPOSV
from scipy.linalg.lapack import dpotrf as DPOTRF
from scipy.linalg.lapack import dpotri as DPOTRI
from scipy.linalg.lapack import dtrtri as DTRTRI
from scipy.sparse import bmat as SP_BMAT
from scipy.sparse import coo_matrix as SP_COO_MATRIX
from scipy.sparse import csc_matrix as SP_CSC_MATRIX
from scipy.sparse import csr_matrix as SP_CSR_MATRIX
from scipy.sparse import diags as SP_DIAGS
from scipy.sparse import eye as SP_EYE
from scipy.sparse import hstack as SP_HSTACK
from scipy.sparse import issparse as SP_ISSPARSE
from scipy.sparse import tril as SP_TRIL
from scipy.sparse.csgraph import connected_components as SP_CONNECTED_COMPONENTS
from scipy.sparse.csgraph import maximum_bipartite_matching as SP_MAX_BIPARTITE_MATCHING
from scipy.sparse.csgraph import structural_rank as SP_STRUCTURAL_RANK
from scipy.sparse.linalg import MatrixRankWarning as SP_MATRIX_RANK_WARNING
from scipy.sparse.linalg import eigsh as SP_EIGSH
from scipy.sparse.linalg import splu as SP_SPLU
from scipy.sparse.linalg import lsmr as SP_LSMR
from scipy.sparse.linalg import spsolve as SP_SPSOLVE
from scipy.sparse.linalg import spsolve_triangular as SP_SPSOLVE_TRIANGULAR

try:
    from sksparse.cholmod import cholesky as CHOLMOD_CHOLESKY
    from sksparse.cholmod import analyze as CHOLMOD_ANALYZE
except Exception:
    CHOLMOD_CHOLESKY = None
    CHOLMOD_ANALYZE = None

try:
    from sksparse.cholmod import cholesky_AAt as CHOLMOD_CHOLESKY_AAT
    from sksparse.cholmod import analyze_AAt as CHOLMOD_ANALYZE_AAT
except Exception:
    CHOLMOD_CHOLESKY_AAT = None
    CHOLMOD_ANALYZE_AAT = None

try:
    from sksparse.cholmod import CholmodNotPositiveDefiniteError
except Exception:
    CholmodNotPositiveDefiniteError = None

try:
    from .mkl_pardiso import (
        MKLPardisoFactor,
        MKLPardisoFactorizationError,
        _upper_csr_from_symmetric_csr,
        build_upper_csr_from_aat,
        get_linear_solver_preference,
        is_mkl_pardiso_available,
        pardiso_superset_reuse_enabled,
    )
except Exception:
    MKLPardisoFactor = None
    MKLPardisoFactorizationError = None
    _upper_csr_from_symmetric_csr = None
    build_upper_csr_from_aat = None
    get_linear_solver_preference = lambda: "auto"  # noqa: E731
    is_mkl_pardiso_available = lambda: False  # noqa: E731
    pardiso_superset_reuse_enabled = lambda: False  # noqa: E731

try:
    from .native_kernels import (
        aat_diag_and_non_constraint_diag_native as NATIVE_AAT_DIAG_PAIR,
        bfs_active_alm_subspace_native as NATIVE_BFS_ACTIVE_ALM_SUBSPACE,
        csr_col_sq_sum_native as NATIVE_CSR_COL_SQ_SUM,
        get_native_scatter_chunk_fn as NATIVE_GET_SCATTER_CHUNK_FN,
        is_native_kernels_available as IS_NATIVE_KERNELS_AVAILABLE,
        leverage_from_selected_inv_native as NATIVE_LEVERAGE_FROM_SELECTED_INV,
        mask_pin_csc_and_free_diag_native as NATIVE_MASK_PIN_CSC_AND_FREE_DIAG,
        pack_fixed_width_cols_to_csc_native as NATIVE_PACK_FIXED_WIDTH_COLS_TO_CSC,
        quantiles_1d_fast_native as NATIVE_QUANTILES_1D_FAST,
        row_scale_csr_data_native as NATIVE_ROW_SCALE_CSR_DATA,
        scale_csr_data_masked_native as NATIVE_SCALE_CSR_DATA_MASKED,
        scale_data_by_indices_native as NATIVE_SCALE_DATA_BY_INDICES,
        scatter_chunk_to_csr_data_native as NATIVE_SCATTER_CHUNK_TO_CSR_DATA,
        schweppe_gm_psi_native as NATIVE_SCHWEPPE_GM_PSI,
        spearman_corr_fast_native as NATIVE_SPEARMAN_CORR_FAST,
        stable_bucket_partition_native as NATIVE_STABLE_BUCKET_PARTITION,
        supernodal_selected_inverse_native as NATIVE_SUPERNODAL_SELECTED_INVERSE,
        weighted_residual_topk_native as NATIVE_WEIGHTED_RESIDUAL_TOPK,
    )
except Exception:
    NATIVE_AAT_DIAG_PAIR = None
    NATIVE_BFS_ACTIVE_ALM_SUBSPACE = None
    NATIVE_CSR_COL_SQ_SUM = None
    NATIVE_GET_SCATTER_CHUNK_FN = None
    IS_NATIVE_KERNELS_AVAILABLE = lambda: False  # noqa: E731
    NATIVE_LEVERAGE_FROM_SELECTED_INV = None
    NATIVE_MASK_PIN_CSC_AND_FREE_DIAG = None
    NATIVE_PACK_FIXED_WIDTH_COLS_TO_CSC = None
    NATIVE_QUANTILES_1D_FAST = None
    NATIVE_ROW_SCALE_CSR_DATA = None
    NATIVE_SCALE_CSR_DATA_MASKED = None
    NATIVE_SCALE_DATA_BY_INDICES = None
    NATIVE_SCATTER_CHUNK_TO_CSR_DATA = None
    NATIVE_SCHWEPPE_GM_PSI = None
    NATIVE_SPEARMAN_CORR_FAST = None
    NATIVE_STABLE_BUCKET_PARTITION = None
    NATIVE_SUPERNODAL_SELECTED_INVERSE = None
    NATIVE_WEIGHTED_RESIDUAL_TOPK = None

try:
    from .se_partition_parallel import (
        ExactSchurPartitionSolver,
        discover_bbd_partition,
        get_partition_parallel_mode,
        is_partition_parallel_available,
    )
except Exception:
    ExactSchurPartitionSolver = None
    discover_bbd_partition = None
    get_partition_parallel_mode = lambda: "off"  # noqa: E731
    is_partition_parallel_available = lambda: False  # noqa: E731

# MKL PARDISO 符号分析存在固定初始化开销，仅在中大规模状态数上启用，小网保留 CHOLMOD/LAPACK 极速路径
_PARDISO_MIN_STATE_COUNT = 2000


_SE_MATH_CACHE_LOCK = threading.RLock()
_NORMAL_EQUATION_PATTERN_CACHE = {}
_NORMAL_EQUATION_PATTERN_IDENTITY_CACHE = []
_SPARSE_PATTERN_EXPANSION_CACHE = {}
_SPARSE_PATTERN_LINEAR_INDEX_CACHE = {}
_SPARSE_CSR_ROW_INDEX_CACHE = {}
_MAX_DIRECT_NORMAL_ASSEMBLY_PAIRS = 2_000_000

# 全局单调递增的 A·A^T 操作数装配版本号：求解器以 (id(A), version) 判定能否原位复用已分解数值，
# 若版本号按对象各自从 0 计数，旧对象回收后新对象复用同一地址即会碰撞并误用旧矩阵数值分解。
_AAT_ASSEMBLY_VERSION_COUNTER = itertools.count(1)


def _next_aat_assembly_version() -> int:
    """返回进程内全局唯一的 A·A^T 操作数装配版本号。"""
    return next(_AAT_ASSEMBLY_VERSION_COUNTER)


def build_canonical_csr_fast(
    data: np.ndarray,
    indices: np.ndarray,
    indptr: np.ndarray,
    shape: Tuple[int, int],
    *,
    has_sorted_indices: bool = True,
    has_canonical_format: bool = True,
) -> SP_CSR_MATRIX:
    """在已知 (data, indices, indptr) 为合法规范 CSR 数组时零校验快速构造 csr_matrix。

    绕过 scipy.sparse.csr_matrix.__init__ 中高频重复执行的 get_index_dtype / check_format 扫描，
    在严格保持矩阵语义按位一致的前提下显著降低中小型多能网迭代装配开销。
    """
    if indices.dtype != indptr.dtype:
        idx_dt = np.result_type(indices.dtype, indptr.dtype)
        indices = np.asarray(indices, dtype=idx_dt)
        indptr = np.asarray(indptr, dtype=idx_dt)
    mat = SP_CSR_MATRIX.__new__(SP_CSR_MATRIX)
    mat._shape = (int(shape[0]), int(shape[1]))
    mat.maxprint = 50
    mat.data = data
    mat.indices = indices
    mat.indptr = indptr
    mat._has_sorted_indices = bool(has_sorted_indices)
    mat._has_canonical_format = bool(has_canonical_format)
    return mat


def build_canonical_csc_fast(
    data: np.ndarray,
    indices: np.ndarray,
    indptr: np.ndarray,
    shape: Tuple[int, int],
    *,
    has_sorted_indices: bool = True,
    has_canonical_format: bool = True,
) -> SP_CSC_MATRIX:
    """在已知 (data, indices, indptr) 为合法规范 CSC 数组时零校验快速构造 csc_matrix。"""
    if indices.dtype != indptr.dtype:
        idx_dt = np.result_type(indices.dtype, indptr.dtype)
        indices = np.asarray(indices, dtype=idx_dt)
        indptr = np.asarray(indptr, dtype=idx_dt)
    mat = SP_CSC_MATRIX.__new__(SP_CSC_MATRIX)
    mat._shape = (int(shape[0]), int(shape[1]))
    mat.maxprint = 50
    mat.data = data
    mat.indices = indices
    mat.indptr = indptr
    mat._has_sorted_indices = bool(has_sorted_indices)
    mat._has_canonical_format = bool(has_canonical_format)
    return mat


def fast_csc_hstack_pair(A_csc, B_csc, *, cache: Optional[dict] = None) -> SP_CSC_MATRIX:
    """零校验横向拼接两个同高 CSC 矩阵 ``[A_csc, B_csc]``，绕过 SciPy ``hstack`` 多次索引类型扫描。

    可选传入 ``cache`` 字典：当两侧矩阵的只读稀疏拓扑 ``(indptr, indices)`` 与上一步身份一致时，
    直接复用缓存的只读 ``(out_indptr, out_indices)``，免除百万级整型拼接与下游 ``np.array_equal`` 校验。
    """
    a_mat = A_csc if getattr(A_csc, "format", None) == "csc" else A_csc.tocsc()
    b_mat = B_csc if getattr(B_csc, "format", None) == "csc" else B_csc.tocsc()
    n_rows = int(a_mat.shape[0])
    if n_rows != int(b_mat.shape[0]):
        raise ValueError(f"fast_csc_hstack_pair row mismatch: {a_mat.shape} vs {b_mat.shape}")
    if int(b_mat.shape[1]) == 0:
        return a_mat
    if int(a_mat.shape[1]) == 0:
        return b_mat
    a_nnz = int(a_mat.indptr[-1])
    b_nnz = int(b_mat.indptr[-1])
    tot_nnz = a_nnz + b_nnz
    a_cols = int(a_mat.shape[1])
    b_cols = int(b_mat.shape[1])
    a_dat = np.asarray(a_mat.data[:a_nnz], dtype=np.float64)
    b_dat = np.asarray(b_mat.data[:b_nnz], dtype=np.float64)
    out_data = np.empty(tot_nnz, dtype=np.float64)
    if a_nnz > 0:
        out_data[:a_nnz] = a_dat
    if b_nnz > 0:
        out_data[a_nnz:] = b_dat

    a_ip_raw = a_mat.indptr
    b_ip_raw = b_mat.indptr
    a_idx_raw = a_mat.indices
    b_idx_raw = b_mat.indices
    can_reuse_topo = (
        cache is not None
        and not a_ip_raw.flags.writeable
        and not a_idx_raw.flags.writeable
        and not b_ip_raw.flags.writeable
        and not b_idx_raw.flags.writeable
    )
    out_indptr = None
    out_indices = None
    if can_reuse_topo:
        cached = cache.get("pair_topo")
        if (
            cached is not None
            and cached[0] == (n_rows, a_cols, b_cols, a_nnz, b_nnz)
            and cached[1] is a_ip_raw
            and cached[2] is a_idx_raw
            and cached[3] is b_ip_raw
            and cached[4] is b_idx_raw
        ):
            out_indptr = cached[5]
            out_indices = cached[6]

    if out_indptr is None or out_indices is None:
        idx_dt = np.int32 if (tot_nnz <= np.iinfo(np.int32).max and n_rows <= np.iinfo(np.int32).max) else np.int64
        a_ip = a_ip_raw.astype(idx_dt, copy=False)
        b_ip = b_ip_raw.astype(idx_dt, copy=False)
        a_idx = a_idx_raw[:a_nnz].astype(idx_dt, copy=False)
        b_idx = b_idx_raw[:b_nnz].astype(idx_dt, copy=False)
        out_indices = np.empty(tot_nnz, dtype=idx_dt)
        if a_nnz > 0:
            out_indices[:a_nnz] = a_idx
        if b_nnz > 0:
            out_indices[a_nnz:] = b_idx
        out_indptr = np.empty(a_ip.size + b_ip.size - 1, dtype=idx_dt)
        out_indptr[: a_ip.size] = a_ip
        out_indptr[a_ip.size :] = b_ip[1:] + idx_dt(a_nnz)
        out_indptr.flags.writeable = False
        out_indices.flags.writeable = False
        if can_reuse_topo:
            cache["pair_topo"] = (
                (n_rows, a_cols, b_cols, a_nnz, b_nnz),
                a_ip_raw,
                a_idx_raw,
                b_ip_raw,
                b_idx_raw,
                out_indptr,
                out_indices,
            )

    return build_canonical_csc_fast(
        out_data,
        out_indices,
        out_indptr,
        (n_rows, a_cols + b_cols),
        has_sorted_indices=bool(
            getattr(a_mat, "has_sorted_indices", False) and getattr(b_mat, "has_sorted_indices", False)
        ),
        has_canonical_format=bool(
            getattr(a_mat, "has_canonical_format", False) and getattr(b_mat, "has_canonical_format", False)
        ),
    )


def fast_csc_hstack_many(mats: Sequence[Any]) -> SP_CSC_MATRIX:
    """零校验横向拼接多个同高 CSC 矩阵，避免 SciPy ``hstack`` 多次索引类型与格式校验开销。"""
    if not mats:
        raise ValueError("fast_csc_hstack_many requires at least one matrix")
    if len(mats) == 1:
        m0 = mats[0]
        return m0 if getattr(m0, "format", None) == "csc" else m0.tocsc()
    if len(mats) == 2:
        return fast_csc_hstack_pair(mats[0], mats[1])
    csc_list = [m if getattr(m, "format", None) == "csc" else m.tocsc() for m in mats]
    n_rows = int(csc_list[0].shape[0])
    tot_cols = 0
    tot_nnz = 0
    nnz_each = []
    all_sorted = True
    all_canon = True
    for m in csc_list:
        if int(m.shape[0]) != n_rows:
            raise ValueError(f"fast_csc_hstack_many row mismatch: {n_rows} vs {m.shape[0]}")
        tot_cols += int(m.shape[1])
        ni = int(m.indptr[-1])
        nnz_each.append(ni)
        tot_nnz += ni
        if not getattr(m, "has_sorted_indices", False):
            all_sorted = False
        if not getattr(m, "has_canonical_format", False):
            all_canon = False
    idx_dt = np.int32 if (tot_nnz <= np.iinfo(np.int32).max and n_rows <= np.iinfo(np.int32).max) else np.int64
    out_data = np.empty(tot_nnz, dtype=np.float64)
    out_indices = np.empty(tot_nnz, dtype=idx_dt)
    out_indptr = np.empty(tot_cols + 1, dtype=idx_dt)
    out_indptr[0] = 0
    nnz_off = 0
    col_off = 0
    for m, ni in zip(csc_list, nnz_each):
        nc = int(m.shape[1])
        if ni:
            out_data[nnz_off : nnz_off + ni] = np.asarray(m.data[:ni], dtype=np.float64)
            out_indices[nnz_off : nnz_off + ni] = m.indices[:ni].astype(idx_dt, copy=False)
        if nc:
            out_indptr[col_off + 1 : col_off + 1 + nc] = m.indptr[1 : 1 + nc].astype(idx_dt, copy=False) + idx_dt(nnz_off)
        nnz_off += ni
        col_off += nc
    return build_canonical_csc_fast(
        out_data,
        out_indices,
        out_indptr,
        (n_rows, tot_cols),
        has_sorted_indices=all_sorted,
        has_canonical_format=all_canon,
    )


def tag_aat_operand_version(A_csc: Any):
    """为新构造的只读 CSC 正规方程操作数打上全局唯一装配版本号，激活原位阻尼更新与度量缓存。"""
    if A_csc is not None:
        try:
            A_csc._aat_assembly_version = next(_AAT_ASSEMBLY_VERSION_COUNTER)
        except Exception:
            pass
    return A_csc


def make_weakref_or_none(obj: Any) -> Any:
    """返回对象的零保活弱引用（不支持弱引用的内建类型退化返回 None）。"""
    if obj is None:
        return None
    try:
        return weakref.ref(obj)
    except TypeError:
        return None


def match_weakref_or_obj(guard: Any, obj: Any) -> bool:
    """核验缓存守卫（弱引用或直接引用）是否指向当前存活对象 ``obj``，拦截 GC 后内存地址复用。"""
    if obj is None or guard is None:
        return False
    if isinstance(guard, weakref.ReferenceType):
        return guard() is obj
    return guard is obj


class ObjIdentityKey:
    """零保活防 ABA 对象身份缓存键：保持原缓存元组长度不变，对象被 GC 回收后与任何整数判等均自动返回 False。"""

    __slots__ = ("_id", "_ref")

    def __init__(self, obj: Any) -> None:
        self._id = id(obj)
        try:
            self._ref = weakref.ref(obj)
        except TypeError:
            self._ref = None

    def __int__(self) -> int:
        return self._id

    def __hash__(self) -> int:
        return hash(self._id)

    def __eq__(self, other: object) -> bool:
        ref = self._ref
        if ref is not None and ref() is None:
            return False
        if isinstance(other, ObjIdentityKey):
            o_ref = other._ref
            if o_ref is not None and o_ref() is None:
                return False
            return self._id == other._id
        if isinstance(other, int):
            return self._id == other
        return False

    def __ne__(self, other: object) -> bool:
        return not self.__eq__(other)


def obj_id_key(obj: Any) -> ObjIdentityKey:
    """构造防 ABA 地址复用的对象身份键，可直接替换缓存元组首项 ``id(obj)`` 而不改变元组长度。"""
    return ObjIdentityKey(obj)


def make_obj_cache_entry(obj: Any, *payload: Any) -> Tuple[Any, ...]:
    """构造首项为 :class:`ObjIdentityKey` 的等长缓存元组 ``(ObjIdentityKey(obj), *payload)``。"""
    return (ObjIdentityKey(obj), *payload)


def match_obj_cache_entry(entry: Any, obj: Any, min_payload: int = 1) -> bool:
    """校验缓存元组首项与当前对象是否严格为同一存活实例。"""
    if obj is None or not isinstance(entry, tuple) or len(entry) < 1 + int(min_payload):
        return False
    return bool(entry[0] == id(obj))


def warn_suppressed_exception(context: str, exc: BaseException) -> None:
    """可选启发式步骤异常降级时发出可见告警（保持原降级行为，避免真实缺陷被静默掩盖）。

    告警文本仅包含上下文与异常类型，借助 ``warnings`` 默认去重机制同一调用点只提示一次。
    """
    exc_msg = str(exc).strip().replace("\n", " ")
    if len(exc_msg) > 160:
        exc_msg = exc_msg[:157] + "..."
    detail = f"{type(exc).__name__}: {exc_msg}" if exc_msg else type(exc).__name__
    warnings.warn(
        f"{context} 发生异常已降级跳过（{detail}）",
        RuntimeWarning,
        stacklevel=2,
    )


def sparse_row_sq_sum(
    M: Any,
    col_weights: Optional[np.ndarray] = None,
) -> np.ndarray:
    """零结构拷贝计算矩阵逐行（可选列加权）平方和：``sum_j M[i, j]^2 * c_j``。

    相比 ``M.power(2).sum(axis=1)`` 或 ``M.power(2).dot(c)``，不分配稀疏索引副本，
    在超大规模雅可比/正规方程高频迭代路径显著降低内存分配与缓存抖动。
    """
    if is_sparse_matrix(M):
        n_rows, n_cols = int(M.shape[0]), int(M.shape[1])
        if n_rows <= 0:
            return np.empty(0, dtype=np.float64)
        if int(M.nnz) <= 0:
            return np.zeros(n_rows, dtype=np.float64)
        if not getattr(M, "has_canonical_format", True):
            M = M.copy()
            M.sum_duplicates()
        fmt = getattr(M, "format", None)
        cw = np.asarray(col_weights, dtype=np.float64).ravel() if col_weights is not None else None
        cw_safe = np.where(np.isfinite(cw) & (cw > 0.0), cw, 0.0) if cw is not None else None
        if fmt == "csr":
            indptr = M.indptr
            nnz_used = int(indptr[-1])
            vals = np.asarray(M.data[:nnz_used], dtype=np.float64)
            if cw_safe is not None:
                c_e = cw_safe[M.indices[:nnz_used]]
                safe_v = np.where(c_e > 0.0, vals, 0.0)
                vals = (safe_v * safe_v) * c_e
            else:
                vals = vals * vals
            non_empty = np.diff(indptr) > 0
            out = np.zeros(n_rows, dtype=np.float64)
            if np.any(non_empty):
                out[non_empty] = np.add.reduceat(vals, indptr[:-1][non_empty])
            return out
        if fmt == "csc":
            nnz_used = int(M.indptr[-1])
            vals = np.asarray(M.data[:nnz_used], dtype=np.float64)
            idx_used = M.indices[:nnz_used]
            if cw_safe is not None:
                col_ids = np.repeat(np.arange(n_cols, dtype=np.intp), np.diff(M.indptr))
                c_e = cw_safe[col_ids]
                safe_v = np.where(c_e > 0.0, vals, 0.0)
                vals = (safe_v * safe_v) * c_e
            else:
                vals = vals * vals
            return np.asarray(np.bincount(idx_used, weights=vals, minlength=n_rows), dtype=np.float64)
        coo = M.tocoo()
        vals = np.asarray(coo.data, dtype=np.float64)
        if cw_safe is not None:
            c_e = cw_safe[coo.col]
            safe_v = np.where(c_e > 0.0, vals, 0.0)
            vals = (safe_v * safe_v) * c_e
        else:
            vals = vals * vals
        return np.asarray(np.bincount(coo.row, weights=vals, minlength=n_rows), dtype=np.float64)
    arr = np.asarray(M, dtype=np.float64)
    if arr.ndim != 2:
        arr = np.atleast_2d(arr)
    if arr.shape[0] <= 0:
        return np.empty(0, dtype=np.float64)
    if col_weights is None:
        sq = arr * arr
        return np.asarray(sq.sum(axis=1), dtype=np.float64).ravel()
    cw = np.asarray(col_weights, dtype=np.float64).ravel()
    cw_safe = np.where(np.isfinite(cw) & (cw > 0.0), cw, 0.0)
    safe_arr = np.where((cw_safe > 0.0)[None, :], arr, 0.0)
    sq = safe_arr * safe_arr
    return np.asarray(sq @ cw_safe, dtype=np.float64).ravel()


def sparse_col_sq_sum(
    M: Any,
    row_weights: Optional[np.ndarray] = None,
) -> np.ndarray:
    """零结构拷贝计算矩阵逐列（可选行加权）平方和：``sum_i w_i * M[i, j]^2``（即 ``diag(M^T W M)``）。

    相比 ``M.power(2).T @ w`` 或 ``M.power(2).sum(axis=0)``，完全避免构造稀疏平方矩阵及转置结构。
    """
    if is_sparse_matrix(M):
        n_rows, n_cols = int(M.shape[0]), int(M.shape[1])
        if n_cols <= 0:
            return np.empty(0, dtype=np.float64)
        if int(M.nnz) <= 0:
            return np.zeros(n_cols, dtype=np.float64)
        if not getattr(M, "has_canonical_format", True):
            M = M.copy()
            M.sum_duplicates()
        fmt = getattr(M, "format", None)
        rw = np.asarray(row_weights, dtype=np.float64).ravel() if row_weights is not None else None
        rw_safe = np.where(np.isfinite(rw) & (rw > 0.0), rw, 0.0) if rw is not None else None
        if fmt == "csc":
            indptr = M.indptr
            nnz_used = int(indptr[-1])
            vals = np.asarray(M.data[:nnz_used], dtype=np.float64)
            if rw_safe is not None:
                w_e = rw_safe[M.indices[:nnz_used]]
                safe_v = np.where(w_e > 0.0, vals, 0.0)
                vals = (safe_v * safe_v) * w_e
            else:
                vals = vals * vals
            non_empty = np.diff(indptr) > 0
            out = np.zeros(n_cols, dtype=np.float64)
            if np.any(non_empty):
                out[non_empty] = np.add.reduceat(vals, indptr[:-1][non_empty])
            return out
        if fmt == "csr":
            nnz_used = int(M.indptr[-1])
            vals = np.asarray(M.data[:nnz_used], dtype=np.float64)
            idx_used = M.indices[:nnz_used]
            if NATIVE_CSR_COL_SQ_SUM is not None and IS_NATIVE_KERNELS_AVAILABLE():
                nat_out = NATIVE_CSR_COL_SQ_SUM(n_rows, n_cols, M.indptr, idx_used, vals, rw)
                if nat_out is not None:
                    return nat_out
            if rw_safe is not None:
                row_ids = np.repeat(np.arange(n_rows, dtype=np.intp), np.diff(M.indptr))
                w_e = rw_safe[row_ids]
                safe_v = np.where(w_e > 0.0, vals, 0.0)
                vals = (safe_v * safe_v) * w_e
                return np.asarray(np.bincount(idx_used, weights=vals, minlength=n_cols), dtype=np.float64)
            vals = vals * vals
            return np.asarray(np.bincount(idx_used, weights=vals, minlength=n_cols), dtype=np.float64)
        coo = M.tocoo()
        vals = np.asarray(coo.data, dtype=np.float64)
        if rw_safe is not None:
            w_e = rw_safe[coo.row]
            safe_v = np.where(w_e > 0.0, vals, 0.0)
            vals = (safe_v * safe_v) * w_e
        else:
            vals = vals * vals
        return np.asarray(np.bincount(coo.col, weights=vals, minlength=n_cols), dtype=np.float64)
    arr = np.asarray(M, dtype=np.float64)
    if arr.ndim != 2:
        arr = np.atleast_2d(arr)
    if arr.shape[1] <= 0:
        return np.empty(0, dtype=np.float64)
    if row_weights is None:
        sq = arr * arr
        return np.asarray(sq.sum(axis=0), dtype=np.float64).ravel()
    rw = np.asarray(row_weights, dtype=np.float64).ravel()
    rw_safe = np.where(np.isfinite(rw) & (rw > 0.0), rw, 0.0)
    safe_arr = np.where(rw_safe[:, None] > 0.0, arr, 0.0)
    return np.asarray((safe_arr * safe_arr).T @ rw_safe, dtype=np.float64).ravel()


@dataclass(frozen=True)
class SEScaleProfile:
    """状态估计按规模与稀疏度自适应调节的内部调度参数包。

    依据状态维数 ``n_state``、量测行数 ``n_meas``、雅可比非零元数 ``nnz_h``（平均每状态非零元
    ``avg_nnz = nnz_h / max(1, n_state)``）及是否多轮重复分解 ``multi_solve``，自动推导全套
    数值分解、杠杆计算、低秩 Woodbury 与坏数据批删参数，兼顾 20 节点至 100,000+ 节点及
    极稀疏直流网 / 稠密交流与混联电网。
    """

    n_state: int
    n_meas: int
    avg_nnz_per_state: float
    use_aat_normal_solver: bool
    aat_ordering_method: str
    leverage_eye_max_state: int
    sparse_leverage_max_state: int
    exact_leverage_chunk_size: int
    exact_leverage_use_sparse_rhs: bool
    selinv_supernodal_rebuild_min_state: int
    woodbury_max_rank: int
    woodbury_self_cert_min_state: int
    batch_max_base: int
    fast_init_screen_enabled: bool
    direct_strong_peaks_enabled: bool
    coarse_early_stop_enabled: bool
    screen_primary_cap: int
    screen_verify_cap: int
    screen_verify_cap_rich: int
    screen_selinv_switch_k: int
    frozen_max_steps: int
    local_warm_frozen_max_dx: float
    local_warm_frozen_max_rms: float
    local_warm_frozen_max_steps: int
    woodbury_max_steps: int
    # 统一冻结雅可比加速与 BDR 中间轮性能调度字段（仅影响加速预算，不改变数学定义与终轮精度）
    frozen_newton_max_dx: float = 2.0e-2
    frozen_newton_dc_max_dx: float = 5.0e-3
    frozen_newton_dc_mid_dx: float = 1.0e-2
    frozen_newton_max_disp: float = 0.10
    frozen_newton_dc_max_disp: float = 0.08
    frozen_newton_max_steps: int = 3
    bdr_coarse_screen_enabled: bool = False
    bdr_skip_mid_alm: bool = False
    bdr_init_iter_cap: Optional[int] = None
    bdr_fluid_init_iter_cap: Optional[int] = None
    bdr_mid_batch_iter_cap: Optional[int] = None
    bdr_mid_burst_iter_cap: Optional[int] = None
    bdr_mid_single_iter_cap: Optional[int] = None
    bdr_rescue_iter_cap: Optional[int] = None
    bdr_reanchor_iter_cap: Optional[int] = None
    bdr_sub_batch_limit: int = 3
    bdr_fluid_round_guard: int = 0

    @staticmethod
    def resolve_iter_cap(cap: Optional[int], max_iter: int) -> Optional[int]:
        """将调度迭代上限裁剪至不超过用户配置 ``max_iter``，无截断需求时返回 ``None``。"""
        if cap is None:
            return None
        c = int(cap)
        m = int(max_iter)
        return min(m, c) if (0 < c < m) else None

    @classmethod
    def for_problem(
        cls,
        n_state: int,
        n_meas: int = 0,
        nnz_h: int = 0,
        *,
        multi_solve: bool = False,
    ) -> "SEScaleProfile":
        """根据问题规模、雅可比稀疏度与求解模式推导自适应策略参数。"""
        ns = max(0, int(n_state))
        nm = max(0, int(n_meas))
        nnz = max(0, int(nnz_h))
        avg_nnz = (float(nnz) / float(ns)) if (ns > 0 and nnz > 0) else 0.0
        is_ultra_sparse = (avg_nnz > 0.0) and (avg_nnz < 8.0)

        # 大网稠密耦合系统在多轮分解或超大规模时选用嵌套剖分 nesdis，大幅降低 L 填充；
        # 小中规模与稀疏直流网（如 DC 20k 满测 avg_nnz ≈ 9.4 < 10.5）保持默认 AMD，避免多余的符号分析耗时。
        if (multi_solve and ns >= 10000 and avg_nnz >= 10.5) or (ns >= 30000 and avg_nnz >= 10.5):
            ordering = "nesdis"
        else:
            ordering = "default"

        # L3 Cache 字节预算（约 24 MB）自适应决定 solve_L 稠密分块列数，钳位在 [16, 256]
        if ns > 0:
            chunk = max(16, min(256, int((24 * 1024 * 1024) // (8 * ns))))
        else:
            chunk = 64

        # 稀疏图上 fac(I) 与超节点选元求逆的交叉点更高
        lev_eye_max = 768 if is_ultra_sparse else 512

        # 跨轮持久锚点低秩 Woodbury 最大秩随 sqrt(n) 平滑缩放：小网不做重型高秩更新，大网拉长免分解窗口
        wb_max_rank = min(48, max(4, int(round(math.sqrt(max(1, ns)) / 4.0))))

        # 高置信度独立批删单轮上限与初筛局部峰值/回代上限按状态数自适应缩放（覆盖 10 ~ 100k+ 节点）
        batch_max = max(16, min(8192, ns // 16)) if ns >= 384 else max(16, ns // 8)
        primary_cap = min(16384, max(256, ns // 10))
        # 单轮精确回代上限与全网选元求逆切换点解耦：
        # - 大网回代上限 384 可单轮清空中等盲区中段 200~384 条候选，避免触发冗余的提前全网选元求逆；
        # - 仅当无足够免回代强峰且未截断待回代局部峰值 >= 512（与全网选元求逆实测交叉点齐平）时自动切全网选元求逆；
        # - 当免回代强峰已足够丰富时，大网/超大网将附加回代压缩至 1 个缓存分块（16~32 条）。
        verify_cap = 384 if ns > 5000 else min(192, max(128, ns // 1024))
        selinv_switch_k = 512
        if ns > 60000:
            verify_cap_rich = 16
        elif ns > 5000:
            verify_cap_rich = 32
        else:
            verify_cap_rich = 128

        # 统一纯性能调度预算（仅服务于分解复用与 BDR 中间轮提速，终轮均全量无截断精确收敛）
        is_large = ns >= 5000
        is_xlarge = ns >= 10000
        # 迭代预算随 log10(n_state) 平滑收敛，避免跨文件维护十余套离散魔数
        if ns < 200:
            bdr_init_cap = 32 if ns >= 24 else None
            bdr_fluid_init_cap = 28 if ns >= 16 else None
            bdr_mid_batch_cap = 24 if ns >= 16 else None
            bdr_mid_burst_cap = 24 if ns >= 16 else None
            bdr_mid_single_cap = None
            bdr_rescue_cap = 36 if ns >= 16 else None
            bdr_reanchor_cap = 28 if ns >= 16 else None
        elif ns < 5000:
            bdr_init_cap = 32
            bdr_fluid_init_cap = 28
            bdr_mid_batch_cap = 22
            bdr_mid_burst_cap = 24
            bdr_mid_single_cap = 28
            bdr_rescue_cap = 36
            bdr_reanchor_cap = 24
        else:
            bdr_init_cap = 28
            bdr_fluid_init_cap = 22
            bdr_mid_batch_cap = 24
            bdr_mid_burst_cap = 22
            bdr_mid_single_cap = 24
            bdr_rescue_cap = 32
            bdr_reanchor_cap = 20
        bdr_fluid_guard = 32 if ns >= 30000 else (40 if is_large else 0)

        return cls(
            n_state=ns,
            n_meas=nm,
            avg_nnz_per_state=avg_nnz,
            use_aat_normal_solver=(ns >= 16),
            aat_ordering_method=ordering,
            leverage_eye_max_state=lev_eye_max,
            sparse_leverage_max_state=500_000,
            exact_leverage_chunk_size=chunk,
            exact_leverage_use_sparse_rhs=(ns <= 20000 and avg_nnz > 0.0 and avg_nnz < 10.0),
            selinv_supernodal_rebuild_min_state=2000,
            woodbury_max_rank=wb_max_rank,
            woodbury_self_cert_min_state=16,
            batch_max_base=batch_max,
            fast_init_screen_enabled=(ns > 512),
            direct_strong_peaks_enabled=(ns > 5000),
            coarse_early_stop_enabled=(ns > 5000),
            screen_primary_cap=primary_cap,
            screen_verify_cap=verify_cap,
            screen_verify_cap_rich=verify_cap_rich,
            screen_selinv_switch_k=selinv_switch_k,
            frozen_max_steps=5,
            local_warm_frozen_max_dx=0.60,
            local_warm_frozen_max_rms=2e-2,
            local_warm_frozen_max_steps=4,
            woodbury_max_steps=6,
            frozen_newton_max_dx=(5.0e-2 if is_large else 2.0e-2),
            frozen_newton_dc_max_dx=(5.0e-2 if is_large else 5.0e-3),
            frozen_newton_dc_mid_dx=(5.0e-2 if is_large else 1.0e-2),
            frozen_newton_max_disp=(0.15 if is_large else 0.10),
            frozen_newton_dc_max_disp=(0.15 if is_large else 0.08),
            frozen_newton_max_steps=(4 if is_large else 3),
            bdr_coarse_screen_enabled=(ns >= 2000),
            bdr_skip_mid_alm=is_large,
            bdr_init_iter_cap=bdr_init_cap,
            bdr_fluid_init_iter_cap=bdr_fluid_init_cap,
            bdr_mid_batch_iter_cap=bdr_mid_batch_cap,
            bdr_mid_burst_iter_cap=bdr_mid_burst_cap,
            bdr_mid_single_iter_cap=bdr_mid_single_cap,
            bdr_rescue_iter_cap=bdr_rescue_cap,
            bdr_reanchor_iter_cap=bdr_reanchor_cap,
            bdr_sub_batch_limit=(2 if is_xlarge else 3),
            bdr_fluid_round_guard=bdr_fluid_guard,
        )


def select_tight_equality_rows(
    eq_mask: np.ndarray,
    weight_vec: np.ndarray,
    *,
    min_hard_weight: float = 1.0e2,
    soft_gap_ratio: float = 1.0e3,
) -> np.ndarray:
    """全尺度一致的硬守恒流形行筛选器（按权重自身物理量级分层，不依赖 ``n_state`` 规模切分）。

    当平衡/守恒行集合中同时混排硬守恒约束（``w >= min_hard_weight``，如 AC 1e4 / DC 1e5~1e8 / VSC 损耗平衡）
    与极弱软平衡伪量测（``w < min_hard_weight`` 且与硬约束存在 ``soft_gap_ratio`` 以上断层）时，
    仅剥离极弱软平衡行，严禁误切任意硬守恒约束行；若集合内全为硬约束或全为同量级约束则完整保留。
    """
    mask = np.asarray(eq_mask, dtype=bool).ravel()
    w = np.asarray(weight_vec, dtype=np.float64).ravel()
    if mask.size == 0 or mask.size != w.size:
        return np.empty(0, dtype=np.int64)
    eq_rows = np.flatnonzero(mask & np.isfinite(w) & (w > 0.0))
    if eq_rows.size <= 1:
        return eq_rows.astype(np.int64, copy=False)
    w_eq = w[eq_rows]
    w_max = float(np.max(w_eq))
    w_min = float(np.min(w_eq))
    hard_thr = float(min_hard_weight)
    if (
        w_max >= hard_thr
        and w_min < hard_thr
        and w_max >= float(soft_gap_ratio) * max(w_min, 1.0e-12)
    ):
        tight_rows = eq_rows[w_eq >= hard_thr]
        if tight_rows.size > 0:
            return tight_rows.astype(np.int64, copy=False)
    return eq_rows.astype(np.int64, copy=False)


def adaptive_hard_equality_weight(
    weight_vec: np.ndarray,
    cons_mask: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
    *,
    min_floor: float = 10.0,
    meas_ratio: float = 5.0,
) -> float:
    """尺度无关的硬守恒约束权重门槛计算器（兼容旧单位权体系与标准统计权重 ``w_k = 1/sigma_k^2``）。

    物理含义：硬零注入/换流器损耗等式约束的权重不仅应不低于 ``min_floor``，还必须显著高于常规非守恒
    实测权重的典型中位数（默认 ``meas_ratio * median(w_meas)``）。在旧单位权体系（``w_meas ~ 1``）下
    自动退化为 ``min_floor``；在标准统计权重体系（``w_meas ~ 1e3..1e5``）下自动抬升门槛，严禁将权重
    低于常规实测的带噪负荷软平衡行（如 ``w=500``）误当硬零注入等式投影归零。
    """
    w = np.asarray(weight_vec, dtype=np.float64).ravel()
    cm = np.asarray(cons_mask, dtype=bool).ravel()
    floor_v = max(float(min_floor), 0.0)
    if w.size == 0 or cm.size != w.size:
        return floor_v
    non_cons = (~cm) & np.isfinite(w) & (w > 0.0)
    if valid_mask is not None:
        vm = np.asarray(valid_mask, dtype=bool).ravel()
        if vm.size == w.size:
            non_cons = non_cons & vm
    if not np.any(non_cons):
        return floor_v
    w_med = float(np.median(w[non_cons]))
    if not np.isfinite(w_med) or w_med <= 0.0:
        return floor_v
    return max(floor_v, float(meas_ratio) * w_med)


def scaled_chi2_anomaly_threshold(
    weight_vec: np.ndarray,
    non_cons_mask: Optional[np.ndarray] = None,
    *,
    base_threshold: float = 0.05,
    stat_threshold: float = 4.0,
    stat_weight_cutoff: float = 50.0,
) -> float:
    """按量测权重标度自适应的归一化目标函数 ``2J/dof`` 异常判据门槛。

    在旧单位权体系（实测中位权重 ``<= 50``）下正常残差满足 ``2J/dof << 0.05``，保持 ``base_threshold``；
    在标准统计权重 ``w_k = 1/sigma_k^2`` 体系（实测中位权重 ``> 50``）下正常 ``2J/dof = chi2/dof`` 期望
    恒为 ``1.0``，自动切换为 ``stat_threshold``（默认 ``4.0``），避免正常高斯噪声下 100% 误触发二次重算。
    """
    w = np.asarray(weight_vec, dtype=np.float64).ravel()
    if w.size == 0:
        return float(base_threshold)
    sel = np.isfinite(w) & (w > 0.0)
    if non_cons_mask is not None:
        nm = np.asarray(non_cons_mask, dtype=bool).ravel()
        if nm.size == w.size:
            sel = sel & nm
    if not np.any(sel):
        return float(base_threshold)
    # 过滤极高权零注入/硬约束尾部（取下半 80% 内的中位数），稳健反映真实量测权重标度
    w_sel = w[sel]
    w_med = float(np.median(w_sel))
    if np.isfinite(w_med) and w_med > float(stat_weight_cutoff):
        return float(stat_threshold)
    return float(base_threshold)


def build_measurement_device_ids(measurement_table) -> Optional[np.ndarray]:
    """为量测表每行构造唯一整型物理设备 ID（用于 BDR 批删同物理设备/同零阻抗开关单轮互斥）。"""
    if measurement_table is None:
        return None
    dt_raw = getattr(measurement_table, "device_type_code", None)
    if dt_raw is None:
        return None
    dt = np.asarray(dt_raw, dtype=np.int64).ravel()
    n = int(dt.size)
    if n == 0:
        return None
    dev_ids = np.full(n, -1, dtype=np.int64)
    pos_raw = getattr(measurement_table, "device_pos", None)
    if pos_raw is not None:
        pos = np.asarray(pos_raw, dtype=np.int64).ravel()
        if pos.size == n:
            ok_pos = pos >= 0
            if np.any(ok_pos):
                dev_ids[ok_pos] = ((dt[ok_pos] & 0x7FFFFFFF) << 32) | (pos[ok_pos] & 0x7FFFFFFF)
    nid_raw = getattr(measurement_table, "device_name_id", None)
    if nid_raw is not None:
        nid = np.asarray(nid_raw, dtype=np.int64).ravel()
        if nid.size == n:
            need_nid = (dev_ids < 0) & (nid >= 0)
            if np.any(need_nid):
                dev_ids[need_nid] = (
                    ((dt[need_nid] & 0x7FFFFFFF) << 32)
                    | np.int64(1 << 31)
                    | (nid[need_nid] & 0x7FFFFFFF)
                )
    return dev_ids if bool(np.any(dev_ids >= 0)) else None

def targeted_redundancy_count(state_count: int, ratio: float) -> int:
    """Return the configured pseudo-measurement redundancy target as a row count."""
    return max(0, int(math.ceil(max(0.0, float(ratio)) * max(0, int(state_count)))))


def observability_weak_direction(
    H,
    state_count: int,
    weak_states: Sequence[Tuple[int, float]] = (),
    dense_svd_limit: int = 256,
) -> np.ndarray:
    """Return a normalized state-space direction that is currently weakest."""
    state_count = int(state_count)
    if state_count <= 0:
        return np.array([], dtype=np.float64)

    direction = np.zeros(state_count, dtype=np.float64)
    if weak_states:
        valid_positions: List[int] = []
        zero_score_positions: List[int] = []
        for state_idx, score in weak_states:
            try:
                pos = int(state_idx)
            except (TypeError, ValueError):
                continue
            if 0 <= pos < state_count:
                valid_positions.append(pos)
                sc_abs = abs(float(score))
                if sc_abs <= 0.0:
                    zero_score_positions.append(pos)
                else:
                    direction[pos] = max(sc_abs, direction[pos])
        # 兼容外部直接以 (col, 0.0) 标记精确零列的调用方：若存在显式零列，赋予最高权重 1.0，杜绝被非零邻项淹没
        if zero_score_positions:
            max_nz = float(np.max(direction)) if direction.size else 0.0
            z_w = max(1.0, max_nz * 2.0) if max_nz > 0.0 else 1.0
            direction[np.asarray(zero_score_positions, dtype=np.intp)] = z_w
        norm = float(np.linalg.norm(direction))
        if norm > 0.0:
            return direction / norm
        # 若弱状态列表全为零覆盖状态（score == 0.0），直接指向这些状态以避免退化到稠密 SVD
        if valid_positions:
            direction[np.asarray(valid_positions, dtype=np.intp)] = 1.0
            return direction / float(np.linalg.norm(direction))

    if H is None or H.shape[0] == 0:
        direction[0] = 1.0
        return direction

    try:
        if state_count <= dense_svd_limit:
            H_arr = H.toarray() if is_sparse_matrix(H) else np.asarray(H, dtype=np.float64)
            if H_arr.size:
                # 欠定系统 (m < n) 必须 full_matrices=True，否则 vh 仅含行空间而丢失右零空间基向量
                need_full_vh = bool(H_arr.ndim == 2 and H_arr.shape[0] < H_arr.shape[1])
                _u, _s, vh = np.linalg.svd(H_arr, full_matrices=need_full_vh)
                if vh.size:
                    direction = np.asarray(vh[-1, :], dtype=np.float64)
                    norm = float(np.linalg.norm(direction))
                    if norm > 0.0:
                        return direction / norm
        gram = H.T @ H
        if is_sparse_matrix(gram):
            values, vectors = SP_EIGSH(gram.tocsc(), k=1, which="SM", tol=1e-6, maxiter=500)
            if values.size and vectors.size:
                direction = np.asarray(vectors[:, 0], dtype=np.float64)
                norm = float(np.linalg.norm(direction))
                if norm > 0.0:
                    return direction / norm
        else:
            values, vectors = np.linalg.eigh(np.asarray(gram, dtype=np.float64))
            if values.size and vectors.size:
                direction = np.asarray(vectors[:, int(np.argmin(values))], dtype=np.float64)
                norm = float(np.linalg.norm(direction))
                if norm > 0.0:
                    return direction / norm
    except Exception:
        pass

    gram = H.T @ H
    diag = np.asarray(gram.diagonal() if is_sparse_matrix(gram) else np.diag(gram), dtype=np.float64)
    if diag.size:
        direction[int(np.argmin(diag))] = 1.0
    else:
        direction[0] = 1.0
    return direction


def _as_array_dtype(values, dtype):
    if isinstance(values, np.ndarray) and values.dtype == dtype:
        return values
    return np.asarray(values, dtype=dtype)


class SparseJacobianBuilder:
    """Collect Jacobian entries as COO triplets while preserving ndarray-style writes.

    The state estimators already express every analytical derivative as sparse
    row/column writes. This adapter lets those writes create sparse triplets
    directly instead of first allocating a mostly-zero dense measurement matrix.
    """
    # R101: 不可变默认类属性（替代高频 getattr(self, ...) 反射开销，兼容 __new__ 半初始化实例）
    _cached_pattern_shape = None
    _last_direct_claim_cursors = None
    _data_only_c_scatter_fn = None

    def __init__(self, shape: Tuple[int, int]):
        self.shape = tuple(int(item) for item in shape)
        self.size = self.shape[0] * self.shape[1]
        self._cached_pattern_linear: Optional[np.ndarray] = None
        self._cached_pattern_indptr: Optional[np.ndarray] = None
        self._cached_pattern_indices: Optional[np.ndarray] = None
        self._cached_slot_positions: Optional[np.ndarray] = None
        self._cached_scalar_linear: Optional[np.ndarray] = None
        self._cached_unique_slot_mask: Optional[np.ndarray] = None
        self._cached_duplicate_slot_mask: Optional[np.ndarray] = None
        self._cached_unique_slots: Optional[np.ndarray] = None
        self._cached_unique_data_positions: Optional[np.ndarray] = None
        self._cached_duplicate_slots: Optional[np.ndarray] = None
        self._cached_duplicate_data_positions: Optional[np.ndarray] = None
        self._cached_chunk_slices: Optional[List[Tuple[int, int]]] = None
        self._cached_chunk_slot_plans: Optional[List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = None
        self._cached_direct_chunk_slots: Optional[List[Optional[np.ndarray]]] = None
        self._cached_direct_chunk_slices: Optional[List[Optional[Tuple[int, int]]]] = None
        self._cached_expanded_direct_slots: Dict[int, np.ndarray] = {}
        self._cached_duplicate_dest_slots: Optional[np.ndarray] = None
        self._cached_slots_cover_pattern = False
        self._cached_has_unique_slots = False
        self._cached_has_duplicate_slots = False
        self._cached_csr_data: Optional[np.ndarray] = None
        self._cached_csr_matrix = None
        self._data_buffer: Optional[np.ndarray] = None
        self._assume_fixed_pattern = False
        self._data_only_refresh_enabled = False
        self._data_only_refresh_active = False
        self._data_only_direct_active = False
        self._data_only_direct_initialized = False
        self._data_only_target_buf: Optional[np.ndarray] = None
        self._data_only_chunk_cursor = 0
        self._recorded_add_many_specs: List[Tuple[object, object, int, Optional[np.ndarray]]] = []
        self._cached_add_many_specs: Optional[List[Tuple[object, object, int, Optional[np.ndarray]]]] = None
        self._add_many_call_cursor = 0
        self._add_many_fast_path_ok = False
        self.reset()

    def _set_cached_slot_positions(self, slot: np.ndarray) -> None:
        self._cached_pattern_shape = tuple(self.shape)
        self._cached_slot_positions = slot
        self._cached_chunk_slices = self._current_chunk_slices()
        expected_scalar_count = (
            int(self._cached_chunk_slices[0][0])
            if self._cached_chunk_slices
            else int(slot.size)
        )
        if expected_scalar_count > 0 and len(self.rows) == expected_scalar_count:
            n_cols_sc = int(self.shape[1])
            self._cached_scalar_linear = (
                np.asarray(self.rows, dtype=np.int64) * np.int64(n_cols_sc)
                + np.asarray(self.cols, dtype=np.int64)
            )
        else:
            self._cached_scalar_linear = np.empty(0, dtype=np.int64)
        self._cached_add_many_specs = list(self._recorded_add_many_specs) if self._recorded_add_many_specs else None
        self._cached_chunk_slot_plans = []
        self._cached_direct_chunk_slots = []
        self._cached_expanded_direct_slots = {}
        if slot.size == 0:
            self._cached_unique_slot_mask = np.array([], dtype=bool)
            self._cached_duplicate_slot_mask = np.array([], dtype=bool)
            self._cached_unique_slots = np.array([], dtype=np.int64)
            self._cached_unique_data_positions = np.array([], dtype=np.int64)
            self._cached_duplicate_slots = np.array([], dtype=np.int64)
            self._cached_duplicate_data_positions = np.array([], dtype=np.int64)
            self._cached_duplicate_dest_slots = np.array([], dtype=np.int64)
            self._cached_slots_cover_pattern = self._cached_pattern_linear is not None and self._cached_pattern_linear.size == 0
            self._cached_has_unique_slots = False
            self._cached_has_duplicate_slots = False
            return
        counts = np.bincount(slot, minlength=int(slot.max()) + 1)
        self._cached_unique_slot_mask = counts[slot] == 1
        self._cached_duplicate_slot_mask = ~self._cached_unique_slot_mask
        self._cached_has_unique_slots = bool(np.any(self._cached_unique_slot_mask))
        self._cached_has_duplicate_slots = bool(np.any(self._cached_duplicate_slot_mask))
        if self._cached_has_unique_slots:
            self._cached_unique_data_positions = np.nonzero(self._cached_unique_slot_mask)[0].astype(np.int64, copy=False)
            self._cached_unique_slots = slot[self._cached_unique_data_positions]
        else:
            self._cached_unique_data_positions = np.array([], dtype=np.int64)
            self._cached_unique_slots = np.array([], dtype=np.int64)
        if self._cached_has_duplicate_slots:
            self._cached_duplicate_data_positions = np.nonzero(self._cached_duplicate_slot_mask)[0].astype(
                np.int64,
                copy=False,
            )
            self._cached_duplicate_slots = slot[self._cached_duplicate_data_positions]
            self._cached_duplicate_dest_slots = np.flatnonzero(counts > 1).astype(np.int64, copy=False)
        else:
            self._cached_duplicate_data_positions = np.array([], dtype=np.int64)
            self._cached_duplicate_slots = np.array([], dtype=np.int64)
            self._cached_duplicate_dest_slots = np.array([], dtype=np.int64)
        self._cached_slots_cover_pattern = (
            self._cached_pattern_linear is not None
            and np.count_nonzero(counts) == int(self._cached_pattern_linear.size)
        )
        self._cached_direct_chunk_slots = []
        self._cached_direct_chunk_slices = []
        for start, end in self._cached_chunk_slices:
            if start == end:
                empty = np.array([], dtype=np.int64)
                self._cached_chunk_slot_plans.append((empty, empty, empty, empty))
                self._cached_direct_chunk_slots.append(empty)
                self._cached_direct_chunk_slices.append((0, 0))
                continue
            chunk_unique_mask = self._cached_unique_slot_mask[start:end]
            unique_pos = np.nonzero(chunk_unique_mask)[0].astype(np.int64, copy=False)
            duplicate_pos = np.nonzero(~chunk_unique_mask)[0].astype(np.int64, copy=False)
            chunk_slots = slot[start:end]
            unique_slots = chunk_slots[unique_pos].astype(np.int64, copy=False)
            duplicate_slots = chunk_slots[duplicate_pos].astype(np.int64, copy=False)
            self._cached_chunk_slot_plans.append((unique_pos, unique_slots, duplicate_pos, duplicate_slots))
            if duplicate_pos.size == 0 and unique_pos.size == chunk_slots.size:
                cs_i64 = chunk_slots.astype(np.int64, copy=False)
                self._cached_direct_chunk_slots.append(cs_i64)
                # 检测槽位是否严格连续递增（s0, s0+1, ..., s0+k-1），命中时可直接切片赋值免花式索引
                s0 = int(cs_i64[0])
                k_sz = int(cs_i64.size)
                if k_sz == 1 or (int(cs_i64[-1]) == s0 + k_sz - 1 and bool(np.all(np.diff(cs_i64) == 1))):
                    self._cached_direct_chunk_slices.append((s0, s0 + k_sz))
                else:
                    self._cached_direct_chunk_slices.append(None)
            else:
                self._cached_direct_chunk_slots.append(None)
                self._cached_direct_chunk_slices.append(None)

    def _current_chunk_slices(self) -> List[Tuple[int, int]]:
        slices: List[Tuple[int, int]] = []
        cursor = len(self.data)
        for chunk in self._data_chunks:
            size = int(chunk.size)
            slices.append((cursor, cursor + size))
            cursor += size
        return slices

    def reset(self) -> None:
        self.rows = []
        self.cols = []
        self.data = []
        self._row_chunks = []
        self._col_chunks = []
        self._data_chunks = []
        self._data_only_chunk_cursor = 0
        self._recorded_add_many_specs = []
        self._add_many_call_cursor = 0
        # 维度变更校验：若调用方直接修改了 self.shape 导致与已缓存 CSR indptr 维度失配，强制清空旧模式缓存
        cached_shape = self._cached_pattern_shape
        if self._cached_pattern_indptr is not None and (
            int(self._cached_pattern_indptr.size) != int(self.shape[0]) + 1
            or (cached_shape is not None and tuple(cached_shape) != tuple(self.shape))
        ):
            self._cached_pattern_indptr = None
            self._cached_pattern_indices = None
            self._cached_pattern_linear = None
            self._cached_slot_positions = None
            self._cached_scalar_linear = None
            self._cached_chunk_slices = None
            self._cached_chunk_slot_plans = None
            self._cached_direct_chunk_slots = None
            self._cached_direct_chunk_slices = None
            self._cached_expanded_direct_slots = {}
            self._cached_csr_data = None
            self._cached_csr_matrix = None
            self._cached_add_many_specs = None
            self._cached_pattern_shape = None
        self._data_only_refresh_active = bool(
            self._data_only_refresh_enabled
            and self._assume_fixed_pattern
            and self._cached_pattern_indptr is not None
            and self._cached_pattern_indices is not None
            and self._cached_chunk_slices is not None
        )
        self._add_many_fast_path_ok = bool(
            self._data_only_refresh_active and self._cached_add_many_specs is not None
        )
        first_chunk_starts_after_scalars = (
            self._cached_chunk_slices is not None
            and len(self._cached_chunk_slices) > 0
            and int(self._cached_chunk_slices[0][0]) == 0
        )
        self._data_only_direct_active = bool(self._data_only_refresh_active and first_chunk_starts_after_scalars)
        self._data_only_direct_initialized = False
        self._data_only_target_buf = None
        self._data_only_c_scatter_fn = None

    def _initialize_data_only_direct_buffer(self) -> Optional[np.ndarray]:
        if not self._data_only_direct_active:
            return None
        pattern = self._cached_pattern_linear
        if pattern is None:
            return None
        if self._cached_csr_data is None or self._cached_csr_data.size != pattern.size:
            self._cached_csr_data = np.zeros(pattern.size, dtype=np.float64)
            self._cached_csr_matrix = None
        values = self._cached_csr_data
        if not self._data_only_direct_initialized:
            if not self._cached_slots_cover_pattern:
                values.fill(0.0)
            else:
                duplicate_dest_slots = self._cached_duplicate_dest_slots
                if duplicate_dest_slots is not None and duplicate_dest_slots.size:
                    values[duplicate_dest_slots] = 0.0
            self._data_only_direct_initialized = True
        self._data_only_target_buf = values
        self._data_only_c_scatter_fn = (
            NATIVE_GET_SCATTER_CHUNK_FN()
            if (
                NATIVE_GET_SCATTER_CHUNK_FN is not None
                and values.dtype == np.float64
                and values.dtype.isnative
                and values.flags.c_contiguous
                and values.flags.writeable
                and values.ndim == 1
            )
            else None
        )
        return values

    def _append_data_only_chunk(self, values: np.ndarray) -> bool:
        if not self._data_only_refresh_active:
            return False
        chunk_slices = self._cached_chunk_slices
        cur = self._data_only_chunk_cursor
        if chunk_slices is None or cur >= len(chunk_slices):
            raise RuntimeError("SparseJacobianBuilder fixed CSR data refresh received too many chunks")
        start, end = chunk_slices[cur]
        expected = end - start
        if values.size != expected:
            raise RuntimeError(
                "SparseJacobianBuilder fixed CSR data refresh pattern changed: "
                f"expected chunk size {expected}, got {int(values.size)}"
            )
        if values.dtype != np.float64:
            values = np.asarray(values, dtype=np.float64)
        target = self._data_only_target_buf
        if target is None and self._data_only_direct_active:
            target = self._initialize_data_only_direct_buffer()
        if target is not None:
            if expected:
                direct_slices = self._cached_direct_chunk_slices
                d_slice = direct_slices[cur] if (direct_slices is not None and cur < len(direct_slices)) else None
                if d_slice is not None:
                    target[d_slice[0] : d_slice[1]] = values
                else:
                    c_fn = self._data_only_c_scatter_fn
                    val_fast = (
                        c_fn is not None
                        and values.dtype == np.float64
                        and values.flags.c_contiguous
                        and values.ndim == 1
                    )
                    direct_slots_all = self._cached_direct_chunk_slots
                    direct_slots = (
                        direct_slots_all[cur]
                        if direct_slots_all is not None and cur < len(direct_slots_all)
                        else None
                    )
                    if direct_slots is not None:
                        did_scatter = False
                        if val_fast and direct_slots.flags.c_contiguous:
                            try:
                                did_scatter = bool(c_fn(target, values, None, direct_slots, None, None))
                            except Exception:
                                did_scatter = False
                        if not did_scatter and not (
                            NATIVE_SCATTER_CHUNK_TO_CSR_DATA is not None
                            and IS_NATIVE_KERNELS_AVAILABLE()
                            and NATIVE_SCATTER_CHUNK_TO_CSR_DATA(target, values, None, direct_slots, None, None)
                        ):
                            target[direct_slots] = values
                    else:
                        chunk_plans = self._cached_chunk_slot_plans
                        chunk_plan = (
                            chunk_plans[cur]
                            if chunk_plans is not None and cur < len(chunk_plans)
                            else None
                        )
                        if chunk_plan is not None:
                            unique_pos, unique_slots, duplicate_pos, duplicate_slots = chunk_plan
                            u_ok = unique_pos.size > 0
                            d_ok = duplicate_pos.size > 0
                            up_arg = unique_pos if u_ok else None
                            us_arg = unique_slots if u_ok else None
                            dp_arg = duplicate_pos if d_ok else None
                            ds_arg = duplicate_slots if d_ok else None
                            did_scatter = False
                            if val_fast:
                                try:
                                    did_scatter = bool(c_fn(target, values, up_arg, us_arg, dp_arg, ds_arg))
                                except Exception:
                                    did_scatter = False
                            if not did_scatter and not (
                                NATIVE_SCATTER_CHUNK_TO_CSR_DATA is not None
                                and IS_NATIVE_KERNELS_AVAILABLE()
                                and NATIVE_SCATTER_CHUNK_TO_CSR_DATA(
                                    target,
                                    values,
                                    up_arg,
                                    us_arg,
                                    dp_arg,
                                    ds_arg,
                                )
                            ):
                                if u_ok:
                                    target[unique_slots] = values[unique_pos]
                                if d_ok:
                                    np.add.at(target, duplicate_slots, values[duplicate_pos])
                        else:
                            slot = self._cached_slot_positions[start:end]
                            np.add.at(target, slot, values)
        else:
            self._data_chunks.append(values)
        self._data_only_chunk_cursor = cur + 1
        return True

    def _try_append_fixed_data_chunk(self, values) -> bool:
        """Fast path for fixed CSR refresh when the current block shape is unchanged."""
        if not self._data_only_refresh_active:
            return False
        chunk_slices = self._cached_chunk_slices
        if chunk_slices is None or self._data_only_chunk_cursor >= len(chunk_slices):
            return False
        start, end = chunk_slices[self._data_only_chunk_cursor]
        expected = int(end) - int(start)
        value_size = int(values.size) if isinstance(values, np.ndarray) else int(np.asarray(values).size)
        if value_size != expected:
            return False
        ok = self._append_data_only_chunk(values)
        if ok and self._add_many_fast_path_ok:
            specs = self._cached_add_many_specs
            cur = self._add_many_call_cursor
            if specs is not None and cur < len(specs):
                # 同步推进 _add_many_call_cursor，防止外部直接走固定块快路径后导致后续 add_many 游标错位
                spec_cur = specs[cur]
                kind_cur = spec_cur[3] if len(spec_cur) >= 5 else spec_cur[2]
                if kind_cur != 0:
                    self._add_many_call_cursor = cur + 1
                else:
                    self._add_many_fast_path_ok = False
        return ok

    def _assert_chunk_coords_match(self, rows: np.ndarray, cols: np.ndarray) -> None:
        """固定稀疏模式刷新期间校验当前块坐标与录制槽位逐位一致，防止静默错写旧槽位。"""
        if not self._data_only_refresh_active:
            return
        chunk_slices = self._cached_chunk_slices
        if (
            chunk_slices is None
            or self._data_only_chunk_cursor >= len(chunk_slices)
            or self._cached_pattern_linear is None
            or self._cached_slot_positions is None
        ):
            return
        start, end = chunk_slices[self._data_only_chunk_cursor]
        expected = int(end) - int(start)
        if int(rows.size) != expected or int(cols.size) != expected:
            raise RuntimeError(
                "SparseJacobianBuilder fixed CSR data refresh coordinate count changed"
            )
        n_cols = int(self.shape[1])
        cur_linear = (
            rows.astype(np.int64, copy=False) * np.int64(n_cols)
            + cols.astype(np.int64, copy=False)
        )
        ref_linear = self._cached_pattern_linear[
            self._cached_slot_positions[int(start) : int(end)]
        ]
        if not np.array_equal(cur_linear, ref_linear):
            raise RuntimeError(
                "SparseJacobianBuilder fixed CSR data refresh coordinate/pattern changed"
            )

    def _append_arrays(self, rows: np.ndarray, cols: np.ndarray, values: np.ndarray) -> None:
        """Keep vectorized writes as NumPy chunks until final COO/CSR construction."""
        if rows.size == 0:
            return
        rows = _as_array_dtype(rows, np.int32)
        cols = _as_array_dtype(cols, np.int32)
        values = _as_array_dtype(values, np.float64)
        mask = cols >= 0
        if not mask.any():
            return
        if mask.all():
            if self._data_only_refresh_active:
                self._assert_chunk_coords_match(rows, cols)
            if self._append_data_only_chunk(values):
                return
            self._row_chunks.append(rows)
            self._col_chunks.append(cols)
            self._data_chunks.append(values)
            return
        masked_rows = rows[mask].astype(np.int32, copy=False)
        masked_cols = cols[mask].astype(np.int32, copy=False)
        masked_values = values[mask].astype(np.float64, copy=False)
        if self._data_only_refresh_active:
            self._assert_chunk_coords_match(masked_rows, masked_cols)
        if self._append_data_only_chunk(masked_values):
            return
        self._row_chunks.append(masked_rows)
        self._col_chunks.append(masked_cols)
        self._data_chunks.append(masked_values)

    def _coo_arrays(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not self.rows and not self._row_chunks:
            return (
                np.array([], dtype=np.int32),
                np.array([], dtype=np.int32),
                np.array([], dtype=np.float64),
            )
        scalar_count = len(self.rows)
        chunk_sizes = [int(chunk.size) for chunk in self._row_chunks]
        total_count = scalar_count + sum(chunk_sizes)
        if total_count == 0:
            return (
                np.array([], dtype=np.int32),
                np.array([], dtype=np.int32),
                np.array([], dtype=np.float64),
            )
        out_rows = np.empty(total_count, dtype=np.int32)
        out_cols = np.empty(total_count, dtype=np.int32)
        out_data = np.empty(total_count, dtype=np.float64)
        cursor = 0
        if scalar_count:
            end = scalar_count
            out_rows[:end] = np.asarray(self.rows, dtype=np.int32)
            out_cols[:end] = np.asarray(self.cols, dtype=np.int32)
            out_data[:end] = np.asarray(self.data, dtype=np.float64)
            cursor = end
        for rows, cols, data, size in zip(self._row_chunks, self._col_chunks, self._data_chunks, chunk_sizes):
            if size == 0:
                continue
            end = cursor + size
            out_rows[cursor:end] = rows
            out_cols[cursor:end] = cols
            out_data[cursor:end] = data
            cursor = end
        if cursor != total_count:
            return out_rows[:cursor], out_cols[:cursor], out_data[:cursor]
        return out_rows, out_cols, out_data

    def _data_array(self) -> np.ndarray:
        if not self.data and not self._data_chunks:
            return np.array([], dtype=np.float64)
        scalar_count = len(self.data)
        chunk_sizes = [int(chunk.size) for chunk in self._data_chunks]
        total_count = scalar_count + sum(chunk_sizes)
        if self._data_buffer is None or self._data_buffer.size < total_count:
            self._data_buffer = np.empty(total_count, dtype=np.float64)
        out_data = self._data_buffer
        cursor = 0
        if scalar_count:
            out_data[:scalar_count] = np.asarray(self.data, dtype=np.float64)
            cursor = scalar_count
        for data, size in zip(self._data_chunks, chunk_sizes):
            if size == 0:
                continue
            end = cursor + size
            out_data[cursor:end] = data
            cursor = end
        if cursor != total_count:
            return out_data[:cursor]
        return out_data[:total_count]

    def _refresh_fixed_pattern_values(self, values: np.ndarray) -> None:
        scalar_count = len(self.data)
        chunk_slices = self._cached_chunk_slices
        chunk_slot_plans = self._cached_chunk_slot_plans
        expected_scalar_count = (
            (int(chunk_slices[0][0]) if len(chunk_slices) > 0 else int(self._cached_slot_positions.size))
            if (chunk_slices is not None and self._cached_slot_positions is not None)
            else 0
        )
        if scalar_count or expected_scalar_count or not self._cached_slots_cover_pattern:
            values.fill(0.0)
        else:
            duplicate_dest_slots = self._cached_duplicate_dest_slots
            if duplicate_dest_slots is not None and duplicate_dest_slots.size:
                values[duplicate_dest_slots] = 0.0
        if chunk_slices is None or len(chunk_slices) != len(self._data_chunks):
            # 回退路径由 _data_array() 一次性包含标量项与全部块项，严禁与前方标量增量累加叠加导致 2x 重复计入
            if (
                self._cached_pattern_linear is not None
                and self._cached_slot_positions is not None
                and (len(self.rows) > 0 or len(self._row_chunks) > 0)
            ):
                coo_r, coo_c, coo_d = self._coo_arrays()
                if coo_d.size != self._cached_slot_positions.size:
                    raise RuntimeError(
                        f"SparseJacobianBuilder fixed CSR data refresh entry count changed "
                        f"({int(coo_d.size)} != {int(self._cached_slot_positions.size)})"
                    )
                cur_lin_all = (
                    coo_r.astype(np.int64, copy=False) * np.int64(self.shape[1])
                    + coo_c.astype(np.int64, copy=False)
                )
                ref_lin_all = self._cached_pattern_linear[self._cached_slot_positions]
                if not np.array_equal(cur_lin_all, ref_lin_all):
                    raise RuntimeError(
                        "SparseJacobianBuilder fixed CSR data refresh coordinate/pattern changed"
                    )
            data = self._data_array()
            if data.size != self._cached_slot_positions.size:
                raise RuntimeError(
                    f"SparseJacobianBuilder fixed CSR data refresh entry count changed "
                    f"({int(data.size)} != {int(self._cached_slot_positions.size)})"
                )
            unique_mask = self._cached_unique_slot_mask
            if unique_mask is None or unique_mask.size != self._cached_slot_positions.size:
                if not (
                    NATIVE_SCATTER_CHUNK_TO_CSR_DATA is not None
                    and IS_NATIVE_KERNELS_AVAILABLE()
                    and NATIVE_SCATTER_CHUNK_TO_CSR_DATA(
                        values, data, None, None, None, self._cached_slot_positions
                    )
                ):
                    np.add.at(values, self._cached_slot_positions, data)
                return
            if (
                NATIVE_SCATTER_CHUNK_TO_CSR_DATA is not None
                and IS_NATIVE_KERNELS_AVAILABLE()
                and NATIVE_SCATTER_CHUNK_TO_CSR_DATA(
                    values,
                    data,
                    self._cached_unique_data_positions if self._cached_has_unique_slots else None,
                    self._cached_unique_slots if self._cached_has_unique_slots else None,
                    self._cached_duplicate_data_positions if self._cached_has_duplicate_slots else None,
                    self._cached_duplicate_slots if self._cached_has_duplicate_slots else None,
                )
            ):
                return
            if self._cached_has_unique_slots:
                values[self._cached_unique_slots] = data[self._cached_unique_data_positions]
            if self._cached_has_duplicate_slots:
                np.add.at(values, self._cached_duplicate_slots, data[self._cached_duplicate_data_positions])
            return
        if scalar_count != expected_scalar_count:
            raise RuntimeError(
                f"SparseJacobianBuilder fixed CSR data refresh scalar count changed "
                f"({scalar_count} != {expected_scalar_count})"
            )
        if scalar_count:
            n_cols_sc = int(self.shape[1])
            cur_scalar_linear = (
                np.asarray(self.rows, dtype=np.int64) * np.int64(n_cols_sc)
                + np.asarray(self.cols, dtype=np.int64)
            )
            ref_scalar_linear = self._cached_scalar_linear
            if ref_scalar_linear is None:
                ref_scalar_linear = self._cached_pattern_linear[self._cached_slot_positions[:scalar_count]]
            if not np.array_equal(cur_scalar_linear, ref_scalar_linear):
                raise RuntimeError("SparseJacobianBuilder fixed CSR data refresh scalar pattern changed")
            scalar_values = np.asarray(self.data, dtype=np.float64)
            sc_slots = self._cached_slot_positions[:scalar_count]
            if not (
                NATIVE_SCATTER_CHUNK_TO_CSR_DATA is not None
                and IS_NATIVE_KERNELS_AVAILABLE()
                and NATIVE_SCATTER_CHUNK_TO_CSR_DATA(values, scalar_values, None, None, None, sc_slots)
            ):
                np.add.at(values, sc_slots, scalar_values)
        use_nat_scatter = NATIVE_SCATTER_CHUNK_TO_CSR_DATA is not None and IS_NATIVE_KERNELS_AVAILABLE()
        c_scatter_fn = (
            NATIVE_GET_SCATTER_CHUNK_FN()
            if (
                use_nat_scatter
                and NATIVE_GET_SCATTER_CHUNK_FN is not None
                and isinstance(values, np.ndarray)
                and values.dtype == np.float64
                and values.dtype.isnative
                and values.flags.c_contiguous
                and values.flags.writeable
                and values.ndim == 1
            )
            else None
        )
        if chunk_slot_plans is not None and len(chunk_slot_plans) == len(self._data_chunks):
            direct_chunk_slots = self._cached_direct_chunk_slots
            if direct_chunk_slots is not None and len(direct_chunk_slots) == len(self._data_chunks):
                for chunk, direct_slots, (unique_pos, unique_slots, duplicate_pos, duplicate_slots) in zip(
                    self._data_chunks,
                    direct_chunk_slots,
                    chunk_slot_plans,
                ):
                    if direct_slots is not None:
                        if direct_slots.size:
                            if (
                                c_scatter_fn is not None
                                and isinstance(chunk, np.ndarray)
                                and chunk.dtype == np.float64
                                and chunk.flags.c_contiguous
                                and chunk.ndim == 1
                                and direct_slots.flags.c_contiguous
                            ):
                                try:
                                    if c_scatter_fn(values, chunk, None, direct_slots, None, None):
                                        continue
                                except Exception:
                                    pass
                            values[direct_slots] = chunk
                        continue
                    up_arg = unique_pos if unique_pos.size else None
                    us_arg = unique_slots if unique_pos.size else None
                    dp_arg = duplicate_pos if duplicate_pos.size else None
                    ds_arg = duplicate_slots if duplicate_pos.size else None
                    if (
                        c_scatter_fn is not None
                        and isinstance(chunk, np.ndarray)
                        and chunk.dtype == np.float64
                        and chunk.flags.c_contiguous
                        and chunk.ndim == 1
                    ):
                        try:
                            if c_scatter_fn(values, chunk, up_arg, us_arg, dp_arg, ds_arg):
                                continue
                        except Exception:
                            pass
                    if use_nat_scatter and NATIVE_SCATTER_CHUNK_TO_CSR_DATA(
                        values,
                        chunk,
                        up_arg,
                        us_arg,
                        dp_arg,
                        ds_arg,
                    ):
                        continue
                    if unique_pos.size:
                        values[unique_slots] = chunk[unique_pos]
                    if duplicate_pos.size:
                        np.add.at(values, duplicate_slots, chunk[duplicate_pos])
                return
            for chunk, (unique_pos, unique_slots, duplicate_pos, duplicate_slots) in zip(
                self._data_chunks,
                chunk_slot_plans,
            ):
                up_arg = unique_pos if unique_pos.size else None
                us_arg = unique_slots if unique_pos.size else None
                dp_arg = duplicate_pos if duplicate_pos.size else None
                ds_arg = duplicate_slots if duplicate_pos.size else None
                if (
                    c_scatter_fn is not None
                    and isinstance(chunk, np.ndarray)
                    and chunk.dtype == np.float64
                    and chunk.flags.c_contiguous
                    and chunk.ndim == 1
                ):
                    try:
                        if c_scatter_fn(values, chunk, up_arg, us_arg, dp_arg, ds_arg):
                            continue
                    except Exception:
                        pass
                if use_nat_scatter and NATIVE_SCATTER_CHUNK_TO_CSR_DATA(
                    values,
                    chunk,
                    up_arg,
                    us_arg,
                    dp_arg,
                    ds_arg,
                ):
                    continue
                if unique_pos.size:
                    values[unique_slots] = chunk[unique_pos]
                if duplicate_pos.size:
                    np.add.at(values, duplicate_slots, chunk[duplicate_pos])
            return
        for chunk, (start, end) in zip(self._data_chunks, chunk_slices):
            if start == end:
                continue
            ch_slots = self._cached_slot_positions[start:end]
            if (
                c_scatter_fn is not None
                and isinstance(chunk, np.ndarray)
                and chunk.dtype == np.float64
                and chunk.flags.c_contiguous
                and chunk.ndim == 1
                and ch_slots.flags.c_contiguous
            ):
                try:
                    if c_scatter_fn(values, chunk, None, None, None, ch_slots):
                        continue
                except Exception:
                    pass
            if not (use_nat_scatter and NATIVE_SCATTER_CHUNK_TO_CSR_DATA(values, chunk, None, None, None, ch_slots)):
                np.add.at(values, ch_slots, chunk)

    def __getitem__(self, key):
        row_key, col_key = key
        if isinstance(col_key, slice):
            if col_key != slice(None):
                raise NotImplementedError("SparseJacobianBuilder only supports full-column slices")
            return np.zeros(self.shape[1], dtype=np.float64)

        rows = np.asarray(row_key)
        cols = np.asarray(col_key)
        if rows.ndim == 0 and cols.ndim == 0:
            return 0.0
        broadcast_rows, _broadcast_cols = np.broadcast_arrays(rows, cols)
        return np.zeros(broadcast_rows.shape, dtype=np.float64)

    def __setitem__(self, key, value) -> None:
        row_key, col_key = key
        if isinstance(col_key, slice):
            if col_key != slice(None):
                raise NotImplementedError("SparseJacobianBuilder only supports full-column slices")
            values = np.asarray(value, dtype=np.float64)
            if values.ndim != 1 or values.size != self.shape[1]:
                raise ValueError("Full-row sparse assignment requires a vector with n_state entries")
            cols = np.nonzero(values)[0].astype(np.int32)
            if cols.size:
                self._append_arrays(
                    np.full(cols.size, int(row_key), dtype=np.int32),
                    cols,
                    values[cols].astype(np.float64, copy=False),
                )
            return

        if np.isscalar(row_key) and np.isscalar(col_key) and np.isscalar(value):
            col = int(col_key)
            if col >= 0:
                self.rows.append(int(row_key))
                self.cols.append(col)
                self.data.append(float(value))
            return

        rows = np.asarray(row_key)
        cols = np.asarray(col_key)
        values = np.asarray(value, dtype=np.float64)
        broadcast_rows, broadcast_cols, broadcast_values = np.broadcast_arrays(rows, cols, values)
        flat_rows = broadcast_rows.ravel().astype(np.int32)
        flat_cols = broadcast_cols.ravel().astype(np.int32)
        flat_values = broadcast_values.ravel().astype(np.float64)
        mask = flat_cols >= 0
        if np.any(mask):
            self._append_arrays(flat_rows[mask], flat_cols[mask], flat_values[mask])

    def add(self, row: int, col: int, value: float) -> None:
        if col >= 0:
            self.rows.append(int(row))
            self.cols.append(int(col))
            self.data.append(float(value))

    def add_many(self, rows: np.ndarray, cols: np.ndarray, values: np.ndarray, mask: np.ndarray = None) -> None:
        # 固定稀疏模式刷新快路径：仅当对象身份一致且数组只读（或内容快照与录制期逐位一致）时才跳过坐标过滤，
        # 防止调用方跨迭代复用并原地改写可写 cols/rows/mask 缓冲区时静默错写旧稀疏槽位。
        if self._add_many_fast_path_ok:
            specs = self._cached_add_many_specs
            cursor = self._add_many_call_cursor
            if specs is not None and cursor < len(specs):
                spec_cur = specs[cursor]
                if len(spec_cur) == 6:
                    rec_rows, rec_cols, rec_mask, kind, rec_idx, rec_snaps = spec_cur
                    same_refs = (rows is rec_rows) and (cols is rec_cols) and (mask is rec_mask)
                    snap_mutated = False
                    if same_refs and rec_snaps is not None:
                        snap_r, snap_c, snap_m = rec_snaps
                        if snap_r is not None and not np.array_equal(rows, snap_r):
                            same_refs = False
                            snap_mutated = True
                        if same_refs and snap_c is not None and not np.array_equal(cols, snap_c):
                            same_refs = False
                            snap_mutated = True
                        if same_refs and snap_m is not None and not np.array_equal(mask, snap_m):
                            same_refs = False
                            snap_mutated = True
                    elif not same_refs and self._data_only_refresh_active:
                        ref_r = rec_snaps[0] if (rec_snaps is not None and rec_snaps[0] is not None) else rec_rows
                        ref_c = rec_snaps[1] if (rec_snaps is not None and rec_snaps[1] is not None) else rec_cols
                        ref_m = rec_snaps[2] if (rec_snaps is not None and rec_snaps[2] is not None) else rec_mask
                        if not np.array_equal(rows, ref_r) or not np.array_equal(cols, ref_c):
                            snap_mutated = True
                        elif (mask is None) != (ref_m is None) or (
                            mask is not None and not np.array_equal(mask, ref_m)
                        ):
                            snap_mutated = True
                    if snap_mutated and self._data_only_refresh_active:
                        self._add_many_fast_path_ok = False
                        raise RuntimeError(
                            "SparseJacobianBuilder fixed CSR data refresh coordinate/mask changed"
                        )
                elif len(spec_cur) == 5:
                    rec_rows, rec_cols, rec_mask, kind, rec_idx = spec_cur
                    same_refs = (
                        (rows is rec_rows)
                        and (cols is rec_cols)
                        and (mask is rec_mask)
                        and (not (isinstance(rows, np.ndarray) and rows.flags.writeable))
                        and (not (isinstance(cols, np.ndarray) and cols.flags.writeable))
                        and (not (isinstance(mask, np.ndarray) and mask.flags.writeable))
                    )
                    if not same_refs and self._data_only_refresh_active:
                        if (
                            not np.array_equal(rows, rec_rows)
                            or not np.array_equal(cols, rec_cols)
                            or ((mask is None) != (rec_mask is None))
                            or (mask is not None and not np.array_equal(mask, rec_mask))
                        ):
                            self._add_many_fast_path_ok = False
                            raise RuntimeError(
                                "SparseJacobianBuilder fixed CSR data refresh coordinate/mask changed"
                            )
                else:
                    rec_cols, rec_mask, kind, rec_idx = spec_cur
                    same_refs = (
                        (cols is rec_cols)
                        and (mask is rec_mask)
                        and (not (isinstance(cols, np.ndarray) and cols.flags.writeable))
                        and (not (isinstance(mask, np.ndarray) and mask.flags.writeable))
                    )
                    if not same_refs and self._data_only_refresh_active:
                        if (
                            not np.array_equal(cols, rec_cols)
                            or ((mask is None) != (rec_mask is None))
                            or (mask is not None and not np.array_equal(mask, rec_mask))
                        ):
                            self._add_many_fast_path_ok = False
                            raise RuntimeError(
                                "SparseJacobianBuilder fixed CSR data refresh coordinate/mask changed"
                            )
                if same_refs or self._data_only_refresh_active:
                    self._add_many_call_cursor = cursor + 1
                    if kind == 0:
                        return
                    if kind == 1:
                        if self._append_data_only_chunk(values):
                            return
                    elif kind == 2 and rec_idx is not None:
                        val_arr = _as_array_dtype(values, np.float64)
                        if self._append_data_only_chunk(val_arr[rec_idx]):
                            return
                self._add_many_fast_path_ok = False
            else:
                self._add_many_fast_path_ok = False
                if self._data_only_refresh_active:
                    raise RuntimeError(
                        "SparseJacobianBuilder fixed CSR data refresh received extra add_many call"
                    )

        raw_rows = rows
        raw_cols = cols
        raw_mask = mask

        def _make_writeable_snaps():
            sr = raw_rows.copy() if (isinstance(raw_rows, np.ndarray) and raw_rows.flags.writeable) else None
            sc = raw_cols.copy() if (isinstance(raw_cols, np.ndarray) and raw_cols.flags.writeable) else None
            sm = raw_mask.copy() if (isinstance(raw_mask, np.ndarray) and raw_mask.flags.writeable) else None
            return None if (sr is None and sc is None and sm is None) else (sr, sc, sm)

        rows = _as_array_dtype(rows, np.int32)
        cols = _as_array_dtype(cols, np.int32)
        values = _as_array_dtype(values, np.float64)
        if mask is None:
            mask = cols >= 0
            if mask.all():
                if self._data_only_refresh_active:
                    self._assert_chunk_coords_match(rows, cols)
                if self._try_append_fixed_data_chunk(values):
                    return
        else:
            mask = np.asarray(mask, dtype=bool) & (cols >= 0)
        if mask.any():
            if mask.all():
                if self._data_only_refresh_active:
                    self._assert_chunk_coords_match(rows, cols)
                if not self._data_only_refresh_active:
                    self._recorded_add_many_specs.append((raw_rows, raw_cols, raw_mask, 1, None, _make_writeable_snaps()))
                if self._append_data_only_chunk(values):
                    return
                self._row_chunks.append(rows)
                self._col_chunks.append(cols)
                self._data_chunks.append(values)
                return
            if not self._data_only_refresh_active:
                rec_idx = np.flatnonzero(mask).astype(np.intp, copy=False)
                self._recorded_add_many_specs.append((raw_rows, raw_cols, raw_mask, 2, rec_idx, _make_writeable_snaps()))
                masked_values = values[rec_idx].astype(np.float64, copy=False)
                if self._append_data_only_chunk(masked_values):
                    return
                self._row_chunks.append(rows[rec_idx].astype(np.int32, copy=False))
                self._col_chunks.append(cols[rec_idx].astype(np.int32, copy=False))
                self._data_chunks.append(masked_values)
                return
            masked_rows = rows[mask].astype(np.int32, copy=False)
            masked_cols = cols[mask].astype(np.int32, copy=False)
            masked_values = values[mask].astype(np.float64, copy=False)
            self._assert_chunk_coords_match(masked_rows, masked_cols)
            if self._append_data_only_chunk(masked_values):
                return
            self._row_chunks.append(masked_rows)
            self._col_chunks.append(masked_cols)
            self._data_chunks.append(masked_values)
        elif not self._data_only_refresh_active:
            self._recorded_add_many_specs.append((raw_rows, raw_cols, raw_mask, 0, None, _make_writeable_snaps()))

    def try_claim_direct_scatter(
        self,
        block_checks: Sequence[Tuple[object, ...]],
    ) -> Optional[Tuple[np.ndarray, List[np.ndarray]]]:
        """固定稀疏模式直写协商：若接下来连续 K 块均无重复槽位且模式与录制期一致，
        直接返回 ``(target_csr_data, [slots_0, ..., slots_{K-1}])`` 供原生核原位写入并推进游标。
        支持 3 元组 ``(cols_ref, mask_ref, arr_len)`` 与 4 元组 ``(rows_ref, cols_ref, mask_ref, arr_len)``；
        若任一坐标数组可写且内容偏离录制快照或条件不满足则保持游标不变返回 ``None``。
        """
        if not self._add_many_fast_path_ok or not self._data_only_direct_active:
            return None
        specs = self._cached_add_many_specs
        direct_list = self._cached_direct_chunk_slots
        chunk_slices = self._cached_chunk_slices
        if specs is None or direct_list is None or chunk_slices is None:
            return None
        n_blocks = len(block_checks)
        spec_cur = self._add_many_call_cursor
        if spec_cur + n_blocks > len(specs):
            return None
        orig_chunk_cur = self._data_only_chunk_cursor
        chunk_cur = orig_chunk_cur
        slots_out: List[np.ndarray] = []
        empty_slots = np.empty(0, dtype=np.int64)
        for i in range(n_blocks):
            chk_i = block_checks[i]
            if len(chk_i) == 4:
                rows_ref, cols_ref, mask_ref, arr_len = chk_i
                check_rows = True
            else:
                cols_ref, mask_ref, arr_len = chk_i
                rows_ref = None
                check_rows = False
            spec_i = specs[spec_cur + i]
            rec_snaps = None
            rec_rows = None
            if len(spec_i) == 6:
                rec_rows, rec_cols, rec_mask, kind, rec_idx, rec_snaps = spec_i
            elif len(spec_i) == 5:
                rec_rows, rec_cols, rec_mask, kind, rec_idx = spec_i
            else:
                rec_cols, rec_mask, kind, rec_idx = spec_i
            if (check_rows and rows_ref is not rec_rows) or cols_ref is not rec_cols or mask_ref is not rec_mask:
                return None
            if rec_snaps is not None:
                snap_r, snap_c, snap_m = rec_snaps
                if check_rows and snap_r is not None and not np.array_equal(rows_ref, snap_r):
                    return None
                if snap_c is not None and not np.array_equal(cols_ref, snap_c):
                    return None
                if snap_m is not None and not np.array_equal(mask_ref, snap_m):
                    return None
            if kind == 0:
                slots_out.append(empty_slots)
                continue
            if chunk_cur >= len(direct_list) or chunk_cur >= len(chunk_slices):
                return None
            d_slots = direct_list[chunk_cur]
            if d_slots is None:
                return None
            start, end = chunk_slices[chunk_cur]
            expected = int(end) - int(start)
            if kind == 1:
                if int(arr_len) != expected or int(d_slots.size) != int(arr_len):
                    return None
                slots_out.append(d_slots)
            elif kind == 2:
                if rec_idx is None or int(rec_idx.size) != expected or int(d_slots.size) != expected:
                    return None
                expanded = self._cached_expanded_direct_slots.get(chunk_cur)
                if expanded is None or int(expanded.size) != int(arr_len):
                    expanded = np.full(int(arr_len), -1, dtype=np.int64)
                    expanded[rec_idx] = d_slots
                    self._cached_expanded_direct_slots[chunk_cur] = expanded
                slots_out.append(expanded)
            else:
                return None
            chunk_cur += 1

        target = self._initialize_data_only_direct_buffer()
        if target is None:
            return None
        self._last_direct_claim_cursors = (spec_cur, orig_chunk_cur)
        self._add_many_call_cursor = spec_cur + n_blocks
        self._data_only_chunk_cursor = chunk_cur
        return target, slots_out

    def rollback_last_direct_scatter(self) -> None:
        """原生直写核失败回退时复原最近一次 try_claim_direct_scatter 推进的游标，防止后续 add_many 错位。"""
        saved = self._last_direct_claim_cursors
        if saved is not None:
            self._add_many_call_cursor, self._data_only_chunk_cursor = saved
            self._last_direct_claim_cursors = None

    def to_csr(self):
        if self._assume_fixed_pattern and self._cached_slot_positions is not None and self._cached_pattern_indptr is not None and self._cached_pattern_indices is not None:
            if self._data_only_refresh_active and self._cached_chunk_slices is not None:
                expected_chunks = len(self._cached_chunk_slices)
                if self._data_only_chunk_cursor != expected_chunks:
                    raise RuntimeError(
                        "SparseJacobianBuilder fixed CSR data refresh pattern changed: "
                        f"expected {expected_chunks} chunks, got {self._data_only_chunk_cursor}"
                    )
                if self._data_only_direct_initialized and self._cached_csr_data is not None:
                    if self.rows:
                        n_cols = int(self.shape[1])
                        rows = np.asarray(self.rows, dtype=np.int64)
                        cols = np.asarray(self.cols, dtype=np.int64)
                        linear = rows * np.int64(n_cols) + cols
                        slot = np.searchsorted(self._cached_pattern_linear, linear)
                        if (
                            slot.size
                            and int(slot.max()) < self._cached_pattern_linear.size
                            and np.array_equal(self._cached_pattern_linear[slot], linear)
                        ):
                            # 本轮所有向量块已完整覆写或经全零初始化，直接累加标量贡献，严禁先清零抹除同槽向量块数值
                            sc_arr = np.asarray(self.data, dtype=np.float64)
                            if not (
                                NATIVE_SCATTER_CHUNK_TO_CSR_DATA is not None
                                and IS_NATIVE_KERNELS_AVAILABLE()
                                and NATIVE_SCATTER_CHUNK_TO_CSR_DATA(
                                    self._cached_csr_data, sc_arr, None, None, None, slot
                                )
                            ):
                                np.add.at(self._cached_csr_data, slot, sc_arr)
                        elif slot.size:
                            raise RuntimeError("SparseJacobianBuilder fixed CSR data refresh scalar pattern changed")
                    if self._cached_csr_matrix is None:
                        self._cached_csr_matrix = build_canonical_csr_fast(
                            self._cached_csr_data,
                            self._cached_pattern_indices,
                            self._cached_pattern_indptr,
                            self.shape,
                            has_sorted_indices=True,
                            has_canonical_format=True,
                        )
                    return self._cached_csr_matrix
            if self._cached_csr_data is None or self._cached_csr_data.size != self._cached_pattern_linear.size:
                self._cached_csr_data = np.zeros(self._cached_pattern_linear.size, dtype=np.float64)
                self._cached_csr_matrix = None
            values = self._cached_csr_data
            self._refresh_fixed_pattern_values(values)
            if self._cached_csr_matrix is None:
                self._cached_csr_matrix = build_canonical_csr_fast(
                    values,
                    self._cached_pattern_indices,
                    self._cached_pattern_indptr,
                    self.shape,
                    has_sorted_indices=True,
                    has_canonical_format=True,
                )
            return self._cached_csr_matrix
        rows, cols, data = self._coo_arrays()
        if self._cached_pattern_linear is not None and self._cached_pattern_indptr is not None and self._cached_pattern_indices is not None:
            n_cols = int(self.shape[1])
            linear = rows.astype(np.int64, copy=False) * n_cols + cols.astype(np.int64, copy=False)
            slot = np.searchsorted(self._cached_pattern_linear, linear)
            if slot.size and int(slot.max()) < self._cached_pattern_linear.size and np.array_equal(
                self._cached_pattern_linear[slot],
                linear,
            ):
                self._set_cached_slot_positions(slot)
                values = np.zeros(self._cached_pattern_linear.size, dtype=np.float64)
                if not (
                    NATIVE_SCATTER_CHUNK_TO_CSR_DATA is not None
                    and IS_NATIVE_KERNELS_AVAILABLE()
                    and NATIVE_SCATTER_CHUNK_TO_CSR_DATA(values, data, None, None, None, slot)
                ):
                    np.add.at(values, slot, data)
                return build_canonical_csr_fast(
                    values,
                    self._cached_pattern_indices,
                    self._cached_pattern_indptr,
                    self.shape,
                    has_sorted_indices=True,
                    has_canonical_format=True,
                )
        n_rows = int(self.shape[0])
        n_cols = int(self.shape[1])
        if self._assume_fixed_pattern and rows.size > 0 and n_cols > 0:
            if (
                int(rows.min()) < 0
                or int(rows.max()) >= n_rows
                or int(cols.min()) < 0
                or int(cols.max()) >= n_cols
            ):
                raise ValueError(
                    f"SparseJacobianBuilder coordinate out of bounds for shape {(n_rows, n_cols)}"
                )
            linear = rows.astype(np.int64, copy=False) * np.int64(n_cols) + cols.astype(np.int64, copy=False)
            order = np.argsort(linear, kind="quicksort")
            sorted_linear = linear[order]
            is_new = np.empty(rows.size, dtype=bool)
            is_new[0] = True
            is_new[1:] = sorted_linear[1:] != sorted_linear[:-1]
            pattern_linear = sorted_linear[is_new]
            slot = np.empty(rows.size, dtype=np.int64)
            slot[order] = np.cumsum(is_new, dtype=np.int64) - 1
            unique_rows = (pattern_linear // np.int64(n_cols)).astype(np.intp, copy=False)
            indices = (pattern_linear - unique_rows.astype(np.int64, copy=False) * np.int64(n_cols)).astype(
                np.int32,
                copy=False,
            )
            indptr = np.empty(n_rows + 1, dtype=np.int32)
            indptr[0] = 0
            row_cumsum = np.cumsum(np.bincount(unique_rows, minlength=n_rows), dtype=np.int64)
            if row_cumsum.size and int(row_cumsum[-1]) > int(np.iinfo(np.int32).max):
                raise OverflowError(
                    f"SparseJacobianBuilder nnz={int(row_cumsum[-1])} exceeds int32 CSR index capacity"
                )
            indptr[1:] = row_cumsum
            indices.setflags(write=False)
            indptr.setflags(write=False)
            csr_data = np.bincount(slot, weights=data, minlength=indices.size)
            csr = SP_CSR_MATRIX((csr_data, indices, indptr), shape=self.shape, copy=False)
            csr.has_sorted_indices = True
            self._cached_pattern_linear = pattern_linear
            self._cached_pattern_indptr = indptr
            self._cached_pattern_indices = indices
            self._set_cached_slot_positions(slot)
            self._cached_csr_data = csr_data
            self._cached_csr_matrix = csr
            self._data_only_refresh_enabled = True
            return csr

        csr = SP_COO_MATRIX((data, (rows, cols)), shape=self.shape).tocsr(copy=False)
        idx_dtype = (
            np.int32
            if (int(csr.indptr[-1]) <= 2147483647 and int(n_cols) <= 2147483647)
            else np.int64
        )
        indptr = csr.indptr.astype(idx_dtype, copy=True)
        indices = csr.indices.astype(idx_dtype, copy=True)
        pattern_rows = np.repeat(np.arange(n_rows, dtype=np.int64), np.diff(indptr).astype(np.int64, copy=False))
        pattern_linear = pattern_rows * np.int64(n_cols) + indices.astype(np.int64, copy=False)
        self._cached_pattern_linear = pattern_linear
        self._cached_pattern_indptr = indptr
        self._cached_pattern_indices = indices
        self._cached_csr_matrix = None
        if self._assume_fixed_pattern:
            linear = rows.astype(np.int64, copy=False) * np.int64(n_cols) + cols.astype(np.int64, copy=False)
            slot = np.searchsorted(pattern_linear, linear)
            if slot.size and int(slot.max()) < pattern_linear.size and np.array_equal(pattern_linear[slot], linear):
                self._set_cached_slot_positions(slot)
                self._cached_csr_data = csr.data
                self._cached_csr_matrix = csr
                self._data_only_refresh_enabled = True
        return csr


def is_sparse_matrix(matrix) -> bool:
    return bool(SP_ISSPARSE(matrix))


def clone_csr_data_shallow(matrix):
    """对 CSR 稀疏矩阵做轻量数据浅克隆：仅拷贝 ``data``，共享不可变 ``indices/indptr``。

    用于保护已冻结的 ``EstimateResult.H``、Woodbury 锚点与可观测性探测矩阵不被
    ``SparseJacobianBuilder.to_csr()`` 的固定模式原地刷新所覆写。
    """
    if matrix is None or not SP_ISSPARSE(matrix):
        return matrix
    if getattr(matrix, "format", None) == "csr":
        return SP_CSR_MATRIX(
            (matrix.data.copy(), matrix.indices, matrix.indptr),
            shape=matrix.shape,
            copy=False,
        )
    return matrix.copy()


def clean_sparse_explicit_zeros(matrix):
    """剥离稀疏矩阵中显式存储的 0.0 / 非有限项并合并重复索引，返回安全副本（干净矩阵零拷贝直通）。"""
    if not is_sparse_matrix(matrix):
        return matrix
    mat_work = matrix
    if int(getattr(mat_work, "nnz", 0)) > 0:
        data_arr = np.asarray(mat_work.data)
        need_clean = (
            (not bool(getattr(mat_work, "has_canonical_format", False)))
            or bool(np.any((data_arr == 0.0) | (~np.isfinite(data_arr))))
        )
        if need_clean:
            mat_work = mat_work.copy()
            if not bool(getattr(mat_work, "has_canonical_format", False)):
                mat_work.sum_duplicates()
            if int(mat_work.nnz) > 0:
                d_w = mat_work.data
                bad_d = ~np.isfinite(d_w)
                if bool(np.any(bad_d)):
                    d_w[bad_d] = 0.0
                mat_work.eliminate_zeros()
    return mat_work


def sparse_structural_rank(matrix) -> Optional[int]:
    """Return sparse structural rank for sparse matrices.

    剥离固定稀疏模式中显式存储的 0.0 / 非有限项并合并重复索引，
    防止 scipy.sparse.csgraph.structural_rank 将显式零边编入满秩匹配基。
    """
    if not is_sparse_matrix(matrix):
        return None
    return int(SP_STRUCTURAL_RANK(clean_sparse_explicit_zeros(matrix)))


def observability_rank_rows(H):
    """Collapse proportional measurement directions for rank tests only.

    Matching the original pattern can assign different states to two copies of
    the same equation. Compare both the column indices and the signed, scaled
    coefficients. Single-column rows cannot increase a matching twice.
    The actual measurement table, weights and cached Jacobian remain intact.
    """
    if not is_sparse_matrix(H):
        return H
    h = clean_sparse_explicit_zeros(H.tocsr())
    widths = np.diff(h.indptr)
    rows = np.flatnonzero(widths >= 2)
    if rows.size < 2:
        return h
    ordered = rows[np.argsort(widths[rows], kind="stable")]
    groups = np.split(ordered, np.flatnonzero(np.diff(widths[ordered])) + 1)
    keep = np.ones(h.shape[0], dtype=bool)
    for group in groups:
        if group.size < 2:
            continue
        width = int(widths[group[0]])
        pos = h.indptr[group, None] + np.arange(width)
        values = np.asarray(h.data[pos], dtype=np.float64)
        scale = np.max(np.abs(values), axis=1)
        scale = np.copysign(scale, values[:, 0])
        # Avoid equating extreme rows whose small entries would underflow.
        with np.errstate(under="ignore"):
            values /= scale[:, None]
        valid = np.all(values != 0.0, axis=1)
        keys = np.concatenate((h.indices[pos], values), axis=1)
        packed = keys.view(np.dtype((np.void, keys.strides[0]))).ravel()
        _, first = np.unique(packed, return_index=True)
        keep[group[valid]] = False
        keep[group[first]] = True
    return h if np.all(keep) else h[keep]


def mask_inactive_csr_rows(H_csr, active_row_mask: np.ndarray):
    """若稀疏矩阵 H_csr 在非激活（零权）行存在非有限元，安全将非激活行清零后返回副本，防止 0.0 * Inf = NaN 毒化。"""
    if not is_sparse_matrix(H_csr):
        return H_csr
    H_c = H_csr if getattr(H_csr, "format", None) == "csr" else H_csr.tocsr()
    nnz_h = int(H_c.nnz)
    if nnz_h == 0:
        return H_c
    act = np.asarray(active_row_mask, dtype=bool).ravel()
    if act.size != int(H_c.shape[0]) or bool(np.all(act)):
        return H_c
    # 仅在存在非有限元时才构造清洗副本，正常有限矩阵零拷贝直通
    if bool(np.all(np.isfinite(H_c.data[:nnz_h]))):
        return H_c
    H_clean = H_c.copy()
    row_ids = np.repeat(np.arange(int(H_clean.shape[0]), dtype=np.intp), np.diff(H_clean.indptr))
    inact_e = ~act[row_ids]
    if bool(np.any(inact_e)):
        H_clean.data[: row_ids.size][inact_e] = 0.0
        H_clean.eliminate_zeros()
    return H_clean


def scale_csr_transpose_to_csc_safe(H_csr, sqrt_w: np.ndarray):
    """安全构造 (diag(sqrt_w) @ H)^T 的 CSC 矩阵：先清除零权行避免 0.0 * Inf = NaN。"""
    sw = np.asarray(sqrt_w, dtype=np.float64).ravel()
    sw_safe = np.where(np.isfinite(sw) & (sw > 0.0), sw, 0.0)
    H_safe = mask_inactive_csr_rows(H_csr, sw_safe > 0.0)
    A_csr = H_safe.T.tocsr(copy=True)
    if A_csr.nnz > 0:
        A_csr.data *= sw_safe[A_csr.indices]
    return A_csr.tocsc()


def matrix_is_empty(matrix) -> bool:
    return matrix.shape[0] == 0 or matrix.shape[1] == 0


def full_normal_equation_from_lower(matrix):
    """Expand a lower-triangular normal-equation matrix into full symmetry (idempotent for already-symmetric matrices)."""
    if is_sparse_matrix(matrix):
        lower = SP_TRIL(matrix, format="csc")
        return (lower + SP_TRIL(lower, k=-1).T).tocsc()
    lower = np.tril(np.asarray(matrix, dtype=np.float64))
    return lower + lower.T - np.diag(np.diag(lower))


def _normal_equation_structural_pattern(H, triangular: Optional[str] = None):
    """Return the structural pattern implied by H.T @ H, retaining zero entries."""
    if not is_sparse_matrix(H):
        return None
    triangular_mode = None if triangular is None else str(triangular).lower()
    if triangular_mode not in (None, "lower"):
        raise ValueError(f"Unsupported normal-equation triangular mode: {triangular!r}")
    # 若 H 的稀疏结构数组对象身份未变（如固定模式刷新），跳过 tocsc() 与 blake2b 哈希
    h_fmt = getattr(H, "format", None)
    h_indptr = getattr(H, "indptr", None) if h_fmt in ("csr", "csc") else None
    h_indices = getattr(H, "indices", None) if h_fmt in ("csr", "csc") else None
    h_shape = H.shape
    h_nnz = int(H.nnz)
    h_id_ro = bool(
        h_indptr is not None
        and h_indices is not None
        and (not getattr(h_indptr, "flags", None) or not h_indptr.flags.writeable)
        and (not getattr(h_indices, "flags", None) or not h_indices.flags.writeable)
    )
    if h_id_ro:
        with _SE_MATH_CACHE_LOCK:
            for c_fmt, c_shape, c_nnz, c_tri, c_indptr, c_indices, c_pattern in _NORMAL_EQUATION_PATTERN_IDENTITY_CACHE:
                if (
                    c_fmt == h_fmt
                    and c_shape == h_shape
                    and c_nnz == h_nnz
                    and c_tri == triangular_mode
                    and c_indptr is h_indptr
                    and c_indices is h_indices
                ):
                    return c_pattern

    H_csc = H if h_fmt == "csc" else H.tocsc()
    digest = hashlib.blake2b(
        H_csc.indptr.tobytes() + H_csc.indices.tobytes(),
        digest_size=16,
    ).digest()
    key = (H_csc.shape, int(H_csc.nnz), digest, triangular_mode)
    with _SE_MATH_CACHE_LOCK:
        cached = _NORMAL_EQUATION_PATTERN_CACHE.get(key)
        if cached is not None:
            if h_id_ro:
                if len(_NORMAL_EQUATION_PATTERN_IDENTITY_CACHE) >= 8:
                    _NORMAL_EQUATION_PATTERN_IDENTITY_CACHE.pop(0)
                _NORMAL_EQUATION_PATTERN_IDENTITY_CACHE.append(
                    (h_fmt, h_shape, h_nnz, triangular_mode, h_indptr, h_indices, cached)
                )
            return cached
    H_pattern = H_csc.copy()
    H_pattern.data = np.ones(int(H_pattern.nnz), dtype=np.float64)
    pattern = (H_pattern.T @ H_pattern).tocsc()
    if triangular_mode == "lower":
        pattern = SP_TRIL(pattern, format="csc")
    pattern.data = np.zeros(int(pattern.nnz), dtype=np.float64)
    if not pattern.has_sorted_indices:
        pattern.sort_indices()
    pattern.indices.setflags(write=False)
    pattern.indptr.setflags(write=False)
    with _SE_MATH_CACHE_LOCK:
        if len(_NORMAL_EQUATION_PATTERN_CACHE) > 16:
            _NORMAL_EQUATION_PATTERN_CACHE.clear()
        _NORMAL_EQUATION_PATTERN_CACHE[key] = pattern
        if h_id_ro:
            if len(_NORMAL_EQUATION_PATTERN_IDENTITY_CACHE) >= 8:
                _NORMAL_EQUATION_PATTERN_IDENTITY_CACHE.pop(0)
            _NORMAL_EQUATION_PATTERN_IDENTITY_CACHE.append(
                (h_fmt, h_shape, h_nnz, triangular_mode, h_indptr, h_indices, pattern)
            )
    return pattern


def _expand_sparse_matrix_to_pattern(matrix, pattern):
    """Return matrix on the union pattern, keeping explicit structural zeros."""
    if pattern is None:
        return matrix
    matrix_csc = matrix if getattr(matrix, "format", None) == "csc" else matrix.tocsc()
    pattern_csc = pattern if getattr(pattern, "format", None) == "csc" else pattern.tocsc()
    if not getattr(matrix_csc, "has_canonical_format", True):
        matrix_csc = matrix_csc.copy()
        matrix_csc.sum_duplicates()
    if not getattr(pattern_csc, "has_canonical_format", True):
        pattern_csc = pattern_csc.copy()
        pattern_csc.sum_duplicates()
    if not matrix_csc.has_sorted_indices:
        matrix_csc = matrix_csc.copy()
        matrix_csc.sort_indices()
    if not pattern_csc.has_sorted_indices:
        pattern_csc = pattern_csc.copy()
        pattern_csc.sort_indices()
    if (
        matrix_csc.shape == pattern_csc.shape
        and int(matrix_csc.nnz) == int(pattern_csc.nnz)
        and np.array_equal(matrix_csc.indptr, pattern_csc.indptr)
        and np.array_equal(matrix_csc.indices, pattern_csc.indices)
    ):
        return matrix_csc

    # 以对象 id 为键的缓存必须同时持有并校验模式对象本身：否则旧模式被回收后其 id 被新模式复用，
    # 会把旧模式的目标位置套到新模式上（形状不匹配报错，或更危险地静默写错增益矩阵元素）
    pattern_key = id(pattern_csc)
    with _SE_MATH_CACHE_LOCK:
        cache = _SPARSE_PATTERN_EXPANSION_CACHE.get(pattern_key)
    if (
        cache is not None
        and cache.get("pattern") is pattern_csc
        and cache["shape"] == matrix_csc.shape
        and cache["nnz"] == int(matrix_csc.nnz)
        and np.array_equal(cache["indptr"], matrix_csc.indptr)
        and np.array_equal(cache["indices"], matrix_csc.indices)
    ):
        target_positions = cache["target_positions"]
    else:
        n_rows = int(pattern_csc.shape[0])
        pattern_cache_key = (id(pattern_csc), pattern_csc.shape, int(pattern_csc.nnz))
        with _SE_MATH_CACHE_LOCK:
            lin_entry = _SPARSE_PATTERN_LINEAR_INDEX_CACHE.get(pattern_cache_key)
        pattern_linear = lin_entry[1] if (lin_entry is not None and lin_entry[0] is pattern_csc) else None
        if pattern_linear is None:
            pattern_counts = np.diff(pattern_csc.indptr).astype(np.int64, copy=False)
            pattern_cols = np.repeat(np.arange(int(pattern_csc.shape[1]), dtype=np.int64), pattern_counts)
            pattern_linear = pattern_cols * n_rows + pattern_csc.indices.astype(np.int64, copy=False)
            with _SE_MATH_CACHE_LOCK:
                if len(_SPARSE_PATTERN_LINEAR_INDEX_CACHE) > 16:
                    _SPARSE_PATTERN_LINEAR_INDEX_CACHE.clear()
                _SPARSE_PATTERN_LINEAR_INDEX_CACHE[pattern_cache_key] = (pattern_csc, pattern_linear)
        matrix_counts = np.diff(matrix_csc.indptr).astype(np.int64, copy=False)
        matrix_cols = np.repeat(np.arange(int(matrix_csc.shape[1]), dtype=np.int64), matrix_counts)
        matrix_linear = matrix_cols * n_rows + matrix_csc.indices.astype(np.int64, copy=False)
        target_positions = np.nonzero(np.isin(pattern_linear, matrix_linear, assume_unique=True))[0].astype(
            np.int64,
            copy=False,
        )
        if target_positions.size != matrix_csc.data.size:
            raise ValueError(
                f"matrix sparsity pattern is not a subset of target pattern "
                f"(matched={target_positions.size}, matrix_nnz={matrix_csc.data.size})"
            )
        with _SE_MATH_CACHE_LOCK:
            if len(_SPARSE_PATTERN_EXPANSION_CACHE) > 32:
                _SPARSE_PATTERN_EXPANSION_CACHE.clear()
            _SPARSE_PATTERN_EXPANSION_CACHE[pattern_key] = {
                "pattern": pattern_csc,
                "shape": matrix_csc.shape,
                "nnz": int(matrix_csc.nnz),
                "indptr": matrix_csc.indptr.copy(),
                "indices": matrix_csc.indices.copy(),
                "target_positions": target_positions,
            }
    data = np.zeros(int(pattern_csc.nnz), dtype=np.float64)
    data[target_positions] = matrix_csc.data
    return SP_CSC_MATRIX((data, pattern_csc.indices, pattern_csc.indptr), shape=pattern_csc.shape, copy=False)


def _csr_row_index_for_data(matrix_csr) -> np.ndarray:
    """Return the row index for every CSR data slot, cached by row pointer pattern."""
    indptr = matrix_csr.indptr
    digest = hashlib.blake2b(indptr.tobytes(), digest_size=16).digest()
    key = (matrix_csr.shape[0], int(matrix_csr.nnz), digest)
    with _SE_MATH_CACHE_LOCK:
        cached = _SPARSE_CSR_ROW_INDEX_CACHE.get(key)
    if cached is not None:
        return cached
    counts = np.diff(indptr).astype(np.intp, copy=False)
    row_index = np.repeat(np.arange(matrix_csr.shape[0], dtype=np.intp), counts)
    with _SE_MATH_CACHE_LOCK:
        if len(_SPARSE_CSR_ROW_INDEX_CACHE) > 16:
            _SPARSE_CSR_ROW_INDEX_CACHE.clear()
        _SPARSE_CSR_ROW_INDEX_CACHE[key] = row_index
    return row_index


def _row_weighted_sparse_matrix(matrix, weight: np.ndarray):
    """Return W*H with the same CSR structure, avoiding scipy's broadcast multiply path."""
    matrix_csr = matrix if getattr(matrix, "format", None) == "csr" else matrix.tocsr()
    weight_raw = np.asarray(weight, dtype=np.float64)
    nnz_h = int(matrix_csr.indptr[-1]) if matrix_csr.indptr.size else 0
    weighted_data = np.empty(nnz_h, dtype=np.float64)
    if (
        nnz_h > 0
        and NATIVE_ROW_SCALE_CSR_DATA is not None
        and IS_NATIVE_KERNELS_AVAILABLE()
        and NATIVE_ROW_SCALE_CSR_DATA(matrix_csr.indptr, matrix_csr.data[:nnz_h], weight_raw, weighted_data)
    ):
        return build_canonical_csr_fast(
            weighted_data,
            matrix_csr.indices[:nnz_h],
            matrix_csr.indptr,
            matrix_csr.shape,
            has_sorted_indices=bool(getattr(matrix_csr, "has_sorted_indices", True)),
            has_canonical_format=bool(getattr(matrix_csr, "has_canonical_format", True)),
        )
    row_index = _csr_row_index_for_data(matrix_csr)
    # 快速路径：全部行权重严格正且有限时，直接原地乘法，避免两次大数组 np.where 拷贝
    if weight_raw.size and bool(np.all(weight_raw > 0.0)) and bool(np.all(np.isfinite(weight_raw))):
        np.multiply(matrix_csr.data[:nnz_h], weight_raw[row_index], out=weighted_data)
    else:
        weight_safe = np.where(np.isfinite(weight_raw) & (weight_raw > 0.0), weight_raw, 0.0)
        w_entries = weight_safe[row_index]
        # 先屏蔽零权行数据再相乘，杜绝 0.0 * Inf = NaN 污染正规阵；按 indptr[-1] 切片防预分配过长缓冲
        safe_data = np.where(w_entries > 0.0, matrix_csr.data[:nnz_h], 0.0)
        np.multiply(safe_data, w_entries, out=weighted_data)
    return build_canonical_csr_fast(
        weighted_data,
        matrix_csr.indices[:nnz_h],
        matrix_csr.indptr,
        matrix_csr.shape,
        has_sorted_indices=bool(getattr(matrix_csr, "has_sorted_indices", True)),
        has_canonical_format=bool(getattr(matrix_csr, "has_canonical_format", True)),
    )


def _verified_weak_gain(a, d, residual, scale, old, new):
    """Verify a small decrease when noise dominates the residual norm.

    For an LS correction d, the decrease in squared error equals ||A d||²
    by orthogonality. Check the projected and independently recomputed gains
    before trusting a small change in a weak direction.
    """
    if not new < old:
        return False
    change = (a @ d) / scale
    magnitude = np.linalg.norm(d / scale)
    energy = float(change @ change)
    if not 0. < energy < (1.e-4 * magnitude)**2:
        return False
    predicted = 2.*float((residual / scale) @ change) - energy
    measured = (old-new) * (old+new)
    # Reject changes at the cancellation floor of the sparse product.
    floor = 64.*np.finfo(float).eps * old * (old + np.linalg.norm(abs(a) @ np.abs(d / scale)))
    return (energy > floor and .5*energy < predicted < 1.5*energy
            and .5*energy < measured < 1.5*energy)


def refine_weighted_step(H, weight, residual, step, *, reject=None):
    """Recover weak directions hidden by squaring the weighted Jacobian.

    Only use on a fresh, unpinned, undamped WLS linearization. A nearly
    exact fit can retain a large state error even with a tiny normal RHS.
    Test the new direction against the original weighted measurements.
    """
    if H is None or step.ndim != 1 or step.size == 0 or not np.all(np.isfinite(step)):
        return step
    w = np.asarray(weight, dtype=float).ravel()
    r = np.asarray(residual, dtype=float).ravel()
    if H.shape != (r.size, step.size) or w.size != r.size:
        return step
    if not np.isfinite(w).all() or np.any(w < 0.):
        return step
    valid = w > 0.
    if np.count_nonzero(valid) < step.size or not np.isfinite(r[valid]).all():
        return step
    sw = np.sqrt(w[valid])
    sw /= sw.max()
    b = sw * r[valid]
    error = b - sw * np.asarray(H @ step).ravel()[valid]
    scale = float(np.max(np.abs(b)))
    if not np.isfinite(scale) or scale == 0. or not np.max(np.abs(error)) <= scale:
        return step
    initial = old = np.linalg.norm(error / scale)
    rhs_norm = np.linalg.norm(b / scale)
    rel = old / rhs_norm
    # Include mildly noisy fits. A small objective decrease needs an
    # independent projection check, even inside the near-exact range.
    if not 64. * np.finfo(float).eps < rel < 1e-2:
        return step
    try:
        h = H.tocsr()[valid] if is_sparse_matrix(H) else SP_CSR_MATRIX(H[valid])
        a = h.multiply(sw[:, None]).tocsr()
        maxima = np.zeros(step.size)
        np.maximum.at(maxima, a.indices, np.abs(a.data))
        if not np.all(np.isfinite(maxima)) or np.any(maxima == 0.):
            return step
        a.data /= maxima[a.indices]
        small = step.size <= 128 and a.shape[0] * step.size <= 500_000
        # 法方程正交性 O(nnz) 快速门控：若 Cholesky 解已使正规方程残差梯度 ||A^T e|| 达到机器级正交，
        # 说明剩余 error 纯属垂直于列空间的量测噪声而非平方条件数丢失的弱方向，免除 384 步无效 LSMR 空转。
        if not small:
            g_err = np.asarray(a.T @ error, dtype=np.float64).ravel()
            g_rhs = np.asarray(a.T @ b, dtype=np.float64).ravel()
            g_err_norm = float(np.linalg.norm(g_err))
            g_rhs_norm = float(np.linalg.norm(g_rhs))
            a_frob = float(np.linalg.norm(a.data))
            e_norm = float(np.linalg.norm(error))
            if (
                np.isfinite(g_err_norm)
                and g_err_norm <= max(1.0e-11 * g_rhs_norm, 1.0e-10 * a_frob * e_norm)
            ):
                return step
        # Bound the extra sparse work on large networks. A second correction
        # uses the true residual if the Krylov residual lost weak directions.
        budget = min(384, max(48, 24_000_000 // a.nnz))
        best = step
        for _ in range(1 if small else 2):
            if small:
                d, _, rank, _ = np.linalg.lstsq(a.toarray(), error, rcond=None)
                if rank != step.size:
                    break
                stop = 1
            else:
                d, stop, *_ = SP_LSMR(a, error, atol=0., btol=1e-11, conlim=1e13, maxiter=budget)
                if stop not in (1, 2, 4, 5, 7):
                    break
            trial = best + d / maxima
            if not np.isfinite(trial).all() or (reject is not None and reject(trial)):
                break
            after = b - sw * np.asarray(h @ trial).ravel()
            new = np.linalg.norm(after / scale)
            if stop == 7 and new >= .001 * initial:
                break
            if not new < .5 * old:
                if stop != 7 and _verified_weak_gain(a, d, error, scale, old, new):
                    return trial
                break
            best = trial
            if new <= 4. * np.finfo(float).eps * rhs_norm:
                break
            error, old = after, new
        return best
    except (ValueError, ArithmeticError, np.linalg.LinAlgError):
        pass
    return step


def safe_weighted_normal_rhs(matrix, weight: np.ndarray, residual: np.ndarray) -> np.ndarray:
    """安全计算正规方程右端项 ``H^T (W r)``，先按正有限权重屏蔽零权行，杜绝 ``0.0 * Inf = NaN``。"""
    w_raw = np.asarray(weight, dtype=np.float64).ravel()
    r_raw = np.asarray(residual, dtype=np.float64).ravel()
    w_pos = np.where(np.isfinite(w_raw) & (w_raw > 0.0), w_raw, 0.0)
    sw_pos = np.sqrt(w_pos)
    r_safe = np.where(w_pos > 0.0, r_raw, 0.0)
    H_w = _row_weighted_sparse_matrix(matrix, sw_pos)
    return np.asarray(H_w.T @ (sw_pos * r_safe), dtype=np.float64).ravel()


def _matches_sparse_jacobian_pattern(
    H,
    shape: Tuple[int, int],
    h_indptr: np.ndarray,
    h_indices: np.ndarray,
) -> bool:
    """检查稀疏雅可比矩阵 H 的排序 CSR 模式是否与缓存模式完全一致。"""
    if not is_sparse_matrix(H) or tuple(H.shape) != shape:
        return False
    H_csr = H if getattr(H, "format", None) == "csr" else H.tocsr()
    if not H_csr.has_sorted_indices:
        return False
    return (
        int(H_csr.nnz) == int(h_indices.size)
        and H_csr.indptr.shape == h_indptr.shape
        and H_csr.indices.shape == h_indices.shape
        and np.array_equal(H_csr.indptr, h_indptr)
        and np.array_equal(H_csr.indices, h_indices)
    )


def _build_csc_gain_pattern_from_pairs(
    indices: np.ndarray,
    pair_left_pos: np.ndarray,
    pair_right_pos: np.ndarray,
    n_state: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """根据行内列索引对构造按列压缩（CSC）正规矩阵的槽位映射与 indptr/indices。"""
    gain_rows = indices[pair_left_pos].astype(np.int64, copy=False)
    gain_cols = indices[pair_right_pos].astype(np.int64, copy=False)
    raw_linear = gain_cols * np.int64(n_state) + gain_rows
    gain_linear, pair_slot = np.unique(raw_linear, return_inverse=True)
    gain_indices = (gain_linear % np.int64(n_state)).astype(np.int32, copy=False)
    gain_cols_unique = (gain_linear // np.int64(n_state)).astype(np.int64, copy=False)
    gain_indptr = np.zeros(n_state + 1, dtype=np.int32)
    np.add.at(gain_indptr, gain_cols_unique + 1, 1)
    np.cumsum(gain_indptr, out=gain_indptr)
    return gain_indptr, gain_indices, pair_slot.astype(np.int32, copy=False)


class NormalEquationAssemblyPlan:
    """Precomputed sparse assembly plan for repeated ``H.T W H`` builds.

    State-estimation iterations keep the active measurement layout fixed, so the
    Jacobian sparsity pattern is normally stable.  This plan turns the row-wise
    Jacobian pattern into raw normal-equation coordinate slots once, then each
    iteration only refreshes numeric values with vectorized reductions.
    """

    def __init__(
        self,
        *,
        shape: Tuple[int, int],
        h_indptr: np.ndarray,
        h_indices: np.ndarray,
        h_rows: np.ndarray,
        h_cols: np.ndarray,
        pair_left_pos: np.ndarray,
        pair_right_pos: np.ndarray,
        pair_rows: np.ndarray,
        pair_slot: np.ndarray,
        gain_indptr: np.ndarray,
        gain_indices: np.ndarray,
        pair_count: int,
        use_direct_assembly: bool,
    ):
        self.shape = tuple(int(item) for item in shape)
        self.h_indptr = np.asarray(h_indptr, dtype=np.int32)
        self.h_indices = np.asarray(h_indices, dtype=np.int32)
        self.h_rows = np.asarray(h_rows, dtype=np.int32)
        self.h_cols = np.asarray(h_cols, dtype=np.int32)
        self.pair_left_pos = np.asarray(pair_left_pos, dtype=np.int32)
        self.pair_right_pos = np.asarray(pair_right_pos, dtype=np.int32)
        self.pair_rows = np.asarray(pair_rows, dtype=np.int32)
        self.pair_slot = np.asarray(pair_slot, dtype=np.int32)
        self.gain_indptr = np.asarray(gain_indptr, dtype=np.int32)
        self.gain_indices = np.asarray(gain_indices, dtype=np.int32)
        self.gain_shape = (self.shape[1], self.shape[1])
        self.gain_nnz = int(self.gain_indices.size)
        self.pair_count = int(pair_count)
        self.use_direct_assembly = bool(use_direct_assembly)

    @classmethod
    def _row_pair_count(cls, H) -> int:
        H_csr = H if getattr(H, "format", None) == "csr" else H.tocsr()
        counts = np.diff(H_csr.indptr).astype(np.int64, copy=False)
        return int(np.dot(counts, counts))

    @classmethod
    def direct_assembly_is_reasonable(cls, H, max_pair_count: int = _MAX_DIRECT_NORMAL_ASSEMBLY_PAIRS) -> bool:
        if not is_sparse_matrix(H):
            return False
        return cls._row_pair_count(H) <= int(max_pair_count)

    @classmethod
    def from_jacobian(
        cls,
        H,
        *,
        max_direct_pair_count: int = _MAX_DIRECT_NORMAL_ASSEMBLY_PAIRS,
    ) -> "NormalEquationAssemblyPlan":
        if not is_sparse_matrix(H):
            raise TypeError("NormalEquationAssemblyPlan requires a sparse Jacobian")
        H_csr = H if getattr(H, "format", None) == "csr" else H.tocsr()
        if not H_csr.has_canonical_format:
            H_csr = H_csr.copy()
            H_csr.sum_duplicates()
            H_csr.sort_indices()
        elif not H_csr.has_sorted_indices:
            H_csr = H_csr.copy()
            H_csr.sort_indices()
        indptr = H_csr.indptr.astype(np.int32, copy=True)
        indices = H_csr.indices.astype(np.int32, copy=True)
        counts = np.diff(indptr).astype(np.int32, copy=False)
        pair_count = int(np.dot(counts.astype(np.int64, copy=False), counts.astype(np.int64, copy=False)))
        h_rows = np.repeat(np.arange(H_csr.shape[0], dtype=np.int32), counts)
        h_cols = indices.copy()

        left_chunks = []
        right_chunks = []
        row_chunks = []
        for count in np.unique(counts):
            k = int(count)
            if k <= 0:
                continue
            rows = np.nonzero(counts == k)[0].astype(np.int32, copy=False)
            if rows.size == 0:
                continue
            positions = indptr[rows, None] + np.arange(k, dtype=np.int32)
            left = np.repeat(positions, k, axis=1).ravel()
            right = np.tile(positions, (1, k)).ravel()
            left_chunks.append(left.astype(np.int32, copy=False))
            right_chunks.append(right.astype(np.int32, copy=False))
            row_chunks.append(np.repeat(rows, k * k).astype(np.int32, copy=False))

        if left_chunks:
            pair_left_pos = np.concatenate(left_chunks).astype(np.int32, copy=False)
            pair_right_pos = np.concatenate(right_chunks).astype(np.int32, copy=False)
            pair_rows = np.concatenate(row_chunks).astype(np.int32, copy=False)
            gain_indptr, gain_indices, pair_slot = _build_csc_gain_pattern_from_pairs(
                indices, pair_left_pos, pair_right_pos, int(H_csr.shape[1])
            )
        else:
            pair_left_pos = np.array([], dtype=np.int32)
            pair_right_pos = np.array([], dtype=np.int32)
            pair_rows = np.array([], dtype=np.int32)
            pair_slot = np.array([], dtype=np.int32)
            gain_indices = np.array([], dtype=np.int32)
            gain_indptr = np.zeros(H_csr.shape[1] + 1, dtype=np.int32)

        return cls(
            shape=H_csr.shape,
            h_indptr=indptr,
            h_indices=indices,
            h_rows=h_rows,
            h_cols=h_cols,
            pair_left_pos=pair_left_pos,
            pair_right_pos=pair_right_pos,
            pair_rows=pair_rows,
            pair_slot=pair_slot,
            gain_indptr=gain_indptr,
            gain_indices=gain_indices,
            pair_count=pair_count,
            use_direct_assembly=pair_count <= int(max_direct_pair_count),
        )

    def matches(self, H) -> bool:
        return _matches_sparse_jacobian_pattern(H, self.shape, self.h_indptr, self.h_indices)

    def assemble(
        self,
        H,
        residual: np.ndarray,
        weight: np.ndarray,
        *,
        uniform_weight: Optional[float] = None,
        weights_are_uniform: Optional[bool] = None,
        weighted_residual: Optional[np.ndarray] = None,
        dense_gain_limit: int = 1000,
    ) -> Tuple[np.ndarray, np.ndarray]:
        H_csr = H if getattr(H, "format", None) == "csr" else H.tocsr()
        if not getattr(H_csr, "has_canonical_format", True):
            H_csr = H_csr.copy()
            H_csr.sum_duplicates()
        if not getattr(H_csr, "has_sorted_indices", True):
            H_csr = H_csr.copy()
            H_csr.sort_indices()
        if not self.matches(H_csr):
            raise ValueError("Jacobian sparsity pattern does not match NormalEquationAssemblyPlan")
        data = np.asarray(H_csr.data, dtype=np.float64)
        residual = np.asarray(residual, dtype=np.float64)
        weight = np.asarray(weight, dtype=np.float64)

        if weight.size == 0:
            row_weight = None
            weighted_residual_values = residual
            scale = 1.0
        elif weights_are_uniform is True or uniform_weight is not None:
            raw_scale = float(weight[0] if uniform_weight is None else uniform_weight)
            scale = raw_scale if (math.isfinite(raw_scale) and raw_scale > 0.0) else 0.0
            row_weight = None
            weighted_residual_values = (
                np.zeros_like(residual)
                if scale == 0.0
                else (residual if scale == 1.0 else residual * scale)
            )
        else:
            if weights_are_uniform is None and weight.size:
                first_weight = float(weight[0])
                if np.all(weight == first_weight):
                    scale = first_weight if (math.isfinite(first_weight) and first_weight > 0.0) else 0.0
                    row_weight = None
                    weighted_residual_values = (
                        np.zeros_like(residual)
                        if scale == 0.0
                        else (residual if scale == 1.0 else residual * scale)
                    )
                else:
                    scale = 1.0
                    row_weight = np.where(np.isfinite(weight) & (weight > 0.0), weight, 0.0)
                    if weighted_residual is None:
                        safe_res = np.where(row_weight > 0.0, residual, 0.0)
                        weighted_residual_values = row_weight * safe_res
                    else:
                        weighted_residual_values = np.where(row_weight > 0.0, weighted_residual, 0.0)
            else:
                scale = 1.0
                row_weight = np.where(np.isfinite(weight) & (weight > 0.0), weight, 0.0)
                if weighted_residual is None:
                    safe_res = np.where(row_weight > 0.0, residual, 0.0)
                    weighted_residual_values = row_weight * safe_res
                else:
                    weighted_residual_values = np.where(row_weight > 0.0, weighted_residual, 0.0)

        if row_weight is None and scale == 0.0:
            # 零权直返零阵与零右端，杜绝 0.0 * Inf 产生 NaN 污染增益系统
            gain_data = np.zeros(self.gain_nnz, dtype=np.float64)
            rhs = np.zeros(self.shape[1], dtype=np.float64)
        else:
            if self.pair_slot.size:
                if row_weight is not None:
                    pw = row_weight[self.pair_rows]
                    pw_pos = pw > 0.0
                    lv = np.where(pw_pos, data[self.pair_left_pos], 0.0)
                    rv = np.where(pw_pos, data[self.pair_right_pos], 0.0)
                    gain_values = (lv * rv) * pw
                else:
                    gain_values = data[self.pair_left_pos] * data[self.pair_right_pos]
                    if scale != 1.0:
                        gain_values = gain_values * scale
                gain_data = np.bincount(
                    self.pair_slot,
                    weights=gain_values,
                    minlength=self.gain_nnz,
                ).astype(np.float64, copy=False)
            else:
                gain_data = np.array([], dtype=np.float64)

            if data.size:
                if row_weight is not None:
                    h_pos = row_weight[self.h_rows] > 0.0
                    rhs_weights = np.where(h_pos, data, 0.0) * np.where(h_pos, weighted_residual_values[self.h_rows], 0.0)
                else:
                    rhs_weights = data * weighted_residual_values[self.h_rows]
            else:
                rhs_weights = np.array([], dtype=np.float64)
            rhs = np.bincount(self.h_cols, weights=rhs_weights, minlength=self.shape[1]).astype(np.float64, copy=False)
        gain = SP_CSC_MATRIX(
            (gain_data, self.gain_indices, self.gain_indptr),
            shape=self.gain_shape,
            copy=False,
        )
        if gain.shape[0] <= dense_gain_limit:
            return gain.toarray(), rhs
        return gain, rhs


class LowerNormalEquationCscPlan:
    """Solver-ready lower-CSC assembly plan for repeated ``H.T W H`` builds.

    The plan owns the CSC ``indptr``/``indices`` and a reusable ``data`` buffer.
    Iterations refresh only numeric values for the lower triangle; they do not
    build the full normal matrix, call ``tril()``, or expand into a cached
    structural pattern.
    """

    def __init__(
        self,
        *,
        shape: Tuple[int, int],
        h_indptr: np.ndarray,
        h_indices: np.ndarray,
        h_rows: np.ndarray,
        h_cols: np.ndarray,
        pair_left_pos: np.ndarray,
        pair_right_pos: np.ndarray,
        pair_rows: np.ndarray,
        pair_slot: np.ndarray,
        gain_indptr: np.ndarray,
        gain_indices: np.ndarray,
    ):
        self.shape = tuple(int(item) for item in shape)
        self.h_indptr = np.asarray(h_indptr, dtype=np.int32)
        self.h_indices = np.asarray(h_indices, dtype=np.int32)
        self.h_rows = np.asarray(h_rows, dtype=np.int32)
        self.h_cols = np.asarray(h_cols, dtype=np.int32)
        self.pair_left_pos = np.asarray(pair_left_pos, dtype=np.int32)
        self.pair_right_pos = np.asarray(pair_right_pos, dtype=np.int32)
        self.pair_rows = np.asarray(pair_rows, dtype=np.int32)
        self.pair_slot = np.asarray(pair_slot, dtype=np.int32)
        self.gain_indptr = np.asarray(gain_indptr, dtype=np.int32)
        self.gain_indices = np.asarray(gain_indices, dtype=np.int32)
        self.gain_shape = (self.shape[1], self.shape[1])
        self.gain_nnz = int(self.gain_indices.size)
        self.gain_data = np.zeros(self.gain_nnz, dtype=np.float64)
        self.rhs = np.zeros(self.shape[1], dtype=np.float64)
        self._pair_values = np.empty(int(self.pair_slot.size), dtype=np.float64)
        self._rhs_values = np.empty(int(self.h_cols.size), dtype=np.float64)
        self._fixed_pair_weight = None
        self._fixed_h_weight = None
        self.gain = SP_CSC_MATRIX(
            (self.gain_data, self.gain_indices, self.gain_indptr),
            shape=self.gain_shape,
            copy=False,
        )
        self.pair_count = int(self.pair_slot.size)

    @classmethod
    def from_jacobian(cls, H) -> "LowerNormalEquationCscPlan":
        if not is_sparse_matrix(H):
            raise TypeError("LowerNormalEquationCscPlan requires a sparse Jacobian")
        H_csr = H if getattr(H, "format", None) == "csr" else H.tocsr()
        if not H_csr.has_canonical_format:
            H_csr = H_csr.copy()
            H_csr.sum_duplicates()
            H_csr.sort_indices()
        elif not H_csr.has_sorted_indices:
            H_csr = H_csr.copy()
            H_csr.sort_indices()
        indptr = H_csr.indptr.astype(np.int32, copy=True)
        indices = H_csr.indices.astype(np.int32, copy=True)
        indptr.flags.writeable = False
        indices.flags.writeable = False
        counts = np.diff(indptr).astype(np.int32, copy=False)
        h_rows = np.repeat(np.arange(H_csr.shape[0], dtype=np.int32), counts)
        h_cols = indices.copy()
        h_rows.flags.writeable = False
        h_cols.flags.writeable = False

        pair_counts = (counts.astype(np.int64, copy=False) * (counts.astype(np.int64, copy=False) + 1)) // 2
        total_pairs = int(pair_counts.sum())
        if total_pairs:
            pair_left_pos = np.empty(total_pairs, dtype=np.int32)
            pair_right_pos = np.empty(total_pairs, dtype=np.int32)
            pair_rows = np.empty(total_pairs, dtype=np.int32)
            nonzero_rows = np.flatnonzero(counts).astype(np.int32, copy=False)
            width_order = np.argsort(counts[nonzero_rows], kind="stable")
            rows_by_width = nonzero_rows[width_order]
            widths_by_row = counts[rows_by_width]
            width_breaks = np.concatenate(
                (
                    np.array([0], dtype=np.int64),
                    np.nonzero(widths_by_row[1:] != widths_by_row[:-1])[0] + 1,
                    np.array([rows_by_width.size], dtype=np.int64),
                )
            )
            offset = 0
            for group_start, group_stop in zip(width_breaks[:-1], width_breaks[1:]):
                rows = rows_by_width[int(group_start) : int(group_stop)]
                k = int(counts[rows[0]])
                per_row_pairs = (k * (k + 1)) // 2
                out_stop = offset + int(rows.size) * per_row_pairs
                if k == 1:
                    source = indptr[rows]
                    pair_left_pos[offset:out_stop] = source
                    pair_right_pos[offset:out_stop] = source
                    pair_rows[offset:out_stop] = rows
                else:
                    lower_left, lower_right = np.tril_indices(k)
                    lower_left = lower_left.astype(np.int32, copy=False)
                    lower_right = lower_right.astype(np.int32, copy=False)
                    starts = indptr[rows]
                    pair_left_pos[offset:out_stop] = (starts[:, None] + lower_left[None, :]).ravel()
                    pair_right_pos[offset:out_stop] = (starts[:, None] + lower_right[None, :]).ravel()
                    pair_rows[offset:out_stop].reshape(rows.size, per_row_pairs)[:] = rows[:, None]
                offset = out_stop
            gain_indptr, gain_indices, pair_slot = _build_csc_gain_pattern_from_pairs(
                indices, pair_left_pos, pair_right_pos, int(H_csr.shape[1])
            )
        else:
            pair_left_pos = np.array([], dtype=np.int32)
            pair_right_pos = np.array([], dtype=np.int32)
            pair_rows = np.array([], dtype=np.int32)
            pair_slot = np.array([], dtype=np.int32)
            gain_indices = np.array([], dtype=np.int32)
            gain_indptr = np.zeros(H_csr.shape[1] + 1, dtype=np.int32)

        return cls(
            shape=H_csr.shape,
            h_indptr=indptr,
            h_indices=indices,
            h_rows=h_rows,
            h_cols=h_cols,
            pair_left_pos=pair_left_pos,
            pair_right_pos=pair_right_pos,
            pair_rows=pair_rows,
            pair_slot=pair_slot,
            gain_indptr=gain_indptr,
            gain_indices=gain_indices,
        )

    def prepare_fixed_weights(self, weight: np.ndarray) -> None:
        """Cache ``weight[pair_rows]`` for repeated fixed-weight assemblies."""
        weight = np.asarray(weight, dtype=np.float64)
        safe_weight = np.where(np.isfinite(weight) & (weight > 0.0), weight, 0.0)
        if self.pair_rows.size:
            self._fixed_pair_weight = safe_weight[self.pair_rows].copy()
        else:
            self._fixed_pair_weight = np.array([], dtype=np.float64)
        if self.h_rows.size:
            self._fixed_h_weight = safe_weight[self.h_rows].copy()
        else:
            self._fixed_h_weight = np.array([], dtype=np.float64)

    def clear_fixed_weights(self) -> None:
        self._fixed_pair_weight = None
        self._fixed_h_weight = None

    def matches(self, H) -> bool:
        return _matches_sparse_jacobian_pattern(H, self.shape, self.h_indptr, self.h_indices)

    def assemble(
        self,
        H,
        residual: np.ndarray,
        weight: np.ndarray,
        *,
        uniform_weight: Optional[float] = None,
        weights_are_uniform: Optional[bool] = None,
        weighted_residual: Optional[np.ndarray] = None,
        dense_gain_limit: int = 1000,
        assume_fixed_weights: bool = False,
        copy_rhs: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        H_csr = H if getattr(H, "format", None) == "csr" else H.tocsr()
        if not getattr(H_csr, "has_canonical_format", True):
            H_csr = H_csr.copy()
            H_csr.sum_duplicates()
        if not getattr(H_csr, "has_sorted_indices", True):
            H_csr = H_csr.copy()
            H_csr.sort_indices()
        if not self.matches(H_csr):
            raise ValueError("Jacobian sparsity pattern does not match LowerNormalEquationCscPlan")
        data = np.asarray(H_csr.data, dtype=np.float64)
        residual = np.asarray(residual, dtype=np.float64)
        weight = np.asarray(weight, dtype=np.float64)

        if weight.size == 0:
            row_weight = None
            weighted_residual_values = residual
            scale = 1.0
        elif weights_are_uniform is True or uniform_weight is not None:
            raw_scale = float(weight[0] if uniform_weight is None else uniform_weight)
            scale = raw_scale if (math.isfinite(raw_scale) and raw_scale > 0.0) else 0.0
            row_weight = None
            weighted_residual_values = (
                np.zeros_like(residual)
                if scale == 0.0
                else (residual if scale == 1.0 else residual * scale)
            )
        else:
            if weights_are_uniform is None and weight.size:
                first_weight = float(weight[0])
                if np.all(weight == first_weight):
                    scale = first_weight if (math.isfinite(first_weight) and first_weight > 0.0) else 0.0
                    row_weight = None
                    weighted_residual_values = (
                        np.zeros_like(residual)
                        if scale == 0.0
                        else (residual if scale == 1.0 else residual * scale)
                    )
                else:
                    scale = 1.0
                    row_weight = np.where(np.isfinite(weight) & (weight > 0.0), weight, 0.0)
                    weighted_residual_values = None if (assume_fixed_weights and weighted_residual is None) else (
                        (row_weight * np.where(row_weight > 0.0, residual, 0.0))
                        if weighted_residual is None
                        else np.where(row_weight > 0.0, weighted_residual, 0.0)
                    )
            else:
                scale = 1.0
                row_weight = np.where(np.isfinite(weight) & (weight > 0.0), weight, 0.0)
                weighted_residual_values = None if (assume_fixed_weights and weighted_residual is None) else (
                    (row_weight * np.where(row_weight > 0.0, residual, 0.0))
                    if weighted_residual is None
                    else np.where(row_weight > 0.0, weighted_residual, 0.0)
                )

        if row_weight is None and scale == 0.0:
            # 零权直返零阵与零右端，杜绝 0.0 * Inf 产生 NaN 污染增益系统
            self.gain_data.fill(0.0)
            self.rhs.fill(0.0)
        else:
            if self.pair_slot.size:
                if row_weight is not None:
                    if assume_fixed_weights:
                        if self._fixed_pair_weight is None or self._fixed_pair_weight.shape[0] != self.pair_rows.size:
                            self.prepare_fixed_weights(row_weight)
                        pw_eff = self._fixed_pair_weight
                    else:
                        pw_eff = row_weight[self.pair_rows]
                    pw_pos = pw_eff > 0.0
                    lv = np.where(pw_pos, data[self.pair_left_pos], 0.0)
                    rv = np.where(pw_pos, data[self.pair_right_pos], 0.0)
                    np.multiply(lv, rv, out=self._pair_values)
                    np.multiply(self._pair_values, pw_eff, out=self._pair_values)
                else:
                    np.multiply(data[self.pair_left_pos], data[self.pair_right_pos], out=self._pair_values)
                    if scale != 1.0:
                        self._pair_values *= scale
                self.gain_data[:] = np.bincount(
                    self.pair_slot,
                    weights=self._pair_values,
                    minlength=self.gain_nnz,
                )
            else:
                self.gain_data.fill(0.0)

            if data.size:
                if weighted_residual_values is None and row_weight is not None and assume_fixed_weights:
                    if self._fixed_h_weight is None or self._fixed_h_weight.shape[0] != self.h_rows.size:
                        self.prepare_fixed_weights(row_weight)
                    # 按缓存的 _fixed_h_weight 统一屏蔽零权行（含 H 与残差），杜绝 0.0 * Inf = NaN
                    fh_pos = self._fixed_h_weight > 0.0
                    safe_h_data = np.where(fh_pos, data, 0.0)
                    safe_h_res = np.where(fh_pos, residual[self.h_rows], 0.0)
                    np.multiply(safe_h_data, safe_h_res, out=self._rhs_values)
                    np.multiply(self._rhs_values, self._fixed_h_weight, out=self._rhs_values)
                elif row_weight is not None:
                    hw_pos = row_weight[self.h_rows] > 0.0
                    safe_h_data = np.where(hw_pos, data, 0.0)
                    safe_h_wr = np.where(hw_pos, weighted_residual_values[self.h_rows], 0.0)
                    np.multiply(safe_h_data, safe_h_wr, out=self._rhs_values)
                else:
                    np.multiply(data, weighted_residual_values[self.h_rows], out=self._rhs_values)
                self.rhs[:] = np.bincount(
                    self.h_cols,
                    weights=self._rhs_values,
                    minlength=self.shape[1],
                )
            else:
                self.rhs.fill(0.0)
        rhs = self.rhs.copy() if copy_rhs else self.rhs
        if self.gain.shape[0] <= dense_gain_limit:
            return full_normal_equation_from_lower(self.gain).toarray(), rhs
        return self.gain, rhs


class CholmodAAtNormalEquationPlan:
    """Prototype CHOLMOD ``A A.T`` plan for ``H.T W H`` normal equations.

    ``A`` is the weighted transpose of the measurement Jacobian:
    ``A = H.T * sqrt(W)``.  CHOLMOD's AAt factorization then solves the same
    system as ``H.T W H`` without explicitly assembling the lower normal CSC.
    The plan keeps the transposed CSC structure fixed and refreshes only data.
    """

    def __init__(
        self,
        *,
        shape: Tuple[int, int],
        h_indptr: np.ndarray,
        h_indices: np.ndarray,
        h_rows: np.ndarray,
        h_cols: np.ndarray,
    ):
        self.shape = tuple(int(item) for item in shape)
        self.h_indptr = np.array(h_indptr, dtype=np.int32, copy=True)
        self.h_indices = np.array(h_indices, dtype=np.int32, copy=True)
        # 设为只读不可变，直接激活 mkl_pardiso._cached_a_pattern_matches O(1) 身份短路
        self.h_indptr.flags.writeable = False
        self.h_indices.flags.writeable = False
        self.h_rows = np.asarray(h_rows, dtype=np.int32)
        self.h_cols = np.asarray(h_cols, dtype=np.int32)
        self.a_indptr = self.h_indptr
        self.a_indices = self.h_indices
        self.a_shape = (self.shape[1], self.shape[0])
        self.a_data = np.zeros(int(self.h_indices.size), dtype=np.float64)
        self.rhs = np.zeros(self.shape[1], dtype=np.float64)
        self._rhs_values = np.empty(int(self.h_cols.size), dtype=np.float64)
        self._sqrt_weighted_residual = np.empty(self.shape[0], dtype=np.float64)
        self._fixed_sqrt_weight = None
        self._fixed_sqrt_row_weight = None
        self._dyn_weight_snapshot = None
        self._dyn_sqrt_row_weight = None
        self._dyn_sqrt_weight = None
        self._last_h_data = np.empty(int(self.h_indices.size), dtype=np.float64)
        self._last_a_uniform_scale = None
        self._last_a_row_weight = None
        self._a_uses_fixed_weights = False
        self._fixed_weight_snapshot = None
        self._assembly_version = 0
        self.A = build_canonical_csc_fast(
            self.a_data,
            self.a_indices,
            self.a_indptr,
            self.a_shape,
            has_sorted_indices=True,
            has_canonical_format=True,
        )
        self.A._aat_assembly_version = _next_aat_assembly_version()

    @classmethod
    def from_jacobian(cls, H) -> "CholmodAAtNormalEquationPlan":
        if not is_sparse_matrix(H):
            raise TypeError("CholmodAAtNormalEquationPlan requires a sparse Jacobian")
        H_csr = H if getattr(H, "format", None) == "csr" else H.tocsr()
        if not H_csr.has_canonical_format:
            H_csr = H_csr.copy()
            H_csr.sum_duplicates()
            H_csr.sort_indices()
        elif not H_csr.has_sorted_indices:
            H_csr = H_csr.copy()
            H_csr.sort_indices()
        indptr = H_csr.indptr.astype(np.int32, copy=True)
        indices = H_csr.indices.astype(np.int32, copy=True)
        indptr.flags.writeable = False
        indices.flags.writeable = False
        counts = np.diff(indptr).astype(np.int32, copy=False)
        h_rows = np.repeat(np.arange(H_csr.shape[0], dtype=np.int32), counts)
        h_cols = indices.copy()
        h_rows.flags.writeable = False
        h_cols.flags.writeable = False
        return cls(
            shape=H_csr.shape,
            h_indptr=indptr,
            h_indices=indices,
            h_rows=h_rows,
            h_cols=h_cols,
        )

    @staticmethod
    def _clean_nonneg_weight(weight: np.ndarray) -> np.ndarray:
        w = np.asarray(weight, dtype=np.float64)
        return np.where(np.isfinite(w) & (w > 0.0), w, 0.0)

    @staticmethod
    def _clean_nonneg_scalar(val: float) -> float:
        f = float(val)
        return f if (math.isfinite(f) and f > 0.0) else 0.0

    def prepare_fixed_weights(self, weight: np.ndarray) -> None:
        w_clean = self._clean_nonneg_weight(weight)
        self._fixed_weight_snapshot = w_clean.copy()
        self._fixed_sqrt_row_weight = np.sqrt(w_clean).astype(np.float64, copy=True)
        if self.h_rows.size:
            self._fixed_sqrt_weight = self._fixed_sqrt_row_weight[self.h_rows].astype(np.float64, copy=True)
        else:
            self._fixed_sqrt_weight = np.array([], dtype=np.float64)

    def clear_fixed_weights(self) -> None:
        self._fixed_weight_snapshot = None
        self._fixed_sqrt_weight = None
        self._fixed_sqrt_row_weight = None
        self._a_uses_fixed_weights = False
        self._dyn_weight_snapshot = None
        self._dyn_sqrt_row_weight = None
        self._dyn_sqrt_weight = None

    def matches(self, H) -> bool:
        return _matches_sparse_jacobian_pattern(H, self.shape, self.h_indptr, self.h_indices)

    def assemble(
        self,
        H,
        residual: np.ndarray,
        weight: np.ndarray,
        *,
        uniform_weight: Optional[float] = None,
        weights_are_uniform: Optional[bool] = None,
        weighted_residual: Optional[np.ndarray] = None,
        assume_fixed_weights: bool = False,
        copy_rhs: bool = False,
        assume_pattern_matches: bool = False,
    ):
        H_csr = H if getattr(H, "format", None) == "csr" else H.tocsr()
        if not H_csr.has_canonical_format:
            H_csr = H_csr.copy()
            H_csr.sum_duplicates()
            H_csr.sort_indices()
        elif not H_csr.has_sorted_indices:
            H_csr = H_csr.copy()
            H_csr.sort_indices()
        if not assume_pattern_matches and not self.matches(H_csr):
            raise ValueError("Jacobian sparse pattern does not match the AAt plan")

        data = np.asarray(H_csr.data, dtype=np.float64)
        residual = np.asarray(residual, dtype=np.float64)
        weight = np.asarray(weight, dtype=np.float64)

        if weight.size == 0:
            row_weight = None
            sqrt_scale = 1.0
            weighted_residual_values = residual
        elif weights_are_uniform is True or uniform_weight is not None:
            scale = self._clean_nonneg_scalar(weight[0] if uniform_weight is None else uniform_weight)
            row_weight = None
            sqrt_scale = math.sqrt(scale)
            weighted_residual_values = (
                np.zeros_like(residual)
                if scale == 0.0
                else (residual if scale == 1.0 else residual * scale)
            )
        else:
            if weights_are_uniform is None and weight.size:
                raw_w0 = float(weight[0])
                if math.isfinite(raw_w0) and np.all(weight == raw_w0):
                    first_weight = self._clean_nonneg_scalar(raw_w0)
                    row_weight = None
                    sqrt_scale = math.sqrt(first_weight)
                    weighted_residual_values = (
                        np.zeros_like(residual)
                        if first_weight == 0.0
                        else (residual if first_weight == 1.0 else residual * first_weight)
                    )
                else:
                    row_weight = self._clean_nonneg_weight(weight)
                    sqrt_scale = 1.0
                    weighted_residual_values = None if (assume_fixed_weights and weighted_residual is None) else (
                        (row_weight * np.where(row_weight > 0.0, residual, 0.0))
                        if weighted_residual is None
                        else np.where(row_weight > 0.0, weighted_residual, 0.0)
                    )
            else:
                row_weight = self._clean_nonneg_weight(weight)
                sqrt_scale = 1.0
                weighted_residual_values = None if (assume_fixed_weights and weighted_residual is None) else (
                    (row_weight * np.where(row_weight > 0.0, residual, 0.0))
                    if weighted_residual is None
                    else np.where(row_weight > 0.0, weighted_residual, 0.0)
                )

        if data.size:
            dyn_sqrt_row_w = None
            if self._last_h_data is None or self._last_h_data.size != data.size:
                self._last_h_data = data.copy()
            else:
                np.copyto(self._last_h_data, data)
            if row_weight is not None:
                self._last_a_uniform_scale = None
                if assume_fixed_weights:
                    if self._fixed_sqrt_weight is None or self._fixed_sqrt_weight.shape[0] != self.h_rows.size:
                        self.prepare_fixed_weights(row_weight)
                    sw_fix = self._fixed_sqrt_weight
                    if not (
                        NATIVE_SCALE_CSR_DATA_MASKED is not None
                        and IS_NATIVE_KERNELS_AVAILABLE()
                        and NATIVE_SCALE_CSR_DATA_MASKED(data, sw_fix, self.a_data)
                    ):
                        np.multiply(np.where(sw_fix > 0.0, data, 0.0), sw_fix, out=self.a_data)
                    self._last_a_row_weight = None
                    self._a_uses_fixed_weights = True
                else:
                    # 同一次 estimate() 多轮迭代期间动态权重向量不变，缓存 sqrt(w)[h_rows] 免去每步百万次开方与花式索引
                    snap_dw = self._dyn_weight_snapshot
                    dw_hit = (
                        snap_dw is not None
                        and snap_dw.shape == row_weight.shape
                        and (
                            (not row_weight.flags.writeable and snap_dw is row_weight)
                            or (
                                (row_weight.size == 0 or (snap_dw[0] == row_weight[0] and snap_dw[-1] == row_weight[-1]))
                                and np.array_equal(snap_dw, row_weight)
                            )
                        )
                    )
                    if not dw_hit:
                        self._dyn_weight_snapshot = row_weight if not row_weight.flags.writeable else row_weight.copy()
                        self._dyn_sqrt_row_weight = np.sqrt(row_weight)
                        self._dyn_sqrt_weight = self._dyn_sqrt_row_weight[self.h_rows]
                    dyn_sqrt_row_w = self._dyn_sqrt_row_weight
                    sw_dyn = self._dyn_sqrt_weight
                    if not (
                        NATIVE_SCALE_CSR_DATA_MASKED is not None
                        and IS_NATIVE_KERNELS_AVAILABLE()
                        and NATIVE_SCALE_CSR_DATA_MASKED(data, sw_dyn, self.a_data)
                    ):
                        np.multiply(np.where(sw_dyn > 0.0, data, 0.0), sw_dyn, out=self.a_data)
                    self._last_a_row_weight = self._dyn_weight_snapshot
                    self._a_uses_fixed_weights = False
            elif sqrt_scale == 0.0:
                self.a_data.fill(0.0)
                self._last_a_uniform_scale = 0.0
                self._last_a_row_weight = None
                self._a_uses_fixed_weights = False
                self.rhs.fill(0.0)
                # 全零权早退仍原地修改了 self.a_data，必须递增装配版本号，杜绝 PARDISO 与度量缓存键碰撞复用旧非零因子
                self._assembly_version = _next_aat_assembly_version()
                self.A._aat_assembly_version = self._assembly_version
                return self.A, (self.rhs.copy() if copy_rhs else self.rhs)
            elif sqrt_scale != 1.0:
                np.multiply(data, sqrt_scale, out=self.a_data)
                self._last_a_uniform_scale = float(sqrt_scale * sqrt_scale)
                self._last_a_row_weight = None
                self._a_uses_fixed_weights = False
            else:
                self.a_data[:] = data
                self._last_a_uniform_scale = 1.0
                self._last_a_row_weight = None
                self._a_uses_fixed_weights = False

            if weighted_residual_values is None and row_weight is not None and assume_fixed_weights:
                sqrt_row_weight = self._fixed_sqrt_row_weight
                if sqrt_row_weight is None or sqrt_row_weight.shape[0] != residual.shape[0]:
                    self.prepare_fixed_weights(row_weight)
                    sqrt_row_weight = self._fixed_sqrt_row_weight
                if self._sqrt_weighted_residual.shape[0] != residual.shape[0]:
                    self._sqrt_weighted_residual = np.empty(residual.shape[0], dtype=np.float64)
                safe_res_a = np.where(sqrt_row_weight > 0.0, residual, 0.0)
                np.multiply(safe_res_a, sqrt_row_weight, out=self._sqrt_weighted_residual)
                self.rhs[:] = self.A @ self._sqrt_weighted_residual
            elif dyn_sqrt_row_w is not None and weighted_residual is None:
                if self._sqrt_weighted_residual.shape[0] != residual.shape[0]:
                    self._sqrt_weighted_residual = np.empty(residual.shape[0], dtype=np.float64)
                safe_res_d = np.where(dyn_sqrt_row_w > 0.0, residual, 0.0)
                np.multiply(safe_res_d, dyn_sqrt_row_w, out=self._sqrt_weighted_residual)
                self.rhs[:] = self.A @ self._sqrt_weighted_residual
            else:
                if row_weight is not None:
                    hw_pos = row_weight[self.h_rows] > 0.0
                    np.multiply(
                        np.where(hw_pos, data, 0.0),
                        np.where(hw_pos, weighted_residual_values[self.h_rows], 0.0),
                        out=self._rhs_values,
                    )
                else:
                    np.multiply(data, weighted_residual_values[self.h_rows], out=self._rhs_values)
                self.rhs[:] = np.bincount(
                    self.h_cols,
                    weights=self._rhs_values,
                    minlength=self.shape[1],
                )
        else:
            self.a_data.fill(0.0)
            self.rhs.fill(0.0)

        self._assembly_version = _next_aat_assembly_version()
        self.A._aat_assembly_version = self._assembly_version
        rhs = self.rhs.copy() if copy_rhs else self.rhs
        return self.A, rhs

    def assemble_rhs_only(
        self,
        residual: np.ndarray,
        weight: np.ndarray,
        *,
        uniform_weight: Optional[float] = None,
        weights_are_uniform: Optional[bool] = None,
        assume_fixed_weights: bool = False,
        copy_rhs: bool = False,
    ) -> np.ndarray:
        """在冻结雅可比与 CHOLMOD 因子精修步中仅快速计算右端项 H^T W r。"""
        residual = np.asarray(residual, dtype=np.float64)
        if not self.a_data.size:
            self.rhs.fill(0.0)
            return self.rhs.copy() if copy_rhs else self.rhs
        if weights_are_uniform is True or uniform_weight is not None:
            if uniform_weight is None and int(np.asarray(weight).size) == 0:
                self.rhs.fill(0.0)
                return self.rhs.copy() if copy_rhs else self.rhs
            scale = self._clean_nonneg_scalar(weight[0] if uniform_weight is None else uniform_weight)
            if scale == 0.0:
                self.rhs.fill(0.0)
                return self.rhs.copy() if copy_rhs else self.rhs
            if (
                self._last_a_uniform_scale is not None
                and abs(scale - self._last_a_uniform_scale) <= 1e-12 * max(1.0, scale, self._last_a_uniform_scale)
            ):
                sqrt_scale = math.sqrt(scale)
                if sqrt_scale == 1.0:
                    self.rhs[:] = self.A @ residual
                else:
                    if self._sqrt_weighted_residual.shape[0] != residual.shape[0]:
                        self._sqrt_weighted_residual = np.empty(residual.shape[0], dtype=np.float64)
                    np.multiply(residual, sqrt_scale, out=self._sqrt_weighted_residual)
                    self.rhs[:] = self.A @ self._sqrt_weighted_residual
            elif self._last_h_data is not None:
                # 权重已变化，严禁与旧 A = H^T sqrt(W_old) 混乘，直接按原始 H 计算 H^T (scale * r)
                wr = scale * residual
                np.multiply(self._last_h_data, wr[self.h_rows], out=self._rhs_values)
                self.rhs[:] = np.bincount(self.h_cols, weights=self._rhs_values, minlength=self.shape[1])
            else:
                sqrt_scale = math.sqrt(scale)
                if self._sqrt_weighted_residual.shape[0] != residual.shape[0]:
                    self._sqrt_weighted_residual = np.empty(residual.shape[0], dtype=np.float64)
                np.multiply(residual, sqrt_scale, out=self._sqrt_weighted_residual)
                self.rhs[:] = self.A @ self._sqrt_weighted_residual
        else:
            w_arr = self._clean_nonneg_weight(weight)
            fixed_matches_a = (
                assume_fixed_weights
                and self._a_uses_fixed_weights
                and self._fixed_sqrt_row_weight is not None
                and self._fixed_sqrt_row_weight.shape[0] == residual.shape[0]
                and (
                    self._fixed_weight_snapshot is None
                    or (
                        self._fixed_weight_snapshot.shape == w_arr.shape
                        and np.array_equal(self._fixed_weight_snapshot, w_arr)
                    )
                )
            )
            if fixed_matches_a:
                sqrt_row_weight = self._fixed_sqrt_row_weight
                if self._sqrt_weighted_residual.shape[0] != residual.shape[0]:
                    self._sqrt_weighted_residual = np.empty(residual.shape[0], dtype=np.float64)
                safe_r_fix = np.where(sqrt_row_weight > 0.0, residual, 0.0)
                np.multiply(safe_r_fix, sqrt_row_weight, out=self._sqrt_weighted_residual)
                self.rhs[:] = self.A @ self._sqrt_weighted_residual
            elif (
                self._last_a_row_weight is not None
                and self._last_a_row_weight.shape == w_arr.shape
                and np.array_equal(self._last_a_row_weight, w_arr)
                and self._dyn_sqrt_row_weight is not None
            ):
                if self._sqrt_weighted_residual.shape[0] != residual.shape[0]:
                    self._sqrt_weighted_residual = np.empty(residual.shape[0], dtype=np.float64)
                safe_r_dyn = np.where(self._dyn_sqrt_row_weight > 0.0, residual, 0.0)
                np.multiply(safe_r_dyn, self._dyn_sqrt_row_weight, out=self._sqrt_weighted_residual)
                self.rhs[:] = self.A @ self._sqrt_weighted_residual
            elif self._last_h_data is not None:
                # 动态权重已变更：基于原始 H 精确计算 H^T (W_new * r)，避免几何平均残差污染
                wr = w_arr * np.where(w_arr > 0.0, residual, 0.0)
                wr_rows = wr[self.h_rows]
                np.multiply(np.where(wr_rows != 0.0, self._last_h_data, 0.0), wr_rows, out=self._rhs_values)
                self.rhs[:] = np.bincount(self.h_cols, weights=self._rhs_values, minlength=self.shape[1])
            else:
                sqrt_row_weight = np.sqrt(w_arr)
                if self._sqrt_weighted_residual.shape[0] != residual.shape[0]:
                    self._sqrt_weighted_residual = np.empty(residual.shape[0], dtype=np.float64)
                safe_r_fb = np.where(sqrt_row_weight > 0.0, residual, 0.0)
                np.multiply(safe_r_fb, sqrt_row_weight, out=self._sqrt_weighted_residual)
                self.rhs[:] = self.A @ self._sqrt_weighted_residual
        return self.rhs.copy() if copy_rhs else self.rhs


_SM_ENV_REF = os.environ
_SM_ENV_DATA = getattr(_SM_ENV_REF, "_data", None)
_SM_ENV_SCALED_DAMP_KEY = (
    _SM_ENV_REF.encodekey("SE_PARDISO_SCALED_DAMP")
    if (_SM_ENV_DATA is not None and hasattr(_SM_ENV_REF, "encodekey"))
    else None
)


def pardiso_scaled_damp_enabled() -> bool:
    """返回是否允许列均衡/约束感知阻尼步复用 MKL PARDISO 句柄并启用阻尼度量缓存（SE_PARDISO_SCALED_DAMP，默认开启）。"""
    if _SM_ENV_SCALED_DAMP_KEY is not None and os.environ is _SM_ENV_REF and _SM_ENV_SCALED_DAMP_KEY not in _SM_ENV_DATA:
        return True
    raw = os.environ.get("SE_PARDISO_SCALED_DAMP")
    if raw is None:
        return True
    return str(raw).strip().lower() not in ("0", "false", "off", "no")


def bdr_unconv_guard_enabled() -> bool:
    """返回是否启用 BDR 自适应门限同步与未收敛畸变态防连坐保护（SE_BDR_UNCONV_GUARD，默认开启）。"""
    raw = os.environ.get("SE_BDR_UNCONV_GUARD", "1").strip().lower()
    return raw not in ("0", "false", "off", "no")


def bdr_defer_unconv_enabled(domain: str = "electric") -> bool:
    """返回指定能域是否启用“未收敛态不做坏数据删除”策略（SE_BDR_DEFER_UNCONV，实验开关，默认关闭）。

    取值：``0``（关闭）；``1`` / ``electric``（仅电侧 AC / DC / 交直流混联）；``all``（含多能联合估计）。
    开启后：BDR 循环中当前解未收敛时不再依据未收敛残差删除量测，而是先执行无截断精确求解，
    仍不收敛则执行分桶割线凸化稳健求解；获得收敛解后才按标准化残差删除，否则停止删除。
    """
    raw = os.environ.get("SE_BDR_DEFER_UNCONV", "0").strip().lower()
    if raw in ("all",):
        return True
    if raw in ("1", "true", "on", "yes", "electric"):
        return str(domain).lower() == "electric"
    return False


class FrozenScaleMemory(dict):
    """只读 BDR 分桶尺度记忆：读取返回空记忆、写入一律忽略。

    “未收敛态不删除”模式下首次收敛时大量坏数据尚未剔除，若此时写入单调不减尺度记忆，
    会把被污染的背景尺度锁定为后续轮次门限下界，掩蔽剩余坏数据；故该模式下冻结记忆写入。
    """

    def __setitem__(self, key, value) -> None:  # noqa: D401
        return None

    def update(self, *args, **kwargs) -> None:  # noqa: D401
        return None

    def setdefault(self, key, default=None):  # noqa: D401
        return default


def new_bdr_scale_memory(domain: str = "electric") -> dict:
    """按当前策略创建 BDR 分桶尺度记忆容器（对应能域启用未收敛不删除模式时返回只读容器）。"""
    return FrozenScaleMemory() if bdr_defer_unconv_enabled(domain) else {}


def bdr_final_restart_enabled() -> bool:
    """返回是否启用 BDR 终轮平启动重解（SE_BDR_FINAL_RESTART，默认开启）。

    当 BDR 终解由割线凸化 / Huber 降权收敛且发生过删除时，在清洗后的量测集上从平启动重新执行
    稳健求解并采用其收敛解，避免终解沿用坏数据大量存在时形成的有偏局部稳健解。
    注意：原始权重目标对残留轻度坏数据有偏，不能用于两解择优。
    """
    raw = os.environ.get("SE_BDR_FINAL_RESTART", "1").strip().lower()
    return raw not in ("0", "false", "off", "no")


def bdr_defer_robust_gross_ratio() -> float:
    """未收敛不删除模式下，稳健收敛解上硬删除所需的“标准化残差 / 行门限”最小倍数（SE_BDR_DEFER_ROB_RATIO，默认 3.0）。"""
    try:
        val = float(os.environ.get("SE_BDR_DEFER_ROB_RATIO", "3.0"))
    except ValueError:
        val = 3.0
    return max(1.0, val) if math.isfinite(val) else 3.0


def filter_robust_state_gross_candidates(
    candidates: Sequence[Any],
    row_thresholds: Optional[np.ndarray],
    base_threshold: float,
) -> List[Any]:
    """在割线/Huber 稳健收敛解上仅保留明显粗差候选：``norm >= k * max(row_thr, base_thr)``。

    低冗余网络中稳健解的轻度离群（含强底噪长尾正常点与小幅坏数据）硬删除会降低冗余度、劣化状态精度，
    应交由终轮分桶割线凸化软降权处理；``k`` 由 :func:`bdr_defer_robust_gross_ratio` 给出。
    """
    k_ratio = bdr_defer_robust_gross_ratio()
    if k_ratio <= 1.0 or not candidates:
        return list(candidates)
    rt = np.asarray(row_thresholds, dtype=np.float64).ravel() if row_thresholds is not None else None
    base_t = float(base_threshold)
    out: List[Any] = []
    for it in candidates:
        rp = int(getattr(it, "row_pos", -1))
        thr_i = float(rt[rp]) if (rt is not None and 0 <= rp < rt.size and np.isfinite(rt[rp])) else base_t
        if float(it.normalized_residual) >= k_ratio * max(thr_i, base_t):
            out.append(it)
    return out


def is_aat_normal_solver_available() -> bool:
    """返回 A·A^T 稀疏正规方程快速求解器是否可用（CHOLMOD 或 MKL PARDISO 任一可用即可启用）。"""
    pref = get_linear_solver_preference()
    if pref == "scipy":
        return False
    has_pardiso = bool(
        is_mkl_pardiso_available()
        and MKLPardisoFactor is not None
        and build_upper_csr_from_aat is not None
    )
    has_cholmod = bool(CHOLMOD_ANALYZE_AAT is not None or CHOLMOD_CHOLESKY_AAT is not None)
    if pref == "pardiso":
        return has_pardiso
    if pref == "cholmod":
        return has_cholmod
    return has_cholmod or has_pardiso


def _env_nonneg_int(name: str, default: int) -> int:
    """读取非负整数环境变量；缺省、非法或负值时返回 ``default``。"""
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return int(default)
    try:
        val = int(str(raw).strip())
    except ValueError:
        return int(default)
    return val if val >= 0 else int(default)


class VersionedCholmodFactor:
    """为 sksparse.cholmod.Factor 提供单调递增数值版本号与生命周期标志的轻量代理。

    CHOLMOD 原生 Cython 扩展因子在原位 ``cholesky_inplace`` / ``cholesky_AAt_inplace`` 覆写数值后
    不带版本号，会导致快照/Woodbury/BDR 事务回滚无法感知脏因子。本代理在每次原位分解前后递增
    ``_numeric_version`` 并在失败时置 ``_factorized = False``，其余协议透明委托至底层因子。
    """

    def __init__(self, factor: Any, *, factorized: bool = False) -> None:
        self._factor = factor
        self._numeric_version = 1 if factorized else 0
        self._factorized = bool(factorized)
        self._closed = False

    def cholesky_AAt_inplace(self, *args, **kwargs):
        self._numeric_version += 1
        self._factorized = False
        out = self._factor.cholesky_AAt_inplace(*args, **kwargs)
        self._factorized = True
        self._numeric_version += 1
        return out

    def cholesky_inplace(self, *args, **kwargs):
        self._numeric_version += 1
        self._factorized = False
        out = self._factor.cholesky_inplace(*args, **kwargs)
        self._factorized = True
        self._numeric_version += 1
        return out

    def copy(self) -> "VersionedCholmodFactor":
        copied = self._factor.copy()
        wrap = VersionedCholmodFactor(copied, factorized=self._factorized)
        wrap._numeric_version = self._numeric_version
        wrap._closed = self._closed
        return wrap

    def __call__(self, *args, **kwargs):
        return self._factor(*args, **kwargs)

    def __getattr__(self, name: str):
        return getattr(self._factor, name)


class CholmodAAtNormalEquationSolver:
    """正规方程稀疏正定求解器：中大规模优先使用多线程 MKL PARDISO，小规模或无 MKL 自动回退 CHOLMOD ``A A.T`` / SciPy。"""
    # R101: 不可变默认类属性（替代高频 getattr(self, ...) 反射开销，兼容 __new__ 半初始化实例）
    _dense_col_cache_ref = None
    _fallback_solver = None
    _last_col_scale = None
    _last_damping_metric = None
    _last_scaled_fallback_factor = None
    _pardiso_factor = None

    # 无阻尼 SPD 分解失败预判：同一求解器上一次无阻尼分解失败后，至多连续预判该次数，之后强制真实重试一次。
    # 预判仅以稀疏模式为键、不感知数值变化，可能误判（真实无阻尼分解本可成功）；故采用自修正：
    # 同一求解器在同模式上发出预判后，若随后的真实无阻尼分解成功（误判被证实），即永久停止该求解器的预判。
    # 可经环境变量 SE_UNDAMPED_FAIL_PREDICT_LIMIT 调整上限（0 表示完全关闭）。
    _UNDAMPED_FAIL_PREDICT_LIMIT = _env_nonneg_int("SE_UNDAMPED_FAIL_PREDICT_LIMIT", 4)

    def __init__(
        self,
        assume_fixed_pattern: bool = False,
        ordering_method: str = "auto",
        multi_solve: bool = False,
        partition_separator_hint: Optional[np.ndarray] = None,
        two_level_factorization: bool = False,
    ):
        self._cholmod_factor = None
        self._cholmod_pattern = None
        self._cholmod_shape_nnz = None
        self._cholmod_disabled = False
        self._pardiso_factor = None
        self._pardiso_upper_pattern = None
        self._pardiso_last_a_key = None
        self._pardiso_disabled = False
        self._partition_separator_hint = partition_separator_hint
        self._partition_solver = None
        self._partition_checked_pattern_id: int = -1
        self._partition_failed: bool = False
        self._active_backend = None
        self._last_scaled_fallback_factor = None
        self._last_normal_operand = None
        self._last_factor_scaled = False
        self._last_factor_damped = False
        self._last_unscaled_diag = None
        self._last_col_scale = None
        self._dense_col_cache_sig = None
        self._dense_col_prefer_cholmod = False
        self.assume_fixed_pattern = bool(assume_fixed_pattern)
        self.ordering_method = str(ordering_method or "auto")
        self.multi_solve = bool(multi_solve)
        self.two_level_factorization = bool(two_level_factorization)
        self._fallback_solver = NormalEquationSolver(assume_fixed_pattern=assume_fixed_pattern)
        self._undamped_spd_fail_streak = 0
        self._undamped_spd_predict_count = 0
        self._undamped_spd_fail_key = None
        self._undamped_spd_predict_disabled = False
        self._scaled_metric_cache = None
        self._cm_expand_cache = None
        self._cm_crc_cache = None
        self._indptr_crc_cache = None
        self._pattern_crc_cache = None

    def clone_symbolic_pattern_only(self, *, assume_fixed_pattern: Optional[bool] = None) -> "CholmodAAtNormalEquationSolver":
        """构造一个仅继承 PARDISO 上三角符号超集模式的隔离求解器副本。

        新副本拥有完全独立的数值因子、无阻尼失败预判计数、缩放与转置子图缓存，
        在后置回补试算 / 同伦延续 / 稳健热启动回滚时保证 100% 事务隔离零污染，
        同时跳过重复的 ``A @ A^T`` 符号超集构建并命中全局 METIS 置换缓存。
        """
        clone = CholmodAAtNormalEquationSolver(
            assume_fixed_pattern=self.assume_fixed_pattern if assume_fixed_pattern is None else bool(assume_fixed_pattern),
            ordering_method=self.ordering_method,
            multi_solve=self.multi_solve,
            partition_separator_hint=self._partition_separator_hint,
            two_level_factorization=self.two_level_factorization,
        )
        pat = self._pardiso_upper_pattern
        if isinstance(pat, dict) and pat.get("ia") is not None and pat.get("ja") is not None:
            # 仅浅拷贝不可变符号超集字段，隔离可变子图缓存 last_sub_tmap / sub_tmaps 防止并发/回滚互扰
            clone._pardiso_upper_pattern = {
                k: v for k, v in pat.items() if k not in ("last_sub_tmap", "sub_tmaps")
            }
        return clone

    def _undamped_pattern_key(self, A_csc):
        """无阻尼失败预判的稀疏模式键：仅对与上次失败完全同模式的操作数预判。"""
        try:
            ip = A_csc.indptr
            idx = A_csc.indices
            shape_t = tuple(A_csc.shape)
            nnz_i = int(A_csc.nnz)
            if not ip.flags.writeable and not idx.flags.writeable:
                pc = self._pattern_crc_cache
                if pc is not None and pc[0] is ip and pc[1] is idx and pc[2] == shape_t and pc[3] == nnz_i:
                    return pc[4]
                key = (
                    shape_t,
                    nnz_i,
                    zlib.crc32(np.ascontiguousarray(ip)),
                    zlib.crc32(np.ascontiguousarray(idx)),
                )
                self._pattern_crc_cache = (ip, idx, shape_t, nnz_i, key)
                return key
            return (
                shape_t,
                nnz_i,
                zlib.crc32(np.ascontiguousarray(ip)),
                zlib.crc32(np.ascontiguousarray(idx)),
            )
        except Exception:
            return None

    def _predict_undamped_failure(self, pattern_key) -> bool:
        """判定本次同模式无阻尼分解是否直接按失败预判；命中时累加预判计数。

        仅当：未被自修正停用、上限 > 0、存在同模式真实失败记录、且本轮预判次数未达上限。
        """
        if (
            self._undamped_spd_predict_disabled
            or pattern_key is None
            or self._undamped_spd_fail_streak <= 0
            or pattern_key != self._undamped_spd_fail_key
            or self._undamped_spd_predict_count >= int(self._UNDAMPED_FAIL_PREDICT_LIMIT)
        ):
            return False
        self._undamped_spd_predict_count += 1
        return True

    def _record_undamped_spd_outcome(self, failed: bool, pattern_key=None) -> None:
        """记录一次真实执行的无阻尼 SPD 分解结果，维护同模式连续失败计数并重置预判计数。

        自修正：若此前已对同一模式发出过预判，而本次真实分解成功，说明预判为误判，永久停用本求解器的预判。
        """
        if failed and pattern_key is not None:
            same = pattern_key == self._undamped_spd_fail_key
            self._undamped_spd_fail_streak = (self._undamped_spd_fail_streak + 1) if same else 1
            self._undamped_spd_fail_key = pattern_key
        else:
            if (
                (not failed)
                and pattern_key is not None
                and self._undamped_spd_predict_count > 0
                and pattern_key == self._undamped_spd_fail_key
            ):
                self._undamped_spd_predict_disabled = True
            self._undamped_spd_fail_streak = 0
            self._undamped_spd_fail_key = None
        self._undamped_spd_predict_count = 0

    def reset_undamped_prediction_state(self) -> None:
        """清空无阻尼失败预判的全部状态（复用求解器求解语义不同的新问题时调用，等价于新建求解器）。

        仅依赖静态稀疏拓扑与只读掩码键的 ``_cm_expand_cache`` / ``_indptr_crc_cache`` 自带完整键校验，
        在此保留以避免活跃钉住集微变 1 个节点时反复重算百万级 ``np.repeat``。
        """
        self._undamped_spd_fail_streak = 0
        self._undamped_spd_predict_count = 0
        self._undamped_spd_fail_key = None
        self._undamped_spd_predict_disabled = False
        self._scaled_metric_cache = None

    def _reset_pardiso(self) -> None:
        # 仅当无外部对象（如 prev_cholmod_factor / WoodburyRemovalSolver）持有该因子时，
        # 立即将其符号核归还进程级 LRU 池供下个求解器秒借复用；否则仅解除本实例引用，待外部释放时由 __del__ 归池。
        fac = self._pardiso_factor
        self._pardiso_factor = None
        if fac is not None and hasattr(fac, "release_to_pool"):
            try:
                # 仅 fac 局部变量与 getrefcount 参数两处引用时，确认已无任何外部存活持有者
                if sys.getrefcount(fac) <= 2:
                    fac.release_to_pool()
            except Exception:
                pass
        self._pardiso_upper_pattern = None
        self._pardiso_last_a_key = None
        if self._partition_solver is not None:
            try:
                self._partition_solver.close()
            except Exception:
                pass
            self._partition_solver = None
        self._partition_checked_pattern_id = -1

    def __del__(self) -> None:
        self._reset_pardiso()

    def has_usable_backend(self) -> bool:
        """返回当前求解器实例在当前线性求解偏好下是否仍保有至少一个未禁用的快速后端（MKL PARDISO 或 CHOLMOD）。"""
        pref = get_linear_solver_preference()
        if pref == "scipy":
            return False
        pardiso_ok = bool(
            not self._pardiso_disabled
            and is_mkl_pardiso_available()
            and MKLPardisoFactor is not None
            and build_upper_csr_from_aat is not None
        )
        cholmod_ok = bool(
            not self._cholmod_disabled
            and (CHOLMOD_ANALYZE_AAT is not None or CHOLMOD_CHOLESKY_AAT is not None)
        )
        if pref == "pardiso":
            return pardiso_ok
        if pref == "cholmod":
            return cholmod_ok
        return pardiso_ok or cholmod_ok

    def _should_use_pardiso(self, n_state: int, nnz_a: int = 0, A_csc=None) -> bool:
        if self._pardiso_disabled or MKLPardisoFactor is None or build_upper_csr_from_aat is None:
            return False
        pref = get_linear_solver_preference()
        if pref in ("cholmod", "scipy"):
            return False
        if pref == "pardiso":
            return bool(is_mkl_pardiso_available())
        has_cholmod = (
            not self._cholmod_disabled
            and (CHOLMOD_ANALYZE_AAT is not None or CHOLMOD_CHOLESKY_AAT is not None)
        )
        # auto 模式：CHOLMOD 可用时，极小稀疏网（ns < 3000 且 avg_nnz < 10.5）优先 CHOLMOD AMD；
        # 若环境未安装 CHOLMOD（仅 MKL PARDISO 可用），则中等规模（ns >= 128）即可启用多线程 MKL PARDISO，
        # 避免因缺少 scikit-sparse 而被迫退化至慢速 SuperLU。
        ns = int(n_state)
        if has_cholmod:
            if ns < _PARDISO_MIN_STATE_COUNT:
                return False
            if nnz_a > 0 and ns < 3000 and (float(nnz_a) / float(ns)) < 10.5:
                return False
        else:
            if ns < 128:
                return False
        if not is_mkl_pardiso_available():
            return False
        # 星型枢纽等存在超大度稠密列（如单行注入关联数百节点）时，显式展开上三角 CSR A·A^T 会产生 O(sum(c_j^2))
        # 外积与巨大稠密团符号分析开销；此时若 CHOLMOD 可用，优先走 CHOLMOD 超节点隐式 AAt 分解（BLAS-3 SYRK）
        if (
            A_csc is not None
            and not self._cholmod_disabled
            and (CHOLMOD_ANALYZE_AAT is not None or CHOLMOD_CHOLESKY_AAT is not None)
        ):
            indptr = getattr(A_csc, "indptr", None)
            if indptr is not None and indptr.size > 1:
                sig = (
                    (int(A_csc.shape[0]), int(A_csc.shape[1]), int(A_csc.nnz))
                    if self.assume_fixed_pattern
                    else (id(indptr), int(A_csc.shape[0]), int(A_csc.shape[1]), int(A_csc.nnz))
                )
                cache_ref_ok = self.assume_fixed_pattern or (self._dense_col_cache_ref is indptr)
                if sig == self._dense_col_cache_sig and cache_ref_ok:
                    if self._dense_col_prefer_cholmod:
                        return False
                else:
                    self._dense_col_cache_ref = None if self.assume_fixed_pattern else indptr
                    col_nnz = np.diff(indptr)
                    max_col = int(col_nnz.max()) if col_nnz.size > 0 else 0
                    prefer_cholmod = False
                    if max_col >= 256:
                        prefer_cholmod = True
                    elif max_col >= 160:
                        c64 = col_nnz.astype(np.int64, copy=False)
                        aat_work = int(np.dot(c64, c64))
                        if aat_work > max(4_000_000, 500 * ns):
                            prefer_cholmod = True
                    self._dense_col_cache_sig = sig
                    self._dense_col_prefer_cholmod = prefer_cholmod
                    if prefer_cholmod:
                        return False
        return True

    @staticmethod
    def _aat_content_key(A_csc):
        """基于装配版本号生成 A_csc 内容键，避免仅靠对象地址误判。"""
        a_version = getattr(A_csc, "_aat_assembly_version", None)
        return (id(A_csc), a_version) if a_version is not None else None

    def seed_pardiso_upper_pattern(self, A_sup=None, *, upper_pattern: Optional[Dict[str, Any]] = None) -> bool:
        """用给定的结构超集 A_sup 或已有上三角模式预建 MKL PARDISO 符号因子，消除后续逐管切换引发的重复 phase=11。"""
        if not is_mkl_pardiso_available() or build_upper_csr_from_aat is None or MKLPardisoFactor is None:
            return False
        try:
            if upper_pattern is not None:
                ia = upper_pattern["ia"]
                ja = upper_pattern["ja"]
                n_state = int(ia.size) - 1
                if n_state <= 0:
                    return False
                # 浅拷贝完整模式字典（保留 shape / has_full_diag / sup_keys 等只读元数据），
                # 仅清空可变子缓存槽位避免跨求解器相互覆盖
                pat: Dict[str, Any] = dict(upper_pattern)
                pat.pop("last_sub_tmap", None)
                pat.pop("last_sub", None)
                pat.pop("a_transpose_map", None)
                pat.pop("aat_product_map", None)
                pat.pop("aat_product_map_failed", None)
            else:
                if A_sup is None or not is_sparse_matrix(A_sup):
                    return False
                A_csc = A_sup if getattr(A_sup, "format", None) == "csc" else A_sup.tocsc()
                n_state = int(A_csc.shape[0])
                if n_state <= 0:
                    return False
                ia, ja, _a, pat = build_upper_csr_from_aat(A_csc, damping=1.0, cached_pattern=self._pardiso_upper_pattern)
            self._reset_pardiso()
            self._pardiso_factor = MKLPardisoFactor(
                n_state,
                ia,
                ja,
                upper_pattern=pat,
                two_level_factorization=self.two_level_factorization,
            )
            self._pardiso_upper_pattern = pat
            self._pardiso_last_a_key = None
            return True
        except Exception:
            return False

    def _solve_sparse_pardiso(
        self,
        A_csc,
        rhs: np.ndarray,
        damping: float = 0.0,
        assume_failure: bool = False,
        content_key_override: Any = None,
        extra_v_csc=None,
        extra_v_row_scale: Optional[np.ndarray] = None,
        exact_base_diag: Optional[np.ndarray] = None,
    ):
        beta = float(damping)
        n_state = int(A_csc.shape[0])
        a_key = content_key_override if content_key_override is not None else self._aat_content_key(A_csc)
        # 同一步迭代中若 A_csc（及可选曲率项 V_curv）未重新装配、仅调整 LM 阻尼，直接原位更新对角元，免去整矩阵 A·A^T 重算
        if (
            a_key is not None
            and a_key == self._pardiso_last_a_key
            and self._pardiso_factor is not None
            and self._pardiso_factor.can_update_damping_inplace()
        ):
            self._pardiso_factor.update_damping_and_factorize(beta, aat_operand=A_csc, assume_failure=assume_failure)
            self._last_normal_operand = A_csc if extra_v_csc is None else None
            self._active_backend = "pardiso"
            return self._pardiso_factor.solve(rhs), None

        prev_pattern = self._pardiso_upper_pattern
        ia, ja, a, new_pattern = build_upper_csr_from_aat(
            A_csc,
            damping=beta,
            cached_pattern=prev_pattern,
            extra_v_csc=extra_v_csc,
            extra_v_row_scale=extra_v_row_scale,
        )
        # 优先路径：若提供物理主配分隔提示且满足大规模低边界占比 BBD 条件，启用无冲突列打包精确舒尔补
        # 多核分区并行求解器（支持分片级增量复用；含动态二阶曲率列 extra_v_csc 时走主 PARDISO 原位句柄以保持与标准路径一致）。
        if (
            extra_v_csc is None
            and not assume_failure
            and not self._partition_failed
            and self._partition_separator_hint is not None
            and ExactSchurPartitionSolver is not None
            and discover_bbd_partition is not None
            and is_partition_parallel_available()
            and ((not self.two_level_factorization) or get_partition_parallel_mode() == "on")
            and n_state >= 20000
        ):
            pat_id = id(new_pattern)
            if self._partition_solver is None and self._partition_checked_pattern_id != pat_id:
                self._partition_checked_pattern_id = pat_id
                try:
                    bbd_plan = discover_bbd_partition(
                        n_state,
                        ia,
                        ja,
                        separator_hint=self._partition_separator_hint,
                    )
                    if bbd_plan is not None:
                        self._partition_solver = ExactSchurPartitionSolver(n_state, ia, ja, bbd_plan)
                        self._pardiso_upper_pattern = new_pattern
                except Exception:
                    self._partition_solver = None
                    self._partition_failed = True
            elif self._partition_solver is not None and new_pattern is not prev_pattern:
                # 稀疏超集扩展时同步重建分区模板
                try:
                    self._partition_solver.close()
                except Exception:
                    pass
                self._partition_solver = None
                self._partition_checked_pattern_id = pat_id
                try:
                    bbd_plan = discover_bbd_partition(
                        n_state,
                        ia,
                        ja,
                        separator_hint=self._partition_separator_hint,
                    )
                    if bbd_plan is not None:
                        self._partition_solver = ExactSchurPartitionSolver(n_state, ia, ja, bbd_plan)
                        self._pardiso_upper_pattern = new_pattern
                except Exception:
                    self._partition_solver = None
                    self._partition_failed = True

            if self._partition_solver is not None:
                try:
                    self._partition_solver.factorize_upper_csr(a)
                    sol_p = self._partition_solver.solve(rhs)
                    if sol_p.size == n_state and np.all(np.isfinite(sol_p)):
                        self._pardiso_upper_pattern = new_pattern
                        self._pardiso_last_a_key = None
                        self._last_normal_operand = A_csc
                        self._active_backend = "partition_schur"
                        return sol_p, None
                except Exception:
                    # 局部子块非正定等数值异常：安全降级交由常规 MKL PARDISO / LM 阻尼处理
                    pass

        need_new_factor = (self._pardiso_factor is None) or (new_pattern is not prev_pattern)
        if need_new_factor:
            self._reset_pardiso()
            self._pardiso_factor = MKLPardisoFactor(
                n_state,
                ia,
                ja,
                upper_pattern=new_pattern,
                two_level_factorization=self.two_level_factorization,
            )
            self._pardiso_upper_pattern = new_pattern
        self._pardiso_last_a_key = None
        try:
            self._pardiso_factor.factorize_inplace(
                a,
                aat_operand=A_csc,
                damping=beta,
                assume_failure=assume_failure,
                exact_base_diag=exact_base_diag,
            )
        finally:
            # 仅当新矩阵缓冲区已实际载入（非 NaN/Inf 提前拒绝）时记录 a_key，防非有限异常后误复用上一迭代旧矩阵
            if self._pardiso_factor is not None and getattr(self._pardiso_factor, "_a", None) is not None:
                self._pardiso_last_a_key = a_key
        self._last_normal_operand = A_csc if extra_v_csc is None else None
        self._active_backend = "pardiso"
        return self._pardiso_factor.solve(rhs), None

    @staticmethod
    def _sparse_pattern(matrix) -> Tuple[Tuple[int, int], int, np.ndarray, np.ndarray]:
        csc = matrix if getattr(matrix, "format", None) == "csc" else matrix.tocsc()
        return (
            csc.shape,
            int(csc.nnz),
            csc.indptr.astype(np.int64, copy=True),
            csc.indices.astype(np.int64, copy=True),
        )

    @staticmethod
    def _same_sparse_pattern(pattern, matrix) -> bool:
        if pattern is None:
            return False
        csc = matrix if getattr(matrix, "format", None) == "csc" else matrix.tocsc()
        shape, nnz, indptr, indices = pattern
        return (
            shape == csc.shape
            and nnz == int(csc.nnz)
            and indptr.shape == csc.indptr.shape
            and indices.shape == csc.indices.shape
            and np.array_equal(indptr, csc.indptr)
            and np.array_equal(indices, csc.indices)
        )

    def _solve_sparse_cholmod_aat(self, A_csc, rhs: np.ndarray, damping: float = 0.0):
        beta = float(damping)
        if CHOLMOD_ANALYZE_AAT is not None:
            shape_nnz = (A_csc.shape, int(A_csc.nnz))
            if (
                self._cholmod_factor is None
                or self._cholmod_shape_nnz != shape_nnz
                or (not self.assume_fixed_pattern and not self._same_sparse_pattern(self._cholmod_pattern, A_csc))
            ):
                eff_ordering = (
                    SEScaleProfile.for_problem(
                        int(A_csc.shape[0]),
                        int(A_csc.shape[1]),
                        int(A_csc.nnz),
                        multi_solve=self.multi_solve,
                    ).aat_ordering_method
                    if self.ordering_method == "auto"
                    else self.ordering_method
                )
                if eff_ordering and eff_ordering != "default":
                    try:
                        raw_fac = CHOLMOD_ANALYZE_AAT(A_csc, ordering_method=eff_ordering)
                    except Exception:
                        raw_fac = CHOLMOD_ANALYZE_AAT(A_csc)
                else:
                    raw_fac = CHOLMOD_ANALYZE_AAT(A_csc)
                self._cholmod_factor = (
                    raw_fac if isinstance(raw_fac, VersionedCholmodFactor) else VersionedCholmodFactor(raw_fac)
                )
                self._cholmod_shape_nnz = shape_nnz
                if not self.assume_fixed_pattern:
                    self._cholmod_pattern = self._sparse_pattern(A_csc)
            if beta > 0.0:
                self._cholmod_factor.cholesky_AAt_inplace(A_csc, beta=beta)
            else:
                self._cholmod_factor.cholesky_AAt_inplace(A_csc)
            self._last_normal_operand = A_csc
            return self._cholmod_factor(rhs), None
        if CHOLMOD_CHOLESKY_AAT is not None:
            raw_fac = CHOLMOD_CHOLESKY_AAT(A_csc, beta=beta) if beta > 0.0 else CHOLMOD_CHOLESKY_AAT(A_csc)
            factor = (
                raw_fac
                if isinstance(raw_fac, VersionedCholmodFactor)
                else VersionedCholmodFactor(raw_fac, factorized=True)
            )
            self._cholmod_factor = factor
            self._cholmod_shape_nnz = (A_csc.shape, int(A_csc.nnz))
            if not self.assume_fixed_pattern:
                self._cholmod_pattern = self._sparse_pattern(A_csc)
            self._last_normal_operand = A_csc
            return factor(rhs), None
        raise RuntimeError("CHOLMOD AAt is not available")

    def solve(
        self,
        A,
        rhs: np.ndarray,
        return_factor_diag: bool = False,
        damping: float = 0.0,
        allow_slow_fallback: bool = True,
        auto_scale: bool = True,
        constraint_col_mask: Optional[np.ndarray] = None,
        extra_v_csc=None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if not is_sparse_matrix(A):
            raise TypeError("CholmodAAtNormalEquationSolver requires a sparse weighted transpose matrix")
        A_csc = A if getattr(A, "format", None) == "csc" else A.tocsc()
        v_csc = None
        if extra_v_csc is not None and int(getattr(extra_v_csc, "nnz", 0)) > 0:
            v_csc = extra_v_csc if getattr(extra_v_csc, "format", None) == "csc" else extra_v_csc.tocsc()
            if not getattr(v_csc, "has_canonical_format", True):
                v_csc = v_csc.copy()
                v_csc.sum_duplicates()
        # 高异构权重（法方程对角元跨度大）或存在高权等式约束行（如零注入）加阻尼时，
        # 自动切换尺度不变（且可选约束感知）的 Jacobi 列均衡 Marquardt 相对阻尼，
        # 避免高权等式行把阻尼对角放大数个数量级锁死切向步长，或对低权自由度过度压制导致慢爬。
        # 当调用方已显式完成约束感知阻尼度量列缩放（auto_scale=False）时严禁二次缩放，防止约分抵消。
        col_scale = None
        rhs_solve = rhs
        A_solve = A_csc
        known_diag_g_unscaled = None
        a_content_key = self._aat_content_key(A_csc)
        if v_csc is not None:
            a_content_key = (
                ("vvt", a_content_key, id(v_csc), id(v_csc.data), int(v_csc.nnz))
                if a_content_key is not None
                else None
            )
        scaled_pardiso_key = None
        use_pardiso_scaled_opt = pardiso_scaled_damp_enabled()
        self._last_factor_scaled = False
        self._last_factor_damped = bool(float(damping) > 0.0)
        self._last_scaled_fallback_factor = None
        self._last_unscaled_diag = None
        self._last_col_scale = None
        if auto_scale and float(damping) > 0.0 and int(A_csc.shape[0]) > 0 and A_csc.nnz > 0:
            n_st = int(A_csc.shape[0])
            cm = None
            cm_crc = None
            cm_split_cached: Optional[bool] = None
            if (
                constraint_col_mask is not None
                and int(A_csc.shape[1]) > 0
                and np.asarray(constraint_col_mask).size == int(A_csc.shape[1])
            ):
                # 保留 1D 只读 bool 原对象身份（免 .ravel() 生成新视图破坏 _cm_expand_cache 的 is 短路）
                if (
                    isinstance(constraint_col_mask, np.ndarray)
                    and constraint_col_mask.dtype == np.bool_
                    and constraint_col_mask.ndim == 1
                ):
                    cm = constraint_col_mask
                else:
                    cm = np.asarray(constraint_col_mask, dtype=bool).ravel()
                if not cm.flags.writeable and self._cm_crc_cache is not None and self._cm_crc_cache[0] is cm:
                    cm_crc = self._cm_crc_cache[1]
                    cm_split_cached = self._cm_crc_cache[2]
                else:
                    cm_crc = zlib.crc32(np.ascontiguousarray(cm))
                    if not cm.flags.writeable:
                        cm_split_cached = bool(cm.any() and not cm.all())
                        self._cm_crc_cache = (cm, cm_crc, cm_split_cached)
            metric_hit = (
                use_pardiso_scaled_opt
                and a_content_key is not None
                and self._scaled_metric_cache is not None
                and self._scaled_metric_cache[0] == a_content_key
                and self._scaled_metric_cache[1] == cm_crc
                and (
                    (cm is None and self._scaled_metric_cache[7] is None)
                    or (
                        cm is not None
                        and self._scaled_metric_cache[7] is not None
                        and cm.shape == self._scaled_metric_cache[7].shape
                        and (
                            (not cm.flags.writeable and self._scaled_metric_cache[7] is cm)
                            or bool(np.array_equal(cm, self._scaled_metric_cache[7]))
                        )
                    )
                )
            )
            if metric_hit:
                _, _, diag_g, diag_metric, diag_ratio, use_constraint_aware, cached_col_scale, _ = self._scaled_metric_cache
                known_diag_g_unscaled = diag_g
            else:
                A_diag_src = A_csc
                if not bool(getattr(A_diag_src, "has_canonical_format", False)):
                    A_diag_src = A_diag_src.copy()
                    A_diag_src.sum_duplicates()
                nnz_a = int(A_diag_src.indptr[-1])
                a_data_s = A_diag_src.data[:nnz_a]
                a_idx_s = A_diag_src.indices[:nnz_a]
                diag_v = None
                if v_csc is not None and v_csc.nnz > 0:
                    v_nnz_c = int(v_csc.indptr[-1])
                    v_d_s = v_csc.data[:v_nnz_c]
                    diag_v = np.bincount(
                        v_csc.indices[:v_nnz_c],
                        weights=v_d_s * v_d_s,
                        minlength=n_st,
                    )
                has_cm_split = (
                    cm_split_cached
                    if cm_split_cached is not None
                    else bool(cm is not None and cm.any() and not cm.all())
                )
                c_idx = None
                if has_cm_split and use_pardiso_scaled_opt:
                    # 快速路径：若 indptr 与 cm 均已只读冻结且对象身份完全命中，直接跳过全部 CRC32 扫描
                    if (
                        self._cm_expand_cache is not None
                        and not A_diag_src.indptr.flags.writeable
                        and self._cm_expand_cache[2] is A_diag_src.indptr
                        and not cm.flags.writeable
                        and self._cm_expand_cache[3] is cm
                        and self._cm_expand_cache[0][0] == tuple(A_diag_src.shape)
                        and self._cm_expand_cache[0][1] == nnz_a
                    ):
                        c_idx = self._cm_expand_cache[1]
                    else:
                        indptr_crc = None
                        if self.assume_fixed_pattern or not A_diag_src.indptr.flags.writeable:
                            ip_cache = self._indptr_crc_cache
                            # np.ndarray 不支持弱引用，改为弱引用承载它的 scipy.sparse.csc_matrix (A_diag_src)，
                            # 同时比对 id(A_diag_src.indptr) 彻底消除死缓存与 ABA 风险
                            if (
                                ip_cache is not None
                                and ip_cache[0] == id(A_diag_src.indptr)
                                and ip_cache[1] == tuple(A_diag_src.shape)
                                and ip_cache[2] == nnz_a
                                and match_weakref_or_obj(ip_cache[3], A_diag_src)
                            ):
                                indptr_crc = ip_cache[4]
                        if indptr_crc is None:
                            indptr_crc = zlib.crc32(np.ascontiguousarray(A_diag_src.indptr))
                            if self.assume_fixed_pattern or not A_diag_src.indptr.flags.writeable:
                                self._indptr_crc_cache = (
                                    id(A_diag_src.indptr),
                                    tuple(A_diag_src.shape),
                                    nnz_a,
                                    make_weakref_or_none(A_diag_src),
                                    indptr_crc,
                                )
                        indptr_sig = (
                            tuple(A_diag_src.shape),
                            nnz_a,
                            indptr_crc,
                            cm_crc,
                        )
                        if (
                            self._cm_expand_cache is not None
                            and self._cm_expand_cache[0] == indptr_sig
                            and self._cm_expand_cache[2].shape == A_diag_src.indptr.shape
                            and (
                                (not A_diag_src.indptr.flags.writeable and self._cm_expand_cache[2] is A_diag_src.indptr)
                                or bool(np.array_equal(self._cm_expand_cache[2], A_diag_src.indptr))
                            )
                            and self._cm_expand_cache[3].shape == cm.shape
                            and (
                                (not cm.flags.writeable and self._cm_expand_cache[3] is cm)
                                or bool(np.array_equal(self._cm_expand_cache[3], cm))
                            )
                        ):
                            c_idx = self._cm_expand_cache[1]
                        else:
                            c_idx = np.flatnonzero(np.repeat(cm, np.diff(A_diag_src.indptr)))
                            self._cm_expand_cache = (
                                indptr_sig,
                                c_idx,
                                A_diag_src.indptr if not A_diag_src.indptr.flags.writeable else A_diag_src.indptr.copy(),
                                cm if not cm.flags.writeable else cm.copy(),
                            )
                # 优先使用 C++17 单遍同步累加核（单遍同时产出 diag_g 与 diag_m，免 sq_data/sq_m 分配与两遍 bincount）
                diag_g = None
                diag_m = None
                want_nat_dm = bool(has_cm_split and use_pardiso_scaled_opt and c_idx is not None and c_idx.size < nnz_a)
                if NATIVE_AAT_DIAG_PAIR is not None and IS_NATIVE_KERNELS_AVAILABLE():
                    dg_buf = np.empty(n_st, dtype=np.float64)
                    dm_buf = np.empty(n_st, dtype=np.float64) if want_nat_dm else None
                    if NATIVE_AAT_DIAG_PAIR(a_idx_s, a_data_s, c_idx if want_nat_dm else None, n_st, dg_buf, dm_buf):
                        diag_g = dg_buf
                        diag_m = dm_buf
                sq_data = None
                if diag_g is None:
                    sq_data = a_data_s * a_data_s
                    diag_g = np.bincount(
                        a_idx_s,
                        weights=sq_data,
                        minlength=n_st,
                    )
                if diag_v is not None:
                    diag_g = diag_g + diag_v
                diag_metric = diag_g
                use_constraint_aware = False
                if has_cm_split:
                    if use_pardiso_scaled_opt:
                        if c_idx is not None and c_idx.size < nnz_a:
                            if diag_m is None:
                                # 仅对约束非零元置零再求 bincount：既规避大数吃小数，又免除全量 indices/data 布尔拷贝
                                if sq_data is None:
                                    sq_data = a_data_s * a_data_s
                                sq_m = sq_data.copy()
                                if c_idx.size > 0:
                                    sq_m[c_idx] = 0.0
                                diag_m = np.bincount(
                                    a_idx_s,
                                    weights=sq_m,
                                    minlength=n_st,
                                )
                            if diag_v is not None:
                                diag_m = diag_m + diag_v
                            # 全尺度不变实测曲率中位数下界：既对实测节点 100% 剔除零注入 1e5 假刚度，
                            # 又防止纯零注入/弱伪量测填补的盲节点阻尼度量坍塌 1e5 倍而失去信赖域保护
                            pos_dm = diag_m[diag_m > 1.0e-2]
                            dm_floor = (0.1 * float(np.median(pos_dm))) if pos_dm.size > 0 else 1.0
                            diag_metric = np.maximum(
                                diag_m,
                                np.maximum(np.minimum(diag_g, dm_floor), 1.0e-8 * diag_g),
                            )
                            # 当高权约束行显著抬高了正规方程对角元（约束刚度远超真实量测曲率）时激活约束感知阻尼
                            ratio_c = diag_g / np.maximum(diag_metric, 1.0e-12)
                            if float(np.max(ratio_c)) > 1.0e3:
                                use_constraint_aware = True
                    else:
                        if sq_data is None:
                            sq_data = a_data_s * a_data_s
                        col_of = np.repeat(np.arange(A_diag_src.shape[1], dtype=np.int64), np.diff(A_diag_src.indptr))
                        keep_m = ~cm[col_of]
                        if np.any(keep_m):
                            diag_m = np.bincount(
                                a_idx_s[keep_m],
                                weights=sq_data[keep_m],
                                minlength=n_st,
                            )
                            # 全尺度不变实测曲率中位数下界：既对实测节点 100% 剔除零注入 1e5 假刚度，
                            # 又防止纯零注入/弱伪量测填补的盲节点阻尼度量坍塌 1e5 倍而失去信赖域保护
                            pos_dm = diag_m[diag_m > 1.0e-2]
                            dm_floor = (0.1 * float(np.median(pos_dm))) if pos_dm.size > 0 else 1.0
                            diag_metric = np.maximum(
                                diag_m,
                                np.maximum(np.minimum(diag_g, dm_floor), 1.0e-8 * diag_g),
                            )
                            # 当高权约束行显著抬高了正规方程对角元（约束刚度远超真实量测曲率）时激活约束感知阻尼
                            ratio_c = diag_g / np.maximum(diag_metric, 1.0e-12)
                            if float(np.max(ratio_c)) > 1.0e3:
                                use_constraint_aware = True
                nz_diag = diag_g[np.isfinite(diag_g) & (diag_g > 1e-12)]
                diag_ratio = (float(nz_diag.max()) / float(nz_diag.min())) if nz_diag.size >= 2 else 1.0
                cached_col_scale = None
                known_diag_g_unscaled = diag_g
                if use_pardiso_scaled_opt and a_content_key is not None:
                    self._scaled_metric_cache = (
                        a_content_key,
                        cm_crc,
                        diag_g,
                        diag_metric,
                        diag_ratio,
                        use_constraint_aware,
                        None,
                        None if cm is None else (cm if not cm.flags.writeable else cm.copy()),
                    )
            # 仅在约束刚度主导对角元、真正极端异构权重（跨度 > 5e7）或重阻尼慢爬（跨度 > 5e5 且 damping >= 0.5）时
            # 切入 Jacobi 列均衡 Marquardt；启用 SE_PARDISO_SCALED_DAMP 时复用同一 PARDISO 句柄并严格隔离缩放键
            if use_constraint_aware or diag_ratio > 5e7 or (diag_ratio > 5e5 and float(damping) >= 0.5):
                # 优先快路径：若已持有同模式且支持原位阻尼更新的 MKL PARDISO 因子，直接解等价系统
                # (G + beta * diag(diag_metric)) dx = g，零拷贝且 100% 保留多线程 PARDISO 与符号分析
                p_fac_cur = self._pardiso_factor
                try:
                    can_pardiso_inplace = (
                        p_fac_cur is not None
                        and v_csc is None
                        and self._should_use_pardiso(int(A_csc.shape[0]), int(A_csc.nnz), A_csc)
                        and p_fac_cur.can_update_damping_inplace()
                        and self._pardiso_last_a_key is not None
                        and self._pardiso_last_a_key == a_content_key
                        and diag_ratio <= 1.0e14
                    )
                except Exception:
                    can_pardiso_inplace = False
                if can_pardiso_inplace:
                    try:
                        # 与慢路径严格一致：退化列（diag_metric <= 1e-12 或非有限）按单位度量 1.0 施加阻尼
                        safe_dm_fast = np.where(np.isfinite(diag_metric) & (diag_metric > 1.0e-12), diag_metric, 1.0)
                        diag_damp_vec = float(damping) * safe_dm_fast
                        p_fac_cur.update_diagonal_damping_and_factorize(diag_damp_vec, aat_operand=A_csc)
                        sol_p = p_fac_cur.solve(np.asarray(rhs, dtype=np.float64))
                        if sol_p.size == int(A_csc.shape[0]) and np.all(np.isfinite(sol_p)):
                            self._last_factor_scaled = True
                            self._last_unscaled_diag = diag_g
                            self._last_damping_metric = diag_metric
                            self._last_normal_operand = A_csc
                            self._active_backend = "pardiso"
                            self._last_spd_backend_failed = False
                            return sol_p, None
                    except Exception:
                        pass
                if cached_col_scale is not None:
                    col_scale = cached_col_scale
                else:
                    safe_dm = np.where(np.isfinite(diag_metric) & (diag_metric > 1e-12), diag_metric, 1.0)
                    col_scale = 1.0 / np.sqrt(safe_dm)
                    if use_pardiso_scaled_opt and a_content_key is not None and self._scaled_metric_cache is not None:
                        self._scaled_metric_cache = self._scaled_metric_cache[:6] + (col_scale, self._scaled_metric_cache[7])
                if use_pardiso_scaled_opt:
                    # 零拷贝共享 indptr/indices，优先走 C++17 单遍核免去 nnz 级花式索引临时数组
                    scaled_data = None
                    if NATIVE_SCALE_DATA_BY_INDICES is not None and IS_NATIVE_KERNELS_AVAILABLE():
                        scaled_data = NATIVE_SCALE_DATA_BY_INDICES(A_csc.indices, A_csc.data, col_scale)
                    if scaled_data is None:
                        scaled_data = A_csc.data * col_scale[A_csc.indices]
                    A_sc = build_canonical_csc_fast(
                        scaled_data,
                        A_csc.indices,
                        A_csc.indptr,
                        A_csc.shape,
                        has_sorted_indices=bool(getattr(A_csc, "has_sorted_indices", True)),
                        has_canonical_format=bool(getattr(A_csc, "has_canonical_format", True)),
                    )
                else:
                    A_sc = A_csc.copy()
                    A_sc.data = A_csc.data * col_scale[A_csc.indices]
                # 无论 SE_PARDISO_SCALED_DAMP 开关如何，只要执行列均衡就必须使用隔离键，杜绝与未缩放缓存键碰撞
                scaled_pardiso_key = ("scaled", a_content_key, cm_crc) if a_content_key is not None else object()
                A_solve = A_sc
                rhs_solve = np.asarray(rhs, dtype=np.float64) * col_scale
                self._last_factor_scaled = True
                self._last_unscaled_diag = diag_g
                self._last_damping_metric = diag_metric
                self._last_col_scale = col_scale
        pref = get_linear_solver_preference()
        has_cholmod_backend = (
            pref != "scipy"
            and not self._cholmod_disabled
            and (CHOLMOD_ANALYZE_AAT is not None or CHOLMOD_CHOLESKY_AAT is not None)
        )
        can_pardiso_scaled = (col_scale is None) or use_pardiso_scaled_opt or (not has_cholmod_backend)
        self._last_spd_backend_failed = False
        tried_spd_backend = False
        # 无阻尼 SPD 分解失败预判：同一求解器上一次真实无阻尼分解（PARDISO 与 CHOLMOD）均失败时，
        # 本次直接按失败处理：PARDISO 照常更新数值缓冲但跳过 phase=22（不释放句柄，免除随后的符号重分析），
        # CHOLMOD 按非正定处理；连续预判达到上限后强制真实重试一次，以便矩阵恢复正定后及时回到无阻尼牛顿步；
        # 强制重试若成功即证实误判，本求解器随即永久停用预判（自修正）
        undamped_spd = float(damping) <= 0.0 and col_scale is None
        need_undamped_check = bool(
            undamped_spd
            and (self._undamped_spd_fail_streak > 0 or self._undamped_spd_predict_count > 0)
        )
        undamped_key = self._undamped_pattern_key(A_solve) if need_undamped_check else None
        predict_fail = bool(need_undamped_check and self._predict_undamped_failure(undamped_key))
        eff_pardiso_key = scaled_pardiso_key if scaled_pardiso_key is not None else a_content_key
        if can_pardiso_scaled and self._should_use_pardiso(int(A_solve.shape[0]), int(A_solve.nnz), A_solve):
            tried_spd_backend = True
            exact_diag_for_pardiso = None
            if known_diag_g_unscaled is not None and float(damping) != 0.0:
                exact_diag_for_pardiso = (
                    known_diag_g_unscaled
                    if col_scale is None
                    else (known_diag_g_unscaled * (col_scale * col_scale))
                )
            try:
                sol, diag = self._solve_sparse_pardiso(
                    A_solve,
                    rhs_solve,
                    damping=damping,
                    assume_failure=predict_fail,
                    content_key_override=eff_pardiso_key,
                    extra_v_csc=v_csc,
                    extra_v_row_scale=col_scale,
                    exact_base_diag=exact_diag_for_pardiso,
                )
                if col_scale is not None:
                    sol = np.asarray(sol, dtype=np.float64) * col_scale
                    self._last_normal_operand = A_csc if v_csc is None else None
                if not np.all(np.isfinite(sol)):
                    raise RuntimeError("PARDISO produced non-finite solution")
                if need_undamped_check:
                    self._record_undamped_spd_outcome(False, undamped_key)
                return sol, diag
            except (TypeError, AttributeError):
                self._reset_pardiso()
                self._pardiso_disabled = True
            except Exception as exc:
                # 若仅是 phase=22 数值分解非正定失败，严禁销毁已缓存的 phase=11 符号分析与上三角数值缓冲，
                # 供紧随其后的加阻尼步零开销原位更新对角元并复用符号分析。
                if MKLPardisoFactorizationError is not None and isinstance(exc, MKLPardisoFactorizationError):
                    self._active_backend = None
                else:
                    self._reset_pardiso()
                    self._active_backend = None
        # 若 PARDISO 未处理且存在独立曲率列 v_csc，在回退 CHOLMOD/SuperLU 前惰性拼合为增广 CSC
        if v_csc is not None:
            from scipy.sparse import hstack as _sp_hstack_fallback
            v_fb = v_csc
            if col_scale is not None:
                v_fb = SP_CSC_MATRIX(
                    (v_csc.data * col_scale[v_csc.indices], v_csc.indices, v_csc.indptr),
                    shape=v_csc.shape,
                    copy=False,
                )
            A_solve = _sp_hstack_fallback([A_solve, v_fb], format="csc")
        if has_cholmod_backend and predict_fail:
            # 预判失败：与 CHOLMOD 非正定失败路径状态一致（保留符号分析、不对外暴露因子）
            tried_spd_backend = True
            self._last_normal_operand = None
            self._active_backend = None
        elif has_cholmod_backend:
            tried_spd_backend = True
            try:
                sol, diag = self._solve_sparse_cholmod_aat(A_solve, rhs_solve, damping=damping)
                self._active_backend = "cholmod"
                if col_scale is not None:
                    sol = np.asarray(sol, dtype=np.float64) * col_scale
                    self._last_normal_operand = A_csc
                if not np.all(np.isfinite(sol)):
                    raise RuntimeError("CHOLMOD produced non-finite solution")
                if need_undamped_check:
                    self._record_undamped_spd_outcome(False, undamped_key)
                return sol, diag
            except (TypeError, AttributeError):
                # 仅在接口不兼容时禁用 CHOLMOD；数值奇异/病态仅本次回退，避免后续健康矩阵永久退化到慢速 SuperLU
                self._cholmod_factor = None
                self._cholmod_pattern = None
                self._cholmod_shape_nnz = None
                self._last_normal_operand = None
                self._active_backend = None
                self._cholmod_disabled = True
            except Exception as exc_chol:
                # 仅数值非正定失败时保留已完成的符号分析（下次同模式回退免重复 analyze，复用前仍校验模式），
                # 其余异常一律清空；失败因子不经 last_cholmod_factor 对外暴露
                if not (
                    CholmodNotPositiveDefiniteError is not None
                    and isinstance(exc_chol, CholmodNotPositiveDefiniteError)
                ):
                    self._cholmod_factor = None
                    self._cholmod_pattern = None
                    self._cholmod_shape_nnz = None
                self._last_normal_operand = None
                self._active_backend = None
        if undamped_spd and tried_spd_backend and not predict_fail:
            if undamped_key is None:
                undamped_key = self._undamped_pattern_key(A_solve)
            self._record_undamped_spd_outcome(True, undamped_key)
        if not allow_slow_fallback:
            self._active_backend = None
            self._last_spd_backend_failed = tried_spd_backend
            return np.full(np.asarray(rhs, dtype=np.float64).shape, np.nan, dtype=np.float64), None
        self._last_spd_backend_failed = tried_spd_backend
        gain = A_solve @ A_solve.T
        if float(damping) > 0.0:
            gain = gain + SP_EYE(gain.shape[0], format="csc", dtype=np.float64) * float(damping)
        # 仅在 _fallback_solver.solve 成功返回后再标记 _active_backend="fallback"，避免抛异常时残留脏后端标记
        self._active_backend = None
        sol, diag = self._fallback_solver.solve(
            gain.tocsc(),
            rhs_solve,
            return_factor_diag=return_factor_diag,
            damping=0.0,
        )
        self._active_backend = "fallback"
        if float(damping) > 0.0:
            # 将带阻尼 fallback 因子隔离保存于 _last_scaled_fallback_factor 专供 solve_with_cached_factor_scaled 复用，
            # 同时清空 _fallback_solver 活跃后端与因子句柄防止泄漏给无阻尼杠杆计算
            self._last_scaled_fallback_factor = self._fallback_solver.last_linear_factor
            self._fallback_solver._last_superlu_factor = None
            self._fallback_solver._active_backend = None
        if col_scale is not None:
            sol = np.asarray(sol, dtype=np.float64) * col_scale
        return sol, diag

    @property
    def last_cholmod_factor(self):
        """返回最近一次无阻尼未缩放成功分解的稀疏正定因子对象（PARDISO 或 CHOLMOD，供坏数据杠杆计算与 Woodbury 复用）。"""
        if self._last_factor_scaled or self._last_factor_damped:
            return None
        if (
            self._active_backend == "pardiso"
            and self._pardiso_factor is not None
            and not bool(getattr(self._pardiso_factor, "_closed", False))
            and bool(getattr(self._pardiso_factor, "_factorized", False))
        ):
            return self._pardiso_factor
        if (
            self._active_backend == "cholmod"
            and self._cholmod_factor is not None
            and bool(getattr(self._cholmod_factor, "_factorized", True))
        ):
            return self._cholmod_factor
        return None

    @property
    def last_linear_factor(self):
        """返回最近一次无阻尼精确分解的可调用线性求解因子（含 PARDISO、CHOLMOD 或 SciPy SuperLU 包装器）。"""
        fac = self.last_cholmod_factor
        if fac is not None:
            return fac
        if self._last_factor_scaled or self._last_factor_damped:
            return None
        if self._active_backend == "fallback":
            return self._fallback_solver.last_linear_factor
        return None

    def invalidate_cached_factor(self) -> None:
        """安全失效最近缓存的线性因子与求解元数据（不直接写只读属性，不销毁可复用符号结构）。"""
        self._active_backend = None
        self._last_superlu_factor = None
        self._last_scaled_fallback_factor = None
        self._last_normal_operand = None
        self._last_col_scale = None
        self._last_unscaled_diag = None
        self._last_damping_metric = None
        self._last_factor_scaled = False
        self._last_factor_damped = False
        fb = self._fallback_solver
        if fb is not None:
            if hasattr(fb, "_last_superlu_factor"):
                fb._last_superlu_factor = None
            if hasattr(fb, "_active_backend"):
                fb._active_backend = None

    def refresh_unregularized_factor(self, A_csc) -> bool:
        """在收敛点处对未缩放稀疏操作数 A_csc 原位刷新无阻尼精确因子（兼容此前曾触发列均衡缩放的情形）。"""
        if A_csc is None:
            return False
        A_op = A_csc if getattr(A_csc, "format", None) == "csc" else A_csc.tocsc()
        pref = get_linear_solver_preference()
        if (
            pref != "scipy"
            and not self._pardiso_disabled
            and self._should_use_pardiso(int(A_op.shape[0]), int(A_op.nnz), A_op)
        ):
            try:
                n_state = int(A_op.shape[0])
                a_key = self._aat_content_key(A_op)
                can_inplace_zero = (
                    not self._last_factor_scaled
                    and self._active_backend == "pardiso"
                    and a_key is not None
                    and a_key == self._pardiso_last_a_key
                    and self._pardiso_factor is not None
                    and self._pardiso_factor.can_update_damping_inplace()
                )
                if can_inplace_zero:
                    self._pardiso_factor.update_damping_and_factorize(0.0, aat_operand=A_op)
                else:
                    prev_pattern = self._pardiso_upper_pattern
                    ia, ja, a, new_pattern = build_upper_csr_from_aat(
                        A_op,
                        damping=0.0,
                        cached_pattern=prev_pattern,
                    )
                    need_new = (self._pardiso_factor is None) or (new_pattern is not prev_pattern)
                    if need_new:
                        self._reset_pardiso()
                        self._pardiso_factor = MKLPardisoFactor(
                            n_state,
                            ia,
                            ja,
                            upper_pattern=new_pattern,
                            two_level_factorization=self.two_level_factorization,
                        )
                        self._pardiso_upper_pattern = new_pattern
                    self._pardiso_last_a_key = None
                    try:
                        self._pardiso_factor.factorize_inplace(a, aat_operand=A_op, damping=0.0)
                    finally:
                        if self._pardiso_factor is not None and getattr(self._pardiso_factor, "_a", None) is not None:
                            self._pardiso_last_a_key = a_key
                self._last_normal_operand = A_op
                self._last_factor_scaled = False
                self._last_factor_damped = False
                self._last_unscaled_diag = None
                self._last_col_scale = None
                self._active_backend = "pardiso"
                return True
            except Exception:
                pass
        if (
            pref != "scipy"
            and not self._cholmod_disabled
            and (CHOLMOD_ANALYZE_AAT is not None or CHOLMOD_CHOLESKY_AAT is not None)
        ):
            try:
                shape_nnz = (A_op.shape, int(A_op.nnz))
                if (
                    self._cholmod_factor is None
                    or self._cholmod_shape_nnz != shape_nnz
                    or (not self.assume_fixed_pattern and not self._same_sparse_pattern(self._cholmod_pattern, A_op))
                ):
                    eff_ordering = (
                        SEScaleProfile.for_problem(
                            int(A_op.shape[0]),
                            int(A_op.shape[1]),
                            int(A_op.nnz),
                            multi_solve=self.multi_solve,
                        ).aat_ordering_method
                        if self.ordering_method == "auto"
                        else self.ordering_method
                    )
                    if eff_ordering and eff_ordering != "default" and CHOLMOD_ANALYZE_AAT is not None:
                        try:
                            raw_cf = CHOLMOD_ANALYZE_AAT(A_op, ordering_method=eff_ordering)
                        except Exception:
                            raw_cf = CHOLMOD_ANALYZE_AAT(A_op)
                        self._cholmod_factor = VersionedCholmodFactor(raw_cf, factorized=False)
                    elif CHOLMOD_ANALYZE_AAT is not None:
                        self._cholmod_factor = VersionedCholmodFactor(CHOLMOD_ANALYZE_AAT(A_op), factorized=False)
                    elif CHOLMOD_CHOLESKY_AAT is not None:
                        self._cholmod_factor = VersionedCholmodFactor(CHOLMOD_CHOLESKY_AAT(A_op), factorized=True)
                    self._cholmod_shape_nnz = shape_nnz
                    if not self.assume_fixed_pattern and self._cholmod_factor is not None:
                        self._cholmod_pattern = self._sparse_pattern(A_op)
                if self._cholmod_factor is not None:
                    if not isinstance(self._cholmod_factor, VersionedCholmodFactor):
                        self._cholmod_factor = VersionedCholmodFactor(self._cholmod_factor, factorized=False)
                    if CHOLMOD_ANALYZE_AAT is not None:
                        self._cholmod_factor.cholesky_AAt_inplace(A_op)
                    elif CHOLMOD_CHOLESKY_AAT is not None:
                        self._cholmod_factor = VersionedCholmodFactor(CHOLMOD_CHOLESKY_AAT(A_op), factorized=True)
                    self._last_normal_operand = A_op
                    self._last_factor_scaled = False
                    self._last_factor_damped = False
                    self._last_unscaled_diag = None
                    self._last_col_scale = None
                    self._active_backend = "cholmod"
                    return True
            except Exception:
                pass
        # 刷新无阻尼因子全部失败时清空陈旧后端/操作数引用，严禁上层误把未刷新前的旧/坏句柄当作精确因子
        self._active_backend = None
        self._last_normal_operand = None
        return False

    @property
    def last_normal_operand(self):
        """返回最近一次成功分解的稀疏加权转置操作数 A_csc（供极稀疏选元求逆按需切换 supernodal）。"""
        return self._last_normal_operand

    def unregularized_diagonal(self) -> Optional[np.ndarray]:
        """O(n) 返回最近一次分解对应的真实无阻尼对角元 diag(A·A^T)，失败返回 None。"""
        if self._last_factor_scaled and self._last_unscaled_diag is not None:
            return self._last_unscaled_diag
        if (
            self._active_backend == "pardiso"
            and self._pardiso_factor is not None
            and not bool(getattr(self._pardiso_factor, "_closed", False))
        ):
            return self._pardiso_factor.unregularized_diagonal()
        return None

    def damping_metric_diagonal(self) -> Optional[np.ndarray]:
        """返回最近一次列均衡阻尼所使用的约束感知度量对角元 diag_metric，未启用时回退真实 diag(A·A^T)。"""
        metric = self._last_damping_metric
        if self._last_factor_scaled and metric is not None:
            return metric
        return self.unregularized_diagonal()

    def solve_with_cached_factor(self, rhs: np.ndarray) -> Optional[np.ndarray]:
        """直接复用当前 PARDISO、CHOLMOD 或 SuperLU 无缩放无阻尼数值因子执行稀疏前代/回代，不重新分解。"""
        if self._last_factor_scaled or self._last_factor_damped:
            return None
        if self._active_backend == "partition_schur" and self._partition_solver is not None:
            try:
                return np.asarray(self._partition_solver.solve(rhs), dtype=np.float64)
            except Exception:
                return None
        if self._active_backend == "pardiso" and self._pardiso_factor is not None and not self._pardiso_disabled:
            try:
                return np.asarray(self._pardiso_factor.solve(rhs), dtype=np.float64)
            except Exception:
                return None
        if self._active_backend == "fallback":
            fb_fac = self._fallback_solver.last_linear_factor
            if fb_fac is not None:
                try:
                    return np.asarray(fb_fac(rhs), dtype=np.float64)
                except Exception:
                    return None
            return None
        if self._active_backend != "cholmod" or self._cholmod_factor is None or self._cholmod_disabled:
            return None
        try:
            return np.asarray(self._cholmod_factor(rhs), dtype=np.float64)
        except Exception:
            return None

    def solve_with_cached_factor_scaled(self, rhs: np.ndarray) -> Optional[np.ndarray]:
        """复用当前已分解的 PARDISO/CHOLMOD/SuperLU 因子执行稀疏回代（兼容原位阻尼与列均衡缩放）。

        当最近一次求解采用 Jacobi 列缩放 ``D_s`` 求解 ``(D_s G D_s + β I) y = D_s b`` 时，
        自动按精确共轭公式 ``x = D_s (D_s G D_s + β I)^{-1} (D_s b)`` 还原原空间解，
        使预条件 L-BFGS（P-LBFGS）在有阻尼缩放与无阻尼态下均可零额外分解地精确复用当前因子。
        """
        if (not self._last_factor_scaled) and (not self._last_factor_damped):
            return self.solve_with_cached_factor(rhs)
        rhs_arr = np.asarray(rhs, dtype=np.float64).ravel()
        cs = self._last_col_scale
        if cs is not None:
            cs = np.asarray(cs, dtype=np.float64).ravel()
            if cs.size != rhs_arr.size:
                return None
            rhs_in = rhs_arr * cs
        else:
            rhs_in = rhs_arr
        raw = None
        if self._active_backend == "partition_schur" and self._partition_solver is not None:
            try:
                raw = np.asarray(self._partition_solver.solve(rhs_in), dtype=np.float64).ravel()
            except Exception:
                return None
        elif self._active_backend == "pardiso" and self._pardiso_factor is not None and not self._pardiso_disabled:
            try:
                raw = np.asarray(self._pardiso_factor.solve(rhs_in), dtype=np.float64).ravel()
            except Exception:
                return None
        elif self._active_backend == "cholmod" and self._cholmod_factor is not None and not self._cholmod_disabled:
            try:
                raw = np.asarray(self._cholmod_factor(rhs_in), dtype=np.float64).ravel()
            except Exception:
                return None
        elif self._active_backend == "fallback":
            fb_fac = self._fallback_solver.last_linear_factor
            if fb_fac is None:
                fb_fac = self._last_scaled_fallback_factor
            if fb_fac is not None:
                try:
                    raw = np.asarray(fb_fac(rhs_in), dtype=np.float64).ravel()
                except Exception:
                    return None
        if raw is None or raw.size != rhs_arr.size:
            return None
        return (raw * cs) if cs is not None else raw


def _simplicial_selected_inverse_fast(L_csc):
    """纯单列零分配双指针 Takahashi 选元求逆（专攻极稀疏 simplicial Cholesky 因子）。"""
    n = int(L_csc.shape[0])
    if n == 0:
        return SP_CSC_MATRIX((0, 0), dtype=np.float64)
    indptr = L_csc.indptr.tolist()
    indices = L_csc.indices.tolist()
    ldata = L_csc.data.tolist()
    if len(indptr) != n + 1:
        return None
    zdata = [0.0] * len(ldata)
    z_diag = [0.0] * n
    for j in range(n - 1, -1, -1):
        s0 = indptr[j]
        e0 = indptr[j + 1]
        if s0 < 0 or e0 <= s0 or e0 > len(indices) or indices[s0] != j:
            return None
        l0 = ldata[s0]
        if (not math.isfinite(l0)) or l0 == 0.0:
            return None
        u = e0 - s0 - 1
        inv_l0 = 1.0 / l0
        inv_l0_sq = inv_l0 * inv_l0
        if u == 0:
            zdata[s0] = inv_l0_sq
            z_diag[j] = inv_l0_sq
            continue
        if u == 1:
            r1 = indices[s0 + 1]
            if r1 <= j or r1 >= n:
                return None
            l1 = ldata[s0 + 1] * inv_l0
            z21 = -z_diag[r1] * l1
            z11 = inv_l0_sq - l1 * z21
            zdata[s0] = z11
            zdata[s0 + 1] = z21
            z_diag[j] = z11
            continue
        l_vec = [ldata[p] * inv_l0 for p in range(s0 + 1, e0)]
        r_vec = indices[s0 + 1 : e0]
        if r_vec[0] <= j or r_vec[-1] >= n:
            return None
        for idx_k in range(u - 1):
            if r_vec[idx_k] >= r_vec[idx_k + 1]:
                return None
        z_vec = [0.0] * u
        for a in range(u):
            col_r = r_vec[a]
            la = l_vec[a]
            z_vec[a] -= z_diag[col_r] * la
            if a + 1 < u:
                p = indptr[col_r] + 1
                te = indptr[col_r + 1]
                acc_a = 0.0
                for b in range(a + 1, u):
                    rb = r_vec[b]
                    while p < te and indices[p] < rb:
                        p += 1
                    if p >= te or indices[p] != rb:
                        # 违反 Cholesky 填充闭包性：缺少必要非零元，拒返回残缺逆矩阵交由上层回退
                        return None
                    zv = zdata[p]
                    z_vec[b] -= zv * la
                    acc_a += zv * l_vec[b]
                    p += 1
                z_vec[a] -= acc_a
        z11 = inv_l0_sq
        for a in range(u):
            za = z_vec[a]
            zdata[s0 + 1 + a] = za
            z11 -= l_vec[a] * za
        zdata[s0] = z11
        z_diag[j] = z11
    z_arr = np.asarray(zdata, dtype=np.float64)
    if z_arr.size > 0 and not np.all(np.isfinite(z_arr)):
        return None
    return SP_CSC_MATRIX((z_arr, L_csc.indices, L_csc.indptr), shape=L_csc.shape, copy=False)


def _supernodal_selected_inverse_from_cholmod(factor, *, aat_operand=None, _allow_supernodal_rebuild: bool = True):
    """基于 CHOLMOD 原生超节点 Cholesky 因子 L 执行超节点 Takahashi 选元求逆，精确计算 (P G P^T)^-1 在 L+L^T 稀疏模式上的元素。"""
    L = factor.L()
    if getattr(L, "format", None) != "csc":
        L = L.tocsc()
    if not getattr(L, "has_sorted_indices", False):
        L.sort_indices()
    n = int(L.shape[0])
    if n == 0:
        empty = SP_CSC_MATRIX((0, 0), dtype=np.float64)
        return empty, np.empty(0, dtype=np.int32)
    # 极端高填充病态图的内存安全护栏（100k AC 约 41M 非零元，60M 为安全上限）
    if int(L.nnz) > 60_000_000:
        return None, None

    indptr = L.indptr
    indices = L.indices
    ldata = L.data
    l_diag = np.asarray(L.diagonal(), dtype=np.float64)
    if l_diag.size != n or np.any(l_diag <= 0.0) or not np.all(np.isfinite(l_diag)):
        return None, None

    # 优先走 C++17 + BLAS-3 原生超节点 Takahashi 选元求逆（零外部依赖，失败或关闭时自动回退纯 Python）
    if IS_NATIVE_KERNELS_AVAILABLE() and NATIVE_SUPERNODAL_SELECTED_INVERSE is not None:
        zdata_native = NATIVE_SUPERNODAL_SELECTED_INVERSE(L)
        if zdata_native is not None:
            Z_low = SP_CSC_MATRIX((zdata_native, indices, indptr), shape=(n, n), copy=False)
            Z_low.has_sorted_indices = True
            return Z_low, factor.P()

    # 向量化识别尾部稀疏模式相同的连续列作为超节点（factor.L() 原生保留 supernodal 块结构）
    col_len = np.diff(indptr)
    is_start = np.ones(n, dtype=bool)
    if n > 1:
        same_len = (col_len[:-1] - 1) == col_len[1:]
        has_sub = col_len[1:] > 0
        cand = np.flatnonzero(same_len & has_sub) + 1
        if cand.size:
            # 必要条件：前一列的次对角行号必须等于当前列号 j，且末尾元素一致
            s_p = indptr[cand - 1]
            e_p = indptr[cand]
            e_c = indptr[cand + 1]
            first_sub = indices[s_p + 1]
            cand = cand[(first_sub == cand) & (indices[e_p - 1] == indices[e_c - 1])]
            idx_mv = memoryview(indices)
            for j in cand.tolist():
                s_prev = int(indptr[j - 1])
                e_prev = int(indptr[j])
                e_cur = int(indptr[j + 1])
                if idx_mv[s_prev + 1 : e_prev] == idx_mv[e_prev:e_cur]:
                    is_start[j] = False
    sn_starts_arr = np.flatnonzero(is_start).astype(np.int32, copy=False)
    sn_starts = sn_starts_arr.tolist()
    sn_starts.append(n)
    n_sn = len(sn_starts) - 1

    # 极稀疏高碎裂 simplicial 因子（如 20k DC 电网：n_sn/n > 0.75 且平均列长 < 15）：
    # 1) 若提供了稀疏操作数 aat_operand，临时构造一次 mode="supernodal" 因子可将选元求逆提速 2.5x~3x；
    # 2) 否则走零分配双指针 simplicial 选元求逆，消除上万次小块 NumPy 分配与搜索开销。
    avg_l_col = float(L.nnz) / float(n)
    if n >= 2000 and avg_l_col < 15.0 and n_sn > int(0.75 * n):
        if _allow_supernodal_rebuild and aat_operand is not None and CHOLMOD_ANALYZE_AAT is not None:
            try:
                A_csc = aat_operand if getattr(aat_operand, "format", None) == "csc" else aat_operand.tocsc()
                if int(A_csc.shape[0]) == n:
                    sup_fac = CHOLMOD_ANALYZE_AAT(A_csc, mode="supernodal")
                    sup_fac.cholesky_AAt_inplace(A_csc)
                    # 重建 supernodal 因子与原因子一致性校验（防止原因子携带非零阻尼/对角正则时算错逆阵）
                    probe_v = np.cos(np.arange(1, n + 1, dtype=np.float64) * 1.618033988749895)
                    sol_orig = np.asarray(factor(probe_v), dtype=np.float64).ravel()
                    sol_sup = np.asarray(sup_fac(probe_v), dtype=np.float64).ravel()
                    orig_norm = float(np.linalg.norm(sol_orig))
                    if (
                        sol_orig.size == n
                        and sol_sup.size == n
                        and np.all(np.isfinite(sol_orig))
                        and np.all(np.isfinite(sol_sup))
                        and float(np.linalg.norm(sol_sup - sol_orig)) <= 1.0e-8 * max(orig_norm, 1.0)
                    ):
                        Z_sup, P_sup = _supernodal_selected_inverse_from_cholmod(
                            sup_fac, aat_operand=None, _allow_supernodal_rebuild=False
                        )
                        if Z_sup is not None and P_sup is not None:
                            return Z_sup, P_sup
            except Exception:
                pass
        if int(L.nnz) <= 1_000_000:
            Z_simp = _simplicial_selected_inverse_fast(L)
            if Z_simp is None:
                return None, None
            P_simp = np.asarray(factor.P(), dtype=np.int32)
            return Z_simp, P_simp

    col_to_sn = np.cumsum(is_start, dtype=np.int32) - 1
    col_to_off = (np.arange(n, dtype=np.int32) - sn_starts_arr[col_to_sn]).astype(np.int32, copy=False)
    col_to_sn_list = col_to_sn.tolist()
    col_to_off_list = col_to_off.tolist()
    indptr_list = indptr.tolist()
    # 对极稀疏因子（nnz <= 1M，如 DC 电网）一次性转 Python list，避免数万个小超节点反复触发 NumPy 标量拆箱；
    # 对超大规模稠密因子（nnz > 1M，如 AC/Hybrid）跳过全量转 list 以免除大内存分配与拷贝。
    indices_list = indices.tolist() if int(indices.size) <= 1_000_000 else None
    ldata_list = ldata.tolist() if int(ldata.size) <= 1_000_000 else None

    zdata = np.empty_like(ldata)
    z_diag = np.empty(n, dtype=np.float64)
    z_blocks = [None] * n_sn
    sn_rows = [None] * n_sn
    sn_contig = [False] * n_sn
    sn_is_1d = [False] * n_sn
    sn_row0 = [0] * n_sn
    sn_row_map = [None] * n_sn

    # 仅按超节点首列统计后续子超节点引用次数，避免对全量 9M indices 调用 .tolist()
    ref_count = [0] * n_sn
    for sid in range(n_sn):
        a = sn_starts[sid]
        b = sn_starts[sid + 1]
        w = b - a
        s0 = indptr_list[a]
        e0 = indptr_list[a + 1]
        u = (e0 - s0) - w
        if u <= 0 or (w == 1 and u == 1):
            continue
        if w == 1 and u == 2:
            # w == 1, u == 2 直算分支仅需从 r1 所在超节点查 z_{r2, r1}，r1/r2 对角元直接读 z_diag
            r1_idx = indices_list[s0 + 1] if indices_list is not None else int(indices[s0 + 1])
            ref_count[col_to_sn_list[r1_idx]] += 1
            continue
        if indices_list is not None:
            prev_t = -1
            for r in indices_list[s0 + w : e0]:
                t_sid = col_to_sn_list[r]
                if t_sid != prev_t:
                    ref_count[t_sid] += 1
                    prev_t = t_sid
        elif u <= 32:
            prev_t = -1
            for r in indices[s0 + w : e0].tolist():
                t_sid = col_to_sn_list[r]
                if t_sid != prev_t:
                    ref_count[t_sid] += 1
                    prev_t = t_sid
        else:
            sub_sn = col_to_sn[indices[s0 + w : e0]]
            ref_count[int(sub_sn[0])] += 1
            chg = np.flatnonzero(sub_sn[1:] != sub_sn[:-1]) + 1
            for k in chg.tolist():
                ref_count[int(sub_sn[k])] += 1

    for sid in range(n_sn - 1, -1, -1):
        a = sn_starts[sid]
        b = sn_starts[sid + 1]
        w = b - a
        s0 = indptr_list[a]
        e0 = indptr_list[a + 1]
        rows = indices[s0:e0]
        m = e0 - s0
        u = m - w
        sn_rows[sid] = rows
        if indices_list is not None:
            r_first = indices_list[s0] if m > 0 else 0
            sn_row0[sid] = r_first
            sn_contig[sid] = m > 0 and (indices_list[e0 - 1] - r_first == m - 1)
        else:
            r_first = int(rows[0]) if m > 0 else 0
            sn_row0[sid] = r_first
            sn_contig[sid] = m > 0 and (int(rows[m - 1]) - r_first == m - 1)

        if w == 1:
            sn_is_1d[sid] = True
            l0 = ldata_list[s0] if ldata_list is not None else float(ldata[s0])
            inv_l0 = 1.0 / l0
            inv_l0_sq = inv_l0 * inv_l0
            if u == 0:
                zdata[s0] = inv_l0_sq
                z_diag[a] = inv_l0_sq
                if ref_count[sid] > 0:
                    z_blocks[sid] = zdata[s0:e0]
                continue
            if u == 1:
                r0 = indices_list[s0 + 1] if indices_list is not None else int(rows[1])
                l1 = (ldata_list[s0 + 1] if ldata_list is not None else float(ldata[s0 + 1])) * inv_l0
                z21 = -float(z_diag[r0]) * l1
                z11 = inv_l0_sq - l1 * z21
                zdata[s0] = z11
                zdata[s0 + 1] = z21
                z_diag[a] = z11
                if ref_count[sid] > 0:
                    z_blocks[sid] = zdata[s0:e0]
                continue
            if u == 2:
                if indices_list is not None:
                    r1 = indices_list[s0 + 1]
                    r2 = indices_list[s0 + 2]
                    l1 = ldata_list[s0 + 1] * inv_l0
                    l2 = ldata_list[s0 + 2] * inv_l0
                else:
                    r1 = int(rows[1])
                    r2 = int(rows[2])
                    l1 = float(ldata[s0 + 1]) * inv_l0
                    l2 = float(ldata[s0 + 2]) * inv_l0
                t_sid = col_to_sn_list[r1]
                t_Z = z_blocks[t_sid]
                t_rows = sn_rows[t_sid]
                if t_Z is None or t_rows is None:
                    return None, None
                r0_t = sn_row0[t_sid]
                if sn_contig[t_sid] or r2 < sn_starts[t_sid + 1]:
                    pos2 = r2 - r0_t
                else:
                    row_map = sn_row_map[t_sid]
                    if row_map is None:
                        if ref_count[t_sid] >= 2:
                            span = int(t_rows[-1]) - r0_t + 1
                            row_map = np.full(span, -1, dtype=np.int32)
                            row_map[t_rows - r0_t] = np.arange(t_rows.size, dtype=np.int32)
                            sn_row_map[t_sid] = row_map
                            off2 = r2 - r0_t
                            pos2 = int(row_map[off2]) if 0 <= off2 < row_map.size else -1
                        else:
                            pos2 = int(t_rows.searchsorted(r2))
                    else:
                        off2 = r2 - r0_t
                        pos2 = int(row_map[off2]) if 0 <= off2 < row_map.size else -1
                if pos2 < 0 or pos2 >= t_rows.size or int(t_rows[pos2]) != int(r2):
                    return None, None
                if sn_is_1d[t_sid]:
                    z21_off = float(t_Z[pos2])
                else:
                    z21_off = float(t_Z[pos2, col_to_off_list[r1]])
                rem_ref = ref_count[t_sid] - 1
                ref_count[t_sid] = rem_ref
                if rem_ref == 0:
                    sn_row_map[t_sid] = None
                    z_blocks[t_sid] = None
                    sn_rows[t_sid] = None
                z_r1 = float(z_diag[r1])
                z_r2 = float(z_diag[r2])
                z21_0 = -(z_r1 * l1 + z21_off * l2)
                z21_1 = -(z21_off * l1 + z_r2 * l2)
                z11 = inv_l0_sq - (l1 * z21_0 + l2 * z21_1)
                zdata[s0] = z11
                zdata[s0 + 1] = z21_0
                zdata[s0 + 2] = z21_1
                z_diag[a] = z11
                if ref_count[sid] > 0:
                    z_blocks[sid] = zdata[s0:e0]
                continue
            l_21 = ldata[s0 + 1 : e0] * inv_l0
            upd_rows = rows[1:]
            if u <= 32:
                upd_rows_list = upd_rows.tolist()
                u_sn_list = [col_to_sn_list[r] for r in upd_rows_list]
                bounds = [0]
                prev_s = u_sn_list[0]
                for idx_u in range(1, u):
                    cur_s = u_sn_list[idx_u]
                    if cur_s != prev_s:
                        bounds.append(idx_u)
                        prev_s = cur_s
                bounds.append(u)
                last_upd_row = upd_rows_list[u - 1]
                u_sn_get = u_sn_list
                upd_get = upd_rows_list
            else:
                u_sn = col_to_sn[upd_rows]
                chg = np.flatnonzero(u_sn[1:] != u_sn[:-1]) + 1
                bounds = [0] + chg.tolist() + [u]
                last_upd_row = int(upd_rows[u - 1])
                u_sn_get = u_sn
                upd_get = upd_rows
            z_21 = np.zeros(u, dtype=np.float64)
            for bi in range(len(bounds) - 1):
                rs = bounds[bi]
                re = bounds[bi + 1]
                target_sid = int(u_sn_get[rs])
                t_rows = sn_rows[target_sid]
                t_Z = z_blocks[target_sid]
                if t_Z is None or t_rows is None or t_rows.size == 0:
                    return None, None
                r0_t = sn_row0[target_sid]
                first_q = int(upd_get[rs])
                exact_match = (
                    (u - rs) == t_rows.size
                    and first_q == r0_t
                    and int(upd_get[u - 1]) == int(t_rows[-1])
                )
                if not exact_match:
                    query = upd_rows[rs:]
                    if sn_contig[target_sid] or last_upd_row < sn_starts[target_sid + 1]:
                        r_pos = query - r0_t
                    else:
                        row_map = sn_row_map[target_sid]
                        if row_map is None:
                            if ref_count[target_sid] >= 2:
                                span = int(t_rows[-1]) - r0_t + 1
                                row_map = np.full(span, -1, dtype=np.int32)
                                row_map[t_rows - r0_t] = np.arange(t_rows.size, dtype=np.int32)
                                sn_row_map[target_sid] = row_map
                                q_off = query - r0_t
                                if np.any((q_off < 0) | (q_off >= row_map.size)):
                                    return None, None
                                r_pos = row_map[q_off]
                            else:
                                r_pos = t_rows.searchsorted(query)
                        else:
                            q_off = query - r0_t
                            if np.any((q_off < 0) | (q_off >= row_map.size)):
                                return None, None
                            r_pos = row_map[q_off]
                    if np.any((r_pos < 0) | (r_pos >= t_rows.size)) or not np.array_equal(t_rows[r_pos], query):
                        return None, None
                if sn_is_1d[target_sid]:
                    col_vec = t_Z if exact_match else t_Z[r_pos]
                    z_21[rs:] -= col_vec * float(l_21[rs])
                    if rs + 1 < u:
                        z_21[rs] -= float(np.dot(col_vec[1:], l_21[rs + 1 :]))
                elif re == rs + 1:
                    c0 = col_to_off_list[first_q]
                    col_vec = t_Z[:, c0] if exact_match else t_Z[r_pos, c0]
                    z_21[rs:] -= col_vec * float(l_21[rs])
                    if rs + 1 < u:
                        z_21[rs] -= float(np.dot(col_vec[1:], l_21[rs + 1 :]))
                else:
                    c0 = col_to_off_list[first_q]
                    c1 = col_to_off_list[int(upd_get[re - 1])] + 1
                    if c1 - c0 == re - rs:
                        sub = t_Z[:, c0:c1] if exact_match else t_Z[r_pos, c0:c1]
                    else:
                        t_cols = col_to_off[upd_rows[rs:re]]
                        sub = t_Z[:, t_cols] if exact_match else t_Z[r_pos[:, None], t_cols]
                    z_21[rs:] -= sub @ l_21[rs:re]
                    if re < u:
                        z_21[rs:re] -= sub[re - rs :, :].T @ l_21[re:]
                rem_ref = ref_count[target_sid] - 1
                ref_count[target_sid] = rem_ref
                if rem_ref == 0:
                    sn_row_map[target_sid] = None
                    z_blocks[target_sid] = None
                    sn_rows[target_sid] = None
            z11 = inv_l0_sq - float(np.dot(l_21, z_21))
            zdata[s0] = z11
            zdata[s0 + 1 : e0] = z_21
            z_diag[a] = z11
            if ref_count[sid] > 0:
                z_blocks[sid] = zdata[s0:e0]
            continue

        L_blk = np.zeros((m, w), dtype=np.float64)
        for col_off in range(w):
            cs = indptr_list[a + col_off]
            ce = indptr_list[a + col_off + 1]
            L_blk[col_off:, col_off] = ldata[cs:ce]
        L_11 = L_blk[:w, :]
        L_21 = L_blk[w:, :]
        # 小超节点直接用解析公式求下三角逆，较大超节点调用 LAPACK dtrtri 绕过 SciPy 包装开销
        if w == 2:
            d0 = 1.0 / L_11[0, 0]
            d1 = 1.0 / L_11[1, 1]
            L11_inv = np.array([[d0, 0.0], [-L_11[1, 0] * d0 * d1, d1]], dtype=np.float64)
        elif w == 3:
            d0 = 1.0 / L_11[0, 0]
            d1 = 1.0 / L_11[1, 1]
            d2 = 1.0 / L_11[2, 2]
            l10 = -L_11[1, 0] * d0 * d1
            l21 = -L_11[2, 1] * d1 * d2
            l20 = -(L_11[2, 0] * d0 + L_11[2, 1] * l10) * d2
            L11_inv = np.array(
                [
                    [d0, 0.0, 0.0],
                    [l10, d1, 0.0],
                    [l20, l21, d2],
                ],
                dtype=np.float64,
            )
        else:
            # L_11 严格上三角已由 L_blk 零初始化，DTRTRI 仅写入下三角，无需再调用 np.tril
            inv_raw, info = DTRTRI(L_11, lower=1, unitdiag=0, overwrite_c=0)
            if info == 0:
                L11_inv = inv_raw
            else:
                L11_inv = SOLVE_TRIANGULAR(
                    L_11,
                    np.eye(w, dtype=np.float64),
                    lower=True,
                    unit_diagonal=False,
                    check_finite=False,
                )
        Z_blk = np.empty((m, w), dtype=np.float64)
        if u > 0:
            L21_eff = L_21 @ L11_inv
            upd_rows = rows[w:]
            if u <= 32:
                upd_rows_list = upd_rows.tolist()
                u_sn_list = [col_to_sn_list[r] for r in upd_rows_list]
                bounds = [0]
                prev_s = u_sn_list[0]
                for idx_u in range(1, u):
                    cur_s = u_sn_list[idx_u]
                    if cur_s != prev_s:
                        bounds.append(idx_u)
                        prev_s = cur_s
                bounds.append(u)
                last_upd_row = upd_rows_list[u - 1]
                u_sn_get = u_sn_list
                upd_get = upd_rows_list
            else:
                u_sn = col_to_sn[upd_rows]
                chg = np.flatnonzero(u_sn[1:] != u_sn[:-1]) + 1
                bounds = [0] + chg.tolist() + [u]
                last_upd_row = int(upd_rows[u - 1])
                u_sn_get = u_sn
                upd_get = upd_rows
            # 混合策略：小超节点 (w < 16) 直接累加至 Z_21 免建 Z_22；大超节点 (w >= 16) 汇总 Z_22 走单次多线程 BLAS-3 dgemm
            use_z22 = w >= 16
            if use_z22:
                Z_22 = np.empty((u, u), dtype=np.float64)
            else:
                Z_21 = np.zeros((u, w), dtype=np.float64)
            for bi in range(len(bounds) - 1):
                rs = bounds[bi]
                re = bounds[bi + 1]
                target_sid = int(u_sn_get[rs])
                t_rows = sn_rows[target_sid]
                t_Z = z_blocks[target_sid]
                if t_Z is None or t_rows is None or t_rows.size == 0:
                    return None, None
                r0_t = sn_row0[target_sid]
                first_q = int(upd_get[rs])
                exact_match = (
                    (u - rs) == t_rows.size
                    and first_q == r0_t
                    and int(upd_get[u - 1]) == int(t_rows[-1])
                )
                if not exact_match:
                    query = upd_rows[rs:]
                    if sn_contig[target_sid] or last_upd_row < sn_starts[target_sid + 1]:
                        r_pos = query - r0_t
                    else:
                        row_map = sn_row_map[target_sid]
                        if row_map is None:
                            if ref_count[target_sid] >= 2:
                                span = int(t_rows[-1]) - r0_t + 1
                                row_map = np.full(span, -1, dtype=np.int32)
                                row_map[t_rows - r0_t] = np.arange(t_rows.size, dtype=np.int32)
                                sn_row_map[target_sid] = row_map
                                q_off = query - r0_t
                                if np.any((q_off < 0) | (q_off >= row_map.size)):
                                    return None, None
                                r_pos = row_map[q_off]
                            else:
                                r_pos = t_rows.searchsorted(query)
                        else:
                            q_off = query - r0_t
                            if np.any((q_off < 0) | (q_off >= row_map.size)):
                                return None, None
                            r_pos = row_map[q_off]
                    if np.any((r_pos < 0) | (r_pos >= t_rows.size)) or not np.array_equal(t_rows[r_pos], query):
                        return None, None
                if sn_is_1d[target_sid]:
                    col_vec = t_Z if exact_match else t_Z[r_pos]
                    if use_z22:
                        Z_22[rs:, rs] = col_vec
                        if rs + 1 < u:
                            Z_22[rs, rs + 1 :] = col_vec[1:]
                    else:
                        Z_21[rs:] -= col_vec[:, None] * L21_eff[rs]
                        if rs + 1 < u:
                            Z_21[rs] -= col_vec[1:] @ L21_eff[rs + 1 :]
                elif re == rs + 1:
                    c0 = col_to_off_list[first_q]
                    col_vec = t_Z[:, c0] if exact_match else t_Z[r_pos, c0]
                    if use_z22:
                        Z_22[rs:, rs] = col_vec
                        if rs + 1 < u:
                            Z_22[rs, rs + 1 :] = col_vec[1:]
                    else:
                        Z_21[rs:] -= col_vec[:, None] * L21_eff[rs]
                        if rs + 1 < u:
                            Z_21[rs] -= col_vec[1:] @ L21_eff[rs + 1 :]
                else:
                    c0 = col_to_off_list[first_q]
                    c1 = col_to_off_list[int(upd_get[re - 1])] + 1
                    if c1 - c0 == re - rs:
                        sub = t_Z[:, c0:c1] if exact_match else t_Z[r_pos, c0:c1]
                    else:
                        t_cols = col_to_off[upd_rows[rs:re]]
                        sub = t_Z[:, t_cols] if exact_match else t_Z[r_pos[:, None], t_cols]
                    if use_z22:
                        Z_22[rs:, rs:re] = sub
                        if re < u:
                            Z_22[rs:re, re:] = sub[re - rs :, :].T
                    else:
                        Z_21[rs:] -= sub @ L21_eff[rs:re]
                        if re < u:
                            Z_21[rs:re] -= sub[re - rs :, :].T @ L21_eff[re:]
                rem_ref = ref_count[target_sid] - 1
                ref_count[target_sid] = rem_ref
                if rem_ref == 0:
                    sn_row_map[target_sid] = None
                    z_blocks[target_sid] = None
                    sn_rows[target_sid] = None
            if use_z22:
                Z_21 = -(Z_22 @ L21_eff)
            Z_11 = L11_inv.T @ L11_inv - L21_eff.T @ Z_21
            Z_blk[:w, :] = Z_11
            Z_blk[w:, :] = Z_21
        else:
            Z_11 = L11_inv.T @ L11_inv
            Z_blk[:w, :] = Z_11
        z_diag[a:b] = Z_11.diagonal()
        for col_off in range(w):
            cs = indptr_list[a + col_off]
            ce = indptr_list[a + col_off + 1]
            zdata[cs:ce] = Z_blk[col_off:, col_off]
        if ref_count[sid] > 0:
            z_blocks[sid] = Z_blk

    if not np.all(np.isfinite(zdata)):
        return None, None
    Z_low = SP_CSC_MATRIX((zdata, indices, indptr), shape=(n, n), copy=False)
    Z_low.has_sorted_indices = True
    return Z_low, factor.P()


def _measurement_leverage_from_selected_inv(
    H,
    Z_low,
    P,
    *,
    cholmod_factor=None,
    _force_spmm: bool = False,
) -> Optional[np.ndarray]:
    """基于下三角选择逆 Z_low 计算精确 diag(H G^-1 H^T)；极少数数值抵消缺失项用 CHOLMOD 回代补齐。"""
    H_csr = H.tocsr() if getattr(H, "format", None) != "csr" else H
    inv_P = np.empty(P.size, dtype=np.int32)
    inv_P[P] = np.arange(P.size, dtype=np.int32)

    # 优先走 OpenMP 并行原生内核直接计算 h_i^T Z_low h_i（免构建 H_p 与 SpMM 临时大矩阵；
    # 若极罕见遇到数值抵消缺失项，自动返回 None 并无缝落入下方 SpMM + CHOLMOD 回代补齐路径）
    if not _force_spmm and IS_NATIVE_KERNELS_AVAILABLE() and NATIVE_LEVERAGE_FROM_SELECTED_INV is not None:
        lev_native = NATIVE_LEVERAGE_FROM_SELECTED_INV(H_csr, Z_low, inv_P)
        if lev_native is not None:
            return lev_native

    hp_indices = inv_P[H_csr.indices]
    # 复制 data/indptr 以避免 sort_indices() 原地改动调用方的 H
    H_p = SP_CSR_MATRIX(
        (H_csr.data.copy(), hp_indices, H_csr.indptr.copy()),
        shape=H_csr.shape,
        copy=False,
    )
    H_p.sum_duplicates()
    H_p.sort_indices()

    indptr = H_p.indptr
    indices = H_p.indices
    hdata = H_p.data
    row_nnz = np.diff(indptr)
    max_nnz = int(row_nnz.max()) if row_nnz.size else 0
    z_diag = Z_low.diagonal()

    # 对宽行大电网（如 AC/Hybrid，max_nnz >= 4 且行数 >= 4096）采用稀疏裁剪 + 半矩阵 SpMM：
    # 利用恒等式 diag(H_p (D + Z_sub + Z_sub^T) H_p^T) = (H_p^2) z_diag + 2 * row_sum(H_p * (H_p @ Z_sub))
    # 彻底免除百万级状态对拼接、去重排序与二分查找，原生支持任意行宽且与全量求逆机器精度等价。
    if max_nnz >= 2 and (_force_spmm or (max_nnz >= 4 and int(H_p.shape[0]) >= 4096)):
        H_nz = H_p.copy()
        H_nz.eliminate_zeros()
        n = int(Z_low.shape[0])
        if H_nz.nnz == 0:
            return np.zeros(H_p.shape[0], dtype=np.float64)
        H_pat = SP_CSR_MATRIX(
            (np.ones(H_nz.nnz, dtype=np.float64), H_nz.indices, H_nz.indptr),
            shape=H_nz.shape,
            copy=False,
        )
        # CSC.T 为 CSR，使 CSR @ CSR 全程在 SciPy C++ 内核中高速完成
        Q_pat = SP_TRIL(H_pat.tocsc().T @ H_pat, k=-1, format="csc")
        if Q_pat.nnz > 0:
            Q_pat.data[:] = 1.0
            Z_sub = Z_low.multiply(Q_pat).tocsc()
            if Z_sub.nnz < Q_pat.nnz:
                Z_sub_pat = SP_CSC_MATRIX(
                    (np.ones(Z_sub.nnz, dtype=np.float64), Z_sub.indices, Z_sub.indptr),
                    shape=Z_sub.shape,
                    copy=False,
                )
                M_miss = (Q_pat - Z_sub_pat).tocoo()
                M_miss.eliminate_zeros()
                if M_miss.nnz > 0:
                    if cholmod_factor is None:
                        return None
                    miss_ca = M_miss.col.astype(np.intp, copy=False)
                    miss_cb = M_miss.row.astype(np.intp, copy=False)
                    uniq_ca, inv_ca = np.unique(miss_ca, return_inverse=True)
                    if uniq_ca.size > 64:
                        return None
                    rhs = np.zeros((n, uniq_ca.size), dtype=np.float64)
                    rhs[P[uniq_ca], np.arange(uniq_ca.size)] = 1.0
                    cols_inv = np.asarray(cholmod_factor(rhs), dtype=np.float64)
                    if cols_inv.ndim == 1:
                        cols_inv = cols_inv[:, None]
                    z_miss = cols_inv[P[miss_cb], inv_ca]
                    Z_miss = SP_CSC_MATRIX((z_miss, (miss_cb, miss_ca)), shape=Z_sub.shape)
                    Z_sub = (Z_sub + Z_miss).tocsr()
                else:
                    Z_sub = Z_sub.tocsr()
            else:
                Z_sub = Z_sub.tocsr()
            H_sq = SP_CSR_MATRIX(
                (H_nz.data * H_nz.data, H_nz.indices, H_nz.indptr),
                shape=H_nz.shape,
                copy=False,
            )
            lev_diag = np.asarray(H_sq @ z_diag, dtype=np.float64).ravel()
            lev_off = np.asarray(H_nz.multiply(H_nz @ Z_sub).sum(axis=1), dtype=np.float64).ravel()
            return lev_diag + 2.0 * lev_off
        H_sq = SP_CSR_MATRIX(
            (H_nz.data * H_nz.data, H_nz.indices, H_nz.indptr),
            shape=H_nz.shape,
            copy=False,
        )
        return np.asarray(H_sq @ z_diag, dtype=np.float64).ravel()

    lev = np.zeros(H_p.shape[0], dtype=np.float64)
    pair_rows_list = []
    pair_ca_list = []
    pair_cb_list = []
    pair_prod_list = []
    pair_limit = 64
    for k in range(1, min(max_nnz + 1, pair_limit)):
        r_idx = np.flatnonzero(row_nnz == k)
        if r_idx.size == 0:
            continue
        starts = indptr[r_idx]
        pos = starts[:, None] + np.arange(k, dtype=np.intp)[None, :]
        cols = indices[pos]
        vals = hdata[pos]
        lev[r_idx] = np.sum((vals * vals) * z_diag[cols], axis=1)
        if k >= 2:
            ia, ib = np.triu_indices(k, k=1)
            pair_rows_list.append(np.repeat(r_idx, ia.size))
            pair_ca_list.append(cols[:, ia].ravel())
            pair_cb_list.append(cols[:, ib].ravel())
            pair_prod_list.append((2.0 * vals[:, ia] * vals[:, ib]).ravel())

    if pair_rows_list:
        p_r = np.concatenate(pair_rows_list)
        p_ca = np.concatenate(pair_ca_list)
        p_cb = np.concatenate(pair_cb_list)
        p_prod = np.concatenate(pair_prod_list)
        # 跳过由固定稀疏模式显式零元产生的零乘积对，避免误报缺失
        nz_mask = p_prod != 0.0
        if not np.all(nz_mask):
            p_r = p_r[nz_mask]
            p_ca = p_ca[nz_mask]
            p_cb = p_cb[nz_mask]
            p_prod = p_prod[nz_mask]
        if p_r.size:
            n = Z_low.shape[0]
            q_keys = (p_ca.astype(np.int64) << 32) | p_cb.astype(np.int64)
            # 先对重复状态对去重并按升序查找，显著减少二分查找次数并提升缓存局部性
            if q_keys.size >= 4096:
                uniq_q, inv_q = np.unique(q_keys, return_inverse=True)
                if int(Z_low.nnz) > 2_000_000:
                    # 超大 Z_low（如 50k~100k AC/Hybrid，17M~41M nnz）走按列向量化并行二分查找，
                    # 彻底免除 300~650 MB 的全量 z_cols / z_keys int64 临时数组分配。
                    u_ca = (uniq_q >> 32).astype(np.intp, copy=False)
                    u_cb = (uniq_q & 0xFFFFFFFF).astype(Z_low.indices.dtype, copy=False)
                    z_indptr = Z_low.indptr
                    z_indices = Z_low.indices
                    lo = z_indptr[u_ca].astype(np.int64, copy=True)
                    hi = z_indptr[u_ca + 1].astype(np.int64, copy=True)
                    col_hi = hi.copy()
                    if z_indices.size == 0:
                        u_pos = lo
                        u_hit = np.zeros(uniq_q.size, dtype=bool)
                    else:
                        max_z_idx = int(z_indices.size) - 1
                        max_span = int(np.max(hi - lo)) if lo.size else 0
                        steps = int(max_span.bit_length()) if max_span > 0 else 0
                        for _ in range(steps):
                            mid = (lo + hi) >> 1
                            safe_mid = np.clip(mid, 0, max_z_idx)
                            active_step = lo < hi
                            lt = active_step & (z_indices[safe_mid] < u_cb)
                            lo = np.where(lt, mid + 1, lo)
                            hi = np.where(active_step & ~lt, mid, hi)
                        u_pos = lo
                        u_hit = u_pos < col_hi
                        if np.any(u_hit):
                            u_hit_idx = np.flatnonzero(u_hit)
                            u_hit[u_hit_idx] = z_indices[u_pos[u_hit_idx]] == u_cb[u_hit_idx]
                else:
                    z_cols = np.repeat(np.arange(n, dtype=np.int64), np.diff(Z_low.indptr))
                    z_keys = (z_cols << 32) | Z_low.indices.astype(np.int64)
                    u_pos = z_keys.searchsorted(uniq_q)
                    u_hit = u_pos < z_keys.size
                    if np.any(u_hit):
                        u_hit_idx = np.flatnonzero(u_hit)
                        u_hit[u_hit_idx] = z_keys[u_pos[u_hit_idx]] == uniq_q[u_hit_idx]
                if np.all(u_hit):
                    u_vals = Z_low.data[u_pos]
                    lev += np.bincount(p_r, weights=p_prod * u_vals[inv_q], minlength=lev.size)
                else:
                    if cholmod_factor is None:
                        return None
                    u_vals = np.empty(uniq_q.size, dtype=np.float64)
                    if np.any(u_hit):
                        u_vals[u_hit] = Z_low.data[u_pos[u_hit]]
                    u_miss = ~u_hit
                    miss_keys = uniq_q[u_miss]
                    miss_ca = (miss_keys >> 32).astype(np.intp, copy=False)
                    miss_cb = (miss_keys & 0xFFFFFFFF).astype(np.intp, copy=False)
                    uniq_ca, inv_ca = np.unique(miss_ca, return_inverse=True)
                    if uniq_ca.size > 64:
                        return None
                    rhs = np.zeros((n, uniq_ca.size), dtype=np.float64)
                    rhs[P[uniq_ca], np.arange(uniq_ca.size)] = 1.0
                    cols_inv = np.asarray(cholmod_factor(rhs), dtype=np.float64)
                    if cols_inv.ndim == 1:
                        cols_inv = cols_inv[:, None]
                    u_vals[u_miss] = cols_inv[P[miss_cb], inv_ca]
                    lev += np.bincount(p_r, weights=p_prod * u_vals[inv_q], minlength=lev.size)
            else:
                z_cols = np.repeat(np.arange(n, dtype=np.int64), np.diff(Z_low.indptr))
                z_keys = (z_cols << 32) | Z_low.indices.astype(np.int64)
                q_pos = z_keys.searchsorted(q_keys)
                hit = q_pos < z_keys.size
                if np.any(hit):
                    hit_idx = np.flatnonzero(hit)
                    hit[hit_idx] = z_keys[q_pos[hit_idx]] == q_keys[hit_idx]
                if np.all(hit):
                    lev += np.bincount(p_r, weights=p_prod * Z_low.data[q_pos], minlength=lev.size)
                else:
                    if cholmod_factor is None:
                        return None
                    miss_mask = ~hit
                    miss_ca = p_ca[miss_mask]
                    miss_cb = p_cb[miss_mask]
                    uniq_ca, inv_ca = np.unique(miss_ca, return_inverse=True)
                    if uniq_ca.size > 64:
                        return None
                    if np.any(hit):
                        lev += np.bincount(
                            p_r[hit],
                            weights=p_prod[hit] * Z_low.data[q_pos[hit]],
                            minlength=lev.size,
                        )
                    rhs = np.zeros((n, uniq_ca.size), dtype=np.float64)
                    rhs[P[uniq_ca], np.arange(uniq_ca.size)] = 1.0
                    cols_inv = np.asarray(cholmod_factor(rhs), dtype=np.float64)
                    if cols_inv.ndim == 1:
                        cols_inv = cols_inv[:, None]
                    z_miss = cols_inv[P[miss_cb], inv_ca]
                    lev += np.bincount(
                        p_r[miss_mask],
                        weights=p_prod[miss_mask] * z_miss,
                        minlength=lev.size,
                    )

    big_rows = np.flatnonzero(row_nnz >= pair_limit)
    if big_rows.size:
        if cholmod_factor is not None and big_rows.size <= 256:
            exact_big = exact_leverage_for_candidate_rows(H_csr, big_rows, cholmod_factor)
            if exact_big is not None and exact_big.size == big_rows.size:
                lev[big_rows] = exact_big
                return lev
        # 若无法走精确回代且无 cholmod_factor，仅在 Z_low 覆盖全部 big_rows 非零对时才可信，否则返回 None 走外层精确路径
        H_big = H_p[big_rows]
        n_z = int(Z_low.shape[0])
        H_big_pat = H_big.copy()
        H_big_pat.data = np.ones_like(H_big_pat.data, dtype=np.float64)
        Q_big = SP_TRIL((H_big_pat.T @ H_big_pat).tocsc(), k=0)
        Q_big.eliminate_zeros()
        Z_pat = Z_low.copy()
        Z_pat.data = np.ones_like(Z_pat.data, dtype=np.float64)
        if int(Z_pat.multiply(Q_big).nnz) != int(Q_big.nnz):
            return None
        Z_sym = (Z_low + SP_TRIL(Z_low, k=-1).T).tocsr()
        proj_big = H_big @ Z_sym
        big_lev = np.asarray(H_big.multiply(proj_big).sum(axis=1)).ravel()
        if np.any(~np.isfinite(big_lev)) or np.any(big_lev < -1.0e-12):
            return None
        lev[big_rows] = np.maximum(big_lev, 0.0)
    return lev


def measurement_leverage(H, gain_inv: np.ndarray) -> np.ndarray:
    """Compute diag(H gain_inv H.T) for dense or sparse measurement Jacobians."""
    projected = H @ gain_inv
    if is_sparse_matrix(H):
        return np.asarray(H.multiply(projected).sum(axis=1)).ravel()
    return np.sum(projected * H, axis=1)


def inverse_gain_for_bad_data(gain: np.ndarray, dense_state_limit: int = 5000):
    """Return gain inverse for bad-data leverage, or None when full inverse is too large.

    Normalized-residual bad-data detection needs diag(H G^-1 H.T). A full inverse is
    acceptable for the named examples, but multi-10k-state systems would require
    tens of GB if forced dense. For those large runs the caller can fall back to a
    residual-only score instead of failing after the state estimate has converged.
    """
    if is_sparse_matrix(gain):
        if gain.shape[0] > dense_state_limit:
            return None
        gain = gain.toarray()
    else:
        gain = np.asarray(gain, dtype=np.float64)
    if gain.ndim == 2 and gain.shape[0] == gain.shape[1] and gain.shape[0] > 0:
        if not np.all(np.isfinite(gain)):
            return None
        try:
            chol, info = DPOTRF(gain, lower=1, overwrite_a=0)
            if info == 0:
                inv_l, info2 = DPOTRI(chol, lower=1, overwrite_c=1)
                if info2 == 0 and np.all(np.isfinite(np.tril(inv_l))):
                    iu = np.triu_indices(inv_l.shape[0], k=1)
                    inv_l[iu] = inv_l[(iu[1], iu[0])]
                    if np.all(np.isfinite(inv_l)):
                        return inv_l
        except Exception:
            pass
        # 若上三角全零（严格下三角存储），回退稠密 inv/pinv 前先补全完整对称阵
        if gain.shape[0] > 1 and not np.any(np.triu(gain, k=1)):
            gain = full_normal_equation_from_lower(gain)
    elif not np.all(np.isfinite(gain)):
        return None
    try:
        inv_g = np.linalg.inv(gain)
        if np.all(np.isfinite(inv_g)):
            return inv_g
    except np.linalg.LinAlgError:
        pass
    # 禁止中大型矩阵跌落 O(N^3) 稠密 SVD pinv（单次 2000 阶即耗时 >6s）
    if gain.shape[0] > 512:
        return None
    try:
        pinv_g = np.linalg.pinv(gain)
        return pinv_g if np.all(np.isfinite(pinv_g)) else None
    except Exception:
        return None


def build_equilibrated_superlu_factor(gain_csc, ridge_rel: float = 1.0e-12):
    """对称 Jacobi 均衡后构建 SuperLU 因子，返回可直接求解原增益系统 ``G x = b`` 的适配器。

    数学原理：令 ``S = diag(G)^{-1/2}``，则 ``G_tilde = S G S`` 单位对角、条件数显著降低，且
    ``G^{-1} = S G_tilde^{-1} S`` 严格成立。跨物理量纲多能/流体增益对角跨度可达 ``1e26``，
    直接分解会因消元相消报 "exactly singular"；均衡后仍奇异时追加相对岭正则 ``ridge_rel * I`` 重试。
    """
    if gain_csc is None or not is_sparse_matrix(gain_csc):
        return None
    G = gain_csc if getattr(gain_csc, "format", None) == "csc" else gain_csc.tocsc()
    n = int(G.shape[0])
    if n == 0 or int(G.shape[1]) != n:
        return None
    if G.nnz > 0 and not np.all(np.isfinite(G.data)):
        return None
    if _is_strictly_lower_csc(G):
        G = full_normal_equation_from_lower(G).tocsc()
    diag_g = np.asarray(G.diagonal(), dtype=np.float64)
    pos_mask = np.isfinite(diag_g) & (diag_g > 0.0)
    pos_d = diag_g[pos_mask]
    # 零对角/非有限列采用中位正对角或 1.0 作为默认尺度并钳位 s_vec 上限 <= 1e75，杜绝极小正对角共存时零列缩放至 1e150 溢出 +Inf
    med_d = float(np.median(pos_d)) if pos_d.size else 1.0
    zero_d_ref = max(med_d, 1.0)
    eff_d = np.where(pos_mask, np.maximum(diag_g, 1.0e-150), zero_d_ref)
    s_vec = np.minimum(1.0 / np.sqrt(eff_d), 1.0e75)
    S = SP_DIAGS(s_vec, format="csc")
    with np.errstate(over="ignore", invalid="ignore"):
        G_eq = (S @ G @ S).tocsc()
    if G_eq.nnz > 0 and not np.all(np.isfinite(G_eq.data)):
        return None
    attempts = [
        (ridge, kw_lu)
        for ridge in (0.0, float(ridge_rel), 1.0e3 * float(ridge_rel))
        for kw_lu in ({"diag_pivot_thresh": 0.0, "permc_spec": "MMD_AT_PLUS_A"}, {})
    ]
    memo_key = n
    start = 0
    if _eq_lu_memo_enabled():
        with _SE_MATH_CACHE_LOCK:
            cnt = _EQ_LU_MEMO_COUNT.get(memo_key, 0) + 1
            _EQ_LU_MEMO_COUNT[memo_key] = cnt
            # 仅记忆无岭主元策略（0 或 1），严禁跨矩阵跳过 ridge=0.0 对良态矩阵强加人工岭正则
            if cnt % 16 != 0:
                saved_k = int(_EQ_LU_MEMO.get(memo_key, 0))
                start = saved_k if saved_k <= 1 else 0
    order = list(range(start, len(attempts)))
    if start > 0:
        order = order[:1] + list(range(0, len(attempts)))  # 记忆档失败则回到完整原序列
    tried = set()
    for k in order:
        if k in tried:
            continue
        tried.add(k)
        ridge, kw_lu = attempts[k]
        G_try = G_eq if ridge == 0.0 else (G_eq + SP_DIAGS(np.full(n, ridge), format="csc")).tocsc()
        try:
            lu_obj = SP_SPLU(G_try, **kw_lu)
            if k <= 1:
                with _SE_MATH_CACHE_LOCK:
                    _EQ_LU_MEMO[memo_key] = k
            return _SuperLUFactorAdapter(lu_obj, n, sym_scale=s_vec)
        except Exception:
            continue
    return None


_EQ_LU_MEMO: Dict[int, int] = {}
_EQ_LU_MEMO_COUNT: Dict[int, int] = {}


def _eq_lu_memo_enabled() -> bool:
    """均衡 SuperLU 构建“从上次成功档位起步”记忆开关（``SE_EQ_LU_MEMO``，缺省开启，``0`` 关闭）。

    多能/流体杠杆率增益因约束大权与量测小权同列共存而数值病态，实测每次构建都是无岭两次尝试失败、
    岭 1e-12 + 静态主元成功；起步档位记忆直接复用该成功档（输入完全相同，结果逐位一致），
    记忆档失败即回到完整原序列，且每 16 次构建完整复探一次。
    """
    return os.environ.get("SE_EQ_LU_MEMO", "1").strip() != "0"


def bound_infeasibility_certificate_rows(
    H,
    residual: np.ndarray,
    weights: np.ndarray,
    x: np.ndarray,
    lower: Optional[np.ndarray],
    upper: Optional[np.ndarray],
    *,
    critical_mask: Optional[np.ndarray] = None,
    protected_mask: Optional[np.ndarray] = None,
    col_offset: int = 0,
    tol_rel: float = 1.0e-7,
) -> Tuple[List[int], np.ndarray]:
    """临界量测的物理可行性（边界 KKT）证书：返回 ``(rows, strength)``。

    数学原理：有界 WLS 驻点处，临界量测（无统计冗余、杠杆率 h_ii -> 1）的残差在内点恒为 0；
    残差非零只可能源自其所支撑的状态贴住硬物理边界（势能下界 / 最大值原理包络），此时该边界的 KKT 乘子
    ``lambda = H_i^T w_i r_i != 0``，等价于“该量测值在物理可行域内不可实现”。故对贴边界状态列上的
    临界（或该列唯一非保护支撑）行，以 ``strength_i = sqrt(w_i) |r_i|`` 作为无需统计冗余的粗差证书强度。
    ``col_offset`` 为 ``x`` / 边界向量在 ``H`` 列空间中的起始偏移（多能联合雅可比的流体切片）。
    """
    r = np.asarray(residual, dtype=np.float64).ravel()
    w = np.asarray(weights, dtype=np.float64).ravel()
    strength = np.zeros(r.size, dtype=np.float64)
    if H is None or not is_sparse_matrix(H) or r.size == 0 or w.size != r.size:
        return [], strength
    xv = np.asarray(x, dtype=np.float64).ravel()
    n_x = xv.size
    lo = np.full(n_x, -np.inf) if lower is None else np.asarray(lower, dtype=np.float64).ravel()[:n_x]
    hi = np.full(n_x, np.inf) if upper is None else np.asarray(upper, dtype=np.float64).ravel()[:n_x]
    if lo.size != n_x or hi.size != n_x:
        return [], strength
    fin_lo = np.isfinite(lo)
    fin_hi = np.isfinite(hi)
    tol_lo = 1.0e-12 + tol_rel * np.maximum(np.abs(np.where(fin_lo, lo, 0.0)), 1.0)
    tol_hi = 1.0e-12 + tol_rel * np.maximum(np.abs(np.where(fin_hi, hi, 0.0)), 1.0)
    at_lo = np.zeros(n_x, dtype=bool)
    at_hi = np.zeros(n_x, dtype=bool)
    at_lo[fin_lo] = xv[fin_lo] <= lo[fin_lo] + tol_lo[fin_lo]
    at_hi[fin_hi] = xv[fin_hi] >= hi[fin_hi] - tol_hi[fin_hi]
    active = at_lo | at_hi
    if not np.any(active):
        return [], strength
    H_csc = H if getattr(H, "format", None) == "csc" else H.tocsc()
    n_cols = int(H_csc.shape[1])
    prot = (
        np.asarray(protected_mask, dtype=bool).ravel()
        if (protected_mask is not None and np.asarray(protected_mask).size == r.size)
        else np.zeros(r.size, dtype=bool)
    )
    crit = (
        np.asarray(critical_mask, dtype=bool).ravel()
        if (critical_mask is not None and np.asarray(critical_mask).size == r.size)
        else np.zeros(r.size, dtype=bool)
    )
    usable = (~prot) & np.isfinite(w) & (w > 0.0) & np.isfinite(r)
    rows_out: List[int] = []
    for loc in np.flatnonzero(active).tolist():
        col = int(loc) + int(col_offset)
        if not (0 <= col < n_cols):
            continue
        rr = H_csc.indices[H_csc.indptr[col] : H_csc.indptr[col + 1]]
        vv = H_csc.data[H_csc.indptr[col] : H_csc.indptr[col + 1]]
        sup = [int(q) for q, v in zip(rr.tolist(), vv.tolist()) if usable[int(q)] and v != 0.0]
        if not sup:
            continue
        sole = len(sup) == 1
        for q in sup:
            if not (crit[q] or sole):
                continue
            rq = abs(float(r[q]))
            if rq <= 1.0e-12:
                continue
            sc_q = float(np.sqrt(w[q]) * rq)
            if sc_q > 0.0:
                strength[q] = max(strength[q], sc_q)
                rows_out.append(q)
    rows_out = sorted(set(rows_out), key=lambda q: -strength[q])
    return rows_out, strength


def newton_lookahead_residual(
    H_pu,
    residual: np.ndarray,
    weights: np.ndarray,
    *,
    factor=None,
    gain_pu=None,
    max_rel_change: float = 50.0,
    max_step_pu: float = 2.0,
    return_invalid_mask: bool = False,
):
    """计算截断（非驻点）估计处的一步信赖域受限牛顿前瞻残差 ``r~ = r - H_pu du``。

    数学原理：
    - 在良态线性化邻域内，一步 Gauss-Newton 预测 ``r~ = (I - H G^{-1} H^T W) r`` 可精确剥离未收敛暂态；
    - 注意加权正交投影恒满足 ``||W^{1/2}(r~ - r)||_2 <= ||W^{1/2} r||_2``，故不能仅用投影残差 L2 范数检测非线性失真；
    - 必须直接在标幺状态空间检验一步线性位移 ``|du_j| <= max_step_pu``：若某状态列发生远超非线性本构有效邻域的巨幅跳跃
      （如混合列式 q≈0 局部脱耦支路被单条巨型流量粗差一步拉飞数百倍标称值，或交流网强非线性相角跨象限跳跃），
      则触碰该越界列的量测行一阶泰勒展开失效，保持原残差 ``r_i`` 并通过 ``invalid_rows`` 标记给上游双层自适应护盾。
    """
    def _ret_none():
        return (None, None) if return_invalid_mask else None

    if H_pu is None or not is_sparse_matrix(H_pu):
        return _ret_none()
    r = np.asarray(residual, dtype=np.float64).ravel()
    w = np.asarray(weights, dtype=np.float64).ravel()
    if r.size != int(H_pu.shape[0]) or w.size != r.size or r.size == 0:
        return _ret_none()
    w_eff = np.where(np.isfinite(w) & (w > 0.0), w, 0.0)
    w_mask = w_eff > 0.0
    safe_r = np.where(w_mask, r, 0.0)
    sqrt_w_eff = np.sqrt(w_eff)
    H_csr = H_pu if getattr(H_pu, "format", None) == "csr" else H_pu.tocsr()
    # 使用行加权屏蔽零权行中的非有限雅可比元素，杜绝 0.0 * Inf = NaN 污染梯度与增益阵
    H_w = _row_weighted_sparse_matrix(H_csr, sqrt_w_eff)
    g = np.asarray(H_w.T @ (sqrt_w_eff * safe_r), dtype=np.float64).ravel()
    du = None
    solver = factor
    n_cols = int(H_csr.shape[1])
    if solver is None:
        G = gain_pu
        # 大规模正规方程优先走多核 MKL PARDISO / CHOLMOD（跳过单线程 SuperLU 3.7s 分解瓶颈），
        # 无论上游是否预传 gain_pu，均直接从 H_w.T 走对称正定多核分解，仅非正定/奇异时回退至平衡 SuperLU。
        if n_cols >= 400 and is_aat_normal_solver_available():
            la_solver = CholmodAAtNormalEquationSolver(
                assume_fixed_pattern=False,
                ordering_method="auto",
                two_level_factorization=True,
            )
            try:
                du_fast, _ = la_solver.solve(
                    H_w.T.tocsc(),
                    g,
                    return_factor_diag=False,
                    damping=0.0,
                    allow_slow_fallback=False,
                    auto_scale=False,
                )
                if du_fast.size == n_cols and np.all(np.isfinite(du_fast)):
                    du = du_fast
            except Exception:
                du = None
            finally:
                if hasattr(la_solver, "_reset_pardiso"):
                    try:
                        la_solver._reset_pardiso()
                    except Exception:
                        pass
        if du is None:
            if G is None:
                G = (H_w.T @ H_w).tocsc()
            solver = build_equilibrated_superlu_factor(G if is_sparse_matrix(G) else SP_CSC_MATRIX(np.asarray(G)))
    if du is None:
        if solver is None:
            return _ret_none()
        try:
            du = np.asarray(solver(g), dtype=np.float64).ravel()
        except Exception:
            du = None
    if du is None or du.size != n_cols or not np.all(np.isfinite(du)):
        return _ret_none()
    abs_du = np.abs(du)
    if n_cols >= 4 and int(np.count_nonzero(abs_du > max(5.0, 2.0 * float(max_step_pu)))) * 2 > n_cols:
        return _ret_none()
    r_t = r - np.asarray(H_csr @ du, dtype=np.float64).ravel()
    if np.any(w_mask) and not np.all(np.isfinite(r_t[w_mask])):
        return _ret_none()
    invalid_rows = np.zeros(r.size, dtype=bool)
    over_col = abs_du > float(max_step_pu)
    if np.any(over_col) and H_csr.nnz > 0:
        nz_mask = np.abs(H_csr.data) > 0.0
        bad_entries = over_col[H_csr.indices] & nz_mask
        if np.any(bad_entries):
            row_ids = np.repeat(np.arange(int(H_csr.shape[0]), dtype=np.intp), np.diff(H_csr.indptr))
            invalid_rows[row_ids[bad_entries]] = True
            r_t = np.where(invalid_rows, r, r_t)
    if np.any(w_mask):
        n0 = float(np.linalg.norm(np.sqrt(w_eff[w_mask]) * r[w_mask]))
        n1 = float(np.linalg.norm(np.sqrt(w_eff[w_mask]) * (r_t[w_mask] - r[w_mask])))
        if n0 > 0.0 and n1 > float(max_rel_change) * n0:
            return _ret_none()
    if return_invalid_mask:
        return r_t, invalid_rows
    return r_t


def compute_electric_lookahead_conjunctive_residuals(
    H,
    residual: np.ndarray,
    weights: np.ndarray,
    leverage: Optional[np.ndarray],
    *,
    is_pseudo: Optional[np.ndarray] = None,
    converged: bool = True,
    factor=None,
    gain=None,
    final_lm_damping: float = 0.0,
    max_step_pu: float = 0.5,
    allow_lookahead: bool = True,
    damping_gate: float = 1.0e-4,
) -> Tuple[np.ndarray, np.ndarray, bool, bool]:
    """纯电力侧（AC / DC / 纯电 Hybrid）双层自适应坏数据标准化残差算子。

    返回 ``(normalized, critical_mask, threshold_converged, lookahead_used)``：
    1. 收敛驻点态（``converged=True``）：直接采用标准 ``gamma=0.02``（零额外开销，完整 GLRT 功效）；
    2. 未收敛态（``converged=False``）：
       - 兜底层：按 ``gamma_unconv=0.35``（最大放大 1.69x）计算保守动态收缩残差 ``norm_unconv``；
       - 前瞻层：当缓存线性因子无阻尼/弱阻尼（``final_lm_damping <= damping_gate``）且存在可用因子/增益矩阵时，
         计算信赖域受限（``max_step_pu=0.5``）牛顿前瞻残差 ``r_la = (I - H G^{-1} H^T W) r`` 及其越界掩码 ``inv_la``；
         - 对良态未越界行（``~inv_la``）：前瞻正交投影 ``S H = 0`` 已精确清零一阶未收敛漂移，以标准 ``gamma=0.02``
           执行合取检验 ``min(r_N(r_cur), r_N(r_la))``，既彻底扼杀未收敛假阳性，又完整保留低冗余真粗差的提前召回；
         - 对触碰越界列回退行（``inv_la``）或大阻尼/前瞻失败情形：无缝退守 ``norm_unconv``（``gamma=0.35``），
           彻底阻断阻尼正交性泄漏与局部强非线性失真引发的 7x 假阳性爆炸。
    """
    if converged or leverage is None:
        norm_c, crit_c = compute_normalized_residuals_for_bad_data(
            residual,
            weights,
            leverage,
            is_pseudo=is_pseudo,
            converged=bool(converged),
        )
        return norm_c, crit_c, bool(converged), False

    norm_unconv, critical_mask = compute_normalized_residuals_for_bad_data(
        residual,
        weights,
        leverage,
        is_pseudo=is_pseudo,
        converged=False,
    )
    if (
        not allow_lookahead
        or H is None
        or not is_sparse_matrix(H)
        or not np.isfinite(float(final_lm_damping))
        or float(final_lm_damping) > float(damping_gate)
    ):
        return norm_unconv, critical_mask, False, False

    la_fac = factor if callable(factor) else None
    la_gain = gain
    if la_fac is None and la_gain is None and not (int(H.shape[1]) >= 400 and is_aat_normal_solver_available()):
        try:
            la_gain, _ = build_normal_equations(H, residual, weights)
        except Exception:
            la_gain = None
    if la_fac is None and la_gain is None:
        return norm_unconv, critical_mask, False, False

    try:
        r_la, inv_la = newton_lookahead_residual(
            H,
            residual,
            weights,
            factor=la_fac,
            gain_pu=la_gain,
            max_step_pu=float(max_step_pu),
            return_invalid_mask=True,
        )
    except Exception:
        r_la, inv_la = None, None

    if r_la is None or inv_la is None or int(r_la.size) != int(norm_unconv.size):
        return norm_unconv, critical_mask, False, False

    act_m = np.asarray(weights, dtype=np.float64).ravel() > 0.0
    if is_pseudo is not None and int(np.asarray(is_pseudo).size) == act_m.size:
        act_m = act_m & (~np.asarray(is_pseudo, dtype=bool).ravel())
    n_act = int(np.count_nonzero(act_m))
    n_inv = int(np.count_nonzero(act_m & inv_la)) if n_act > 0 else 0
    if n_act > 0 and n_inv * 2 > n_act:
        # 超过半数活跃量测触碰非线性越界列：整体线性化邻域失效，全量退守保守动态收缩
        return norm_unconv, critical_mask, False, False

    norm_cur_02, _ = compute_normalized_residuals_for_bad_data(
        residual,
        weights,
        leverage,
        is_pseudo=is_pseudo,
        converged=True,
    )
    norm_la_02, _ = compute_normalized_residuals_for_bad_data(
        r_la,
        weights,
        leverage,
        is_pseudo=is_pseudo,
        converged=True,
    )
    norm_conj = np.minimum(norm_cur_02, norm_la_02)
    normalized = np.where(inv_la, norm_unconv, norm_conj)
    thr_conv = (n_act == 0) or (float(n_inv) / float(n_act) <= 0.15)
    return normalized, critical_mask, bool(thr_conv), True


def _estimate_leverage_hybrid_superlu(
    H,
    gain,
    *,
    linear_factor=None,
    weights: Optional[np.ndarray] = None,
    residual: Optional[np.ndarray] = None,
    is_pseudo: Optional[np.ndarray] = None,
    n_projections: int = 16,
) -> Optional[np.ndarray]:
    """无 CHOLMOD 大规模稀疏系统 O(nnz) 随机投影杠杆率估计 + 双通道关键候选精确回代精修。

    数学原理：对加权投影矩阵 ``P = W^{1/2} H G^{-1} H^T W^{1/2}``，利用对称幂等性 ``P^2 = P``，
    令 ``Z`` 为 ``(m, q)`` 维 Rademacher 随机矩阵，仅需复用单次稀疏 LU 因子批量求解
    ``U = G^{-1} (H^T W^{1/2} Z)``，则 ``V = H U`` 的行平方和 ``sum_k V_{i,k}^2`` 为 ``H_{ii}``
    的严格非负无偏估计；随后对近似高归一化残差候选行以及与异常大残差伪量测配对的高杠杆真实测点行，
    调用 ``exact_leverage_for_candidate_rows`` 执行机器精度精确回代覆写，兼顾十万节点速度与零漏检精度。
    """
    if H is None or not is_sparse_matrix(H):
        return None
    H_csr = H if getattr(H, "format", None) == "csr" else H.tocsr()
    m, n = int(H_csr.shape[0]), int(H_csr.shape[1])
    if m == 0 or n == 0:
        return np.zeros(m, dtype=np.float64)
    if weights is None:
        return None
    w_arr = np.asarray(weights, dtype=np.float64).ravel()
    if w_arr.size != m:
        return None

    fac = linear_factor
    owned_pardiso_ne = None
    if fac is None:
        # 优先尝试多线程 MKL PARDISO 正定 A·A^T 分解（同时支持前代半边求解 phase=331），避免大网跌落单线程 SuperLU
        if (
            is_mkl_pardiso_available()
            and get_linear_solver_preference() not in ("cholmod", "scipy")
            and n >= _PARDISO_MIN_STATE_COUNT
        ):
            try:
                w_pos_init = np.where(np.isfinite(w_arr) & (w_arr > 0.0), w_arr, 0.0)
                if np.any(w_pos_init > 0.0):
                    sqrt_w_init = np.sqrt(w_pos_init)
                    A_csc_p = scale_csr_transpose_to_csc_safe(H_csr, sqrt_w_init)
                    pardiso_ne = CholmodAAtNormalEquationSolver(assume_fixed_pattern=False, ordering_method="amd")
                    if pardiso_ne.refresh_unregularized_factor(A_csc_p):
                        fac = pardiso_ne.last_linear_factor
                        owned_pardiso_ne = pardiso_ne
                    else:
                        # refresh_unregularized_factor 已对同一 A_csc_p 尝试过无阻尼 PARDISO 与 CHOLMOD，
                        # 失败后不再重复执行必败的 phase=11，立即释放临时句柄回退 SuperLU
                        pardiso_ne._reset_pardiso()
            except Exception:
                fac = None
    if fac is None:
        if gain is None or not is_sparse_matrix(gain):
            return None
        gain_csc = gain if getattr(gain, "format", None) == "csc" else gain.tocsc()
        if _is_strictly_lower_csc(gain_csc):
            gain_csc = full_normal_equation_from_lower(gain_csc)
        fac = build_equilibrated_superlu_factor(gain_csc)
        if fac is None:
            return None

    try:
        q = max(16, int(n_projections))
        rng = np.random.default_rng(20260628)
        scale_q = 1.0 / math.sqrt(float(q))
        z_rad = np.where(rng.integers(0, 2, size=(m, q), dtype=np.int8) == 1, scale_q, -scale_q)
        w_pos = np.where(np.isfinite(w_arr) & (w_arr > 0.0), w_arr, 0.0)
        sqrt_w = np.sqrt(w_pos)
        H_safe = mask_inactive_csr_rows(H_csr, w_pos > 0.0)
        B = np.asarray(H_safe.T @ (sqrt_w[:, None] * z_rad), dtype=np.float64)
        U = np.asarray(fac(B), dtype=np.float64)
        if U.ndim == 1:
            U = U[:, None]
        if U.shape != (n, q) or not np.all(np.isfinite(U)):
            return None
        V = np.asarray(H_safe @ U, dtype=np.float64)
        raw_est_lev = np.einsum("ij,ij->i", V, V)
        if not np.all(np.isfinite(raw_est_lev)):
            return None
        # 对未进入精确回代的背景行采用向全局平均杠杆率的收缩估计，并叠加严格 Cauchy-Schwarz 对角主导下界；
        # 当 residual is None（无后续候选精确回代）时不对高杠杆行强封 0.72 避免临界行失灵
        avg_h = min(0.60, float(n) / max(float(m), 1.0))
        if residual is None:
            h_bg_dimless = np.minimum(w_pos * np.maximum(raw_est_lev, 0.0), 1.0)
        else:
            h_raw_dimless = np.minimum(w_pos * np.maximum(raw_est_lev, 0.0), 0.85)
            h_bg_dimless = np.minimum(0.45 * h_raw_dimless + 0.55 * avg_h, 0.72)
        mu_dom, _ = _jacobi_diagonal_leverage_bounds(H_csr, w_pos)
        if mu_dom.size == m:
            h_bg_dimless = np.maximum(h_bg_dimless, mu_dom)
        _tiny_w_h = float(np.finfo(np.float64).tiny)
        est_lev = np.where(w_pos > 0.0, h_bg_dimless / np.maximum(w_pos, _tiny_w_h), 0.0)

        if residual is not None:
            res_arr = np.asarray(residual, dtype=np.float64).ravel()
            if res_arr.size == m:
                prot = (
                    np.asarray(is_pseudo, dtype=bool).ravel()
                    if (is_pseudo is not None and np.asarray(is_pseudo).size == m)
                    else np.zeros(m, dtype=bool)
                )
                real_active = (w_pos > 0.0) & (~prot)
                cand_parts: List[np.ndarray] = []

                # 通道 1：平滑收缩近似归一化残差显著候选行（无量纲口径防 0<w<1e-12 截断失真）
                _gam_cand = float(DEFAULT_RESIDUAL_SHRINKAGE_GAMMA)
                rel_red_c = np.maximum(1.0 - w_pos * est_lev, 0.0)
                eff_rel_c = np.maximum((1.0 - _gam_cand) * rel_red_c + _gam_cand, 1.0e-12)
                approx_norm = np.where(
                    real_active,
                    (np.abs(res_arr) * np.sqrt(np.maximum(w_pos, 0.0))) / np.sqrt(eff_rel_c),
                    0.0,
                )
                c1 = np.flatnonzero(approx_norm > 1.8)
                if c1.size > 256:
                    c1 = c1[np.argpartition(approx_norm[c1], -256)[-256:]]
                if c1.size > 0:
                    cand_parts.append(c1)

                # 通道 2：反向追踪与大残差低权伪量测共享状态列的高杠杆真实测点（破解 >=50% 缺测杠杆遮蔽）
                w_res_abs = sqrt_w * np.abs(res_arr)
                strained_low_w = (w_pos > 0.0) & (w_pos <= 0.5) & (w_res_abs > 0.28)
                if np.any(strained_low_w):
                    strained_cols = np.unique(H_csr[np.flatnonzero(strained_low_w)].indices)
                    if strained_cols.size > 0:
                        H_csc = _get_cached_csc_for_graph(H_csr)
                        c_indptr = H_csc.indptr
                        c_indices = H_csc.indices
                        adj_chunks = [
                            c_indices[int(c_indptr[col_i]) : int(c_indptr[col_i + 1])]
                            for col_i in strained_cols.tolist()
                            if int(c_indptr[col_i + 1]) > int(c_indptr[col_i])
                        ]
                        if adj_chunks:
                            paired_rows = np.unique(
                                adj_chunks[0] if len(adj_chunks) == 1 else np.concatenate(adj_chunks)
                            )
                            paired_rows = paired_rows[real_active[paired_rows]]
                            if paired_rows.size > 384:
                                h_dimless_est = np.minimum(w_pos[paired_rows] * raw_est_lev[paired_rows], 0.999999)
                                score_p = w_res_abs[paired_rows] / np.sqrt(np.maximum(1.0 - h_dimless_est, 1e-7))
                                paired_rows = paired_rows[np.argpartition(score_p, -384)[-384:]]
                            if paired_rows.size > 0:
                                cand_parts.append(paired_rows)

                # 通道 3：高近似杠杆且自身存在非平凡残差的真实测点补充核验
                high_h_mask = real_active & ((w_pos * raw_est_lev) > 0.82) & (w_res_abs > 1.0e-4)
                c3 = np.flatnonzero(high_h_mask)
                if c3.size > 128:
                    h_d3 = np.minimum(w_pos[c3] * raw_est_lev[c3], 0.999999)
                    s3 = w_res_abs[c3] / np.sqrt(np.maximum(1.0 - h_d3, 1e-7))
                    c3 = c3[np.argpartition(s3, -128)[-128:]]
                if c3.size > 0:
                    cand_parts.append(c3)

                if cand_parts:
                    refine_rows = np.unique(
                        cand_parts[0] if len(cand_parts) == 1 else np.concatenate(cand_parts)
                    ).astype(np.intp, copy=False)
                    if refine_rows.size > 224:
                        h_d_ref = np.minimum(w_pos[refine_rows] * raw_est_lev[refine_rows], 0.999999)
                        s_ref = w_res_abs[refine_rows] / np.sqrt(np.maximum(1.0 - h_d_ref, 1e-7))
                        top_idx = np.argpartition(s_ref, -224)[-224:]
                        refine_rows = np.sort(refine_rows[top_idx])
                    exact_sub = exact_leverage_for_candidate_rows(
                        H_csr,
                        refine_rows,
                        fac,
                        chunk_size=max(64, int(refine_rows.size)),
                    )
                    if exact_sub is not None and exact_sub.size == refine_rows.size:
                        est_lev[refine_rows] = exact_sub
        return est_lev
    except Exception:
        return None
    finally:
        if owned_pardiso_ne is not None:
            try:
                owned_pardiso_ne._reset_pardiso()
            except Exception:
                pass


def measurement_leverage_for_bad_data(
    H,
    gain,
    *,
    cholmod_factor=None,
    aat_operand=None,
    linear_factor=None,
    weights: Optional[np.ndarray] = None,
    residual: Optional[np.ndarray] = None,
    is_pseudo: Optional[np.ndarray] = None,
    dense_state_limit: int = 5000,
    sparse_threshold: Optional[int] = None,
    sparse_state_limit: Optional[int] = None,
) -> Optional[np.ndarray]:
    """Compute exact diag(H G^-1 H^T) using sparse selected inversion for medium/large sparse SPD gains.

    稀疏 CHOLMOD 选元求逆仅依赖稀疏因子的非零模式，默认支持至 ``sparse_state_limit``；
    当环境未安装 CHOLMOD 且规模较大时，自动切换基于稀疏 LU 复用的 O(nnz) 随机投影 + 关键候选精确回代引擎。
    """
    n_state = int(H.shape[1])
    if n_state == 0:
        return np.zeros(int(H.shape[0]), dtype=np.float64)
    h_nnz = int(H.nnz) if is_sparse_matrix(H) else 0
    scale_prof = SEScaleProfile.for_problem(n_state, int(H.shape[0]), h_nnz)
    if sparse_threshold is None:
        eff_sparse_threshold = scale_prof.leverage_eye_max_state
    else:
        eff_sparse_threshold = int(sparse_threshold)
    effective_sparse_limit = (
        int(sparse_state_limit)
        if sparse_state_limit is not None
        else (scale_prof.sparse_leverage_max_state if int(dense_state_limit) == 5000 else int(dense_state_limit))
    )
    is_cholmod_compatible = (
        cholmod_factor is not None
        and not getattr(cholmod_factor, "is_superlu_factor", False)
        and not getattr(cholmod_factor, "is_woodbury_solver", False)
    )
    if (
        n_state <= eff_sparse_threshold
        and n_state <= dense_state_limit
        and is_cholmod_compatible
        and not getattr(cholmod_factor, "is_woodbury_solver", False)
    ):
        try:
            gain_inv = np.asarray(cholmod_factor(np.eye(n_state, dtype=np.float64)), dtype=np.float64)
            if gain_inv.shape == (n_state, n_state) and np.all(np.isfinite(gain_inv)):
                leverage = measurement_leverage(H, gain_inv)
                if np.all(np.isfinite(leverage)):
                    return leverage
        except Exception:
            pass
    if (
        is_sparse_matrix(H)
        and eff_sparse_threshold < n_state <= effective_sparse_limit
        and (is_cholmod_compatible or CHOLMOD_CHOLESKY is not None)
    ):
        try:
            factor = cholmod_factor if is_cholmod_compatible else None
            if factor is not None and getattr(factor, "is_mkl_pardiso_factor", False):
                factor = factor.materialize_cholmod_factor(ordering_method=scale_prof.aat_ordering_method)
            if factor is None and gain is not None and CHOLMOD_CHOLESKY is not None:
                gain_csc = gain if getattr(gain, "format", None) == "csc" else gain.tocsc()
                factor = CHOLMOD_CHOLESKY(gain_csc)
            if factor is not None:
                Z_low, P = _supernodal_selected_inverse_from_cholmod(factor, aat_operand=aat_operand)
                if Z_low is not None and P is not None:
                    leverage = _measurement_leverage_from_selected_inv(
                        H, Z_low, P, cholmod_factor=factor
                    )
                    if leverage is not None and np.all(np.isfinite(leverage)):
                        return leverage
        except Exception:
            pass
    # 若环境未安装 sksparse 导致 materialize_cholmod_factor 返回 None，但持有可用 MKL PARDISO 因子：
    # 对中小规模（n_state <= min(dense_state_limit, 1024)）直接经 PARDISO 计算机器精度精确杠杆率，不回退返回 None
    if (
        is_cholmod_compatible
        and getattr(cholmod_factor, "is_mkl_pardiso_factor", False)
        and n_state <= min(int(dense_state_limit), 1024)
    ):
        try:
            n_m_p = int(H.shape[0])
            if n_m_p <= n_state:
                lev_p = exact_leverage_for_candidate_rows(H, np.arange(n_m_p, dtype=np.intp), cholmod_factor)
                if lev_p is not None and np.all(np.isfinite(lev_p)):
                    return lev_p
            gain_inv_p = np.asarray(cholmod_factor(np.eye(n_state, dtype=np.float64)), dtype=np.float64)
            if gain_inv_p.shape == (n_state, n_state) and np.all(np.isfinite(gain_inv_p)):
                lev_p = measurement_leverage(H, gain_inv_p)
                if np.all(np.isfinite(lev_p)):
                    return lev_p
        except Exception:
            pass
    # 无 CHOLMOD 的中大规模稀疏矩阵（n_state > 1024 或超出 dense_state_limit）：走 O(nnz) 混合精确杠杆率引擎
    if is_sparse_matrix(H) and weights is not None and (n_state > 1024 or n_state > dense_state_limit):
        eff_lin_fac = linear_factor if linear_factor is not None else cholmod_factor
        hyb_lev = _estimate_leverage_hybrid_superlu(
            H,
            gain,
            linear_factor=eff_lin_fac,
            weights=weights,
            residual=residual,
            is_pseudo=is_pseudo,
        )
        if hyb_lev is not None:
            return hyb_lev
    if n_state > dense_state_limit:
        return None
    if gain is None:
        return None
    gain_inv = inverse_gain_for_bad_data(gain, dense_state_limit=dense_state_limit)
    if gain_inv is None:
        return None
    return measurement_leverage(H, gain_inv)


DEFAULT_CRITICAL_REDUNDANCY_RATIO = 1e-4


def is_critical_leverage_row(
    cur_leverage: Optional[np.ndarray],
    weights: Optional[np.ndarray],
    row_pos: int,
    *,
    critical_ratio: float = DEFAULT_CRITICAL_REDUNDANCY_RATIO,
) -> bool:
    """按无量纲相对冗余度 ``S_ii = 1 - w_i * H_ii`` 判定单行是否为临界/准临界量测。"""
    if cur_leverage is None or weights is None:
        return False
    pos = int(row_pos)
    if pos < 0 or pos >= cur_leverage.size or pos >= weights.size:
        return False
    w_i = float(weights[pos])
    if not np.isfinite(w_i) or w_i <= 0.0:
        return False
    lev_i = float(cur_leverage[pos])
    if not np.isfinite(lev_i):
        return False
    return (1.0 - w_i * lev_i) <= float(critical_ratio)


_FAST_Q_ARR_CACHE: Dict[Tuple[float, ...], np.ndarray] = {}


def _fast_percentiles_1d(arr: np.ndarray, qs: Sequence[float]) -> np.ndarray:
    """高速 1D 线性插值百分位数（优先无 GIL C++17 缩界 nth_element，回退轻量 np.partition，0-ULP 对齐 np.percentile）。"""
    a = (
        arr
        if (isinstance(arr, np.ndarray) and arr.ndim == 1 and arr.dtype == np.float64 and arr.flags.c_contiguous)
        else np.ascontiguousarray(arr, dtype=np.float64).ravel()
    )
    q_key = tuple(float(v) for v in qs)
    q_arr = _FAST_Q_ARR_CACHE.get(q_key)
    if q_arr is None:
        q_arr = np.asarray(q_key, dtype=np.float64)
        if len(_FAST_Q_ARR_CACHE) < 64:
            _FAST_Q_ARR_CACHE[q_key] = q_arr
    if NATIVE_QUANTILES_1D_FAST is not None and IS_NATIVE_KERNELS_AVAILABLE():
        nat_out = NATIVE_QUANTILES_1D_FAST(a, q_arr)
        if nat_out is not None:
            return nat_out
    n = int(a.size)
    if n == 0:
        return np.full(q_arr.size, np.nan, dtype=np.float64)
    if n == 1:
        return np.full(q_arr.size, float(a[0]), dtype=np.float64)
    nm1 = n - 1
    idxs: List[int] = []
    specs: List[Tuple[int, int, float]] = []
    for q in q_key:
        p = min(max(q * 0.01, 0.0), 1.0)
        pos = p * nm1
        lo = int(pos)
        if lo < 0:
            lo = 0
        elif lo > nm1:
            lo = nm1
        hi = lo + 1 if lo < nm1 else nm1
        frac = pos - lo
        specs.append((lo, hi, frac))
        idxs.append(lo)
        if hi != lo and frac != 0.0:
            idxs.append(hi)
    kth = sorted(set(idxs))
    part = np.partition(a, kth)
    out = np.empty(len(specs), dtype=np.float64)
    for i, (lo, hi, frac) in enumerate(specs):
        vlo = float(part[lo])
        out[i] = vlo if (frac == 0.0 or lo == hi) else (vlo + frac * (float(part[hi]) - vlo))
    return out


def _fast_percentile_scalar(arr: np.ndarray, q: float) -> float:
    """高速 1D 标量线性插值百分位数（0-ULP 对齐 ``float(np.percentile(arr, q))``）。"""
    return float(_fast_percentiles_1d(arr, (q,))[0])


def _fast_median_1d(arr: np.ndarray) -> float:
    """高速 1D 中位数（0-ULP 对齐 ``float(np.median(arr))``）。"""
    return float(_fast_percentiles_1d(arr, (50.0,))[0])


def robust_half_normal_scale(
    values: np.ndarray,
    *,
    zero_floor: float = 1.0e-9,
    assume_finite: bool = False,
    assume_nonneg: bool = False,
) -> float:
    """基于 50% 最高统计崩溃点（Rousseeuw Median Scale）估计半正态绝对残差背景尺度。

    对 |Z| ~ sigma * |N(0, 1)|，中位数无偏估计为 median(|Z|) / Phi^-1(0.75)（崩溃点 50%）；
    辅以受 1.45 * median 封顶的 60% 分位数修正，既兼容 5%~30% 均匀随机偏差平顶分布防正常点误报，
    又在 15%~20% 强粗差叠加稀疏邻域涂抹（总受污率 35%~45%）下彻底阻断阈值自掩蔽虚高。
    """
    raw = (
        values
        if (isinstance(values, np.ndarray) and values.dtype == np.float64 and values.ndim == 1)
        else np.asarray(values, dtype=np.float64).ravel()
    )
    arr = raw if assume_nonneg else np.abs(raw)
    if not assume_finite:
        arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return 1.0
    zf = float(zero_floor)
    if zf >= 0.0:
        pos_mask = arr > zf
        n_pos = int(np.count_nonzero(pos_mask))
        if n_pos == arr.size:
            work = arr
        elif n_pos >= max(4, arr.size // 4):
            work = arr[pos_mask]
        else:
            work = arr
    else:
        work = arr
    if work.size == 0:
        return 1.0
    _HALF_NORM_MED = 0.6744897501960817  # Phi^-1(0.75)
    _HALF_NORM_Q60 = 0.8416212335729143  # Phi^-1(0.80)
    # 合并两次独立 partition 为单次多目标分位数计算，数学严格逐位等价且消除重复全量拷贝
    q50_val, q60_val = _fast_percentiles_1d(work, (50.0, 60.0))
    med_s = float(q50_val) / _HALF_NORM_MED
    q60_s = float(q60_val) / _HALF_NORM_Q60
    # 严格保持尺度估计量正齐次性 sigma_hat(c * X) = |c| * sigma_hat(X)，禁止用常数 1.0 放宽小量纲数组的封顶
    return float(max(med_s, min(q60_s, 1.45 * med_s)))


def build_electric_measurement_group_ids(
    measurement_table,
    voltage_type_codes: Sequence[int],
    *,
    min_rows: int = 200,
) -> Optional[np.ndarray]:
    """构造电力系统观测流形物理量纲分组标识（AC: 11=电压势/12=功率电流率；交直流混联时 DC 独立分桶: 13=直流电压势/14=直流功率电流率）。

    数学原理：
    1. 标幺电压幅值（基准 ~1.0 pu，高名义权重）与支路/注入功率及电流（基准 ~0.01~0.3 pu，中低名义权重）
       具有正交的背景加权残差信噪比尺度；
    2. 交直流混联电网中，直流支路标幺电导 G = 1/R 常达 500~10000（比交流线路电纳高 1~2 个数量级），
       显式将 DC 势/率子流形（13/14）从 AC（11/12）解耦后，既避免 AC 主体稀释低阻 DC 支路的异方差校准，
       又保持纯 AC / 纯 DC 与小规模标准算例（行数 <= min_rows）的精确兼容退化。
    """
    if measurement_table is None:
        return None
    mt_raw = getattr(measurement_table, "meas_type_code", None)
    if mt_raw is None:
        return None
    mt_arr = np.asarray(mt_raw, dtype=np.int16).ravel()
    if mt_arr.size <= int(min_rows):
        return None
    groups = np.full(mt_arr.size, 12, dtype=np.int64)
    v_codes = tuple(int(c) for c in voltage_type_codes)
    is_v = np.isin(mt_arr, v_codes) if v_codes else np.zeros(mt_arr.size, dtype=bool)
    if v_codes:
        groups[is_v] = 11
    dt_raw = getattr(measurement_table, "device_type_code", None)
    if dt_raw is not None:
        dt_arr = np.asarray(dt_raw, dtype=np.int16).ravel()
        if dt_arr.size == mt_arr.size:
            try:
                from model.meas_type import DEVICE_TYPE_CODES
            except Exception:
                DEVICE_TYPE_CODES = None
            if DEVICE_TYPE_CODES:
                ac_codes = tuple(int(c) for n, c in DEVICE_TYPE_CODES.items() if str(n).startswith("AC"))
                dc_codes = tuple(
                    int(c)
                    for n, c in DEVICE_TYPE_CODES.items()
                    if str(n).startswith("DC") and not str(n).startswith("DCAC")
                )
                if ac_codes and dc_codes:
                    is_ac = np.isin(dt_arr, ac_codes)
                    is_dc = np.isin(dt_arr, dc_codes)
                    w_raw = getattr(measurement_table, "weight", None)
                    if w_raw is not None and int(np.asarray(w_raw).size) == mt_arr.size:
                        real_w_m = np.asarray(w_raw, dtype=np.float64).ravel() > 0.5
                        n_ac_eff = int(np.count_nonzero(is_ac & real_w_m))
                        n_dc_eff = int(np.count_nonzero(is_dc & real_w_m))
                    else:
                        n_ac_eff = int(np.count_nonzero(is_ac))
                        n_dc_eff = int(np.count_nonzero(is_dc))
                    if n_ac_eff >= 48 and n_dc_eff >= 48:
                        groups[is_dc] = np.where(is_v[is_dc], 13, 14)
    return groups


def _jacobi_diagonal_leverage_bounds(H_csr, w_pos: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """O(nnz) 计算无量纲杠杆率的严格 Cauchy-Schwarz 下界 ``mu_dom`` 与 Jacobi 迹近似 ``h_trace``。

    数学恒等式：对任意对称正定正规矩阵 ``G = H^T W H`` 及任意行 ``i``、列 ``k``，由 Cauchy-Schwarz 不等式恒有
    ``H_{ik}^2 = (h_i^T e_k)^2 <= (h_i^T G^-1 h_i)(e_k^T G e_k) = H_{ii} * G_{kk}``，即
    ``w_i * H_{ii} >= max_k (w_i * H_{ik}^2 / G_{kk}) = mu_dom[i]`` 无条件严格成立。
    """
    m, n = int(H_csr.shape[0]), int(H_csr.shape[1])
    if m <= 0 or n <= 0 or int(H_csr.nnz) == 0:
        z = np.zeros(max(0, m), dtype=np.float64)
        return z, z.copy()
    if not getattr(H_csr, "has_canonical_format", True):
        H_csr = H_csr.copy()
        H_csr.sum_duplicates()
    indptr = H_csr.indptr
    nnz_used = int(indptr[-1])
    indices = H_csr.indices[:nnz_used]
    row_counts = np.diff(indptr)
    entry_rows = np.repeat(np.arange(m, dtype=np.intp), row_counts)
    w_clean = np.where(np.isfinite(w_pos) & (w_pos > 0.0), w_pos, 0.0)
    w_e = w_clean[entry_rows]
    safe_h = np.where(w_e > 0.0, np.asarray(H_csr.data[:nnz_used], dtype=np.float64), 0.0)
    wh2 = w_e * (safe_h * safe_h)
    wh2 = np.where(np.isfinite(wh2) & (wh2 > 0.0), wh2, 0.0)
    d_col = np.bincount(indices, weights=wh2, minlength=n).astype(np.float64, copy=False)
    elem_ratio = wh2 / np.maximum(d_col[indices], 1.0e-30)
    mu_dom = np.zeros(m, dtype=np.float64)
    h_trace = np.zeros(m, dtype=np.float64)
    non_empty = np.flatnonzero(row_counts > 0)
    if non_empty.size > 0:
        starts = indptr[non_empty]
        mu_dom[non_empty] = np.minimum(np.maximum.reduceat(elem_ratio, starts), 0.99999999)
        h_trace[non_empty] = np.minimum(np.add.reduceat(elem_ratio, starts), 0.99999999)
    return mu_dom, h_trace


def estimate_fast_jacobi_leverage(H, weights: np.ndarray, *, active_mask: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
    """O(nnz) 零分解快速对角杠杆率近似算子，用于快速初筛行阈值校准时的同尺度参考系对齐。"""
    if H is None or not is_sparse_matrix(H):
        return None
    H_csr = H if getattr(H, "format", None) == "csr" else H.tocsr()
    m, n = int(H_csr.shape[0]), int(H_csr.shape[1])
    w_arr = np.asarray(weights, dtype=np.float64).ravel()
    if m == 0 or n == 0 or w_arr.size != m:
        return None
    w_pos = np.where(np.isfinite(w_arr) & (w_arr > 0.0), w_arr, 0.0)
    if active_mask is not None:
        a_m = np.asarray(active_mask, dtype=bool).ravel()
        if a_m.size == m:
            w_pos = np.where(a_m, w_pos, 0.0)
    m_act = max(1, int(np.count_nonzero(w_pos > 0.0)))
    mu_dom, h_trace = _jacobi_diagonal_leverage_bounds(H_csr, w_pos)
    avg_h = min(0.65, float(n) / float(m_act))
    h_soft = np.minimum(0.65 * np.minimum(h_trace, 0.92) + 0.35 * avg_h, 0.80)
    h_dimless = np.maximum(mu_dom, h_soft)
    return np.where(w_pos > 0.0, h_dimless / np.maximum(w_pos, float(np.finfo(np.float64).tiny)), 0.0)


def deleted_prediction_magnitude_proxy(
    z_values: np.ndarray,
    z_est: np.ndarray,
    residual: np.ndarray,
    weights: np.ndarray,
    leverage: Optional[np.ndarray],
    *,
    min_redundancy: float = 1.0e-6,
) -> np.ndarray:
    """构造不受量测自身影响的同号真实幅值代理（供异方差门限的幅值项使用）。

    数学原理（删除残差 / 留一预测）：线性化 WLS 中第 i 个量测的留一预测为
        ẑ_(-i) = z_i - r_i / S_ii,   S_ii = 1 - w_i·h_ii（相对冗余度），
    它不含 z_i 自身的拉偏。正常量测 r_i ≈ S_ii·e_i，故 ẑ_(-i) ≈ z_i - e_i ≈ 真值；
    粗差量测虽然会把估计值 ẑ_i 拖向自身，但其留一预测仍接近真值。
    返回与 ẑ 同号时的 sign(ẑ)·min(|ẑ|, |ẑ_(-i)|)，反号时返回 0；临界行（S_ii ≤ min_redundancy）保持 ẑ。
    该代理只会收紧幅值，不会放大门限。
    """
    ze = np.asarray(z_est, dtype=np.float64).ravel()
    if leverage is None:
        return ze.copy()
    zv = np.asarray(z_values, dtype=np.float64).ravel()
    r = np.asarray(residual, dtype=np.float64).ravel()
    w = np.asarray(weights, dtype=np.float64).ravel()
    lev = np.asarray(leverage, dtype=np.float64).ravel()
    if not (zv.size == ze.size == r.size == w.size == lev.size):
        return ze.copy()
    s_red = 1.0 - w * np.maximum(lev, 0.0)
    ok = np.isfinite(s_red) & (s_red > float(min_redundancy)) & np.isfinite(zv) & np.isfinite(r)
    z_loo = np.where(ok, zv - r / np.where(ok, s_red, 1.0), ze)
    same = np.isfinite(z_loo) & ((z_loo * ze) > 0.0)
    return np.where(same, np.sign(ze) * np.minimum(np.abs(ze), np.abs(z_loo)), 0.0)


def _half_normal_quantile_fast(p: float) -> float:
    """标准半正态分位数 Phi_+^{-1}(p) = sqrt(2) * erfinv(p)（Winitzki 解析反误差近似）。"""
    p_cl = min(max(float(p), 1.0e-4), 0.999)
    ln_t = math.log(max(1.0 - p_cl * p_cl, 1.0e-15))
    a_w = 0.147
    b_w = 2.0 / (math.pi * a_w) + 0.5 * ln_t
    erfinv_p = math.sqrt(max(math.sqrt(max(b_w * b_w - ln_t / a_w, 0.0)) - b_w, 0.0))
    return math.sqrt(2.0) * erfinv_p


def _average_ranks_1d(vec: np.ndarray) -> np.ndarray:
    """纯 NumPy O(n log n) 平均秩计算（正确处理并列值 ties）。"""
    n = int(vec.size)
    order = np.argsort(vec, kind="mergesort")
    sorted_v = vec[order]
    ranks_sorted = np.empty(n, dtype=np.float64)
    # 查找所有值发生跳变的边界索引
    if n == 0:
        return ranks_sorted
    diff_mask = np.empty(n + 1, dtype=bool)
    diff_mask[0] = True
    diff_mask[-1] = True
    if n > 1:
        diff_mask[1:-1] = sorted_v[1:] != sorted_v[:-1]
    edges = np.flatnonzero(diff_mask)
    starts = edges[:-1]
    ends = edges[1:]
    avg_vals = 0.5 * (starts.astype(np.float64) + (ends - 1).astype(np.float64))
    counts = ends - starts
    ranks_sorted[:] = np.repeat(avg_vals, counts)
    out = np.empty(n, dtype=np.float64)
    out[order] = ranks_sorted
    return out


def _spearman_corr_fast(x_vec: np.ndarray, y_vec: np.ndarray) -> float:
    """高速 Spearman 秩相关系数（优先 C++17 原生核，回退纯 NumPy，支持平均秩与常数/非有限防护）。"""
    x_arr = np.asarray(x_vec, dtype=np.float64).ravel()
    y_arr = np.asarray(y_vec, dtype=np.float64).ravel()
    if x_arr.size != y_arr.size or x_arr.size < 8:
        return 0.0
    if NATIVE_SPEARMAN_CORR_FAST is not None and IS_NATIVE_KERNELS_AVAILABLE():
        nat_rho = NATIVE_SPEARMAN_CORR_FAST(x_arr, y_arr)
        if nat_rho is not None:
            return float(nat_rho)
    valid = np.isfinite(x_arr) & np.isfinite(y_arr)
    if int(np.count_nonzero(valid)) < 8:
        return 0.0
    xv = x_arr[valid]
    yv = y_arr[valid]
    rx = _average_ranks_1d(xv)
    ry = _average_ranks_1d(yv)
    rx -= rx.mean()
    ry -= ry.mean()
    nx = float(np.dot(rx, rx))
    ny = float(np.dot(ry, ry))
    if nx <= 1.0e-12 or ny <= 1.0e-12:
        return 0.0
    denom = math.sqrt(nx * ny)
    return float(np.clip(np.dot(rx, ry) / denom, -1.0, 1.0)) if denom > 1.0e-12 else 0.0


def apply_falsifiable_scale_memory(
    bucket_scale_memory: Optional[Dict[Any, Any]],
    mem_key: Any,
    cur_val: float,
    sample_count: int,
    *,
    update_scale_memory: bool = False,
    min_store_gate: float = 0.0,
    max_store_val: float = 5000.0,
    require_cur_le: Optional[float] = None,
    decay: float = 0.92,
    falsify_ratio: float = 0.55,
) -> float:
    """带截尾半正态理论证伪机制的非递减尺度记忆统一算子。

    若删除占比 f = max(0, 1 - n_cur / n_ref) 的顶部尾部样本，真实半正态分布的中位数
    最多萎缩至 rho_trunc(f) = Phi_+^{-1}(0.5*(1-f)) / Phi_+^{-1}(0.5)。
    当实测尺度 cur_val 骤降至 < falsify_ratio * max(rho_trunc(f), 0.25) * mem_val（且满足可选上界）时，
    统计上严格证伪旧记忆源于已被清除的粗差淹没污染，立即释放并按新尺度刷新；
    真高噪声剥洋葱（降幅落在截尾理论界内）保持 decay * mem_val 锁定。
    """
    eff_v = float(cur_val)
    n_cur = max(0, int(sample_count))
    n_key = ("__n__", mem_key)
    # 拦截 NaN / Inf 输入：绝不将非有限值写入持久记忆，也不允许 NaN 击穿既有记忆保护
    if not math.isfinite(eff_v):
        if bucket_scale_memory is not None and mem_key in bucket_scale_memory:
            mem_val = float(bucket_scale_memory[mem_key])
            if math.isfinite(mem_val) and mem_val > 0.0:
                return float(decay) * mem_val
        return 0.0
    if bucket_scale_memory is not None and mem_key in bucket_scale_memory:
        mem_val = float(bucket_scale_memory[mem_key])
        n_ref = int(bucket_scale_memory.get(n_key, 0)) if isinstance(bucket_scale_memory, dict) else 0
        if n_ref > 0 and n_cur > 0 and n_cur <= n_ref:
            frac_rem = min(0.85, max(0.0, 1.0 - float(n_cur) / float(n_ref)))
            rho_trunc = _half_normal_quantile_fast(0.5 * (1.0 - frac_rem)) / 0.6744897501960817
        else:
            rho_trunc = 1.0
        cur_ok_for_release = (require_cur_le is None) or (eff_v <= float(require_cur_le))
        # 允许任意正样本数 n_cur（含 n_cur > n_ref 的样本回流增长情形，此时 rho_trunc == 1.0），
        # 当跨桶涂抹或首轮未收敛污染在后续轮次骤降时立即证伪释放旧污染记忆
        if (
            n_ref > 0
            and n_cur > 0
            and cur_ok_for_release
            and mem_val > 0.0
            and eff_v < float(falsify_ratio) * max(rho_trunc, 0.25) * mem_val
        ):
            if update_scale_memory:
                if eff_v > float(min_store_gate):
                    bucket_scale_memory[mem_key] = min(eff_v, float(max_store_val))
                    bucket_scale_memory[n_key] = n_cur
                else:
                    bucket_scale_memory.pop(mem_key, None)
                    bucket_scale_memory.pop(n_key, None)
            return eff_v
        eff_v = max(eff_v, float(decay) * mem_val)
    if bucket_scale_memory is not None and update_scale_memory and eff_v > float(min_store_gate):
        prev_m = float(bucket_scale_memory.get(mem_key, 0.0))
        stored_v = min(eff_v, float(max_store_val))
        if stored_v >= prev_m:
            bucket_scale_memory[mem_key] = stored_v
            if n_cur > 0:
                bucket_scale_memory[n_key] = n_cur
    return eff_v


def compute_adaptive_bad_threshold(
    base_threshold: float,
    n_effective: int,
    *,
    normalized: Optional[np.ndarray] = None,
    weights: Optional[np.ndarray] = None,
    residual: Optional[np.ndarray] = None,
    active_mask: Optional[np.ndarray] = None,
    protected_mask: Optional[np.ndarray] = None,
    critical_mask: Optional[np.ndarray] = None,
    group_ids: Optional[np.ndarray] = None,
    potential_group_ids: Sequence[int] = (
        1, 3, 4, 6, 11, 13, 21, 23, 24, 31, 33, 34, 36, 41, 43, 44, 51, 53, 54, 61, 63, 64
    ),
    rate_group_ids: Sequence[int] = (
        2, 5, 12, 14, 22, 25, 32, 35, 42, 45, 52, 55, 62, 65
    ),
    z_values: Optional[np.ndarray] = None,
    z_est: Optional[np.ndarray] = None,
    leverage: Optional[np.ndarray] = None,
    jacobian_row_norms: Optional[np.ndarray] = None,
    bucket_scale_memory: Optional[Dict[int, float]] = None,
    update_scale_memory: bool = False,
    converged: bool = True,
    shrinkage_gamma: Optional[float] = None,
    ref_count: int = 200,
    min_bucket_size: int = 30,
    hetero_weight_ratio: float = 1e3,
) -> Tuple[float, Optional[np.ndarray]]:
    """计算多重检验规模自适应与异构权值/跨物理量纲分桶校准的坏数据判定阈值 ``(scalar_thr, per_row_thr)``。

    设计原则：
    1. **下界守恒**：绝不低于用户给定的 ``base_threshold``；当 ``n_effective <= ref_count``（默认 200）时
       标量阈值严格等于 ``base_threshold``，保障中小网与既有单元测试零回归；
    2. **规模 FWER 守恒**：当 ``n_effective > ref_count`` 时，按
       ``tau_scale = sqrt(tau_base^2 + 2 * ln(n_effective / ref_count))`` 自动抬高基准阈值，
       消除万~十万节点大网下的多重检验假阳性爆发；
    3. **后验冗余去衰减、亚高斯包络与多轮尺度单调记忆**：
       - 对收缩正则化残差按局部衰减因子 ``eta_i = sqrt(S_ii / ((1-gamma)S_ii + gamma))`` 还原无偏背景噪声膨胀率；
       - 对大样本势变量桶基于分位比 ``Q75/Q50 <= 1.60`` 识别紧支集亚高斯均匀偏差，应用幂等投影分解紧致包络消除重尾虚高；
       - 在多轮 BDR 循环中支持 ``bucket_scale_memory`` 非递减记忆下界，阻断“剥洋葱式”逐轮阈值坍缩。
    """
    tau_base = float(base_threshold)
    if not np.isfinite(tau_base) or tau_base <= 0.0:
        return max(0.0, tau_base) if np.isfinite(tau_base) else 0.0, None
    m_eff = max(1, int(n_effective))
    ref_m = max(1, int(ref_count))
    if m_eff > ref_m:
        tau_scale = float(math.sqrt(tau_base * tau_base + 2.0 * math.log(float(m_eff) / float(ref_m))))
    else:
        tau_scale = tau_base

    has_explicit_groups = group_ids is not None
    if normalized is None or weights is None:
        return tau_scale, None

    norm_arr = np.asarray(normalized, dtype=np.float64).ravel()
    w_arr = np.asarray(weights, dtype=np.float64).ravel()
    if norm_arr.size == 0 or norm_arr.size != w_arr.size:
        return tau_scale, None
    allow_inflate_small = bool(has_explicit_groups or m_eff > ref_m)

    valid = np.isfinite(norm_arr) & np.isfinite(w_arr) & (w_arr > 0.0)
    if active_mask is not None:
        a_arr = np.asarray(active_mask, dtype=bool).ravel()
        if a_arr.size == valid.size:
            valid &= a_arr
    if protected_mask is not None:
        p_arr = np.asarray(protected_mask, dtype=bool).ravel()
        if p_arr.size == valid.size:
            valid &= ~p_arr
    if critical_mask is not None:
        c_arr = np.asarray(critical_mask, dtype=bool).ravel()
        if c_arr.size == valid.size:
            valid &= ~c_arr

    n_valid = int(np.count_nonzero(valid))
    has_bi_mag = (
        z_values is not None
        and z_est is not None
        and int(np.asarray(z_values).size) == norm_arr.size
        and int(np.asarray(z_est).size) == norm_arr.size
    )
    if has_explicit_groups:
        g_arr = np.asarray(group_ids, dtype=np.int64).ravel()
        if g_arr.size != norm_arr.size or n_valid < 20:
            return tau_scale, None
    else:
        if n_valid < 24:
            return tau_scale, None
        # 剔除 w <= 0.5 的低权伪量测后再判定真实测点是否存在异构跨度，同时保留对固定权重背景噪声校准
        real_w_mask = valid & (w_arr > 0.5)
        w_chk = w_arr[real_w_mask] if int(np.count_nonzero(real_w_mask)) >= 10 else w_arr[valid]
        w_min = float(w_chk.min())
        w_max = float(w_chk.max())
        if allow_inflate_small and (w_min <= 0.0 or (w_max / w_min) < float(hetero_weight_ratio)) and not has_bi_mag:
            # 即便真实权重同构（如 fixed_scada），若整体 50% 崩溃点背景噪声显著膨胀（>1.35），仍统一校准防正常测点误删
            bg_mask_all = real_w_mask if int(np.count_nonzero(real_w_mask)) >= 10 else valid
            bg_all = robust_half_normal_scale(norm_arr[bg_mask_all])
            bg_all = apply_falsifiable_scale_memory(
                bucket_scale_memory,
                -99999,
                bg_all,
                int(np.count_nonzero(bg_mask_all)),
                update_scale_memory=bool(update_scale_memory),
                min_store_gate=1.35,
                max_store_val=25.0,
                require_cur_le=1.05,
            )
            if bg_all > 1.35:
                return float(tau_scale * bg_all), None

    signed_norm: Optional[np.ndarray] = None
    res_vec_safe: Optional[np.ndarray] = None
    if residual is not None:
        res_arr = np.asarray(residual, dtype=np.float64).ravel()
        if res_arr.size == norm_arr.size:
            res_vec_safe = res_arr
            signed_norm = np.where(res_arr < 0.0, -norm_arr, norm_arr)
    pot_groups = {int(g) for g in potential_group_ids} if potential_group_ids else set()
    # 后验相对冗余度去衰减与准临界零残差防稀释掩码：
    # 收缩残差受局部衰减因子 eta_i = sqrt(S_ii / ((1-gamma)S_ii + gamma)) 调制；优先在 S_ii >= 0.20 的高冗余代表集上
    # 按 norm_i / max(eta_i, 0.25) 无偏还原真实背景噪声膨胀倍数。
    rel_red_c: Optional[np.ndarray] = None
    high_redundant_mask: Optional[np.ndarray] = None
    well_redundant_mask: Optional[np.ndarray] = None
    deatt_norm_arr = norm_arr
    _gam_c = float(
        np.clip(
            shrinkage_gamma
            if shrinkage_gamma is not None
            else (
                DEFAULT_RESIDUAL_SHRINKAGE_GAMMA
                if converged
                else max(float(DEFAULT_RESIDUAL_SHRINKAGE_GAMMA), float(UNCONVERGED_RESIDUAL_SHRINKAGE_GAMMA))
            ),
            0.0,
            1.0,
        )
    )
    if leverage is not None and int(np.asarray(leverage).size) == norm_arr.size:
        lev_arr_c = np.asarray(leverage, dtype=np.float64).ravel()
        raw_red_c = 1.0 - w_arr * np.maximum(lev_arr_c, 0.0)
        high_redundant_mask = np.isfinite(raw_red_c) & (raw_red_c >= 0.20)
        well_redundant_mask = np.isfinite(raw_red_c) & (raw_red_c >= 0.08)
        rel_red_c = np.where(np.isfinite(raw_red_c), np.clip(raw_red_c, 0.0, 1.0), 0.5)
        eta_c = np.sqrt(rel_red_c / np.maximum((1.0 - _gam_c) * rel_red_c + _gam_c, 1.0e-12))
        deatt_norm_arr = norm_arr / np.maximum(eta_c, 0.25)

    def _eff_scale_idx(idx_in: np.ndarray, min_req: int = 6) -> np.ndarray:
        """在桶内紧凑索引上筛选高冗余/非死区子集，避免在 20 万+ 全量布尔数组上按桶重复扫描。"""
        cur_idx = idx_in
        if high_redundant_mask is not None:
            m_hi = high_redundant_mask[cur_idx]
            if int(np.count_nonzero(m_hi)) >= min_req:
                cur_idx = cur_idx[m_hi]
            elif well_redundant_mask is not None:
                m_we = well_redundant_mask[cur_idx]
                if int(np.count_nonzero(m_we)) >= min_req:
                    cur_idx = cur_idx[m_we]
        elif well_redundant_mask is not None:
            m_we = well_redundant_mask[cur_idx]
            if int(np.count_nonzero(m_we)) >= min_req:
                cur_idx = cur_idx[m_we]
        n_cur_m = int(cur_idx.size)
        if n_cur_m >= 24:
            norm_cur = norm_arr[cur_idx]
            m_pos_q = norm_cur > 2.5e-2
            n_pos_q = int(np.count_nonzero(m_pos_q))
            if (
                (n_cur_m - n_pos_q) * 5 >= n_cur_m
                and n_pos_q >= max(int(min_req), 16)
                and _fast_median_1d(norm_cur[m_pos_q]) >= 0.45
            ):
                return cur_idx[m_pos_q]
        if n_cur_m >= 32:
            norm_cur2 = norm_arr[cur_idx]
            m_pos_dof = norm_cur2 > 1.0e-4
            n_pos_dof = int(np.count_nonzero(m_pos_dof))
            if (n_cur_m - n_pos_dof) * 4 >= n_cur_m and n_pos_dof >= max(int(min_req), 24):
                return cur_idx[m_pos_dof]
        return cur_idx

    def _eff_scale_mask(m_in: np.ndarray, min_req: int = 6) -> np.ndarray:
        cur_m = m_in
        if high_redundant_mask is not None and int(np.count_nonzero(cur_m & high_redundant_mask)) >= min_req:
            cur_m = cur_m & high_redundant_mask
        elif well_redundant_mask is not None and int(np.count_nonzero(cur_m & well_redundant_mask)) >= min_req:
            cur_m = cur_m & well_redundant_mask
        n_cur_m = int(np.count_nonzero(cur_m))
        if n_cur_m >= 24:
            m_pos_q = cur_m & (norm_arr > 2.5e-2)
            n_pos_q = int(np.count_nonzero(m_pos_q))
            if (
                (n_cur_m - n_pos_q) * 5 >= n_cur_m
                and n_pos_q >= max(int(min_req), 16)
                and _fast_median_1d(norm_arr[m_pos_q]) >= 0.45
            ):
                return m_pos_q
        if n_cur_m >= 32:
            m_pos_dof = cur_m & (norm_arr > 1.0e-4)
            n_pos_dof = int(np.count_nonzero(m_pos_dof))
            if (n_cur_m - n_pos_dof) * 4 >= n_cur_m and n_pos_dof >= max(int(min_req), 24):
                return m_pos_dof
        return cur_m

    def _half_normal_quantile(p: float) -> float:
        return _half_normal_quantile_fast(p)

    def _apply_scale_memory(mem_key: int, cur_ratio: float, sample_count: int = 0) -> float:
        return apply_falsifiable_scale_memory(
            bucket_scale_memory,
            int(mem_key),
            float(cur_ratio),
            int(sample_count),
            update_scale_memory=bool(update_scale_memory),
            min_store_gate=float(inflate_gate),
            max_store_val=5000.0,
            require_cur_le=1.05,
        )

    def _bucket_threshold_idx(idx_b: np.ndarray, g_code: Optional[int], b_key: int) -> Optional[Any]:
        eff_idx = _eff_scale_idx(idx_b, min_req=max(4, min_b // 2))
        vals_b = deatt_norm_arr[eff_idx]
        scale_raw = robust_half_normal_scale(vals_b, assume_finite=True, assume_nonneg=norm_valid_nonneg)
        if (
            has_explicit_groups
            and g_code is not None
            and int(g_code) in (3, 6, 33, 36)
            and rel_red_c is not None
            and vals_b.size >= 32
        ):
            core_local = rel_red_c[idx_b] >= 0.35
            n_core_b = int(np.count_nonzero(core_local))
            if n_core_b >= 24:
                core_idx = idx_b[core_local]
                core_vals = deatt_norm_arr[core_idx]
                core_scale = robust_half_normal_scale(core_vals, assume_finite=True, assume_nonneg=norm_valid_nonneg)
                core_p25, core_p50, core_p75 = _fast_percentiles_1d(core_vals, (25.0, 50.0, 75.0))
                core_s25 = float(core_p25) / 0.31863936396437514
                core_p50 = float(core_p50)
                core_p75 = float(core_p75)
                core_q75_50 = (core_p75 / core_p50) if core_p50 > 1.0e-6 else 99.0
                if core_scale > max(scale_raw, inflate_gate) and core_s25 > 1.15 and core_q75_50 <= 3.5:
                    scale_raw = core_scale
                    eff_idx = core_idx
                    vals_b = core_vals
                elif core_scale > inflate_gate and core_s25 > 1.15 and 1.72 < core_q75_50 <= 4.5:
                    scale_q75_c = core_p75 / 1.150349380376008
                    scale_raw = max(scale_raw, min(scale_q75_c, 2.2 * core_scale))
                    eff_idx = core_idx
                    vals_b = core_vals
        sub_gauss_thr: Optional[float] = None
        sub_gauss_phys: Optional[float] = None
        phys_scale_b: Optional[float] = None
        is_pot_group = bool(has_explicit_groups and g_code is not None and int(g_code) in pot_groups)
        _w_b_sub = w_arr[eff_idx]
        _w_b_hetero_pot = bool(
            bdr_unconv_guard_enabled()
            and is_pot_group
            and _w_b_sub.size >= 32
            and float(np.max(_w_b_sub)) > 1.25 * max(float(np.min(_w_b_sub)), 1.0e-12)
        )
        p25_b_cached: Optional[float] = None
        p50_b_cached: Optional[float] = None
        if vals_b.size >= 32 and scale_raw > 1.55:
            p25_b_chk, p50_b, p75_b = _fast_percentiles_1d(vals_b, (25.0, 50.0, 75.0))
            p25_b_chk = float(p25_b_chk)
            p50_b = float(p50_b)
            p75_b = float(p75_b)
            p25_b_cached = p25_b_chk
            p50_b_cached = p50_b
            if p50_b > 1.0e-6:
                q75_50 = p75_b / p50_b
                s25_b_chk = p25_b_chk / 0.31863936396437514
                if (not is_pot_group) and 1.72 < q75_50 <= 6.0 and scale_raw > 1.6 and s25_b_chk > 1.20:
                    scale_q75 = p75_b / 1.150349380376008
                    scale_raw = max(scale_raw, min(scale_q75, 2.5 * scale_raw))
                elif (
                    m_eff >= 500
                    and rel_red_c is not None
                    and is_pot_group
                ):
                    if _w_b_hetero_pot:
                        sw_b_sub = np.sqrt(np.maximum(_w_b_sub, 1.0e-12))
                        probe_vals = vals_b / sw_b_sub
                        phys_scale_b = robust_half_normal_scale(probe_vals)
                        p50_p, p75_p = _fast_percentiles_1d(probe_vals, (50.0, 75.0))
                        p50_p = float(p50_p)
                        p75_p = float(p75_p)
                    else:
                        probe_vals = vals_b
                        p50_p = p50_b
                        p75_p = p75_b
                    m_half_est: Optional[float] = None
                    if p50_p > 1.0e-12:
                        q75_50_p = p75_p / p50_p
                        if 1.15 <= q75_50_p <= 1.60:
                            p80_p = _fast_percentile_scalar(probe_vals, 80.0)
                            if (p80_p / p50_p) <= 1.85:
                                m_half_est = max(2.0 * p50_p, p75_p / 0.75)
                        elif 1.15 <= q75_50_p <= 2.35 and probe_vals.size >= 48:
                            if not _w_b_hetero_pot:
                                p25_p = p25_b_chk
                                p30_p, p60_p, p65_p = _fast_percentiles_1d(probe_vals, (30.0, 60.0, 65.0))
                            else:
                                p25_p, p30_p, p60_p, p65_p = _fast_percentiles_1d(probe_vals, (25.0, 30.0, 60.0, 65.0))
                            p25_p = float(p25_p)
                            p30_p = float(p30_p)
                            p60_p = float(p60_p)
                            p65_p = float(p65_p)
                            _lo_u = 1.55 if bdr_unconv_guard_enabled() else 1.50
                            _hi_50_25 = 2.10 if bdr_unconv_guard_enabled() else 2.18
                            _hi_60_30 = 2.12 if bdr_unconv_guard_enabled() else 2.22
                            _hi_65_50 = 1.37 if bdr_unconv_guard_enabled() else 1.48
                            if (
                                p25_p > 1.0e-12
                                and p30_p > 1.0e-12
                                and _lo_u <= (p50_p / p25_p) <= _hi_50_25
                                and _lo_u <= (p60_p / p30_p) <= _hi_60_30
                                and (p65_p / p50_p) <= _hi_65_50
                            ):
                                m_half_est = 2.0 * p50_p
                    if m_half_est is not None:
                        s_med_b = (
                            float(np.clip(_fast_median_1d(rel_red_c[eff_idx]), 0.25, 0.92))
                            if rel_red_c is not None
                            else 0.65
                        )
                        mult_subg = max(
                            1.65,
                            math.sqrt(s_med_b) + tau_scale * math.sqrt(max(0.0, 1.0 - s_med_b) / 3.0),
                        )
                        if _w_b_hetero_pot:
                            sub_gauss_phys = float(mult_subg * m_half_est)
                        else:
                            sub_gauss_thr = max(tau_scale, mult_subg * m_half_est)
        eff_scale_b = _apply_scale_memory(int(b_key), scale_raw, sample_count=int(vals_b.size))
        if eff_scale_b <= inflate_gate:
            return None
        thr_val = max(tau_scale, tau_scale * eff_scale_b)
        if sub_gauss_thr is not None:
            subg_ratio = _apply_scale_memory(int(b_key) + 1_000_000, sub_gauss_thr / max(tau_scale, 1.0e-9), sample_count=int(vals_b.size))
            thr_val = max(tau_scale, min(thr_val, tau_scale * subg_ratio))
        _scale_c_b = float(scale_raw)
        if (
            signed_norm is not None
            and int(eff_idx.size) >= 8
        ):
            s_sub_c = signed_norm[eff_idx]
            med_s_c = _fast_median_1d(s_sub_c)
            _scale_c_b = float(robust_half_normal_scale(np.abs(s_sub_c - med_s_c), zero_floor=-1.0))
            if (
                has_explicit_groups
                and g_code is not None
                and int(g_code) in pot_groups
                and abs(med_s_c) > 2.5 * max(1.0, _scale_c_b)
            ):
                thr_cm = abs(med_s_c) + tau_scale * max(1.0, _scale_c_b * 1.25)
                thr_val = max(tau_scale, min(thr_val, thr_cm))
                if p25_b_cached is not None and p50_b_cached is not None:
                    q25_cm = p25_b_cached
                    q50_cm = p50_b_cached
                else:
                    q25_cm, q50_cm = _fast_percentiles_1d(vals_b, (25.0, 50.0))
                    q25_cm = float(q25_cm)
                    q50_cm = float(q50_cm)
                if (
                    _scale_c_b <= 1.5
                    and abs(med_s_c) > 3.0 * max(_scale_c_b, 0.25)
                    and q50_cm > 1.0e-12
                    and (q25_cm / q50_cm) >= 0.72
                ):
                    med_w_cm = _fast_median_1d(_w_b_sub)
                    hi_driver = valid & (g_arr == int(g_code)) & (w_arr >= 5.0 * max(med_w_cm, 1.0e-12)) & (norm_arr > tau_scale)
                    if np.any(hi_driver) and bucket_scale_memory is not None and update_scale_memory and int(b_key) in bucket_scale_memory:
                        bucket_scale_memory[int(b_key)] = min(
                            float(bucket_scale_memory[int(b_key)]),
                            max(1.0, _scale_c_b * 1.25),
                        )
        anti_mask_cap: Optional[float] = None
        if eff_scale_b > 12.0 and vals_b.size > 0:
            max_norm_b = float(np.max(norm_arr[idx_b]))
            med_norm_b = p50_b_cached if p50_b_cached is not None else _fast_median_1d(vals_b)
            if (
                (_scale_c_b > 12.0 or thr_val > 0.40 * max_norm_b)
                and max_norm_b >= max(15.0 * tau_scale, 3.0 * med_norm_b)
            ):
                anti_mask_cap = max(
                    tau_scale,
                    min(max(12.0 * tau_scale, 3.0 * max(med_norm_b, 1.0)), 0.40 * max_norm_b),
                )
                if anti_mask_cap < thr_val:
                    thr_val = anti_mask_cap
                    if bucket_scale_memory is not None and update_scale_memory and int(b_key) in bucket_scale_memory:
                        bucket_scale_memory[int(b_key)] = min(
                            float(bucket_scale_memory[int(b_key)]),
                            anti_mask_cap / max(tau_scale, 1.0e-9),
                        )
        if sub_gauss_phys is not None and _w_b_hetero_pot:
            p_mem_k = int(b_key) + 2_000_000
            sub_gauss_phys = apply_falsifiable_scale_memory(
                bucket_scale_memory,
                p_mem_k,
                float(sub_gauss_phys),
                int(vals_b.size),
                update_scale_memory=bool(update_scale_memory),
                min_store_gate=0.0,
            )
            sw_bm = np.sqrt(np.maximum(w_arr[idx_b], 1.0e-12))
            if phys_scale_b is not None and phys_scale_b > 0.0:
                thr_upper = np.maximum(thr_val, tau_scale * phys_scale_b * sw_bm)
            else:
                thr_upper = np.full(sw_bm.size, thr_val, dtype=np.float64)
            out_sg = np.maximum(tau_scale, np.minimum(thr_upper, sub_gauss_phys * sw_bm))
            if anti_mask_cap is not None:
                out_sg = np.minimum(out_sg, anti_mask_cap)
            return out_sg
        return thr_val

    w_safe = np.where(np.isfinite(w_arr) & (w_arr > 0.0), w_arr, 1.0)
    w_buckets = np.clip(np.floor(np.log10(np.maximum(w_safe, 1e-12))).astype(np.int64), -32, 31)
    buckets = (g_arr * 64 + (w_buckets + 32)) if has_explicit_groups else w_buckets
    valid_idx_all = np.flatnonzero(valid)
    norm_valid_nonneg = bool(valid_idx_all.size == 0 or float(norm_arr[valid_idx_all].min()) >= 0.0)
    per_row_thr: Optional[np.ndarray] = None
    min_b = (
        max(8, int(min_bucket_size))
        if has_explicit_groups
        else max(10, int(min_bucket_size))
    )
    inflate_gate = 1.35 if has_explicit_groups else 1.15
    calibrated_mask = np.zeros(norm_arr.size, dtype=bool)
    if valid_idx_all.size > 0:
        # 优先使用 C++17 O(M+K) 稳定计数分桶核替代 O(M log M) mergesort + 二次 np.unique，严格保持桶内先后顺序逐位等价
        b_valid_vals = buckets[valid_idx_all]
        nat_bp = (
            NATIVE_STABLE_BUCKET_PARTITION(valid_idx_all, b_valid_vals)
            if (NATIVE_STABLE_BUCKET_PARTITION is not None and IS_NATIVE_KERNELS_AVAILABLE())
            else None
        )
        if nat_bp is not None:
            b_sorted_idx, uniq_b, b_starts = nat_bp
            valid_buckets = uniq_b
        else:
            b_order = np.argsort(b_valid_vals, kind="mergesort")
            b_sorted_idx = valid_idx_all[b_order]
            b_sorted_keys = b_valid_vals[b_order]
            uniq_b, b_starts = np.unique(b_sorted_keys, return_index=True)
            valid_buckets = uniq_b
    else:
        b_sorted_idx = np.empty(0, dtype=np.intp)
        b_starts = np.empty(0, dtype=np.intp)
        uniq_b = np.empty(0, dtype=np.int64)
        valid_buckets = uniq_b
    if allow_inflate_small and uniq_b.size > 0:
        n_uniq_b = int(uniq_b.size)
        for bi in range(n_uniq_b):
            s0 = int(b_starts[bi])
            s1 = int(b_starts[bi + 1]) if (bi + 1 < n_uniq_b) else int(b_sorted_idx.size)
            if (s1 - s0) < min_b:
                continue
            b_val = int(uniq_b[bi])
            idx_b = b_sorted_idx[s0:s1]
            calibrated_mask[idx_b] = True
            g_cur = int(g_arr[int(idx_b[0])]) if has_explicit_groups else None
            thr_b = _bucket_threshold_idx(idx_b, g_cur, b_val)
            if thr_b is not None:
                if isinstance(thr_b, np.ndarray):
                    if np.any(thr_b > tau_scale):
                        if per_row_thr is None:
                            per_row_thr = np.full(norm_arr.size, tau_scale, dtype=np.float64)
                        per_row_thr[idx_b] = np.maximum(tau_scale, thr_b)
                elif float(thr_b) > tau_scale:
                    if per_row_thr is None:
                        per_row_thr = np.full(norm_arr.size, tau_scale, dtype=np.float64)
                    per_row_thr[idx_b] = float(thr_b)
    # 一次性按显式物理组构建紧凑升序索引映射，彻底消除后续 _apply_sparse_fallback /
    # _calibrate_rate_hetero / _calibrate_jacobian_induced_hetero 在 20 万+ 全量布尔数组上的重复 O(G*M) 扫描
    g_idx_map: Optional[Dict[int, np.ndarray]] = None
    g_uniq_order: Optional[List[int]] = None
    if has_explicit_groups and valid_idx_all.size > 0:
        g_valid_vals = g_arr[valid_idx_all]
        nat_gp = (
            NATIVE_STABLE_BUCKET_PARTITION(valid_idx_all, g_valid_vals)
            if (NATIVE_STABLE_BUCKET_PARTITION is not None and IS_NATIVE_KERNELS_AVAILABLE())
            else None
        )
        if nat_gp is not None:
            g_sorted_idx, g_uniq_arr, g_starts = nat_gp
        else:
            g_order = np.argsort(g_valid_vals, kind="mergesort")
            g_sorted_idx = valid_idx_all[g_order]
            g_sorted_keys = g_valid_vals[g_order]
            g_uniq_arr, g_starts = np.unique(g_sorted_keys, return_index=True)
        g_idx_map = {}
        g_uniq_order = []
        n_gu = int(g_uniq_arr.size)
        for gi_p in range(n_gu):
            gs0 = int(g_starts[gi_p])
            gs1 = int(g_starts[gi_p + 1]) if (gi_p + 1 < n_gu) else int(g_sorted_idx.size)
            gv_i = int(g_uniq_arr[gi_p])
            g_uniq_order.append(gv_i)
            g_idx_map[gv_i] = g_sorted_idx[gs0:gs1]

    # 对因异构权重跨越数个量级而样本不足 min_b 的稀疏子桶，按去权重的同物理量组残差尺度 norm/sqrt(w) 还原个体尺度，
    # 防止用低权主体中位数低估高权稀疏桶的正常背景噪声而造成高权正常测点批量误删；
    # 对样本数落在 [2, min_b) 的微网细分物理通道，采用下半顺序统计量无掩蔽尺度与全局背景先验的经验贝叶斯层级收缩校准，
    # 消除多能微网 3~7 测点通道跌落裸标幺阈值 3.0 的校准真空，同时对低噪声标准算例严格保持零改动退化。
    uncalibrated_idx_all = valid_idx_all[~calibrated_mask[valid_idx_all]] if valid_idx_all.size > 0 else np.empty(0, dtype=np.intp)
    _sqrt_w_cache: List[Optional[np.ndarray]] = [None]

    def _get_sqrt_w_all() -> np.ndarray:
        if _sqrt_w_cache[0] is None:
            _sqrt_w_cache[0] = np.sqrt(np.maximum(w_safe, 1e-12))
        return _sqrt_w_cache[0]

    if allow_inflate_small and uncalibrated_idx_all.size > 0:
        sqrt_w_all = _get_sqrt_w_all()

        def _apply_sparse_fallback_idx(ref_idx: np.ndarray, sparse_idx: np.ndarray, g_code: Optional[int]) -> None:
            nonlocal per_row_thr
            if sparse_idx.size == 0:
                return
            n_ref_tot = int(ref_idx.size)
            if n_ref_tot < min_b:
                if not (has_explicit_groups and n_ref_tot >= 2):
                    return
                sm_real = ref_idx[w_arr[ref_idx] > 0.5]
                sm_use = sm_real if sm_real.size >= 2 else ref_idx
                n_s = int(sm_use.size)
                if n_s < 2:
                    return
                u_norm_s = np.sort(deatt_norm_arr[sm_use])
                u_phys_s = np.sort(deatt_norm_arr[sm_use] / sqrt_w_all[sm_use])
                # 取下半顺序统计量保持 >=50% 崩溃点抗粗差零掩蔽性
                k_ord = max(0, (n_s - 1) // 2)
                p_ord = (float(k_ord) + 0.5) / float(n_s)
                # 标准半正态分位数 Phi_+^{-1}(p) = sqrt(2) * erfinv(p)，采用 Winitzki 解析反误差公式零依赖计算
                _p_cl = min(max(p_ord, 0.05), 0.95)
                _ln_t = math.log(max(1.0 - _p_cl * _p_cl, 1.0e-15))
                _a_w = 0.147
                _b_w = 2.0 / (math.pi * _a_w) + 0.5 * _ln_t
                _erfinv_p = math.sqrt(max(math.sqrt(max(_b_w * _b_w - _ln_t / _a_w, 0.0)) - _b_w, 0.0))
                z_half_q = max(math.sqrt(2.0) * _erfinv_p, 0.25)
                loc_norm_scale = float(u_norm_s[k_ord]) / z_half_q
                loc_phys_scale = float(u_phys_s[k_ord]) / z_half_q
                sm_mem_key = -30000 - int(g_code if g_code is not None else 0)
                loc_phys_scale = apply_falsifiable_scale_memory(
                    bucket_scale_memory,
                    sm_mem_key,
                    loc_phys_scale,
                    n_s,
                    update_scale_memory=False,
                    min_store_gate=0.0,
                )
                # 采用异能域留一独立先验 (Cross-Domain Leave-One-Domain-Out Prior)
                other_bg_prior = 0.0
                if g_code is not None and int(g_code) >= 10 and g_idx_map is not None and g_uniq_order is not None:
                    cur_dom = int(g_code) // 10
                    for og_i in g_uniq_order:
                        if og_i == int(g_code):
                            continue
                        og_all_idx = g_idx_map[og_i]
                        og_hi = og_all_idx[w_arr[og_all_idx] > 0.5]
                        og_idx_u = og_hi if og_hi.size >= 3 else og_all_idx
                        n_og = int(og_idx_u.size)
                        if (og_i // 10 != cur_dom and n_og >= 3) or n_og >= max(min_b, 16):
                            og_sc = robust_half_normal_scale(deatt_norm_arr[og_idx_u])
                            if og_sc > other_bg_prior:
                                other_bg_prior = og_sc
                if other_bg_prior <= inflate_gate or loc_norm_scale <= inflate_gate:
                    if bucket_scale_memory is not None and update_scale_memory:
                        apply_falsifiable_scale_memory(
                            bucket_scale_memory,
                            sm_mem_key,
                            float(u_phys_s[k_ord]) / z_half_q,
                            n_s,
                            update_scale_memory=True,
                            min_store_gate=1.0e9,
                        )
                    return
                if bucket_scale_memory is not None and update_scale_memory and loc_phys_scale > 0.0:
                    apply_falsifiable_scale_memory(
                        bucket_scale_memory,
                        sm_mem_key,
                        loc_phys_scale,
                        n_s,
                        update_scale_memory=True,
                        min_store_gate=0.0,
                    )
                lam_eb = float(n_s - 1) / float(n_s + 3)
                kappa_t = 1.0 + 1.5 / float(n_s + 1)
                sp_sw = sqrt_w_all[sparse_idx]
                loc_vec = loc_phys_scale * sp_sw
                eb_scale = kappa_t * (
                    lam_eb * loc_vec + (1.0 - lam_eb) * np.maximum(other_bg_prior, 0.65 * loc_vec)
                )
                if g_code is not None and int(g_code) in pot_groups and loc_norm_scale > inflate_gate:
                    eb_scale = np.maximum(eb_scale, kappa_t * loc_vec)
                thr_eb = np.maximum(tau_scale, tau_scale * eb_scale)
                need_eb = (eb_scale > inflate_gate) & (thr_eb > tau_scale)
                if need_eb.any():
                    if per_row_thr is None:
                        per_row_thr = np.full(norm_arr.size, tau_scale, dtype=np.float64)
                    per_row_thr[sparse_idx[need_eb]] = np.maximum(per_row_thr[sparse_idx[need_eb]], thr_eb[need_eb])
                return
            # 排除极低权伪量测(w<=0.5)与准临界零残差稀释点干扰物理残差本底估计
            real_ref_cand = ref_idx[w_arr[ref_idx] > 0.5]
            real_ref_idx = _eff_scale_idx(real_ref_cand, min_req=max(4, min_b // 2)) if real_ref_cand.size > 0 else np.empty(0, dtype=np.intp)
            use_ref_idx = real_ref_idx if real_ref_idx.size >= max(4, min_b // 2) else _eff_scale_idx(ref_idx, min_req=4)
            deatt_use_ref = deatt_norm_arr[use_ref_idx]
            sw_use_ref = sqrt_w_all[use_ref_idx]
            phys_abs = deatt_use_ref / sw_use_ref
            phys_scale = robust_half_normal_scale(phys_abs)
            sp_mem_key = -10000 - int(g_code if g_code is not None else 0)
            phys_scale = apply_falsifiable_scale_memory(
                bucket_scale_memory,
                sp_mem_key,
                phys_scale,
                int(phys_abs.size),
                update_scale_memory=bool(update_scale_memory),
                min_store_gate=0.0,
            )
            sp_sqrt_w = sqrt_w_all[sparse_idx]
            sp_scale = phys_scale * sp_sqrt_w
            sp_deatt_vals = deatt_norm_arr[sparse_idx]
            sp_norm_vals = norm_arr[sparse_idx]
            if sp_deatt_vals.size >= 3:
                s_self_sp = float(robust_half_normal_scale(sp_deatt_vals))
                self_cap_scale = max(12.0, 2.5 * max(s_self_sp, 1.0))
                if float(np.max(sp_scale)) > self_cap_scale:
                    sp_scale = np.minimum(sp_scale, self_cap_scale)
            thr_sp = np.maximum(tau_scale, tau_scale * sp_scale)
            n_sp_cnt = int(sp_norm_vals.size)
            med_w_ref = _fast_median_1d(w_arr[use_ref_idx]) if use_ref_idx.size > 0 else 1.0
            is_hi_w_sp = w_arr[sparse_idx] >= 5.0 * max(med_w_ref, 1.0e-12)
            has_hi_w_isolated = bool(n_sp_cnt <= 4 and is_hi_w_sp.any())
            sc_p_ref: Optional[float] = None
            if (
                signed_norm is not None
                and has_explicit_groups
                and g_code is not None
                and int(g_code) in pot_groups
                and use_ref_idx.size >= 8
            ):
                s_phys = signed_norm[use_ref_idx] / sw_use_ref
                med_p = _fast_median_1d(s_phys)
                sc_p = float(robust_half_normal_scale(np.abs(s_phys - med_p), zero_floor=-1.0))
                sc_p_ref = sc_p
                if abs(med_p) > 2.5 * max(sc_p, 1.0e-9):
                    thr_cm_sp = abs(med_p) * sp_sqrt_w + tau_scale * np.maximum(1.0, sc_p * sp_sqrt_w * 1.25)
                    if has_hi_w_isolated:
                        thr_hi_cm = tau_scale * np.maximum(1.0, sc_p * sp_sqrt_w * 1.25)
                        thr_cm_eff = np.where(is_hi_w_sp, thr_hi_cm, thr_cm_sp)
                        thr_sp = np.maximum(tau_scale, np.minimum(thr_sp, thr_cm_eff))
                        sp_scale = np.minimum(sp_scale, thr_sp / max(tau_scale, 1.0e-9))
                        if bucket_scale_memory is not None and update_scale_memory and sp_mem_key in bucket_scale_memory:
                            bucket_scale_memory[sp_mem_key] = min(float(bucket_scale_memory[sp_mem_key]), max(sc_p, 0.0))
                    else:
                        thr_sp = np.maximum(tau_scale, np.minimum(thr_sp, thr_cm_sp))
            if sp_norm_vals.size > 0:
                max_norm_sp = float(np.max(sp_norm_vals))
                ref_norm_med = _fast_median_1d(deatt_use_ref) if deatt_use_ref.size > 0 else 0.0
                sp_med_self = _fast_median_1d(sp_deatt_vals) if sp_deatt_vals.size >= 3 else ref_norm_med
                bg_med_sp = min(ref_norm_med, sp_med_self) if sp_deatt_vals.size >= 3 else ref_norm_med
                # 泛化高权稀疏桶断层反掩蔽：当稀疏高权桶样本数略超 4（如 5~20 条）但最大值显著高于桶自身中位数
                # 及同组基准中位数（明确存在单/少数高权霸主坏表，而非整桶普遍高噪）时，防止低权残差放大将元凶吞没。
                has_hi_w_outlier_gap = bool(
                    is_hi_w_sp.any()
                    and max_norm_sp >= max(2.5 * tau_scale, 3.5 * max(sp_med_self, 1.0), 3.5 * max(ref_norm_med, 1.0))
                )
                if (
                    (float(np.max(sp_scale)) > 12.0 or float(np.max(thr_sp)) > 0.40 * max_norm_sp)
                    and max_norm_sp >= max(15.0 * tau_scale, 2.5 * max(bg_med_sp, 1.0))
                ):
                    anti_mask_sp = max(
                        tau_scale,
                        min(max(12.0 * tau_scale, 3.0 * max(bg_med_sp, 1.0)), 0.40 * max_norm_sp),
                    )
                    thr_sp = np.minimum(thr_sp, anti_mask_sp)
                    sp_scale = np.minimum(sp_scale, anti_mask_sp / max(tau_scale, 1.0e-9))
                elif (
                    (has_hi_w_isolated or has_hi_w_outlier_gap)
                    and max_norm_sp >= 2.5 * tau_scale
                    and bool((is_hi_w_sp & (thr_sp > 0.60 * max_norm_sp)).any())
                ):
                    hi_floor_sp = (
                        max(tau_scale, 0.45 * max_norm_sp, 2.5 * sp_med_self)
                        if (has_hi_w_outlier_gap and not has_hi_w_isolated)
                        else max(tau_scale, 0.40 * max_norm_sp)
                    )
                    hi_cap_vec = np.full(n_sp_cnt, hi_floor_sp, dtype=np.float64)
                    if sc_p_ref is not None and sc_p_ref > 0.0:
                        hi_cap_vec = np.minimum(
                            hi_cap_vec,
                            np.maximum(
                                max(tau_scale, 2.5 * sp_med_self) if (has_hi_w_outlier_gap and not has_hi_w_isolated) else tau_scale,
                                tau_scale * np.maximum(1.0, sc_p_ref * sp_sqrt_w * 1.5),
                            ),
                        )
                    hi_cap_vec = np.maximum(tau_scale, hi_cap_vec)
                    thr_sp = np.where(is_hi_w_sp, np.minimum(thr_sp, hi_cap_vec), thr_sp)
                    sp_scale = np.minimum(sp_scale, thr_sp / max(tau_scale, 1.0e-9))
            need_up = (sp_scale > inflate_gate) & (thr_sp > tau_scale)
            if need_up.any():
                if per_row_thr is None:
                    per_row_thr = np.full(norm_arr.size, tau_scale, dtype=np.float64)
                per_row_thr[sparse_idx[need_up]] = np.maximum(per_row_thr[sparse_idx[need_up]], thr_sp[need_up])

        if has_explicit_groups and g_idx_map is not None and g_uniq_order is not None:
            for g_i in g_uniq_order:
                ref_g_idx = g_idx_map[g_i]
                sp_g_idx = ref_g_idx[~calibrated_mask[ref_g_idx]]
                if sp_g_idx.size > 0:
                    _apply_sparse_fallback_idx(ref_g_idx, sp_g_idx, g_i)
        else:
            _apply_sparse_fallback_idx(valid_idx_all, uncalibrated_idx_all, None)

    # 双端下界异方差学生化校准（Bi-Bounded Heteroscedastic Studentization）：
    # 全流程在紧凑索引切片上运算并合并多重分位数查询，严格 0-ULP 等价且免除 20 万全长数组扫描。
    if allow_inflate_small and has_bi_mag:
        sqrt_w_all = _get_sqrt_w_all()
        zv_arr = np.asarray(z_values, dtype=np.float64).ravel()
        ze_arr = np.asarray(z_est, dtype=np.float64).ravel()
        same_sign = np.isfinite(zv_arr) & np.isfinite(ze_arr) & ((zv_arr * ze_arr) > 0.0)
        mu_arr = np.where(same_sign, np.minimum(np.abs(zv_arr), np.abs(ze_arr)), 0.0)
        rate_set = {int(g) for g in rate_group_ids} if rate_group_ids else set()

        def _calibrate_rate_hetero_idx(chan_idx: np.ndarray, g_key: int = 0) -> None:
            nonlocal per_row_thr
            if chan_idx.size < 16:
                return
            w_ch = w_arr[chan_idx]
            apply_idx = chan_idx if bool((w_ch > 0.0).all()) else chan_idx[w_ch > 0.0]
            if apply_idx.size < 16:
                return
            w_ap = w_arr[apply_idx]
            hw_idx = apply_idx[w_ap > 0.5]
            stat_base_idx = hw_idx if hw_idx.size >= 16 else apply_idx
            stat_idx = _eff_scale_idx(stat_base_idx, min_req=16)
            n_stat_c = int(stat_idx.size)
            if n_stat_c < 16:
                return
            mu_c = mu_arr[stat_idx]
            q50_mu, q88_mu = _fast_percentiles_1d(mu_c, (50.0, 88.0))
            q50_mu = float(q50_mu)
            q88_mu = float(q88_mu)
            if q88_mu <= 1.0e-4 or q88_mu < 1.6 * max(q50_mu, 1.0e-6):
                return
            q45_mu, q65_mu_raw = _fast_percentiles_1d(mu_c, (45.0, 65.0))
            q45_mu = float(q45_mu)
            q65_mu = max(float(q65_mu_raw), 1.0e-4)
            light_local = mu_c <= q45_mu
            heavy_local = mu_c >= q65_mu
            if int(np.count_nonzero(heavy_local)) < 6 or int(np.count_nonzero(light_local)) < 6:
                return

            sw_stat = sqrt_w_all[stat_idx]
            deatt_stat = deatt_norm_arr[stat_idx]
            sw_mu_h = sw_stat[heavy_local] * mu_c[heavy_local]
            norm_h = deatt_stat[heavy_local]
            norm_l = deatt_stat[light_local]
            if norm_h.size >= 16 and _fast_percentile_scalar(norm_h, 80.0) > 1.8:
                pos_h_m = norm_h > 2.0e-2
                n_pos_h = int(np.count_nonzero(pos_h_m))
                if (norm_h.size - n_pos_h) * 4 >= norm_h.size and n_pos_h >= 8:
                    norm_h = norm_h[pos_h_m]
                    sw_mu_h = sw_mu_h[pos_h_m]
            if norm_l.size >= 16 and _fast_percentile_scalar(norm_l, 80.0) > 1.8:
                pos_l_m = norm_l > 2.0e-2
                n_pos_l = int(np.count_nonzero(pos_l_m))
                if (norm_l.size - n_pos_l) * 4 >= norm_l.size and n_pos_l >= 8:
                    norm_l = norm_l[pos_l_m]

            s_light = float(robust_half_normal_scale(norm_l))
            s_heavy = float(robust_half_normal_scale(norm_h))
            is_pot_het = bool(has_explicit_groups and int(g_key) in pot_groups)
            _rho_het_cache: List[Optional[float]] = [None]

            def _get_rho_het() -> float:
                if _rho_het_cache[0] is None:
                    if is_pot_het and res_vec_safe is not None:
                        phys_r_stat = np.abs(res_vec_safe[stat_idx])
                        _rho_het_cache[0] = _spearman_corr_fast(mu_c, phys_r_stat)
                    else:
                        sw_mu_stat = sw_stat * mu_c
                        _rho_het_cache[0] = _spearman_corr_fast(sw_mu_stat, deatt_stat)
                return float(_rho_het_cache[0])

            het_identifiable = (s_heavy > 1.25 * max(1.0, s_light)) and (_get_rho_het() > 0.15)
            alpha_cap_het = 0.15 if is_pot_het else 0.85
            ref_sw_mu_med = _fast_median_1d(sw_mu_h)
            het_extreme_tail_only = False
            if het_identifiable:
                excess_h = np.sqrt(np.maximum(0.0, norm_h * norm_h - s_light * s_light))
                rel_h = excess_h / np.maximum(sw_mu_h, 1.0e-9)
                alpha_cur = min(robust_half_normal_scale(rel_h, zero_floor=-1.0), alpha_cap_het)
            else:
                alpha_cur = 0.0
                if not is_pot_het:
                    tail_mu_cut = max(20.0, 10.0 * q65_mu)
                    tail_local = mu_c >= tail_mu_cut
                    if int(np.count_nonzero(tail_local)) >= 6:
                        norm_t = deatt_stat[tail_local]
                        mu_t = mu_c[tail_local]
                        s_tail = float(robust_half_normal_scale(norm_t))
                        sw_mu_t = sw_stat[tail_local] * mu_t
                        excess_t = np.sqrt(np.maximum(0.0, norm_t * norm_t - s_light * s_light))
                        rel_t = excess_t / np.maximum(sw_mu_t, 1.0e-9)
                        alpha_t = float(robust_half_normal_scale(rel_t, zero_floor=-1.0))
                        med_sw_t = _fast_median_1d(sw_mu_t)
                        max_sw_t = float(np.max(sw_mu_t))
                        tail_med_trigger = (
                            s_tail > 1.35 * max(1.0, s_light)
                            and 0.0 < alpha_t <= 0.03
                            and alpha_t * med_sw_t > 1.35
                        )
                        ext_tail_hi_cnt = int(
                            np.count_nonzero((mu_t >= 300.0) & (alpha_t * sw_mu_t > 1.5))
                        )
                        tail_extreme_trigger = (
                            (not tail_med_trigger)
                            and n_stat_c >= 100
                            and s_light < 0.15
                            and s_heavy < 0.50
                            and ext_tail_hi_cnt >= 3
                            and s_tail > 1.5 * max(s_light, 1.0e-4)
                            and 0.0 < alpha_t <= 0.010
                            and alpha_t * max_sw_t > 1.5
                            and _get_rho_het() > 0.15
                        )
                        if tail_med_trigger or tail_extreme_trigger:
                            het_identifiable = True
                            alpha_cur = alpha_t
                            ref_sw_mu_med = med_sw_t if tail_med_trigger else max_sw_t
                            het_extreme_tail_only = bool(tail_extreme_trigger)

            het_mem_key = -20000 - int(g_key)
            het_n_key = ("__n__", het_mem_key)
            het_ext_key = ("__ext__", het_mem_key)
            alpha_eff = alpha_cur
            if bucket_scale_memory is not None and het_mem_key in bucket_scale_memory:
                mem_a = float(bucket_scale_memory[het_mem_key])
                n_ref_h = int(bucket_scale_memory.get(het_n_key, 0)) if isinstance(bucket_scale_memory, dict) else 0
                mem_ext_only = bool(bucket_scale_memory.get(het_ext_key, False)) if isinstance(bucket_scale_memory, dict) else False
                if n_ref_h > 0 and n_stat_c <= n_ref_h:
                    frac_h = min(0.85, max(0.0, 1.0 - float(n_stat_c) / float(n_ref_h)))
                    rho_tr_h = _half_normal_quantile(0.5 * (1.0 - frac_h)) / 0.6744897501960817
                else:
                    rho_tr_h = 1.0
                if (
                    n_ref_h > 0
                    and n_stat_c > 0
                    and (
                        (not het_identifiable)
                        or (mem_a > 0.0 and alpha_cur < 0.55 * max(rho_tr_h, 0.25) * mem_a)
                    )
                ):
                    if update_scale_memory:
                        if alpha_cur > 0.0 and alpha_cur * ref_sw_mu_med > 1.35:
                            bucket_scale_memory[het_mem_key] = alpha_cur
                            bucket_scale_memory[het_n_key] = n_stat_c
                            bucket_scale_memory[het_ext_key] = bool(het_extreme_tail_only)
                        else:
                            bucket_scale_memory.pop(het_mem_key, None)
                            bucket_scale_memory.pop(het_n_key, None)
                            bucket_scale_memory.pop(het_ext_key, None)
                    alpha_eff = alpha_cur
                else:
                    alpha_eff = max(alpha_cur, 0.92 * mem_a)
                    if mem_ext_only and (alpha_cur <= 0.0 or het_extreme_tail_only):
                        het_extreme_tail_only = True
            if alpha_eff * ref_sw_mu_med <= 1.35:
                return
            if bucket_scale_memory is not None and update_scale_memory:
                prev_a = float(bucket_scale_memory.get(het_mem_key, 0.0))
                if alpha_eff >= prev_a:
                    bucket_scale_memory[het_mem_key] = alpha_eff
                    bucket_scale_memory[het_n_key] = n_stat_c
                    bucket_scale_memory[het_ext_key] = bool(het_extreme_tail_only)
            idx_c = apply_idx[mu_arr[apply_idx] >= 250.0] if het_extreme_tail_only else apply_idx
            if idx_c.size == 0:
                return
            base_add = (
                (per_row_thr[idx_c] / max(tau_scale, 1.0e-9))
                if per_row_thr is not None
                else np.ones(idx_c.size, dtype=np.float64)
            )
            base_add = np.maximum(base_add, 1.0)
            mult_term = alpha_eff * sqrt_w_all[idx_c] * mu_arr[idx_c]
            het_scale = np.sqrt(base_add * base_add + mult_term * mult_term)
            thr_het = tau_scale * het_scale
            need_het = (het_scale > inflate_gate) & (thr_het > tau_scale)
            if need_het.any():
                if per_row_thr is None:
                    per_row_thr = np.full(norm_arr.size, tau_scale, dtype=np.float64)
                per_row_thr[idx_c[need_het]] = np.maximum(per_row_thr[idx_c[need_het]], thr_het[need_het])

        if has_explicit_groups and g_idx_map is not None and g_uniq_order is not None:
            pot_sig_rel_map: Dict[int, float] = {}
            for g_int in g_uniq_order:
                g_idx = g_idx_map[g_int]
                if g_int in rate_set:
                    _calibrate_rate_hetero_idx(g_idx, g_int)
                elif g_int in pot_groups and res_vec_safe is not None:
                    zv_g = zv_arr[g_idx]
                    pm_idx = g_idx[np.isfinite(zv_g)]
                    if pm_idx.size >= 24:
                        hw_pm_idx = pm_idx[w_arr[pm_idx] > 0.5]
                        stat_pm_idx = hw_pm_idx if hw_pm_idx.size >= 16 else pm_idx
                        zv_stat_pm = zv_arr[stat_pm_idx]
                        pos_zv = zv_stat_pm[zv_stat_pm > 0.0]
                        if pos_zv.size >= 16:
                            med_pot = _fast_median_1d(pos_zv)
                            if med_pot >= 5.0:
                                mu_pm = mu_arr[stat_pm_idx]
                                q50_mu_p, q88_mu_p = _fast_percentiles_1d(mu_pm, (50.0, 88.0))
                                q50_mu_p = float(q50_mu_p)
                                q88_mu_p = float(q88_mu_p)
                                is_multizone_pot = (
                                    q88_mu_p > 1.0e-4 and q88_mu_p >= 1.8 * max(q50_mu_p, 1.0e-6)
                                )
                                if is_multizone_pot:
                                    _calibrate_rate_hetero_idx(pm_idx, g_int)
                                else:
                                    zv_pm = zv_arr[pm_idx]
                                    apply_band_local = (zv_pm >= 0.70 * med_pot) & (zv_pm <= 1.30 * med_pot)
                                    core_stat_local = (zv_stat_pm >= 0.65 * med_pot) & (zv_stat_pm <= 1.35 * med_pot)
                                    core_stat_idx = stat_pm_idx[core_stat_local]
                                    n_core_stat_p = int(core_stat_idx.size)
                                    res_abs_core = np.abs(res_vec_safe[core_stat_idx])
                                    anc_local = res_abs_core > 2.0e-3 * med_pot
                                    n_anc_p = int(np.count_nonzero(anc_local))
                                    sig_rel_p = 0.0
                                    if n_anc_p >= 12 and n_core_stat_p > 0 and n_anc_p >= int(0.40 * n_core_stat_p):
                                        rel_err_anc = res_abs_core[anc_local] / max(med_pot, 1.0)
                                        sig_rel_p = min(robust_half_normal_scale(rel_err_anc), 0.25)
                                    if g_int in (6, 36):
                                        sup_sig = float(pot_sig_rel_map.get(g_int - 3, 0.0))
                                        if sup_sig >= 0.015:
                                            sig_rel_p = max(sig_rel_p, 0.65 * sup_sig)
                                    p_mem_key = -25000 - g_int
                                    sig_rel_p = apply_falsifiable_scale_memory(
                                        bucket_scale_memory,
                                        p_mem_key,
                                        sig_rel_p,
                                        int(stat_pm_idx.size),
                                        update_scale_memory=bool(update_scale_memory),
                                        min_store_gate=0.015,
                                        max_store_val=0.25,
                                    )
                                    if sig_rel_p >= 0.015:
                                        pot_sig_rel_map[g_int] = sig_rel_p
                                        idx_pm = pm_idx[apply_band_local]
                                        if idx_pm.size > 0:
                                            mu_pot_sub = np.minimum(np.abs(zv_arr[idx_pm]), 1.30 * med_pot)
                                            gam_p = float(_gam_c)
                                            s_pm = rel_red_c[idx_pm] if rel_red_c is not None else np.full(idx_pm.size, 0.5)
                                            proj_gain_pm = 1.0 / np.sqrt(np.maximum((1.0 - gam_p) * s_pm + gam_p, max(gam_p, 1.0e-12)))
                                            rel_ind_scale = sig_rel_p * sqrt_w_all[idx_pm] * mu_pot_sub * proj_gain_pm
                                            base_pm = (
                                                (per_row_thr[idx_pm] / max(tau_scale, 1.0e-9))
                                                if per_row_thr is not None
                                                else np.ones(idx_pm.size, dtype=np.float64)
                                            )
                                            comb_pm = np.sqrt(np.maximum(base_pm, 1.0) ** 2 + rel_ind_scale ** 2)
                                            thr_pm = tau_scale * comb_pm
                                            need_pm = (comb_pm > inflate_gate) & (thr_pm > tau_scale)
                                            if need_pm.any():
                                                if per_row_thr is None:
                                                    per_row_thr = np.full(norm_arr.size, tau_scale, dtype=np.float64)
                                                per_row_thr[idx_pm[need_pm]] = np.maximum(per_row_thr[idx_pm[need_pm]], thr_pm[need_pm])
        else:
            _calibrate_rate_hetero_idx(valid_idx_all, 0)
            if per_row_thr is None:
                real_w_idx2 = valid_idx_all[w_arr[valid_idx_all] > 0.5]
                bg_idx2 = real_w_idx2 if real_w_idx2.size >= 10 else valid_idx_all
                bg_all2 = robust_half_normal_scale(deatt_norm_arr[bg_idx2])
                bg_all2 = apply_falsifiable_scale_memory(
                    bucket_scale_memory,
                    -99998,
                    bg_all2,
                    int(bg_idx2.size),
                    update_scale_memory=bool(update_scale_memory),
                    min_store_gate=1.35,
                    max_store_val=25.0,
                    require_cur_le=1.05,
                )
                if bg_all2 > 1.35:
                    return float(tau_scale * bg_all2), None

    # 雅可比状态微扰诱导异方差正交包络（全紧凑索引 + 合并分位数，严格 0-ULP 等价）
    has_jac_norms = (
        jacobian_row_norms is not None
        and int(np.asarray(jacobian_row_norms).size) == norm_arr.size
    )
    if allow_inflate_small and has_jac_norms:
        sqrt_w_all = _get_sqrt_w_all()
        nu_raw = np.maximum(np.asarray(jacobian_row_norms, dtype=np.float64).ravel(), 0.0)
        rate_set_j = {int(g) for g in rate_group_ids} if rate_group_ids else set()

        def _calibrate_jacobian_induced_hetero_idx(chan_idx: np.ndarray, g_key: int = 0) -> None:
            nonlocal per_row_thr
            if chan_idx.size < 16:
                return
            nu_ch = nu_raw[chan_idx]
            apply_mask_ch = (w_arr[chan_idx] > 0.0) & np.isfinite(nu_ch) & (nu_ch > 1.0e-12)
            apply_idx = chan_idx[apply_mask_ch]
            if apply_idx.size < 16:
                return
            hw_idx_j = apply_idx[w_arr[apply_idx] > 0.5]
            stat_base_j = hw_idx_j if hw_idx_j.size >= 16 else apply_idx
            stat_idx_j = _eff_scale_idx(stat_base_j, min_req=12)
            nu_s = nu_raw[stat_idx_j]
            if nu_s.size < 12:
                return
            med_nu, q88_nu, q95_nu = _fast_percentiles_1d(nu_s, (50.0, 88.0, 95.0))
            med_nu = float(med_nu)
            q88_nu = float(q88_nu)
            q95_nu = float(q95_nu)
            if med_nu <= 1.0e-12:
                return
            cap_hi_nu = 500.0 * med_nu
            nu_cap_s = np.minimum(nu_s, cap_hi_nu)
            sw_nu_s = sqrt_w_all[stat_idx_j] * nu_cap_s
            med_sw_nu, q88_sw_nu = _fast_percentiles_1d(sw_nu_s, (50.0, 88.0))
            med_sw_nu = float(med_sw_nu)
            q88_sw_nu = float(q88_sw_nu)
            tail_cluster_only = False
            high_local: Optional[np.ndarray] = None
            deatt_stat_j = deatt_norm_arr[stat_idx_j]
            if q88_nu >= 2.5 * med_nu:
                high_cut = max(_fast_percentile_scalar(nu_s, 75.0), 2.0 * med_nu)
                high_local = nu_s >= high_cut
            else:
                if nu_s.size >= 32 and med_sw_nu > 1.0e-12 and q88_sw_nu >= 3.0 * med_sw_nu:
                    sw_cut = max(_fast_percentile_scalar(sw_nu_s, 75.0), 2.2 * med_sw_nu)
                    cand_local = sw_nu_s >= sw_cut
                    if int(np.count_nonzero(cand_local)) >= 12 and _fast_median_1d(deatt_stat_j[cand_local]) > 2.5:
                        high_local = cand_local
                if high_local is None and nu_s.size >= 40 and q95_nu >= 4.0 * med_nu:
                    tail_cluster_only = True
                    high_cut = max(_fast_percentile_scalar(nu_s, 90.0), 3.0 * med_nu)
                    high_local = nu_s >= high_cut
            if high_local is None or int(np.count_nonzero(high_local)) < 6:
                return
            low_local = ~high_local
            s_low_j = (
                float(robust_half_normal_scale(deatt_stat_j[low_local]))
                if int(np.count_nonzero(low_local)) >= 6
                else 0.0
            )
            sw_nu_h = sw_nu_s[high_local]
            norm_hj = deatt_stat_j[high_local]
            if norm_hj.size >= 12 and _fast_percentile_scalar(norm_hj, 80.0) > 1.8:
                pos_hj = norm_hj > 2.0e-2
                n_pos_hj = int(np.count_nonzero(pos_hj))
                if (norm_hj.size - n_pos_hj) * 4 >= norm_hj.size and n_pos_hj >= 6:
                    norm_hj = norm_hj[pos_hj]
                    sw_nu_h = sw_nu_h[pos_hj]
            s_high_j = float(robust_half_normal_scale(norm_hj))
            _rho_jac_cache: List[Optional[float]] = [None]

            def _get_rho_jac() -> float:
                if _rho_jac_cache[0] is None:
                    _rho_jac_cache[0] = _spearman_corr_fast(sw_nu_s, deatt_stat_j)
                return float(_rho_jac_cache[0])

            jac_identifiable = False
            if s_high_j > 1.25 * max(1.0, s_low_j):
                top_tier_ok = True
                if norm_hj.size >= 6 and sw_nu_h.size == norm_hj.size:
                    k_top = max(4, norm_hj.size // 3)
                    if k_top < norm_hj.size:
                        top_pos = np.argpartition(sw_nu_h, norm_hj.size - k_top)[-k_top:]
                        s_top_j = float(robust_half_normal_scale(norm_hj[top_pos]))
                    else:
                        s_top_j = float(robust_half_normal_scale(norm_hj))
                    top_tier_ok = s_top_j > 1.15 * max(1.0, s_low_j)
                if top_tier_ok:
                    jac_identifiable = bool(tail_cluster_only or _get_rho_jac() > 0.15)
            if jac_identifiable:
                excess_hj = np.sqrt(np.maximum(0.0, norm_hj * norm_hj - s_low_j * s_low_j))
                sigma_x_ind_cur = robust_half_normal_scale(
                    excess_hj / np.maximum(sw_nu_h, 1.0e-12),
                    zero_floor=-1.0,
                )
            else:
                sigma_x_ind_cur = 0.0

            sigma_x_body_cur = 0.0
            if nu_s.size >= 32 and med_sw_nu > 1.0e-12 and q88_sw_nu >= 2.5 * med_sw_nu:
                sw_body_cut = max(_fast_percentile_scalar(sw_nu_s, 75.0), 2.2 * med_sw_nu)
                body_local = (nu_s >= 0.4 * med_nu) & (nu_s <= 4.0 * med_nu) & (sw_nu_s >= sw_body_cut)
                n_body_j = int(np.count_nonzero(body_local))
                if n_body_j >= 12 and _fast_median_1d(deatt_stat_j[body_local]) > 2.5:
                    low_b_local = ~body_local
                    s_low_bj = (
                        float(robust_half_normal_scale(deatt_stat_j[low_b_local]))
                        if int(np.count_nonzero(low_b_local)) >= 6
                        else 0.0
                    )
                    norm_bj = deatt_stat_j[body_local]
                    sw_nu_b = sw_nu_s[body_local]
                    k_top_b = max(4, norm_bj.size // 3)
                    if k_top_b < norm_bj.size:
                        top_b_pos = np.argpartition(sw_nu_b, norm_bj.size - k_top_b)[-k_top_b:]
                        s_top_bj = float(robust_half_normal_scale(norm_bj[top_b_pos]))
                    else:
                        s_top_bj = float(robust_half_normal_scale(norm_bj))
                    if (
                        float(robust_half_normal_scale(norm_bj)) > 1.25 * max(1.0, s_low_bj)
                        and s_top_bj > 1.15 * max(1.0, s_low_bj)
                        and _get_rho_jac() > 0.15
                    ):
                        excess_bj = np.sqrt(np.maximum(0.0, norm_bj * norm_bj - s_low_bj * s_low_bj))
                        sigma_x_body_cur = robust_half_normal_scale(
                            excess_bj / np.maximum(sw_nu_b, 1.0e-12),
                            zero_floor=-1.0,
                        )

            jac_mem_key = -40000 - int(g_key)
            body_mem_key = -45000 - int(g_key)
            n_stat_j = int(nu_s.size)

            def _resolve_jac_mem(mkey: int, cur_v: float, identifiable: bool, n_now: int, min_prod_scale: float, gate_prod: float) -> float:
                nkey = ("__n__", mkey)
                if bucket_scale_memory is not None and mkey in bucket_scale_memory:
                    mv = float(bucket_scale_memory[mkey])
                    n_ref_j = int(bucket_scale_memory.get(nkey, 0)) if isinstance(bucket_scale_memory, dict) else 0
                    if n_ref_j > 0 and n_now > 0 and n_now <= n_ref_j:
                        fj = min(0.85, max(0.0, 1.0 - float(n_now) / float(n_ref_j)))
                        rtr = _half_normal_quantile(0.5 * (1.0 - fj)) / 0.6744897501960817
                    else:
                        rtr = 1.0
                    if (
                        n_ref_j > 0
                        and n_now > 0
                        and (
                            (not identifiable)
                            or (mv > 0.0 and cur_v < 0.55 * max(rtr, 0.25) * mv)
                        )
                    ):
                        if update_scale_memory:
                            if cur_v > 0.0 and cur_v * min_prod_scale > gate_prod:
                                bucket_scale_memory[mkey] = cur_v
                                bucket_scale_memory[nkey] = n_now
                            else:
                                bucket_scale_memory.pop(mkey, None)
                                bucket_scale_memory.pop(nkey, None)
                        return cur_v
                    return max(cur_v, 0.92 * mv)
                return cur_v

            med_sw_h_j = _fast_median_1d(sw_nu_h)
            sigma_x_ind = _resolve_jac_mem(jac_mem_key, sigma_x_ind_cur, jac_identifiable, n_stat_j, med_sw_h_j, 1.65)
            sigma_x_body = _resolve_jac_mem(body_mem_key, sigma_x_body_cur, sigma_x_body_cur > 0.0, n_stat_j, max(med_sw_nu, 1.0e-12), 0.65)
            has_ind_eff = sigma_x_ind * med_sw_h_j > 1.65
            has_body_eff = sigma_x_body * max(med_sw_nu, 1.0e-12) > 0.65
            if not has_ind_eff and not has_body_eff:
                return
            if bucket_scale_memory is not None and update_scale_memory:
                if has_ind_eff and sigma_x_ind >= float(bucket_scale_memory.get(jac_mem_key, 0.0)):
                    bucket_scale_memory[jac_mem_key] = sigma_x_ind
                    bucket_scale_memory[("__n__", jac_mem_key)] = n_stat_j
                if has_body_eff and sigma_x_body >= float(bucket_scale_memory.get(body_mem_key, 0.0)):
                    bucket_scale_memory[body_mem_key] = sigma_x_body
                    bucket_scale_memory[("__n__", body_mem_key)] = n_stat_j
            idx_j = apply_idx
            nu_apply_j = nu_raw[idx_j]
            sw_apply_j = sqrt_w_all[idx_j]
            base_cur = (
                (per_row_thr[idx_j] / max(tau_scale, 1.0e-9))
                if per_row_thr is not None
                else np.ones(idx_j.size, dtype=np.float64)
            )
            base_cur = np.maximum(base_cur, 1.0)
            ind_term = (
                sigma_x_ind * sw_apply_j * np.minimum(nu_apply_j, cap_hi_nu)
                if has_ind_eff
                else np.zeros(idx_j.size, dtype=np.float64)
            )
            if tail_cluster_only:
                ind_term = np.where(nu_apply_j >= 2.5 * med_nu, ind_term, 0.0)
            if has_body_eff:
                nu_body_cap = np.minimum(nu_apply_j, 6.0 * med_nu)
                ind_term = np.maximum(ind_term, sigma_x_body * sw_apply_j * nu_body_cap)
            comb_scale = np.sqrt(base_cur * base_cur + ind_term * ind_term)
            thr_ind = tau_scale * comb_scale
            need_ind = (comb_scale > inflate_gate) & (thr_ind > tau_scale)
            if need_ind.any():
                if per_row_thr is None:
                    per_row_thr = np.full(norm_arr.size, tau_scale, dtype=np.float64)
                per_row_thr[idx_j[need_ind]] = np.maximum(per_row_thr[idx_j[need_ind]], thr_ind[need_ind])

        if has_explicit_groups and g_idx_map is not None and g_uniq_order is not None:
            for g_i in g_uniq_order:
                if g_i in rate_set_j:
                    _calibrate_jacobian_induced_hetero_idx(g_idx_map[g_i], g_i)
        else:
            _calibrate_jacobian_induced_hetero_idx(valid_idx_all, 0)

    # 相对权重标尺欠标定学生化校准（Under-Scaled Relative-Weight Heteroscedastic Studentization）：
    # 当用户提供的权重矩阵为无量纲相对权重 W = c * Sigma^{-1} (c << 1) 时，标称归一化残差整体缩小 sqrt(c) 倍，
    # 导致固定绝对阈值 base_threshold 丧失检出力。在已收敛且高冗余真实测点桶满足连续统计噪声分布、
    # 且半正态稳健尺度显著落入欠标定区间 [1e-4, 0.30]（远低于标准逆方差 1.0 且远高于浮点舍入误差）时，
    # 基于正交方差分解模型：
    #   Var(r_tilde_i) = s_0^2 + (alpha_rel * sqrt(w_i) * mu_i)^2 + (sigma_x * sqrt(w_i) * nu_i)^2
    # 联合估计加性底噪 s_0、同号双端下界乘性噪声斜率 alpha_rel 与高导纳状态噪声投影 sigma_x，
    # 再乘以有限样本 UCB + FWER 学生化门限，实现低误报、高召回；
    # 对标准逆方差权重 (scale ~ 1.0) 与无噪精确数据 (scale < 1e-4) 100% 零触发、零扰动。
    # 当全网真实测点整体（含全部子桶）稳健尺度落入欠标定区间 [1e-4, 0.35]，且未触发高噪上调的测点占
    # 绝对主体（>=80%，即仅极少数局部高权异构小桶触发上调，而非整类主通道高噪）时，确认为整体欠标定相对权重标尺；
    # 逐桶内部仍严格跳过已上调桶，标准逆方差与跨量纲双模高噪系统（如 33% 高噪电压组）保持 100% 零触发。
    _allow_under_calib = False
    if converged and n_valid >= 16:
        _g_real_u = valid & (w_arr > 0.5)
        _g_all_u = _g_real_u if int(np.count_nonzero(_g_real_u)) >= 16 else valid
        _un_up_ok = True
        if per_row_thr is not None:
            _un_up_u = per_row_thr <= tau_scale + 1.0e-12
            _n_all_u = int(np.count_nonzero(_g_all_u))
            _n_un_up_u = int(np.count_nonzero(_g_all_u & _un_up_u))
            _un_up_ok = (_n_un_up_u >= 16) and (float(_n_un_up_u) / float(max(_n_all_u, 1)) >= 0.80)
        # 护栏 A（标称粗差风暴优先剥离原则）：若当前活跃非保护实测中仍存在
        # 1) 巨型显性粗差（norm > max(3.0 * tau_scale, 15.0)），或
        # 2) 已有子桶触发高噪上调且存在标称超限粗差（norm > max(1.25 * tau_scale, 4.5)），或
        # 3) 多点标称超限中等粗差未清零（>= 6 条 norm > tau_scale，如风暴残余涂抹态，典型如 case3120sp_acdc），
        # 本轮暂不激活欠标定向下压缩其它桶门限，坚持先剥离标称层显性粗差、消除局部杠杆涂抹后再进入精细欠标定检出；
        # 对无大面积涂抹的温和欠标定单桶（仅极少数 1~4 条离群）仍保持 100% 灵敏检出。
        _has_pending_nominal_gross = False
        if _un_up_ok and np.any(valid):
            _cur_up_thr = (
                per_row_thr[valid]
                if per_row_thr is not None
                else np.full(int(np.count_nonzero(valid)), tau_scale, dtype=np.float64)
            )
            _has_any_inflated_bucket = bool(per_row_thr is not None and np.any(per_row_thr[valid] > tau_scale + 1.0e-12))
            _severe_gross_gate = np.maximum(_cur_up_thr, max(3.0 * tau_scale, 15.0))
            _has_pending_nominal_gross = bool(np.any(norm_arr[valid] > _severe_gross_gate))
            if (not _has_pending_nominal_gross) and _has_any_inflated_bucket:
                _nom_gross_gate = np.maximum(_cur_up_thr, max(1.25 * tau_scale, 4.5))
                _has_pending_nominal_gross = bool(np.any(norm_arr[valid] > _nom_gross_gate))
            if not _has_pending_nominal_gross:
                _n_above_tau_u = int(np.count_nonzero(norm_arr[valid] > np.maximum(_cur_up_thr, tau_scale)))
                if _n_above_tau_u >= 6:
                    _has_pending_nominal_gross = True
                elif _n_above_tau_u >= 1 and res_vec_safe is not None:
                    # 高污染未清零护栏：活跃实测全局加权均方残差密度 > 0.25 且仍有标称超限测点未剥离时，
                    # 表明网络仍受显著标称粗差涂抹，优先完成标称层剥离，严禁过早向下压缩欠标定门限引发连坐误杀
                    _w_v_u = w_arr[valid]
                    _r_v_u = res_vec_safe[valid]
                    _real_v_u = _w_v_u > 0.5
                    _n_rv_u = int(np.count_nonzero(_real_v_u))
                    if _n_rv_u >= 16:
                        _chi2_mean_u = float(np.mean(_w_v_u[_real_v_u] * (_r_v_u[_real_v_u] ** 2)))
                        if np.isfinite(_chi2_mean_u) and _chi2_mean_u > 0.25:
                            _has_pending_nominal_gross = True
        # 护栏 B（盲区伪量测结构偏置检验）：若网络存在大片由弱伪量测支撑的盲区（弱伪量测占比 >= 25% 且
        # 弱伪量测 90% 分位物理残差 >= 0.05），盲区边界上的健康实测必然叠加结构性边界拉偏，
        # 残差不再服从均匀同方差欠标定高斯假设，严禁将门限从 tau_scale 向下压穿引发边界健康测点雪崩误删。
        _has_blind_pseudo_bias = False
        if _un_up_ok and (not _has_pending_nominal_gross) and protected_mask is not None and residual is not None:
            _pm_u = np.asarray(protected_mask, dtype=bool).ravel()
            _res_u_all = np.asarray(residual, dtype=np.float64).ravel()
            if _pm_u.size == norm_arr.size and _res_u_all.size == norm_arr.size:
                _act_u_all = (
                    np.asarray(active_mask, dtype=bool).ravel()
                    if (active_mask is not None and int(np.asarray(active_mask).size) == norm_arr.size)
                    else (w_arr > 0.0)
                )
                _weak_p_u = _pm_u & _act_u_all & (w_arr > 0.0) & (w_arr <= 1.0) & np.isfinite(_res_u_all)
                _n_weak_p = int(np.count_nonzero(_weak_p_u))
                _n_real_tot = int(np.count_nonzero((~_pm_u) & _act_u_all & (w_arr > 0.0)))
                if _n_weak_p >= max(16, int(0.25 * max(_n_real_tot, 1))):
                    _q90_wp = _fast_percentile_scalar(np.abs(_res_u_all[_weak_p_u]), 90.0)
                    if _q90_wp >= 0.05:
                        _has_blind_pseudo_bias = True
        if _un_up_ok and (not _has_pending_nominal_gross) and (not _has_blind_pseudo_bias):
            _g_sig_u = float(robust_half_normal_scale(deatt_norm_arr[_g_all_u]))
            _allow_under_calib = 1.0e-4 <= _g_sig_u <= 0.35
    if _allow_under_calib:
        sqrt_w_all = _get_sqrt_w_all()
        _under_fwer = math.sqrt(
            max(tau_base, 4.2) ** 2 + 2.0 * math.log(max(float(m_eff), 200.0) / 10.0)
        )
        _has_mu_u = has_bi_mag
        if _has_mu_u:
            _zv_u = np.asarray(z_values, dtype=np.float64).ravel()
            _ze_u = np.asarray(z_est, dtype=np.float64).ravel()
            _same_u = np.isfinite(_zv_u) & np.isfinite(_ze_u) & ((_zv_u * _ze_u) > 0.0)
            _mu_u = np.where(_same_u, np.minimum(np.abs(_zv_u), np.abs(_ze_u)), 0.0)
        else:
            _mu_u = None
        if has_jac_norms:
            _raw_nu_u = np.asarray(jacobian_row_norms, dtype=np.float64).ravel()
            _nu_u = np.where(np.isfinite(_raw_nu_u) & (_raw_nu_u > 0.0), _raw_nu_u, 0.0)
        else:
            _nu_u = None
        _rate_set_u = {int(g) for g in rate_group_ids} if rate_group_ids else set()

        def _eff_scale_with_local_pos(
            parent_idx: np.ndarray,
            base_local_pos: np.ndarray,
            min_req: int = 14,
        ) -> Tuple[np.ndarray, np.ndarray]:
            """在桶/组紧凑索引内同步筛选有效尺度子集及其在 parent_idx 中的局部位置，零全长布尔分配。"""
            pos_cur = base_local_pos
            cur_idx = parent_idx[pos_cur]
            if high_redundant_mask is not None:
                m_hi = high_redundant_mask[cur_idx]
                if int(np.count_nonzero(m_hi)) >= min_req:
                    pos_cur = pos_cur[m_hi]
                    cur_idx = cur_idx[m_hi]
                elif well_redundant_mask is not None:
                    m_we = well_redundant_mask[cur_idx]
                    if int(np.count_nonzero(m_we)) >= min_req:
                        pos_cur = pos_cur[m_we]
                        cur_idx = cur_idx[m_we]
            elif well_redundant_mask is not None:
                m_we = well_redundant_mask[cur_idx]
                if int(np.count_nonzero(m_we)) >= min_req:
                    pos_cur = pos_cur[m_we]
                    cur_idx = cur_idx[m_we]
            n_cur_m = int(cur_idx.size)
            if n_cur_m >= 24:
                norm_cur = norm_arr[cur_idx]
                m_pos_q = norm_cur > 2.5e-2
                n_pos_q = int(np.count_nonzero(m_pos_q))
                if (
                    (n_cur_m - n_pos_q) * 5 >= n_cur_m
                    and n_pos_q >= max(int(min_req), 16)
                    and _fast_median_1d(norm_cur[m_pos_q]) >= 0.45
                ):
                    return cur_idx[m_pos_q], pos_cur[m_pos_q]
            if n_cur_m >= 32:
                norm_cur2 = norm_arr[cur_idx]
                m_pos_dof = norm_cur2 > 1.0e-4
                n_pos_dof = int(np.count_nonzero(m_pos_dof))
                if (n_cur_m - n_pos_dof) * 4 >= n_cur_m and n_pos_dof >= max(int(min_req), 24):
                    return cur_idx[m_pos_dof], pos_cur[m_pos_dof]
            return cur_idx, pos_cur

        def _estimate_under_ortho_sigma_idx(
            apply_idx: np.ndarray,
            eff_idx: np.ndarray,
            s0_vec_apply: np.ndarray,
            s0_eff_scalar: float,
            mem_seed: int,
            is_rate_chan: bool,
            *,
            key_prefix: str = "under",
            extra_apply_idx: Optional[np.ndarray] = None,
            extra_s0_vec: Optional[np.ndarray] = None,
        ) -> Tuple[np.ndarray, Optional[np.ndarray], List[Tuple]]:
            """在欠标定桶内估计乘性幅值异方差与雅可比灵敏度异方差，并与加性底噪正交合成逐行 1σ。

            返回 ``(sig_apply, sig_extra, pending_mem_updates)``，彻底消除提交记忆或稀疏组自检时的重复估计。
            """
            sig_sq = s0_vec_apply * s0_vec_apply
            sig_sq_ex = (extra_s0_vec * extra_s0_vec) if (extra_apply_idx is not None and extra_s0_vec is not None) else None
            pending_mem: List[Tuple] = []
            n_e = int(eff_idx.size)
            if not is_rate_chan or n_e < 16:
                return (
                    np.sqrt(sig_sq),
                    np.sqrt(sig_sq_ex) if sig_sq_ex is not None else None,
                    pending_mem,
                )

            deatt_e = deatt_norm_arr[eff_idx]
            sw_e = sqrt_w_all[eff_idx]
            sw_apply = sqrt_w_all[apply_idx]
            sw_extra = sqrt_w_all[extra_apply_idx] if sig_sq_ex is not None else None

            # 1) 同号双端下界乘性相对误差斜率 alpha_rel（对反接/归零/虚高粗差严格零掩蔽）
            if _mu_u is not None:
                mu_e = _mu_u[eff_idx]
                q45_m, q50_m, q65_m_raw, q85_m = _fast_percentiles_1d(mu_e, (45.0, 50.0, 65.0, 85.0))
                q45_m = float(q45_m)
                q50_m = float(q50_m)
                q65_m = max(float(q65_m_raw), 1.0e-4)
                q85_m = float(q85_m)
                if q85_m > 1.0e-4 and q85_m >= 1.5 * max(q50_m, 1.0e-6):
                    lm_e = mu_e <= q45_m
                    hm_e = mu_e >= q65_m
                    if int(np.count_nonzero(lm_e)) >= 6 and int(np.count_nonzero(hm_e)) >= 6:
                        s_l = float(robust_half_normal_scale(deatt_e[lm_e]))
                        s_h = float(robust_half_normal_scale(deatt_e[hm_e]))
                        sw_mu_e = sw_e * mu_e
                        alpha_c = 0.0
                        if s_h > 1.20 * max(s_l, 1.0e-6) and _spearman_corr_fast(sw_mu_e, deatt_e) > 0.12:
                            sw_mu_h = np.maximum(sw_mu_e[hm_e], 1.0e-9)
                            sig_ratio_h = float(robust_half_normal_scale(deatt_e[hm_e] / sw_mu_h))
                            add_ratio_h = s_l / max(_fast_median_1d(sw_mu_h), 1.0e-9)
                            alpha_c = min(
                                math.sqrt(max(0.0, sig_ratio_h * sig_ratio_h - add_ratio_h * add_ratio_h)),
                                0.15,
                            )
                        else:
                            q95_m, q98_m, q99_m = _fast_percentiles_1d(mu_e, (95.0, 98.0, 99.0))
                            q95_m = float(q95_m)
                            q98_m = float(q98_m)
                            q99_m = float(q99_m)
                            for _cut_m, _min_n_t, _ratio_t, _gate_t in (
                                (q85_m, 8, 2.0, 1.25),
                                (q95_m, 12, 5.0, 1.25),
                                (q98_m, 12, 10.0, 1.25),
                            ):
                                _q_ref_t = q95_m if _cut_m == q85_m else q99_m
                                if _q_ref_t < _ratio_t * max(q50_m, 1.0e-6):
                                    continue
                                _hm_t = mu_e >= _cut_m
                                if int(np.count_nonzero(_hm_t)) >= _min_n_t:
                                    _s_t = float(robust_half_normal_scale(deatt_e[_hm_t]))
                                    if _s_t > _gate_t * max(s_l, 1.0e-6):
                                        _sw_t = np.maximum(sw_mu_e[_hm_t], 1.0e-9)
                                        _sig_rt = float(robust_half_normal_scale(deatt_e[_hm_t] / _sw_t))
                                        _add_rt = s_l / max(_fast_median_1d(_sw_t), 1.0e-9)
                                        alpha_c = min(
                                            math.sqrt(max(0.0, _sig_rt * _sig_rt - _add_rt * _add_rt)),
                                            0.15,
                                        )
                                        if alpha_c > 1.0e-5:
                                            break
                        am_key = (f"{key_prefix}_am", int(mem_seed))
                        alpha_eff = apply_falsifiable_scale_memory(
                            bucket_scale_memory,
                            am_key,
                            alpha_c,
                            n_e,
                            update_scale_memory=False,
                            min_store_gate=1.0e-5,
                            max_store_val=0.15,
                            decay=0.90,
                            falsify_ratio=0.20,
                        )
                        pending_mem.append((am_key, alpha_c, n_e, 1.0e-5, 0.15))
                        if alpha_eff > 1.0e-5:
                            m_term = alpha_eff * sw_apply * _mu_u[apply_idx]
                            sig_sq = sig_sq + m_term * m_term
                            if sig_sq_ex is not None:
                                m_term_ex = alpha_eff * sw_extra * _mu_u[extra_apply_idx]
                                sig_sq_ex = sig_sq_ex + m_term_ex * m_term_ex

            # 2) 雅可比状态微扰投影斜率 sigma_x（抑制低阻抗支路/变压器受电压噪声放大的轻载 FP）
            if _nu_u is not None:
                nu_e = _nu_u[eff_idx]
                med_nu, q75_nu, q88_nu, q95_nu, q98_nu = _fast_percentiles_1d(nu_e, (50.0, 75.0, 88.0, 95.0, 98.0))
                med_nu = float(med_nu)
                q75_nu = float(q75_nu)
                q88_nu = float(q88_nu)
                q95_nu = float(q95_nu)
                q98_nu = float(q98_nu)
                if med_nu > 1.0e-12:
                    if q88_nu >= 2.2 * med_nu or q95_nu >= 3.0 * med_nu or q98_nu >= 5.0 * med_nu:
                        hi_cut = max(q75_nu, 1.8 * med_nu)
                        lo_cut = med_nu
                        hj_e = nu_e >= hi_cut
                        lj_e = nu_e <= lo_cut
                        if int(np.count_nonzero(lj_e)) >= 6:
                            nu_cap_e = np.minimum(nu_e, 200.0 * med_nu)
                            sw_nu_e = sw_e * nu_cap_e
                            s_lj = float(robust_half_normal_scale(deatt_e[lj_e]))
                            sx_c = 0.0
                            if int(np.count_nonzero(hj_e)) >= 6:
                                s_hj = float(robust_half_normal_scale(deatt_e[hj_e]))
                                if s_hj > 1.25 * max(s_lj, 1.0e-6) and _spearman_corr_fast(sw_nu_e, deatt_e) > 0.12:
                                    sw_nu_h = np.maximum(sw_nu_e[hj_e], 1.0e-9)
                                    sig_jac_h = float(robust_half_normal_scale(deatt_e[hj_e] / sw_nu_h))
                                    add_jac_h = s_lj / max(_fast_median_1d(sw_nu_h), 1.0e-9)
                                    sx_c = min(
                                        math.sqrt(max(0.0, sig_jac_h * sig_jac_h - add_jac_h * add_jac_h)),
                                        0.05,
                                    )
                            if sx_c <= 1.0e-6:
                                for _cut_nu, _min_nj, _ratio_nu in (
                                    (q88_nu, 8, 3.0),
                                    (q95_nu, 8, 3.5),
                                    (q98_nu, 8, 5.0),
                                ):
                                    _q_ref_nu = q95_nu if _cut_nu == q88_nu else q98_nu
                                    if _q_ref_nu < _ratio_nu * med_nu:
                                        continue
                                    _hj_t = nu_e >= _cut_nu
                                    if int(np.count_nonzero(_hj_t)) >= _min_nj:
                                        _s_ht = float(robust_half_normal_scale(deatt_e[_hj_t]))
                                        if _s_ht > 1.30 * max(s_lj, 1.0e-6):
                                            _sw_nu_t = np.maximum(sw_nu_e[_hj_t], 1.0e-9)
                                            _sig_jac_t = float(robust_half_normal_scale(deatt_e[_hj_t] / _sw_nu_t))
                                            _add_jac_t = s_lj / max(_fast_median_1d(_sw_nu_t), 1.0e-9)
                                            sx_c = min(
                                                math.sqrt(max(0.0, _sig_jac_t * _sig_jac_t - _add_jac_t * _add_jac_t)),
                                                0.05,
                                            )
                                            if sx_c > 1.0e-6:
                                                break
                            jm_key = (f"{key_prefix}_jm", int(mem_seed))
                            sx_eff = apply_falsifiable_scale_memory(
                                bucket_scale_memory,
                                jm_key,
                                sx_c,
                                n_e,
                                update_scale_memory=False,
                                min_store_gate=1.0e-6,
                                max_store_val=0.05,
                                decay=0.90,
                                falsify_ratio=0.20,
                            )
                            pending_mem.append((jm_key, sx_c, n_e, 1.0e-6, 0.05))
                            if sx_eff > 1.0e-6:
                                nu_cap_apply = np.minimum(_nu_u[apply_idx], 200.0 * med_nu)
                                j_term = sx_eff * sw_apply * nu_cap_apply
                                sig_sq = sig_sq + j_term * j_term
                                if sig_sq_ex is not None:
                                    nu_cap_ex = np.minimum(_nu_u[extra_apply_idx], 200.0 * med_nu)
                                    j_term_ex = sx_eff * sw_extra * nu_cap_ex
                                    sig_sq_ex = sig_sq_ex + j_term_ex * j_term_ex

            return (
                np.sqrt(sig_sq),
                np.sqrt(sig_sq_ex) if sig_sq_ex is not None else None,
                pending_mem,
            )

        def _commit_pending_ortho_mem(pending_mem: List[Tuple]) -> None:
            if bucket_scale_memory is None or not update_scale_memory or not pending_mem:
                return
            for mk, mv, mn, m_gate, m_max in pending_mem:
                apply_falsifiable_scale_memory(
                    bucket_scale_memory,
                    mk,
                    mv,
                    mn,
                    update_scale_memory=True,
                    min_store_gate=m_gate,
                    max_store_val=m_max,
                    decay=0.90,
                    falsify_ratio=0.20,
                )

        blocked_under_mask = np.zeros(norm_arr.size, dtype=bool)

        def _underscaled_tail_sigma_and_reject(
            vals_tail: np.ndarray,
            sig_50: float,
            is_rate_chan: bool,
            norm_bucket: Optional[np.ndarray] = None,
        ) -> Tuple[float, bool]:
            """半正态上尾连续递推等价尺度准入一致性检验。

            数学原理：欠标定下压门限的统计前提是桶内正常测点真实噪声尺度 sig <= 0.30。
            对真同方差欠标定半正态分布 |Z|，理论分位满足 Q85=1.4395σ、Q90=1.6449σ、Q95=1.9600σ。
            当率通道存在跨数量级异方差（大量轻载近零残差压低 MAD <= 0.30，但连续上尾主体噪声本身
            已达正常标称量级 > 0.30）时，沿 Q75->Q85->Q90->Q95 做无断层连续递推估计上尾等价尺度：
            - 若高尾存在真实坏数据断层（Q85/Q75 > 3.5 或 Q90/Q85 > 2.5 或 Q95/Q90 > 2.5），
              递推在断层前截断，绝不被 5%~10% 坏数据风暴污染；
            - 若无断层连续上尾等价尺度 > 0.30，说明桶内正常噪声并非欠标定，拒绝下压门限；
            - 通过准入的真欠标定桶原样保留 MAD 精度，确保次级真粗差零漏检。
            返回 (sig_tail_eff, should_reject)。
            """
            n_t = int(vals_tail.size)
            if n_t < 16 or sig_50 <= 0.0:
                return float(sig_50), False
            if n_t >= 60:
                q75_t, q85_t, q90_t, q95_t = _fast_percentiles_1d(vals_tail, (75.0, 85.0, 90.0, 95.0))
                q75_t, q85_t, q90_t, q95_t = float(q75_t), float(q85_t), float(q90_t), float(q95_t)
            else:
                q75_t, q85_t, q90_t = _fast_percentiles_1d(vals_tail, (75.0, 85.0, 90.0))
                q75_t, q85_t, q90_t = float(q75_t), float(q85_t), float(q90_t)
                q95_t = 0.0
            sig_tail = float(sig_50)
            c85 = q75_t > 0.0 and q85_t <= 3.5 * q75_t
            if c85:
                sig_tail = max(sig_tail, q85_t / 1.4395314709422563)
            c90 = c85 and q85_t > 0.0 and q90_t <= 2.5 * q85_t
            c95 = False
            sig_95 = sig_tail
            if c90:
                sig_tail = max(sig_tail, q90_t / 1.6448536269514722)
                if n_t >= 60:
                    if q90_t > 0.0 and q95_t <= 2.5 * q90_t:
                        c95 = True
                        sig_95 = q95_t / 1.959963984540054
            if sig_tail > 0.30 or (c95 and sig_95 > 0.30):
                return max(sig_tail, sig_95 if c95 else sig_tail), True
            return float(sig_50), False

        def _post_studentization_heavy_tail_factor(u_eff_vals: np.ndarray) -> float:
            """检验学生化残差 u = deatt_norm / sig_row 是否仍存在超半正态无断层连续重尾。

            对真同方差或已充分去异方差的半正态欠标定分布，u ~ |N(0, 1)|，各分位满足
            Q_p(u) / Phi_+^{-1}(p) ≈ 1.0；对帕累托/对数正态连续重尾（如跨 4~5 量级大网功率通道），
            沿 Q85 -> Q90 -> Q95 -> Q98 -> Q99 在满足 n*(1-p) >= 5 且无粗差断层
            (Q_{p_k} <= 2.5 * Q_{p_{k-1}}) 下递推计算连续上尾等效放大比 gamma_tail。
            """
            u_arr = np.asarray(u_eff_vals, dtype=np.float64).ravel()
            u_arr = u_arr[np.isfinite(u_arr) & (u_arr >= 0.0)]
            n_u_t = int(u_arr.size)
            if n_u_t < 24:
                return 1.0
            # 单次批量计算本样本量所需全部上尾分位数，消除循环内 6 次独立 partition 全量拷贝
            tail_specs = [
                (85.0, 1.4395314709422563),
                (90.0, 1.6448536269514722),
                (95.0, 1.959963984540054),
                (98.0, 2.3263478740408408),
                (99.0, 2.5758293035489004),
            ]
            min_n_list = (36, 50, 100, 250, 500)
            active_specs = [sp for sp, mn in zip(tail_specs, min_n_list) if n_u_t >= mn]
            pcts = [75.0] + [sp[0] for sp in active_specs]
            qs = _fast_percentiles_1d(u_arr, pcts)
            q75_u_t = float(qs[0])
            if q75_u_t <= 1.0e-12:
                return 1.0
            prev_q = q75_u_t
            gamma_tail = 1.0
            for idx_sp, (pct_t, z_half_t) in enumerate(active_specs):
                # 前尾正态性门控：若直到 Q95 分布主体仍完全符合标准半正态（gamma_tail <= 1.65），
                # 则顶部 1%~2% 的抬升系真实坏数据集群/邻域涂抹而非帕累托重尾，严禁继续外推 Q98/Q99 误放大门限。
                if pct_t >= 98.0 and gamma_tail <= 1.65:
                    break
                cur_q = float(qs[idx_sp + 1])
                if cur_q <= 0.0 or cur_q > 2.5 * prev_q:
                    # 遇到真实坏数据断层时立刻截断递推，确保绝不被真粗差污染
                    break
                gamma_tail = max(gamma_tail, cur_q / z_half_t)
                prev_q = cur_q
            return float(gamma_tail)

        # 预计算各率变量物理量纲组的全局标幺幅值尺度与主流权重中位数：
        # 防止高压输电网中某个轻载/低权子桶（如 Q_LOAD 或 w=0.01~0.02 粗表计）因单桶 q75_mag < 0.25
        # 被误判为 100 MVA 低压配网而解除 0.45 安全底板，导致高压低阻抗耦合残差引发大面积连环误删。
        _grp_rate_stats: Dict[Optional[int], Tuple[float, float, float, float]] = {}
        if _has_mu_u and valid_idx_all.size > 0:
            _mag_all_valid = np.maximum(
                _mu_u[valid_idx_all],
                np.where(np.isfinite(_zv_u[valid_idx_all]), np.abs(_zv_u[valid_idx_all]), 0.0),
            )
            _w_all_valid = w_arr[valid_idx_all]
            if has_explicit_groups:
                _gv_rate = g_arr[valid_idx_all]
                for _gr_k in np.unique(_gv_rate):
                    _gr_int = int(_gr_k)
                    if _gr_int not in _rate_set_u:
                        continue
                    _gm_loc = _gv_rate == _gr_int
                    _gw_loc = _w_all_valid[_gm_loc]
                    _gmag_loc = _mag_all_valid[_gm_loc]
                    _gmag_fin = _gmag_loc[np.isfinite(_gmag_loc)]
                    if _gmag_fin.size >= 16:
                        _gq75, _gq95, _gq99 = _fast_percentiles_1d(_gmag_fin, (75.0, 95.0, 99.0))
                        _gw_real = _gw_loc[_gw_loc > 0.5]
                        _gw_med = _fast_median_1d(_gw_real) if _gw_real.size >= 14 else _fast_median_1d(_gw_loc)
                        _grp_rate_stats[_gr_int] = (float(_gq75), float(_gq95), float(_gq99), float(_gw_med))
            else:
                _gmag_fin = _mag_all_valid[np.isfinite(_mag_all_valid)]
                if _gmag_fin.size >= 16:
                    _gq75, _gq95, _gq99 = _fast_percentiles_1d(_gmag_fin, (75.0, 95.0, 99.0))
                    _gw_real = _w_all_valid[_w_all_valid > 0.5]
                    _gw_med = _fast_median_1d(_gw_real) if _gw_real.size >= 14 else _fast_median_1d(_w_all_valid)
                    _grp_rate_stats[None] = (float(_gq75), float(_gq95), float(_gq99), float(_gw_med))

        def _try_underscaled_bucket_idx(bm_idx: np.ndarray, g_u: Optional[int], b_key_u: int) -> None:
            nonlocal per_row_thr
            if per_row_thr is not None and bool(np.any(per_row_thr[bm_idx] > tau_scale + 1.0e-12)):
                return
            w_bm = w_arr[bm_idx]
            real_local = np.flatnonzero(w_bm > 0.5)
            base_local = real_local if real_local.size >= 14 else np.arange(bm_idx.size, dtype=np.intp)
            eff_idx, eff_pos_in_bm = _eff_scale_with_local_pos(bm_idx, base_local, min_req=14)
            n_u = int(eff_idx.size)
            if n_u < 16:
                return
            vals_u = deatt_norm_arr[eff_idx]
            sig_u = float(robust_half_normal_scale(vals_u))
            if not (1.0e-4 <= sig_u <= 0.30):
                return
            q25_u, q50_u, q75_u = _fast_percentiles_1d(vals_u, (25.0, 50.0, 75.0))
            q25_u = float(q25_u)
            q50_u = float(q50_u)
            q75_u = float(q75_u)
            if not (q25_u > 5.0e-5 and q50_u > 1.15 * q25_u and q75_u > 1.15 * q50_u):
                return
            is_rate_u = (not has_explicit_groups) or (g_u is not None and int(g_u) in _rate_set_u)
            norm_bm_u = norm_arr[bm_idx]
            sig_u_tail, reject_heavy_u = _underscaled_tail_sigma_and_reject(
                vals_u, sig_u, is_rate_u, norm_bucket=norm_bm_u
            )
            if reject_heavy_u:
                blocked_under_mask[bm_idx] = True
                return
            sig_u = max(sig_u, sig_u_tail)
            # 合并 4 次独立分位数查询 (75/80/85/90) 为单次批量计算
            if norm_bm_u.size:
                q75_bm_u, q80_bm_u, q85_bm_u, q90_bm_u = _fast_percentiles_1d(norm_bm_u, (75.0, 80.0, 85.0, 90.0))
                q75_bm_u = float(q75_bm_u)
                q80_bm_u = float(q80_bm_u)
                q85_bm_u = float(q85_bm_u)
                q90_bm_u = float(q90_bm_u)
                max_bm_u = float(np.max(norm_bm_u))
            else:
                q75_bm_u = q80_bm_u = q85_bm_u = q90_bm_u = max_bm_u = 0.0
            if (
                q75_u > 4.0 * q50_u
                and max_bm_u <= 3.0 * max(q90_bm_u, 1.0e-12)
                and max_bm_u <= 5.0 * max(q80_bm_u, 1.0e-12)
            ):
                blocked_under_mask[bm_idx] = True
                return
            u_mem_key = ("under_u", int(b_key_u))
            has_mem_u = (bucket_scale_memory is not None) and (u_mem_key in bucket_scale_memory)
            eff_sig_u = apply_falsifiable_scale_memory(
                bucket_scale_memory,
                u_mem_key,
                sig_u,
                n_u,
                update_scale_memory=False,
                min_store_gate=1.0e-4,
                max_store_val=0.30,
                decay=0.90,
                falsify_ratio=0.20,
            )
            s0_vec = np.full(bm_idx.size, eff_sig_u, dtype=np.float64)
            sig_row_u, _, pending_mem_u = _estimate_under_ortho_sigma_idx(
                bm_idx, eff_idx, s0_vec, eff_sig_u, int(b_key_u), is_rate_u
            )
            if is_rate_u and eff_pos_in_bm.size >= 24:
                u_std_eff = vals_u / np.maximum(sig_row_u[eff_pos_in_bm], 1.0e-12)
                gamma_tail_u = _post_studentization_heavy_tail_factor(u_std_eff)
                if gamma_tail_u > 8.0 or (eff_sig_u * gamma_tail_u > 0.30):
                    blocked_under_mask[bm_idx] = True
                    return
                if gamma_tail_u > 1.65:
                    sig_row_u = sig_row_u * gamma_tail_u
            kappa_u = 1.0 + 2.5 / math.sqrt(float(n_u))
            thr_stu = sig_row_u * (kappa_u * _under_fwer)
            sw_bm = sqrt_w_all[bm_idx]
            s_bm = (
                np.maximum(rel_red_c[bm_idx], 0.25)
                if rel_red_c is not None
                else np.full(s0_vec.size, 0.5, dtype=np.float64)
            )
            mu_bm = _mu_u[bm_idx] if _mu_u is not None else None
            _z_abs_bm = (
                np.where(np.isfinite(_zv_u[bm_idx]), np.abs(_zv_u[bm_idx]), 0.0)
                if _has_mu_u
                else np.zeros(s0_vec.size, dtype=np.float64)
            )
            _ze_abs_bm = (
                np.where(np.isfinite(_ze_u[bm_idx]), np.abs(_ze_u[bm_idx]), 0.0)
                if _has_mu_u
                else np.zeros(s0_vec.size, dtype=np.float64)
            )
            # 率变量（如配网支路 P/Q/I）在 100 MVA 系统基准下正常幅值可低至 1e-4~0.05 p.u.，
            # 采用同桶 75% 实测幅值作为自适应参考底尺（高压大网 >=1.0 时自动退化为 1.0 零扰动），
            # 避免硬编码 1.0 p.u. 将低压/中压配网 20σ 坏数据相对偏差稀释至 < 0.08 导致漏检。
            rate_ref_floor_u = 1.0
            if is_rate_u and mu_bm is not None and mu_bm.size > 0:
                mag_bm_all = np.maximum(mu_bm, _z_abs_bm)
                q75_mag_u = _fast_percentile_scalar(mag_bm_all, 75.0)
                rate_ref_floor_u = min(1.0, max(q75_mag_u, 1.0e-3))
            ref_mag_bm = (
                np.maximum(np.maximum(mu_bm, _z_abs_bm), rate_ref_floor_u if is_rate_u else 1.0)
                if mu_bm is not None
                else np.ones(s0_vec.size, dtype=np.float64)
            )
            if is_rate_u and rate_ref_floor_u < 0.5 and mu_bm is not None:
                phys_floor_u = np.maximum(1.5e-3 * rate_ref_floor_u, np.maximum(1.0e-4, 5.0e-3 * mu_bm))
            else:
                phys_floor_u = (
                    np.maximum(1.0e-3, 1.0e-3 * mu_bm)
                    if mu_bm is not None
                    else np.full(s0_vec.size, 1.0e-3, dtype=np.float64)
                )
            floor_norm_u = (phys_floor_u * sw_bm) / np.sqrt(s_bm)
            tau_nom_floor_u = max(0.45, 0.15 * tau_base)
            raw_r_bm = (
                np.abs(res_vec_safe[bm_idx])
                if res_vec_safe is not None
                else (norm_bm_u / np.maximum(sw_bm, 1.0e-12))
            )
            _red_ok_bm = (
                (rel_red_c[bm_idx] >= 0.35)
                if rel_red_c is not None
                else np.ones(s0_vec.size, dtype=bool)
            )
            _w_bm_med = _fast_median_1d(w_arr[eff_idx]) if eff_idx.size else _fast_median_1d(w_bm)
            _w_ok_bm = w_bm >= 0.05 * max(_w_bm_med, 1.0e-12)
            _rate_fwer_mul_u = max(1.0, float(_under_fwer) / max(float(tau_base), 4.0)) if is_rate_u else 1.0
            _tau_sp_floor_u = (
                min(0.55 * tau_base, tau_nom_floor_u * _rate_fwer_mul_u)
                if is_rate_u
                else tau_nom_floor_u
            )
            _weak_gap_ok_u = (
                (norm_bm_u >= 1.5) | (norm_bm_u >= 5.0 * max(q85_bm_u, 1.0e-12))
                if is_rate_u
                else np.ones(s0_vec.size, dtype=bool)
            )
            extreme_spike_u = (
                (norm_bm_u >= 30.0 * np.maximum(sig_row_u, 1.0e-9))
                & (norm_bm_u >= _tau_sp_floor_u)
                & ((raw_r_bm / ref_mag_bm) >= 0.25)
                & _red_ok_bm
                & _w_ok_bm
                & _weak_gap_ok_u
            )
            # 深欠标定配网强离群峰（标称权重比真实方差小 400x+，即 eff_sig_u <= 0.05）：
            # 正常背景残差仅 ~0.001~0.03，注入 10σ~30σ 坏数据虽远超严格 FWER 学生化门限 thr_stu，
            # 但绝对 norm 落在 [0.015, 0.45) 被 0.45 死地板截杀。在满足高冗余、显著相对物理偏差及
            # >= max(1.15*thr_stu, 7.5*sig_row_u) 与 >= 4*q85 断层护栏下解除 0.45 死地板精准检出。
            _deep_rel_gate = 0.30 if is_rate_u else 0.05
            _deep_phys_min = (
                np.maximum(1.5e-3 * rate_ref_floor_u, 1.0e-4)
                if is_rate_u
                else 0.04
            )
            deep_under_spike_u = np.zeros(s0_vec.size, dtype=bool)
            # 率变量仅在全组真正处于低标幺幅值配网态（单桶 rate_ref_floor_u < 0.25 且全组 q75 < 0.12、q95 < 0.50）、
            # 非远低于同组主流权重的粗糙低权子桶（_w_bm_med >= 0.05 * grp_w_med）且深欠标定（eff_sig_u <= 0.05）时
            # 才允许解除 0.45 硬地板；高压输电网（全组 q95 >= 0.50 或低权子桶）严格保持 FWER 孤峰地板零误杀；
            # 势变量在深欠标定（eff_sig_u <= 0.05）时生效。
            # 分层剥离护栏：若本桶或全网仍存在标称级大粗差涂抹 (max_norm >= 0.75 * tau_base)，优先在标称/常规欠标定层剥离大粗差，
            # 严禁过早压低深欠标定门限引发连带涂抹误删。
            _no_large_smear_u = bool(
                (not np.any(valid)) or (float(np.max(norm_arr[valid])) < 0.75 * tau_base)
            )
            _deep_rate_scale_ok = True
            if is_rate_u:
                _gr_stat_u = _grp_rate_stats.get(int(g_u) if (has_explicit_groups and g_u is not None) else None)
                if _gr_stat_u is not None:
                    _gr_q75_u, _gr_q95_u, _gr_q99_u, _gr_wmed_u = _gr_stat_u
                    _deep_rate_scale_ok = bool(
                        (rate_ref_floor_u < 0.25)
                        and (_gr_q75_u < 0.12)
                        and (_gr_q95_u < 0.50)
                        and (_gr_q99_u < 1.00)
                        and (_w_bm_med >= 0.05 * max(_gr_wmed_u, 1.0e-12))
                    )
                else:
                    _deep_rate_scale_ok = bool(rate_ref_floor_u < 0.25)
            _allow_deep_under = (
                (rel_red_c is not None)
                and _no_large_smear_u
                and (eff_sig_u <= 0.05)
                and ((not is_rate_u) or _deep_rate_scale_ok)
            )
            _deep_thr_gate = np.maximum(
                (1.30 if is_rate_u else 1.15) * thr_stu,
                (9.0 if is_rate_u else 7.5) * np.maximum(sig_row_u, 1.0e-9),
            )
            if _allow_deep_under:
                if is_rate_u:
                    _deep_red_ok = _red_ok_bm
                    _deep_eff_r = raw_r_bm
                else:
                    # 低压高阻配网中电压表权重远高于单条电缆导纳，真实非关键坏电压的灵敏度 S_ii 常落在 [0.02, 0.35)，
                    # 原始残差 |r_i| = S_ii * |Δz| 被严重压缩。改用留一法反推物理偏差 |r_i| / S_ii 精准还原真实电压粗差，
                    # 同时对高杠杆行 (S_ii < 0.35) 要求更严格统计断层 (>= 10σ) 防止支路涂抹误触发。
                    _s_raw_pot = (
                        np.clip(rel_red_c[bm_idx], 0.0, 1.0)
                        if rel_red_c is not None
                        else np.full(s0_vec.size, 0.5, dtype=np.float64)
                    )
                    _deep_red_ok = _s_raw_pot >= 0.02
                    _deep_eff_r = raw_r_bm / np.maximum(_s_raw_pot, 0.02)
                    _deep_thr_gate = np.where(
                        _s_raw_pot >= 0.35,
                        _deep_thr_gate,
                        np.maximum(_deep_thr_gate, 10.0 * np.maximum(sig_row_u, 1.0e-9)),
                    )
                _deep_ref_mag = (
                    np.maximum(np.maximum(_ze_abs_bm, _z_abs_bm), rate_ref_floor_u if is_rate_u else 1.0)
                    if _has_mu_u
                    else ref_mag_bm
                )
                deep_under_spike_u = (
                    (norm_bm_u >= _deep_thr_gate)
                    & (norm_bm_u >= floor_norm_u)
                    & (norm_bm_u >= 4.0 * max(q85_bm_u, 1.0e-12))
                    & (_deep_eff_r >= _deep_phys_min)
                    & ((_deep_eff_r / _deep_ref_mag) >= _deep_rel_gate)
                    & _deep_red_ok
                    & _w_ok_bm
                )
                # 深欠标定孤峰稀疏性与反“香肠切片机”自然离散断崖识别：
                # 仅允许离散孤峰或具明确悬崖边界的真实多点粗差平台解除 0.45 地板；
                # 若同桶命中超过上限 cap_deep_u，在自然窗口 [1, max_cliff_k] 内搜索最大相邻断崖位置 k_cliff：
                # - k_cliff <= cap_deep_u：仅放行崖顶前 k_cliff 条（严禁越过断崖误切下方平滑尾）；
                # - cap_deep_u < k_cliff <= max_cliff_k：需强断崖 (>= 2.0x) 证实多点粗差平台，本轮放行 top cap_deep_u 条，
                #   后续轮次持续剥离直至到达断崖下方自动停机；
                # - 窗口内无有效自然断崖：判定为平滑连续重尾（香肠切片温床），整桶取消深欠标定解封。
                n_deep_u = int(np.count_nonzero(deep_under_spike_u))
                cap_deep_u = max(3, min(12, int(0.03 * s0_vec.size)))
                if n_deep_u > cap_deep_u:
                    dp_all_idx = np.flatnonzero(deep_under_spike_u)
                    dp_all_sorted = dp_all_idx[np.argsort(norm_bm_u[dp_all_idx])[::-1]]
                    dp_vals = norm_bm_u[dp_all_sorted]
                    _sig_bcast_dp = np.broadcast_to(np.maximum(sig_row_u, 1.0e-9), norm_bm_u.shape)
                    _bg_mask_dp = _w_ok_bm & (~deep_under_spike_u) & np.isfinite(norm_bm_u)
                    _bg_top_dp = float(np.max(norm_bm_u[_bg_mask_dp])) if bool(np.any(_bg_mask_dp)) else 0.0
                    _max_cliff_k = min(64, max(cap_deep_u, int(0.03 * s0_vec.size)))
                    _search_k_max = min(n_deep_u, _max_cliff_k)
                    _best_cliff_k = 0
                    _best_cliff_ratio = 0.0
                    if (
                        n_deep_u <= max(6, int(0.08 * s0_vec.size))
                        and max_bm_u >= max(8.0 * q85_bm_u, 0.10)
                    ):
                        for _k_dp in range(1, _search_k_max + 1):
                            _hi_dp = float(dp_vals[_k_dp - 1])
                            _lo_dp = float(dp_vals[_k_dp]) if _k_dp < n_deep_u else _bg_top_dp
                            _ratio_dp = _hi_dp / max(_lo_dp, 1.0e-12)
                            _sig_k_dp = float(_sig_bcast_dp[int(dp_all_sorted[_k_dp - 1])])
                            if _k_dp <= cap_deep_u:
                                _ok_cliff = (
                                    _ratio_dp >= 1.5
                                    and _hi_dp >= max(15.0 * _sig_k_dp, 8.0 * q85_bm_u, 0.10)
                                )
                            else:
                                _ok_cliff = (
                                    _ratio_dp >= 2.0
                                    and _hi_dp >= max(15.0 * _sig_k_dp, 8.0 * q85_bm_u, 0.05)
                                )
                            if _ok_cliff and _ratio_dp > _best_cliff_ratio:
                                _best_cliff_ratio = _ratio_dp
                                _best_cliff_k = _k_dp
                    if _best_cliff_k > 0:
                        _n_release_dp = min(_best_cliff_k, cap_deep_u)
                        _cand_dp = dp_all_sorted[:_n_release_dp]
                        _cand_dp = _cand_dp[norm_bm_u[_cand_dp] >= 15.0 * _sig_bcast_dp[_cand_dp]]
                        keep_dp_u = np.zeros(s0_vec.size, dtype=bool)
                        if _cand_dp.size > 0:
                            keep_dp_u[_cand_dp] = True
                        deep_under_spike_u = keep_dp_u
                    else:
                        deep_under_spike_u = np.zeros(s0_vec.size, dtype=bool)
            n_sp_u = int(np.count_nonzero(extreme_spike_u))
            cap_sp_u = max(3, int(0.05 * s0_vec.size))
            if n_sp_u > cap_sp_u:
                q85_sp_u = q85_bm_u
                if n_sp_u <= max(6, int(0.12 * s0_vec.size)) and max_bm_u >= max(3.0 * q85_sp_u, 0.30):
                    sp_idx_u = np.flatnonzero(extreme_spike_u & (norm_bm_u >= 40.0 * np.maximum(sig_row_u, 1.0e-9)))
                    keep_sp_u = np.zeros(s0_vec.size, dtype=bool)
                    if sp_idx_u.size > 0:
                        top_k_u = sp_idx_u[np.argsort(norm_bm_u[sp_idx_u])[::-1][:cap_sp_u]]
                        keep_sp_u[top_k_u] = True
                    extreme_spike_u = keep_sp_u
                else:
                    extreme_spike_u = np.zeros(s0_vec.size, dtype=bool)
            low_red_floor_u = max(tau_nom_floor_u, 0.35 * tau_base)
            non_sp_floor_u = np.where(_red_ok_bm, tau_nom_floor_u, low_red_floor_u)
            if is_rate_u:
                non_sp_floor_u = np.minimum(0.55 * tau_base, non_sp_floor_u * _rate_fwer_mul_u)
                if _has_mu_u:
                    small_rel_rate_u = np.isfinite(raw_r_bm) & (norm_bm_u >= tau_nom_floor_u) & ((raw_r_bm / ref_mag_bm) < 0.08)
                    non_sp_floor_u = np.where(small_rel_rate_u, np.maximum(non_sp_floor_u, tau_scale), non_sp_floor_u)
            elif _has_mu_u:
                small_rel_pot_u = np.isfinite(raw_r_bm) & (norm_bm_u >= tau_nom_floor_u) & ((raw_r_bm / ref_mag_bm) < 0.16)
                non_sp_floor_u = np.where(small_rel_pot_u, np.maximum(non_sp_floor_u, tau_scale), non_sp_floor_u)
            eff_floor_u = np.where(
                extreme_spike_u,
                np.maximum(floor_norm_u, 0.95 * _tau_sp_floor_u),
                np.where(
                    deep_under_spike_u,
                    np.maximum(floor_norm_u, 0.98 * _deep_thr_gate),
                    np.maximum(floor_norm_u, non_sp_floor_u),
                ),
            )
            thr_row_u = np.minimum(tau_scale, np.maximum(thr_stu, eff_floor_u))
            thr_row_u = np.where(_w_ok_bm, thr_row_u, tau_scale)
            # 高压输电网亚 1σ 低幅残差涂抹集群局部防护：当桶内同时出现 >= 8 条亚标称极低幅超限行
            # （norm < min(0.35 * tau_base, 1.05)，排除合法低标幺配网深欠标定孤峰）时，
            # 说明存在高压低阻抗邻域涂抹或盲区估计漂移，将这些亚 1σ 低幅行保护回 tau_scale，
            # 同时 100% 保留 rn >= 1.05（含 1.8~3.0 次级真粗差集群）与合法配网孤峰的检出能力。
            if is_rate_u:
                _low_non_sp_smear = (
                    (norm_bm_u > thr_row_u)
                    & (~deep_under_spike_u)
                    & (norm_bm_u < min(0.35 * tau_base, 1.05))
                )
                if int(np.count_nonzero(_low_non_sp_smear)) >= 8:
                    thr_row_u = np.where(_low_non_sp_smear, tau_scale, thr_row_u)
            above_u_mask = norm_bm_u > thr_row_u
            n_above_u = int(np.count_nonzero(above_u_mask))
            has_any_spike_u = bool(np.any(extreme_spike_u) or np.any(deep_under_spike_u))
            _sub_cluster_smear_u = (
                is_rate_u
                and n_above_u >= 6
                and (not has_any_spike_u)
                and max_bm_u < 0.65 * tau_base
            )
            if (
                _sub_cluster_smear_u
                or (
                    is_rate_u
                    and (
                        n_above_u >= 6
                        or (n_above_u >= 1 and (not has_any_spike_u) and max_bm_u < 0.75 * tau_base)
                    )
                    and max_bm_u < tau_base
                    and max_bm_u <= 3.0 * max(q75_bm_u, 1.0e-12)
                    and max_bm_u <= 2.5 * max(q80_bm_u, 1.0e-12)
                )
            ):
                blocked_under_mask[bm_idx] = True
                return
            has_outlier_u = n_above_u > 0
            if (has_outlier_u or has_mem_u) and bool(np.any(thr_row_u < tau_scale - 1.0e-12)):
                if bucket_scale_memory is not None and update_scale_memory:
                    _commit_pending_ortho_mem(pending_mem_u)
                    apply_falsifiable_scale_memory(
                        bucket_scale_memory,
                        u_mem_key,
                        sig_u,
                        n_u,
                        update_scale_memory=True,
                        min_store_gate=1.0e-4,
                        max_store_val=0.30,
                        decay=0.90,
                        falsify_ratio=0.20,
                    )
                if per_row_thr is None:
                    per_row_thr = np.full(norm_arr.size, tau_scale, dtype=np.float64)
                per_row_thr[bm_idx] = np.minimum(per_row_thr[bm_idx], thr_row_u)

        n_uniq_bu = int(uniq_b.size)
        for bi in range(n_uniq_bu):
            s0 = int(b_starts[bi])
            s1 = int(b_starts[bi + 1]) if (bi + 1 < n_uniq_bu) else int(b_sorted_idx.size)
            if (s1 - s0) < 16:
                continue
            bm_idx = b_sorted_idx[s0:s1]
            g_cu = int(g_arr[int(bm_idx[0])]) if has_explicit_groups else None
            _try_underscaled_bucket_idx(bm_idx, g_cu, int(uniq_b[bi]))
        # 对按量纲+权重分桶后样本不足 16 的稀疏异构权重子桶，按同物理量纲组整体去权物理残差尺度恢复个体欠标定学生化门限
        if has_explicit_groups and valid_idx_all.size > 0:
            g_valid_vals = g_arr[valid_idx_all]
            g_order = np.argsort(g_valid_vals, kind="mergesort")
            g_sorted_idx = valid_idx_all[g_order]
            g_sorted_keys = g_valid_vals[g_order]
            uniq_gu, g_starts = np.unique(g_sorted_keys, return_index=True)
            n_uniq_gu = int(uniq_gu.size)
            for gi in range(n_uniq_gu):
                gs0 = int(g_starts[gi])
                gs1 = int(g_starts[gi + 1]) if (gi + 1 < n_uniq_gu) else int(g_sorted_idx.size)
                gm_idx = g_sorted_idx[gs0:gs1]
                g_val = int(uniq_gu[gi])
                if per_row_thr is not None:
                    thr_gm = per_row_thr[gm_idx]
                    if bool(np.any(thr_gm > tau_scale + 1.0e-12)):
                        continue
                    uncal_local = (~blocked_under_mask[gm_idx]) & (thr_gm >= tau_scale - 1.0e-12)
                else:
                    uncal_local = ~blocked_under_mask[gm_idx]
                if not bool(np.any(uncal_local)):
                    continue
                uncal_idx = gm_idx[uncal_local]
                w_gm = w_arr[gm_idx]
                real_gu_local = np.flatnonzero(w_gm > 0.5)
                base_gu_local = real_gu_local if real_gu_local.size >= 14 else np.arange(gm_idx.size, dtype=np.intp)
                eff_gu_idx, _ = _eff_scale_with_local_pos(gm_idx, base_gu_local, min_req=14)
                n_gu = int(eff_gu_idx.size)
                if n_gu < 16:
                    continue
                sw_eff_gu = sqrt_w_all[eff_gu_idx]
                deatt_eff_gu = deatt_norm_arr[eff_gu_idx]
                phys_gu = deatt_eff_gu / sw_eff_gu
                sig_p_gu = float(robust_half_normal_scale(phys_gu))
                sw_med_gu = float(np.median(sw_eff_gu))
                sig_norm_med = sig_p_gu * sw_med_gu
                if not (1.0e-4 <= sig_norm_med <= 0.30):
                    continue
                q25_p, q50_p, q75_p = np.percentile(phys_gu, (25.0, 50.0, 75.0))
                q25_p = float(q25_p)
                q50_p = float(q50_p)
                q75_p = float(q75_p)
                if not (q25_p * sw_med_gu > 5.0e-5 and q50_p > 1.15 * q25_p and q75_p > 1.15 * q50_p):
                    continue
                is_rate_gu = g_val in _rate_set_u
                norm_unc_u = norm_arr[uncal_idx]
                sig_norm_tail_gu, reject_heavy_gu = _underscaled_tail_sigma_and_reject(
                    phys_gu * sw_med_gu, sig_norm_med, is_rate_gu, norm_bucket=norm_unc_u
                )
                if reject_heavy_gu:
                    continue
                if sig_norm_tail_gu > sig_norm_med and sw_med_gu > 0.0:
                    sig_norm_med = sig_norm_tail_gu
                    sig_p_gu = sig_norm_tail_gu / sw_med_gu
                if norm_unc_u.size:
                    q75_unc_u, q80_unc_u, q85_unc_u, q90_unc_u = np.percentile(norm_unc_u, (75.0, 80.0, 85.0, 90.0))
                    q75_unc_u = float(q75_unc_u)
                    q80_unc_u = float(q80_unc_u)
                    q85_unc_u = float(q85_unc_u)
                    q90_unc_u = float(q90_unc_u)
                    max_unc_u = float(np.max(norm_unc_u))
                else:
                    q75_unc_u = q80_unc_u = q85_unc_u = q90_unc_u = max_unc_u = 0.0
                if (
                    q75_p > 4.0 * q50_p
                    and max_unc_u <= 3.0 * max(q90_unc_u, 1.0e-12)
                    and max_unc_u <= 5.0 * max(q80_unc_u, 1.0e-12)
                ):
                    continue
                g_mem_key = ("under_g", g_val)
                has_mem_gu = (bucket_scale_memory is not None) and (g_mem_key in bucket_scale_memory)
                eff_sig_p = apply_falsifiable_scale_memory(
                    bucket_scale_memory,
                    g_mem_key,
                    sig_p_gu,
                    n_gu,
                    update_scale_memory=False,
                    min_store_gate=1.0e-9,
                    max_store_val=5000.0,
                    decay=0.90,
                    falsify_ratio=0.20,
                )
                sw_unc_u = sqrt_w_all[uncal_idx]
                s0_gu_vec = eff_sig_p * sw_unc_u
                need_extra_eff = bool(is_rate_gu and n_gu >= 24)
                sig_row_gu, sig_eff_gu, pending_mem_gu = _estimate_under_ortho_sigma_idx(
                    uncal_idx,
                    eff_gu_idx,
                    s0_gu_vec,
                    sig_norm_med,
                    g_val,
                    is_rate_gu,
                    key_prefix="under_grp",
                    extra_apply_idx=eff_gu_idx if need_extra_eff else None,
                    extra_s0_vec=(eff_sig_p * sw_eff_gu) if need_extra_eff else None,
                )
                if need_extra_eff and sig_eff_gu is not None:
                    u_std_gu = deatt_eff_gu / np.maximum(sig_eff_gu, 1.0e-12)
                    gamma_tail_gu = _post_studentization_heavy_tail_factor(u_std_gu)
                    if gamma_tail_gu > 8.0 or (sig_norm_med * gamma_tail_gu > 0.30):
                        continue
                    if gamma_tail_gu > 1.65:
                        sig_row_gu = sig_row_gu * gamma_tail_gu
                kappa_gu = 1.0 + 2.5 / math.sqrt(float(n_gu))
                thr_stu_gu = sig_row_gu * (kappa_gu * _under_fwer)
                s_gu = (
                    np.maximum(rel_red_c[uncal_idx], 0.25)
                    if rel_red_c is not None
                    else np.full(s0_gu_vec.size, 0.5, dtype=np.float64)
                )
                mu_unc = _mu_u[uncal_idx] if _mu_u is not None else None
                phys_floor_gu = (
                    np.maximum(1.0e-3, 1.0e-3 * mu_unc)
                    if mu_unc is not None
                    else np.full(s0_gu_vec.size, 1.0e-3, dtype=np.float64)
                )
                floor_norm_gu = (phys_floor_gu * sw_unc_u) / np.sqrt(s_gu)
                tau_nom_floor_gu = max(0.45, 0.15 * tau_base)
                raw_r_gu = (
                    np.abs(res_vec_safe[uncal_idx])
                    if res_vec_safe is not None
                    else (norm_unc_u / np.maximum(sw_unc_u, 1.0e-12))
                )
                _z_abs_gu = (
                    np.where(np.isfinite(_zv_u[uncal_idx]), np.abs(_zv_u[uncal_idx]), 0.0)
                    if _has_mu_u
                    else np.zeros(s0_gu_vec.size, dtype=np.float64)
                )
                ref_mag_gu = (
                    np.maximum(np.maximum(mu_unc, _z_abs_gu), 1.0)
                    if mu_unc is not None
                    else np.ones(s0_gu_vec.size, dtype=np.float64)
                )
                _red_ok_gu = (
                    (rel_red_c[uncal_idx] >= 0.35)
                    if rel_red_c is not None
                    else np.ones(s0_gu_vec.size, dtype=bool)
                )
                _w_gu_med = float(np.median(w_arr[eff_gu_idx])) if eff_gu_idx.size else float(np.median(w_gm))
                _w_ok_gu = w_arr[uncal_idx] >= 0.05 * max(_w_gu_med, 1.0e-12)
                _rate_fwer_mul_gu = max(1.0, float(_under_fwer) / max(float(tau_base), 4.0)) if is_rate_gu else 1.0
                _tau_sp_floor_gu = (
                    min(0.55 * tau_base, tau_nom_floor_gu * _rate_fwer_mul_gu)
                    if is_rate_gu
                    else tau_nom_floor_gu
                )
                _weak_gap_ok_gu = (
                    (norm_unc_u >= 1.5) | (norm_unc_u >= 5.0 * max(q85_unc_u, 1.0e-12))
                    if is_rate_gu
                    else np.ones(s0_gu_vec.size, dtype=bool)
                )
                extreme_spike_gu = (
                    (norm_unc_u >= 30.0 * np.maximum(sig_row_gu, 1.0e-9))
                    & (norm_unc_u >= _tau_sp_floor_gu)
                    & ((raw_r_gu / ref_mag_gu) >= 0.25)
                    & _red_ok_gu
                    & _w_ok_gu
                    & _weak_gap_ok_gu
                )
                n_sp_gu = int(np.count_nonzero(extreme_spike_gu))
                cap_sp_gu = max(3, int(0.05 * s0_gu_vec.size))
                if n_sp_gu > cap_sp_gu:
                    q85_sp_gu = q85_unc_u
                    if n_sp_gu <= max(6, int(0.12 * s0_gu_vec.size)) and max_unc_u >= max(3.0 * q85_sp_gu, 0.30):
                        sp_idx_gu = np.flatnonzero(extreme_spike_gu & (norm_unc_u >= 40.0 * np.maximum(sig_row_gu, 1.0e-9)))
                        keep_sp_gu = np.zeros(s0_gu_vec.size, dtype=bool)
                        if sp_idx_gu.size > 0:
                            top_k_gu = sp_idx_gu[np.argsort(norm_unc_u[sp_idx_gu])[::-1][:cap_sp_gu]]
                            keep_sp_gu[top_k_gu] = True
                        extreme_spike_gu = keep_sp_gu
                    else:
                        extreme_spike_gu = np.zeros(s0_gu_vec.size, dtype=bool)
                low_red_floor_gu = max(tau_nom_floor_gu, 0.35 * tau_base)
                non_sp_floor_gu = np.where(_red_ok_gu, tau_nom_floor_gu, low_red_floor_gu)
                if is_rate_gu:
                    non_sp_floor_gu = np.minimum(0.55 * tau_base, non_sp_floor_gu * _rate_fwer_mul_gu)
                    if _has_mu_u:
                        small_rel_rate_gu = np.isfinite(raw_r_gu) & (norm_unc_u >= tau_nom_floor_gu) & ((raw_r_gu / ref_mag_gu) < 0.08)
                        non_sp_floor_gu = np.where(small_rel_rate_gu, np.maximum(non_sp_floor_gu, tau_scale), non_sp_floor_gu)
                elif _has_mu_u:
                    small_rel_pot_gu = np.isfinite(raw_r_gu) & (norm_unc_u >= tau_nom_floor_gu) & ((raw_r_gu / ref_mag_gu) < 0.16)
                    non_sp_floor_gu = np.where(small_rel_pot_gu, np.maximum(non_sp_floor_gu, tau_scale), non_sp_floor_gu)
                eff_floor_gu = np.where(
                    extreme_spike_gu,
                    np.maximum(floor_norm_gu, 0.95 * _tau_sp_floor_gu),
                    np.maximum(floor_norm_gu, non_sp_floor_gu),
                )
                thr_row_gu = np.minimum(tau_scale, np.maximum(thr_stu_gu, eff_floor_gu))
                thr_row_gu = np.where(_w_ok_gu, thr_row_gu, tau_scale)
                above_gu_mask = norm_unc_u > thr_row_gu
                n_above_gu = int(np.count_nonzero(above_gu_mask))
                _sub_cluster_smear_gu = (
                    is_rate_gu
                    and n_above_gu >= 6
                    and (not bool(np.any(extreme_spike_gu)))
                    and max_unc_u < 0.65 * tau_base
                )
                if (
                    _sub_cluster_smear_gu
                    or (
                        is_rate_gu
                        and (
                            n_above_gu >= 6
                            or (n_above_gu >= 1 and (not bool(np.any(extreme_spike_gu))) and max_unc_u < 0.75 * tau_base)
                        )
                        and max_unc_u < tau_base
                        and max_unc_u <= 3.0 * max(q75_unc_u, 1.0e-12)
                        and max_unc_u <= 2.5 * max(q80_unc_u, 1.0e-12)
                    )
                ):
                    continue
                has_outlier_gu = n_above_gu > 0
                if (has_outlier_gu or has_mem_gu) and bool(np.any(thr_row_gu < tau_scale - 1.0e-12)):
                    if bucket_scale_memory is not None and update_scale_memory:
                        _commit_pending_ortho_mem(pending_mem_gu)
                        apply_falsifiable_scale_memory(
                            bucket_scale_memory,
                            g_mem_key,
                            sig_p_gu,
                            n_gu,
                            update_scale_memory=True,
                            min_store_gate=1.0e-9,
                            max_store_val=5000.0,
                            decay=0.90,
                            falsify_ratio=0.20,
                        )
                    if per_row_thr is None:
                        per_row_thr = np.full(norm_arr.size, tau_scale, dtype=np.float64)
                    per_row_thr[uncal_idx] = np.minimum(per_row_thr[uncal_idx], thr_row_gu)

    # 势变量组同权重桶反掩蔽数学不变量：直接复用按桶排序紧凑切片 (uniq_b, b_starts, b_sorted_idx)
    if per_row_thr is not None and has_explicit_groups and uniq_b.size > 0:
        n_uniq_am = int(uniq_b.size)
        for bi_am in range(n_uniq_am):
            am_s0 = int(b_starts[bi_am])
            am_s1 = int(b_starts[bi_am + 1]) if (bi_am + 1 < n_uniq_am) else int(b_sorted_idx.size)
            if (am_s1 - am_s0) < 4:
                continue
            _am_idx = b_sorted_idx[am_s0:am_s1]
            if int(g_arr[int(_am_idx[0])]) not in pot_groups:
                continue
            if True:
                _am_norms = norm_arr[_am_idx]
                _am_pk_pos = int(np.argmax(_am_norms))
                _am_max = float(_am_norms[_am_pk_pos])
                _am_pk_row = int(_am_idx[_am_pk_pos])
                if _am_max >= max(15.0 * tau_scale, 30.0):
                    _am_med = float(np.median(_am_norms))
                    _am_q85 = float(np.percentile(_am_norms, 85.0))
                    if (
                        _am_max >= 3.0 * max(_am_med, 1.0)
                        and _am_max >= 2.0 * max(_am_q85, 1.0)
                        and float(per_row_thr[_am_pk_row]) > 0.40 * _am_max
                    ):
                        _am_cap = max(
                            tau_scale,
                            min(max(12.0 * tau_scale, 3.0 * max(_am_med, 1.0)), 0.40 * _am_max),
                        )
                        per_row_thr[_am_idx] = np.minimum(per_row_thr[_am_idx], _am_cap)
                if (
                    _am_idx.size >= 6
                    and _am_max >= max(8.0 * tau_scale, 20.0)
                    and float(per_row_thr[_am_pk_row]) > 0.65 * _am_max
                    and res_vec_safe is not None
                    and has_bi_mag
                ):
                    # 带符号反对称共模拖拽反掩蔽定理（Signed Anti-Symmetric Common-Mode Drag Anti-Masking）：
                    # 依据 WLS 残差零和平衡条件，少数极大粗差（如压力归零/断线）会把同连通岛多数健康势测点
                    # 整体拖拽向反方向形成中等幅值共模偏移，致使无符号 Q50/Q25 被抬爆屏蔽顶峰本身。
                    # 严格要求顶峰显著脱离主体与 85% 分位簇、物理相对畸变 >= 20%、同号占比 <= 30% 且反号占比 >= 50%、
                    # 顶峰幅值 >= 2.2 * 反号极值，封顶于 1.5 * 反号极值以上以精准放行顶峰并零误杀健康反号测点。
                    _am_med_s = float(np.median(_am_norms))
                    _r_pk_s = float(res_vec_safe[_am_pk_row])
                    _z_pk_s = float(np.asarray(z_values, dtype=np.float64).ravel()[_am_pk_row])
                    _ze_pk_s = float(np.asarray(z_est, dtype=np.float64).ravel()[_am_pk_row])
                    _ref_pk_s = max(abs(_z_pk_s) if np.isfinite(_z_pk_s) else 0.0, abs(_ze_pk_s) if np.isfinite(_ze_pk_s) else 0.0, 1.0)
                    if (
                        np.isfinite(_r_pk_s)
                        and abs(_r_pk_s) > 0.0
                        and (abs(_r_pk_s) / _ref_pk_s) >= 0.20
                        and _am_max >= 3.0 * max(_am_med_s, 1.0)
                    ):
                        _am_res_sub = res_vec_safe[_am_idx]
                        _pk_sgn = 1.0 if _r_pk_s > 0.0 else -1.0
                        _nz_m = np.isfinite(_am_res_sub) & (_am_norms >= 0.5)
                        _n_nz = int(np.count_nonzero(_nz_m))
                        if _n_nz >= 5:
                            _same_m = _nz_m & ((_am_res_sub * _pk_sgn) > 0.0)
                            _opp_m = _nz_m & ((_am_res_sub * _pk_sgn) < 0.0)
                            _n_same = int(np.count_nonzero(_same_m))
                            _n_opp = int(np.count_nonzero(_opp_m))
                            if _n_same <= int(0.30 * _n_nz) and _n_opp >= int(0.50 * _n_nz):
                                _opp_max = float(np.max(_am_norms[_opp_m]))
                                if _am_max >= 2.2 * max(_opp_max, 1.0):
                                    _anti_cap = max(
                                        tau_scale,
                                        min(0.65 * _am_max, max(4.0 * tau_scale, 1.5 * _opp_max)),
                                    )
                                    if _anti_cap < float(per_row_thr[_am_pk_row]):
                                        per_row_thr[_am_idx] = np.minimum(per_row_thr[_am_idx], _anti_cap)
                if (
                    _am_idx.size <= 120
                    and _am_max >= max(2.2 * tau_scale, 6.0)
                    and float(per_row_thr[_am_pk_row]) > _am_max
                    and res_vec_safe is not None
                    and has_bi_mag
                ):
                    # 小样本势变量同权重桶多点强粗差拓扑涂抹证伪（独立 if 消除 >=15*tau_scale 单调性反转死区）：
                    # 当顶峰出现严重物理畸变（如电压相对偏差 >= 12%）且 MAD 被拓扑涂抹抬高掩蔽该顶峰时，
                    # 在剥离低权与准零冗余后的同桶有效高权样本上以 75% 崩溃点 Q25/0.318639 复核背景尺度上界。
                    _r_pk_abs = abs(float(res_vec_safe[_am_pk_row]))
                    _z_pk_raw = float(np.asarray(z_values, dtype=np.float64).ravel()[_am_pk_row])
                    _ze_pk_raw = float(np.asarray(z_est, dtype=np.float64).ravel()[_am_pk_row])
                    _z_pk_abs = abs(_z_pk_raw) if np.isfinite(_z_pk_raw) else 0.0
                    _ze_pk_abs = abs(_ze_pk_raw) if np.isfinite(_ze_pk_raw) else 0.0
                    _ref_pk = max(_z_pk_abs, _ze_pk_abs, 1.0)
                    if np.isfinite(_r_pk_abs) and (_r_pk_abs / _ref_pk) >= 0.12:
                        _am_real_local = w_arr[_am_idx] > 0.5
                        _am_base_idx = _am_idx[_am_real_local] if int(np.count_nonzero(_am_real_local)) >= 6 else _am_idx
                        _am_eff_idx = _eff_scale_idx(_am_base_idx, min_req=6)
                        _am_deatt = deatt_norm_arr[_am_eff_idx] if _am_eff_idx.size > 0 else deatt_norm_arr[_am_idx]
                        _s25_am = float(np.percentile(_am_deatt, 25.0)) / 0.31863936396437514
                        _s50_am = float(robust_half_normal_scale(_am_deatt))
                        # 仅当 50% 崩溃点尺度显著被涂抹虚夸 (> 1.45 * s25) 或 s25 远低于顶峰时证伪涂抹
                        if np.isfinite(_s25_am) and (_s50_am > 1.45 * max(_s25_am, 0.5) or tau_scale * max(1.0, _s25_am * 1.35) < 0.85 * _am_max):
                            _smear_cap = max(tau_scale, tau_scale * max(1.0, _s25_am * 1.35))
                            if _smear_cap < float(per_row_thr[_am_pk_row]):
                                per_row_thr[_am_idx] = np.minimum(per_row_thr[_am_idx], _smear_cap)

    if per_row_thr is not None:
        per_row_thr = np.where(np.isfinite(per_row_thr) & (per_row_thr > 0.0), per_row_thr, tau_scale)
    return tau_scale, per_row_thr


def apply_potential_to_rate_noise_envelope(
    per_row_thr: Optional[np.ndarray],
    base_thr: float,
    n_rows: int,
    *,
    rate_rows: np.ndarray,
    induced_1sigma: np.ndarray,
    weights: np.ndarray,
    z_values: np.ndarray,
    z_est: np.ndarray,
    leverage: Optional[np.ndarray] = None,
    pot_bg_scale: float = 0.0,
    pot_scale_gate: float = 1.50,
    beta_light: float = 0.45,
    beta_same_sign: float = 0.25,
    light_est_mult: float = 1.50,
    same_sign_ratio_cap: float = 2.50,
) -> Optional[np.ndarray]:
    """跨通道势-率方差传播包络校准（Cross-Channel Potential-to-Rate Variance Propagation Envelope）。

    数学原理：
    当势通道（节点压力/直流电压）存在显著超标背景噪声（``pot_bg_scale > pot_scale_gate``）时，
    两端势变量状态估计抖动会通过高管导流体阻力律 ``q = c * sign(Δπ) * sqrt(|Δπ|)`` 或低阻直流支路
    ``P = V_i * (V_i - V_j) / R`` 向正常率测点诱导出量级为 ``induced_1sigma`` 的物理表观残差，
    而率通道主体中位数因多数支路未受两端强噪夹击而无法察觉。
    反掩蔽安全设计：
    1. 严格门控：无噪与常规 1σ 高斯小噪算例（``pot_bg_scale <= 1.50``）100% 休眠零改动；
    2. 轻载诱导保护：仅当 ``|z| < |z_est|`` 且 ``|z_est| <= 1.5 * induced_1sigma``（估计流完全落在端点势噪声诱导包络内、
       表计自身读数更温和）时应用 ``beta_light`` 正交合成，对真实大流量表掉零粗差与爆冲粗差严格零掩蔽；
    3. 同号主干保护：仅当 ``z * z_est > 0`` 且量级比 ``<= 2.5`` 时应用温和 ``beta_same_sign`` 正交合成，
       对反号与倍增爆冲粗差严格零掩蔽。
    """
    tau = float(base_thr)
    if (
        not np.isfinite(tau)
        or tau <= 0.0
        or not np.isfinite(float(pot_bg_scale))
        or float(pot_bg_scale) <= float(pot_scale_gate)
        or n_rows <= 0
    ):
        return per_row_thr
    r_idx = np.asarray(rate_rows, dtype=np.intp).ravel()
    sig_ind = np.asarray(induced_1sigma, dtype=np.float64).ravel()
    if r_idx.size == 0 or sig_ind.size != r_idx.size:
        return per_row_thr
    w_arr = np.asarray(weights, dtype=np.float64).ravel()
    zv_arr = np.asarray(z_values, dtype=np.float64).ravel()
    ze_arr = np.asarray(z_est, dtype=np.float64).ravel()
    if w_arr.size != n_rows or zv_arr.size != n_rows or ze_arr.size != n_rows:
        return per_row_thr

    valid_r = (
        (r_idx >= 0)
        & (r_idx < n_rows)
        & np.isfinite(sig_ind)
        & (sig_ind > 1.0e-12)
    )
    if not np.any(valid_r):
        return per_row_thr
    r_idx = r_idx[valid_r]
    sig_ind = sig_ind[valid_r]

    w_r = w_arr[r_idx]
    z_r = zv_arr[r_idx]
    ze_r = ze_arr[r_idx]
    ok_v = np.isfinite(w_r) & (w_r > 0.0) & np.isfinite(z_r) & np.isfinite(ze_r)
    if not np.any(ok_v):
        return per_row_thr
    r_idx = r_idx[ok_v]
    sig_ind = sig_ind[ok_v]
    w_r = w_r[ok_v]
    z_r = z_r[ok_v]
    ze_r = ze_r[ok_v]

    abs_z = np.abs(z_r)
    abs_ze = np.abs(ze_r)
    # 情形 A：轻载正常表计被两端势噪声拉高估计值（严格排除 |z| >= |z_est| 的爆冲粗差及 |z_est| >> sig_ind 的重载掉零粗差）
    is_light_induced = (abs_z < abs_ze) & (abs_ze <= float(light_est_mult) * sig_ind)
    # 情形 B：同号且量级一致的主干支路因势噪声引起的估计偏差（严格排除反号与 >2.5x 倍增粗差）
    # 使用留一预测幅值代理替代裸 z_est，杜绝高杠杆爆冲粗差把 z_est 拉向自身而伪装成同号量级一致
    if leverage is not None and int(np.asarray(leverage).size) == n_rows:
        lev_r_all = np.asarray(leverage, dtype=np.float64).ravel()[r_idx]
        ze_b = deleted_prediction_magnitude_proxy(z_r, ze_r, z_r - ze_r, w_r, lev_r_all)
    else:
        ze_b = ze_r
    same_sign = (z_r * ze_b) > 0.0
    abs_ze_b = np.abs(ze_b)
    min_mag = np.minimum(abs_z, abs_ze_b)
    max_mag = np.maximum(abs_z, abs_ze_b)
    is_same_mag = same_sign & (min_mag > 1.0e-12) & (max_mag <= float(same_sign_ratio_cap) * min_mag)

    beta = np.zeros(r_idx.size, dtype=np.float64)
    if np.any(is_same_mag):
        beta = np.where(is_same_mag, float(beta_same_sign), beta)
    if np.any(is_light_induced):
        beta = np.where(is_light_induced, np.maximum(beta, float(beta_light)), beta)
    active = beta > 0.0
    if not np.any(active):
        return per_row_thr

    r_act = r_idx[active]
    sig_act = sig_ind[active]
    w_act = w_r[active]
    beta_act = beta[active]

    gam = float(DEFAULT_RESIDUAL_SHRINKAGE_GAMMA)
    if leverage is not None and int(np.asarray(leverage).size) == n_rows:
        lev_act = np.maximum(np.asarray(leverage, dtype=np.float64).ravel()[r_act], 0.0)
        s_red = np.where(np.isfinite(lev_act), np.clip(1.0 - w_act * lev_act, 0.0, 1.0), 0.5)
        denom = np.sqrt(np.maximum((1.0 - gam) * s_red + gam, gam))
    else:
        denom = 1.0
    kappa_ind = (np.sqrt(w_act) * sig_act) / denom
    ind_thr = tau * beta_act * kappa_ind

    out_thr = per_row_thr if per_row_thr is not None else None
    cur_base = (
        np.maximum(out_thr[r_act], tau)
        if out_thr is not None
        else np.full(r_act.size, tau, dtype=np.float64)
    )
    comb_thr = np.hypot(cur_base, ind_thr)
    need_up = np.isfinite(comb_thr) & (comb_thr > cur_base)
    if not np.any(need_up):
        return per_row_thr
    if out_thr is None:
        out_thr = np.full(n_rows, tau, dtype=np.float64)
    else:
        out_thr = out_thr.copy()
    out_thr[r_act[need_up]] = comb_thr[need_up]
    return out_thr


def apply_ac_jacobian_potential_to_flow_envelope(
    per_row_thr: Optional[np.ndarray],
    eff_threshold: float,
    H,
    *,
    ac_v_mask: np.ndarray,
    ac_rate_rows: np.ndarray,
    v_state_cols: np.ndarray,
    theta_state_cols: Optional[np.ndarray],
    residual: np.ndarray,
    normalized: np.ndarray,
    weights: np.ndarray,
    z_values: np.ndarray,
    z_est: np.ndarray,
    leverage: Optional[np.ndarray] = None,
    bucket_scale_memory: Optional[dict] = None,
    update_scale_memory: bool = False,
    mem_key_base: int = -51100,
    c_theta: float = 0.75,
    phys_v_gate: float = 0.015,
    beta_light: float = 0.45,
    beta_same_sign: float = 0.0,
) -> Optional[np.ndarray]:
    """交流支路/变压器一阶雅可比势-流方差传播包络（双条件门控 + 轻载保护）。

    数学原理：
    利用稀疏雅可比矩阵 ``H`` 对交流电压列 ``V`` 与相角列 ``θ`` 的精确一阶灵敏度二范数：
    ``σ_{e,ind} = sqrt(||H_{e,V}||_2^2 + (c_θ ||H_{e,θ}||_2)^2) * σ_{V,ac}``，
    天然统一覆盖 ``ACBranch / ACTransformer / ACThreeWindingTransformer`` 的有功、无功与电流测点。
    门控采用双条件或门 ``av_bg_scale > 1.50 or sigma_v_ac > phys_v_gate``（默认 ``0.015 p.u.``），
    既在无噪与常规 0.1%~0.5% SCADA 精度下严格休眠，也能捕捉低权电压表物理大噪经低阻抗高权支路
    放大引发的轻载假阳性；默认 ``beta_same_sign = 0.0`` 保证对同号、爆冲及反号真粗差零掩蔽。
    """
    n_rows = int(normalized.size)
    if (
        n_rows <= 0
        or float(eff_threshold) <= 0.0
        or H is None
        or not is_sparse_matrix(H)
        or int(H.shape[0]) != n_rows
        or int(ac_v_mask.size) != n_rows
        or int(ac_rate_rows.size) <= 0
    ):
        return per_row_thr
    if int(np.count_nonzero(ac_v_mask)) < 8:
        return per_row_thr

    # 仅当非零残差测点占主体（>=25%）且中位数达标称级（>=0.45）时才过滤零残差死区，
    # 严禁在欠标定配网中把 98% 正常低残差电压表剔除而误用 2% 坏电压表估算电压本底噪声 sigma_v_ac。
    n_av_all = int(np.count_nonzero(ac_v_mask))
    ac_v_pos = ac_v_mask & (normalized > 2.5e-2)
    n_av_pos = int(np.count_nonzero(ac_v_pos))
    if (
        n_av_pos >= max(8, (n_av_all + 3) // 4)
        and _fast_median_1d(np.asarray(normalized[ac_v_pos], dtype=np.float64)) >= 0.45
    ):
        ac_v_use = ac_v_pos
    else:
        ac_v_use = ac_v_mask
    norm_av = np.asarray(normalized[ac_v_use], dtype=np.float64)
    if leverage is not None and int(np.asarray(leverage).size) == n_rows:
        s_av = np.clip(
            1.0 - weights[ac_v_use] * np.maximum(np.asarray(leverage, dtype=np.float64)[ac_v_use], 0.0),
            0.0,
            1.0,
        )
        eta_av = np.sqrt(s_av / np.maximum(0.98 * s_av + 0.02, 1.0e-12))
        norm_av = norm_av / np.maximum(eta_av, 0.25)
    av_bg_scale = float(robust_half_normal_scale(norm_av))
    sigma_v_ac = float(robust_half_normal_scale(np.abs(np.asarray(residual, dtype=np.float64)[ac_v_use])))
    k_bg = int(mem_key_base) - 1
    k_sig = int(mem_key_base) - 2
    n_av_use = int(norm_av.size)
    av_bg_scale = apply_falsifiable_scale_memory(
        bucket_scale_memory,
        k_bg,
        av_bg_scale,
        n_av_use,
        update_scale_memory=False,
        max_store_val=5000.0,
        require_cur_le=1.05,
    )
    sigma_v_ac = apply_falsifiable_scale_memory(
        bucket_scale_memory,
        k_sig,
        sigma_v_ac,
        n_av_use,
        update_scale_memory=False,
    )

    n_cols = int(H.shape[1])
    if n_cols <= 0:
        return per_row_thr
    col_w = np.zeros(n_cols, dtype=np.float64)
    v_cols = np.asarray(v_state_cols, dtype=np.intp).ravel()
    v_cols = v_cols[(v_cols >= 0) & (v_cols < n_cols)]
    if v_cols.size > 0:
        col_w[v_cols] = 1.0
    if theta_state_cols is not None and float(c_theta) > 0.0:
        th_cols = np.asarray(theta_state_cols, dtype=np.intp).ravel()
        th_cols = th_cols[(th_cols >= 0) & (th_cols < n_cols)]
        if th_cols.size > 0:
            col_w[th_cols] = max(float(c_theta) * float(c_theta), 0.0)
    if not np.any(col_w > 0.0):
        return per_row_thr

    H_csr = H if getattr(H, "format", None) == "csr" else H.tocsr()
    r_idx = np.asarray(ac_rate_rows, dtype=np.intp).ravel()
    r_idx = r_idx[(r_idx >= 0) & (r_idx < n_rows)]
    if r_idx.size <= 0:
        return per_row_thr

    # 欠标定校准态跨通道相对权重失配的精确幂等投影凸组合方差上界：
    # 设归一化残差 r̃_e = (1/√S_ee) Σ_j S_ej ẽ_j，对称幂等投影矩阵 S 满足 Σ_{j≠e} S_ej² = S_ee(1 - S_ee)，
    # 故 Var(r̃_e) = S_ee·s_e² + (1/S_ee) Σ_{j≠e} S_ej² s_j² ≤ S_ee·s_e² + (1 - S_ee)·s_pot²。
    # 当功率/负荷/电流行门限 τ_e 低于同域电压通道门限 τ_pot 时，按 τ_e* = √(S_ee·τ_e² + (1 - S_ee)·τ_pot²)
    # 紧致抬升，统一覆盖 ACBranch/ACTransformer/ACLoad/ACGenerator 且绝不超过 τ_pot，对真实粗差零掩蔽。
    out_thr = per_row_thr
    if out_thr is not None and int(np.asarray(out_thr).size) == n_rows:
        under_r_mask = np.isfinite(out_thr[r_idx]) & (out_thr[r_idx] > 0.0) & (out_thr[r_idx] < float(eff_threshold) - 1.0e-9)
        if np.any(under_r_mask):
            norm_v_all = np.asarray(normalized[ac_v_mask], dtype=np.float64)
            if leverage is not None and int(np.asarray(leverage).size) == n_rows:
                s_v_all = np.clip(
                    1.0 - np.asarray(weights, dtype=np.float64)[ac_v_mask]
                    * np.maximum(np.asarray(leverage, dtype=np.float64).ravel()[ac_v_mask], 0.0),
                    0.0,
                    1.0,
                )
                gam_v = float(DEFAULT_RESIDUAL_SHRINKAGE_GAMMA)
                eta_v_all = np.sqrt(s_v_all / np.maximum((1.0 - gam_v) * s_v_all + gam_v, 1.0e-12))
                norm_v_deatt = norm_v_all / np.maximum(eta_v_all, 0.25)
                s_v_bg = float(robust_half_normal_scale(norm_v_deatt))
                # 在高阻配网中低 S_vv 电压表残差与低噪率变量凸组合混叠会低估真实电压本底尺度 s_V，
                # 取高冗余电压子集 (S_vv >= 0.50, n >= 24) 无偏还原电压通道真实本底噪声。
                _hi_sv = s_v_all >= 0.50
                if int(np.count_nonzero(_hi_sv)) >= 24:
                    _s_v_hi = float(robust_half_normal_scale(norm_v_deatt[_hi_sv]))
                    if np.isfinite(_s_v_hi) and _s_v_hi > s_v_bg:
                        s_v_bg = _s_v_hi
            else:
                norm_v_deatt = norm_v_all
                s_v_bg = float(robust_half_normal_scale(norm_v_deatt))
            v_thr_vals = np.asarray(out_thr[ac_v_mask], dtype=np.float64)
            v_thr_fin = v_thr_vals[np.isfinite(v_thr_vals) & (v_thr_vals > 0.0) & (v_thr_vals < float(eff_threshold) - 1.0e-9)]
            # eff_threshold 已由上层经 FWER 校正，直接复用其下界避免二次叠加 2*log(n/10) 导致中等粗差漏检；
            # 当电压本底处于深欠标定态 (s_v_bg < 0.08) 时严格以真实本底学生化界 s_v_bg * fwer_u 传播，
            # 严禁将电压行人为名义地板 (0.45) 误作真实电压方差传播进支路潮流导致配网 20σ 粗差大面积漏检。
            _deep_clean_v = (
                np.isfinite(s_v_bg)
                and s_v_bg < 0.05
                and float(np.max(norm_v_all)) < 0.75 * float(eff_threshold)
                and float(np.max(np.asarray(normalized[r_idx], dtype=np.float64))) < 0.75 * float(eff_threshold)
            )
            # 若本轮电压通道已检出待剥离的坏电压元凶，则先剥离坏电压，暂停本轮压低率变量名义地板，
            # 防止坏电压向周边多条正常低阻抗/配网支路涂抹引发连坐误删。
            _has_active_v_bad = bool(
                np.any(
                    np.isfinite(v_thr_vals)
                    & (v_thr_vals > 0.0)
                    & (norm_v_all > v_thr_vals)
                )
            )
            if _deep_clean_v and (not _has_active_v_bad):
                _n_rate_fwer = math.sqrt(2.0 * math.log(max(float(r_idx.size), 100.0) / 0.01))
                fwer_u = max(float(eff_threshold), 4.2, _n_rate_fwer)
                tau_pot_v = float(s_v_bg * fwer_u) if (np.isfinite(s_v_bg) and s_v_bg > 1.0e-5) else 0.0
            else:
                fwer_u = max(float(eff_threshold), 4.2)
                tau_pot_v = float(s_v_bg * fwer_u) if (np.isfinite(s_v_bg) and s_v_bg > 1.0e-5) else 0.0
                if v_thr_fin.size > 0:
                    tau_pot_v = max(tau_pot_v, float(np.median(v_thr_fin)))
            tau_pot_v = min(float(eff_threshold), tau_pot_v)
            r_u = r_idx[under_r_mask]
            cur_u = np.asarray(out_thr[r_u], dtype=np.float64)
            if leverage is not None and int(np.asarray(leverage).size) == n_rows:
                w_u = np.maximum(np.asarray(weights, dtype=np.float64)[r_u], 0.0)
                lev_u = np.maximum(np.asarray(leverage, dtype=np.float64).ravel()[r_u], 0.0)
                s_u = np.where(np.isfinite(lev_u), np.clip(1.0 - w_u * lev_u, 0.0, 1.0), 0.5)
            else:
                s_u = np.full(r_u.size, 0.5, dtype=np.float64)
            comb_u = cur_u.copy()
            if np.isfinite(tau_pot_v) and tau_pot_v > 1.0e-5:
                comb_u = np.where(
                    tau_pot_v > comb_u,
                    np.sqrt(s_u * (comb_u * comb_u) + (1.0 - s_u) * (tau_pot_v * tau_pot_v)),
                    comb_u,
                )
            # 一阶高斯误差传播定律：当电压通道处于常规标称噪声水平 (s_v_bg >= 0.15) 而率通道被欠标定缩紧时，
            # 低阻抗高导纳支路经 ||H_{e,Vθ}|| 放大后的电压诱导残差包络构成不可压缩物理方差下界；
            # 当电压通道本身也处于极低噪欠标定态 (s_v_bg < 0.15) 时，严格交由上述幂等投影凸组合精确控界，零掩蔽中等粗差。
            if (
                np.isfinite(s_v_bg)
                and s_v_bg >= 0.15
                and np.isfinite(sigma_v_ac)
                and sigma_v_ac > 1.0e-5
                and H_csr.nnz > 0
            ):
                H_u_env = H_csr[r_u]
                if H_u_env.nnz > 0:
                    rv_u = sparse_row_sq_sum(H_u_env, col_w)
                    sig_ind_u = np.sqrt(np.maximum(rv_u, 0.0)) * float(sigma_v_ac)
                    w_u_arr = np.maximum(np.asarray(weights, dtype=np.float64)[r_u], 0.0)
                    tau_ind_u = (fwer_u * np.sqrt(w_u_arr) * sig_ind_u) / np.sqrt(np.maximum(s_u, 0.25))
                    comb_u = np.maximum(comb_u, tau_ind_u)
            comb_u = np.minimum(float(eff_threshold), comb_u)
            need_u = np.isfinite(comb_u) & (comb_u > cur_u + 1.0e-12)
            if np.any(need_u):
                out_thr = out_thr.copy()
                out_thr[r_u[need_u]] = comb_u[need_u]

    ref_v_1sigma = max(float(phys_v_gate) / 1.50, 1.0e-6)
    eff_av_scale = max(av_bg_scale, sigma_v_ac / ref_v_1sigma)
    if not (eff_av_scale > 1.50 and np.isfinite(sigma_v_ac) and sigma_v_ac > 1.0e-4):
        if bucket_scale_memory is not None and update_scale_memory:
            # 电压通道已回归标称噪声水平时，允许截尾证伪释放旧污染记忆
            apply_falsifiable_scale_memory(
                bucket_scale_memory,
                k_bg,
                float(robust_half_normal_scale(norm_av)),
                n_av_use,
                update_scale_memory=True,
                min_store_gate=1.50,
                require_cur_le=1.05,
            )
            apply_falsifiable_scale_memory(
                bucket_scale_memory,
                k_sig,
                float(robust_half_normal_scale(np.abs(np.asarray(residual, dtype=np.float64)[ac_v_use]))),
                n_av_use,
                update_scale_memory=True,
                min_store_gate=1.0e9,
            )
        return out_thr
    if bucket_scale_memory is not None and update_scale_memory:
        apply_falsifiable_scale_memory(
            bucket_scale_memory,
            k_bg,
            av_bg_scale,
            n_av_use,
            update_scale_memory=True,
            min_store_gate=0.0,
            max_store_val=5000.0,
        )
        apply_falsifiable_scale_memory(
            bucket_scale_memory,
            k_sig,
            sigma_v_ac,
            n_av_use,
            update_scale_memory=True,
            min_store_gate=0.0,
        )

    H_sub = H_csr[r_idx]
    if H_sub.nnz <= 0:
        return out_thr
    row_var = sparse_row_sq_sum(H_sub, col_w)
    sig_ind = np.sqrt(np.maximum(row_var, 0.0)) * sigma_v_ac
    return apply_potential_to_rate_noise_envelope(
        out_thr,
        float(eff_threshold),
        n_rows,
        rate_rows=r_idx,
        induced_1sigma=sig_ind,
        weights=weights,
        z_values=np.asarray(z_values, dtype=np.float64),
        z_est=np.asarray(z_est, dtype=np.float64),
        leverage=leverage,
        pot_bg_scale=eff_av_scale,
        beta_light=float(beta_light),
        beta_same_sign=float(beta_same_sign),
    )


DEFAULT_RESIDUAL_SHRINKAGE_GAMMA = 0.02
UNCONVERGED_RESIDUAL_SHRINKAGE_GAMMA = 0.35


def compute_normalized_residuals_for_bad_data(
    residual: np.ndarray,
    weights: np.ndarray,
    leverage: Optional[np.ndarray],
    *,
    is_pseudo: Optional[np.ndarray] = None,
    critical_ratio: float = DEFAULT_CRITICAL_REDUNDANCY_RATIO,
    shrinkage_gamma: Optional[float] = None,
    min_rel_redundancy: float = DEFAULT_RESIDUAL_SHRINKAGE_GAMMA,
    converged: bool = True,
    critical_noise_sigma: float = 1e-4,
) -> Tuple[np.ndarray, np.ndarray]:
    """计算坏数据辨识平滑收缩正则化残差并返回临界量测掩码 ``(regularized_residual, critical_mask)``。

    采用 Tikhonov / Ledoit-Wolf 后验残差协方差对角收缩准则：
        Omega_reg,ii = (1 - gamma) * max(R_ii - H_ii, 0) + gamma * R_ii
                     = R_ii * [(1 - gamma) * (1 - h_ii)_+ + gamma],
        r_reg,i = |r_i| / sqrt(Omega_reg,ii).
    数学性质：
    - 收敛驻点态（converged=True，满足正交投影 r = S*e）：采用 gamma=0.02，高冗余区渐近逼近经典最大标准化残差 r_N，
      保持单源 GLRT 最优检验功效，准临界弱冗余区光滑单调饱和至 7.07*sqrt(w_i)*|r_i|；
    - 未收敛早停态（converged=False，尚未满足 H^T W r = 0，正交投影未成立）：自动采用保守收缩系数
      gamma_unconv=0.35（最大放大上界 1.69x），杜绝未收敛迭代漂移在低冗余测点处被分母坍缩虚假放大 7 倍引发误删，
      待强粗差清理并收敛后自动恢复全精度 GLRT 功效；
    - 恒满足双边严格不等式：sqrt(w_i)*|r_i| <= r_reg,i <= |r_i| / sqrt(gamma * R_ii)；
    - 结构临界量测（(R_ii - H_ii)/R_ii <= critical_ratio）与硬物理保护行（is_pseudo）统一归零屏蔽。
    """
    res = np.asarray(residual, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    valid_row = np.isfinite(w) & (w > 0.0) & np.isfinite(res)
    _tiny_w = float(np.finfo(np.float64).tiny)
    w_safe = np.where(valid_row, np.maximum(w, _tiny_w), 0.0)
    sqrt_w_safe = np.sqrt(w_safe)
    pseudo_arr = None
    if is_pseudo is not None:
        p_tmp = np.asarray(is_pseudo, dtype=bool)
        if p_tmp.size == res.size:
            pseudo_arr = p_tmp
    res_safe = np.where(valid_row, res, 0.0)
    if leverage is None:
        normalized = np.abs(res_safe) * sqrt_w_safe
        if pseudo_arr is not None and np.any(pseudo_arr):
            normalized[pseudo_arr] = 0.0
        return normalized, np.zeros(res.size, dtype=bool)

    lev = np.asarray(leverage, dtype=np.float64)
    lev_fin = np.isfinite(lev)
    # 统一采用无量纲帽子矩阵对角元 h_ii = w_i * lev_i 与相对冗余度 s_ii = 1 - h_ii，
    # 避免 0 < w_i < 1e-12 时 1/max(w, 1e-12) 截断造成方差失真及与 is_critical_leverage_row 口径分裂；
    # 先屏蔽无效行/非有限杠杆再相乘，杜绝 0.0 * inf = NaN 警告
    h_dimless = np.where(valid_row & lev_fin, w_safe, 0.0) * np.where(valid_row & lev_fin, lev, 0.0)
    rel_red = 1.0 - h_dimless
    # NaN / 非有限杠杆率不可被置 0 放大 7.07x，统一按临界保护屏蔽防误删健康测点
    critical_mask = valid_row & ((~lev_fin) | (~np.isfinite(rel_red)) | (rel_red <= float(critical_ratio)))
    eff_min_gamma = (
        float(min_rel_redundancy)
        if converged
        else max(float(min_rel_redundancy), float(UNCONVERGED_RESIDUAL_SHRINKAGE_GAMMA))
    )
    gamma = float(
        np.clip(
            eff_min_gamma if shrinkage_gamma is None else shrinkage_gamma,
            0.0,
            1.0,
        )
    )
    rel_red_pos = np.maximum(np.where(np.isfinite(rel_red), rel_red, 0.0), 0.0)
    eff_rel_var = np.maximum((1.0 - gamma) * rel_red_pos + gamma, 1.0e-12)
    normalized = (np.abs(res_safe) * sqrt_w_safe) / np.sqrt(eff_rel_var)
    if np.any(critical_mask):
        # 结构临界量测不可删除（无伪量测备份时删去必致奇异），统一归零；配对伪量测强粗差由下游物理先验新息解封
        normalized[critical_mask] = 0.0
    if pseudo_arr is not None and np.any(pseudo_arr):
        # 硬物理等式约束与内部合成盲区伪量测绝不参与坏数据排除
        normalized[pseudo_arr] = 0.0
    return normalized, critical_mask


compute_regularized_residuals_for_bad_data = compute_normalized_residuals_for_bad_data


def unmask_pseudo_paired_gross_errors(
    H,
    residual: np.ndarray,
    weights: np.ndarray,
    leverage: Optional[np.ndarray],
    normalized: np.ndarray,
    critical_mask: np.ndarray,
    *,
    is_pseudo: Optional[np.ndarray] = None,
    z_values: Optional[np.ndarray] = None,
    min_pseudo_wres: float = 1.5,
    min_prior_z: float = 4.2,
) -> np.ndarray:
    """基于先验物理尺度标定（Prior-Calibrated Innovation Test）解封有伪量测兜底的准临界真实强粗差。

    在 WLS 估计中，伪量测采用极小正则权重（如 ``w_p = 1e-4``）以实现正常态零偏置，但其先验物理不确定度
    并非 ``1/sqrt(w_p) = 100 pu``，而是由物理基准尺度 ``sigma_phys`` 决定（标幺势变量约 ``0.10 pu``，
    有名值势先验约 ``0.16 * |z_p|``）。当高缺测局部盲区出现“1 条高权真实强粗差 + 1 条先验伪量测兜底”时，
    真实粗差的相对冗余度 ``1 - w_i * H_ii ~ w_p / w_i <= 1e-4`` 被 ``critical_mask`` 置零，且经典归一化残差
    退化为 ``sqrt(w_p) * |r_p| ~ 0``。本算子检测物理先验严重越界的低权支撑行，在确认该状态列活跃度数 >= 2
    （删去真实粗差后仍有伪量测保持结构满秩）时，解封配对真实测点并赋予先验标定检验统计量。
    """
    if (
        H is None
        or leverage is None
        or not is_sparse_matrix(H)
        or not np.any(critical_mask)
    ):
        return np.empty(0, dtype=np.intp)
    res = np.asarray(residual, dtype=np.float64).ravel()
    w = np.asarray(weights, dtype=np.float64).ravel()
    lev = np.asarray(leverage, dtype=np.float64).ravel()
    m = int(res.size)
    if int(H.shape[0]) != m or w.size != m or lev.size != m:
        return np.empty(0, dtype=np.intp)
    w_pos = np.where(np.isfinite(w) & (w > 0.0), w, 0.0)
    has_explicit_pseudo = is_pseudo is not None and np.asarray(is_pseudo).size == m
    prot = (
        np.asarray(is_pseudo, dtype=bool).ravel()
        if has_explicit_pseudo
        else np.zeros(m, dtype=bool)
    )
    # 优先依据显式保护/伪量测掩码识别弱先验行与非保护真实测点，避免绝对权重硬编码 (0.5 / 1.0)
    # 误伤有名值蒸汽比焓 (w ~ 0.01) 与 kW 级热功率 (w ~ 1e-5) 真实测点。
    if has_explicit_pseudo:
        low_mask = prot & (w_pos > 0.0) & (w_pos <= 1.0)
    else:
        low_mask = (w_pos > 0.0) & (w_pos <= 0.5)
    if not np.any(low_mask):
        return np.empty(0, dtype=np.intp)

    abs_res = np.abs(res)
    safe_abs_res = np.where(w_pos > 0.0, abs_res, 0.0)
    w_res_score = np.sqrt(w_pos) * safe_abs_res
    prior_score = w_res_score.copy()
    if z_values is not None and np.asarray(z_values).size == m:
        z_arr = np.abs(np.asarray(z_values, dtype=np.float64).ravel())
        # 仅对具备明确正物理基准的势先验（如标幺电压 1.0 pu、正压力/温度/比焓先验）启用物理尺度创新度，
        # 绝不对 z_p == 0 的零功率/零流量先验误报重载支路
        has_pos_prior = low_mask & np.isfinite(z_arr) & (z_arr > 0.2)
        if np.any(has_pos_prior):
            sigma_phys = np.where(z_arr <= 2.0, 0.10 * np.maximum(z_arr, 1.0), 0.16 * z_arr)
            prior_score[has_pos_prior] = np.maximum(
                prior_score[has_pos_prior],
                safe_abs_res[has_pos_prior] / np.maximum(sigma_phys[has_pos_prior], 1.0e-6),
            )

    strained_low = low_mask & (
        (w_res_score > float(min_pseudo_wres))
        | (prior_score > float(min_prior_z))
    )
    if not np.any(strained_low):
        return np.empty(0, dtype=np.intp)

    H_csr = H if getattr(H, "format", None) == "csr" else H.tocsr()
    if H_csr.data.size and bool(np.any(H_csr.data == 0.0)):
        H_csr = H_csr.copy()
        H_csr.eliminate_zeros()
    H_csc = _get_cached_csc_for_graph(H_csr)
    c_indptr = H_csc.indptr
    c_indices = H_csc.indices
    low_rows = np.flatnonzero(strained_low)
    active_row_flag = w_pos > 0.0
    real_cand_flag = (
        critical_mask & (~prot) & (w_pos > 0.0) & np.isfinite(abs_res)
        if has_explicit_pseudo
        else (critical_mask & (~prot) & (w_pos > 1.0) & np.isfinite(abs_res))
    )
    rel_red = 1.0 - w_pos * lev

    col_best_score: Dict[int, float] = {}
    pair_unmask_candidates: List[Tuple[int, int, float]] = []
    for lr in low_rows.tolist():
        sc_lr = float(prior_score[lr])
        rs = int(H_csr.indptr[lr])
        re = int(H_csr.indptr[lr + 1])
        nnz_lr = re - rs
        eff_sc = sc_lr
        if eff_sc <= float(min_prior_z) and (math.sqrt(float(w_pos[lr])) * float(abs_res[lr]) <= float(min_pseudo_wres)):
            continue
        if nnz_lr == 1:
            # 单状态数值先验伪量测具备明确单点基准指向
            for col_i in H_csr.indices[rs:re].tolist():
                prev_sc = col_best_score.get(col_i, 0.0)
                if eff_sc > prev_sc:
                    col_best_score[col_i] = eff_sc
        elif nnz_lr == 2 and m <= 36 and (math.sqrt(float(w_pos[lr])) * float(abs_res[lr]) > max(0.8, 0.6 * float(min_pseudo_wres))):
            # 极微稀疏网络（<=36 条量测）中双端支路/流平衡伪量测严重受拉时，仅在关联双列上存在唯一准临界真实测点时无歧义解封
            c0, c1 = int(H_csr.indices[rs]), int(H_csr.indices[rs + 1])
            pair_unmask_candidates.append((c0, c1, max(eff_sc, 4.5)))
    if not col_best_score and not pair_unmask_candidates:
        return np.empty(0, dtype=np.intp)

    row_unmask_score: Dict[int, float] = {}
    for c0, c1, p_sc in pair_unmask_candidates:
        r0 = set(c_indices[int(c_indptr[c0]) : int(c_indptr[c0 + 1])].tolist())
        r1 = set(c_indices[int(c_indptr[c1]) : int(c_indptr[c1 + 1])].tolist())
        both_crit = [
            ri for ri in (r0 & r1)
            if bool(real_cand_flag[ri]) and np.isfinite(rel_red[ri]) and float(rel_red[ri]) > -1.0e-7
        ]
        if len(both_crit) == 1:
            ri = int(both_crit[0])
            act0 = sum(1 for r_x in r0 if r_x != ri and bool(active_row_flag[r_x]))
            act1 = sum(1 for r_x in r1 if r_x != ri and bool(active_row_flag[r_x]))
            if act0 >= 1 and act1 >= 1 and p_sc > row_unmask_score.get(ri, 0.0):
                row_unmask_score[ri] = p_sc
    for col_i, col_sc in col_best_score.items():
        r_sl = c_indices[int(c_indptr[col_i]) : int(c_indptr[col_i + 1])]
        if r_sl.size < 2 or int(np.count_nonzero(active_row_flag[r_sl])) < 2:
            continue
        # 该列必须至少保留 1 条低权/保护支撑，且待解封准临界真实测点数 <= 2，确保删后满秩且定位无歧义
        has_backup = bool(np.any((w_pos[r_sl] <= 0.5) & active_row_flag[r_sl]) or np.any(prot[r_sl] & active_row_flag[r_sl]))
        if not has_backup:
            continue
        crit_reals = [
            int(ri)
            for ri in r_sl.tolist()
            if bool(real_cand_flag[ri]) and np.isfinite(rel_red[ri]) and float(rel_red[ri]) > -1.0e-7
        ]
        if 1 <= len(crit_reals) <= 2:
            for ri in crit_reals:
                if col_sc > row_unmask_score.get(ri, 0.0):
                    row_unmask_score[ri] = col_sc

    if not row_unmask_score:
        return np.empty(0, dtype=np.intp)

    unmasked_rows = np.asarray(sorted(row_unmask_score.keys()), dtype=np.intp)
    critical_mask[unmasked_rows] = False
    gamma_u = float(DEFAULT_RESIDUAL_SHRINKAGE_GAMMA)
    rel_red_u = np.maximum(rel_red[unmasked_rows], 0.0)
    eff_rel_u = np.maximum((1.0 - gamma_u) * rel_red_u + gamma_u, 1.0e-12)
    reg_norm_u = (abs_res[unmasked_rows] * np.sqrt(np.maximum(w_pos[unmasked_rows], 0.0))) / np.sqrt(eff_rel_u)
    prior_norm = np.asarray([row_unmask_score[int(r)] for r in unmasked_rows.tolist()], dtype=np.float64)
    # 以平滑收缩正则化残差与物理先验标定创新度的较大值恢复被伪量测掩蔽的真实强粗差显著性
    normalized[unmasked_rows] = np.maximum(reg_norm_u, prior_norm)
    return unmasked_rows


def update_leverage_after_row_removal(
    prev_leverage: Optional[np.ndarray],
    prev_H,
    prev_weights: np.ndarray,
    remove_pos: int,
    prev_cholmod_factor,
    *,
    keep_shape: bool = False,
    factor_is_post_removal: bool = False,
) -> Optional[np.ndarray]:
    """利用 Sherman-Morrison 秩 1 更新公式快速传播剔除单条量测后的杠杆率。

    - ``factor_is_post_removal=False``（传入 G_old 因子）：
      u = G_old^-1 h_k^T，H_ii^new = H_ii^old + (w_k / (1 - w_k h_k u)) * (h_i u)^2；
    - ``factor_is_post_removal=True``（传入 G_new 因子，正定逆向更新，适配原地覆写 CHOLMOD 因子）：
      u = G_new^-1 h_k^T，H_ii^new = H_ii^old + (w_k / (1 + w_k h_k u)) * (h_i u)^2。
    """
    if prev_leverage is None or prev_H is None or prev_cholmod_factor is None:
        return None
    m = int(prev_leverage.size)
    pos = int(remove_pos)
    prev_w_arr = np.asarray(prev_weights, dtype=np.float64).ravel()
    if pos < 0 or pos >= m or int(prev_H.shape[0]) != m or prev_w_arr.size != m:
        return None
    w_k = float(prev_w_arr[pos])
    if not np.isfinite(w_k) or w_k <= 0.0:
        return None
    try:
        H_csr = prev_H if getattr(prev_H, "format", None) == "csr" else prev_H.tocsr()
        if not getattr(H_csr, "has_canonical_format", True):
            H_csr = H_csr.copy()
            H_csr.sum_duplicates()
        n = int(H_csr.shape[1])
        rhs = np.zeros(n, dtype=np.float64)
        rs = int(H_csr.indptr[pos])
        re = int(H_csr.indptr[pos + 1])
        cols_k = H_csr.indices[rs:re]
        vals_k = H_csr.data[rs:re]
        rhs[cols_k] = vals_k
        u = np.asarray(prev_cholmod_factor(rhs), dtype=np.float64).ravel()
        if u.size != n or not np.all(np.isfinite(u)):
            return None
        h_k_u = float(np.dot(vals_k, u[cols_k]))
        denom = (1.0 + w_k * h_k_u) if factor_is_post_removal else (1.0 - w_k * h_k_u)
        if not np.isfinite(denom) or denom <= 1e-9:
            return None
        alpha = w_k / denom
        Hu = np.asarray(H_csr @ u, dtype=np.float64).ravel()
        updated = prev_leverage + alpha * (Hu * Hu)
        if keep_shape:
            updated[pos] = 0.0
            return updated
        if pos == 0:
            return updated[1:].copy()
        if pos == m - 1:
            return updated[:-1].copy()
        return np.concatenate((updated[:pos], updated[pos + 1 :]))
    except Exception:
        return None


def exact_leverage_for_candidate_rows(
    H,
    candidate_rows: np.ndarray,
    cholmod_factor,
    *,
    chunk_size: Optional[int] = None,
) -> Optional[np.ndarray]:
    """使用当前 CHOLMOD 因子对候选量测行执行半边前代或回代，返回精确杠杆率。

    对于原生对称正定 CHOLMOD 因子 ``G = P^T L L^T P``，利用恒等式 ``h_j^T G^-1 h_j = ||L^-1 (P h_j)||_2^2``，
    仅执行半边下三角前代 ``solve_L``（免除后代 ``solve_Lt`` 与反置换 ``apply_Pt``）：
    - 极稀疏系统（平均每状态非零元 < 10）且候选数 >= 16 时走稀疏 CSC 右端消除树前代；
    - 常规超节点系统走列主序（Fortran order）L3 Cache 自适应分块稠密前代 + ``einsum``；
    - 对低秩 ``WoodburyRemovalSolver`` 或异常场景自动回退 ``cholmod_factor(rhs)``。
    """
    if H is None or cholmod_factor is None:
        return None
    if bool(getattr(cholmod_factor, "_closed", False)) or (not bool(getattr(cholmod_factor, "_factorized", True))):
        return None
    _chk_base_v = getattr(cholmod_factor, "_is_base_valid", None)
    if callable(_chk_base_v) and not _chk_base_v():
        return None
    rows = np.asarray(candidate_rows, dtype=np.intp).ravel()
    if rows.size == 0:
        return np.empty(0, dtype=np.float64)
    try:
        H_csr = H if getattr(H, "format", None) == "csr" else H.tocsr()
        H_sub = H_csr[rows]
        if not getattr(H_sub, "has_canonical_format", True):
            H_sub = H_sub.copy()
            H_sub.sum_duplicates()
        n = int(H_csr.shape[1])
        k = int(rows.size)
        profile = SEScaleProfile.for_problem(n, int(H_csr.shape[0]), int(H_csr.nnz))
        step = max(int(chunk_size) if chunk_size is not None else int(profile.exact_leverage_chunk_size), 1)
        indptr = H_sub.indptr
        indices = H_sub.indices
        data = H_sub.data
        lev = np.empty(k, dtype=np.float64)

        # 快速路径 1：低秩 WoodburyRemovalSolver 半边前代恒等式（实测提速 ~2.6x，免分配 (n, k) 大矩阵）：
        # h_j^T (G_0^-1 + U M^-1 U^T) h_j = ||L_0^-1 (P h_j)||_2^2 + (h_j^T U) M^-1 (h_j^T U)^T
        if getattr(cholmod_factor, "is_woodbury_solver", False):
            valid_wb_fn = getattr(cholmod_factor, "_is_base_valid", None)
            if callable(valid_wb_fn) and not valid_wb_fn():
                return None
            base_fac = getattr(cholmod_factor, "_factor", None)
            wb_U = getattr(cholmod_factor, "_U", None)
            if (
                base_fac is not None
                and wb_U is not None
                and (
                    (hasattr(base_fac, "solve_L") and hasattr(base_fac, "P"))
                    or getattr(base_fac, "is_mkl_pardiso_factor", False)
                )
            ):
                base_lev = exact_leverage_for_candidate_rows(H_csr, rows, base_fac, chunk_size=chunk_size)
                if base_lev is not None and base_lev.size == k:
                    if getattr(cholmod_factor, "_is_single", False):
                        v_wb = np.asarray(H_sub @ wb_U, dtype=np.float64).ravel()
                        lev_wb = base_lev + float(getattr(cholmod_factor, "_single_scale", 0.0)) * (v_wb * v_wb)
                    else:
                        m_chol_wb = getattr(cholmod_factor, "_m_chol", None)
                        if m_chol_wb is not None:
                            V_wb = np.asarray(H_sub @ wb_U, dtype=np.float64)
                            X_wb = CHO_SOLVE(m_chol_wb, V_wb.T, check_finite=False).T
                            lev_wb = base_lev + np.sum(V_wb * X_wb, axis=1)
                        else:
                            lev_wb = None
                    if lev_wb is not None and np.all(np.isfinite(lev_wb)):
                        return lev_wb

        # 快速路径 2A：多线程 MKL PARDISO 因子半边前代（phase=331 直接解 L y = P b，免手动置换）
        if getattr(cholmod_factor, "is_mkl_pardiso_factor", False):
            try:
                p_step = max(step, 64) if chunk_size is None else step
                rhs_buf_f = np.zeros((n, min(k, p_step)), dtype=np.float64, order="F")
                ok_p = True
                for start in range(0, k, p_step):
                    end = min(start + p_step, k)
                    b = end - start
                    rhs = rhs_buf_f if b == rhs_buf_f.shape[1] else rhs_buf_f[:, :b]
                    rhs.fill(0.0)
                    for col in range(b):
                        j = start + col
                        s = int(indptr[j])
                        e = int(indptr[j + 1])
                        if e > s:
                            rhs[indices[s:e], col] = data[s:e]
                    y = np.asarray(cholmod_factor.solve_L_unpermuted(rhs), dtype=np.float64)
                    if y.ndim == 1:
                        y = y[:, None]
                    if y.shape != (n, b) or not np.all(np.isfinite(y)):
                        ok_p = False
                        break
                    lev[start:end] = np.einsum("ij,ij->j", y, y)
                if ok_p and np.all(np.isfinite(lev)):
                    return lev
            except Exception:
                pass

        # 快速路径 2B：原生 CHOLMOD 因子半边前代 solve_L（省去一半三角代与反置换）
        if (
            not getattr(cholmod_factor, "is_woodbury_solver", False)
            and hasattr(cholmod_factor, "solve_L")
            and hasattr(cholmod_factor, "P")
        ):
            try:
                P = np.asarray(cholmod_factor.P(), dtype=np.intp)
                if P.size == n:
                    invP = np.empty(n, dtype=np.intp)
                    invP[P] = np.arange(n, dtype=np.intp)
                    if profile.exact_leverage_use_sparse_rhs and k >= 16:
                        Ht_coo = H_sub.T.tocoo()
                        B_perm = SP_CSC_MATRIX(
                            (Ht_coo.data, (invP[Ht_coo.row], Ht_coo.col)),
                            shape=(n, k),
                            dtype=np.float64,
                        )
                        Y_sp = cholmod_factor.solve_L(B_perm, use_LDLt_decomposition=False)
                        if is_sparse_matrix(Y_sp):
                            Y_csc = Y_sp if getattr(Y_sp, "format", None) == "csc" else Y_sp.tocsc()
                            if not getattr(Y_csc, "has_canonical_format", True):
                                Y_csc = Y_csc.copy()
                                Y_csc.sum_duplicates()
                            if Y_csc.shape == (n, k):
                                nnz_y = int(Y_csc.indptr[-1])
                                y_dat = np.asarray(Y_csc.data[:nnz_y], dtype=np.float64)
                                if np.all(np.isfinite(y_dat)):
                                    # 独立列分段 reduceat 归约，彻底消除全局浮点 cumsum 差分跨列相消与 Inf-Inf=NaN 穿透
                                    y_sq = y_dat * y_dat
                                    lev[:] = 0.0
                                    non_empty_y = np.diff(Y_csc.indptr) > 0
                                    if np.any(non_empty_y):
                                        lev[non_empty_y] = np.add.reduceat(y_sq, Y_csc.indptr[:-1][non_empty_y])
                                    if np.all(np.isfinite(lev)):
                                        return lev
                        else:
                            y_arr = np.asarray(Y_sp, dtype=np.float64)
                            if y_arr.ndim == 1:
                                y_arr = y_arr[:, None]
                            if y_arr.shape == (n, k) and np.all(np.isfinite(y_arr)):
                                lev[:] = np.einsum("ij,ij->j", y_arr, y_arr)
                                if np.all(np.isfinite(lev)):
                                    return lev
                    rhs_buf_f = np.zeros((n, min(k, step)), dtype=np.float64, order="F")
                    ok_l = True
                    for start in range(0, k, step):
                        end = min(start + step, k)
                        b = end - start
                        rhs = rhs_buf_f if b == rhs_buf_f.shape[1] else rhs_buf_f[:, :b]
                        rhs.fill(0.0)
                        for col in range(b):
                            j = start + col
                            s = int(indptr[j])
                            e = int(indptr[j + 1])
                            if e > s:
                                rhs[invP[indices[s:e]], col] = data[s:e]
                        y = np.asarray(cholmod_factor.solve_L(rhs, use_LDLt_decomposition=False), dtype=np.float64)
                        if y.ndim == 1:
                            y = y[:, None]
                        if y.shape != (n, b) or not np.all(np.isfinite(y)):
                            ok_l = False
                            break
                        lev[start:end] = np.einsum("ij,ij->j", y, y)
                    if ok_l and np.all(np.isfinite(lev)):
                        return lev
            except Exception:
                pass

        rhs_buf = np.zeros((n, min(k, step)), dtype=np.float64, order="F")
        for start in range(0, k, step):
            end = min(start + step, k)
            b = end - start
            rhs = rhs_buf if b == rhs_buf.shape[1] else rhs_buf[:, :b]
            rhs.fill(0.0)
            for col in range(b):
                j = start + col
                s = int(indptr[j])
                e = int(indptr[j + 1])
                if e > s:
                    rhs[indices[s:e], col] = data[s:e]
            sol = np.asarray(cholmod_factor(rhs), dtype=np.float64)
            if sol.ndim == 1:
                sol = sol[:, None]
            if sol.shape != (n, b) or not np.all(np.isfinite(sol)):
                return None
            for col in range(b):
                j = start + col
                s = int(indptr[j])
                e = int(indptr[j + 1])
                lev[j] = float(np.dot(data[s:e], sol[indices[s:e], col])) if e > s else 0.0
        return lev if np.all(np.isfinite(lev)) else None
    except Exception:
        return None


def exact_prediction_covariance_for_rows(
    H,
    candidate_rows: np.ndarray,
    cholmod_factor,
    *,
    state_scales: Optional[np.ndarray] = None,
    max_rows: int = 192,
) -> Optional[np.ndarray]:
    """基于稀疏半边因子 Y = L^-1 P H_sub^T 的内积恒等式计算候选子集精确预测协方差矩阵 C = H_sub G^-1 H_sub^T。

    对角元 C_aa 为精确杠杆率 H_{r_a, r_a}，非对角元 -C_ab (a != b) 为精确残差交叉协方差 Omega_{r_a, r_b}。
    支持 MKL PARDISO 半边前代、原生 CHOLMOD 半边前代、Woodbury 低秩修正算子及通用线性因子。
    """
    if H is None or cholmod_factor is None:
        return None
    if bool(getattr(cholmod_factor, "_closed", False)) or (not bool(getattr(cholmod_factor, "_factorized", True))):
        return None
    _chk_base_c = getattr(cholmod_factor, "_is_base_valid", None)
    if callable(_chk_base_c) and not _chk_base_c():
        return None
    rows = np.asarray(candidate_rows, dtype=np.intp).ravel()
    k = int(rows.size)
    if k == 0 or k > int(max_rows):
        return None
    try:
        H_csr = H if getattr(H, "format", None) == "csr" else H.tocsr()
        n = int(H_csr.shape[1])
        if n == 0:
            return np.zeros((k, k), dtype=np.float64)
        H_sub = H_csr[rows].copy()
        if not getattr(H_sub, "has_canonical_format", True):
            H_sub.sum_duplicates()
        if state_scales is not None and np.asarray(state_scales).size == n and H_sub.nnz > 0:
            s_vec = np.asarray(state_scales, dtype=np.float64).ravel()
            H_sub.data = H_sub.data * s_vec[H_sub.indices]

        # 路径 1：低秩 WoodburyRemovalSolver 恒等式 H (G_0^-1 + U M^-1 U^T) H^T = C_0 + V M^-1 V^T
        if getattr(cholmod_factor, "is_woodbury_solver", False):
            valid_wb_fn = getattr(cholmod_factor, "_is_base_valid", None)
            if callable(valid_wb_fn) and not valid_wb_fn():
                return None
            base_fac = getattr(cholmod_factor, "_factor", None)
            wb_U = getattr(cholmod_factor, "_U", None)
            if base_fac is not None and wb_U is not None:
                C_base = exact_prediction_covariance_for_rows(
                    H_sub,
                    np.arange(k, dtype=np.intp),
                    base_fac,
                    state_scales=None,
                    max_rows=max_rows,
                )
                if C_base is not None and C_base.shape == (k, k):
                    if getattr(cholmod_factor, "_is_single", False):
                        v_wb = np.asarray(H_sub @ wb_U, dtype=np.float64).ravel()
                        C_wb = C_base + float(getattr(cholmod_factor, "_single_scale", 0.0)) * np.outer(v_wb, v_wb)
                    else:
                        m_chol_wb = getattr(cholmod_factor, "_m_chol", None)
                        if m_chol_wb is None:
                            return None
                        V_wb = np.asarray(H_sub @ wb_U, dtype=np.float64)
                        X_wb = CHO_SOLVE(m_chol_wb, V_wb.T, check_finite=False).T
                        C_wb = C_base + (V_wb @ X_wb.T)
                    if np.all(np.isfinite(C_wb)):
                        return 0.5 * (C_wb + C_wb.T)

        indptr = H_sub.indptr
        indices = H_sub.indices
        data = H_sub.data

        # 路径 2A：多线程 MKL PARDISO 半边前代 Y = L^-1 P H_sub^T -> BLAS-3 Y^T Y（超大规模按列分块控制峰值内存）
        if getattr(cholmod_factor, "is_mkl_pardiso_factor", False):
            if n * k <= 64_000_000:
                if n * k <= 16_000_000:
                    rhs_f = np.zeros((n, k), dtype=np.float64, order="F")
                    for col in range(k):
                        s, e = int(indptr[col]), int(indptr[col + 1])
                        if e > s:
                            rhs_f[indices[s:e], col] = data[s:e]
                    Y = np.asarray(cholmod_factor.solve_L_unpermuted(rhs_f), dtype=np.float64)
                    if Y.ndim == 1:
                        Y = Y[:, None]
                    if Y.shape == (n, k) and np.all(np.isfinite(Y)):
                        C_mat = Y.T @ Y
                        C_sym = 0.5 * (C_mat + C_mat.T)
                        if np.all(np.isfinite(C_sym)):
                            return C_sym
                else:
                    # 预分配单份按列主序缓冲区，避免 y_chunks + np.hstack 产生双份峰值内存
                    Y_all = np.empty((n, k), dtype=np.float64, order="F")
                    blk = max(16, min(64, 16_000_000 // max(n, 1)))
                    ok_blk = True
                    for c0 in range(0, k, blk):
                        c1 = min(c0 + blk, k)
                        b_w = c1 - c0
                        rhs_b = np.zeros((n, b_w), dtype=np.float64, order="F")
                        for loc_c in range(b_w):
                            col = c0 + loc_c
                            s, e = int(indptr[col]), int(indptr[col + 1])
                            if e > s:
                                rhs_b[indices[s:e], loc_c] = data[s:e]
                        yb = np.asarray(cholmod_factor.solve_L_unpermuted(rhs_b), dtype=np.float64)
                        if yb.ndim == 1:
                            yb = yb[:, None]
                        if yb.shape != (n, b_w) or not np.all(np.isfinite(yb)):
                            ok_blk = False
                            break
                        Y_all[:, c0:c1] = yb
                    if ok_blk:
                        C_mat = Y_all.T @ Y_all
                        C_sym = 0.5 * (C_mat + C_mat.T)
                        if np.all(np.isfinite(C_sym)):
                            return C_sym

        # 路径 2B：原生 CHOLMOD 稀疏/稠密半边前代 solve_L
        if (
            not getattr(cholmod_factor, "is_woodbury_solver", False)
            and hasattr(cholmod_factor, "solve_L")
            and hasattr(cholmod_factor, "P")
        ):
            P = np.asarray(cholmod_factor.P(), dtype=np.intp)
            if P.size == n:
                invP = np.empty(n, dtype=np.intp)
                invP[P] = np.arange(n, dtype=np.intp)
                Ht_coo = H_sub.T.tocoo()
                B_perm = SP_CSC_MATRIX(
                    (Ht_coo.data, (invP[Ht_coo.row], Ht_coo.col)),
                    shape=(n, k),
                    dtype=np.float64,
                )
                Y_sp = cholmod_factor.solve_L(B_perm, use_LDLt_decomposition=False)
                if is_sparse_matrix(Y_sp):
                    Y_csc = Y_sp if getattr(Y_sp, "format", None) == "csc" else Y_sp.tocsc()
                    if Y_csc.shape == (n, k) and np.all(np.isfinite(Y_csc.data)):
                        C_sp = (Y_csc.T @ Y_csc).toarray()
                        C_sym = 0.5 * (C_sp + C_sp.T)
                        if np.all(np.isfinite(C_sym)):
                            return C_sym
                else:
                    Y_arr = np.asarray(Y_sp, dtype=np.float64)
                    if Y_arr.ndim == 1:
                        Y_arr = Y_arr[:, None]
                    if Y_arr.shape == (n, k) and np.all(np.isfinite(Y_arr)):
                        C_mat = Y_arr.T @ Y_arr
                        C_sym = 0.5 * (C_mat + C_mat.T)
                        if np.all(np.isfinite(C_sym)):
                            return C_sym

        # 路径 3：通用全回代 S = G^-1 H_sub^T -> C = H_sub S
        if callable(cholmod_factor) and n * k <= 32_000_000:
            rhs_full = np.zeros((n, k), dtype=np.float64, order="F")
            for col in range(k):
                s, e = int(indptr[col]), int(indptr[col + 1])
                if e > s:
                    rhs_full[indices[s:e], col] = data[s:e]
            sol = np.asarray(cholmod_factor(rhs_full), dtype=np.float64)
            if sol.ndim == 1:
                sol = sol[:, None]
            if sol.shape == (n, k) and np.all(np.isfinite(sol)):
                C_mat = np.asarray(H_sub @ sol, dtype=np.float64)
                C_sym = 0.5 * (C_mat + C_mat.T)
                if np.all(np.isfinite(C_sym)):
                    return C_sym
        return None
    except Exception:
        return None


def decorrelate_bad_data_candidates_one_step(
    H,
    residual: np.ndarray,
    weights: np.ndarray,
    candidate_rows: Sequence[int],
    candidate_norms: Sequence[float],
    cholmod_factor,
    threshold: float,
    *,
    is_pseudo: Optional[np.ndarray] = None,
    state_scales: Optional[np.ndarray] = None,
    row_thresholds: Optional[np.ndarray] = None,
    preserve_exact_unmasked: bool = False,
    max_decorrelate: int = 160,
    converged: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """基于一步秩-1 Downdate 条件后验残差恒等式消除连带淹没假阳性（Swamping FP）并仲裁强耦合竞争对。

    数学原理：
    对残差协方差矩阵 Omega = W^-1 - H G^-1 H^T，若仅测点 a 存在粗差，则剔除 a 后任意测点 b 的
    精确一步后验条件残差与条件方差为：
        r_{b | -a} = r_b - (Omega_{ba} / Omega_{aa}) * r_a,
        Omega_{bb | -a} = Omega_{bb} - Omega_{ba}^2 / Omega_{aa},
        r_{N, b | -a} = |r_{b | -a}| / sqrt(Omega_{bb | -a}).
    1. 见证簇竞争仲裁：当强耦合对 (a, b) 归一化残差接近且存在耦合见证候选簇 W 时，若剔除 b 对见证簇的
       条件残差平方和消减显著优于剔除 a 且使 a 回落，则将根源点 b 提升至 a 之前；
    2. 序贯去淹没豁免：若剔除已确认主峰 a 后，耦合邻居 b 的条件标准化残差回落至阈值内（或强峰下超 58%
       残差由单源线性传播解释），本轮豁免 b 防止连坐误杀（若 b 自身亦含粗差，下一轮重估后将独立检出）。
    """
    rows_in = np.asarray(candidate_rows, dtype=np.intp).ravel()
    norms_in = np.asarray(candidate_norms, dtype=np.float64).ravel()
    n_total = int(rows_in.size)
    if n_total <= 1 or cholmod_factor is None or H is None:
        return rows_in, norms_in

    eff_cap = int(max_decorrelate)
    m = min(n_total, max(2, eff_cap))
    head_rows = rows_in[:m]
    tail_rows = rows_in[m:]
    tail_norms = norms_in[m:]

    C_pred = exact_prediction_covariance_for_rows(
        H,
        head_rows,
        cholmod_factor,
        state_scales=state_scales,
        max_rows=eff_cap,
    )
    if C_pred is None or C_pred.shape != (m, m):
        return rows_in, norms_in

    res_vec = np.asarray(residual, dtype=np.float64).ravel()
    w_vec = np.asarray(weights, dtype=np.float64).ravel()
    r_sub = res_vec[head_rows]
    w_raw_sub = w_vec[head_rows]
    w_pos_sub = np.isfinite(w_raw_sub) & (w_raw_sub > 0.0)
    w_sub = np.where(w_pos_sub, np.maximum(w_raw_sub, float(np.finfo(np.float64).tiny)), 0.0)
    lev_diag = np.maximum(np.diag(C_pred), 0.0)
    redundancy = 1.0 - w_sub * lev_diag

    # 精确标准化残差重评并过滤临界行、非正权重行与伪超阈行
    prot_sub = (
        np.asarray(is_pseudo, dtype=bool).ravel()[head_rows]
        if (is_pseudo is not None and np.asarray(is_pseudo).size == res_vec.size)
        else np.zeros(m, dtype=bool)
    )
    exact_rn, crit_sub = compute_normalized_residuals_for_bad_data(
        r_sub,
        w_sub,
        lev_diag,
        is_pseudo=prot_sub,
        converged=converged,
    )
    if (not converged) and norms_in.size >= m:
        # 未收敛状态下仅允许去相关衰减与重排，禁止输出高于输入保守上界的虚高归一化残差
        in_cap = np.asarray(norms_in[:m], dtype=np.float64)
        exact_rn = np.where(np.isfinite(in_cap) & (in_cap > 0.0), np.minimum(exact_rn, in_cap), exact_rn)
    thr_base = float(threshold)
    if row_thresholds is not None and np.asarray(row_thresholds).size == res_vec.size:
        _rt_sub = np.asarray(row_thresholds, dtype=np.float64).ravel()[head_rows]
        thr_sub = np.where(np.isfinite(_rt_sub) & (_rt_sub > 0.0), _rt_sub, thr_base)
    else:
        thr_sub = np.full(m, thr_base, dtype=np.float64)

    valid_mask = w_pos_sub & (~crit_sub) & (~prot_sub) & (redundancy > DEFAULT_CRITICAL_REDUNDANCY_RATIO) & (exact_rn > thr_sub)
    unmasked_crit_sub = np.zeros(m, dtype=bool)
    if preserve_exact_unmasked and norms_in.size >= m:
        unmasked_crit = w_pos_sub & crit_sub & (~prot_sub) & (norms_in[:m] > thr_sub)
        if np.any(unmasked_crit):
            exact_rn = exact_rn.copy()
            exact_rn[unmasked_crit] = norms_in[:m][unmasked_crit]
            valid_mask = valid_mask | unmasked_crit
            unmasked_crit_sub = unmasked_crit
    valid_idx = np.flatnonzero(valid_mask)
    if valid_idx.size == 0:
        # 精确重算后前段无有效超阈行，不盲目放行未经精确杠杆核验的 tail_rows
        return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.float64)
    if valid_idx.size == 1:
        k0 = int(valid_idx[0])
        # 当头部多候选（m >= 4）经精确杠杆核验后仅剩 1 条时，说明前段几乎全部为伪超阈，不再盲目拼接未核验 tail_rows
        if tail_rows.size and m < 4:
            out_r = np.concatenate((head_rows[k0 : k0 + 1], tail_rows))
            out_n = np.concatenate((exact_rn[k0 : k0 + 1], tail_norms))
        else:
            out_r = head_rows[k0 : k0 + 1]
            out_n = exact_rn[k0 : k0 + 1]
        return out_r, out_n

    # 按无量纲相对阈值显著性重排有效候选子集（同阈值下等价于精确标准化残差降序，跨物理量纲下消除有名值大基数通道抢位）
    rel_sig_v = exact_rn[valid_idx] / np.maximum(thr_sub[valid_idx], 1.0e-12)
    ord_v = valid_idx[np.argsort(rel_sig_v)[::-1]]
    p = int(ord_v.size)
    sub_r = r_sub[ord_v].copy()
    sub_w = w_sub[ord_v].copy()
    sub_rn = exact_rn[ord_v].copy()
    sub_thr = thr_sub[ord_v].copy()
    sub_rows = head_rows[ord_v].copy()
    sub_unmasked = unmasked_crit_sub[ord_v].copy()

    C_p = C_pred[np.ix_(ord_v, ord_v)]
    gamma_reg = (
        float(DEFAULT_RESIDUAL_SHRINKAGE_GAMMA)
        if converged
        else max(float(DEFAULT_RESIDUAL_SHRINKAGE_GAMMA), float(UNCONVERGED_RESIDUAL_SHRINKAGE_GAMMA))
    )
    # 收缩正则化残差协方差矩阵 Omega_reg = R - (1 - gamma) * C_p = (1 - gamma) * (R - C_p) + gamma * R > 0，
    # 与 compute_normalized_residuals_for_bad_data 对角元逐项恒等，且恒严格对称正定保证 Schur 补数值良态
    Omega = -(1.0 - gamma_reg) * C_p
    Omega[np.diag_indices(p)] += 1.0 / sub_w
    om_diag = np.maximum(np.diag(Omega), gamma_reg / sub_w)
    inv_std = 1.0 / np.sqrt(om_diag)
    Rho = np.clip(Omega * (inv_std[:, None] * inv_std[None, :]), -1.0, 1.0)
    np.fill_diagonal(Rho, 1.0)

    # 阶段 1：局部强耦合竞争对见证簇能量仲裁（破解异构权重与局部低冗余导致的主次反转）
    arb_limit = min(p, 48)
    sub_rel_sig = sub_rn / np.maximum(sub_thr, 1.0e-12)
    for a in range(arb_limit - 1):
        # 按无量纲相对显著性 (|r_N|/tau_i) 筛选强相关对手 b，避免异构/欠标定通道被量纲压制而无法进入竞争池
        rel_slice = np.abs(Rho[a, a + 1 : arb_limit])
        sig_slice = sub_rel_sig[a + 1 : arb_limit]
        cand_b_off = np.flatnonzero(
            ((rel_slice >= 0.40) & (sig_slice >= 0.55 * sub_rel_sig[a]))
            | ((rel_slice >= 0.80) & (sig_slice >= 0.40 * sub_rel_sig[a]))
        )
        if cand_b_off.size == 0:
            continue
        b = int(a + 1 + cand_b_off[0])
        wit_mask = (np.maximum(np.abs(Rho[a]), np.abs(Rho[b])) >= 0.20)
        wit_mask[a] = False
        wit_mask[b] = False
        wit_idx = np.flatnonzero(wit_mask)

        # 计算删 a 后 b 与删 b 后 a 的一步条件标准化残差
        r_b_given_a = sub_r[b] - (Omega[b, a] / om_diag[a]) * sub_r[a]
        om_b_given_a = max(float(om_diag[b] - (Omega[b, a] ** 2) / om_diag[a]), 1.0e-12 * float(om_diag[b]))
        rn_b_given_a = abs(float(r_b_given_a)) / math.sqrt(om_b_given_a)

        r_a_given_b = sub_r[a] - (Omega[a, b] / om_diag[b]) * sub_r[b]
        om_a_given_b = max(float(om_diag[a] - (Omega[a, b] ** 2) / om_diag[b]), 1.0e-12 * float(om_diag[a]))
        rn_a_given_b = abs(float(r_a_given_b)) / math.sqrt(om_a_given_b)

        should_swap = False
        if wit_idx.size > 0:
            # 见证簇能量按各通道自适应门限 sub_thr 无量纲归一化，消除异构欠标定通道幅值支配，同时保留 4x 证伪上限
            wit_thr = np.maximum(sub_thr[wit_idx], 1.0e-12)
            wit_thr_sq = wit_thr * wit_thr
            wit_rel_sq = (sub_rn[wit_idx] / wit_thr) ** 2
            rw_a = sub_r[wit_idx] - (Omega[wit_idx, a] / om_diag[a]) * sub_r[a]
            omw_a = np.maximum(om_diag[wit_idx] - (Omega[wit_idx, a] ** 2) / om_diag[a], 1.0e-6 * om_diag[wit_idx])
            rnw_a_sq = np.minimum((rw_a * rw_a) / (omw_a * wit_thr_sq), 4.0 * wit_rel_sq)

            rw_b = sub_r[wit_idx] - (Omega[wit_idx, b] / om_diag[b]) * sub_r[b]
            omw_b = np.maximum(om_diag[wit_idx] - (Omega[wit_idx, b] ** 2) / om_diag[b], 1.0e-6 * om_diag[wit_idx])
            rnw_b_sq = np.minimum((rw_b * rw_b) / (omw_b * wit_thr_sq), 4.0 * wit_rel_sq)

            e_after_a = float(np.sum(rnw_a_sq))
            e_after_b = float(np.sum(rnw_b_sq))
            if (
                e_after_b < 0.65 * max(e_after_a, 1.0e-9)
                and rn_a_given_b <= max(float(sub_thr[a]) + 0.5, 0.48 * float(sub_rn[a]))
                and (rn_a_given_b / max(float(sub_thr[a]), 1.0e-12)) < (rn_b_given_a / max(float(sub_thr[b]), 1.0e-12))
            ):
                should_swap = True
        elif (
            abs(float(Rho[a, b])) >= 0.80
            and float(sub_w[a]) >= 0.95 * float(sub_w[b])
            and abs(float(sub_r[b])) >= 2.5 * max(abs(float(sub_r[a])), 1.0e-12)
            and rn_a_given_b <= max(float(sub_thr[a]) + 0.5, 0.42 * float(sub_rn[a]))
            and (rn_a_given_b / max(float(sub_thr[a]), 1.0e-12)) <= (rn_b_given_a / max(float(sub_thr[b]), 1.0e-12)) + 0.15
        ):
            # 无额外见证簇的同支路/极强相关异构或等权高杠杆对仲裁：
            # 当端 a 物理偏离极小而端 b 巨幅偏离且删去 b 可使 a 完整回落时，防杠杆粗差反杀精确端
            should_swap = True

        if should_swap:
            # 交换 a 与 b，使真正解释整片邻域异常的根源粗差排在首位
            for arr in (sub_r, sub_w, sub_rn, sub_thr, sub_rows, om_diag, sub_unmasked, sub_rel_sig):
                arr[a], arr[b] = arr[b], arr[a]
            Omega[[a, b], :] = Omega[[b, a], :]
            Omega[:, [a, b]] = Omega[:, [b, a]]
            Rho[[a, b], :] = Rho[[b, a], :]
            Rho[:, [a, b]] = Rho[:, [b, a]]

    # 阶段 2：序贯一步条件后验去相关豁免（消除单源粗差向耦合健康邻居传播引发的连带误删 Swamping）
    swamped = np.zeros(p, dtype=bool)
    for a in range(p):
        if swamped[a]:
            continue
        ra = float(sub_r[a])
        oma = float(om_diag[a])
        rna = float(sub_rn[a])
        b_start = a + 1
        if b_start >= p:
            break
        rem_idx = np.flatnonzero((~swamped[b_start:]) & (~sub_unmasked[b_start:]) & (np.abs(Rho[a, b_start:]) >= 0.22)) + b_start
        if rem_idx.size == 0:
            continue
        om_ba = Omega[rem_idx, a]
        r_cond = sub_r[rem_idx] - (om_ba / oma) * ra
        om_cond = np.maximum(om_diag[rem_idx] - (om_ba * om_ba) / oma, 1.0e-12 * om_diag[rem_idx])
        rn_cond = np.abs(r_cond) / np.sqrt(om_cond)

        rho_abs = np.abs(Rho[a, rem_idx])
        drop_below_thr = rn_cond <= sub_thr[rem_idx]
        dominant_explained = (
            (rho_abs >= 0.35)
            & (rna >= 6.0)
            & (rn_cond <= 0.42 * sub_rn[rem_idx])
            & (rn_cond <= 1.25 * sub_thr[rem_idx])
        )
        newly_swamped = rem_idx[drop_below_thr | dominant_explained]
        if newly_swamped.size > 0:
            swamped[newly_swamped] = True

    keep_p = ~swamped
    kept_rows = sub_rows[keep_p]
    kept_norms = sub_rn[keep_p]
    # 当头部候选已有显著比例（>= 1/4 且至少 4 条）被证实为单源传播淹没假阳性时，
    # 未经条件协方差去相关核验的长尾 tail_rows 本轮暂缓并入批选池（防大尺度对流树尾部绕过豁免连坐误删；
    # 下一轮重估消散传播污染后，任何真实独立粗差均会自动升入头部接受精确核验）。
    heavy_swamping = int(np.count_nonzero(swamped)) >= max(4, p // 4)
    if tail_rows.size > 0 and not heavy_swamping:
        kept_rows = np.concatenate((kept_rows, tail_rows))
        kept_norms = np.concatenate((kept_norms, tail_norms))
    return kept_rows, kept_norms


def _get_cached_csc_for_graph(H_csr):
    """复用同一稀疏 CSR 雅可比矩阵上的 CSC 视图，避免单轮坏数据筛查与批选重复转置。"""
    cached = getattr(H_csr, "_se_cached_csc_graph", None)
    if (
        cached is not None
        and cached.shape == H_csr.shape
        and cached.nnz == H_csr.nnz
    ):
        return cached
    H_csc = H_csr.tocsc()
    try:
        setattr(H_csr, "_se_cached_csc_graph", H_csc)
    except Exception:
        pass
    return H_csc


def select_independent_bad_data_batch(
    H,
    candidate_rows: Sequence[int],
    candidate_norms: Sequence[float],
    threshold: float,
    *,
    min_batch_norm: float = 5.0,
    max_batch: int = 32,
    min_hops: int = 3,
    allow_quantile_gate: bool = True,
    row_thresholds: Optional[np.ndarray] = None,
    group_ids: Optional[np.ndarray] = None,
    device_ids: Optional[np.ndarray] = None,
) -> List[int]:
    """基于雅可比稀疏二分图与无量纲显著度分层轮转选择拓扑隔离（>= min_hops 跳）的高置信度坏数据批次。

    核心机制：
    1. 采用无量纲超阈显著度比 ``q_k = norm_k / max(row_thr[r_k], threshold)`` 统一跨量纲尺度；
    2. 当提供物理通道分组 ``group_ids`` 时，各通道独立计算孤峰防连坐门限（杜绝蒸汽比焓/低阻功率大残差跨通道封杀标幺电压/压力/温度检出），
       并按通道间分层轮转配额（Stratified Round-Robin Fair Quota）公平交错选入拓扑独立测点；
    3. 返回入选批次在输入 ``candidate_rows`` 中的下标列表（始终非空）。
    """
    n_cand = len(candidate_rows)
    if n_cand <= 1 or max_batch <= 1 or H is None or not is_sparse_matrix(H):
        return [0] if n_cand >= 1 else []
    base_thr = max(float(threshold), 1.0e-12)
    min_ratio_gate = max(1.0, float(min_batch_norm) / base_thr)

    H_csr = H if getattr(H, "format", None) == "csr" else H.tocsr()
    if H_csr.data.size and bool(np.any(H_csr.data == 0.0)):
        H_csr = H_csr.copy()
        H_csr.eliminate_zeros()
    H_csc = _get_cached_csc_for_graph(H_csr)
    n_rows, n_cols = int(H_csr.shape[0]), int(H_csr.shape[1])

    cand_r_arr = np.asarray(candidate_rows, dtype=np.intp)
    cand_n_arr = np.asarray(candidate_norms, dtype=np.float64)
    has_explicit_row_thr = row_thresholds is not None and int(np.asarray(row_thresholds).size) == n_rows
    if has_explicit_row_thr:
        _rt_sel = np.asarray(row_thresholds, dtype=np.float64).ravel()
        r_thr_vec = np.where(np.isfinite(_rt_sel) & (_rt_sel > 0.0), _rt_sel, base_thr)
        valid_r = (cand_r_arr >= 0) & (cand_r_arr < n_rows)
        cand_thr_arr = np.where(valid_r, r_thr_vec[np.clip(cand_r_arr, 0, max(n_rows - 1, 0))], base_thr)
    else:
        cand_thr_arr = np.full(n_cand, base_thr, dtype=np.float64)
    cand_q_arr = cand_n_arr / np.maximum(cand_thr_arr, 1.0e-12)

    has_groups = group_ids is not None and int(np.asarray(group_ids).size) == n_rows
    has_underscaled_thr = bool(has_explicit_row_thr and np.any(cand_thr_arr < 0.90 * base_thr))
    eff_min_ratio = 2.0 if has_underscaled_thr else (1.0 if (has_groups and has_explicit_row_thr) else min_ratio_gate)
    lead_q = float(np.max(cand_q_arr)) if n_cand > 0 else 0.0
    if lead_q < eff_min_ratio and (has_underscaled_thr or float(candidate_norms[0]) < max(float(threshold), float(min_batch_norm))):
        return [0]

    if has_groups:
        g_full = np.asarray(group_ids, dtype=np.int64).ravel()
        cand_g_arr = np.where(
            (cand_r_arr >= 0) & (cand_r_arr < n_rows),
            g_full[np.clip(cand_r_arr, 0, max(n_rows - 1, 0))],
            0,
        )
        # 各物理通道内部独立计算孤峰防连坐比值门限，并构造分层轮转访问序列
        chan_lists: List[List[int]] = []
        chan_peaks: List[float] = []
        for g_code in np.unique(cand_g_arr).tolist():
            g_idx = np.flatnonzero(cand_g_arr == int(g_code))
            if g_idx.size == 0:
                continue
            q_sub = cand_q_arr[g_idx]
            ord_sub = g_idx[np.argsort(-q_sub, kind="mergesort")]
            q_sorted = cand_q_arr[ord_sub]
            peak_g = float(q_sorted[0])
            gate_g = eff_min_ratio
            if peak_g >= 6.0:
                if allow_quantile_gate and ord_sub.size >= 16 and (n_cand * 10 <= n_cols):
                    q80_g = float(np.percentile(q_sorted[: min(ord_sub.size, max(32, int(max_batch)))], 80.0))
                    gate_g = max(gate_g, min(0.20 * peak_g, max(2.2, 0.35 * q80_g)))
                else:
                    gate_g = max(gate_g, min(0.20 * peak_g, 3.2))
            filt_sub = [int(i_c) for i_c in ord_sub.tolist() if float(cand_q_arr[i_c]) >= gate_g]
            if filt_sub:
                chan_lists.append(filt_sub)
                chan_peaks.append(peak_g)
        if len(chan_lists) >= 2:
            # 按通道最高显著度排序后执行轮转交错，确保电压、压力、温度与功率/流量通道共享每轮批删带宽
            c_order = np.argsort(-np.asarray(chan_peaks, dtype=np.float64), kind="mergesort").tolist()
            chan_lists = [chan_lists[i] for i in c_order]
            visit_order: List[int] = []
            max_len = max(len(lst) for lst in chan_lists)
            for pos_k in range(max_len):
                for lst in chan_lists:
                    if pos_k < len(lst):
                        visit_order.append(lst[pos_k])
            per_cand_pass = np.zeros(n_cand, dtype=bool)
            per_cand_pass[visit_order] = True
        elif len(chan_lists) == 1:
            visit_order = chan_lists[0]
            per_cand_pass = np.zeros(n_cand, dtype=bool)
            per_cand_pass[visit_order] = True
        else:
            visit_order = [0]
            per_cand_pass = np.zeros(n_cand, dtype=bool)
            per_cand_pass[0] = True
    else:
        ratio_gate = min_ratio_gate
        if lead_q >= max(6.0, 25.0 / base_thr):
            if allow_quantile_gate and n_cand >= 32 and (n_cand * 10 <= n_cols):
                top_q = cand_q_arr[: min(n_cand, max(64, 2 * int(max_batch)))]
                q80_r = float(np.percentile(top_q, 80.0))
                cap_r = max(2.2, min(3.0, 0.35 * q80_r))
                ratio_gate = max(ratio_gate, min(0.20 * lead_q, cap_r))
            else:
                ratio_gate = max(ratio_gate, 0.20 * lead_q)
        visit_order = list(range(n_cand))
        per_cand_pass = cand_q_arr >= ratio_gate
        per_cand_pass[0] = True

    csr_indptr = H_csr.indptr
    csr_indices = H_csr.indices
    csc_indptr = H_csc.indptr
    csc_indices = H_csc.indices

    block_hops = max(0, int(min_hops) - 1)
    # 星型枢纽拓扑（Hub-Star）防全网广播阈值：由图列度中位数（抗枢纽尾部污染）无量纲自适应推导（钳位 [32, 128]），
    # 消除按 n_cols >= 4000 的断崖跳变，既保护辐射/稀疏骨干网区域汇集母线（p50 ≈ 2~4 → 阈值 32），又适配局部稠密拓扑。
    row_deg = csr_indptr[1:] - csr_indptr[:-1]
    col_deg = csc_indptr[1:] - csc_indptr[:-1]
    if col_deg.size > 0:
        p50_col_deg = float(np.median(col_deg))
        _HUB_DEG_CAP = int(np.clip(round(8.0 * max(p50_col_deg, 4.0)), 32, 128))
    else:
        _HUB_DEG_CAP = 32
    has_super_hub = bool(
        (n_rows > 0 and int(row_deg.max()) > _HUB_DEG_CAP)
        or (n_cols > 0 and int(col_deg.max()) > _HUB_DEG_CAP)
    )

    def _gather_adj(indptr_arr: np.ndarray, indices_arr: np.ndarray, idx_arr: np.ndarray) -> np.ndarray:
        if idx_arr.size == 0:
            return np.empty(0, dtype=indices_arr.dtype)
        starts = indptr_arr[idx_arr]
        ends = indptr_arr[idx_arr + 1]
        if idx_arr.size == 1:
            return indices_arr[int(starts[0]) : int(ends[0])]
        chunks = [indices_arr[s:e] for s, e in zip(starts.tolist(), ends.tolist()) if e > s]
        if not chunks:
            return np.empty(0, dtype=indices_arr.dtype)
        return chunks[0] if len(chunks) == 1 else np.concatenate(chunks)

    has_device_ids = device_ids is not None and int(np.asarray(device_ids).size) == n_rows
    dev_id_arr = np.asarray(device_ids, dtype=np.int64).ravel() if has_device_ids else None

    def _select_with_block_hops(cur_block_hops: int) -> List[int]:
        blocked_cols = np.zeros(n_cols, dtype=bool)
        blocked_super_rows = np.zeros(n_rows, dtype=bool) if has_super_hub else None
        blocked_devices: Set[int] = set()
        sel_out: List[int] = []

        def _block_n_hop(row_idx: int) -> None:
            rs_i = int(csr_indptr[row_idx])
            re_i = int(csr_indptr[row_idx + 1])
            if re_i <= rs_i:
                return
            frontier = csr_indices[rs_i:re_i]
            blocked_cols[frontier] = True
            for hop in range(cur_block_hops):
                exp_cols = frontier[col_deg[frontier] <= _HUB_DEG_CAP] if has_super_hub else frontier
                if exp_cols.size == 0:
                    return
                r_adj = _gather_adj(csc_indptr, csc_indices, exp_cols)
                if r_adj.size == 0:
                    return
                if r_adj.size > 1:
                    r_adj = np.unique(r_adj)
                if has_super_hub and blocked_super_rows is not None:
                    super_mask = row_deg[r_adj] > _HUB_DEG_CAP
                    if np.any(super_mask):
                        blocked_super_rows[r_adj[super_mask]] = True
                        r_adj = r_adj[~super_mask]
                        if r_adj.size == 0:
                            return
                c_all = _gather_adj(csr_indptr, csr_indices, r_adj)
                if c_all.size == 0:
                    return
                if hop + 1 < cur_block_hops:
                    c_new = c_all[~blocked_cols[c_all]]
                    if c_new.size == 0:
                        return
                    if c_new.size > 1:
                        c_new = np.unique(c_new)
                    blocked_cols[c_new] = True
                    frontier = c_new
                else:
                    blocked_cols[c_all] = True

        for idx in visit_order:
            if len(sel_out) >= int(max_batch):
                break
            if sel_out and not bool(per_cand_pass[idx]):
                continue
            r_pos = int(candidate_rows[idx])
            if r_pos < 0 or r_pos >= n_rows:
                if not sel_out:
                    sel_out.append(idx)
                continue
            if blocked_super_rows is not None and blocked_super_rows[r_pos]:
                continue
            dev_id_cur = int(dev_id_arr[r_pos]) if dev_id_arr is not None else -1
            if sel_out and dev_id_cur >= 0 and dev_id_cur in blocked_devices:
                continue
            rs = int(csr_indptr[r_pos])
            re = int(csr_indptr[r_pos + 1])
            row_cols = csr_indices[rs:re]
            if sel_out and row_cols.size and np.any(blocked_cols[row_cols]):
                continue
            sel_out.append(idx)
            if dev_id_cur >= 0:
                blocked_devices.add(dev_id_cur)
            _block_n_hop(r_pos)
        return sel_out

    selected = _select_with_block_hops(block_hops)
    # 局部拥挤簇自适应 1-Hop 松弛：仅在中大型网络（n_cols >= 300）且高置信候选密集聚集导致 >=2-Hop 仅选出极少微批时，
    # 放宽为 1-Hop 列互斥独立集；小型微电网（n_cols < 300）严格保持原跳数与同设备互斥，避免零阻抗开关残差涂抹连带误剔
    if (
        n_cols >= 300
        and block_hops >= 1
        and int(max_batch) >= 8
        and int(np.count_nonzero(per_cand_pass)) >= 12
        and len(selected) <= min(3, int(max_batch) // 4)
    ):
        sel_1hop = _select_with_block_hops(0)
        if len(sel_1hop) > len(selected):
            selected = sel_1hop

    return selected if selected else [0]


def _woodbury_get_cached_u_columns(
    H_csr,
    pos_arr: np.ndarray,
    base_factor,
    u_col_cache: Optional[Dict],
    *,
    extra_rhs: Optional[np.ndarray] = None,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """按锚点 (factor, H) 身份增量缓存并拼接 U = G_base^-1 H_K^T；可选顺带求解首列 extra_rhs。"""
    n = int(H_csr.shape[1])
    b = int(pos_arr.size)
    pos_list = [int(p) for p in pos_arr.tolist()]
    # 仅当因子提供单调数值版本号时允许跨调用复用 u_col_cache，防止 CHOLMOD 原地 cholesky_inplace 产生假命中
    fac_ver = getattr(base_factor, "_numeric_version", getattr(base_factor, "_factor_version", None))
    cache_tag = (obj_id_key(base_factor), obj_id_key(H_csr), fac_ver, int(H_csr.nnz))
    use_cache = isinstance(u_col_cache, dict) and (fac_ver is not None)
    if use_cache:
        if u_col_cache.get("_tag") != cache_tag:
            u_col_cache.clear()
            u_col_cache["_tag"] = cache_tag
        miss_local = [j for j, rp in enumerate(pos_list) if rp not in u_col_cache]
    else:
        miss_local = list(range(b))

    n_miss = len(miss_local)
    has_extra = extra_rhs is not None
    u0 = None
    if has_extra or n_miss > 0:
        n_cols = (1 if has_extra else 0) + n_miss
        mat = np.zeros((n, n_cols), dtype=np.float64)
        col_off = 0
        if has_extra:
            mat[:, 0] = extra_rhs
            col_off = 1
        if n_miss > 0:
            miss_rows = np.asarray([pos_list[j] for j in miss_local], dtype=np.intp)
            H_miss = H_csr[miss_rows]
            if not getattr(H_miss, "has_canonical_format", True):
                H_miss = H_miss.copy()
                H_miss.sum_duplicates()
            m_indptr = H_miss.indptr
            m_indices = H_miss.indices
            m_data = H_miss.data
            for k_i in range(n_miss):
                s = int(m_indptr[k_i])
                e = int(m_indptr[k_i + 1])
                if e > s:
                    mat[m_indices[s:e], col_off + k_i] = m_data[s:e]
        sol = np.asarray(base_factor(mat[:, 0] if n_cols == 1 else mat), dtype=np.float64)
        if sol.ndim == 1:
            sol = sol[:, None]
        if sol.shape != (n, n_cols) or not np.all(np.isfinite(sol)):
            return None, None
        if has_extra:
            u0 = sol[:, 0].copy()
        if use_cache:
            for k_i, j_loc in enumerate(miss_local):
                u_col_cache[pos_list[j_loc]] = sol[:, col_off + k_i].copy()
            U = np.empty((n, b), dtype=np.float64)
            for j, rp in enumerate(pos_list):
                U[:, j] = u_col_cache[rp]
        else:
            U = sol[:, col_off:]
    else:
        U = np.empty((n, b), dtype=np.float64)
        for j, rp in enumerate(pos_list):
            U[:, j] = u_col_cache[rp]
    return u0, U


def update_leverage_after_batch_removal(
    prev_leverage: Optional[np.ndarray],
    prev_H,
    prev_weights: np.ndarray,
    remove_positions: Sequence[int],
    prev_cholmod_factor,
    *,
    keep_shape: bool = False,
    factor_is_post_removal: bool = False,
    u_col_cache: Optional[Dict] = None,
) -> Optional[np.ndarray]:
    """利用 Block Woodbury 秩 k 矩阵求逆引理批量传播剔除多条量测后的全量杠杆率。

    - ``factor_is_post_removal=False``：U = G_old^-1 H_K^T，M = diag(w_K^-1) - H_K U；
    - ``factor_is_post_removal=True``（正定逆向更新）：U = G_new^-1 H_K^T，M = diag(w_K^-1) + H_K U，
      严格正定且适配原地覆写 CHOLMOD 因子。
    """
    pos_arr = np.asarray(remove_positions, dtype=np.intp).ravel()
    if pos_arr.size == 0:
        return None if prev_leverage is None else prev_leverage.copy()
    if pos_arr.size == 1 and (u_col_cache is None or factor_is_post_removal):
        return update_leverage_after_row_removal(
            prev_leverage,
            prev_H,
            prev_weights,
            int(pos_arr[0]),
            prev_cholmod_factor,
            keep_shape=keep_shape,
            factor_is_post_removal=factor_is_post_removal,
        )
    if prev_leverage is None or prev_H is None or prev_cholmod_factor is None:
        return None
    m = int(prev_leverage.size)
    prev_w_arr = np.asarray(prev_weights, dtype=np.float64).ravel()
    if int(prev_H.shape[0]) != m or prev_w_arr.size != m or np.any(pos_arr < 0) or np.any(pos_arr >= m):
        return None
    if pos_arr.size > 1 and np.unique(pos_arr).size != pos_arr.size:
        return None
    w_k = prev_w_arr[pos_arr]
    if not np.all(np.isfinite(w_k)) or np.any(w_k <= 0.0):
        return None
    try:
        H_csr = prev_H if getattr(prev_H, "format", None) == "csr" else prev_H.tocsr()
        if not getattr(H_csr, "has_canonical_format", True):
            H_csr = H_csr.copy()
            H_csr.sum_duplicates()
        H_k = H_csr[pos_arr]
        eff_cache = u_col_cache if (not factor_is_post_removal) else None
        _, U = _woodbury_get_cached_u_columns(H_csr, pos_arr, prev_cholmod_factor, eff_cache)
        if U is None:
            return None
        H_k_U = np.asarray(H_k @ U, dtype=np.float64)
        M = (np.diag(1.0 / w_k) + H_k_U) if factor_is_post_removal else (np.diag(1.0 / w_k) - H_k_U)
        M = 0.5 * (M + M.T)
        # 检查对称正定性与 Cholesky 对角元下界条件数（防止批次中隐含临界量测或临界量测对）
        diag_lb = 1e-9 / np.maximum(w_k, 1e-12)
        if np.any(np.diag(M) <= diag_lb):
            return None
        m_chol = CHO_FACTOR(M, lower=True, check_finite=False)
        chol_diag = np.diag(m_chol[0])
        if not np.all(np.isfinite(chol_diag)) or np.any(chol_diag * chol_diag <= diag_lb):
            return None
        V = np.asarray(H_csr @ U, dtype=np.float64)
        X = CHO_SOLVE(m_chol, V.T, check_finite=False).T
        delta = np.sum(V * X, axis=1)
        if not np.all(np.isfinite(delta)):
            return None
        updated = prev_leverage + delta
        if keep_shape:
            updated[pos_arr] = 0.0
            return updated
        keep = np.ones(m, dtype=bool)
        keep[pos_arr] = False
        return updated[keep].copy()
    except Exception:
        return None


class WoodburyRemovalSolver:
    """缓存删行 Exact Block Woodbury 辅助因子，支持同一删行批次的单/多右端低成本线性回代。"""

    is_woodbury_solver: bool = True

    def __init__(
        self,
        prev_cholmod_factor,
        H_k,
        U: np.ndarray,
        *,
        m_chol=None,
        single_cols: Optional[np.ndarray] = None,
        single_vals: Optional[np.ndarray] = None,
        single_scale: float = 0.0,
    ):
        self._factor = prev_cholmod_factor
        self._base_version = getattr(prev_cholmod_factor, "_numeric_version", None)
        self._H_k = H_k
        self._U = U
        self._m_chol = m_chol
        self._single_cols = single_cols
        self._single_vals = single_vals
        self._single_scale = float(single_scale)
        self._is_single = m_chol is None

    def _is_base_valid(self) -> bool:
        """校验底层基因子未关闭、已分解且自构造以来未发生原位数值重分解。"""
        fac = self._factor
        if fac is None:
            return False
        if bool(getattr(fac, "_closed", False)) or not bool(getattr(fac, "_factorized", True)):
            return False
        if self._base_version is not None and getattr(fac, "_numeric_version", None) != self._base_version:
            return False
        return True

    @property
    def _closed(self) -> bool:
        return not self._is_base_valid()

    @property
    def _factorized(self) -> bool:
        return self._is_base_valid()

    @property
    def _numeric_version(self):
        return getattr(self._factor, "_numeric_version", self._base_version)

    def solve(self, rhs: np.ndarray) -> Optional[np.ndarray]:
        """利用缓存的 G_old 因子与秩 k 修正，支持 1D 向量或 2D 多右端矩阵回代计算 G_new^-1 rhs。"""
        if not self._is_base_valid():
            return None
        try:
            rhs_arr = np.asarray(rhs, dtype=np.float64)
            is_1d = rhs_arr.ndim == 1
            if is_1d:
                u0 = np.asarray(self._factor(rhs_arr), dtype=np.float64).ravel()
                if not np.all(np.isfinite(u0)):
                    return None
                if self._is_single:
                    h_k_u0 = (
                        float(np.dot(self._single_vals, u0[self._single_cols]))
                        if self._single_cols is not None and self._single_cols.size > 0
                        else 0.0
                    )
                    dx = u0 + (self._single_scale * h_k_u0) * self._U
                else:
                    H_k_u0 = np.asarray(self._H_k @ u0, dtype=np.float64)
                    y = CHO_SOLVE(self._m_chol, H_k_u0, check_finite=False)
                    dx = u0 + self._U @ y
            else:
                u0 = np.asarray(self._factor(rhs_arr), dtype=np.float64)
                if u0.ndim == 1:
                    u0 = u0[:, None]
                if not np.all(np.isfinite(u0)):
                    return None
                if self._is_single:
                    if self._single_cols is not None and self._single_cols.size > 0:
                        h_k_u0 = self._single_vals @ u0[self._single_cols, :]
                        dx = u0 + np.outer(self._U, self._single_scale * h_k_u0)
                    else:
                        dx = u0
                else:
                    H_k_u0 = np.asarray(self._H_k @ u0, dtype=np.float64)
                    y = CHO_SOLVE(self._m_chol, H_k_u0, check_finite=False)
                    dx = u0 + self._U @ y
            if not np.all(np.isfinite(dx)):
                return None
            return dx
        except Exception:
            return None

    def __call__(self, rhs: np.ndarray) -> np.ndarray:
        """兼容 CHOLMOD 因子调用协议，可直接用于杠杆率传播与候选行精确回代。"""
        out = self.solve(rhs)
        if out is None:
            raise ValueError("WoodburyRemovalSolver failed to solve linear system")
        return out


def solve_woodbury_after_row_removal(
    prev_H,
    prev_weights: np.ndarray,
    remove_positions: Sequence[int],
    rhs: np.ndarray,
    prev_cholmod_factor,
    *,
    max_batch: int = 32,
    return_solver: bool = False,
    u_col_cache: Optional[Dict] = None,
):
    """基于上一轮 G_old 缓存 CHOLMOD 因子，用 Exact Block Woodbury 精确求解删行后的正规方程。

    给定 G_new = G_old - H_K^T W_K H_K（1 <= |K| <= max_batch），利用同锚点增量列缓存 ``u_col_cache``
    仅对新增移除行回代解出 U = G_old^-1 H_K^T，再通过小矩阵 M = W_K^-1 - H_K U 精确算出：
      dx = u0 + U M^-1 (H_K u0) = G_new^-1 rhs
    若 M 非正定或接近奇异（说明被删量测含临界量测导致失观），返回 None 交由标准数值分解处理。
    当 ``return_solver=True`` 时返回 ``(dx, WoodburyRemovalSolver)`` 以供同轮后续微步复用。
    """
    none_ret = (None, None) if return_solver else None
    if prev_H is None or prev_cholmod_factor is None or not is_sparse_matrix(prev_H):
        return none_ret
    pos_arr = np.asarray(remove_positions, dtype=np.intp).ravel()
    b = int(pos_arr.size)
    if b == 0 or b > int(max_batch):
        return none_ret
    m, n = int(prev_H.shape[0]), int(prev_H.shape[1])
    rhs_arr = np.asarray(rhs, dtype=np.float64).ravel()
    prev_w_arr = np.asarray(prev_weights, dtype=np.float64).ravel()
    if rhs_arr.size != n or prev_w_arr.size != m or np.any(pos_arr < 0) or np.any(pos_arr >= m):
        return none_ret
    w_k = prev_w_arr[pos_arr]
    if not np.all(np.isfinite(w_k)) or np.any(w_k <= 0.0):
        return none_ret
    try:
        H_csr = prev_H if getattr(prev_H, "format", None) == "csr" else prev_H.tocsr()
        if not getattr(H_csr, "has_canonical_format", True):
            H_csr = H_csr.copy()
            H_csr.sum_duplicates()
        H_k = H_csr[pos_arr]
        k_indptr = H_k.indptr
        k_indices = H_k.indices
        k_data = H_k.data
        u0, U = _woodbury_get_cached_u_columns(
            H_csr, pos_arr, prev_cholmod_factor, u_col_cache, extra_rhs=rhs_arr
        )
        if u0 is None or U is None:
            return none_ret
        solver_obj = None
        if b == 1:
            u1 = U[:, 0]
            s0 = int(k_indptr[0])
            e0 = int(k_indptr[1])
            cols = k_indices[s0:e0]
            vals = k_data[s0:e0]
            h_k_u = float(np.dot(vals, u1[cols])) if e0 > s0 else 0.0
            denom = 1.0 - float(w_k[0]) * h_k_u
            if not np.isfinite(denom) or denom <= 1e-7:
                return none_ret
            h_k_u0 = float(np.dot(vals, u0[cols])) if e0 > s0 else 0.0
            scale = float(w_k[0]) / denom
            dx = u0 + (scale * h_k_u0) * u1
            if return_solver:
                solver_obj = WoodburyRemovalSolver(
                    prev_cholmod_factor,
                    H_k,
                    u1,
                    single_cols=cols.copy(),
                    single_vals=vals.copy(),
                    single_scale=scale,
                )
        else:
            if np.unique(pos_arr).size != b:
                return none_ret
            H_k_U = np.asarray(H_k @ U, dtype=np.float64)
            M = np.diag(1.0 / w_k) - H_k_U
            M = 0.5 * (M + M.T)
            diag_lb = 1e-7 / np.maximum(w_k, 1e-12)
            if np.any(np.diag(M) <= diag_lb):
                return none_ret
            m_chol = CHO_FACTOR(M, lower=True, check_finite=False)
            chol_diag = np.diag(m_chol[0])
            if not np.all(np.isfinite(chol_diag)) or np.any(chol_diag * chol_diag <= diag_lb):
                return none_ret
            H_k_u0 = np.asarray(H_k @ u0, dtype=np.float64)
            y = CHO_SOLVE(m_chol, H_k_u0, check_finite=False)
            dx = u0 + U @ y
            if return_solver:
                solver_obj = WoodburyRemovalSolver(
                    prev_cholmod_factor,
                    H_k,
                    U,
                    m_chol=m_chol,
                )
        if not np.all(np.isfinite(dx)):
            return none_ret
        return (dx, solver_obj) if return_solver else dx
    except Exception:
        return none_ret


def _strict_upper_bound_bad_data_cert(
    cur_residual: np.ndarray,
    cur_H,
    cur_weights: np.ndarray,
    cur_is_pseudo: Optional[np.ndarray],
    cur_cholmod_factor,
    threshold: float,
    *,
    active_mask: Optional[np.ndarray] = None,
    row_thresholds: Optional[np.ndarray] = None,
    max_exact_rows: int = 256,
    converged: bool = True,
) -> Tuple[str, Optional[np.ndarray], Optional[np.ndarray]]:
    """基于严格残差方差下限的零误差稀疏坏数据认证。

    对于任意量测 i，与 ``compute_normalized_residuals_for_bad_data`` 严格一致：
    - 临界/准临界量测（``(R_ii - H_ii) / R_ii <= DEFAULT_CRITICAL_REDUNDANCY_RATIO``）与硬物理保护行均归零；
    - 非临界量测必满足残差方差 ``Omega_ii > max(DEFAULT_CRITICAL_REDUNDANCY_RATIO * R_ii, 1e-12)``，
      故 ``r_Ni < |r_i| / sqrt(max(DEFAULT_CRITICAL_REDUNDANCY_RATIO * R_ii, 1e-12))``。
    因此仅需对可能超阈值的稀疏集合 ``S`` 做 CHOLMOD 精确回代：
    - ``|S| == 0``：0 ms 严格认证全网无坏数据（``"fast_clean"``）；
    - ``0 < |S| <= max_exact_rows``：对 ``S`` 精确求杠杆率与归一化残差，若全不超阈则 100% 严格认证无坏数据
      （``"verified_clean"``），否则精确返回全部超阈值坏数据（``"candidates"``）。
    """
    res = np.asarray(cur_residual, dtype=np.float64)
    w_arr = np.asarray(cur_weights, dtype=np.float64)
    thr = float(threshold)
    if res.size == 0 or thr <= 0.0 or w_arr.size != res.size:
        return "skip", None, None
    if row_thresholds is not None and np.asarray(row_thresholds).size == res.size:
        _rt_cert = np.asarray(row_thresholds, dtype=np.float64).ravel()
        eff_row_thr = np.where(np.isfinite(_rt_cert) & (_rt_cert > 0.0), _rt_cert, thr)
    else:
        eff_row_thr = None
    active_w = w_arr > 0.0
    if active_mask is not None:
        active_w &= np.asarray(active_mask, dtype=bool)
    if cur_is_pseudo is not None:
        pseudo_arr = np.asarray(cur_is_pseudo, dtype=bool)
        if pseudo_arr.size == res.size:
            active_w &= ~pseudo_arr
    if not np.any(active_w):
        return "fast_clean", np.empty(0, dtype=np.intp), np.zeros(res.size, dtype=np.float64)
    if np.any(~np.isfinite(res[active_w])) or np.any(~np.isfinite(w_arr[active_w])):
        return "skip", None, None
    abs_r = np.abs(res)
    eff_gamma_ub = (
        float(DEFAULT_RESIDUAL_SHRINKAGE_GAMMA)
        if converged
        else max(float(DEFAULT_RESIDUAL_SHRINKAGE_GAMMA), float(UNCONVERGED_RESIDUAL_SHRINKAGE_GAMMA))
    )
    ub_floor_ratio = max(eff_gamma_ub, float(DEFAULT_CRITICAL_REDUNDANCY_RATIO), 1.0e-12)
    safe_abs_r = np.where(active_w, abs_r, 0.0)
    safe_w_ub = np.where(active_w & np.isfinite(w_arr) & (w_arr > 0.0), w_arr, 0.0)
    ub = (safe_abs_r * np.sqrt(safe_w_ub)) / math.sqrt(ub_floor_ratio)
    possible_rows = np.flatnonzero(active_w & (ub > (eff_row_thr if eff_row_thr is not None else thr)))
    if possible_rows.size == 0:
        # 若存在弱伪量测残差显著（可能与盲区高权粗差配对），禁止 fast_clean 短路以放行下游配对粗差解封
        if cur_is_pseudo is not None:
            pseudo_chk = np.asarray(cur_is_pseudo, dtype=bool)
            if pseudo_chk.size == res.size:
                weak_p_mask = pseudo_chk & (w_arr > 0.0) & (w_arr <= 1.0) & np.isfinite(abs_r)
                if np.any(weak_p_mask) and float(np.max(abs_r[weak_p_mask])) > 0.05:
                    return "skip", None, None
        ub_out = np.where(active_w, ub, 0.0)
        return "fast_clean", np.empty(0, dtype=np.intp), ub_out
    if (
        possible_rows.size > int(max_exact_rows)
        or cur_H is None
        or cur_cholmod_factor is None
        or not is_sparse_matrix(cur_H)
        or int(cur_H.shape[0]) != int(res.size)
    ):
        return "skip", None, None
    exact_lev = exact_leverage_for_candidate_rows(cur_H, possible_rows, cur_cholmod_factor)
    if exact_lev is None or exact_lev.size != possible_rows.size:
        return "skip", None, None
    cand_pseudo = None if cur_is_pseudo is None else np.asarray(cur_is_pseudo, dtype=bool)[possible_rows]
    exact_norm, _ = compute_normalized_residuals_for_bad_data(
        res[possible_rows],
        w_arr[possible_rows],
        exact_lev,
        is_pseudo=cand_pseudo,
        converged=converged,
    )
    hit_gate = eff_row_thr[possible_rows] if eff_row_thr is not None else thr
    hit_local = np.flatnonzero(exact_norm > hit_gate)
    if hit_local.size == 0:
        if getattr(cur_cholmod_factor, "is_woodbury_solver", False):
            return "skip", None, None
        ub_out = np.where(active_w, ub, 0.0)
        ub_out[possible_rows] = exact_norm
        return "verified_clean", np.empty(0, dtype=np.intp), ub_out
    hit_rows = possible_rows[hit_local]
    hit_norms = exact_norm[hit_local]
    if eff_row_thr is not None:
        hit_sig = hit_norms / np.maximum(eff_row_thr[hit_rows], 1.0e-12)
        order = np.argsort(hit_sig)[::-1]
    else:
        order = np.argsort(hit_norms)[::-1]
    ord_rows = hit_rows[order]
    ord_norms = hit_norms[order]
    if ord_rows.size >= 2 and cur_cholmod_factor is not None:
        ord_rows, ord_norms = decorrelate_bad_data_candidates_one_step(
            cur_H,
            res,
            w_arr,
            ord_rows,
            ord_norms,
            cur_cholmod_factor,
            thr,
            is_pseudo=cur_is_pseudo,
            row_thresholds=eff_row_thr,
            converged=converged,
        )
        if ord_rows.size == 0:
            return "skip", None, None
    return "candidates", ord_rows, ord_norms


def screen_bad_data_after_removal(
    prev_leverage: Optional[np.ndarray],
    prev_H,
    prev_weights: np.ndarray,
    remove_pos,
    prev_cholmod_factor,
    cur_residual: np.ndarray,
    cur_H,
    cur_weights: np.ndarray,
    cur_is_pseudo: Optional[np.ndarray],
    cur_cholmod_factor,
    threshold: float,
    *,
    state_delta_inf: float = 0.0,
    state_delta_vec: Optional[np.ndarray] = None,
    max_state_delta: float = 0.25,
    max_candidates: int = 256,
    top_extra: int = 24,
    active_mask: Optional[np.ndarray] = None,
    row_thresholds: Optional[np.ndarray] = None,
    keep_shape: bool = False,
    allow_fast_final_verify: bool = False,
    final_verify_top: int = 32,
    u_col_cache: Optional[Dict] = None,
    converged: bool = True,
) -> Tuple[str, Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    """坏数据剔除中间轮的快速精确筛查（严格上界稀疏认证 + Block Woodbury 传播 + 多右端精确回代）。

    返回 ``(status, updated_leverage, bad_rows, bad_norm_values)``：
    - ``"fast_clean"``：满足严格残差上界，零成本确认无坏数据；
    - ``"verified_clean"``：严格上界候选集（<=256 行）经当前因子精确回代全不超阈，或
      ``allow_fast_final_verify=True`` 时 Top 候选远低于阈值，安全免除终轮全矩阵选元求逆；
    - ``"candidates"``：已用 ``cur_cholmod_factor`` 精确算出超过阈值的候选坏数据行及精确归一化残差（按降序排列）；
    - ``"need_full"``：准备终止需要终轮全量精确认证，或候选过多/非线性偏移较大，回退到完整 ``identify_bad_data``。
    """
    res = np.asarray(cur_residual, dtype=np.float64)
    if row_thresholds is not None and np.asarray(row_thresholds).size == res.size:
        _rt_scr = np.asarray(row_thresholds, dtype=np.float64).ravel()
        eff_row_thr = np.where(np.isfinite(_rt_scr) & (_rt_scr > 0.0), _rt_scr, float(threshold))
    else:
        eff_row_thr = None
    if active_mask is not None:
        mask_arr = np.asarray(active_mask, dtype=bool)
    else:
        mask_arr = None
    cert_status, cert_rows, cert_norms = _strict_upper_bound_bad_data_cert(
        res,
        cur_H,
        cur_weights,
        cur_is_pseudo,
        cur_cholmod_factor,
        threshold,
        active_mask=mask_arr,
        row_thresholds=eff_row_thr,
        converged=converged,
    )
    if cert_status in ("fast_clean", "verified_clean", "candidates"):
        return cert_status, None, cert_rows, cert_norms

    def _try_lower_bound_screen():
        if cur_H is None or cur_cholmod_factor is None:
            return None
        lb_gate = max(float(threshold), 5.0)
        st, h_rows, h_norms = screen_initial_bad_data_fast(
            res,
            cur_H,
            cur_weights,
            cur_is_pseudo,
            cur_cholmod_factor,
            threshold,
            max_candidates=384,
            min_truncated_norm=lb_gate,
            active_mask=mask_arr,
            min_lower_bound=lb_gate,
            skip_upper_cert=True,
            row_thresholds=eff_row_thr,
            converged=converged,
        )
        if st == "candidates" and h_rows is not None and h_rows.size > 0:
            return "candidates", None, h_rows, h_norms
        return None

    # 区分全网剧烈偏移与极少数孤立盲区/坏点节点的局部偏移：
    # 仅统计连接到至少 1 条有效非伪量测的状态列（纯伪量测盲节点不参与任何真实量测残差判定，避免 50% 大盲区团块联动触发空跑全量求逆）；
    # 排除已单独纳入精确回代的动点列 moved_cols 后，若未动区真实状态 RMS <= 1e-2 且动点列 <= 64，
    # 允许继续走 Block Woodbury + 动点关联行精确回代 + 未动区实测杠杆误差自检。
    moved_cols = np.empty(0, dtype=np.intp)
    local_only_shift = False
    if state_delta_vec is not None and cur_H is not None:
        dx_arr = np.asarray(state_delta_vec, dtype=np.float64).ravel()
        n_cols_cur = int(cur_H.shape[1])
        if dx_arr.size == n_cols_cur and dx_arr.size > 0:
            abs_dx = np.abs(dx_arr)
            eval_cols_mask: Optional[np.ndarray] = None
            if cur_is_pseudo is not None and is_sparse_matrix(cur_H):
                pseudo_arr = np.asarray(cur_is_pseudo, dtype=bool)
                if pseudo_arr.size == int(cur_H.shape[0]) and np.any(pseudo_arr):
                    w_pos_mask = np.asarray(cur_weights, dtype=np.float64) > 0.0
                    real_row_mask = w_pos_mask & (~pseudo_arr)
                    if mask_arr is not None:
                        real_row_mask &= mask_arr
                    if np.any(real_row_mask):
                        H_csr_tmp = cur_H if getattr(cur_H, "format", None) == "csr" else cur_H.tocsr()
                        real_rows = np.flatnonzero(real_row_mask)
                        eval_cols_mask = np.zeros(n_cols_cur, dtype=bool)
                        eval_cols_mask[H_csr_tmp[real_rows].indices] = True
            moved_mask = abs_dx > 5e-2
            if eval_cols_mask is not None:
                moved_mask &= eval_cols_mask
            moved_cols = np.flatnonzero(moved_mask)
            moved_col_cap = max(64, min(512, n_cols_cur // 64))
            if moved_cols.size <= moved_col_cap:
                if eval_cols_mask is not None:
                    unmoved_mask_cols = eval_cols_mask & (~moved_mask)
                else:
                    unmoved_mask_cols = ~moved_mask
                unmoved_dx = abs_dx[unmoved_mask_cols]
                unmoved_rms = (
                    float(np.sqrt(float(np.dot(unmoved_dx, unmoved_dx)) / unmoved_dx.size))
                    if unmoved_dx.size > 0
                    else 0.0
                )
                local_only_shift = unmoved_rms <= 1e-2

    batch_too_large_for_woodbury = (not isinstance(remove_pos, (int, np.integer))) and len(remove_pos) > 128
    if (
        prev_leverage is None
        or prev_H is None
        or cur_H is None
        or cur_cholmod_factor is None
        or batch_too_large_for_woodbury
        or (float(state_delta_inf) > float(max_state_delta) and not local_only_shift)
    ):
        lb_hit = _try_lower_bound_screen()
        if lb_hit is not None:
            return lb_hit
        return "need_full", None, None, None
    # 当 cur_cholmod_factor 为绑定原锚点因子的 WoodburyRemovalSolver 且提供了 u_col_cache 时，
    # 直接用锚点因子 + 增量缓存的 U 列走前向 Woodbury 传播（factor_is_post_removal=False），免除重复回代；
    # 否则使用当前 G_new 最新因子做正定逆向 Woodbury 传播（适配共享因子原地覆写）。
    use_anchor_cache_prop = (
        u_col_cache is not None
        and getattr(cur_cholmod_factor, "is_woodbury_solver", False)
        and bool(getattr(cur_cholmod_factor, "_factorized", True))
        and getattr(cur_cholmod_factor, "_factor", None) is not None
        and getattr(cur_cholmod_factor, "_factor", None) is prev_cholmod_factor
    )
    if use_anchor_cache_prop:
        rem_seq = [int(remove_pos)] if isinstance(remove_pos, (int, np.integer)) else remove_pos
        prop_lev = update_leverage_after_batch_removal(
            prev_leverage,
            prev_H,
            prev_weights,
            rem_seq,
            prev_cholmod_factor,
            keep_shape=keep_shape,
            factor_is_post_removal=False,
            u_col_cache=u_col_cache,
        )
    elif isinstance(remove_pos, (int, np.integer)):
        prop_lev = update_leverage_after_row_removal(
            prev_leverage,
            prev_H,
            prev_weights,
            int(remove_pos),
            cur_cholmod_factor,
            keep_shape=keep_shape,
            factor_is_post_removal=True,
        )
    else:
        prop_lev = update_leverage_after_batch_removal(
            prev_leverage,
            prev_H,
            prev_weights,
            remove_pos,
            cur_cholmod_factor,
            keep_shape=keep_shape,
            factor_is_post_removal=True,
        )
    if prop_lev is None or prop_lev.size != res.size:
        lb_hit = _try_lower_bound_screen()
        if lb_hit is not None:
            return lb_hit
        return "need_full", None, None, None
    w_arr = np.asarray(cur_weights, dtype=np.float64)
    approx_norm, _ = compute_normalized_residuals_for_bad_data(
        res,
        w_arr,
        prop_lev,
        is_pseudo=cur_is_pseudo,
        converged=converged,
    )
    if mask_arr is not None:
        approx_norm = approx_norm.copy()
        approx_norm[~mask_arr] = 0.0
    max_approx = float(approx_norm.max()) if approx_norm.size else 0.0
    is_wb_factor = bool(getattr(cur_cholmod_factor, "is_woodbury_solver", False))
    auto_self_cert = (bool(allow_fast_final_verify) or (int(cur_H.shape[1]) >= 16)) and (not is_wb_factor)
    small_global_shift = (float(state_delta_inf) <= 5e-2) or local_only_shift
    # 若存在少量位移 > 5e-2 的局部状态列，强制将其关联的激活非伪量测行纳入精确回代集合（零局部非线性误差）
    moved_rows = np.empty(0, dtype=np.intp)
    if moved_cols.size > 0 and is_sparse_matrix(cur_H):
        H_csc_cur = cur_H if getattr(cur_H, "format", None) == "csc" else cur_H.tocsc()
        c_indptr = H_csc_cur.indptr
        c_indices = H_csc_cur.indices
        m_chunks = [c_indices[int(c_indptr[c]) : int(c_indptr[c + 1])] for c in moved_cols.tolist()]
        m_chunks = [ch for ch in m_chunks if ch.size > 0]
        if m_chunks:
            moved_rows = np.unique(m_chunks[0] if len(m_chunks) == 1 else np.concatenate(m_chunks)).astype(np.intp, copy=False)
            if mask_arr is not None:
                moved_rows = moved_rows[mask_arr[moved_rows]]
            if cur_is_pseudo is not None and moved_rows.size > 0:
                pseudo_arr_m = np.asarray(cur_is_pseudo, dtype=bool)
                if pseudo_arr_m.size == int(cur_H.shape[0]):
                    moved_rows = moved_rows[~pseudo_arr_m[moved_rows]]
    eff_max_candidates = (
        max(int(max_candidates), 320)
        if moved_rows.size > 0
        else int(max_candidates)
    )

    approx_sig = (
        approx_norm / np.maximum(eff_row_thr, 1.0e-12)
        if eff_row_thr is not None
        else approx_norm / max(float(threshold), 1.0e-12)
    )
    max_sig = float(approx_sig.max()) if approx_sig.size else 0.0
    if max_sig <= 0.5:
        if auto_self_cert and approx_norm.size > 0 and (allow_fast_final_verify or small_global_shift):
            active_idx = np.flatnonzero(mask_arr) if mask_arr is not None else np.arange(approx_norm.size, dtype=np.intp)
            if active_idx.size > 0:
                k_ver = min(int(final_verify_top), int(active_idx.size))
                sub_sig = approx_sig[active_idx]
                top_local = np.argpartition(sub_sig, -k_ver)[-k_ver:]
                ver_rows = active_idx[top_local]
                if moved_rows.size > 0:
                    ver_rows = np.union1d(ver_rows, moved_rows)
                if ver_rows.size <= eff_max_candidates:
                    exact_ver_lev = exact_leverage_for_candidate_rows(cur_H, ver_rows, cur_cholmod_factor)
                    if exact_ver_lev is not None and exact_ver_lev.size == ver_rows.size:
                        if moved_rows.size > 0:
                            unmoved_mask = ~np.isin(ver_rows, moved_rows)
                            ver_rel_err = (
                                float(
                                    np.max(
                                        np.abs(exact_ver_lev[unmoved_mask] - prop_lev[ver_rows[unmoved_mask]])
                                        * np.maximum(w_arr[ver_rows[unmoved_mask]], 0.0)
                                    )
                                )
                                if np.any(unmoved_mask)
                                else 0.0
                            )
                        else:
                            ver_rel_err = float(
                                np.max(np.abs(exact_ver_lev - prop_lev[ver_rows]) * np.maximum(w_arr[ver_rows], 0.0))
                            )
                        prop_lev[ver_rows] = exact_ver_lev
                        ver_pseudo = None if cur_is_pseudo is None else np.asarray(cur_is_pseudo, dtype=bool)[ver_rows]
                        exact_ver_norm, _ = compute_normalized_residuals_for_bad_data(
                            res[ver_rows],
                            w_arr[ver_rows],
                            exact_ver_lev,
                            is_pseudo=ver_pseudo,
                            converged=converged,
                        )
                        approx_norm[ver_rows] = exact_ver_norm
                        exact_ver_sig = (
                            exact_ver_norm / np.maximum(eff_row_thr[ver_rows], 1.0e-12)
                            if eff_row_thr is not None
                            else exact_ver_norm / max(float(threshold), 1.0e-12)
                        )
                        if float(exact_ver_sig.max()) <= 0.8 and (
                            allow_fast_final_verify or ver_rel_err <= 5e-3
                        ):
                            return "verified_clean", prop_lev, np.empty(0, dtype=np.intp), approx_norm
        # 估算已无坏数据，强制走终轮完整精确认证以杜绝漏检并产出全量精确归一化残差
        return "need_full", prop_lev, None, None
    # 带噪大电网中仅筛选真正逼近阈值的候选 (>= 0.85 * threshold) 与 Top-K 候选（含局部动点关联行），避免 2sigma 正常噪声触发无意义回退
    fast_mid_wb = is_wb_factor and max_sig > 1.25
    sig_floor = (
        max(0.95, 0.75 * max_sig)
        if fast_mid_wb
        else max(0.85, 0.7 * max_sig)
    )
    cand_rows = np.flatnonzero(approx_sig >= sig_floor)
    eff_top_extra = min(int(top_extra), 2) if fast_mid_wb else int(top_extra)
    if eff_top_extra > 0 and approx_sig.size > 0:
        if mask_arr is not None:
            active_idx = np.flatnonzero(mask_arr)
            if active_idx.size > 0:
                k_top = min(eff_top_extra, int(active_idx.size))
                top_rows = active_idx[np.argpartition(approx_sig[active_idx], -k_top)[-k_top:]]
                cand_rows = np.union1d(cand_rows, top_rows)
        else:
            k_top = min(eff_top_extra, int(approx_sig.size))
            top_rows = np.argpartition(approx_sig, -k_top)[-k_top:]
            cand_rows = np.union1d(cand_rows, top_rows)
    if moved_rows.size > 0:
        cand_rows = np.union1d(cand_rows, moved_rows)
    if cand_rows.size == 0:
        return "need_full", prop_lev, None, None
    if cand_rows.size > eff_max_candidates:
        lb_hit = _try_lower_bound_screen()
        if lb_hit is not None:
            return lb_hit
        return "need_full", prop_lev, None, None
    exact_cand_lev = exact_leverage_for_candidate_rows(cur_H, cand_rows, cur_cholmod_factor)
    if exact_cand_lev is None or exact_cand_lev.size != cand_rows.size:
        return "need_full", prop_lev, None, None
    if moved_rows.size > 0:
        unmoved_mask = ~np.isin(cand_rows, moved_rows)
        prop_rel_err = (
            float(
                np.max(
                    np.abs(exact_cand_lev[unmoved_mask] - prop_lev[cand_rows[unmoved_mask]])
                    * np.maximum(w_arr[cand_rows[unmoved_mask]], 0.0)
                )
            )
            if np.any(unmoved_mask)
            else 0.0
        )
    else:
        prop_rel_err = float(
            np.max(np.abs(exact_cand_lev - prop_lev[cand_rows]) * np.maximum(w_arr[cand_rows], 0.0))
        )
    prop_lev[cand_rows] = exact_cand_lev
    cand_pseudo = None if cur_is_pseudo is None else np.asarray(cur_is_pseudo, dtype=bool)[cand_rows]
    exact_cand_norm, _ = compute_normalized_residuals_for_bad_data(
        res[cand_rows],
        w_arr[cand_rows],
        exact_cand_lev,
        is_pseudo=cand_pseudo,
        converged=converged,
    )
    cand_thr_gate = eff_row_thr[cand_rows] if eff_row_thr is not None else float(threshold)
    hit_local = np.flatnonzero(exact_cand_norm > cand_thr_gate)
    if hit_local.size == 0:
        cand_max_sig = float(np.max(exact_cand_norm / np.maximum(cand_thr_gate, 1.0e-12))) if exact_cand_norm.size else 0.0
        # 校验未被送检的其余活跃行最大 approx_sig 不超安全界，防止 sig_floor 抬升截断后漏检中等真坏数据
        untested_clean = True
        if sig_floor > 0.85:
            untested_mask = (
                mask_arr.copy()
                if mask_arr is not None
                else np.ones(approx_sig.size, dtype=bool)
            )
            untested_mask[cand_rows] = False
            if np.any(untested_mask) and float(np.max(approx_sig[untested_mask])) > 0.85:
                untested_clean = False
        if untested_clean and (
            (
                auto_self_cert
                and small_global_shift
                and prop_rel_err <= 5e-3
                and cand_max_sig <= 1.0
            )
            or (
                (not is_wb_factor)
                and allow_fast_final_verify
                and cand_max_sig <= 0.8
            )
        ):
            approx_norm[cand_rows] = exact_cand_norm
            return "verified_clean", prop_lev, np.empty(0, dtype=np.intp), approx_norm
        # 精确验证候选后均未超阈但传播误差/位移偏大、存在未检中等候选或仍处于延迟 Woodbury 因子状态，安全回退精确因子认证
        return "need_full", prop_lev, None, None
    hit_rows = cand_rows[hit_local]
    hit_norms = exact_cand_norm[hit_local]
    if eff_row_thr is not None:
        hit_sig = hit_norms / np.maximum(eff_row_thr[hit_rows], 1.0e-12)
        order = np.argsort(hit_sig)[::-1]
    else:
        order = np.argsort(hit_norms)[::-1]
    ord_rows = hit_rows[order]
    ord_norms = hit_norms[order]
    if ord_rows.size >= 2 and cur_cholmod_factor is not None:
        ord_rows, ord_norms = decorrelate_bad_data_candidates_one_step(
            cur_H,
            res,
            w_arr,
            ord_rows,
            ord_norms,
            cur_cholmod_factor,
            threshold,
            is_pseudo=cur_is_pseudo,
            row_thresholds=eff_row_thr,
            converged=converged,
        )
        if ord_rows.size == 0:
            return "need_full", prop_lev, None, None
    return "candidates", prop_lev, ord_rows, ord_norms


def screen_initial_bad_data_fast(
    cur_residual: np.ndarray,
    cur_H,
    cur_weights: np.ndarray,
    cur_is_pseudo: Optional[np.ndarray],
    cur_cholmod_factor,
    threshold: float,
    *,
    max_candidates: int = 384,
    min_truncated_norm: float = 5.0,
    active_mask: Optional[np.ndarray] = None,
    min_lower_bound: Optional[float] = None,
    skip_upper_cert: bool = False,
    allow_direct_strong_peaks: Optional[bool] = None,
    row_thresholds: Optional[np.ndarray] = None,
    converged: bool = True,
) -> Tuple[str, Optional[np.ndarray], Optional[np.ndarray]]:
    """首轮及中间轮大偏差坏数据精准筛查（基于免费严格下界 + CHOLMOD 分块多右端精确回代）。

    数学依据：对任意权重 w_i > 0 的量测，残差方差满足 Omega_ii = 1/w_i - h_ii <= 1/w_i，
    故精确归一化残差恒满足严格下界 lb_i = |r_i| * sqrt(w_i) <= r_{N,i}。
    仅对触发下界 ``lb_i > lb_gate`` 的极少数候选行做 CHOLMOD 分块多右端精确回代求杠杆率，
    免除存在显性坏数据时的全矩阵选元求逆；若无下界命中则直接返回 ``"need_full"`` 交由全量精确认证，
    保障零精度损失与零漏检。

    返回 ``(status, hit_rows, hit_norms)``：
    - ``"fast_clean"``：满足严格残差上界，零成本确认全网无坏数据；
    - ``"candidates"``：已算出超过阈值的精确坏数据行号与精确归一化残差（按降序排列）；
    - ``"need_full"``：无下界候选或因子不可用，回退到完整 ``identify_bad_data``。
    """
    res = np.asarray(cur_residual, dtype=np.float64)
    w_arr = np.asarray(cur_weights, dtype=np.float64)
    thr = float(threshold)
    if res.size == 0 or thr <= 0.0:
        return "need_full", None, None
    if row_thresholds is not None and np.asarray(row_thresholds).size == res.size:
        _rt_cert = np.asarray(row_thresholds, dtype=np.float64).ravel()
        eff_row_thr = np.where(np.isfinite(_rt_cert) & (_rt_cert > 0.0), _rt_cert, thr)
    else:
        eff_row_thr = None
    mask_arr = None if active_mask is None else np.asarray(active_mask, dtype=bool)
    if not skip_upper_cert:
        # 免费全局上界 + 稀疏精确上界认证短路
        cert_status, cert_rows, cert_norms = _strict_upper_bound_bad_data_cert(
            res,
            cur_H,
            w_arr,
            cur_is_pseudo,
            cur_cholmod_factor,
            thr,
            active_mask=mask_arr,
            row_thresholds=eff_row_thr,
            converged=converged,
        )
        if cert_status == "fast_clean" or cert_status == "verified_clean":
            return "fast_clean", cert_rows, cert_norms
        if cert_status == "candidates":
            return "candidates", cert_rows, cert_norms
    if cur_H is None or cur_cholmod_factor is None or not is_sparse_matrix(cur_H):
        return "need_full", None, None
    if int(cur_H.shape[0]) != int(res.size) or int(w_arr.size) != int(res.size):
        return "need_full", None, None

    active_w = np.where(np.isfinite(w_arr) & (w_arr > 0.0), w_arr, 0.0)
    real_w_mask = active_w > 0.0
    if cur_is_pseudo is not None:
        real_w_mask &= ~np.asarray(cur_is_pseudo, dtype=bool)
    if mask_arr is not None:
        real_w_mask &= mask_arr
    n_real_cur = int(np.count_nonzero(real_w_mask))
    if n_real_cur == 0:
        return "need_full", None, None

    lb_gate = thr if min_lower_bound is None else max(thr, float(min_lower_bound))
    row_lb_gate = (
        (eff_row_thr if min_lower_bound is None else np.maximum(eff_row_thr, float(min_lower_bound)))
        if eff_row_thr is not None
        else None
    )
    safe_abs_res = np.where(active_w > 0.0, np.abs(res), 0.0)
    lower_bound = safe_abs_res * np.sqrt(active_w)
    cand_mask = real_w_mask & (lower_bound > (row_lb_gate if row_lb_gate is not None else lb_gate))
    cand_rows = np.flatnonzero(cand_mask)
    if cand_rows.size == 0:
        return "need_full", None, None

    truncated = False
    n_state_cur = int(cur_H.shape[1])
    scale_prof = SEScaleProfile.for_problem(n_state_cur, int(res.size), int(cur_H.nnz))
    is_pardiso_fac = bool(getattr(cur_cholmod_factor, "is_mkl_pardiso_factor", False))
    # 多线程 MKL PARDISO 半边前代快 2.3~4.1x，单轮回代上限与全网选元求逆切换点相应放宽至 768 / 1536
    eff_verify_cap = 768 if (is_pardiso_fac and n_state_cur > 5000) else scale_prof.screen_verify_cap
    eff_selinv_switch_k = 1536 if (is_pardiso_fac and n_state_cur > 5000) else scale_prof.screen_selinv_switch_k
    # 回代预算严格控制在全网选元求逆交叉点以下；若外部显式传入更小上限则尊重外部上限
    req_cap = max(int(max_candidates), 1)
    cap = min(req_cap, eff_verify_cap) if req_cap >= 128 else req_cap
    # 异构权重防主次反转准则：保持全局局部峰值直通能力，但对高于中位权重 2 倍的高名义权重测点禁止免回代盲放，
    # 强制连同其 1 跳竞争对手送入精确杠杆回代与一步条件后验去相关仲裁。
    real_w_vals = active_w[real_w_mask]
    is_hetero_weights = (
        bool(float(real_w_vals.max()) > 2.0 * max(float(real_w_vals.min()), 1.0e-12))
        if real_w_vals.size >= 2
        else False
    )
    med_real_w = float(np.median(real_w_vals)) if real_w_vals.size > 0 else 1.0
    high_w_direct_cap = 2.0 * med_real_w if is_hetero_weights else float("inf")
    direct_enabled = (
        scale_prof.direct_strong_peaks_enabled
        if allow_direct_strong_peaks is None
        else bool(allow_direct_strong_peaks)
    )
    primary_cap = max(cap, scale_prof.screen_primary_cap) if direct_enabled else cap
    direct_lb_gate = max(2.0 * thr, 8.0, float(min_truncated_norm))
    direct_rows_list: List[int] = []
    direct_norms_list: List[float] = []
    sub_lb = lower_bound[cand_rows]
    sub_sort_key = (
        sub_lb / np.maximum(row_lb_gate[cand_rows], 1.0e-12)
        if row_lb_gate is not None
        else sub_lb
    )
    has_strong_lb = direct_enabled and bool(
        np.any(
            sub_lb >= (np.maximum(direct_lb_gate, 2.0 * eff_row_thr[cand_rows]) if eff_row_thr is not None else direct_lb_gate)
        )
    )

    if cand_rows.size > 64 or has_strong_lb:
        # 按下界降序做 1 跳邻域局部峰值优先采样：
        # 1) 每选入一个局部最高下界峰值后，将其关联列及 1 跳直连状态列标记为已覆盖，
        #    使强坏数据周围的邻接支路与 1 跳邻居节点电压等连带陪跑量测自动让位；
        # 2) 对非伪量测恒有严格下界 lb_i = |r_i|*sqrt(w_i) <= r_{N,i}：
        #    若局部峰值满足 lb_i >= direct_lb_gate 且 1 跳邻域内无势均力敌竞争候选
        #    (lb_j > 0.6 * lb_i)，直接免 CHOLMOD 回代确认并记保守严格下界 lb_i；
        # 3) 仅将有 1 跳竞争对手（连同其最强竞争对手）或中等下界的极少数候选送入精确回代。
        H_csr = cur_H if getattr(cur_H, "format", None) == "csr" else cur_H.tocsr()
        H_csc = _get_cached_csc_for_graph(H_csr)
        h_indptr = H_csr.indptr
        h_indices = H_csr.indices
        c_indptr = H_csc.indptr
        c_indices = H_csc.indices

        order_desc = np.argsort(sub_sort_key)[::-1]
        ordered_rows = cand_rows[order_desc]
        ordered_lbs = sub_lb[order_desc]

        # 定长数组按降序单遍填充列级 Top-2 下界倒排表（消除数十万次 Python dict 哈希分配）：
        # 因 ordered_rows 严格降序，每列第 1 次命中必为 top1，第 2 次命中必为 top2。
        col_top1_row = None
        col_top1_lb = None
        col_top2_row = None
        col_top2_lb = None
        if has_strong_lb:
            col_top1_row = np.full(n_state_cur, -1, dtype=np.intp)
            col_top1_lb = np.zeros(n_state_cur, dtype=np.float64)
            col_top2_row = np.full(n_state_cur, -1, dtype=np.intp)
            col_top2_lb = np.zeros(n_state_cur, dtype=np.float64)
            # 非均匀 row_thresholds 下按裸 sub_lb 独立降序建列级 Top-2 竞争表，避免漏掉绝对下界更强的同列竞争对手
            if row_lb_gate is not None:
                lb_order_desc = np.argsort(sub_lb)[::-1]
                lb_ord_rows = cand_rows[lb_order_desc]
                lb_ord_vals = sub_lb[lb_order_desc]
            else:
                lb_ord_rows = ordered_rows
                lb_ord_vals = ordered_lbs
            H_ord = H_csr[lb_ord_rows]
            nnz_ord = np.diff(H_ord.indptr)
            if H_ord.nnz > 0:
                entry_ord_idx = np.repeat(np.arange(lb_ord_rows.size, dtype=np.intp), nnz_ord)
                entry_cols = H_ord.indices
                # 按列稳定排序，同一列内保持 lb_ord_rows 的裸下界降序（第 0、1 项即真实 top1、top2）
                sort_c = np.argsort(entry_cols, kind="mergesort")
                sc_cols = entry_cols[sort_c]
                sc_ord = entry_ord_idx[sort_c]
                first_mask = np.empty(sc_cols.size, dtype=bool)
                first_mask[0] = True
                if sc_cols.size > 1:
                    first_mask[1:] = sc_cols[1:] != sc_cols[:-1]
                f_pos = np.flatnonzero(first_mask)
                f_cols = sc_cols[f_pos]
                f_ord = sc_ord[f_pos]
                col_top1_row[f_cols] = lb_ord_rows[f_ord]
                col_top1_lb[f_cols] = lb_ord_vals[f_ord]
                if sc_cols.size > 1:
                    sec_pos = f_pos + 1
                    has_sec = (sec_pos < sc_cols.size) & (sc_cols[np.minimum(sec_pos, sc_cols.size - 1)] == f_cols)
                    if np.any(has_sec):
                        s_pos = sec_pos[has_sec]
                        s_cols = f_cols[has_sec]
                        s_ord = sc_ord[s_pos]
                        col_top2_row[s_cols] = lb_ord_rows[s_ord]
                        col_top2_lb[s_cols] = lb_ord_vals[s_ord]

        col_taken = np.zeros(n_state_cur, dtype=bool)
        verify_strong_rival: List[int] = []
        verify_strong_pairs: List[Tuple[int, int]] = []
        verify_medium: List[int] = []
        rival_rows: List[int] = []
        rival_seen: set = set()
        secondary: List[int] = []
        total_primary = 0
        uncapped_verify_count = 0
        for r_idx in ordered_rows.tolist():
            rs = int(h_indptr[r_idx])
            re = int(h_indptr[r_idx + 1])
            cols = h_indices[rs:re]
            if cols.size == 0 or not np.any(col_taken[cols]):
                total_primary += 1
                nb_cols_arr = cols
                if cols.size:
                    col_taken[cols] = True
                    # 扩展 1 跳直连状态列：与 cols 相连的量测行所触碰的状态列
                    cs = c_indptr[cols]
                    ce = c_indptr[cols + 1]
                    if cols.size == 1:
                        nb_rows = c_indices[int(cs[0]) : int(ce[0])]
                    else:
                        chunks = [c_indices[s:e] for s, e in zip(cs.tolist(), ce.tolist()) if e > s]
                        nb_rows = (
                            chunks[0]
                            if len(chunks) == 1
                            else (np.concatenate(chunks) if chunks else np.empty(0, dtype=c_indices.dtype))
                        )
                    if nb_rows.size:
                        if nb_rows.size > 1:
                            nb_rows = np.unique(nb_rows)
                        rs_nb = h_indptr[nb_rows]
                        re_nb = h_indptr[nb_rows + 1]
                        nb_chunks = [h_indices[s:e] for s, e in zip(rs_nb.tolist(), re_nb.tolist()) if e > s]
                        if nb_chunks:
                            nb_cols_arr = nb_chunks[0] if len(nb_chunks) == 1 else np.concatenate(nb_chunks)
                            col_taken[nb_cols_arr] = True

                lb_i = float(lower_bound[r_idx])
                row_direct_gate_i = (
                    max(direct_lb_gate, 2.0 * float(eff_row_thr[r_idx]))
                    if eff_row_thr is not None
                    else direct_lb_gate
                )
                if direct_enabled and lb_i >= row_direct_gate_i and cols.size > 0 and col_top1_row is not None:
                    rival_gate = 0.6 * lb_i
                    best_rival_lb = 0.0
                    best_rival_row = -1
                    check_cols = np.unique(nb_cols_arr) if nb_cols_arr.size > 1 else nb_cols_arr
                    t1_rows = col_top1_row[check_cols]
                    has_t1 = t1_rows >= 0
                    if np.any(has_t1):
                        c_sub = check_cols[has_t1]
                        t1_sub = t1_rows[has_t1]
                        is_self = t1_sub == r_idx
                        r_lbs = np.where(is_self, col_top2_lb[c_sub], col_top1_lb[c_sub])
                        r_rows = np.where(is_self, col_top2_row[c_sub], t1_sub)
                        valid_r = r_rows >= 0
                        if np.any(valid_r):
                            vr_lbs = r_lbs[valid_r]
                            max_k = int(np.argmax(vr_lbs))
                            best_rival_lb = float(vr_lbs[max_k])
                            best_rival_row = int(r_rows[valid_r][max_k])
                    has_lighter_rival = (
                        is_hetero_weights
                        and (
                            float(active_w[r_idx]) > high_w_direct_cap
                            or (
                                best_rival_row >= 0
                                and best_rival_lb > thr
                                and float(active_w[r_idx]) > 2.0 * max(float(active_w[best_rival_row]), 1.0e-12)
                            )
                        )
                    )
                    if best_rival_lb <= rival_gate and not has_lighter_rival:
                        direct_rows_list.append(r_idx)
                        direct_norms_list.append(lb_i)
                    else:
                        uncapped_verify_count += 2 if best_rival_row >= 0 else 1
                        if len(verify_strong_rival) < cap:
                            verify_strong_rival.append(r_idx)
                            verify_strong_pairs.append((r_idx, int(best_rival_row)))
                        if best_rival_row >= 0 and best_rival_row not in rival_seen:
                            rival_seen.add(best_rival_row)
                            rival_rows.append(best_rival_row)
                else:
                    uncapped_verify_count += 1
                    if len(verify_medium) < cap:
                        verify_medium.append(r_idx)

                if total_primary >= primary_cap:
                    break
            elif len(secondary) < cap:
                secondary.append(r_idx)

        # 大网且无大量免回代强峰时，仅当待精确回代的局部峰值候选达到全网选元求逆交叉点，
        # 且当前环境具备 CHOLMOD 选元求逆能力时，才返回 "need_full" 走 1 次全网超节点选元求逆。
        rich_gate = 64 if n_state_cur > 20000 else 128
        can_sparse_selinv = (not is_pardiso_fac) or (CHOLMOD_ANALYZE is not None or CHOLMOD_CHOLESKY is not None)
        if (
            n_state_cur > 5000
            and n_state_cur <= scale_prof.sparse_leverage_max_state
            and can_sparse_selinv
            and len(direct_rows_list) < rich_gate
            and uncapped_verify_count >= eff_selinv_switch_k
            and cap >= 256
            and not getattr(cur_cholmod_factor, "is_woodbury_solver", False)
        ):
            return "need_full", None, None

        # 合并待精确回代的行：统一按降序成对纳入 (峰值, 最强竞争对手) 杜绝单边比较截断；
        # 若本轮已通过免回代锁定足够多明确强主导坏数据，按规模收紧附加回代预算至 screen_verify_cap_rich
        # （超大网仅需 1 个缓存分块 = 16 条），避免耗费数秒对受污染次要候选执行冗余 CHOLMOD 回代。
        verify_cap = min(cap, scale_prof.screen_verify_cap_rich) if len(direct_rows_list) >= rich_gate else cap
        verify_list: List[int] = []
        verify_set: set = set()
        direct_set = set(direct_rows_list)
        for p_row, r_row in verify_strong_pairs:
            need_slots = (1 if (p_row not in verify_set and p_row not in direct_set) else 0) + (
                1 if (r_row >= 0 and r_row not in verify_set and r_row not in direct_set and r_row != p_row) else 0
            )
            if len(verify_list) + need_slots > verify_cap:
                break
            if p_row not in verify_set and p_row not in direct_set:
                verify_list.append(p_row)
                verify_set.add(p_row)
            if r_row >= 0 and r_row not in verify_set and r_row not in direct_set:
                verify_list.append(r_row)
                verify_set.add(r_row)
        for r_idx in verify_medium:
            if len(verify_list) >= verify_cap:
                break
            if r_idx not in verify_set and r_idx not in direct_set:
                verify_list.append(r_idx)
                verify_set.add(r_idx)
        # 若已经有大量强主导峰值被免回代锁定，则无需额外向次级陪跑行追加 CHOLMOD 回代预算
        if not direct_rows_list:
            extra_cap = 16 if len(verify_list) >= 64 else 64
            extra_budget = min(len(secondary), max(0, min(cap - len(verify_list), extra_cap)))
            if extra_budget > 0:
                for r_idx in secondary:
                    if extra_budget <= 0:
                        break
                    if r_idx not in verify_set and r_idx not in direct_set:
                        verify_list.append(r_idx)
                        verify_set.add(r_idx)
                        extra_budget -= 1
        elif len(verify_list) == 0 and len(secondary) > 0 and len(direct_rows_list) < 4:
            # 极少数强峰值场景，适当核验最多 16 条次级候选以防掩蔽
            for r_idx in secondary[:16]:
                if r_idx not in direct_set:
                    verify_list.append(r_idx)
                    verify_set.add(r_idx)

        if (len(direct_rows_list) + len(verify_list)) < cand_rows.size:
            truncated = True
        verify_rows = np.sort(np.asarray(verify_list, dtype=np.intp))
    else:
        verify_rows = cand_rows

    hit_row_parts: List[np.ndarray] = []
    hit_norm_parts: List[np.ndarray] = []
    # 直通强峰值统一经精确回代核验临界量测保护（避免孤立临界量测在未收敛态被误判直通）：
    # 在回代预算内与待核验行合并为单次批量回代；超出预算的直通峰值保留保守严格下界直接判坏。
    dir_arr = np.asarray(direct_rows_list, dtype=np.intp)
    dir_lb = np.asarray(direct_norms_list, dtype=np.float64)
    dir_check = np.empty(0, dtype=np.intp)
    if dir_arr.size and cur_cholmod_factor is not None:
        n_dir_check = min(int(dir_arr.size), max(int(eff_verify_cap), 1))
        dir_check = dir_arr[:n_dir_check]
        if n_dir_check < dir_arr.size:
            hit_row_parts.append(dir_arr[n_dir_check:])
            hit_norm_parts.append(dir_lb[n_dir_check:])
    elif dir_arr.size:
        hit_row_parts.append(dir_arr)
        hit_norm_parts.append(dir_lb)

    query_rows = verify_rows
    if dir_check.size:
        query_rows = np.unique(np.concatenate((dir_check, verify_rows)).astype(np.intp, copy=False))
    if query_rows.size > 0:
        exact_lev_all = exact_leverage_for_candidate_rows(cur_H, query_rows, cur_cholmod_factor)
        if exact_lev_all is None or exact_lev_all.size != query_rows.size:
            if dir_check.size:
                # 回代失败时直通峰值退回原有保守严格下界判定
                hit_row_parts.append(dir_check)
                hit_norm_parts.append(dir_lb[: dir_check.size])
            if not hit_row_parts:
                return "need_full", None, None
        else:
            q_pseudo = None if cur_is_pseudo is None else np.asarray(cur_is_pseudo, dtype=bool)[query_rows]
            q_norm, _ = compute_normalized_residuals_for_bad_data(
                res[query_rows],
                w_arr[query_rows],
                exact_lev_all,
                is_pseudo=q_pseudo,
                converged=converged,
            )
            if dir_check.size:
                d_pos = np.searchsorted(query_rows, dir_check)
                d_norm = q_norm[d_pos]
                d_gate = eff_row_thr[dir_check] if eff_row_thr is not None else thr
                d_hit = d_norm > d_gate
                if np.any(d_hit):
                    hit_row_parts.append(dir_check[d_hit])
                    hit_norm_parts.append(d_norm[d_hit])
            if verify_rows.size > 0:
                v_pos = np.searchsorted(query_rows, verify_rows)
                exact_norm = q_norm[v_pos]
                if eff_row_thr is not None:
                    verify_gate = (
                        np.maximum(eff_row_thr[verify_rows], float(min_truncated_norm))
                        if (truncated or min_lower_bound is not None)
                        else eff_row_thr[verify_rows]
                    )
                else:
                    verify_gate = max(thr, float(min_truncated_norm)) if (truncated or min_lower_bound is not None) else thr
                hit_local = np.flatnonzero(exact_norm > verify_gate)
                if hit_local.size > 0:
                    hit_row_parts.append(verify_rows[hit_local])
                    hit_norm_parts.append(exact_norm[hit_local])

    if not hit_row_parts:
        return "need_full", None, None
    hit_rows = hit_row_parts[0] if len(hit_row_parts) == 1 else np.concatenate(hit_row_parts)
    hit_norms = hit_norm_parts[0] if len(hit_norm_parts) == 1 else np.concatenate(hit_norm_parts)
    if eff_row_thr is not None:
        hit_sig = hit_norms / np.maximum(eff_row_thr[hit_rows], 1.0e-12)
        order = np.argsort(hit_sig)[::-1]
    else:
        order = np.argsort(hit_norms)[::-1]
    ord_rows = hit_rows[order]
    ord_norms = hit_norms[order]
    if ord_rows.size >= 2 and cur_cholmod_factor is not None:
        ord_rows, ord_norms = decorrelate_bad_data_candidates_one_step(
            cur_H,
            res,
            w_arr,
            ord_rows,
            ord_norms,
            cur_cholmod_factor,
            thr,
            is_pseudo=cur_is_pseudo,
            row_thresholds=eff_row_thr,
            converged=converged,
        )
        if ord_rows.size == 0:
            return "need_full", None, None
    return "candidates", ord_rows, ord_norms


def _rank_from_singular_values(singular_values: np.ndarray, shape: Tuple[int, int]) -> Tuple[int, float]:
    """Return numerical rank using NumPy's standard SVD tolerance rule."""
    tol = max(shape) * np.finfo(float).eps * (singular_values[0] if singular_values.size else 1.0)
    rank = int(np.sum(singular_values > tol))
    return rank, float(tol)


def _scale_rank_rows_and_columns(h, live, maxima):
    """Equilibrate private CSR data without squaring measurement scales."""
    h.data /= np.repeat(maxima, np.diff(h.indptr)[live])
    scale = np.zeros(h.shape[1])
    np.maximum.at(scale, h.indices, np.abs(h.data))
    h.data /= np.where(scale > 0., scale, 1.)[h.indices]


def _sparse_echelon_deficiency(H):
    """Resolve simultaneous dependencies beyond the width of inverse iteration.

    Read original rows from CSR only when their leading column is reached.
    Store just the live elimination front in dictionaries and completed
    pivots in compact arrays. Bound actual fill and work, not network size.
    """
    h = clean_sparse_explicit_zeros(H.tocsr())
    m, n = h.shape
    order = np.argsort(np.bincount(h.indices, minlength=n), kind="stable")
    h = h[:, order].astype(np.float64, copy=False)
    h.sort_indices()
    live = np.flatnonzero(np.diff(h.indptr))
    if not live.size:
        return order
    # Equilibrate both measurement units and state units before elimination.
    maxima = np.maximum.reduceat(np.abs(h.data), h.indptr[live])
    _scale_rank_rows_and_columns(h, live, maxima)
    leading = h.indices[h.indptr[live]]
    offsets = np.r_[0, np.cumsum(np.bincount(leading, minlength=n))]
    ids = live[np.argsort(leading, kind="stable")]

    tol = max(m, n) * np.finfo(float).eps
    budget = max(2_000_000, 16 * h.nnz)
    fill_limit = max(250_000, 4 * h.nnz)
    pending = {}
    front_size = 0
    free = []
    ptr = np.zeros(n + 1, dtype=np.int64)
    indices = array("q")
    values = array("d")
    for j in range(n):
        rows = pending.pop(j, [])
        front_size -= sum(map(len, rows))
        for i in ids[offsets[j]:offsets[j+1]]:
            start, end = h.indptr[i], h.indptr[i+1]
            rows.append(dict(zip(h.indices[start:end].tolist(), h.data[start:end].tolist())))
        pivot = max(rows, key=lambda r: (abs(r[j]), -len(r)), default=None)
        if pivot is None or abs(pivot[j]) <= tol:
            free.append(j)
            pivot = None
            indices.append(j)
            values.append(1.)
        else:
            indices.extend(pivot.keys())
            values.extend(pivot.values())
        ptr[j+1] = len(indices)
        for row in rows:
            if row is pivot:
                continue
            coeff = row.pop(j)
            budget -= len(row) + (len(pivot) if pivot is not None else 1)
            if budget < 0:
                return None
            if pivot is not None:
                ratio = coeff / pivot[j]
                for k, val in pivot.items():
                    if k != j:
                        updated = row.get(k, 0.) - ratio * val
                        if abs(updated) > 1e8:
                            return None
                        if updated:
                            row[k] = updated
                        else:
                            row.pop(k, None)
            if row:
                front_size += len(row)
                if front_size + len(indices) > fill_limit:
                    return None
                pending.setdefault(min(row), []).append(row)

    if not free:
        return None
    # Free columns get identity rows. Check several independent mixtures
    # against H itself, with a separate residual scale for each equation.
    upper = SP_CSR_MATRIX((np.frombuffer(values, dtype=np.float64),
                           np.frombuffer(indices, dtype=np.int64), ptr), shape=(n, n))
    upper.sort_indices()
    rhs = np.zeros((n, 3))
    rhs[free] = np.random.default_rng(73).standard_normal((len(free), 3))
    try:
        x = SP_SPSOLVE_TRIANGULAR(upper, rhs, lower=False)
    except (ValueError, ArithmeticError, RuntimeError, np.linalg.LinAlgError):
        return None
    if not np.isfinite(x).all():
        return None
    error = np.abs(h @ x)
    scale = np.maximum(1., abs(h) @ np.abs(x))
    if not np.all(error <= 10. * tol * scale):
        return None
    return order[free]


def _equilibrated_rank_svd(a):
    """Equilibrate a private dense block in place, then retain its full right nullspace."""
    row_max = np.max(np.abs(a), axis=1, keepdims=True)
    a /= np.where(row_max > 0, row_max, 1.0)
    col_max = np.max(np.abs(a), axis=0)
    a /= np.where(col_max > 0, col_max, 1.0)
    a /= np.maximum(np.linalg.norm(a, axis=0), 1.0)
    _, sigma, vh = np.linalg.svd(a, full_matrices=a.shape[0] < a.shape[1])
    rank, _ = _rank_from_singular_values(sigma, a.shape)
    return rank, sigma, vh[rank:]


def _dense_observability_rank(H):
    a = H.toarray().astype(np.float64, copy=False) if is_sparse_matrix(H) else np.array(H, dtype=np.float64, copy=True)
    n = a.shape[1]
    if not np.all(np.isfinite(a)):
        return 0, n, np.empty(0), [(i, 1.0) for i in range(min(10, n))]
    rank, sigma, null = _equilibrated_rank_svd(a)
    weak = []
    if rank < n:
        scores = np.max(np.abs(null), axis=0)
        weak = [(int(i), float(scores[i])) for i in np.argsort(scores)[::-1][:10]]
    return rank, n - rank, sigma, weak


def _component_observability_rank(H, dense_limit):
    """Count independent null directions on the Jacobian before forming H.T @ H.

    Each singleton row fixes one coordinate of every null vector to zero.
    Removing those columns often separates many local ambiguities that a
    fixed-width inverse iteration on the full network cannot count. Use only
    bounded dense blocks and keep a large irreducible remainder sparse.
    """
    h = clean_sparse_explicit_zeros(SP_CSR_MATRIX(H, dtype=np.float64))
    n = h.shape[1]
    columns = np.arange(n)
    # Bound the number of whole-matrix passes on very long radial networks.
    for _ in range(16):
        single = np.diff(h.indptr) == 1
        if not np.any(single):
            break
        keep = np.ones(columns.size, dtype=bool)
        keep[h.indices[h.indptr[:-1][single]]] = False
        columns = columns[keep]
        if not columns.size:
            return n, 0, np.empty(0), []
        h = h[:, keep]

    covered = np.bincount(h.indices, minlength=columns.size) > 0
    weak = [(int(j), 1.0) for j in columns[~covered]]
    missing = len(weak)
    if not np.any(covered):
        return n - missing, missing, np.empty(0), weak
    if missing:
        columns = columns[covered]
        h = h[:, covered]
    nonempty = np.diff(h.indptr) > 0
    if not nonempty.all():
        h = h[nonempty]

    # Dense fill in the Gram factor can dominate the entire rank check.
    # Test short local equations before splitting off isolated components.
    if columns.size > dense_limit:
        from .se_band_qr import disjoint_row_rank
        try:
            local_rank = disjoint_row_rank(h)
        except (ArithmeticError, np.linalg.LinAlgError):
            local_rank = None
        if local_rank is not None:
            _, deficit, _, local = local_rank
            missing += deficit
            weak.extend((int(columns[j]), weight) for j, weight in local)
            return n - missing, missing, np.empty(0), weak

    # A star per equation has linear storage even for dense measurement rows.
    first = h.indices[h.indptr[:-1]]
    graph = SP_CSR_MATRIX(
        (np.ones(h.nnz, dtype=np.int8), (np.repeat(first, np.diff(h.indptr)), h.indices)),
        shape=(columns.size, columns.size),
    )
    count, labels = SP_CONNECTED_COMPONENTS(graph, directed=False)
    if count == 1 and columns.size == n and (n > dense_limit or h.shape[0] * n > 2_000_000):
        return None  # Use the existing sparse path, including any cached normal matrix.

    def groups(ids):
        offsets = np.cumsum(np.bincount(ids))[:-1]
        return np.split(np.argsort(ids, kind="stable"), offsets)

    local_columns = np.empty(columns.size, dtype=np.intp)
    for rows, cols in zip(groups(labels[first]), groups(labels)):
        width = cols.size
        original = columns[cols]
        if width > dense_limit or rows.size * width > 2_000_000:
            # A reduced block has different dimensions from the cached factors.
            block = h[rows][:, cols]
            _, deficit, _, local = _normal_observability_rank(
                block, width, dense_svd_limit=dense_limit,
                known_structural_rank=sparse_structural_rank(block),
            )
            missing += deficit
            weak.extend((int(original[j]), weight) for j, weight in local)
            continue

        # Avoid allocating an n-column index map on every small CSR slice.
        local_columns[cols] = np.arange(width)
        sub = h[rows]
        a = np.zeros((rows.size, width))
        a[np.repeat(np.arange(rows.size), np.diff(sub.indptr)), local_columns[sub.indices]] = sub.data
        rank, _, null = _equilibrated_rank_svd(a)
        if rank < width:
            missing += width - rank
            strength = np.minimum(1.0, np.linalg.norm(null, axis=0))
            weak.extend((int(original[j]), float(strength[j])) for j in np.flatnonzero(strength > 1e-10))
    return n - missing, missing, np.empty(0), weak


def observability_rank_details(
    H: np.ndarray,
    state_count: int,
    normal_matrix: np.ndarray = None,
    normal_factor_diag: np.ndarray = None,
    dense_svd_limit: int = 256,
    known_structural_rank: Optional[int] = None,
) -> Tuple[int, int, np.ndarray, List[Tuple[int, float]]]:
    """Check the Jacobian itself before considering the normal equations.

    A structural matching is an upper bound. A cached factor diagonal may
    include damping, so it is retained for API compatibility only. Rank is
    unchanged by positive row weights, even if the Gram matrix loses digits.
    """
    state_count = int(state_count)
    if state_count <= 0:
        return 0, 0, np.empty(0), []
    if H.shape[0] <= 0:
        return 0, state_count, np.empty(0), [(idx, 1.0) for idx in range(state_count)]
    if not is_sparse_matrix(H) and state_count <= dense_svd_limit and H.size <= 2_000_000:
        return _dense_observability_rank(H)
    if is_sparse_matrix(H):
        details = _component_observability_rank(H, dense_svd_limit)
        if details is not None:
            return details
    return _normal_observability_rank(
        H, state_count, normal_matrix=normal_matrix,
        dense_svd_limit=dense_svd_limit, known_structural_rank=known_structural_rank,
    )


def _normal_observability_rank(
    H, state_count, normal_matrix=None, dense_svd_limit=256, known_structural_rank=None,
):
    """Use sparse factorizations and nullspace probes for large connected systems."""
    if is_sparse_matrix(H):
        # A large ratio of measurement units can turn a fully restored
        # Jacobian into a numerically singular Gram matrix. Even a cached
        # Gram then needs rebuilding on the equilibrated Jacobian.
        h = clean_sparse_explicit_zeros(H.tocsr())
        live = np.flatnonzero(np.diff(h.indptr))
        if live.size:
            maxima = np.maximum.reduceat(np.abs(h.data), h.indptr[live])
            if np.min(maxima) < 1e-5 * np.max(maxima):
                H = h.astype(np.float64, copy=True)
                _scale_rank_rows_and_columns(H, live, maxima)
                normal_matrix = None
    measurement_count = int(H.shape[0])
    min_deficiency = max(0, state_count - measurement_count)
    full_column_rank_possible = measurement_count >= state_count
    if known_structural_rank is not None and int(known_structural_rank) < state_count:
        full_column_rank_possible = False
    # 若 normal_matrix 未提供且 H 中存在超大有限数（如 >=1e155），直接算 H.T @ H 会平方上溢为 inf；
    # 先做严格保秩的列最大绝对值预缩放 H_sc = H @ D_c（rank(H @ D_c) == rank(H)）消除平方上溢伪缺秩。
    if normal_matrix is None:
        if is_sparse_matrix(H):
            _h_abs_max = float(np.max(np.abs(H.data))) if H.nnz > 0 else 0.0
            _h_all_fin = bool(np.all(np.isfinite(H.data))) if H.nnz > 0 else True
        else:
            _h_arr0 = np.asarray(H, dtype=np.float64)
            _h_all_fin = bool(np.all(np.isfinite(_h_arr0))) if _h_arr0.size > 0 else True
            _h_abs_max = float(np.max(np.abs(_h_arr0))) if (_h_arr0.size > 0 and _h_all_fin) else 0.0
        if _h_all_fin and _h_abs_max > 1.0e140:
            if is_sparse_matrix(H):
                _h_csc0 = H.tocsc(copy=True)
                _col_max0 = np.zeros(state_count, dtype=np.float64)
                if _h_csc0.nnz > 0:
                    _c_ids0 = np.repeat(np.arange(state_count, dtype=np.intp), np.diff(_h_csc0.indptr))
                    np.maximum.at(_col_max0, _c_ids0, np.abs(_h_csc0.data))
                    _c_inv0 = np.where(_col_max0 > 0.0, 1.0 / np.maximum(_col_max0, 1.0e-300), 0.0)
                    _h_csc0.data *= _c_inv0[_c_ids0]
                H = _h_csc0.tocsr()
            else:
                _h_arr1 = np.asarray(H, dtype=np.float64).copy()
                _col_max0 = np.max(np.abs(_h_arr1), axis=0)
                _c_inv0 = np.where(_col_max0 > 0.0, 1.0 / np.maximum(_col_max0, 1.0e-300), 0.0)
                H = _h_arr1 * _c_inv0[None, :]
        gram = H.T @ H
    else:
        gram = normal_matrix
    weak_states: List[Tuple[int, float]] = []

    if is_sparse_matrix(gram):
        diag_values = np.asarray(gram.diagonal(), dtype=np.float64)
    else:
        diag_values = np.asarray(np.diag(gram), dtype=np.float64) if gram.size else np.array([], dtype=np.float64)
    if diag_values.size:
        fin_diag = diag_values[np.isfinite(diag_values)]
        max_diag = float(np.max(fin_diag)) if fin_diag.size else 1.0
        scale = float(np.sqrt(max(max_diag, 0.0))) if np.isfinite(max_diag) else 1.0
    else:
        max_diag = 1.0
        scale = 1.0
    tol = max(H.shape) * np.finfo(float).eps * max(scale, 1.0)
    tol_sq = max(tol * tol, 1e-24)
    # 矩阵列秩的列缩放不变性定理（rank(H) = rank(H * D_c)）：
    # 仅用绝对零门槛 (1e-30) 识别真实零覆盖列；跨能域/多物理量纲（如流体流量 1e14 与压势 1e-3 跨 16 个量级）
    # 必须先构造 Jacobi 双侧对角均衡相关矩阵 G_eq = D_c * G * D_c（对角元恒为 1.0）再做满秩认证，
    # 彻底消除未均衡 max_diag 截断导致的健康压势列假缺秩冤杀。
    abs_zero_diag_tol = 1.0e-30
    has_abs_zero_diag = bool(
        diag_values.size and np.any((~np.isfinite(diag_values)) | (diag_values <= abs_zero_diag_tol))
    )
    has_zero_diag = bool(diag_values.size and np.any((~np.isfinite(diag_values)) | (diag_values <= tol_sq)))
    # 构造列均衡相关矩阵的惰性辅助函数（仅在未均衡快检未通过且无绝对零列时启用）
    def _equilibrated_full_gram():
        if diag_values.size != state_count or has_abs_zero_diag:
            return None
        inv_sqrt_d = 1.0 / np.sqrt(np.maximum(diag_values, abs_zero_diag_tol))
        if is_sparse_matrix(gram):
            g_full = gram.tocsc()
            if _is_strictly_lower_csc(g_full):
                g_full = full_normal_equation_from_lower(g_full).tocsc()
            d_mat = SP_DIAGS(inv_sqrt_d, format="csc")
            return (d_mat @ g_full @ d_mat).tocsc()
        g_arr = np.asarray(gram, dtype=np.float64)
        if g_arr.ndim == 2 and g_arr.shape[0] == g_arr.shape[1] and g_arr.shape[0] > 1:
            if not np.any(np.triu(g_arr, 1)) and np.any(np.tril(g_arr, -1)):
                g_arr = np.tril(g_arr) + np.tril(g_arr, -1).T
        return (inv_sqrt_d[:, None] * g_arr) * inv_sqrt_d[None, :]

    # 大规模稀疏系统前置 O(nnz) 二分图结构秩短路：若存在未匹配列则必然结构缺秩，
    # 直接跳过全部稀疏矩阵分解（CHOLMOD/PARDISO/SuperLU），并复用匹配结果避免下方重复扫描。
    pre_big_unmatched: Optional[np.ndarray] = None
    if (
        full_column_rank_possible
        and not has_abs_zero_diag
        and state_count > dense_svd_limit
        and is_sparse_matrix(H)
        and measurement_count > 0
    ):
        try:
            _H_csc_bm = H.tocsc()
            if _H_csc_bm.nnz > 0:
                if not getattr(_H_csc_bm, "has_canonical_format", True):
                    _H_csc_bm = _H_csc_bm.copy()
                    _H_csc_bm.sum_duplicates()
                _H_csc_bm.eliminate_zeros()
            if _H_csc_bm.nnz > 0:
                _col_m_bm = SP_MAX_BIPARTITE_MATCHING(_H_csc_bm, perm_type="row")
                pre_big_unmatched = np.flatnonzero(_col_m_bm < 0)
                if pre_big_unmatched.size > 0:
                    full_column_rank_possible = False
            else:
                pre_big_unmatched = np.arange(state_count, dtype=np.int64)
                full_column_rank_possible = False
        except Exception:
            pre_big_unmatched = None

    def _verify_grey_sigma_min(solve_fn, tol_ref: float, gram_eq_mat=None) -> bool:
        """在均衡相关阵 G_eq = D_c (H^T W H) D_c 分解上做 3 步随机反迭代验证真实加权最小奇异值，防止无锚定闭环被舍入主元误放行。"""
        try:
            _v_g = np.random.default_rng(17).standard_normal(state_count)
            _v_g /= max(float(np.linalg.norm(_v_g)), 1.0e-300)
            for _ in range(3):
                _v_g = np.asarray(solve_fn(_v_g), dtype=np.float64).ravel()
                _vn_g = float(np.linalg.norm(_v_g))
                if not np.isfinite(_vn_g) or _vn_g <= 0.0:
                    return False
                _v_g /= _vn_g
            # 优先直接基于带权均衡相关阵计算精确 Rayleigh 商 sqrt(v^T G_eq v) = ||W^{1/2} H D_c v|| / ||v||，
            # 与 G_eq 的权重口径完全一致，彻底消除异构权重与无权 ||H x|| 脱节导致的误放行/误拒。
            if gram_eq_mat is not None:
                _gv_g = np.asarray(gram_eq_mat @ _v_g, dtype=np.float64).ravel()
                _rq_g = float(np.dot(_v_g, _gv_g))
                if not np.isfinite(_rq_g) or _rq_g <= 0.0:
                    return False
                _sigma_w = math.sqrt(_rq_g)
                return bool(_sigma_w > max(10.0 * tol_ref, 1.0e-10))
            _inv_sd = 1.0 / np.sqrt(np.maximum(diag_values, abs_zero_diag_tol))
            _x_g = _inv_sd * _v_g
            _h_cn_g = (
                np.sqrt(sparse_col_sq_sum(H))
                if is_sparse_matrix(H)
                else np.linalg.norm(np.asarray(H, dtype=np.float64), axis=0)
            )
            _denom_g = max(float(np.linalg.norm(_h_cn_g * _x_g)), 1.0e-300)
            _hv_g = float(np.linalg.norm(H @ _x_g)) / _denom_g
            return bool(np.isfinite(_hv_g) and _hv_g > max(10.0 * tol_ref, 1.0e-10))
        except Exception:
            return False

    sparse_certified_singular = False
    if full_column_rank_possible and not has_abs_zero_diag and is_sparse_matrix(gram) and CHOLMOD_CHOLESKY is not None:
        try:
            gram_chol = gram.tocsc()
            if _is_strictly_lower_csc(gram_chol):
                gram_chol = full_normal_equation_from_lower(gram_chol).tocsc()
            if not has_zero_diag:
                try:
                    gram_scale_ch = max_diag
                    tol_ch_d = max(H.shape) * np.finfo(float).eps * max(gram_scale_ch, 1.0)
                    chol_fac = CHOLMOD_CHOLESKY(gram_chol)
                    d_fn = getattr(chol_fac, "D", None)
                    if callable(d_fn):
                        d_vals = np.asarray(d_fn(), dtype=np.float64)
                        if d_vals.size == state_count and np.all(np.isfinite(d_vals)) and float(np.min(d_vals)) > tol_ch_d:
                            return state_count, 0, np.array([], dtype=np.float64), weak_states
                    else:
                        return state_count, 0, np.array([], dtype=np.float64), weak_states
                except Exception:
                    pass
            # 未均衡因跨量级量纲未通过时，在单位对角均衡相关阵 G_eq = D_c G D_c 上复核满秩
            gram_eq_ch = _equilibrated_full_gram()
            if gram_eq_ch is not None:
                tol_eq = max(H.shape) * np.finfo(float).eps
                tol_eq_sq = max(1.0e-15, tol_eq * tol_eq)
                try:
                    chol_eq = CHOLMOD_CHOLESKY(gram_eq_ch)
                except Exception as exc_ch:
                    if CholmodNotPositiveDefiniteError is not None and isinstance(exc_ch, CholmodNotPositiveDefiniteError):
                        sparse_certified_singular = True
                    chol_eq = None
                if chol_eq is not None:
                    d_fn_eq = getattr(chol_eq, "D", None)
                    if callable(d_fn_eq):
                        d_vals_eq = np.asarray(d_fn_eq(), dtype=np.float64)
                        if d_vals_eq.size == state_count and np.all(np.isfinite(d_vals_eq)):
                            min_d_eq = float(np.min(d_vals_eq))
                            if min_d_eq > tol_eq:
                                return state_count, 0, np.array([], dtype=np.float64), weak_states
                            if min_d_eq > tol_eq_sq and is_sparse_matrix(H):
                                _ch_bm_ok = (pre_big_unmatched is not None and pre_big_unmatched.size == 0)
                                if not _ch_bm_ok and pre_big_unmatched is None:
                                    H_chk_ch = H.tocsc()
                                    if H_chk_ch.nnz > 0:
                                        if not getattr(H_chk_ch, "has_canonical_format", True):
                                            H_chk_ch = H_chk_ch.copy()
                                            H_chk_ch.sum_duplicates()
                                        H_chk_ch.eliminate_zeros()
                                        _ch_bm_ok = int(np.count_nonzero(SP_MAX_BIPARTITE_MATCHING(H_chk_ch, perm_type="row") < 0)) == 0
                                if _ch_bm_ok and _verify_grey_sigma_min(chol_eq, tol_eq, gram_eq_ch):
                                    return state_count, 0, np.array([], dtype=np.float64), weak_states
                            sparse_certified_singular = True
                    else:
                        return state_count, 0, np.array([], dtype=np.float64), weak_states
        except Exception:
            pass

    if (
        full_column_rank_possible
        and not has_abs_zero_diag
        and not sparse_certified_singular
        and is_sparse_matrix(gram)
        and MKLPardisoFactor is not None
        and _upper_csr_from_symmetric_csr is not None
        and is_mkl_pardiso_available()
        and state_count > dense_svd_limit
    ):
        # Windows / 无 CHOLMOD 环境多线程 MKL PARDISO 稀疏 SPD 满秩认证（严格 try/finally 释放句柄）
        gram_eq_pd = _equilibrated_full_gram()
        if gram_eq_pd is not None:
            tol_eq_pd = max(H.shape) * np.finfo(float).eps
            pd_fac = None
            try:
                g_eq_csr = gram_eq_pd.tocsr()
                if not g_eq_csr.has_canonical_format:
                    g_eq_csr.sum_duplicates()
                if not g_eq_csr.has_sorted_indices:
                    g_eq_csr.sort_indices()
                ia_pd, ja_pd, a_pd, _, _ = _upper_csr_from_symmetric_csr(g_eq_csr, return_aux=False)
                pd_fac = MKLPardisoFactor(state_count, ia_pd, ja_pd)
                try:
                    pd_fac.factorize_inplace(a_pd, damping=0.0)
                except Exception as exc_pd:
                    if MKLPardisoFactorizationError is not None and isinstance(exc_pd, MKLPardisoFactorizationError):
                        sparse_certified_singular = True
                    raise
                if _verify_grey_sigma_min(pd_fac.solve, tol_eq_pd, gram_eq_pd):
                    return state_count, 0, np.array([], dtype=np.float64), weak_states
                sparse_certified_singular = True
            except Exception:
                pass
            finally:
                if pd_fac is not None:
                    try:
                        pd_fac.close()
                    except Exception:
                        pass

    if full_column_rank_possible and not has_abs_zero_diag and not sparse_certified_singular and is_sparse_matrix(gram):
        # SuperLU 兜底（仅当 CHOLMOD 与 PARDISO 均不可用时到达；统一使用对称 MMD_AT_PLUS_A 置换，禁止退回慢 23x 的 COLAMD）
        gram_csc = gram.tocsc()
        if _is_strictly_lower_csc(gram_csc):
            gram_csc = full_normal_equation_from_lower(gram_csc).tocsc()
        if not has_zero_diag:
            gram_scale = max_diag
            tol_lu = max(H.shape) * np.finfo(float).eps * max(gram_scale, 1.0)
            try:
                lu = SP_SPLU(gram_csc, diag_pivot_thresh=0.0, permc_spec="MMD_AT_PLUS_A")
                diag = np.abs(lu.U.diagonal())
                if diag.size == state_count and np.all(np.isfinite(diag)) and float(np.min(diag)) > tol_lu:
                    return state_count, 0, np.array([], dtype=np.float64), weak_states
            except Exception:
                pass
        # Jacobi 双侧对角均衡满秩复核（对角元恒为 1.0）
        gram_eq_lu = _equilibrated_full_gram()
        if gram_eq_lu is not None:
            tol_eq_lu = max(H.shape) * np.finfo(float).eps
            tol_eq_lu_sq = max(1.0e-15, tol_eq_lu * tol_eq_lu)
            try:
                lu_eq = SP_SPLU(gram_eq_lu, diag_pivot_thresh=0.0, permc_spec="MMD_AT_PLUS_A")
                diag_eq = np.abs(lu_eq.U.diagonal())
                if diag_eq.size == state_count and np.all(np.isfinite(diag_eq)):
                    min_u_eq = float(np.min(diag_eq))
                    if min_u_eq > tol_eq_lu:
                        return state_count, 0, np.array([], dtype=np.float64), weak_states
                    if min_u_eq > tol_eq_lu_sq and is_sparse_matrix(H):
                        _eq_match_ok = (pre_big_unmatched is not None and pre_big_unmatched.size == 0)
                        if not _eq_match_ok and pre_big_unmatched is None:
                            H_chk_lu = H.tocsc()
                            if H_chk_lu.nnz > 0:
                                if not getattr(H_chk_lu, "has_canonical_format", True):
                                    H_chk_lu = H_chk_lu.copy()
                                    H_chk_lu.sum_duplicates()
                                H_chk_lu.eliminate_zeros()
                                _eq_match_ok = (
                                    int(np.count_nonzero(SP_MAX_BIPARTITE_MATCHING(H_chk_lu, perm_type="row") < 0)) == 0
                                )
                        if _eq_match_ok and _verify_grey_sigma_min(lu_eq.solve, tol_eq_lu, gram_eq_lu):
                            return state_count, 0, np.array([], dtype=np.float64), weak_states
            except Exception:
                pass
    elif (
        full_column_rank_possible
        and not has_abs_zero_diag
        and not sparse_certified_singular
        and not is_sparse_matrix(gram)
    ):
        if not has_zero_diag:
            chol, info = DPOTRF(gram, lower=True, clean=False, overwrite_a=False)
            if info == 0:
                diag = np.diag(chol)
                if diag.size == state_count and np.all(np.isfinite(diag)) and float(np.min(diag)) > tol:
                    return state_count, 0, np.array([], dtype=np.float64), weak_states
        gram_eq_dense = _equilibrated_full_gram()
        if gram_eq_dense is not None:
            chol_eq, info_eq = DPOTRF(gram_eq_dense, lower=True, clean=False, overwrite_a=False)
            if info_eq == 0:
                diag_eq = np.diag(chol_eq)
                tol_eq_ch = math.sqrt(max(H.shape) * np.finfo(float).eps) * 1.0e-1
                if diag_eq.size == state_count and np.all(np.isfinite(diag_eq)) and float(np.min(diag_eq)) > tol_eq_ch:
                    return state_count, 0, np.array([], dtype=np.float64), weak_states

    # 稀疏结构缺秩筛查中，绝对零列判定也采用绝对零门槛（防止跨 16 量级的正常压势列被 tol_sq 误判为零列）
    zero_diag_detect_tol = min(tol_sq, 1.0e-24) if max_diag <= 1.0e6 else abs_zero_diag_tol
    use_sparse_structural = state_count > dense_svd_limit
    zero_cols_pre = np.empty(0, dtype=np.int64)
    unmatched_cols_pre = np.empty(0, dtype=np.int64)
    if not use_sparse_structural and is_sparse_matrix(H) and diag_values.size:
        zero_cols_pre = np.flatnonzero((~np.isfinite(diag_values)) | (diag_values <= zero_diag_detect_tol))
        if measurement_count > 0:
            try:
                H_csc_pre = H.tocsc()
                if H_csc_pre.nnz > 0:
                    if not getattr(H_csc_pre, "has_canonical_format", True):
                        H_csc_pre = H_csc_pre.copy()
                        H_csc_pre.sum_duplicates()
                    H_csc_pre.eliminate_zeros()
                if H_csc_pre.nnz > 0:
                    col_match_pre = SP_MAX_BIPARTITE_MATCHING(H_csc_pre, perm_type="row")
                    unmatched_cols_pre = np.flatnonzero(col_match_pre < 0)
            except Exception:
                unmatched_cols_pre = np.empty(0, dtype=np.int64)
        # 小规模稀疏系统若存在明确结构零覆盖或二分图未匹配列，进入稀疏路径（仅冻结全零列，
        # 非零未匹配列完整保留于块反迭代，以 |Z| + num_null_dim 精确分解且绝不重复计秩）
        if zero_cols_pre.size > 0 or unmatched_cols_pre.size > 0:
            use_sparse_structural = True

    if use_sparse_structural:
        # 稀疏结构缺秩快速路径：先用对角线定位零覆盖盲区，再用二分图最大匹配 O(nnz) 精准找出所有结构未匹配状态列。
        if is_sparse_matrix(gram):
            diag_values = np.asarray(gram.diagonal(), dtype=np.float64)
        else:
            diag_values = np.asarray(np.diag(gram), dtype=np.float64) if gram.size else np.array([], dtype=np.float64)
        if diag_values.size:
            if state_count > dense_svd_limit:
                zero_cols = np.flatnonzero((~np.isfinite(diag_values)) | (diag_values <= zero_diag_detect_tol))
                if pre_big_unmatched is not None:
                    unmatched_cols = pre_big_unmatched
                else:
                    unmatched_cols = np.empty(0, dtype=np.int64)
                    if is_sparse_matrix(H) and measurement_count > 0:
                        try:
                            H_csc = H.tocsc()
                            if H_csc.nnz > 0:
                                if not getattr(H_csc, "has_canonical_format", True):
                                    H_csc = H_csc.copy()
                                    H_csc.sum_duplicates()
                                H_csc.eliminate_zeros()
                            if H_csc.nnz > 0:
                                col_match = SP_MAX_BIPARTITE_MATCHING(H_csc, perm_type="row")
                                unmatched_cols = np.flatnonzero(col_match < 0)
                        except Exception:
                            unmatched_cols = np.empty(0, dtype=np.int64)
            else:
                zero_cols = zero_cols_pre
                unmatched_cols = unmatched_cols_pre
            # 向量化保序合并全部结构零覆盖列与二分图未匹配列，取消 4096 截断以消除超大规模盲区 O(n^2) 循环修补
            zero_mask = np.zeros(diag_values.size, dtype=bool)
            seen_mask = np.zeros(diag_values.size, dtype=bool)
            cand_parts: List[np.ndarray] = []
            if zero_cols.size > 0:
                z_arr = np.asarray(zero_cols, dtype=np.int64)
                zero_mask[z_arr] = True
                seen_mask[z_arr] = True
                cand_parts.append(z_arr)
            if unmatched_cols.size > 0:
                u_arr = np.asarray(unmatched_cols, dtype=np.int64)
                u_new = u_arr[~seen_mask[u_arr]]
                if u_new.size > 0:
                    seen_mask[u_new] = True
                    cand_parts.append(u_new)
            weak_arr = (
                cand_parts[0]
                if len(cand_parts) == 1
                else (np.concatenate(cand_parts) if cand_parts else np.empty(0, dtype=np.int64))
            )
            weak_states = []
            num_null_dim = 0
            # 当结构缺秩列不足 10 个时，采用块位移反迭代（Block Inverse Iteration）在单位对角均衡相关阵
            # (G_eq + shift * I) 上提取非零子空间真实数值右零空间：
            # 严禁冻结非零的二分图未匹配列（仅冻结严格全零列 zero_mask），使 nullity(H) = |Z| + nullity(H_{:, ~Z})
            # 严格成立且绝不与结构未匹配列重复叠加计数。
            if weak_arr.size < 10:
                _pd_ns_fac = None
                try:
                    _g_ns = None
                    if (not has_abs_zero_diag) and (not np.any(zero_mask)):
                        _g_ns = _equilibrated_full_gram()
                    elif diag_values.size == state_count:
                        # 仅冻结严格全零列 zero_mask（行列解耦、对角置 1.0），保留全部非零列（含非零未匹配列）参与均衡探测
                        _act_d = (~zero_mask) & np.isfinite(diag_values) & (diag_values > abs_zero_diag_tol)
                        if int(np.count_nonzero(_act_d)) > 1:
                            _inv_s_ns = np.where(_act_d, 1.0 / np.sqrt(np.maximum(diag_values, abs_zero_diag_tol)), 0.0)
                            if is_sparse_matrix(gram):
                                _g_f = gram.tocsc()
                                if _is_strictly_lower_csc(_g_f):
                                    _g_f = full_normal_equation_from_lower(_g_f).tocsc()
                                _d_m = SP_DIAGS(_inv_s_ns, format="csc")
                                _g_ns = (_d_m @ _g_f @ _d_m + SP_DIAGS(np.where(_act_d, 0.0, 1.0), format="csc")).tocsc()
                            else:
                                _g_a = np.asarray(gram, dtype=np.float64)
                                if _g_a.ndim == 2 and _g_a.shape[0] == _g_a.shape[1] and _g_a.shape[0] > 1:
                                    if not np.any(np.triu(_g_a, 1)) and np.any(np.tril(_g_a, -1)):
                                        _g_a = np.tril(_g_a) + np.tril(_g_a, -1).T
                                _g_ns = (_inv_s_ns[:, None] * _g_a) * _inv_s_ns[None, :] + np.diag(np.where(_act_d, 0.0, 1.0))
                    if _g_ns is not None:
                        _solve_blk = None
                        if is_sparse_matrix(_g_ns):
                            for _ns_shift in (1.0e-12, 1.0e-10):
                                _A_ns = (_g_ns + SP_DIAGS(np.full(state_count, _ns_shift, dtype=np.float64), format="csc")).tocsc()
                                if CHOLMOD_CHOLESKY is not None:
                                    try:
                                        _fac_ns = CHOLMOD_CHOLESKY(_A_ns)
                                        _solve_blk = _fac_ns
                                        break
                                    except Exception:
                                        _solve_blk = None
                                if (
                                    _solve_blk is None
                                    and MKLPardisoFactor is not None
                                    and _upper_csr_from_symmetric_csr is not None
                                    and is_mkl_pardiso_available()
                                ):
                                    _cand_pd = None
                                    try:
                                        _a_ns_csr = _A_ns.tocsr()
                                        if not _a_ns_csr.has_canonical_format:
                                            _a_ns_csr.sum_duplicates()
                                        if not _a_ns_csr.has_sorted_indices:
                                            _a_ns_csr.sort_indices()
                                        _ia_ns, _ja_ns, _a_ns, _, _ = _upper_csr_from_symmetric_csr(_a_ns_csr, return_aux=False)
                                        _cand_pd = MKLPardisoFactor(state_count, _ia_ns, _ja_ns)
                                        _cand_pd.factorize_inplace(_a_ns, damping=0.0)
                                        _pd_ns_fac = _cand_pd
                                        _solve_blk = _cand_pd.solve
                                        break
                                    except Exception:
                                        if _cand_pd is not None:
                                            try:
                                                _cand_pd.close()
                                            except Exception:
                                                pass
                                        _solve_blk = None
                                if _solve_blk is None:
                                    try:
                                        _lu_ns = SP_SPLU(_A_ns, diag_pivot_thresh=0.0, permc_spec="MMD_AT_PLUS_A")
                                        _solve_blk = _lu_ns.solve
                                        break
                                    except Exception:
                                        _solve_blk = None
                        else:
                            _g_dense = np.asarray(_g_ns, dtype=np.float64)
                            for _ns_shift in (1.0e-12, 1.0e-10, 1.0e-8):
                                _A_d = _g_dense + _ns_shift * np.eye(state_count, dtype=np.float64)
                                try:
                                    _cf_ns = CHO_FACTOR(_A_d, lower=True, check_finite=False)
                                    _solve_blk = lambda rhs, _cf=_cf_ns: CHO_SOLVE(_cf, rhs, check_finite=False)
                                    break
                                except Exception:
                                    try:
                                        _luf_ns = LU_FACTOR(_A_d, check_finite=False)
                                        _solve_blk = lambda rhs, _lf=_luf_ns: LU_SOLVE(_lf, rhs, check_finite=False)
                                        break
                                    except Exception:
                                        _solve_blk = None
                        _n_rem_blk = int(state_count - np.count_nonzero(zero_mask))
                        if _solve_blk is not None and _n_rem_blk > 0:
                            _unmatched_nz_cnt = int(np.count_nonzero(seen_mask & (~zero_mask)))
                            _k_blk = min(max(6, _unmatched_nz_cnt + 4), 16, _n_rem_blk)
                            _rng_ns = np.random.default_rng(0)
                            _U_blk = _rng_ns.standard_normal((state_count, _k_blk))
                            if np.any(zero_mask):
                                _U_blk[zero_mask, :] = 0.0
                            _U_blk, _ = np.linalg.qr(_U_blk, mode="reduced")
                            _ok_blk = True
                            for _ in range(4):
                                _U_next = np.empty_like(_U_blk)
                                for _jc in range(_k_blk):
                                    _U_next[:, _jc] = np.asarray(_solve_blk(_U_blk[:, _jc]), dtype=np.float64).ravel()
                                if not np.all(np.isfinite(_U_next)):
                                    _ok_blk = False
                                    break
                                if np.any(zero_mask):
                                    _U_next[zero_mask, :] = 0.0
                                _U_blk, _ = np.linalg.qr(_U_next, mode="reduced")
                            if _ok_blk and np.all(np.isfinite(_U_blk)):
                                _GU = _g_ns @ _U_blk
                                _B_proj = 0.5 * ((_U_blk.T @ _GU) + (_U_blk.T @ _GU).T)
                                _evals, _evecs = np.linalg.eigh(_B_proj)
                                _V_ritz = _U_blk @ _evecs
                                _null_vecs: List[np.ndarray] = []
                                _null_lam_tol = min(1.0e-10, max(1.0e-12, 100.0 * (max(H.shape) * np.finfo(float).eps) ** 2))
                                for _ei in range(_k_blk):
                                    _lam_i = float(_evals[_ei])
                                    if np.isfinite(_lam_i) and (-_null_lam_tol <= _lam_i <= _null_lam_tol):
                                        _vi = _V_ritz[:, _ei]
                                        if np.all(np.isfinite(_vi)) and float(np.max(np.abs(_vi))) > 0.0:
                                            _null_vecs.append(_vi)
                                num_null_dim = len(_null_vecs)
                                if _null_vecs:
                                    # 先保留已检出的结构零/未匹配列（与下方统一采用 (0, 1] 归一化右零空间得分，杜绝口径分裂），
                                    # 再按轮转从每个独立零空间向量提取代表状态，避免小岛淹没大岛
                                    _ws_out: List[Tuple[int, float]] = []
                                    if weak_arr.size > 0:
                                        _nz_diag_blk = diag_values[np.isfinite(diag_values) & (diag_values > 1.0e-12)]
                                        _diag_ref_blk = max(float(np.median(_nz_diag_blk)) if _nz_diag_blk.size > 0 else 1.0, 1.0e-12)
                                        _d_sub_blk = np.where(np.isfinite(diag_values[weak_arr]), np.maximum(diag_values[weak_arr], 0.0), 0.0)
                                        _sc_blk = 1.0 / (1.0 + (_d_sub_blk / _diag_ref_blk))
                                        if zero_cols.size > 0:
                                            _sc_blk = np.where(np.isin(weak_arr, zero_cols), 1.0, _sc_blk)
                                        if unmatched_cols.size > 0:
                                            _sc_blk = np.where(np.isin(weak_arr, unmatched_cols), np.maximum(_sc_blk, 0.95), _sc_blk)
                                        _ws_out = list(zip(weak_arr.tolist(), _sc_blk.tolist()))
                                    _used_ws = {int(c) for c in weak_arr.tolist()}
                                    _per_vec_ords: List[List[Tuple[int, float]]] = []
                                    for _vi in _null_vecs:
                                        _mv = float(np.max(np.abs(_vi)))
                                        _sp = np.flatnonzero(np.abs(_vi) >= 0.1 * _mv)
                                        _od = _sp[np.argsort(-np.abs(_vi[_sp]))][:10]
                                        _per_vec_ords.append([(int(idx), float(abs(_vi[idx]))) for idx in _od.tolist()])
                                    _max_pick = max(10, len(_ws_out) + num_null_dim)
                                    for _round_i in range(10):
                                        if len(_ws_out) >= _max_pick:
                                            break
                                        _prog = False
                                        for _lst_v in _per_vec_ords:
                                            if _round_i < len(_lst_v):
                                                _ci, _si = _lst_v[_round_i]
                                                if _ci not in _used_ws:
                                                    _used_ws.add(_ci)
                                                    _ws_out.append((_ci, _si))
                                                    _prog = True
                                                    if len(_ws_out) >= _max_pick:
                                                        break
                                        if not _prog:
                                            break
                                    weak_states = _ws_out
                except Exception:
                    weak_states = []
                finally:
                    if _pd_ns_fac is not None:
                        try:
                            _pd_ns_fac.close()
                        except Exception:
                            pass
            if not weak_states:
                if weak_arr.size < 10 and state_count > dense_svd_limit:
                    extra_top = np.argsort(diag_values)[: min(10 + int(weak_arr.size), diag_values.size)]
                    extra_new = extra_top[~seen_mask[extra_top]][: max(0, 10 - int(weak_arr.size))]
                    if extra_new.size > 0:
                        weak_arr = np.concatenate((weak_arr, extra_new.astype(np.int64, copy=False)))
                # 统一 weak_states 数学契约与稠密 SVD 分支一致：第 2 项为右零空间显著度得分 in (0, 1]，
                # 越缺秩越大（精确零列严格为 1.0，健康大对角列趋近 0.0），杜绝稀疏回退分支语义倒置
                if weak_arr.size > 0:
                    _nz_diag_all = diag_values[np.isfinite(diag_values) & (diag_values > 1.0e-12)]
                    _diag_ref_ws = float(np.median(_nz_diag_all)) if _nz_diag_all.size > 0 else 1.0
                    _diag_ref_ws = max(_diag_ref_ws, 1.0e-12)
                    _d_sub = np.where(np.isfinite(diag_values[weak_arr]), np.maximum(diag_values[weak_arr], 0.0), 0.0)
                    _ws_scores = 1.0 / (1.0 + (_d_sub / _diag_ref_ws))
                    if zero_cols.size > 0:
                        _ws_scores = np.where(np.isin(weak_arr, zero_cols), 1.0, _ws_scores)
                    if unmatched_cols.size > 0:
                        _ws_scores = np.where(np.isin(weak_arr, unmatched_cols), np.maximum(_ws_scores, 0.95), _ws_scores)
                    weak_states = list(zip(weak_arr.tolist(), _ws_scores.tolist()))
                else:
                    weak_states = []
            _struct_def_cols = int(np.union1d(zero_cols, unmatched_cols).size) if (zero_cols.size or unmatched_cols.size) else 0
            # num_null_dim 为完整非零列子空间（含非零未匹配列）的数值零空间维数，
            # 故精确分解为 |zero_cols| + num_null_dim，并与结构缺秩下界 _struct_def_cols 取 max，杜绝重复计秩
            deficiency = max(
                1,
                _struct_def_cols,
                int(zero_cols.size) + int(num_null_dim),
                min_deficiency,
            )
            # A finite set of probe vectors only supplies a lower bound when
            # all of them lie in the nullspace. Matching can miss further
            # numerical dependencies even if it already found many holes.
            if is_sparse_matrix(H) and state_count > dense_svd_limit and (
                num_null_dim >= 6 or unmatched_cols.size >= 10
            ):
                # Near dependence can exhaust all inverse probes after the
                # Gram product squares the condition number. Check the
                # original sparse design before reporting a rank loss.
                if not _struct_def_cols and full_column_rank_possible:
                    from .se_band_qr import ordered_band_qr, local_left_inverse_certifies
                    try:
                        if ordered_band_qr(H) is not None or local_left_inverse_certifies(H):
                            return state_count, 0, np.empty(0), []
                    except (ArithmeticError, np.linalg.LinAlgError):
                        pass
                free = _sparse_echelon_deficiency(H)
                if free is not None and free.size > deficiency:
                    deficiency = int(free.size)
                    weak_states = [(int(j), 1.0 if zero_mask[j] else 0.95) for j in free]
        else:
            deficiency = state_count
        return max(0, state_count - deficiency), deficiency, np.array([], dtype=np.float64), weak_states

    return _dense_observability_rank(H)


def unanchored_voltage_island_state_indices(
    H,
    voltage_cols: Sequence[int],
    anchored_voltage_cols: Sequence[int],
) -> List[int]:
    """O(nnz) 检测量测图中不含任何电压量测锚点的纯功率孤立连通分量，每岛返回 1 个代表电压状态列。

    在直流或混合网络高比例缺测/盲区下，若干节点可能仅通过支路功率量测互连而缺失任何绝对电压量测，
    导致正规矩阵在整体电压标度方向高度病态。对每个 ``size >= 2`` 的无电压锚定连通分量补 1 条
    低权重伪电压量测即可从物理根源消除缩放奇异性。
    """
    v_cols = np.asarray(voltage_cols, dtype=np.int64).ravel()
    n_v = int(v_cols.size)
    if n_v < 2 or H is None or not is_sparse_matrix(H):
        return []
    H_csr = H if getattr(H, "format", None) == "csr" else H.tocsr()
    if H_csr.nnz == 0:
        return []
    if not getattr(H_csr, "has_canonical_format", True):
        H_csr = H_csr.copy()
        H_csr.sum_duplicates()
    if H_csr.nnz == 0:
        return []
    contiguous = bool(np.array_equal(v_cols, np.arange(n_v, dtype=np.int64)))
    nz_data = np.abs(H_csr.data) > 0.0
    if contiguous:
        mask = (H_csr.indices < n_v) & nz_data
        if not np.any(mask):
            return []
        row_nnz = np.diff(H_csr.indptr).astype(np.int64, copy=False)
        entry_rows = np.repeat(np.arange(H_csr.shape[0], dtype=np.int64), row_nnz)
        v_rows = entry_rows[mask]
        v_local = H_csr.indices[mask].astype(np.int64, copy=False)
    else:
        n_total = int(H_csr.shape[1])
        col_map = np.full(n_total, -1, dtype=np.int64)
        col_map[v_cols] = np.arange(n_v, dtype=np.int64)
        mapped = col_map[H_csr.indices]
        mask = (mapped >= 0) & nz_data
        if not np.any(mask):
            return []
        row_nnz = np.diff(H_csr.indptr).astype(np.int64, copy=False)
        entry_rows = np.repeat(np.arange(H_csr.shape[0], dtype=np.int64), row_nnz)
        v_rows = entry_rows[mask]
        v_local = mapped[mask]

    # 对每行多电压非零元，将首列与同行其余电压列连成星形边，O(nnz) 等价于完整团连通性
    nnz_by_row = np.bincount(v_rows, minlength=H_csr.shape[0])
    starts = np.empty(H_csr.shape[0] + 1, dtype=np.int64)
    starts[0] = 0
    np.cumsum(nnz_by_row, out=starts[1:])
    pos = np.arange(v_local.size, dtype=np.int64)
    first_pos = starts[v_rows]
    nonfirst = pos > first_pos
    if not np.any(nonfirst):
        return []
    edge_u = v_local[first_pos[nonfirst]]
    edge_v = v_local[nonfirst]
    adj = SP_CSR_MATRIX(
        (np.ones(edge_u.size, dtype=np.int8), (edge_u, edge_v)),
        shape=(n_v, n_v),
    )
    n_comp, labels = SP_CONNECTED_COMPONENTS(adj, directed=False, return_labels=True)
    comp_sizes = np.bincount(labels, minlength=n_comp)
    anchored_mask = np.zeros(n_comp, dtype=bool)
    anch = np.asarray(anchored_voltage_cols, dtype=np.int64).ravel()
    if anch.size:
        if contiguous:
            valid_a = anch[(anch >= 0) & (anch < n_v)]
            if valid_a.size:
                anchored_mask[labels[valid_a]] = True
        else:
            valid_a = col_map[anch[(anch >= 0) & (anch < col_map.size)]]
            valid_a = valid_a[valid_a >= 0]
            if valid_a.size:
                anchored_mask[labels[valid_a]] = True
    bad_comps = np.flatnonzero((comp_sizes >= 2) & (~anchored_mask))
    if bad_comps.size == 0:
        return []
    # 每个无电压锚定孤岛取最小状态列作为确定性代表
    order = np.argsort(labels, kind="mergesort")
    sorted_labels = labels[order]
    first_idx = np.searchsorted(sorted_labels, bad_comps)
    rep_local = order[first_idx]
    return [int(v_cols[i]) for i in rep_local.tolist()]


def unanchored_potential_island_state_indices(
    H,
    n_potential: int,
    *,
    base_passive_flow: Optional[int] = None,
    base_thermal: Optional[int] = None,
    tol: float = 1.0e-8,
) -> List[int]:
    """O(nnz) 检测流体量测图中缺少绝对势能锚定的零行和连通分量，每岛返回 1 个代表势能状态列。

    数学原理：
    - 若某连通压势分量 C 上所有触及它的有效量测行均满足 |sum_{j in C} H_{ij}| <= tol * sum |H_{ij}|
      （如仅含压差/流量/流量平衡的闭环三角形或受控隔离岛），则常数平移向量 1_C 恒在零空间 (H * 1_C = 0)，
      即使二分图最大匹配呈结构满匹配，代数上仍严格缺 1 秩；
    - 在混合列式中，仅出现于自身 PIPE_LAW 行的自由被动管段流量列（col_nnz == 1）消元后对势能提供零信息，
      必须先将其对应单条 PIPE_LAW 行从势能约束图中剔除，避免自由桥接管产生假连通。
    """
    n_pot = int(n_potential)
    if n_pot <= 0 or H is None:
        return []
    if is_sparse_matrix(H):
        H_csr = H if getattr(H, "format", None) == "csr" else H.tocsr()
        if not getattr(H_csr, "has_canonical_format", True):
            H_csr = H_csr.copy()
            H_csr.sum_duplicates()
            H_csr.eliminate_zeros()
    else:
        H_csr = SP_CSR_MATRIX(np.asarray(H, dtype=np.float64))
        H_csr.eliminate_zeros()
    m, n_cols = int(H_csr.shape[0]), int(H_csr.shape[1])
    if m <= 0 or n_cols < n_pot or H_csr.nnz == 0:
        return []

    skip_rows = np.zeros(m, dtype=bool)
    if (
        base_passive_flow is not None
        and base_thermal is not None
        and int(base_passive_flow) >= n_pot
        and int(base_thermal) > int(base_passive_flow)
        and int(base_thermal) <= n_cols
    ):
        bpf = int(base_passive_flow)
        bth = int(base_thermal)
        H_csc = H_csr.tocsc()
        if H_csc.nnz > 0:
            H_csc.eliminate_zeros()
        col_nnz = np.diff(H_csc.indptr)
        free_pf_rel = np.flatnonzero(col_nnz[bpf:bth] == 1)
        if free_pf_rel.size > 0:
            free_pf_cols = bpf + free_pf_rel
            free_rows = H_csc.indices[H_csc.indptr[free_pf_cols]]
            skip_rows[free_rows] = True

    row_nnz = np.diff(H_csr.indptr).astype(np.int64, copy=False)
    entry_rows = np.repeat(np.arange(m, dtype=np.int64), row_nnz)
    nz_mask = (
        (H_csr.indices < n_pot)
        & (np.abs(H_csr.data) > 0.0)
        & (~skip_rows[entry_rows])
    )
    if not np.any(nz_mask):
        return []

    p_rows = entry_rows[nz_mask]
    p_cols = H_csr.indices[nz_mask].astype(np.int64, copy=False)
    p_vals = np.asarray(H_csr.data[nz_mask], dtype=np.float64)

    # 星形边构造势能约束连通图
    nnz_by_row = np.bincount(p_rows, minlength=m)
    starts = np.empty(m + 1, dtype=np.int64)
    starts[0] = 0
    np.cumsum(nnz_by_row, out=starts[1:])
    pos = np.arange(p_cols.size, dtype=np.int64)
    first_pos = starts[p_rows]
    nonfirst = pos > first_pos
    if np.any(nonfirst):
        edge_u = p_cols[first_pos[nonfirst]]
        edge_v = p_cols[nonfirst]
        adj = SP_CSR_MATRIX(
            (np.ones(edge_u.size, dtype=np.int8), (edge_u, edge_v)),
            shape=(n_pot, n_pot),
        )
        n_comp, labels = SP_CONNECTED_COMPONENTS(adj, directed=False, return_labels=True)
    else:
        n_comp = n_pot
        labels = np.arange(n_pot, dtype=np.int64)

    touched_comp = np.zeros(n_comp, dtype=bool)
    touched_comp[labels[p_cols]] = True
    anchored_comp = np.zeros(n_comp, dtype=bool)
    pair_rows = np.flatnonzero(nnz_by_row == 2)
    multi_rows = np.flatnonzero(nnz_by_row >= 3)
    # 含多端势能行（nnz >= 3）的连通分量不可因单点行直接标死整分量：
    # 单点行只能锚定自身及其二元边连通子块，避免同分量内通过多端行相连的自由子岛被漏判。
    comp_has_multi = np.zeros(n_comp, dtype=bool)
    if multi_rows.size > 0:
        for r_m in multi_rows.tolist():
            s0_m = int(starts[r_m])
            comp_has_multi[int(labels[int(p_cols[s0_m])])] = True
    single_anchored_nodes = np.zeros(n_pot, dtype=bool)
    # 1) 严格单势能列非零行（nnz == 1，如压力/电压单点量测）
    single_rows = nnz_by_row == 1
    if np.any(single_rows):
        single_entries = single_rows[p_rows]
        if np.any(single_entries):
            s_cols = p_cols[single_entries]
            if multi_rows.size == 0:
                anchored_comp[labels[s_cols]] = True
            else:
                s_comps = labels[s_cols]
                no_multi_mask = ~comp_has_multi[s_comps]
                if np.any(no_multi_mask):
                    anchored_comp[s_comps[no_multi_mask]] = True
                if np.any(~no_multi_mask):
                    single_anchored_nodes[s_cols[~no_multi_mask]] = True

    # 2) 二元势能约束行（nnz == 2，形如 a*p_u + b*p_v = z，即齐次关系 p_v = (-a/b)*p_u）：
    #    仅非单位比例树枝/桥边仍存在 1 维缩放零空间，不得视为锚定！
    #    沿连通分量执行 O(V+E) BFS 传播齐次缩放因子 scale，仅当检测到环路增益乘积 != 1，
    #    或存在多端行（nnz >= 3）在传播缩放矢量下非零和时，才认定该分量被数学锚定。
    need_gain_check = np.any(touched_comp & (~anchored_comp)) and (pair_rows.size > 0 or multi_rows.size > 0)
    if need_gain_check:
        # 对含非单位比例二元行或三元及以上行的未锚定分量执行精确齐次零空间检验
        pair_adj: Dict[int, List[Tuple[int, float]]] = {}
        ratio_tol = max(float(tol), 1.0e-9)
        for r_i in pair_rows.tolist():
            s0 = int(starts[r_i])
            u_c = int(p_cols[s0])
            v_c = int(p_cols[s0 + 1])
            if anchored_comp[int(labels[u_c])]:
                continue
            a_v = float(p_vals[s0])
            b_v = float(p_vals[s0 + 1])
            if abs(a_v) <= 0.0 or abs(b_v) <= 0.0:
                continue
            r_uv = -a_v / b_v
            r_vu = -b_v / a_v
            pair_adj.setdefault(u_c, []).append((v_c, r_uv))
            pair_adj.setdefault(v_c, []).append((u_c, r_vu))
        node_scale = np.ones(n_pot, dtype=np.float64)
        sub_id = np.full(n_pot, -1, dtype=np.int64)
        visited = np.zeros(n_pot, dtype=bool)
        next_sub = 0
        anchored_sub_set: set = set()
        for start_node in pair_adj.keys():
            if visited[start_node]:
                continue
            comp_id = int(labels[start_node])
            if anchored_comp[comp_id]:
                continue
            cur_sub = next_sub
            next_sub += 1
            visited[start_node] = True
            sub_id[start_node] = cur_sub
            node_scale[start_node] = 1.0
            queue = [start_node]
            q_head = 0
            loop_anchored = bool(single_anchored_nodes[start_node])
            while q_head < len(queue):
                cur_n = queue[q_head]
                q_head += 1
                sc_cur = float(node_scale[cur_n])
                for nb_n, r_edge in pair_adj.get(cur_n, ()):
                    sc_exp = sc_cur * r_edge
                    if not visited[nb_n]:
                        visited[nb_n] = True
                        sub_id[nb_n] = cur_sub
                        node_scale[nb_n] = sc_exp
                        if single_anchored_nodes[nb_n]:
                            loop_anchored = True
                        queue.append(nb_n)
                    elif not loop_anchored:
                        sc_prev = float(node_scale[nb_n])
                        if (
                            not (math.isfinite(sc_exp) and math.isfinite(sc_prev))
                            or abs(sc_prev - sc_exp) > ratio_tol * max(abs(sc_prev), abs(sc_exp), 1.0e-300)
                        ):
                            loop_anchored = True
            if loop_anchored:
                anchored_sub_set.add(cur_sub)
        # 未落入 pair_adj 的孤立节点各自成为独立超级节点（避免与其它子块共享未对齐的 1.0 尺度基准）
        if multi_rows.size > 0:
            for r_i in multi_rows.tolist():
                s0 = int(starts[r_i])
                s1 = int(starts[r_i + 1])
                for c_u in p_cols[s0:s1].tolist():
                    if sub_id[int(c_u)] < 0:
                        sub_id[int(c_u)] = next_sub
                        if single_anchored_nodes[int(c_u)]:
                            anchored_sub_set.add(next_sub)
                        next_sub += 1
        # 对属于未锚定分量但未覆盖于 pair_adj / multi_rows 的其余活跃节点也分配独立超级节点，确保分量内所有节点均有 super_root
        if next_sub > 0:
            for cn_all in np.flatnonzero((sub_id < 0) & touched_comp[labels] & (~anchored_comp[labels])).tolist():
                sub_id[int(cn_all)] = next_sub
                if single_anchored_nodes[int(cn_all)]:
                    anchored_sub_set.add(next_sub)
                next_sub += 1
        anchored_sub = np.zeros(next_sub, dtype=bool)
        if anchored_sub_set:
            for sb_a in anchored_sub_set:
                if 0 <= sb_a < next_sub:
                    anchored_sub[sb_a] = True
        super_scale = np.ones(next_sub, dtype=np.float64)
        super_root = np.arange(next_sub, dtype=np.int64)
        anchored_root = anchored_sub.copy()
        if multi_rows.size > 0 and next_sub > 0:
            # 超级节点归约检验：将多端势能行归约到 pair_adj 子块超级节点空间，锚定仅作用于对应超级节点/超级根
            super_adj: Dict[int, List[Tuple[int, float]]] = {}
            super_comp: Dict[int, int] = {}
            super_multi_rows: List[Tuple[int, List[Tuple[int, float]], float]] = []
            for r_i in multi_rows.tolist():
                s0 = int(starts[r_i])
                s1 = int(starts[r_i + 1])
                cols_r = p_cols[s0:s1]
                comp_id = int(labels[int(cols_r[0])])
                if anchored_comp[comp_id]:
                    continue
                vals_r = p_vals[s0:s1]
                sc_r = node_scale[cols_r]
                agg_c: Dict[int, float] = {}
                agg_abs = 0.0
                for c_u, v_u, s_u in zip(cols_r.tolist(), vals_r.tolist(), sc_r.tolist()):
                    sb = int(sub_id[int(c_u)])
                    super_comp[sb] = comp_id
                    term = float(v_u) * float(s_u)
                    agg_c[sb] = agg_c.get(sb, 0.0) + term
                    agg_abs += abs(term)
                if agg_abs <= 0.0:
                    continue
                nz_terms = [(sb, cv) for sb, cv in agg_c.items() if abs(cv) > float(tol) * agg_abs]
                if len(nz_terms) == 1:
                    anchored_sub[int(nz_terms[0][0])] = True
                elif len(nz_terms) == 2:
                    (sb1, c1), (sb2, c2) = nz_terms
                    super_adj.setdefault(sb1, []).append((sb2, -c1 / c2))
                    super_adj.setdefault(sb2, []).append((sb1, -c2 / c1))
                elif len(nz_terms) >= 3:
                    super_multi_rows.append((comp_id, nz_terms, agg_abs))
            # 对二超级节点桥接边执行超级 BFS 环路增益校验与跨块尺码对齐（严禁因单超级分量锚定而误标整连通分量）
            super_vis = np.zeros(next_sub, dtype=bool)
            anchored_root = anchored_sub.copy()
            for s_start in super_adj.keys():
                if super_vis[s_start]:
                    continue
                cid_s = super_comp.get(s_start, -1)
                if cid_s >= 0 and anchored_comp[cid_s]:
                    continue
                super_vis[s_start] = True
                super_scale[s_start] = 1.0
                super_root[s_start] = s_start
                s_q = [s_start]
                sq_h = 0
                s_loop = bool(anchored_sub[s_start])
                while sq_h < len(s_q):
                    cur_s = s_q[sq_h]
                    sq_h += 1
                    sc_cs = float(super_scale[cur_s])
                    for nb_s, r_s in super_adj.get(cur_s, ()):
                        sc_es = sc_cs * r_s
                        if not super_vis[nb_s]:
                            super_vis[nb_s] = True
                            super_scale[nb_s] = sc_es
                            super_root[nb_s] = s_start
                            if anchored_sub[nb_s]:
                                s_loop = True
                            s_q.append(nb_s)
                        elif not s_loop:
                            sc_ps = float(super_scale[nb_s])
                            if (
                                not (math.isfinite(sc_es) and math.isfinite(sc_ps))
                                or abs(sc_ps - sc_es) > ratio_tol * max(abs(sc_ps), abs(sc_es), 1.0e-300)
                            ):
                                s_loop = True
                if s_loop:
                    anchored_root[s_start] = True
                    for sb_q in s_q:
                        anchored_sub[sb_q] = True
            # 沿 super_root 汇总子块锚定态
            for sb_i in range(next_sub):
                if anchored_sub[sb_i]:
                    anchored_root[int(super_root[sb_i])] = True
            comp_multi_rows: Dict[int, List[Dict[int, float]]] = {}
            for cid_m, nz_terms, _ in super_multi_rows:
                if anchored_comp[cid_m]:
                    continue
                # 将多端行进一步归约到超级连通分量根节点空间 super_root
                root_coeffs: Dict[int, float] = {}
                root_abs = 0.0
                for sb, cv in nz_terms:
                    rt = int(super_root[sb])
                    term_r = float(cv) * float(super_scale[sb])
                    root_coeffs[rt] = root_coeffs.get(rt, 0.0) + term_r
                    root_abs += abs(term_r)
                if root_abs <= 0.0:
                    continue
                nz_roots = {rt: val for rt, val in root_coeffs.items() if abs(val) > float(tol) * root_abs}
                if nz_roots:
                    comp_multi_rows.setdefault(cid_m, []).append(nz_roots)
            # 在压缩超级根空间迭代剔除已锚定根（α_rt=0）并检验残余自由根齐次方程组 A_free * α_free = 0 精确右零空间：
            # 无论欠定 (m_r < k_r) 还是部分满秩，均通过 SVD 右零空间列支撑识别被唯一锁死的超级根并按独立自由度选代表。
            comp_selected_free_roots: Dict[int, set] = {}
            comp_constrained_roots: Dict[int, set] = {}
            for cid_m, row_dicts in comp_multi_rows.items():
                if anchored_comp[cid_m]:
                    continue
                changed = True
                while changed:
                    changed = False
                    for rd in row_dicts:
                        free_items = [(rt, val) for rt, val in rd.items() if not anchored_root[rt]]
                        if len(free_items) == 1:
                            anchored_root[int(free_items[0][0])] = True
                            changed = True
                free_rows = [
                    {rt: val for rt, val in rd.items() if not anchored_root[rt]}
                    for rd in row_dicts
                ]
                free_rows = [rd for rd in free_rows if rd]
                free_roots = sorted({rt for rd in free_rows for rt in rd.keys()})
                k_r = len(free_roots)
                m_r = len(free_rows)
                if k_r > 0 and m_r > 0 and k_r <= 256:
                    r_map = {rt: idx for idx, rt in enumerate(free_roots)}
                    A_rt = np.zeros((m_r, k_r), dtype=np.float64)
                    for r_pos, rd in enumerate(free_rows):
                        row_nrm = max(math.sqrt(sum(v * v for v in rd.values())), 1.0e-300)
                        for rt, val in rd.items():
                            A_rt[r_pos, r_map[rt]] = val / row_nrm
                    try:
                        _, sv_rt, vh_rt = np.linalg.svd(A_rt, full_matrices=True)
                        if sv_rt.size > 0 and float(sv_rt[0]) > 0.0:
                            sv_tol = max(float(tol), max(m_r, k_r) * np.finfo(float).eps) * float(sv_rt[0])
                            rk = int(np.count_nonzero(sv_rt > sv_tol))
                            if rk >= k_r:
                                for rt_f in free_roots:
                                    anchored_root[rt_f] = True
                            else:
                                V_null = vh_rt[rk:, :]
                                col_max = np.max(np.abs(V_null), axis=0)
                                ns_zero_tol = max(1.0e-9, float(tol) * 10.0)
                                for j_f, rt_f in enumerate(free_roots):
                                    if float(col_max[j_f]) <= ns_zero_tol:
                                        anchored_root[rt_f] = True
                                # 按右零空间独立维数选出线性无关代表自由根，避免同维耦合根过度返回
                                comp_constrained_roots[cid_m] = set(free_roots)
                                V_rem = V_null.copy()
                                picked_rts: set = set()
                                d_null = int(V_null.shape[0])
                                for _ in range(d_null):
                                    c_norms = np.linalg.norm(V_rem, axis=0)
                                    for j_f, rt_f in enumerate(free_roots):
                                        if anchored_root[rt_f] or rt_f in picked_rts:
                                            c_norms[j_f] = -1.0
                                    best_j = int(np.argmax(c_norms))
                                    if float(c_norms[best_j]) <= ns_zero_tol:
                                        break
                                    picked_rts.add(free_roots[best_j])
                                    col_v = V_rem[:, best_j]
                                    cn = float(np.linalg.norm(col_v))
                                    if cn > 0.0:
                                        u_vec = col_v / cn
                                        V_rem = V_rem - np.outer(u_vec, u_vec @ V_rem)
                                comp_selected_free_roots[cid_m] = picked_rts
                    except Exception:
                        pass
        # 仅当连通分量内全部超级根均已锚定时，才置 anchored_comp[cid] = True；否则按独立未锚定超级根逐一返回代表节点
        if next_sub > 0:
            unanchored_root_reps: List[int] = []
            handled_comps: set = set()
            _sel_map = comp_selected_free_roots if (multi_rows.size > 0) else {}
            _con_map = comp_constrained_roots if (multi_rows.size > 0) else {}
            for cid_chk in np.flatnonzero(touched_comp & (~anchored_comp)).tolist():
                c_nodes = np.flatnonzero(labels == cid_chk)
                c_subs = sub_id[c_nodes]
                if not bool(np.any(c_subs >= 0)):
                    continue
                handled_comps.add(cid_chk)
                constrained_rts = _con_map.get(cid_chk)
                picked_rts = _sel_map.get(cid_chk)
                free_rt_seen: set = set()
                for cn_i, sb_i in zip(c_nodes.tolist(), c_subs.tolist()):
                    if sb_i < 0:
                        continue
                    rt_i = int(super_root[sb_i])
                    if anchored_root[rt_i] or rt_i in free_rt_seen:
                        continue
                    if constrained_rts is not None and rt_i in constrained_rts and rt_i not in picked_rts:
                        continue
                    free_rt_seen.add(rt_i)
                    unanchored_root_reps.append(int(cn_i))
                if not free_rt_seen:
                    anchored_comp[cid_chk] = True
            bad_comps_rem = [
                cid_r
                for cid_r in np.flatnonzero(touched_comp & (~anchored_comp)).tolist()
                if cid_r not in handled_comps
            ]
            if bad_comps_rem:
                order = np.argsort(labels, kind="mergesort")
                sorted_labels = labels[order]
                first_idx = np.searchsorted(sorted_labels, np.asarray(bad_comps_rem, dtype=np.int64))
                unanchored_root_reps.extend(int(c) for c in order[first_idx].tolist())
            return sorted(set(unanchored_root_reps))

    bad_comps = np.flatnonzero(touched_comp & (~anchored_comp))
    if bad_comps.size == 0:
        return []
    order = np.argsort(labels, kind="mergesort")
    sorted_labels = labels[order]
    first_idx = np.searchsorted(sorted_labels, bad_comps)
    rep_cols = order[first_idx]
    return [int(c) for c in rep_cols.tolist()]


def unanchored_angle_state_indices(
    H: np.ndarray,
    angle_cols: Sequence[int],
    tol: float = 1e-12,
) -> List[int]:
    """Find AC angle components whose measurement rows only define relative angles.

    Large sparse cases can have a tiny rank deficiency even though every node has
    local P/Q rows. In that situation the weak-state diagonal heuristic often
    points at arbitrary low-diagonal columns. This structural pass looks only at
    angle columns of H: rows with zero coefficient sum tie angles relatively,
    while rows with a nonzero sum provide an absolute anchor through a reference
    angle or a direct angle measurement.
    """
    angle_cols = [int(idx) for idx in angle_cols]
    if not angle_cols:
        return []
    angle_cols_array = np.asarray(angle_cols, dtype=np.int64)

    if is_sparse_matrix(H):
        H_csr = H if getattr(H, "format", None) == "csr" else H.tocsr()
        if H_csr.nnz > 0 and not getattr(H_csr, "has_canonical_format", True):
            H_csr = H_csr.copy()
            H_csr.sum_duplicates()
        n = len(angle_cols)
        if np.array_equal(angle_cols_array, np.arange(n, dtype=np.int64)):
            mask = (H_csr.indices < n) & (np.abs(H_csr.data) > tol)
            if np.any(mask):
                row_nnz = np.diff(H_csr.indptr).astype(np.int64, copy=False)
                entry_rows = np.repeat(np.arange(H_csr.shape[0], dtype=np.int64), row_nnz)
                angle_rows = entry_rows[mask]
                angle_indices = H_csr.indices[mask].astype(np.int64, copy=False)
                angle_data = H_csr.data[mask]
                nnz_by_row = np.bincount(angle_rows, minlength=H_csr.shape[0])
                active_rows = np.flatnonzero(nnz_by_row).astype(np.int64, copy=False)
                degree = np.bincount(angle_indices, minlength=n)
                filtered_indptr = np.empty(H_csr.shape[0] + 1, dtype=np.int64)
                filtered_indptr[0] = 0
                np.cumsum(nnz_by_row, out=filtered_indptr[1:])
                positions = np.arange(angle_indices.size, dtype=np.int64)
                row_start_for_entry = filtered_indptr[angle_rows]
                nonfirst = positions > row_start_for_entry
                if np.any(nonfirst):
                    left = angle_indices[row_start_for_entry[nonfirst]]
                    right = angle_indices[positions[nonfirst]]
                    graph = SP_COO_MATRIX(
                        (
                            np.ones(left.size * 2, dtype=np.int8),
                            (np.concatenate((left, right)), np.concatenate((right, left))),
                        ),
                        shape=(n, n),
                    ).tocsr()
                else:
                    graph = SP_CSR_MATRIX((n, n), dtype=np.int8)
                n_components, labels = SP_CONNECTED_COMPONENTS(graph, directed=False, return_labels=True)
                anchored = np.zeros(int(n_components), dtype=bool)
                if active_rows.size:
                    starts = filtered_indptr[active_rows]
                    row_sums = np.add.reduceat(angle_data, starts)
                    row_abs_sums = np.add.reduceat(np.abs(angle_data), starts)
                    anchor_rows = np.abs(row_sums) > np.maximum(tol, tol * row_abs_sums)
                    if np.any(anchor_rows):
                        first_cols = angle_indices[starts]
                        anchored[labels[first_cols[anchor_rows]]] = True
            else:
                degree = np.zeros(n, dtype=np.int64)
                n_components = n
                labels = np.arange(n, dtype=np.int32)
                anchored = np.zeros(n, dtype=bool)
            state_indices = []
            for component in np.flatnonzero(~anchored).tolist():
                local_cols = np.flatnonzero(labels == int(component))
                if local_cols.size == 0:
                    continue
                local_degree = degree[local_cols]
                best = local_cols[local_degree == int(np.max(local_degree))]
                representative = int(best[np.argmin(angle_cols_array[best])])
                state_indices.append((int(local_cols.size), int(angle_cols_array[representative])))
            state_indices.sort(key=lambda item: (-item[0], item[1]))
            return [idx for _size, idx in state_indices]

        sub = H[:, angle_cols].tocsr()
        if sub.nnz > 0 and np.any(np.abs(sub.data) <= tol):
            sub = sub.copy()
            sub.data[np.abs(sub.data) <= tol] = 0.0
            sub.eliminate_zeros()
        nnz_by_row = np.diff(sub.indptr)
        active_rows = np.flatnonzero(nnz_by_row).astype(np.int64, copy=False)
        degree = np.bincount(sub.indices, minlength=len(angle_cols)) if sub.indices.size else np.zeros(len(angle_cols), dtype=np.int64)
        if sub.indices.size:
            positions = np.arange(sub.indices.size, dtype=np.int64)
            entry_rows = np.repeat(np.arange(sub.shape[0], dtype=np.int64), nnz_by_row)
            row_start_for_entry = sub.indptr[entry_rows]
            nonfirst = positions > row_start_for_entry
            if np.any(nonfirst):
                left = sub.indices[row_start_for_entry[nonfirst]]
                right = sub.indices[positions[nonfirst]]
                graph = SP_COO_MATRIX(
                    (
                        np.ones(left.size * 2, dtype=np.int8),
                        (np.concatenate((left, right)), np.concatenate((right, left))),
                    ),
                    shape=(n, n),
                ).tocsr()
            else:
                graph = SP_CSR_MATRIX((n, n), dtype=np.int8)
            n_components, labels = SP_CONNECTED_COMPONENTS(graph, directed=False, return_labels=True)
            anchored = np.zeros(int(n_components), dtype=bool)
            if active_rows.size:
                starts = sub.indptr[active_rows]
                row_sums = np.add.reduceat(sub.data, starts)
                row_abs_sums = np.add.reduceat(np.abs(sub.data), starts)
                anchor_rows = np.abs(row_sums) > np.maximum(tol, tol * row_abs_sums)
                if np.any(anchor_rows):
                    first_cols = sub.indices[starts]
                    anchored[labels[first_cols[anchor_rows]]] = True
        else:
            n_components = n
            labels = np.arange(n, dtype=np.int32)
            anchored = np.zeros(n, dtype=bool)
        state_indices = []
        for component in np.flatnonzero(~anchored).tolist():
            local_cols = np.flatnonzero(labels == int(component))
            if local_cols.size == 0:
                continue
            local_degree = degree[local_cols]
            best = local_cols[local_degree == int(np.max(local_degree))]
            representative = int(best[np.argmin(angle_cols_array[best])])
            state_indices.append((int(local_cols.size), int(angle_cols_array[representative])))
        state_indices.sort(key=lambda item: (-item[0], item[1]))
        return [idx for _size, idx in state_indices]
    else:
        matrix = np.asarray(H)
        sub = matrix[:, angle_cols]
        active_rows = None
        degree = np.count_nonzero(np.abs(sub) > tol, axis=0)

    n = len(angle_cols)
    parent = np.arange(n, dtype=np.int32)
    anchored = np.zeros(n, dtype=bool)

    def find(pos: int) -> int:
        while int(parent[pos]) != pos:
            parent[pos] = parent[int(parent[pos])]
            pos = int(parent[pos])
        return int(pos)

    def union(left: int, right: int) -> int:
        root_l = find(left)
        root_r = find(right)
        if root_l != root_r:
            parent[root_r] = root_l
            anchored[root_l] = anchored[root_l] or anchored[root_r]
        return root_l

    for row in range(sub.shape[0]):
        vals = sub[row, :]
        cols = np.flatnonzero(np.abs(vals) > tol)
        if cols.size == 0:
            continue
        root = int(cols[0])
        for col in cols[1:]:
            root = union(root, int(col))
        root = find(root)
        row_abs_d = float(np.sum(np.abs(vals[cols])))
        if abs(float(np.sum(vals[cols]))) > max(tol, tol * row_abs_d):
            anchored[root] = True

    components = {}
    for local_col in range(n):
        components.setdefault(find(local_col), []).append(local_col)

    state_indices = []
    for root, local_cols in components.items():
        root = find(root)
        if anchored[root]:
            continue
        representative = max(local_cols, key=lambda col: (int(degree[col]), -int(angle_cols[col])))
        state_indices.append((len(local_cols), int(angle_cols[representative])))
    state_indices.sort(key=lambda item: (-item[0], item[1]))
    return [idx for _, idx in state_indices]


def _is_strictly_lower_csc(matrix) -> bool:
    """判断稀疏 CSC 方阵是否仅存储了下三角元素（含严格下三角非零元且无严格上三角非零元）。"""
    if not is_sparse_matrix(matrix):
        return False
    n_rows, n_cols = matrix.shape
    if n_rows != n_cols or n_rows <= 1 or int(matrix.nnz) == 0:
        return False
    csc = matrix if getattr(matrix, "format", None) == "csc" else matrix.tocsc()
    nnz = int(csc.indptr[-1]) if csc.indptr.size else 0
    if nnz == 0:
        return False
    idx_v = csc.indices[:nnz]
    cols = np.repeat(np.arange(n_cols, dtype=idx_v.dtype), np.diff(csc.indptr))
    return bool((not np.any(idx_v < cols)) and np.any(idx_v > cols))


def cholmod_lower_csc_available() -> bool:
    """判断当前环境是否可直接用 CHOLMOD 处理仅存下三角的正规方程稀疏矩阵。"""
    return bool(
        get_linear_solver_preference() != "scipy"
        and (CHOLMOD_ANALYZE is not None or CHOLMOD_CHOLESKY is not None)
    )


class _DenseCholeskyFactorAdapter:
    """将 LAPACK DPOSV / cho_factor 产出的稠密下三角 Cholesky 因子封装为可复用线性求解因子。

    直接复用求解器已完成的 Cholesky 分解，零重复分解开销且支持半边三角前代
    ``solve_L_unpermuted``，使稠密路径与 CHOLMOD / PARDISO 共享同一精确因子契约。
    """

    is_superlu_factor: bool = False
    is_dense_cholesky_factor: bool = True
    is_woodbury_solver: bool = False
    is_mkl_pardiso_factor: bool = False

    def __init__(self, cho_lower: np.ndarray):
        self._L = np.asarray(cho_lower, dtype=np.float64)
        n_s = int(self._L.shape[0])
        self.shape = (n_s, n_s)

    def solve_L_unpermuted(self, rhs: np.ndarray) -> np.ndarray:
        from scipy.linalg import solve_triangular as _solve_tri

        return np.asarray(
            _solve_tri(self._L, np.asarray(rhs, dtype=np.float64), lower=True, check_finite=False),
            dtype=np.float64,
        )

    def __call__(self, rhs: np.ndarray) -> np.ndarray:
        return np.asarray(
            CHO_SOLVE((self._L, True), np.asarray(rhs, dtype=np.float64), check_finite=False),
            dtype=np.float64,
        )


class _SuperLUFactorAdapter:
    """将 SciPy SuperLU 稀疏分解对象封装为支持单/多右端批量回代的通用可调用因子。

    若提供对称 Jacobi 均衡向量 ``sym_scale = diag(G)^{-1/2}``，则内部分解的是均衡矩阵
    ``G_tilde = S G S``，回代时按 ``G^{-1} b = S G_tilde^{-1} (S b)`` 严格还原原系统解。
    """

    is_superlu_factor: bool = True
    is_woodbury_solver: bool = False
    is_mkl_pardiso_factor: bool = False

    def __init__(self, lu_obj, n_state: int, sym_scale: Optional[np.ndarray] = None):
        self._lu = lu_obj
        self.shape = (int(n_state), int(n_state))
        self._sym_scale = (
            np.asarray(sym_scale, dtype=np.float64).ravel()
            if (sym_scale is not None and int(np.asarray(sym_scale).size) == int(n_state))
            else None
        )

    def _raw_solve(self, arr: np.ndarray) -> np.ndarray:
        if arr.ndim == 2:
            arr_f = arr if arr.flags.f_contiguous else np.asfortranarray(arr)
            try:
                return np.asarray(self._lu.solve(arr_f), dtype=np.float64)
            except Exception:
                out = np.empty_like(arr, dtype=np.float64)
                for col_i in range(arr.shape[1]):
                    out[:, col_i] = np.asarray(self._lu.solve(np.ascontiguousarray(arr[:, col_i])), dtype=np.float64)
                return out
        return np.asarray(self._lu.solve(arr), dtype=np.float64)

    def solve(self, rhs: np.ndarray) -> np.ndarray:
        arr = np.asarray(rhs, dtype=np.float64)
        sc = self._sym_scale
        if sc is None:
            return self._raw_solve(arr)
        if arr.ndim == 2:
            return sc[:, None] * self._raw_solve(sc[:, None] * arr)
        return sc * self._raw_solve(sc * arr)

    def __call__(self, rhs: np.ndarray) -> np.ndarray:
        return self.solve(rhs)


class NormalEquationSolver:
    """Solve repeated normal equations, reusing CHOLMOD symbolic analysis when available."""

    def __init__(self, assume_fixed_pattern: bool = False):
        self._cholmod_factor = None
        self._cholmod_pattern = None
        self._cholmod_shape_nnz = None
        self._cholmod_disabled = False
        self._last_superlu_factor: Optional[_SuperLUFactorAdapter] = None
        self._active_backend: Optional[str] = None
        self._last_factor_scaled = False
        self._last_factor_damped = False
        self._last_unscaled_diag: Optional[np.ndarray] = None
        self.assume_fixed_pattern = bool(assume_fixed_pattern)

    @property
    def last_linear_factor(self):
        """返回最近一次无阻尼精确分解的可调用因子（按当次实际生效后端严格隔离，杜绝返回上一矩阵旧因子）。"""
        if self._last_factor_scaled or self._last_factor_damped:
            return None
        if self._active_backend == "cholmod" and self._cholmod_factor is not None and not self._cholmod_disabled:
            return self._cholmod_factor
        if self._active_backend in ("superlu", "dense"):
            return self._last_superlu_factor
        return None

    def unregularized_diagonal(self) -> Optional[np.ndarray]:
        """返回最近一次启用 Jacobi 列均衡阻尼前的原始正规矩阵对角元。"""
        return self._last_unscaled_diag

    @staticmethod
    def _sparse_pattern(matrix) -> Tuple[Tuple[int, int], int, np.ndarray, np.ndarray]:
        return (
            matrix.shape,
            int(matrix.nnz),
            matrix.indptr.astype(np.int64, copy=True),
            matrix.indices.astype(np.int64, copy=True),
        )

    @staticmethod
    def _same_sparse_pattern(pattern, matrix) -> bool:
        if pattern is None:
            return False
        shape, nnz, indptr, indices = pattern
        return (
            shape == matrix.shape
            and nnz == int(matrix.nnz)
            and indptr.shape == matrix.indptr.shape
            and indices.shape == matrix.indices.shape
            and np.array_equal(indptr, matrix.indptr)
            and np.array_equal(indices, matrix.indices)
        )

    def _solve_sparse_cholmod(self, gain_csc, rhs: np.ndarray):
        if CHOLMOD_ANALYZE is not None:
            shape_nnz = (gain_csc.shape, int(gain_csc.nnz))
            if (
                self._cholmod_factor is None
                or self._cholmod_shape_nnz != shape_nnz
                or (not self.assume_fixed_pattern and not self._same_sparse_pattern(self._cholmod_pattern, gain_csc))
            ):
                self._cholmod_factor = VersionedCholmodFactor(CHOLMOD_ANALYZE(gain_csc), factorized=False)
                self._cholmod_shape_nnz = shape_nnz
                if not self.assume_fixed_pattern:
                    self._cholmod_pattern = self._sparse_pattern(gain_csc)
            if not isinstance(self._cholmod_factor, VersionedCholmodFactor):
                self._cholmod_factor = VersionedCholmodFactor(self._cholmod_factor, factorized=False)
            self._cholmod_factor.cholesky_inplace(gain_csc)
            self._active_backend = "cholmod"
            return self._cholmod_factor(rhs), None
        if CHOLMOD_CHOLESKY is not None:
            factor = VersionedCholmodFactor(CHOLMOD_CHOLESKY(gain_csc), factorized=True)
            self._cholmod_factor = factor
            self._active_backend = "cholmod"
            return factor(rhs), None
        raise RuntimeError("CHOLMOD is not available")

    def solve(
        self,
        gain: np.ndarray,
        rhs: np.ndarray,
        return_factor_diag: bool = True,
        damping: float = 0.0,
        auto_scale: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """求解正规方程，支持可选 Marquardt 对角阻尼与异构权重列均衡。"""
        self._last_factor_scaled = False
        self._last_factor_damped = float(damping) > 0.0
        self._last_unscaled_diag = None
        self._last_superlu_factor = None
        self._active_backend = None
        col_scale = None
        rhs_solve = np.asarray(rhs, dtype=np.float64)
        beta = float(damping)

        if is_sparse_matrix(gain):
            gain_csc = gain if getattr(gain, "format", None) == "csc" else gain.tocsc()
            use_cholmod = (
                get_linear_solver_preference() != "scipy"
                and not self._cholmod_disabled
                and (CHOLMOD_ANALYZE is not None or CHOLMOD_CHOLESKY is not None)
            )
            if not use_cholmod and _is_strictly_lower_csc(gain_csc):
                gain_csc = full_normal_equation_from_lower(gain_csc)
            if beta > 0.0 and int(gain_csc.shape[0]) > 0:
                diag_g = np.asarray(gain_csc.diagonal(), dtype=np.float64)
                nz_diag = diag_g[np.isfinite(diag_g) & (diag_g > 1e-12)]
                diag_ratio = (float(nz_diag.max()) / float(nz_diag.min())) if nz_diag.size >= 2 else 1.0
                if auto_scale and (diag_ratio > 5e7 or (diag_ratio > 5e5 and beta >= 0.5)):
                    safe_dg = np.where(np.isfinite(diag_g) & (diag_g > 1e-12), diag_g, 1.0)
                    col_scale = 1.0 / np.sqrt(safe_dg)
                    from scipy.sparse import diags as sp_diags

                    D_sc = sp_diags(col_scale, format="csc")
                    gain_csc = (D_sc @ gain_csc @ D_sc + SP_EYE(gain_csc.shape[0], format="csc", dtype=np.float64) * beta).tocsc()
                    rhs_solve = rhs_solve * col_scale
                    self._last_factor_scaled = True
                    self._last_unscaled_diag = diag_g
                else:
                    gain_csc = (gain_csc + SP_EYE(gain_csc.shape[0], format="csc", dtype=np.float64) * beta).tocsc()
            if use_cholmod and col_scale is None:
                try:
                    return self._solve_sparse_cholmod(gain_csc, rhs_solve)
                except (TypeError, AttributeError):
                    self._cholmod_factor = None
                    self._cholmod_pattern = None
                    self._cholmod_shape_nnz = None
                    self._cholmod_disabled = True
                    self._active_backend = None
                    if _is_strictly_lower_csc(gain_csc):
                        gain_csc = full_normal_equation_from_lower(gain_csc)
                except Exception:
                    self._cholmod_factor = None
                    self._cholmod_pattern = None
                    self._cholmod_shape_nnz = None
                    self._active_backend = None
                    if _is_strictly_lower_csc(gain_csc):
                        gain_csc = full_normal_equation_from_lower(gain_csc)
            elif use_cholmod and col_scale is not None:
                try:
                    sol = CHOLMOD_CHOLESKY(gain_csc)(rhs_solve) if CHOLMOD_CHOLESKY is not None else self._solve_sparse_cholmod(gain_csc, rhs_solve)[0]
                    return np.asarray(sol, dtype=np.float64) * col_scale, None
                except Exception:
                    self._active_backend = None
                    if _is_strictly_lower_csc(gain_csc):
                        gain_csc = full_normal_equation_from_lower(gain_csc)
            sol, fdiag, lu_fac = _solve_normal_equations_no_cholmod(
                gain_csc, rhs_solve, return_factor_diag, return_lu_factor=True
            )
            if beta == 0.0 and col_scale is None and lu_fac is not None:
                if callable(lu_fac):
                    self._last_superlu_factor = lu_fac
                else:
                    self._last_superlu_factor = _SuperLUFactorAdapter(lu_fac, int(gain_csc.shape[0]))
                self._active_backend = "superlu"
            if col_scale is not None:
                sol = np.asarray(sol, dtype=np.float64) * col_scale
            return sol, fdiag

        gain_arr = np.asarray(gain, dtype=np.float64)
        if beta > 0.0 and gain_arr.ndim == 2 and gain_arr.shape[0] > 0:
            diag_g = np.diag(gain_arr).copy()
            nz_diag = diag_g[np.isfinite(diag_g) & (diag_g > 1e-12)]
            diag_ratio = (float(nz_diag.max()) / float(nz_diag.min())) if nz_diag.size >= 2 else 1.0
            if auto_scale and (diag_ratio > 5e7 or (diag_ratio > 5e5 and beta >= 0.5)):
                safe_dg = np.where(np.isfinite(diag_g) & (diag_g > 1e-12), diag_g, 1.0)
                col_scale = 1.0 / np.sqrt(safe_dg)
                gain_arr = (gain_arr * col_scale[:, None]) * col_scale[None, :]
                gain_arr[np.diag_indices_from(gain_arr)] += beta
                rhs_solve = rhs_solve * col_scale
                self._last_factor_scaled = True
                self._last_unscaled_diag = diag_g
            else:
                gain_arr = gain_arr.copy()
                gain_arr[np.diag_indices_from(gain_arr)] += beta
        if beta == 0.0 and col_scale is None:
            sol, fdiag, dense_fac = _solve_dense_normal_equations(
                gain_arr,
                rhs_solve,
                return_factor_diag,
                return_factor=True,
            )
            if dense_fac is not None:
                self._last_superlu_factor = dense_fac
                self._active_backend = "dense"
        else:
            sol, fdiag = _solve_dense_normal_equations(
                gain_arr,
                rhs_solve,
                return_factor_diag,
                return_factor=False,
            )
        if col_scale is not None:
            sol = np.asarray(sol, dtype=np.float64) * col_scale
        return sol, fdiag


def _solve_normal_equations_no_cholmod(
    gain_csc,
    rhs: np.ndarray,
    return_factor_diag: bool,
    *,
    return_lu_factor: bool = False,
):
    if gain_csc.nnz > 0 and not np.all(np.isfinite(gain_csc.data)):
        nan_sol = np.full(np.asarray(rhs).shape, np.nan, dtype=np.float64)
        return (nan_sol, None, None) if return_lu_factor else (nan_sol, None)
    rhs_chk = np.asarray(rhs, dtype=np.float64)
    if rhs_chk.size > 0 and not np.all(np.isfinite(rhs_chk)):
        nan_sol = np.full(rhs_chk.shape, np.nan, dtype=np.float64)
        return (nan_sol, None, None) if return_lu_factor else (nan_sol, None)
    if _is_strictly_lower_csc(gain_csc):
        gain_csc = full_normal_equation_from_lower(gain_csc)
    n_dim = int(gain_csc.shape[0])
    if n_dim <= 192:
        dense_ret = _solve_dense_normal_equations(
            gain_csc.toarray(),
            rhs,
            return_factor_diag,
            return_factor=bool(return_lu_factor),
        )
        return dense_ret
    for kw_lu in ({"diag_pivot_thresh": 0.0, "permc_spec": "MMD_AT_PLUS_A"}, {}):
        try:
            lu = SP_SPLU(gain_csc, **kw_lu)
            sol_lu = np.asarray(lu.solve(rhs), dtype=np.float64)
            if np.all(np.isfinite(sol_lu)):
                # SuperLU 的 U 主元为 G=H^T H 量纲：数值奇异主元 O(dim*eps*||G||) 开方后会膨胀至 O(sqrt(eps)*||H||) 击穿 tol；
                # 故若存在相对主元落入 G 的数值奇异带（<= max(1e-12, 64*dim*eps)*max(|U|)），强制返回 None 交由精确秩判定
                if return_factor_diag:
                    u_abs_raw = np.abs(lu.U.diagonal())
                    u_max = float(np.max(u_abs_raw)) if u_abs_raw.size else 0.0
                    u_sing_tol = max(1.0e-12, 64.0 * float(n_dim) * np.finfo(np.float64).eps) * max(u_max, 1.0)
                    factor_diag = None if (u_abs_raw.size == 0 or float(np.min(u_abs_raw)) <= u_sing_tol) else np.sqrt(u_abs_raw)
                else:
                    factor_diag = None
                return (sol_lu, factor_diag, lu) if return_lu_factor else (sol_lu, factor_diag)
        except Exception:
            continue
    # 对称 Jacobi 对角均衡 + 递进相对微岭正则稀疏分解（严禁对大规模矩阵调用 .toarray() 导致数百 GiB MemoryError）
    try:
        diag_g = np.asarray(gain_csc.diagonal(), dtype=np.float64)
        pos_mask = np.isfinite(diag_g) & (diag_g > 0.0)
        pos_d = diag_g[pos_mask]
        med_d = float(np.median(pos_d)) if pos_d.size else 1.0
        zero_d_ref = max(med_d, 1.0)
        eff_d = np.where(pos_mask, np.maximum(diag_g, 1.0e-150), zero_d_ref)
        s_vec = np.minimum(1.0 / np.sqrt(eff_d), 1.0e75)
        S_csc = SP_DIAGS(s_vec, format="csc")
        with np.errstate(over="ignore", invalid="ignore"):
            G_eq = (S_csc @ gain_csc @ S_csc).tocsc()
        if G_eq.nnz > 0 and not np.all(np.isfinite(G_eq.data)):
            raise FloatingPointError("Equilibrated gain overflowed")
        rhs_arr = np.asarray(rhs, dtype=np.float64)
        with np.errstate(over="ignore", invalid="ignore"):
            rhs_eq = (rhs_arr * s_vec[:, None]) if rhs_arr.ndim == 2 else (rhs_arr * s_vec)
        if not np.all(np.isfinite(rhs_eq)):
            raise FloatingPointError("Equilibrated RHS overflowed")
        for ridge in (0.0, 1.0e-12, 1.0e-9, 1.0e-6, 1.0e-4):
            G_try = (
                G_eq
                if ridge == 0.0
                else (G_eq + SP_DIAGS(np.full(n_dim, ridge, dtype=np.float64), format="csc")).tocsc()
            )
            for kw_lu in ({"diag_pivot_thresh": 0.0, "permc_spec": "MMD_AT_PLUS_A"}, {}):
                try:
                    lu_eq = SP_SPLU(G_try, **kw_lu)
                    sol_eq = np.asarray(lu_eq.solve(rhs_eq), dtype=np.float64)
                    if np.all(np.isfinite(sol_eq)):
                        sol_out = (sol_eq * s_vec[:, None]) if sol_eq.ndim == 2 else (sol_eq * s_vec)
                        if not np.all(np.isfinite(sol_out)):
                            continue
                        if return_factor_diag and ridge == 0.0:
                            # 仅未加岭正则化（ridge==0）且无数值奇异主元时返回对角元；加岭分解强制返回 None 严防奇异阵误判满秩
                            u_abs = np.abs(lu_eq.U.diagonal())
                            u_max_e = float(np.max(u_abs)) if u_abs.size else 0.0
                            u_sing_e = max(1.0e-12, 64.0 * float(n_dim) * np.finfo(np.float64).eps) * max(u_max_e, 1.0)
                            if u_abs.size == 0 or float(np.min(u_abs)) <= u_sing_e:
                                fdiag_out = None
                            else:
                                inv_s = 1.0 / np.maximum(s_vec, 1.0e-150)
                                pr = getattr(lu_eq, "perm_r", None)
                                pc = getattr(lu_eq, "perm_c", None)
                                if pr is not None and pc is not None and len(pr) == n_dim and len(pc) == n_dim:
                                    inv_pr = np.empty(n_dim, dtype=np.intp)
                                    inv_pc = np.empty(n_dim, dtype=np.intp)
                                    inv_pr[np.asarray(pr, dtype=np.intp)] = np.arange(n_dim, dtype=np.intp)
                                    inv_pc[np.asarray(pc, dtype=np.intp)] = np.arange(n_dim, dtype=np.intp)
                                    fdiag_out = np.sqrt(u_abs * inv_s[inv_pr] * inv_s[inv_pc])
                                else:
                                    fdiag_out = np.sqrt(u_abs) * inv_s
                                if fdiag_out is not None and not np.all(np.isfinite(fdiag_out)):
                                    fdiag_out = None
                        else:
                            fdiag_out = None
                        return (sol_out, fdiag_out, None) if return_lu_factor else (sol_out, fdiag_out)
                except Exception:
                    continue
    except Exception:
        pass
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SP_MATRIX_RANK_WARNING)
            dx = np.asarray(SP_SPSOLVE(gain_csc, rhs), dtype=np.float64)
        if np.all(np.isfinite(dx)):
            return (dx, None, None) if return_lu_factor else (dx, None)
    except Exception:
        pass
    if n_dim <= 2048:
        sol_fb, fdiag_fb = _solve_dense_normal_equations(gain_csc.toarray(), rhs, return_factor_diag)
        return (sol_fb, fdiag_fb, None) if return_lu_factor else (sol_fb, fdiag_fb)
    nan_sol = np.full(np.asarray(rhs).shape, np.nan, dtype=np.float64)
    return (nan_sol, None, None) if return_lu_factor else (nan_sol, None)


def _solve_dense_normal_equations(
    gain: np.ndarray,
    rhs: np.ndarray,
    return_factor_diag: bool,
    *,
    return_factor: bool = False,
):
    gain_in = np.asarray(gain, dtype=np.float64)
    rhs_in = np.asarray(rhs, dtype=np.float64)
    if (gain_in.size > 0 and not np.all(np.isfinite(gain_in))) or (rhs_in.size > 0 and not np.all(np.isfinite(rhs_in))):
        nan_dx = np.full(rhs_in.shape, np.nan, dtype=np.float64)
        return (nan_dx, None, None) if return_factor else (nan_dx, None)
    try:
        factor, dx, info = DPOSV(gain_in, rhs_in.copy(), lower=True, overwrite_a=False, overwrite_b=True)
        if info == 0 and np.all(np.isfinite(dx)):
            f_diag = np.diag(factor)
            if np.all(np.isfinite(f_diag)) and ((not return_factor) or np.all(np.isfinite(np.tril(factor)))):
                factor_diag = f_diag.copy() if return_factor_diag else None
                if return_factor:
                    return dx, factor_diag, _DenseCholeskyFactorAdapter(factor)
                return dx, factor_diag
    except Exception:
        pass
    try:
        factor = CHO_FACTOR(gain_in, lower=True, check_finite=False)
        dx = CHO_SOLVE(factor, rhs_in, check_finite=False)
        if np.all(np.isfinite(dx)):
            f_mat = factor[0]
            f_diag = np.diag(f_mat)
            if np.all(np.isfinite(f_diag)) and ((not return_factor) or np.all(np.isfinite(np.tril(f_mat)))):
                factor_diag = f_diag.copy() if return_factor_diag else None
                if return_factor:
                    return dx, factor_diag, _DenseCholeskyFactorAdapter(f_mat)
                return dx, factor_diag
    except Exception:
        pass
    gain_full = (
        full_normal_equation_from_lower(gain_in)
        if (
            gain_in.ndim == 2
            and gain_in.shape[0] == gain_in.shape[1]
            and gain_in.shape[0] > 1
            and not np.any(np.triu(gain_in, 1))
            and bool(np.any(np.tril(gain_in, -1)))
        )
        else gain_in
    )
    try:
        sol_g = np.linalg.solve(gain_full, rhs_in)
        if np.all(np.isfinite(sol_g)):
            return (sol_g, None, None) if return_factor else (sol_g, None)
    except np.linalg.LinAlgError:
        pass
    try:
        sol_p = np.linalg.pinv(gain_full) @ rhs_in
        return (sol_p, None, None) if return_factor else (sol_p, None)
    except Exception:
        nan_dx = np.full(rhs_in.shape, np.nan, dtype=np.float64)
        return (nan_dx, None, None) if return_factor else (nan_dx, None)


def build_normal_equations(
    H: np.ndarray,
    residual: np.ndarray,
    weight: np.ndarray,
    dense_gain_limit: int = 1000,
    uniform_weight: Optional[float] = None,
    weights_are_uniform: Optional[bool] = None,
    weighted_residual: Optional[np.ndarray] = None,
    normal_pattern=None,
    assume_normal_pattern_matches: bool = False,
    normal_assembly_plan: Optional[NormalEquationAssemblyPlan] = None,
    triangular: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build WLS normal equations while avoiding WH allocation for uniform weights."""
    triangular_mode = None if triangular is None else str(triangular).lower()
    if triangular_mode not in (None, "lower"):
        raise ValueError(f"Unsupported normal-equation triangular mode: {triangular!r}")
    if is_sparse_matrix(H):
        if (
            triangular_mode is None
            and normal_assembly_plan is not None
            and normal_assembly_plan.use_direct_assembly
            and normal_assembly_plan.matches(H)
        ):
            return normal_assembly_plan.assemble(
                H,
                residual,
                weight,
                uniform_weight=uniform_weight,
                weights_are_uniform=weights_are_uniform,
                weighted_residual=weighted_residual,
                dense_gain_limit=dense_gain_limit,
            )
        if weight.size == 0:
            gain = H.T @ H
            rhs = H.T @ residual
        elif weights_are_uniform is True or uniform_weight is not None:
            if uniform_weight is None:
                uniform_weight = float(weight[0])
            if (not np.isfinite(uniform_weight)) or uniform_weight <= 0.0:
                gain = SP_CSC_MATRIX((H.shape[1], H.shape[1]), dtype=np.float64)
                rhs = np.zeros(H.shape[1], dtype=np.float64)
            else:
                gain = H.T @ H
                rhs = H.T @ residual
                if uniform_weight != 1.0:
                    gain = uniform_weight * gain
                    rhs = uniform_weight * rhs
        elif weights_are_uniform is False:
            w_safe = np.where(np.isfinite(weight) & (weight > 0.0), weight, 0.0)
            sw_safe = np.sqrt(w_safe)
            H_sw = _row_weighted_sparse_matrix(H, sw_safe)
            gain = H_sw.T @ H_sw
            if weighted_residual is None:
                safe_res = np.where(w_safe > 0.0, residual, 0.0)
                rhs = H_sw.T @ (sw_safe * safe_res)
            else:
                H_mask = _row_weighted_sparse_matrix(H, (w_safe > 0.0).astype(np.float64))
                rhs = H_mask.T @ np.where(w_safe > 0.0, weighted_residual, 0.0)
        else:
            w_safe = np.where(np.isfinite(weight) & (weight > 0.0), weight, 0.0)
            first_weight = float(w_safe[0])
            if np.all(w_safe == first_weight):
                if first_weight <= 0.0:
                    gain = SP_CSC_MATRIX((H.shape[1], H.shape[1]), dtype=np.float64)
                    rhs = np.zeros(H.shape[1], dtype=np.float64)
                else:
                    gain = H.T @ H
                    rhs = H.T @ residual
                    if first_weight != 1.0:
                        gain = first_weight * gain
                        rhs = first_weight * rhs
            else:
                sw_safe = np.sqrt(w_safe)
                H_sw = _row_weighted_sparse_matrix(H, sw_safe)
                gain = H_sw.T @ H_sw
                if weighted_residual is None:
                    safe_res = np.where(w_safe > 0.0, residual, 0.0)
                    rhs = H_sw.T @ (sw_safe * safe_res)
                else:
                    H_mask = _row_weighted_sparse_matrix(H, (w_safe > 0.0).astype(np.float64))
                    rhs = H_mask.T @ np.where(w_safe > 0.0, weighted_residual, 0.0)
        if is_sparse_matrix(gain):
            if triangular_mode == "lower":
                gain = SP_TRIL(gain, format="csc")
                if normal_pattern is not None:
                    normal_pattern = SP_TRIL(normal_pattern, format="csc")
            if assume_normal_pattern_matches:
                gain = gain.tocsc() if getattr(gain, "format", None) != "csc" else gain
            else:
                if normal_pattern is None:
                    normal_pattern = _normal_equation_structural_pattern(H, triangular=triangular_mode)
                gain = _expand_sparse_matrix_to_pattern(gain, normal_pattern)
            gain = gain.toarray() if gain.shape[0] <= dense_gain_limit else gain.tocsc()
        return gain, np.asarray(rhs, dtype=np.float64).ravel()

    if weight.size == 0:
        gain = H.T @ H
        rhs = H.T @ residual
        if triangular_mode == "lower":
            gain = np.tril(gain)
        return gain, rhs

    if weights_are_uniform is True or uniform_weight is not None:
        raw_uw = float(weight[0] if uniform_weight is None else uniform_weight)
        if (not math.isfinite(raw_uw)) or raw_uw <= 0.0:
            gain = np.zeros((H.shape[1], H.shape[1]), dtype=np.float64)
            rhs = np.zeros(H.shape[1], dtype=np.float64)
            return gain, rhs
        gain = H.T @ H
        rhs = H.T @ residual
        if raw_uw != 1.0:
            gain = raw_uw * gain
            rhs = raw_uw * rhs
        if triangular_mode == "lower":
            gain = np.tril(gain)
        return gain, rhs

    w_safe_d = np.where(np.isfinite(weight) & (weight > 0.0), weight, 0.0)
    if weights_are_uniform is None:
        first_weight = float(w_safe_d[0])
        if np.all(w_safe_d == first_weight):
            if first_weight <= 0.0:
                gain = np.zeros((H.shape[1], H.shape[1]), dtype=np.float64)
                rhs = np.zeros(H.shape[1], dtype=np.float64)
                return gain, rhs
            gain = H.T @ H
            rhs = H.T @ residual
            if first_weight != 1.0:
                gain = first_weight * gain
                rhs = first_weight * rhs
            if triangular_mode == "lower":
                gain = np.tril(gain)
            return gain, rhs

    pos_row_d = w_safe_d > 0.0
    H_safe_d = np.where(pos_row_d[:, None], H, 0.0)
    if weighted_residual is None:
        safe_res_d = np.where(pos_row_d, residual, 0.0)
        wr_safe_d = w_safe_d * safe_res_d
    else:
        wr_safe_d = np.where(pos_row_d, weighted_residual, 0.0)
    WH = w_safe_d[:, None] * H_safe_d
    gain = H_safe_d.T @ WH
    rhs = H_safe_d.T @ wr_safe_d
    if triangular_mode == "lower":
        gain = np.tril(gain)
    return gain, rhs


def select_island_fixed_voltage_reference_buses(
    sample_pos: np.ndarray,
    sample_val: np.ndarray,
    component_by_pos: np.ndarray,
    n_components: int,
    node_island_pos: np.ndarray,
    island_alive_mask: Optional[np.ndarray] = None,
    node_degree: Optional[np.ndarray] = None,
    node_ids: Optional[np.ndarray] = None,
    *,
    sample_weights: Optional[np.ndarray] = None,
    min_measurements: int = 1,
    voltage_min: float = 0.1,
    voltage_max: float = 1.9,
    healthy_min: float = 0.8,
    healthy_max: float = 1.2,
    outlier_tol: float = 0.15,
) -> Dict[int, float]:
    """按电气拓扑岛选取合理有效电压量测数最多的拓扑母线，并计算其稳健均值作为定电压参考。

    参数说明：
    - ``sample_pos`` / ``sample_val``: 全部真实有效电压量测（含母线节点 ``V`` 及关联支路/变压器/开关/
      断路器/发负荷/变流器等端口电压量测）对应的求解节点位置 ``solver_pos`` 与标幺电压值。
    - ``component_by_pos``: 节点 ``solver_pos`` 到零阻抗拓扑母线编号（``0 .. n_components-1``）的映射。
    - ``node_island_pos`` / ``island_alive_mask``: 节点所属电气岛编号与活动岛掩码。
    - 合理性筛选严格采用 ``[max(voltage_min, healthy_min), min(voltage_max, healthy_max)]``（默认 ``[0.8, 1.2]``）；
      若某电气岛无落入健康区间的样本，则该岛不提升任何不可变定电压参考母线，保留全部电压变量参与 WLS 求解与 BDR 辨识。
    - 当选定母线的合理有效电压量测数 ``>= 3`` 时，先剔除与加权中位数偏差超过 ``outlier_tol`` 的离群坏数据后再取加权平均，
      既拉平随机偏差，又免疫坏数据污染定电压基准。
    """
    n_comp = int(n_components)
    comp_by_pos = np.asarray(component_by_pos, dtype=np.int64)
    n_nodes = int(comp_by_pos.size)
    if n_comp <= 0 or n_nodes == 0:
        return {}
    pos_arr = np.asarray(sample_pos, dtype=np.int64)
    val_arr = np.asarray(sample_val, dtype=np.float64)
    if pos_arr.size == 0 or val_arr.size != pos_arr.size:
        return {}
    if sample_weights is not None:
        w_arr_all = np.asarray(sample_weights, dtype=np.float64).ravel()
        if w_arr_all.size != pos_arr.size:
            raise ValueError("sample_weights and sample_pos must have the same length")
    else:
        w_arr_all = np.ones(pos_arr.size, dtype=np.float64)

    isl_by_pos = np.asarray(node_island_pos, dtype=np.int64)
    if isl_by_pos.size != n_nodes:
        return {}
    v_lo = float(voltage_min)
    v_hi = float(voltage_max)
    if v_lo > v_hi:
        v_lo, v_hi = v_hi, v_lo

    # 1. 基础有效性与物理上下界过滤
    valid = (
        (pos_arr >= 0)
        & (pos_arr < n_nodes)
        & np.isfinite(val_arr)
        & np.isfinite(w_arr_all)
        & (w_arr_all > 0.0)
        & (val_arr >= v_lo)
        & (val_arr <= v_hi)
    )
    if not np.any(valid):
        return {}
    pos_v = pos_arr[valid]
    val_v = val_arr[valid]
    w_v = w_arr_all[valid]
    isl_v = isl_by_pos[pos_v]
    isl_valid = isl_v >= 0
    if island_alive_mask is not None:
        alive_arr = np.asarray(island_alive_mask, dtype=bool)
        isl_valid &= (isl_v < alive_arr.size)
        if np.any(isl_valid):
            isl_valid[isl_valid] &= alive_arr[isl_v[isl_valid]]
    if not np.any(isl_valid):
        return {}
    pos_v = pos_v[isl_valid]
    val_v = val_v[isl_valid]
    w_v = w_v[isl_valid]
    isl_v = isl_v[isl_valid]
    comp_v = comp_by_pos[pos_v]
    comp_ok = (comp_v >= 0) & (comp_v < n_comp)
    if not np.any(comp_ok):
        return {}
    pos_v = pos_v[comp_ok]
    val_v = val_v[comp_ok]
    w_v = w_v[comp_ok]
    isl_v = isl_v[comp_ok]
    comp_v = comp_v[comp_ok]

    # 2. 按岛严格仅允许落入健康运行区间 [h_lo, h_hi] 的电压测点提升为不可变定电压参考母线；
    # 若某岛仅存严重越界/坏数据电压测点（如 0.10 pu 或 1.85 pu），严禁将其钉死为不可变常量并移出状态向量，
    # 而是让该岛全部母线电压保留在 WLS 状态向量中正常参与估计与 BDR 坏数据辨识（真实非常规电压岛亦保持无偏求解）。
    h_lo = max(v_lo, float(healthy_min))
    h_hi = min(v_hi, float(healthy_max))
    if h_lo > h_hi:
        return {}
    healthy_mask = (val_v >= h_lo) & (val_v <= h_hi)
    if not np.any(healthy_mask):
        return {}
    pos_v = pos_v[healthy_mask]
    val_v = val_v[healthy_mask]
    w_v = w_v[healthy_mask]
    isl_v = isl_v[healthy_mask]
    comp_v = comp_v[healthy_mask]
    # 当岛内健康电压样本充足 (>=8) 时，避免仅含 <=3 条测点但同向大噪声偏离全岛中位数 >0.06pu 的母线借小 ID 破平当选硬锚点
    if val_v.size >= 8:
        comp_raw_cnt = np.bincount(comp_v, minlength=n_comp)
        order_isl_med = np.argsort(isl_v, kind="mergesort")
        s_isl_m = isl_v[order_isl_med]
        s_val_m = val_v[order_isl_med]
        u_isl_m, idx_start_m, cnt_isl_m = np.unique(s_isl_m, return_index=True, return_counts=True)
        isl_med_arr = np.full(int(isl_v.max()) + 1, np.nan, dtype=np.float64)
        for ui, st_i, cn_i in zip(u_isl_m.tolist(), idx_start_m.tolist(), cnt_isl_m.tolist()):
            if cn_i >= 8:
                isl_med_arr[int(ui)] = float(np.median(s_val_m[int(st_i) : int(st_i + cn_i)]))
        med_per_row = isl_med_arr[isl_v]
        has_med = np.isfinite(med_per_row)
        if np.any(has_med):
            in_main_band = (~has_med) | (comp_raw_cnt[comp_v] >= 4) | (np.abs(val_v - med_per_row) <= 0.06)
            if np.any(in_main_band):
                isl_has_band = np.zeros(int(isl_v.max()) + 1, dtype=bool)
                isl_has_band[isl_v[in_main_band]] = True
                band_keep = in_main_band | (~isl_has_band[isl_v])
                pos_v = pos_v[band_keep]
                val_v = val_v[band_keep]
                w_v = w_v[band_keep]
                isl_v = isl_v[band_keep]
                comp_v = comp_v[band_keep]
    if comp_v.size == 0:
        return {}

    # 3. 向量化统计每条拓扑母线的合理有效电压量测数、总关联度与最小节点 ID
    comp_counts = np.bincount(comp_v, minlength=n_comp)
    min_req = max(1, int(min_measurements))
    cand_comps = np.flatnonzero(comp_counts >= min_req).astype(np.int64, copy=False)
    if cand_comps.size == 0:
        return {}

    valid_node_mask = (comp_by_pos >= 0) & (comp_by_pos < n_comp) & (isl_by_pos >= 0)
    node_idx_range = np.flatnonzero(valid_node_mask)
    node_comps = comp_by_pos[node_idx_range]
    comp_isl = np.full(n_comp, -1, dtype=np.int64)
    comp_isl[node_comps] = isl_by_pos[node_idx_range]

    comp_deg = np.zeros(n_comp, dtype=np.int64)
    if node_degree is not None:
        deg_arr = np.asarray(node_degree, dtype=np.int64)
        if deg_arr.size == n_nodes:
            np.add.at(comp_deg, node_comps, deg_arr[node_idx_range])

    comp_min_id = np.full(n_comp, np.iinfo(np.int64).max, dtype=np.int64)
    if node_ids is not None:
        id_arr = np.asarray(node_ids, dtype=np.int64)
        if id_arr.size == n_nodes:
            np.minimum.at(comp_min_id, node_comps, id_arr[node_idx_range])
        else:
            np.minimum.at(comp_min_id, node_comps, node_idx_range)
    else:
        np.minimum.at(comp_min_id, node_comps, node_idx_range)

    cand_isl = comp_isl[cand_comps]
    cand_ok = cand_isl >= 0
    if not np.any(cand_ok):
        return {}
    cand_comps = cand_comps[cand_ok]
    cand_isl = cand_isl[cand_ok]
    cand_counts = comp_counts[cand_comps]
    cand_deg = comp_deg[cand_comps]
    cand_min_id = comp_min_id[cand_comps]

    # 按岛分组，优先量测数最多、次之拓扑母线总关联度最高、再按最小节点 ID 确定性破平
    order = np.lexsort((cand_min_id, -cand_deg, -cand_counts, cand_isl))
    sorted_isl = cand_isl[order]
    sorted_comps = cand_comps[order]
    first_in_island = np.empty(sorted_isl.size, dtype=bool)
    first_in_island[0] = True
    first_in_island[1:] = sorted_isl[1:] != sorted_isl[:-1]
    chosen_comps = sorted_comps[first_in_island]

    # 4. 为每岛选定的定电压母线计算稳健均值（>=3 条时先剔除偏离中位数 > outlier_tol 的离群坏数据）
    #    使用一次 O(K log K) 排序切片替代 O(K^2) 逐岛全表扫描，彻底消除万岛场景初始化瓶颈
    chosen_lut = np.zeros(n_comp, dtype=bool)
    chosen_lut[chosen_comps] = True
    chosen_mask = chosen_lut[comp_v]
    sel_comps = comp_v[chosen_mask]
    sel_vals = val_v[chosen_mask]
    sel_ws = w_v[chosen_mask]
    if sel_comps.size == 0:
        return {}

    order_v = np.argsort(sel_comps, kind="mergesort")
    sc = sel_comps[order_v]
    sv = sel_vals[order_v]
    sw = sel_ws[order_v]
    change = np.empty(sc.size, dtype=bool)
    change[0] = True
    change[1:] = sc[1:] != sc[:-1]
    starts = np.flatnonzero(change)
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:]
    ends[-1] = sc.size
    group_comps = sc[starts]
    group_counts = ends - starts

    out: Dict[int, float] = {}
    tol = float(outlier_tol)
    # 每个母线组独立缩放到最大权重为 1，保持组内权重比例，避免极值求和溢出。
    if sample_weights is not None:
        sw /= np.repeat(np.maximum.reduceat(sw, starts), group_counts)
    small_mask = (group_counts < 3) if tol > 0.0 else np.ones(group_counts.size, dtype=bool)
    if np.any(small_mask):
        # 按独立分组 reduceat 归约，彻底消除跨孤岛大权重差异引起的浮点 cumsum 差分相消归零
        w_grp = np.add.reduceat(sw, starts)
        wv_grp = np.add.reduceat(sw * sv, starts)
        s_idx = np.flatnonzero(small_mask)
        s_wsum = w_grp[s_idx]
        s_means = wv_grp[s_idx] / s_wsum
        np.clip(s_means, v_lo, v_hi, out=s_means)
        for c_id, ref_v in zip(group_comps[s_idx].tolist(), s_means.tolist()):
            out[int(c_id)] = float(ref_v)

    if tol > 0.0 and not np.all(small_mask):
        large_idx = np.flatnonzero(~small_mask)
        for gi in large_idx.tolist():
            st_g, en_g = int(starts[gi]), int(ends[gi])
            vals = sv[st_g:en_g]
            ws_g = sw[st_g:en_g]
            # 加权中位数（兼容异权同母线）+ outlier_tol 内点加权均值
            ord_g = np.argsort(vals)
            v_s = vals[ord_g]
            w_s = ws_g[ord_g]
            cum_w = np.cumsum(w_s)
            med_pos = int(np.searchsorted(cum_w, 0.5 * float(cum_w[-1])))
            med = float(v_s[min(med_pos, v_s.size - 1)])
            in_m = np.abs(vals - med) <= tol
            if np.any(in_m):
                w_in = ws_g[in_m]
                ref_v = float(np.dot(w_in, vals[in_m]) / float(np.sum(w_in)))
            else:
                ref_v = med
            out[int(group_comps[gi])] = min(max(ref_v, v_lo), v_hi)
    return out


def compute_schweppe_gm_weights(
    H,
    residual: np.ndarray,
    base_weights: np.ndarray,
    active_real_mask: np.ndarray,
    huber_k: float,
    *,
    current_weights: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, bool]:
    """计算杠杆感知的 Schweppe-GM (Generalized M-estimator) 预白化稳健权重。

    利用 O(nnz) 列能量对角近似杠杆率 h_tilde_i = clip(sum_j w_i H_ij^2 / sum_r w_r H_rj^2, 0, 0.90)，
    构造冗余度预白化尺度 psi_i = sqrt(1 - h_tilde_i)，对满足 sqrt(w_i)|r_i| / psi_i > huber_k 的
    活跃真实量测按比例降权，有效克服普通 Huber IRLS 对高杠杆支路粗差失明的问题。
    """
    w_base = np.asarray(base_weights, dtype=np.float64)
    w_out_src = w_base if current_weights is None else np.asarray(current_weights, dtype=np.float64)
    r_vec = np.asarray(residual, dtype=np.float64)
    real_m = np.asarray(active_real_mask, dtype=bool)
    hk = float(huber_k)
    if w_base.size == 0 or hk <= 0.0 or not np.any(real_m):
        return w_out_src, False

    w_pos = np.where(np.isfinite(w_base) & (w_base > 0.0), w_base, 0.0)
    nonfinite_w = (~np.isfinite(w_out_src)) | (w_out_src < 0.0)
    psi = np.ones(w_base.size, dtype=np.float64)
    if H is not None and is_sparse_matrix(H) and int(H.shape[0]) == w_base.size and int(H.nnz) > 0:
        try:
            H_csr = H if getattr(H, "format", None) == "csr" else H.tocsr()
            if not getattr(H_csr, "has_canonical_format", True):
                H_csr = H_csr.copy()
                H_csr.sum_duplicates()
            row_nnz = np.diff(H_csr.indptr)
            multi_col_mask = real_m & (row_nnz >= 2)
            if np.any(multi_col_mask):
                # 截断紧约束零注入超高权重 (1e8)，仅对两端状态列均具备外部真实支撑 (ext_e >= 0.05 * med_w) 的冗余支路施加杠杆白化；
                # 若某端节点仅靠极弱伪量测支撑 (ext_e << med_w，即通往盲区子树的唯一真实桥梁测点)，保持 psi_i=1 防止初值步切断盲区基准传递。
                real_pos_w = w_pos[real_m & (w_pos > 0.0)]
                med_w = float(np.median(real_pos_w)) if real_pos_w.size > 0 else 1.0
                w_lev = np.minimum(w_pos, max(20.0 * med_w, 1.0))
                min_ext_gate = 0.05 * med_w
                psi_nat = (
                    NATIVE_SCHWEPPE_GM_PSI(
                        H_csr.indptr,
                        H_csr.indices,
                        H_csr.data,
                        w_lev,
                        real_m,
                        int(H_csr.shape[1]),
                        min_ext_gate,
                    )
                    if (NATIVE_SCHWEPPE_GM_PSI is not None and IS_NATIVE_KERNELS_AVAILABLE())
                    else None
                )
                if psi_nat is not None:
                    psi = psi_nat
                else:
                    nnz_used = int(H_csr.indptr[-1])
                    row_ids_nnz = np.repeat(np.arange(w_base.size, dtype=np.intp), row_nnz)
                    w_lev_e = w_lev[row_ids_nnz]
                    safe_h_dat = np.where(w_lev_e > 0.0, np.asarray(H_csr.data[:nnz_used], dtype=np.float64), 0.0)
                    wh_sq_e = w_lev_e * (safe_h_dat * safe_h_dat)
                    wh_sq_e = np.where(np.isfinite(wh_sq_e) & (wh_sq_e > 0.0), wh_sq_e, 0.0)
                    idx_nnz = H_csr.indices[:nnz_used]
                    col_e = np.asarray(
                        np.bincount(idx_nnz, weights=wh_sq_e, minlength=int(H_csr.shape[1])),
                        dtype=np.float64,
                    )
                    inv_col_e = np.where(col_e > 1.0e-15, 1.0 / np.maximum(col_e, 1.0e-15), 0.0)
                    # 向量化校验每行非零元所在列的外部支撑能量 col_e[col] - w_lev[row] * H_ij^2 >= min_ext_gate
                    ext_nnz = col_e[idx_nnz] - wh_sq_e
                    bad_bridge_rows = np.zeros(w_base.size, dtype=bool)
                    bad_nnz = (~np.isfinite(ext_nnz)) | (ext_nnz < min_ext_gate)
                    if np.any(bad_nnz):
                        bad_bridge_rows[row_ids_nnz[bad_nnz]] = True
                    safe_gm_mask = multi_col_mask & (~bad_bridge_rows)
                    if np.any(safe_gm_mask):
                        row_sq_w = sparse_row_sq_sum(H_csr, inv_col_e)
                        safe_row_sq_w = np.where((w_lev > 0.0) & np.isfinite(row_sq_w), row_sq_w, 0.0)
                        h_tilde = np.clip(safe_row_sq_w * w_lev, 0.0, 0.85)
                        h_tilde = np.where(np.isfinite(h_tilde), h_tilde, 0.0)
                        psi[safe_gm_mask] = np.sqrt(1.0 - h_tilde[safe_gm_mask])
        except Exception:
            psi = np.ones(w_base.size, dtype=np.float64)

    safe_abs_r = np.where(w_pos > 0.0, np.abs(r_vec), 0.0)
    s_gm = (np.sqrt(w_pos) * safe_abs_r) / np.maximum(psi, 0.35)
    nonfinite_r = real_m & (w_pos > 0.0) & (~np.isfinite(s_gm))
    big = real_m & (w_pos > 0.0) & np.isfinite(s_gm) & (s_gm > hk)
    if not (np.any(big) or np.any(nonfinite_r) or np.any(nonfinite_w)):
        return w_out_src, False
    w_eff = w_out_src.copy()
    if np.any(nonfinite_w):
        w_eff[nonfinite_w] = 0.0
    if np.any(big):
        w_eff[big] = w_pos[big] * (hk / s_gm[big])
    if np.any(nonfinite_r):
        w_eff[nonfinite_r] = 0.0
    return w_eff, True


def run_huber_irls_warmup(
    evaluate_fn,
    residual_fn,
    jacobian_fn,
    x0: np.ndarray,
    base_weights: np.ndarray,
    protected_mask: np.ndarray,
    *,
    v_cols: Optional[np.ndarray] = None,
    a_cols: Optional[np.ndarray] = None,
    v_min: float = 0.1,
    v_max: float = 1.9,
    a_min_rad: float = -float(np.deg2rad(270.0)),
    a_max_rad: float = float(np.deg2rad(270.0)),
    max_iter: int = 15,
    huber_k: float = 3.0,
    tol: float = 1e-4,
    shared_aat_solver: Optional[CholmodAAtNormalEquationSolver] = None,
    shared_aat_plan: Optional[CholmodAAtNormalEquationPlan] = None,
    redescending_cauchy: bool = False,
    group_ids: Optional[np.ndarray] = None,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """当初始纯 WLS 未收敛时，执行轻量 Huber IRLS 稳健热身，抑制大坏数据拉偏并产出稳健状态与残差。

    仅对非保护真实量测（``~protected_mask``）按 Huber 准则降权，物理等式约束与伪量测权重保持不变；
    求解完成后交回精确纯 WLS 迭代获取严格的最小二乘解。
    """
    x = np.array(x0, dtype=np.float64, copy=True)
    w_base = np.asarray(base_weights, dtype=np.float64)
    prot = np.asarray(protected_mask, dtype=bool)
    n_meas = int(w_base.size)
    if x.size == 0 or n_meas == 0:
        return None
    vc = np.asarray(v_cols, dtype=np.intp) if v_cols is not None else np.empty(0, dtype=np.intp)
    ac = np.asarray(a_cols, dtype=np.intp) if a_cols is not None else np.empty(0, dtype=np.intp)

    def _oob(vec: np.ndarray) -> bool:
        if vc.size:
            vp = vec[vc]
            if (not np.all(np.isfinite(vp))) or float(vp.min()) < v_min or float(vp.max()) > v_max:
                return True
        if ac.size:
            ap = vec[ac]
            if (not np.all(np.isfinite(ap))) or float(ap.min()) < a_min_rad or float(ap.max()) > a_max_rad:
                return True
        return False

    if _oob(x):
        return None

    z_est = np.empty(n_meas, dtype=np.float64)
    res = np.empty(n_meas, dtype=np.float64)
    cand_z = np.empty(n_meas, dtype=np.float64)
    cand_r = np.empty(n_meas, dtype=np.float64)

    evaluate_fn(x, z_est)
    residual_fn(z_est, res)
    active_init_m = w_base > 0.0
    if (not np.any(active_init_m & np.isfinite(res))) or np.any(prot & active_init_m & (~np.isfinite(res))):
        return None

    use_aat = True
    _owns_aat_solver = shared_aat_solver is None
    aat_solver = (
        shared_aat_solver
        if shared_aat_solver is not None
        else CholmodAAtNormalEquationSolver(assume_fixed_pattern=False, ordering_method="auto", multi_solve=True)
    )
    aat_plan = shared_aat_plan
    normal_solver = NormalEquationSolver()
    lam = 0.0

    w_cauchy_cached: Optional[np.ndarray] = None
    try:
        for _it in range(1, max(1, int(max_iter)) + 1):
            if _oob(x):
                break
            H = jacobian_fn(x)
            if redescending_cauchy:
                # 渐进非凸化（GNC）两阶段红降 Cauchy IRLS：
                # 阶段 1（前 4 步）：先用去霸权等权化权重 w_base 将平启动状态拉入全局潮流吸引域，防止平启动大残差误杀健康重载支路；
                # 阶段 2（第 5 步起）：每 2 步刷新一次按组稳健尺度驱动的强红降 Cauchy 权重 1/(1+(u/c)^2)，
                # 彻底解除 50~100x 异构高权反号/归零粗差霸权绑架，且保持单轮牛顿步长单调稳定收敛。
                if _it <= 4:
                    w_cur = w_base.copy()
                    # 阶段 1 同样清零非有限残差对应的非保护实测权重，防 0*NaN / Inf 毒化首轮目标值与正规方程
                    bad_nonfin_s1 = (~prot) & (w_base > 0.0) & (~np.isfinite(res))
                    if np.any(bad_nonfin_s1):
                        w_cur[bad_nonfin_s1] = 0.0
                elif w_cauchy_cached is None or ((_it - 5) % 2 == 0):
                    w_base_pos = np.where(np.isfinite(w_base) & (w_base > 0.0), w_base, 0.0)
                    u_rc = np.sqrt(w_base_pos) * np.where(w_base_pos > 0.0, np.abs(res), 0.0)
                    w_cur = w_base_pos.copy()
                    # 非有限残差对应的非保护实测显式清零权重，防止 NaN/Inf 残差以原始高权污染正规方程
                    bad_nonfin_rc = (~prot) & (w_base_pos > 0.0) & (~np.isfinite(u_rc))
                    if np.any(bad_nonfin_rc):
                        w_cur[bad_nonfin_rc] = 0.0
                    c_mult_rc = max(2.0, float(huber_k))
                    real_rc_m = (~prot) & (w_base_pos > 0.5) & (w_base_pos <= 1.0e5) & np.isfinite(u_rc)
                    g_rc = (
                        np.asarray(group_ids, dtype=np.int64).ravel()
                        if (group_ids is not None and int(np.asarray(group_ids).size) == n_meas)
                        else None
                    )
                    if np.any(real_rc_m):
                        _sig_rc_global = max(0.5, float(robust_half_normal_scale(u_rc[real_rc_m])))
                        if g_rc is not None:
                            for _gv_rc in np.unique(g_rc[real_rc_m]).tolist():
                                _mg_rc = real_rc_m & (g_rc == int(_gv_rc))
                                # 样本数 >= 8 用组内稳健尺度，< 8 的小物理组回退全局尺度，防强粗差免降权
                                _sig_rc = (
                                    max(0.5, float(robust_half_normal_scale(u_rc[_mg_rc])))
                                    if int(np.count_nonzero(_mg_rc)) >= 8
                                    else _sig_rc_global
                                )
                                _c_rc = c_mult_rc * _sig_rc
                                w_cur[_mg_rc] = w_base[_mg_rc] / (1.0 + (u_rc[_mg_rc] / _c_rc) ** 2)
                        else:
                            _c_rc = c_mult_rc * _sig_rc_global
                            w_cur[real_rc_m] = w_base[real_rc_m] / (1.0 + (u_rc[real_rc_m] / _c_rc) ** 2)
                    w_cauchy_cached = w_cur
                else:
                    w_cur = w_cauchy_cached
            else:
                # 在中大型高噪网络（>=20 条非保护普通实测）上按 50% 崩溃点稳健尺度自适应放大 huber_k，
                # 避免 5%~30% 全量测随机偏差下误压大多数正常量测权重，同时对极小网与多能求解器保持标准 Schweppe-GM 语义。
                real_w_m = (~prot) & (w_base > 0.0) & (w_base <= 1.0e5)
                if int(np.count_nonzero(real_w_m)) >= 20:
                    u_hub_bg = np.sqrt(w_base[real_w_m]) * np.abs(res[real_w_m])
                    bg_hub_it = max(1.0, float(robust_half_normal_scale(u_hub_bg[np.isfinite(u_hub_bg)])))
                    eff_huber_k = float(huber_k) * bg_hub_it
                else:
                    eff_huber_k = float(huber_k)
                w_cur, _ = compute_schweppe_gm_weights(
                    H,
                    res,
                    w_base,
                    (~prot) & (w_base > 0.0),
                    eff_huber_k,
                )
            safe_res_hub = np.where(w_cur > 0.0, res, 0.0)
            obj = float(np.dot(w_cur, safe_res_hub * safe_res_hub))
            if not np.isfinite(obj):
                break
            norm_op = None
            gain = None
            if use_aat and is_sparse_matrix(H):
                try:
                    if aat_plan is None or tuple(H.shape) != aat_plan.shape or int(H.nnz) != int(aat_plan.h_indices.size):
                        _pattern_rebuilt = aat_plan is not None
                        aat_plan = CholmodAAtNormalEquationPlan.from_jacobian(H)
                        if _pattern_rebuilt and aat_solver is not None:
                            if hasattr(aat_solver, "invalidate_cached_factor"):
                                aat_solver.invalidate_cached_factor()
                            if hasattr(aat_solver, "_reset_pardiso"):
                                aat_solver._reset_pardiso()
                            aat_solver._cholmod_factor = None
                            aat_solver._cholmod_pattern = None
                            aat_solver._cholmod_shape_nnz = None
                    try:
                        norm_op, rhs = aat_plan.assemble(
                            H,
                            safe_res_hub,
                            w_cur,
                            uniform_weight=None,
                            weights_are_uniform=False,
                            weighted_residual=None,
                            assume_fixed_weights=False,
                            copy_rhs=False,
                            assume_pattern_matches=False,
                        )
                    except ValueError:
                        # 同 (shape, nnz) 但非零拓扑变动时安全重建 plan 并同步失效旧符号因子，严禁静默错位装配
                        aat_plan = CholmodAAtNormalEquationPlan.from_jacobian(H)
                        if aat_solver is not None:
                            if hasattr(aat_solver, "invalidate_cached_factor"):
                                aat_solver.invalidate_cached_factor()
                            if hasattr(aat_solver, "_reset_pardiso"):
                                aat_solver._reset_pardiso()
                            aat_solver._cholmod_factor = None
                            aat_solver._cholmod_pattern = None
                            aat_solver._cholmod_shape_nnz = None
                        norm_op, rhs = aat_plan.assemble(
                            H,
                            safe_res_hub,
                            w_cur,
                            uniform_weight=None,
                            weights_are_uniform=False,
                            weighted_residual=None,
                            assume_fixed_weights=False,
                            copy_rhs=False,
                            assume_pattern_matches=True,
                        )
                except Exception:
                    use_aat = False
                    aat_plan = None
            if norm_op is None:
                gain, rhs = build_normal_equations(H, safe_res_hub, w_cur)

            accepted = False
            try_lam = lam
            has_cholmod_hub = is_aat_normal_solver_available()
            for _ls in range(10):
                if norm_op is not None:
                    allow_slow = (not has_cholmod_hub) or (x.size < 500) or (try_lam >= 10.0)
                    dx, _ = aat_solver.solve(
                        norm_op,
                        rhs,
                        return_factor_diag=False,
                        damping=try_lam,
                        allow_slow_fallback=allow_slow,
                    )
                else:
                    # 通过 normal_solver.solve(..., damping=try_lam) 传递阻尼，保留异构权重列均衡与统一退避逻辑
                    dx, _ = normal_solver.solve(gain, rhs, return_factor_diag=False, damping=try_lam)
                if dx.size == 0 or not np.all(np.isfinite(dx)):
                    try_lam = max(try_lam * 10.0, 1e-3)
                    if try_lam > 1e5:
                        break
                    continue
                max_dx = float(np.max(np.abs(dx)))
                if max_dx < tol and try_lam == 0.0 and ((not redescending_cauchy) or _it >= 6):
                    return x, res, z_est
                early_dx_stop = 1e-3 if redescending_cauchy else 1e-2
                if _it >= (11 if redescending_cauchy else 4) and max_dx < early_dx_stop and try_lam == 0.0 and not _oob(x):
                    # Huber/Cauchy 仅负责将发散或被高权霸主拉偏的初值拉回稳健吸引域，稳定后即提前交回精确 WLS 完成二次收敛
                    return x, res, z_est
                s = 1.0
                if vc.size:
                    dv_m = float(np.max(np.abs(dx[vc])))
                    if dv_m > 0.35:
                        s = min(s, 0.35 / dv_m)
                if ac.size:
                    da_m = float(np.max(np.abs(dx[ac])))
                    if da_m > 0.75:
                        s = min(s, 0.75 / da_m)
                cand = x + s * dx
                if _oob(cand):
                    try_lam = max(try_lam * 10.0, 1e-3)
                    if try_lam > 1e5:
                        break
                    continue
                evaluate_fn(cand, cand_z)
                residual_fn(cand_z, cand_r)
                safe_cand_r = np.where(w_cur > 0.0, cand_r, 0.0)
                cand_obj = float(np.dot(w_cur, safe_cand_r * safe_cand_r))
                if np.isfinite(cand_obj) and cand_obj <= obj + max(1e-12, 1e-10 * (abs(obj) + 1.0)):
                    x = cand
                    z_est, cand_z = cand_z, z_est
                    res, cand_r = cand_r, res
                    accepted = True
                    if s == 1.0:
                        lam = 0.0 if try_lam <= 1e-5 else try_lam * 0.25
                    else:
                        lam = max(try_lam, 1e-3)
                    if max_dx < tol and try_lam > 0.0:
                        lam = 0.0
                    break
                try_lam = max(try_lam * 5.0, 1e-3)
                if try_lam > 1e5:
                    break
            if not accepted:
                break
        return x, res, z_est
    finally:
        if _owns_aat_solver and hasattr(aat_solver, "_reset_pardiso"):
            try:
                aat_solver._reset_pardiso()
            except Exception:
                pass
        elif (not _owns_aat_solver) and aat_solver is not None:
            # 外部共享求解器在 Huber 降权态上可能覆写数值因子并推进无阻尼失败计数，退出时仅清脏数值因子与预判状态（保留符号分析）
            if hasattr(aat_solver, "invalidate_cached_factor"):
                try:
                    aat_solver.invalidate_cached_factor()
                except Exception:
                    pass
            if hasattr(aat_solver, "reset_undamped_prediction_state"):
                try:
                    aat_solver.reset_undamped_prediction_state()
                except Exception:
                    pass


def screen_huber_warmup_outliers(
    r_hub: np.ndarray,
    base_weights: np.ndarray,
    prot_hub: np.ndarray,
    base_threshold: float,
    *,
    group_ids: Optional[np.ndarray] = None,
    z_values: Optional[np.ndarray] = None,
    z_est: Optional[np.ndarray] = None,
    hub_healthy: bool = True,
    extreme_multiplier: float = 2.5,
    min_score: float = 8.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """基于物理量纲分桶与大网 FWER 自适应门槛筛选 Huber 预热高置信极端粗差。

    消除仅按权重数量级混桶导致的电压/潮流尺度坍缩假阳性：复用 ``compute_adaptive_bad_threshold``
    完成跨物理通道解耦、异构权重分桶与规模多重检验抬升，仅筛出同时超越分桶安全门槛
    ``extreme_multiplier`` 倍且加权残差高于 ``min_score`` 的极端粗差候选，返回按严重度降序排列的
    ``(cand_rows, cand_scores)``。
    """
    r_arr = np.asarray(r_hub, dtype=np.float64).ravel()
    w_arr = np.asarray(base_weights, dtype=np.float64).ravel()
    p_arr = np.asarray(prot_hub, dtype=bool).ravel()
    if r_arr.size == 0 or r_arr.size != w_arr.size or p_arr.size != w_arr.size:
        return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.float64)

    w_pos = np.where(np.isfinite(w_arr) & (w_arr > 0.0), w_arr, 0.0)
    wres_h = np.sqrt(w_pos) * np.where(w_pos > 0.0, np.abs(r_arr), 0.0)
    real_m = (~p_arr) & (w_pos > 0.0) & np.isfinite(wres_h)
    n_real = int(np.count_nonzero(real_m))
    if n_real == 0:
        return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.float64)

    g_use = (
        np.asarray(group_ids, dtype=np.int64).ravel()
        if (group_ids is not None and int(np.asarray(group_ids).size) == r_arr.size)
        else None
    )
    eff_thr, per_row_thr = compute_adaptive_bad_threshold(
        float(base_threshold),
        n_real,
        normalized=wres_h,
        weights=w_arr,
        residual=r_arr,
        active_mask=real_m,
        protected_mask=p_arr,
        group_ids=g_use,
        z_values=z_values,
        z_est=z_est,
        min_bucket_size=12 if g_use is not None else 20,
    )
    row_thr = (
        np.asarray(per_row_thr, dtype=np.float64)
        if (per_row_thr is not None and int(np.asarray(per_row_thr).size) == r_arr.size)
        else np.full(r_arr.size, float(eff_thr), dtype=np.float64)
    )
    # 物理通道逐桶稳健噪声下界兜底：即使单通道规模较小或同权分布，仍按 (物理通道 × 权重数量级) 独立防护，
    # 严禁将电压与功率/电流混在同一尺度桶中稀释电压背景噪声。
    r_idx = np.flatnonzero(real_m)
    w_bkt = np.clip(np.floor(np.log10(np.maximum(w_arr[r_idx], 1.0e-12))).astype(np.int64), -32, 31)
    bkt_key = (g_use[r_idx] * 64 + (w_bkt + 32)) if g_use is not None else w_bkt
    for bk in np.unique(bkt_key).tolist():
        bm = bkt_key == int(bk)
        if int(np.count_nonzero(bm)) >= 6:
            sc_bk = max(1.0, float(robust_half_normal_scale(wres_h[r_idx[bm]])))
            row_thr[r_idx[bm]] = np.maximum(row_thr[r_idx[bm]], float(eff_thr) * sc_bk)

    mult = float(extreme_multiplier) if hub_healthy else max(float(extreme_multiplier), 3.0)
    hard_thr = np.maximum(row_thr * mult, max(float(min_score), float(eff_thr) * mult))
    cand = np.flatnonzero(real_m & (wres_h > hard_thr))
    if cand.size == 0:
        return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.float64)

    eff_scores = wres_h / np.maximum(row_thr / max(float(eff_thr), 1.0), 1.0)
    order = cand[np.argsort(-eff_scores[cand], kind="stable")]
    return order.astype(np.intp, copy=False), eff_scores[order].astype(np.float64, copy=False)


def compute_active_column_degrees(
    H,
    active_mask: np.ndarray,
    weights: np.ndarray,
) -> Optional[np.ndarray]:
    """统计当前活跃（有效且权重大于零）量测在稀疏雅可比矩阵各状态列上的非零覆盖度。"""
    if H is None or not is_sparse_matrix(H):
        return None
    n_rows, n_cols = int(H.shape[0]), int(H.shape[1])
    if n_cols == 0:
        return np.empty(0, dtype=np.int32)
    mask_arr = np.asarray(active_mask, dtype=bool)
    w_arr = np.asarray(weights, dtype=np.float64)
    if mask_arr.size != n_rows or w_arr.size != n_rows:
        return None
    act = mask_arr & (w_arr > 0.0)
    H_csr = H if getattr(H, "format", None) == "csr" else H.tocsr()
    act_rows = np.flatnonzero(act)
    if act_rows.size == 0:
        return np.zeros(n_cols, dtype=np.int32)
    sub = clean_sparse_explicit_zeros(H_csr[act_rows])
    return np.bincount(sub.indices, minlength=n_cols).astype(np.int32, copy=False)


def filter_batch_preserving_column_coverage(
    H_csr,
    candidate_rows: Sequence[int],
    col_degrees: Optional[np.ndarray],
) -> Tuple[List[int], List[int]]:
    """按候选顺序贪心筛选不会使任何状态列活跃覆盖度归零的安全删除子批。

    返回 ``(safe_local_indices, blocked_local_indices)``，均为 ``candidate_rows`` 的局部下标。
    单条或多条删除若会导致原本有支撑的状态列覆盖度归零，必然引起正规方程严格奇异，
    此处在 O(nnz) 微秒级前置拦截，避免删除临界量测或同时删除临界量测对。
    """
    n_cand = len(candidate_rows)
    if n_cand == 0 or H_csr is None or col_degrees is None:
        return list(range(n_cand)), []
    indptr = H_csr.indptr
    indices = H_csr.indices
    h_data = H_csr.data
    n_rows = int(H_csr.shape[0])
    n_cols = int(col_degrees.size)
    pending_dec: Dict[int, int] = {}
    safe_idx: List[int] = []
    blocked_idx: List[int] = []
    for local_i, raw_row in enumerate(candidate_rows):
        r = int(raw_row)
        if not (0 <= r < n_rows):
            safe_idx.append(local_i)
            continue
        rs, re = int(indptr[r]), int(indptr[r + 1])
        cols = indices[rs:re]
        vals = h_data[rs:re]
        if cols.size and np.any(vals == 0.0):
            cols = cols[vals != 0.0]
        if cols.size == 0:
            safe_idx.append(local_i)
            continue
        # 去重以防稀疏矩阵存在重复列项
        uniq_cols = cols if cols.size <= 1 else np.unique(cols)
        would_zero = False
        for c_val in uniq_cols:
            c = int(c_val)
            if 0 <= c < n_cols:
                deg = int(col_degrees[c])
                if deg > 0 and (deg - pending_dec.get(c, 0)) <= 1:
                    would_zero = True
                    break
        if would_zero:
            blocked_idx.append(local_i)
        else:
            safe_idx.append(local_i)
            for c_val in uniq_cols:
                c = int(c_val)
                if 0 <= c < n_cols and int(col_degrees[c]) > 0:
                    pending_dec[c] = pending_dec.get(c, 0) + 1
    return safe_idx, blocked_idx


def filter_batch_preserving_collinear_voltage_anchors(
    H_csr,
    candidate_rows: Sequence[int],
    active_mask: np.ndarray,
    masked_weights: np.ndarray,
    meas_type_codes: np.ndarray,
    voltage_meas_codes: Sequence[int],
    z_values: Optional[np.ndarray] = None,
    ref_voltage_groups: Optional[np.ndarray] = None,
) -> Tuple[List[int], List[int]]:
    """防止同一节点上的多条共线直接电压表计（如 DCNode V 与 DCDCConverter V_TO）在同批次内被全部删光。

    同时覆盖两类直接电压锚点：
    1. 属于待求电压状态列的单列直接电压行（按雅可比列号分组）；
    2. 挂载在固定参考电压母线（ref_voltages，在雅可比中为零行）上的直接电压行（按 ref_voltage_groups 分组）。
    若某电压锚点当前活跃直接电压表计计数 >= 1 且候选批试图将其一次性清空，则按与标称电压 1.0 p.u.
    的偏离度保留最接近 1.0 p.u. 的一条作为锚点，仅放行偏离更大的候选行。
    """
    n_cand = len(candidate_rows)
    if n_cand == 0 or H_csr is None:
        return list(range(n_cand)), []
    v_code_set = {int(c) for c in voltage_meas_codes}
    indptr = H_csr.indptr
    indices = H_csr.indices
    h_data = H_csr.data
    n_rows = int(H_csr.shape[0])
    ref_g_arr = (
        np.asarray(ref_voltage_groups, dtype=np.int64)
        if (ref_voltage_groups is not None and int(np.asarray(ref_voltage_groups).size) == n_rows)
        else None
    )

    # 识别候选批中的单列直接电压量测行（非负组号=状态列号，负组号=-(1+ref_comp) 固定参考母线）
    cand_v_by_group: Dict[int, List[Tuple[int, int]]] = {}
    for local_i, raw_row in enumerate(candidate_rows):
        r = int(raw_row)
        if not (0 <= r < n_rows):
            continue
        if int(meas_type_codes[r]) not in v_code_set:
            continue
        if ref_g_arr is not None and int(ref_g_arr[r]) >= 0:
            cand_v_by_group.setdefault(-(1 + int(ref_g_arr[r])), []).append((local_i, r))
            continue
        rs, re = int(indptr[r]), int(indptr[r + 1])
        cols = indices[rs:re]
        vals = h_data[rs:re]
        if cols.size and np.any(vals == 0.0):
            cols = cols[vals != 0.0]
        uniq_c = cols if cols.size <= 1 else np.unique(cols)
        if uniq_c.size == 1:
            cand_v_by_group.setdefault(int(uniq_c[0]), []).append((local_i, r))

    # 状态列仅需关注候选中出现 >= 2 次的组；固定参考母线即使仅 1 条候选也必须防删光最后 1 条
    target_groups = {
        g for g, lst in cand_v_by_group.items()
        if (g < 0) or (len(lst) >= 2)
    }
    if not target_groups:
        return list(range(n_cand)), []

    active_v_rows = np.flatnonzero(
        np.asarray(active_mask, dtype=bool)
        & (np.asarray(masked_weights, dtype=np.float64) > 0.0)
        & np.isin(meas_type_codes, list(v_code_set))
    )
    v_group_deg: Dict[int, int] = {g: 0 for g in target_groups}
    for r_act in active_v_rows.tolist():
        if not (0 <= r_act < n_rows):
            continue
        if ref_g_arr is not None and int(ref_g_arr[r_act]) >= 0:
            g0 = -(1 + int(ref_g_arr[r_act]))
            if g0 in v_group_deg:
                v_group_deg[g0] += 1
            continue
        rs, re = int(indptr[r_act]), int(indptr[r_act + 1])
        cols = indices[rs:re]
        vals = h_data[rs:re]
        if cols.size and np.any(vals == 0.0):
            cols = cols[vals != 0.0]
        uniq_c = cols if cols.size <= 1 else np.unique(cols)
        if uniq_c.size == 1:
            c0 = int(uniq_c[0])
            if c0 in v_group_deg:
                v_group_deg[c0] += 1

    blocked_local: set[int] = set()
    z_arr = np.asarray(z_values, dtype=np.float64) if z_values is not None else None
    for g, lst in cand_v_by_group.items():
        if g not in target_groups:
            continue
        tot_v = v_group_deg.get(g, 0)
        min_tot = 1 if g < 0 else 2
        if tot_v >= min_tot and len(lst) >= tot_v:
            # 试图删光该节点全部直接电压表计：保留最接近标称电压 1.0 p.u. 的那一条
            def _dev_from_nom(item: Tuple[int, int]) -> Tuple[float, int]:
                loc_i, r_idx = item
                if z_arr is not None and 0 <= r_idx < z_arr.size and np.isfinite(z_arr[r_idx]):
                    return (abs(float(z_arr[r_idx]) - 1.0), -loc_i)
                return (float("inf"), -loc_i)

            keep_item = min(lst, key=_dev_from_nom)
            blocked_local.add(keep_item[0])

    if not blocked_local:
        return list(range(n_cand)), []
    safe_idx = [i for i in range(n_cand) if i not in blocked_local]
    blocked_idx = sorted(blocked_local)
    return safe_idx, blocked_idx


def partition_single_degree_critical_rows(
    H_csr,
    candidate_rows: Sequence[int],
    col_degrees: Optional[np.ndarray],
) -> Tuple[List[int], List[int]]:
    """O(nnz) 前置分离单度支撑临界行（单独删除该行即令某状态列活跃覆盖度归零）。

    返回 ``(usable_local_indices, single_degree_local_indices)``，均为 ``candidate_rows`` 的局部下标。
    由于坏数据剔除过程中列覆盖度单调不增，``single_degree_local_indices`` 对应的行在当前及后续轮次均不可删除，
    必须在进入拓扑批选前隔离并记入保护集，防止其占据候选队首虚抬门限或封锁邻域。
    """
    n_cand = len(candidate_rows)
    if n_cand == 0 or H_csr is None or col_degrees is None:
        return list(range(n_cand)), []
    indptr = H_csr.indptr
    indices = H_csr.indices
    h_data = H_csr.data
    n_rows = int(H_csr.shape[0])
    n_cols = int(col_degrees.size)
    usable_idx: List[int] = []
    single_deg_idx: List[int] = []
    for local_i, raw_row in enumerate(candidate_rows):
        r = int(raw_row)
        if not (0 <= r < n_rows):
            usable_idx.append(local_i)
            continue
        rs, re = int(indptr[r]), int(indptr[r + 1])
        cols = indices[rs:re]
        vals = h_data[rs:re]
        if cols.size and np.any(vals == 0.0):
            cols = cols[vals != 0.0]
        if cols.size == 0:
            usable_idx.append(local_i)
            continue
        if cols.size == 1:
            c0 = int(cols[0])
            if 0 <= c0 < n_cols and int(col_degrees[c0]) == 1:
                single_deg_idx.append(local_i)
            else:
                usable_idx.append(local_i)
            continue
        in_cols = cols[(cols >= 0) & (cols < n_cols)]
        if in_cols.size == 0:
            usable_idx.append(local_i)
            continue
        degs = col_degrees[in_cols]
        if np.any(degs == 1):
            single_deg_idx.append(local_i)
            continue
        if int(np.min(degs)) <= in_cols.size:
            uniq_c, cnt_c = np.unique(in_cols, return_counts=True)
            if np.any((col_degrees[uniq_c] > 0) & (col_degrees[uniq_c] <= cnt_c)):
                single_deg_idx.append(local_i)
                continue
        usable_idx.append(local_i)
    return usable_idx, single_deg_idx


def filter_batch_preserving_structural_rank(
    H,
    active_mask: np.ndarray,
    weights: np.ndarray,
    candidate_rows: Sequence[int],
    *,
    baseline_rank: Optional[int] = None,
    baseline_col_deg: Optional[np.ndarray] = None,
) -> Tuple[List[int], List[int]]:
    """基于二分图最大匹配与横截拟阵（Transversal Matroid）基保持原理筛选极大满秩安全删除子批。

    输入 ``candidate_rows`` 按剔除优先级降序排列（下标 ``0`` 最显著）。
    算法先在保留行集 ``R \\ C`` 上执行 1 次 Cython 最大二分匹配，仅当存在秩缺口 ``d > 0`` 时，
    按逆优先级（优先保留低幅候选、保护高幅真粗差）通过带 Hall 死集记忆化剪枝的交替增广路补齐满秩基，
    单次 O(nnz) 扫描精准剔除混入批次的临界桥测点与临界对冲突，彻底消除盲目前缀折半导致的重复全图匹配与批次退化。

    返回 ``(safe_local_indices, permanent_critical_local_indices)``，均为 ``candidate_rows`` 的局部下标；
    其中 ``permanent_critical_local_indices`` 在删完本批安全行后的剩余图中已成唯一临界桥，后续轮次可永久保护跳过。
    """
    n_cand = len(candidate_rows)
    if n_cand == 0 or H is None or not is_sparse_matrix(H):
        return list(range(n_cand)), []
    n_rows, n_cols = int(H.shape[0]), int(H.shape[1])
    if n_cols == 0:
        return list(range(n_cand)), []
    mask_arr = np.asarray(active_mask, dtype=bool)
    w_arr = np.asarray(weights, dtype=np.float64)
    if mask_arr.size != n_rows or w_arr.size != n_rows:
        return list(range(n_cand)), []

    act_bool = mask_arr & (w_arr > 0.0)
    H_csr = H if getattr(H, "format", None) == "csr" else H.tocsr()
    # 剥离显式 0.0、重复列下标及非有限 NaN/Inf 导数项，防止二分图最大匹配将无效边编入满秩基
    H_csr = clean_sparse_explicit_zeros(H_csr)
    if baseline_rank is None:
        all_act_rows = np.flatnonzero(act_bool)
        if all_act_rows.size == 0:
            return [], []
        target_rank = int(SP_STRUCTURAL_RANK(H_csr[all_act_rows]))
    else:
        target_rank = int(baseline_rank)
    if target_rank <= 0:
        return list(range(n_cand)), []

    # 预处理候选行（去重并记录首次出现下标）
    keep_bool = act_bool.copy()
    valid_cand_entries: List[Tuple[int, int]] = []
    seen_rows: set = set()
    duplicate_of: Dict[int, int] = {}
    first_local_by_row: Dict[int, int] = {}
    passive_safe_locals: set = set()
    for local_i, raw_r in enumerate(candidate_rows):
        r = int(raw_r)
        if not (0 <= r < n_rows) or not act_bool[r]:
            passive_safe_locals.add(local_i)
            continue
        if r in seen_rows:
            duplicate_of[local_i] = first_local_by_row[r]
            continue
        seen_rows.add(r)
        first_local_by_row[r] = local_i
        keep_bool[r] = False
        valid_cand_entries.append((local_i, r))

    if not valid_cand_entries:
        return list(range(n_cand)), []

    keep_rows = np.flatnonzero(keep_bool)
    if keep_rows.size > 0:
        H_keep = H_csr[keep_rows]
        col_to_keep_pos = np.asarray(SP_MAX_BIPARTITE_MATCHING(H_keep, perm_type="row"), dtype=np.int32)
    else:
        col_to_keep_pos = np.full(n_cols, -1, dtype=np.int32)

    matched = int(np.count_nonzero(col_to_keep_pos >= 0))
    if matched >= target_rank:
        if baseline_col_deg is not None and np.asarray(baseline_col_deg).size == n_cols:
            col_deg_after = np.bincount(H_csr[keep_rows].indices, minlength=n_cols) if keep_rows.size else np.zeros(n_cols, dtype=np.int64)
            pos_base = np.asarray(baseline_col_deg) > 0
            if not np.any(col_deg_after[pos_base] == 0):
                return list(range(n_cand)), []
        else:
            return list(range(n_cand)), []

    col_to_row = np.full(n_cols, -1, dtype=np.int32)
    matched_c_mask = col_to_keep_pos >= 0
    if np.any(matched_c_mask):
        col_to_row[matched_c_mask] = keep_rows[col_to_keep_pos[matched_c_mask]].astype(np.int32, copy=False)

    indptr = H_csr.indptr
    indices = H_csr.indices
    dead_col = np.zeros(n_cols, dtype=bool)
    must_keep_locals: set = set()

    # 逆优先级增广：优先征用尾部低显著度候选填补满秩基，最大限度放行前部高显著度真坏数据
    for local_i, r_start in reversed(valid_cand_entries):
        if matched >= target_rank:
            break
        q_rows = [r_start]
        col_parent_row: Dict[int, int] = {}
        row_entry_col: Dict[int, int] = {}
        visited_cols: List[int] = []
        free_col_found = -1
        q_head = 0
        while q_head < len(q_rows):
            r_cur = q_rows[q_head]
            q_head += 1
            rs = int(indptr[r_cur])
            re = int(indptr[r_cur + 1])
            for c_val in indices[rs:re]:
                c = int(c_val)
                if not (0 <= c < n_cols) or dead_col[c] or (c in col_parent_row):
                    continue
                col_parent_row[c] = r_cur
                visited_cols.append(c)
                r_matched = int(col_to_row[c])
                if r_matched < 0:
                    free_col_found = c
                    break
                row_entry_col[r_matched] = c
                q_rows.append(r_matched)
            if free_col_found >= 0:
                break

        if free_col_found >= 0:
            cur_c = free_col_found
            while True:
                p_row = col_parent_row[cur_c]
                prev_m_row = int(col_to_row[cur_c])
                col_to_row[cur_c] = p_row
                if p_row == r_start:
                    break
                cur_c = row_entry_col[p_row]
            matched += 1
            must_keep_locals.add(local_i)
        else:
            for vc in visited_cols:
                dead_col[vc] = True

    # 逆优先级遍历完全部候选后，根据 Berge 定理 matched 已精确等于当前未删全集 H_csr[act_bool] 的最大结构秩；
    # 若外部传入上一状态点的过期 baseline_rank > matched，自动对齐至当前真实最大秩以避免死锁返回空集。
    if matched <= 0:
        return [], []
    if matched < target_rank:
        target_rank = matched

    # 保障列覆盖度不归零（处理 baseline_col_deg 中有支撑但被动未入最大匹配基的极端退化列）
    surviving_bool = keep_bool.copy()
    for local_i, r_val in valid_cand_entries:
        if local_i in must_keep_locals:
            surviving_bool[r_val] = True
    if baseline_col_deg is not None and np.asarray(baseline_col_deg).size == n_cols:
        surv_rows = np.flatnonzero(surviving_bool)
        col_deg_surv = np.bincount(H_csr[surv_rows].indices, minlength=n_cols) if surv_rows.size else np.zeros(n_cols, dtype=np.int64)
        zeroed_cols = set(np.flatnonzero((np.asarray(baseline_col_deg) > 0) & (col_deg_surv == 0)).tolist())
        if zeroed_cols:
            for local_i, r_val in reversed(valid_cand_entries):
                if not zeroed_cols:
                    break
                if local_i in must_keep_locals:
                    continue
                r_cols = indices[indptr[r_val] : indptr[r_val + 1]]
                hit_z = [int(c) for c in r_cols if int(c) in zeroed_cols]
                if hit_z:
                    must_keep_locals.add(local_i)
                    surviving_bool[r_val] = True
                    for hc in hit_z:
                        zeroed_cols.discard(hc)

    # 在删完本批安全行后的剩余图 surviving_bool 上，单列反向 BFS 检定哪些保留候选已成不可替代永久临界桥
    perm_critical: List[int] = []
    if must_keep_locals and len(must_keep_locals) <= 64:
        H_csc = _get_cached_csc_for_graph(H_csr)
        csc_indptr = H_csc.indptr
        csc_indices = H_csc.indices
        row_to_col = np.full(n_rows, -1, dtype=np.int32)
        valid_mc = np.flatnonzero(col_to_row >= 0)
        row_to_col[col_to_row[valid_mc]] = valid_mc.astype(np.int32, copy=False)
        free_surv_row = surviving_bool & (row_to_col < 0)
        no_alt_col = np.zeros(n_cols, dtype=bool)
        for local_i, r_b in valid_cand_entries:
            if local_i not in must_keep_locals:
                continue
            c_b = int(row_to_col[r_b])
            if c_b < 0:
                continue
            if no_alt_col[c_b]:
                perm_critical.append(local_i)
                continue
            q_cols = [c_b]
            seen_c = {c_b}
            found_alt = False
            qc_head = 0
            while qc_head < len(q_cols):
                c_cur = q_cols[qc_head]
                qc_head += 1
                cs = int(csc_indptr[c_cur])
                ce = int(csc_indptr[c_cur + 1])
                for r_val in csc_indices[cs:ce]:
                    rn = int(r_val)
                    if not surviving_bool[rn] or (c_cur == c_b and rn == r_b):
                        continue
                    if free_surv_row[rn]:
                        found_alt = True
                        break
                    cn = int(row_to_col[rn])
                    if cn >= 0 and cn not in seen_c:
                        seen_c.add(cn)
                        if no_alt_col[cn]:
                            continue
                        q_cols.append(cn)
                if found_alt:
                    break
            if not found_alt:
                for sc in seen_c:
                    no_alt_col[sc] = True
                perm_critical.append(local_i)

    safe_locals: List[int] = []
    for local_i in range(n_cand):
        ref_i = duplicate_of.get(local_i, local_i)
        if ref_i in passive_safe_locals or ref_i not in must_keep_locals:
            safe_locals.append(local_i)
    perm_critical.sort()
    return safe_locals, perm_critical


def select_dominant_critical_outliers_for_reanchor(
    H,
    critical_rows: Sequence[int],
    usable_rows: Sequence[int],
    normalized: np.ndarray,
    weights: np.ndarray,
    base_threshold: float,
    *,
    row_thresholds: Optional[np.ndarray] = None,
    protected_mask: Optional[np.ndarray] = None,
    already_reanchored: Optional[set] = None,
    min_eff_ratio: float = 4.5,
    dominance_factor: float = 1.50,
    max_reanchor_per_round: int = 64,
    residual: Optional[np.ndarray] = None,
) -> List[Tuple[int, float]]:
    """基于 1-hop 局部主导性认证筛选不可硬删但确属源头强粗差的拟阵临界行，返回保秩软重锚列表 ``[(row_pos, new_weight), ...]``。

    数学原理：
    - 结构临界行 ``r`` 若置 ``w_r = 0`` 将导致雅可比结构亏秩；但若原封不动保留其高权重 ``w_r``，其巨额粗差会沿紧守恒列向
      1~2 跳邻域正常冗余支路涂抹（Leverage-Masked Smearing），引发邻接好测点连环假阳性误删与终末零注入顶死。
    - 仅当临界行 ``r`` 的有效超阈比 ``q_r = norm_r / thr_r >= min_eff_ratio`` 且严格主导其共享状态列上所有可删候选行时，
      才认证 ``r`` 为源头粗差（排除被可删粗差涂抹的无辜临界行），将其权重平滑重锚至严格正保秩微权
      ``new_w = max(w_r / (1 + q_r^4), min(1e-4 * w_r, 1e-5))``，100% 保持稀疏结构满秩并切断涂抹污染力。
    """
    if not critical_rows or H is None or not is_sparse_matrix(H):
        return []
    norm_arr = np.asarray(normalized, dtype=np.float64).ravel()
    w_arr = np.asarray(weights, dtype=np.float64).ravel()
    n_rows, n_cols = int(H.shape[0]), int(H.shape[1])
    if n_rows == 0 or n_cols == 0 or norm_arr.size != n_rows or w_arr.size != n_rows:
        return []

    H_csr = H if getattr(H, "format", None) == "csr" else H.tocsr()
    indptr = H_csr.indptr
    indices = H_csr.indices
    tau_b = max(float(base_threshold), 1.0)
    r_thr_arr = (
        np.asarray(row_thresholds, dtype=np.float64).ravel()
        if (row_thresholds is not None and np.asarray(row_thresholds).size == n_rows)
        else None
    )
    prot_arr = (
        np.asarray(protected_mask, dtype=bool).ravel()
        if (protected_mask is not None and np.asarray(protected_mask).size == n_rows)
        else None
    )
    res_arr = (
        np.asarray(residual, dtype=np.float64).ravel()
        if (residual is not None and np.asarray(residual).size == n_rows)
        else None
    )
    abs_norm_floor = max(8.5, 2.6 * tau_b)

    def _row_q(r_idx: int) -> float:
        if r_thr_arr is not None:
            raw_t = float(r_thr_arr[r_idx])
            thr_i = max(tau_b, raw_t if math.isfinite(raw_t) else tau_b, 1.0e-12)
        else:
            thr_i = tau_b
        return float(norm_arr[r_idx]) / thr_i

    h_data_arr = np.asarray(H_csr.data, dtype=np.float64)
    # 统计每个状态列上可删候选行的最大有效超阈比，用于 1-hop 局部源头主导性认证（跳过固定稀疏模式中的显式 0.0）
    col_max_usable_q = np.zeros(n_cols, dtype=np.float64)
    for raw_u in usable_rows:
        ru = int(raw_u)
        if not (0 <= ru < n_rows) or not np.isfinite(norm_arr[ru]) or w_arr[ru] <= 0.0:
            continue
        qu = _row_q(ru)
        if not math.isfinite(qu) or qu <= 0.0:
            continue
        u_start, u_end = int(indptr[ru]), int(indptr[ru + 1])
        u_cols = indices[u_start:u_end]
        u_vals = h_data_arr[u_start:u_end]
        for c_val, v_val in zip(u_cols, u_vals):
            if float(v_val) == 0.0:
                continue
            c_i = int(c_val)
            if 0 <= c_i < n_cols and qu > col_max_usable_q[c_i]:
                col_max_usable_q[c_i] = qu

    scored: List[Tuple[float, int, float]] = []
    seen_crit: set = set()
    for raw_c in critical_rows:
        rc = int(raw_c)
        if rc in seen_crit or not (0 <= rc < n_rows):
            continue
        seen_crit.add(rc)
        if already_reanchored is not None and rc in already_reanchored:
            continue
        if prot_arr is not None and bool(prot_arr[rc]):
            continue
        w_cur = float(w_arr[rc])
        n_cur = float(norm_arr[rc])
        if not (np.isfinite(w_cur) and np.isfinite(n_cur)) or w_cur <= 1.0e-4 or n_cur < abs_norm_floor:
            continue
        qc = _row_q(rc)
        if not math.isfinite(qc) or qc < float(min_eff_ratio):
            continue
        c_start, c_end = int(indptr[rc]), int(indptr[rc + 1])
        c_cols = indices[c_start:c_end]
        c_vals = h_data_arr[c_start:c_end]
        max_nbr_q = 0.0
        for c_val, v_val in zip(c_cols, c_vals):
            if float(v_val) == 0.0:
                continue
            c_i = int(c_val)
            if 0 <= c_i < n_cols and col_max_usable_q[c_i] > max_nbr_q:
                max_nbr_q = float(col_max_usable_q[c_i])
        if max_nbr_q > 0.0 and qc < float(dominance_factor) * max_nbr_q:
            # 1-hop 邻域内存在同阶或更显著的可删候选行，先交由常规删行清除可删粗差，避免误伤受涂抹临界好点
            continue
        q_cap = min(qc, 500.0)
        # 保秩微权下界与系统伪量测权重 (0.01) 同阶，避免异构超高权 w_cur=1e4 残留 w=10 将节点抽死在真空下界；
        # 对大物理量纲或高杠杆掩蔽下的强粗差（如蒸汽比焓 ~1500 kJ/kg、热网温度 ~100 °C），利用 WLS 杠杆下界
        # e_eff = max(|r_i|, r_{N,i} / sqrt(w_i)) 还原真实粗差幅值（避免高杠杆压扁表面残差 |r_i| 造成误判），
        # 当 e_eff > 10 时按无量纲等能量封顶 w_energy = max(1e-10, 1e-2 / e_eff^2)，彻底消除 w=0.01 与守恒方程拔河。
        w_floor = min(0.05 * w_cur, 1.0e-2)
        e_eff_c = n_cur / float(np.sqrt(w_cur)) if w_cur > 0.0 else 0.0
        if res_arr is not None:
            r_abs_c = abs(float(res_arr[rc]))
            if np.isfinite(r_abs_c) and r_abs_c > e_eff_c:
                e_eff_c = r_abs_c
        if np.isfinite(e_eff_c) and e_eff_c > 10.0:
            w_energy_cap = max(1.0e-10, 1.0e-2 / (e_eff_c * e_eff_c))
            w_floor = min(w_floor, w_energy_cap)
            new_w = max(min(w_cur / (1.0 + q_cap * q_cap * q_cap * q_cap), w_energy_cap), w_floor, 1.0e-10)
        else:
            new_w = max(w_cur / (1.0 + q_cap * q_cap * q_cap * q_cap), w_floor, 1.0e-4)
        if new_w < 0.10 * w_cur:
            scored.append((qc, rc, float(new_w)))

    if not scored:
        return []
    scored.sort(key=lambda t: t[0], reverse=True)
    return [(rc, nw) for _, rc, nw in scored[: max(1, int(max_reanchor_per_round))]]


def check_active_structural_full_rank(
    H,
    active_mask: np.ndarray,
    weights: np.ndarray,
    *,
    baseline_rank: Optional[int] = None,
    baseline_col_deg: Optional[np.ndarray] = None,
) -> bool:
    """检查剔除坏数据后的活跃雅可比子矩阵是否保持结构秩不降（防临界对/临界环致奇异，兼容含被动零导数列的耦合系统）。"""
    if H is None or not is_sparse_matrix(H):
        return True
    n_rows, n_cols = int(H.shape[0]), int(H.shape[1])
    if n_cols == 0:
        return True
    mask_arr = np.asarray(active_mask, dtype=bool)
    w_arr = np.asarray(weights, dtype=np.float64)
    if mask_arr.size != n_rows or w_arr.size != n_rows:
        return True
    target_rank = n_cols if baseline_rank is None else int(baseline_rank)
    if target_rank <= 0:
        return True
    act_rows = np.flatnonzero(mask_arr & (w_arr > 0.0))
    if act_rows.size < target_rank:
        return False
    H_csr = H if getattr(H, "format", None) == "csr" else H.tocsr()
    sub = clean_sparse_explicit_zeros(H_csr[act_rows])
    col_deg_after = np.bincount(sub.indices, minlength=n_cols)
    if baseline_col_deg is not None and np.asarray(baseline_col_deg).size == n_cols:
        pos_base = np.asarray(baseline_col_deg) > 0
        if np.any(col_deg_after[pos_base] == 0):
            return False
    elif baseline_rank is None and np.any(col_deg_after == 0):
        return False
    return int(sparse_structural_rank(sub)) >= target_rank


def pad_curvature_columns_to_slots(V, slot_state: dict):
    """把本步活跃的二阶曲率列映射到跨迭代固定的“槽位”，返回稀疏结构稳定的增广列块。

    曲率列随残差符号逐步进出，若直接 ``hstack([A, V])``，操作数列结构每步不同，CHOLMOD ``A·A^T``
    符号分析须逐次重做。按列行模式（含同模式出现序号）为每类列分配固定槽位，未活跃槽位以显式 0 占位：
    ``V_slot V_slot^T == V V^T`` 数值严格相等，而列结构一旦覆盖全部活跃模式即保持不变，符号分析可复用。
    ``slot_state`` 为调用方持有的可变字典（每次估计调用独立）。
    """
    V = V.tocsc() if getattr(V, "format", None) != "csc" else V
    if not V.has_canonical_format:
        V = V.copy()
        V.sum_duplicates()
    elif not V.has_sorted_indices:
        V = V.sorted_indices()
    n_rows = int(V.shape[0])
    indptr = V.indptr
    indices = V.indices
    k = int(V.shape[1])
    nnz_v = int(indices.size)

    if slot_state.get("n_rows") != n_rows:
        slot_state.clear()
        slot_state["n_rows"] = n_rows
        slot_state["slot_of"] = {}
        slot_state["slot_rows"] = []
        slot_state["tmpl"] = None

    slot_rows = slot_state["slot_rows"]
    tmpl = slot_state.get("tmpl")
    # 快速路径 1：列稀疏拓扑 (indptr, indices) 与上一步完全一致时，直接 O(nnz) 原位散射数值
    last_hit = slot_state.get("_last_scatter")
    if (
        tmpl is not None
        and last_hit is not None
        and last_hit[0] == k
        and last_hit[1] == nnz_v
        and (last_hit[2] is indptr or np.array_equal(last_hit[2], indptr))
        and (last_hit[3] is indices or np.array_equal(last_hit[3], indices))
    ):
        t_indptr, t_indices = tmpl
        data = np.zeros(int(t_indices.size), dtype=np.float64)
        if nnz_v > 0:
            data[last_hit[4]] = V.data
        return build_canonical_csc_fast(
            data,
            t_indices,
            t_indptr,
            (n_rows, len(slot_rows)),
            has_sorted_indices=bool(slot_state.get("tmpl_sorted", False)),
            has_canonical_format=bool(slot_state.get("tmpl_canonical", False)),
        )

    col_len = np.diff(indptr) if k > 0 else np.empty(0, dtype=indptr.dtype)
    max_col_len = int(col_len.max()) if k > 0 else 0
    src_pos = np.arange(nnz_v, dtype=np.int64) if nnz_v > 0 else np.empty(0, dtype=np.int64)
    col_of_nz = np.repeat(np.arange(k, dtype=np.int64), col_len) if nnz_v > 0 else np.empty(0, dtype=np.int64)
    in_col_off = (src_pos - indptr[col_of_nz]) if nnz_v > 0 else np.empty(0, dtype=np.int64)

    grown = False
    # 快速路径 2：短列（电侧曲率列每列 0~8 个非零元）全向量化定长编码 + searchsorted 查找，消除逐列 tobytes/dict 循环
    if k > 0 and max_col_len <= 8 and slot_state.get("_vec_disabled") is not True:
        hist_w = int(slot_state.get("_vec_width", max(1, max_col_len)))
        width = max(hist_w, max_col_len, 1)
        hist_mat = slot_state.get("_vec_hist_mat")
        if hist_mat is not None and hist_w < width:
            pad_h = np.full((hist_mat.shape[0], width + 1), -1, dtype=np.int64)
            pad_h[:, :hist_w] = hist_mat[:, :hist_w]
            pad_h[:, width] = hist_mat[:, hist_w]
            hist_mat = pad_h
            slot_state["_vec_hist_mat"] = hist_mat
            v_dt_h = np.dtype((np.void, (width + 1) * 8))
            h_void = np.ascontiguousarray(hist_mat).view(v_dt_h).ravel()
            h_ord = np.argsort(h_void, kind="stable")
            slot_state["_vec_sorted_void"] = h_void[h_ord].copy()
            slot_state["_vec_sorted_slots"] = np.arange(hist_mat.shape[0], dtype=np.int64)[h_ord]
        slot_state["_vec_width"] = width

        key_mat = np.full((k, width + 1), -1, dtype=np.int64)
        if nnz_v > 0:
            key_mat[col_of_nz, in_col_off] = indices
        p_dt = np.dtype((np.void, width * 8))
        pat_void = np.ascontiguousarray(key_mat[:, :width]).view(p_dt).ravel()
        p_ord = np.argsort(pat_void, kind="stable")
        pat_sorted = pat_void[p_ord]
        is_new_p = np.empty(k, dtype=bool)
        is_new_p[0] = True
        if k > 1:
            is_new_p[1:] = pat_sorted[1:] != pat_sorted[:-1]
        grp_id = np.cumsum(is_new_p) - 1
        grp_start = np.flatnonzero(is_new_p)
        occ_vec = np.empty(k, dtype=np.int64)
        occ_vec[p_ord] = np.arange(k, dtype=np.int64) - grp_start[grp_id]
        key_mat[:, width] = occ_vec

        k_dt = np.dtype((np.void, (width + 1) * 8))
        cur_void = np.ascontiguousarray(key_mat).view(k_dt).ravel()
        sorted_void = slot_state.get("_vec_sorted_void")
        sorted_slots = slot_state.get("_vec_sorted_slots")
        col_slot = np.empty(k, dtype=np.int64)
        if sorted_void is not None and sorted_void.size > 0:
            pos = np.searchsorted(sorted_void, cur_void)
            pos_safe = np.minimum(pos, sorted_void.size - 1)
            hit = (pos < sorted_void.size) & (sorted_void[pos_safe] == cur_void)
            col_slot[hit] = sorted_slots[pos_safe[hit]]
            miss_idx = np.flatnonzero(~hit)
        else:
            miss_idx = np.arange(k, dtype=np.int64)

        if miss_idx.size > 0:
            base_s = len(slot_rows)
            n_miss = int(miss_idx.size)
            col_slot[miss_idx] = np.arange(base_s, base_s + n_miss, dtype=np.int64)
            for mj in miss_idx.tolist():
                slot_rows.append(np.array(indices[indptr[mj] : indptr[mj + 1]], dtype=indices.dtype, copy=True))
            new_keys = key_mat[miss_idx]
            hist_mat = new_keys.copy() if hist_mat is None else np.vstack((hist_mat, new_keys))
            slot_state["_vec_hist_mat"] = hist_mat
            all_void = np.ascontiguousarray(hist_mat).view(k_dt).ravel()
            a_ord = np.argsort(all_void, kind="stable")
            slot_state["_vec_sorted_void"] = all_void[a_ord].copy()
            slot_state["_vec_sorted_slots"] = np.arange(hist_mat.shape[0], dtype=np.int64)[a_ord]
            grown = True
    else:
        if k > 0 and max_col_len > 8:
            # 一旦退回通用变长字典表，同步把已有 slot_rows 补注册进 slot_of（统一 int64 字节宽防 int32/int64 键失配）
            slot_of = slot_state["slot_of"]
            if not slot_of and slot_rows:
                occ_init: Dict[bytes, int] = {}
                for s_i, r_arr in enumerate(slot_rows):
                    sig_i = np.asarray(r_arr, dtype=np.int64).tobytes()
                    o_i = occ_init.get(sig_i, 0)
                    occ_init[sig_i] = o_i + 1
                    slot_of[(sig_i, o_i)] = s_i
            slot_state["_vec_disabled"] = True
        slot_of = slot_state["slot_of"]
        col_slot = np.empty(k, dtype=np.int64)
        occ: Dict[bytes, int] = {}
        for j in range(k):
            rows_j = indices[indptr[j] : indptr[j + 1]]
            sig = np.asarray(rows_j, dtype=np.int64).tobytes()
            o = occ.get(sig, 0)
            occ[sig] = o + 1
            key = (sig, o)
            s = slot_of.get(key)
            if s is None:
                s = len(slot_rows)
                slot_of[key] = s
                slot_rows.append(np.array(rows_j, dtype=indices.dtype, copy=True))
                grown = True
            col_slot[j] = s

    if grown or tmpl is None:
        lens = np.fromiter((r.size for r in slot_rows), dtype=np.int64, count=len(slot_rows))
        t_indptr = np.zeros(len(slot_rows) + 1, dtype=indptr.dtype)
        np.cumsum(lens, out=t_indptr[1:])
        t_indices = np.concatenate(slot_rows) if slot_rows else np.empty(0, dtype=indices.dtype)
        t_indptr.flags.writeable = False
        t_indices.flags.writeable = False
        tmpl = (t_indptr, t_indices)
        slot_state["tmpl"] = tmpl
        # O(1) 增量维护有序/规范标记：绝不重扫全量 slot_rows（十万级网可达数万槽位）
        prev_sorted = bool(slot_state.get("tmpl_sorted", True)) if slot_state.get("_tmpl_flags_init") else True
        prev_canon = bool(slot_state.get("tmpl_canonical", True)) if slot_state.get("_tmpl_flags_init") else True
        cur_sorted = bool(getattr(V, "has_sorted_indices", False))
        cur_canon = bool(getattr(V, "has_canonical_format", False))
        slot_state["tmpl_sorted"] = prev_sorted and cur_sorted
        slot_state["tmpl_canonical"] = prev_canon and cur_canon
        slot_state["_tmpl_flags_init"] = True
    t_indptr, t_indices = tmpl
    data = np.zeros(int(t_indices.size), dtype=np.float64)
    dst_pos = np.empty(0, dtype=np.int64)
    if k and nnz_v > 0:
        dst_pos = t_indptr[col_slot[col_of_nz]] + in_col_off
        data[dst_pos] = V.data
    ip_ref = indptr if not indptr.flags.writeable else indptr.copy()
    idx_ref = indices if not indices.flags.writeable else indices.copy()
    slot_state["_last_scatter"] = (k, nnz_v, ip_ref, idx_ref, dst_pos)
    return build_canonical_csc_fast(
        data,
        t_indices,
        t_indptr,
        (n_rows, len(slot_rows)),
        has_sorted_indices=bool(slot_state.get("tmpl_sorted", False)),
        has_canonical_format=bool(slot_state.get("tmpl_canonical", False)),
    )


def build_switch_current_curvature_columns(
    n_state: int,
    sw_rows: np.ndarray,
    col_re: np.ndarray,
    col_im: np.ndarray,
    x: np.ndarray,
    residual: np.ndarray,
    weight: np.ndarray,
    *,
    min_curv: float = 1e-2,
) -> Tuple[Optional[SP_CSC_MATRIX], bool]:
    """为零阻抗支路/断路器电流幅值负残差测点构造精确秩 1 半正定二阶曲率列矩阵 V_curv。

    对电流幅值量测 h(I) = sqrt(I_re^2 + I_im^2) 且残差 r = z - |I| < 0：
        -w * r * nabla^2 |I| = (w * (-r) / |I|) * t * t^T >= 0,
    其中切向单位向量 t = (-I_im / |I|, I_re / |I|)^T。
    将该精确半正定二阶曲率项以额外稀疏列 V_curv 追加到 A_csc 右侧（使 A A^T + V V^T 成为
    精确半正定二阶牛顿海森矩阵），其稀疏非零模式是原正规方程的严格子集，能彻底消除轻载零阻抗
    支路在 I ≈ 0 锥尖附近的 50~100 倍 Gauss-Newton 切向过冲振荡。
    为保证相邻迭代可复用符号分析，V_curv 固定保留 sw_rows.size 列与每列 2 个排序后的非零位置，
    仅在存在满足 curv > min_curv 的活跃负残差测点时返回 (V_csc, True)，否则短路返回 (None, False)。
    """
    k = int(sw_rows.size)
    if k <= 0 or n_state <= 0:
        return None, False
    w_s = weight[sw_rows]
    r_s = residual[sw_rows]
    neg_mask = np.isfinite(w_s) & np.isfinite(r_s) & (w_s > 0.0) & (r_s < 0.0)
    if not np.any(neg_mask):
        return None, False
    ire = x[col_re]
    iim = x[col_im]
    imag = np.hypot(ire, iim)
    active = neg_mask & np.isfinite(imag) & (imag > 1e-12)
    if not np.any(active):
        return None, False
    curv = np.zeros(k, dtype=np.float64)
    curv[active] = (w_s[active] * (-r_s[active])) / imag[active]
    sig_mask = np.isfinite(curv) & (curv > float(min_curv))
    if not np.any(sig_mask):
        return None, False
    amp = np.zeros(k, dtype=np.float64)
    amp[sig_mask] = np.sqrt(curv[sig_mask]) / imag[sig_mask]
    v_re = np.where(np.isfinite(amp), -amp * iim, 0.0)
    v_im = np.where(np.isfinite(amp), amp * ire, 0.0)
    v_re = np.where(np.isfinite(v_re), v_re, 0.0)
    v_im = np.where(np.isfinite(v_im), v_im, 0.0)
    # 保证每列行号严格升序（通常 col_re < col_im，此处显式兼容一般顺序）
    swap = col_re > col_im
    row0 = np.where(swap, col_im, col_re).astype(np.int32, copy=False)
    row1 = np.where(swap, col_re, col_im).astype(np.int32, copy=False)
    val0 = np.where(swap, v_im, v_re)
    val1 = np.where(swap, v_re, v_im)
    indices = np.empty(2 * k, dtype=np.int32)
    indices[0::2] = row0
    indices[1::2] = row1
    data = np.empty(2 * k, dtype=np.float64)
    data[0::2] = val0
    data[1::2] = val1
    indptr = np.arange(0, 2 * k + 1, 2, dtype=np.int32)
    return (
        build_canonical_csc_fast(
            data,
            indices,
            indptr,
            (int(n_state), k),
            has_sorted_indices=True,
            has_canonical_format=True,
        ),
        True,
    )


def build_converter_current_curvature_columns(
    n_state: int,
    conv_rows: np.ndarray,
    col_p: np.ndarray,
    col_q: np.ndarray,
    v_ac: np.ndarray,
    p_ac: np.ndarray,
    q_ac: np.ndarray,
    residual: np.ndarray,
    weight: np.ndarray,
    *,
    min_v: float = 1e-4,
    min_curv: float = 1e-2,
    curv_eps: float = 1e-4,
    min_rel_neg: float = 0.50,
    light_i_gate: float = 0.05,
) -> Tuple[Optional[SP_CSC_MATRIX], bool]:
    """为交流功率-电流幅值量测 I = hypot(P, Q) / V（含 DCACConverter/ACACConverter/ACLoad/ACGenerator）的负残差测点构造精确秩 1 半正定二阶曲率列矩阵。

    当残差 r = z - I < 0 且 S = hypot(P, Q) > 0 时，目标函数关于 (P, Q) 的精确二阶海森修正项为：
        -w * r * nabla^2_{(P,Q)} I = (w * (-r) / (V * S)) * t * t^T >= 0,
    其中切向单位向量 t = (-Q / S, P / S)^T；并在 S < curv_eps 极轻载锥尖采用下界保护防止海森病态。
    通过无量纲负残差曲率比 rho = (-r) / I_est 门控（常规仅在 rho >= min_rel_neg 或轻载 I_est < light_i_gate
    且 rho >= 0.5 * min_rel_neg 的真实锥尖/强负残差矛盾区触发），避免在普通带噪稳态区无谓破坏固定稀疏模式与加速步。
    """
    k = int(conv_rows.size)
    if k <= 0 or n_state <= 0:
        return None, False
    w_s = weight[conv_rows]
    r_s = residual[conv_rows]
    neg_mask = np.isfinite(w_s) & np.isfinite(r_s) & (w_s > 0.0) & (r_s < 0.0)
    if not np.any(neg_mask):
        return None, False
    s_mag = np.hypot(p_ac, q_ac)
    v_abs = np.abs(v_ac)
    has_col = (col_p >= 0) | (col_q >= 0)
    active = neg_mask & np.isfinite(v_abs) & np.isfinite(s_mag) & (v_abs > float(min_v)) & (s_mag > 1e-12) & has_col
    if not np.any(active):
        return None, False
    # 无量纲锥尖曲率比 rho = (-r) / I_est：区分真实锥尖/强矛盾 vs 普通小噪
    i_est_act = s_mag[active] / v_abs[active]
    rho_act = (-r_s[active]) / np.maximum(i_est_act, 1e-12)
    rel_gate = max(float(min_rel_neg), 0.0)
    cone_act = (rho_act >= rel_gate) | ((i_est_act < float(light_i_gate)) & (rho_act >= 0.5 * rel_gate))
    if not np.any(cone_act):
        return None, False
    act_idx = np.flatnonzero(active)[cone_act]
    eps_c = max(float(curv_eps), 1e-12)
    curv_act = (w_s[act_idx] * (-r_s[act_idx])) / (v_abs[act_idx] * np.maximum(s_mag[act_idx], eps_c))
    sig_local = np.flatnonzero(np.isfinite(curv_act) & (curv_act > float(min_curv)))
    if sig_local.size <= 0:
        return None, False
    sel = act_idx[sig_local]
    amp_sel = np.sqrt(curv_act[sig_local]) / s_mag[sel]
    vp_sel = -amp_sel * q_ac[sel]
    vq_sel = amp_sel * p_ac[sel]
    fin_sel = np.isfinite(vp_sel) & np.isfinite(vq_sel)
    if not np.all(fin_sel):
        if not np.any(fin_sel):
            return None, False
        sel = sel[fin_sel]
        vp_sel = vp_sel[fin_sel]
        vq_sel = vq_sel[fin_sel]
    cp_sel = col_p[sel].astype(np.int32, copy=False)
    cq_sel = col_q[sel].astype(np.int32, copy=False)

    # 全向量化构建 CSC（每列 1~2 个非零元且行号严格升序）
    both_valid = (cp_sel >= 0) & (cq_sel >= 0) & (cp_sel != cq_sel)
    if np.all(both_valid):
        n_sel = int(sel.size)
        swap = cp_sel > cq_sel
        indices = np.empty(2 * n_sel, dtype=np.int32)
        indices[0::2] = np.where(swap, cq_sel, cp_sel)
        indices[1::2] = np.where(swap, cp_sel, cq_sel)
        data = np.empty(2 * n_sel, dtype=np.float64)
        data[0::2] = np.where(swap, vq_sel, vp_sel)
        data[1::2] = np.where(swap, vp_sel, vq_sel)
        indptr = np.arange(0, 2 * n_sel + 1, 2, dtype=np.int32)
        return (
            build_canonical_csc_fast(
                data,
                indices,
                indptr,
                (int(n_state), n_sel),
                has_sorted_indices=True,
                has_canonical_format=True,
            ),
            True,
        )

    indices_list: List[int] = []
    data_list: List[float] = []
    indptr_list: List[int] = [0]
    for idx_i in range(int(sel.size)):
        cp = int(cp_sel[idx_i])
        cq = int(cq_sel[idx_i])
        vp = float(vp_sel[idx_i])
        vq = float(vq_sel[idx_i])
        if cp >= 0 and cq >= 0 and cp != cq:
            if cp < cq:
                indices_list.extend((cp, cq))
                data_list.extend((vp, vq))
            else:
                indices_list.extend((cq, cp))
                data_list.extend((vq, vp))
        elif cp >= 0:
            indices_list.append(cp)
            data_list.append(vp)
        elif cq >= 0:
            indices_list.append(cq)
            data_list.append(vq)
        indptr_list.append(len(indices_list))
    if not indices_list:
        return None, False
    return (
        SP_CSC_MATRIX(
            (
                np.asarray(data_list, dtype=np.float64),
                np.asarray(indices_list, dtype=np.int32),
                np.asarray(indptr_list, dtype=np.int32),
            ),
            shape=(int(n_state), len(indptr_list) - 1),
        ),
        True,
    )


def build_ac_branch_current_curvature_columns(
    n_state: int,
    cur_rows: np.ndarray,
    own: np.ndarray,
    other: np.ndarray,
    third: np.ndarray,
    y_self: np.ndarray,
    y_mutual: np.ndarray,
    y_third: np.ndarray,
    own_angle_cols: np.ndarray,
    other_angle_cols: np.ndarray,
    third_angle_cols: np.ndarray,
    own_voltage_cols: np.ndarray,
    other_voltage_cols: np.ndarray,
    third_voltage_cols: np.ndarray,
    has_third: bool,
    voltage: np.ndarray,
    voltage_complex: np.ndarray,
    residual: np.ndarray,
    weight: np.ndarray,
    *,
    min_v: float = 1e-4,
    min_curv: float = 1e-2,
    curv_eps: float = 1e-4,
    min_rel_neg: float = 0.50,
    light_i_gate: float = 0.05,
) -> Tuple[Optional[SP_CSC_MATRIX], bool]:
    """为 ACBranch/ACTransformer/ACThreeWindingTransformer 电流幅值量测负残差测点构造精确秩 1 半正定二阶曲率列矩阵。

    对复电流 I(x) = Y_self V_own + Y_mutual V_other + Y_third V_third 及无符号有效值 h(x) = |I(x)|，
    当残差 r = z - |I| < 0 且 |I| > 0 时，范数锥面产生的精确半正定二阶海森修正项为：
        -w * r * J_I^T (nabla^2 |I|) J_I = (w * (-r) / max(|I|, curv_eps)) * g_t * g_t^T >= 0,
    其中切向导数向量 g_t = Im((conj(I) / |I|) * dI/dx) 的稀疏模式与一阶雅可比行完全一致（仅 2~6 个非零元）。
    通过无量纲锥尖曲率比 rho = (-r) / |I| 门控（仅在 rho >= min_rel_neg 或轻载 |I| < light_i_gate
    且 rho >= 0.5 * min_rel_neg 时触发）并采用全向量化稀疏构造，既在普通带噪区零开销保持固定符号模式，
    又在轻载或强负残差锥尖附近彻底消除 Gauss-Newton 切向过冲振荡。
    """
    k = int(cur_rows.size)
    if k <= 0 or n_state <= 0:
        return None, False
    w_s = weight[cur_rows]
    r_s = residual[cur_rows]
    neg_mask = np.isfinite(w_s) & np.isfinite(r_s) & (w_s > 0.0) & (r_s < 0.0)
    if not np.any(neg_mask):
        return None, False
    neg_idx = np.flatnonzero(neg_mask)
    own_s = own[neg_idx]
    other_s = other[neg_idx]
    ys_s = y_self[neg_idx]
    ym_s = y_mutual[neg_idx]
    v_own = voltage_complex[own_s]
    v_other = voltage_complex[other_s]
    current = ys_s * v_own + ym_s * v_other
    if has_third:
        third_s = third[neg_idx]
        yt_s = y_third[neg_idx]
        v_third = voltage_complex[third_s]
        current = current + yt_s * v_third
    i_abs = np.abs(current)
    active = np.isfinite(i_abs) & (i_abs > 1e-12)
    if not np.any(active):
        return None, False
    # 无量纲锥尖曲率比门控：仅在真实锥尖或强负残差矛盾区激活
    rel_gate = max(float(min_rel_neg), 0.0)
    rho = np.zeros(neg_idx.size, dtype=np.float64)
    rho[active] = (-r_s[neg_idx[active]]) / i_abs[active]
    cone_mask = active & ((rho >= rel_gate) | ((i_abs < float(light_i_gate)) & (rho >= 0.5 * rel_gate)))
    if not np.any(cone_mask):
        return None, False
    eps_c = max(float(curv_eps), 1e-12)
    curv = np.zeros(neg_idx.size, dtype=np.float64)
    curv[cone_mask] = (w_s[neg_idx[cone_mask]] * (-r_s[neg_idx[cone_mask]])) / np.maximum(i_abs[cone_mask], eps_c)
    sig_local = np.flatnonzero(np.isfinite(curv) & (curv > float(min_curv)))
    if sig_local.size <= 0:
        return None, False

    sel = neg_idx[sig_local]
    u_conj = np.conj(current[sig_local]) / i_abs[sig_local]
    amp = np.sqrt(curv[sig_local])
    scale_u = amp * u_conj

    v_floor_curv = max(float(min_v), 1e-12)
    own_sel = own[sel]
    other_sel = other[sel]
    v_own_sel = voltage_complex[own_sel]
    v_other_sel = voltage_complex[other_sel]
    ys_sel = y_self[sel]
    ym_sel = y_mutual[sel]
    # 仅对激活曲率支路的端节点计算 1/max(V, v_floor)，免去每步对全网数万节点做无效倒数（0-ULP 逐位等价）
    exp_own_sel = v_own_sel * (1.0 / np.maximum(voltage[own_sel], v_floor_curv))
    exp_other_sel = v_other_sel * (1.0 / np.maximum(voltage[other_sel], v_floor_curv))

    gt_th_own = (scale_u * ys_sel * v_own_sel).real
    gt_th_other = (scale_u * ym_sel * v_other_sel).real
    gt_v_own = (scale_u * ys_sel * exp_own_sel).imag
    gt_v_other = (scale_u * ym_sel * exp_other_sel).imag

    c_th_own = own_angle_cols[sel]
    c_th_other = other_angle_cols[sel]
    c_v_own = own_voltage_cols[sel]
    c_v_other = other_voltage_cols[sel]

    m_sel = int(sel.size)
    n_st = int(n_state)
    if has_third:
        third_sel = third[sel]
        yt_sel = y_third[sel]
        v_third_sel = voltage_complex[third_sel]
        exp_third_sel = v_third_sel * (1.0 / np.maximum(voltage[third_sel], v_floor_curv))
        gt_th_third = (scale_u * yt_sel * v_third_sel).real
        gt_v_third = (scale_u * yt_sel * exp_third_sel).imag
        c_th_third = third_angle_cols[sel]
        c_v_third = third_voltage_cols[sel]
        if NATIVE_PACK_FIXED_WIDTH_COLS_TO_CSC is not None and IS_NATIVE_KERNELS_AVAILABLE():
            nat_csc = NATIVE_PACK_FIXED_WIDTH_COLS_TO_CSC(
                (c_th_own, c_th_other, c_th_third, c_v_own, c_v_other, c_v_third),
                (gt_th_own, gt_th_other, gt_th_third, gt_v_own, gt_v_other, gt_v_third),
            )
            if nat_csc is not None:
                csc_data, csc_indices, csc_indptr = nat_csc
                if csc_indices.size <= 0:
                    return None, False
                return (
                    build_canonical_csc_fast(
                        csc_data,
                        csc_indices,
                        csc_indptr,
                        (n_st, m_sel),
                        has_sorted_indices=True,
                        has_canonical_format=True,
                    ),
                    True,
                )
        rows_2d = np.column_stack((c_th_own, c_th_other, c_th_third, c_v_own, c_v_other, c_v_third)).astype(
            np.int32, copy=False
        )
        vals_2d = np.column_stack((gt_th_own, gt_th_other, gt_th_third, gt_v_own, gt_v_other, gt_v_third))
    else:
        if NATIVE_PACK_FIXED_WIDTH_COLS_TO_CSC is not None and IS_NATIVE_KERNELS_AVAILABLE():
            nat_csc = NATIVE_PACK_FIXED_WIDTH_COLS_TO_CSC(
                (c_th_own, c_th_other, c_v_own, c_v_other),
                (gt_th_own, gt_th_other, gt_v_own, gt_v_other),
            )
            if nat_csc is not None:
                csc_data, csc_indices, csc_indptr = nat_csc
                if csc_indices.size <= 0:
                    return None, False
                return (
                    build_canonical_csc_fast(
                        csc_data,
                        csc_indices,
                        csc_indptr,
                        (n_st, m_sel),
                        has_sorted_indices=True,
                        has_canonical_format=True,
                    ),
                    True,
                )
        rows_2d = np.column_stack((c_th_own, c_th_other, c_v_own, c_v_other)).astype(np.int32, copy=False)
        vals_2d = np.column_stack((gt_th_own, gt_th_other, gt_v_own, gt_v_other))

    keep_2d = (rows_2d >= 0) & np.isfinite(vals_2d) & (vals_2d != 0.0)
    if not np.any(keep_2d):
        return None, False

    # 每列最多 4 或 6 个元素：按列内升序直接打包规范 CSC，绕开 SP_CSC_MATRIX COO->CSC 排序与 get_index_dtype 开销
    r_key = np.where(keep_2d, rows_2d, np.int32(n_st))
    order = np.argsort(r_key, axis=1, kind="mergesort")
    r_sorted = np.take_along_axis(r_key, order, axis=1)
    has_col_dup = bool(np.any((r_sorted[:, 1:] == r_sorted[:, :-1]) & (r_sorted[:, 1:] < n_st)))
    if not has_col_dup:
        v_sorted = np.take_along_axis(vals_2d, order, axis=1)
        valid_sorted = r_sorted < n_st
        col_counts = np.sum(valid_sorted, axis=1, dtype=np.int32)
        csc_indptr = np.empty(m_sel + 1, dtype=np.int32)
        csc_indptr[0] = 0
        np.cumsum(col_counts, out=csc_indptr[1:])
        csc_indices = np.ascontiguousarray(r_sorted[valid_sorted], dtype=np.int32)
        csc_data = np.ascontiguousarray(v_sorted[valid_sorted], dtype=np.float64)
        if csc_indices.size <= 0:
            return None, False
        V_mat = build_canonical_csc_fast(
            csc_data,
            csc_indices,
            csc_indptr,
            (n_st, m_sel),
            has_sorted_indices=True,
            has_canonical_format=True,
        )
        return V_mat, True

    # 极罕见自环/同端重复列：回退至标准 COO->CSC + sum_duplicates 确保逐位一致
    row_flat = rows_2d.ravel(order="F")
    val_flat = vals_2d.ravel(order="F")
    col_flat = np.tile(np.arange(m_sel, dtype=np.int32), rows_2d.shape[1])
    keep_flat = (row_flat >= 0) & np.isfinite(val_flat) & (val_flat != 0.0)
    V_mat = SP_CSC_MATRIX(
        (val_flat[keep_flat], (row_flat[keep_flat], col_flat[keep_flat])),
        shape=(n_st, m_sel),
    )
    V_mat.sum_duplicates()
    if V_mat.nnz <= 0:
        return None, False
    return V_mat, True


def detect_active_box_pinned_cols(
    x: np.ndarray,
    rhs: np.ndarray,
    v_cols: np.ndarray,
    v_min: float,
    v_max: float,
    *,
    margin: float = 1e-4,
) -> np.ndarray:
    """识别已紧贴电压盒约束边界且无约束下降方向指向墙外的活跃约束列索引集合 A。"""
    if v_cols.size == 0 or x.size == 0 or rhs.size == 0:
        return np.empty(0, dtype=np.intp)
    v_vals = x[v_cols]
    r_vals = rhs[v_cols]
    lo_thr = float(v_min) + float(margin)
    hi_thr = float(v_max) - float(margin)
    pin_mask = ((v_vals <= lo_thr) & (r_vals < 0.0)) | ((v_vals >= hi_thr) & (r_vals > 0.0))
    if not np.any(pin_mask):
        return np.empty(0, dtype=np.intp)
    return np.asarray(v_cols[pin_mask], dtype=np.intp)


def solve_box_pinned_normal_equations(
    normal_operand,
    gain,
    rhs: np.ndarray,
    pinned_cols: np.ndarray,
    *,
    damping: float = 0.0,
    solver_cache: Optional[Dict] = None,
    auto_scale: bool = True,
    constraint_col_mask: Optional[np.ndarray] = None,
    extra_v_csc=None,
) -> Tuple[np.ndarray, bool]:
    """在活跃盒约束集合 A 上施加精确等式约束 dx[A] = 0，求解自由子空间约化牛顿步。

    构造块解耦系统 A_pin = [A_zeroed, E_A]，令 A_pin A_pin^T = blkdiag(G_FF, I_A) 且 rhs_pin[A] = 0，
    从而精确得到 dx_F = (G_FF + beta I)^{-1} g_F、dx_A = 0：
    - 无大数罚项条件数劣化，无论 beta == 0 或 beta > 0 均严格对称正定；
    - 使用独立局部 solver_cache 复用同活跃集符号分析，绝不污染外层 BDR 持久因子。
    """
    n_state = int(rhs.size)
    rhs_pin = np.asarray(rhs, dtype=np.float64).copy()
    if pinned_cols.size == 0 or n_state == 0:
        return np.full(n_state, np.nan, dtype=np.float64), False
    rhs_pin[pinned_cols] = 0.0
    beta = float(damping)
    k = int(pinned_cols.size)

    if normal_operand is not None and SP_ISSPARSE(normal_operand):
        A_csc = normal_operand if getattr(normal_operand, "format", None) == "csc" else normal_operand.tocsc()
        pin_mask = np.zeros(n_state, dtype=bool)
        pin_mask[pinned_cols] = True
        if not bool(getattr(A_csc, "has_canonical_format", False)):
            A_csc = A_csc.copy()
            A_csc.sum_duplicates()
        nnz_pin = int(A_csc.indptr[-1])
        a_indices_p = A_csc.indices[:nnz_pin]
        stable_pattern = n_state >= 3000
        # 仅在显式提供 constraint_col_mask 时，使用非约束自由列的对角中位数平方根作为钉住列量级，
        # 既防止 1.0 扭曲普通量测 diag_ratio，又避免未提供掩码时抹平高权约束列与普通列的自然比值
        pin_entry = 1.0
        n_a_cols = int(A_csc.shape[1])
        cm_arr_valid = None
        if constraint_col_mask is not None and nnz_pin > 0:
            cm_cand = np.asarray(constraint_col_mask, dtype=bool).ravel()
            if cm_cand.size == n_a_cols:
                cm_arr_valid = cm_cand

        # 单遍 C++17 核直接向预分配 pin_data[:nnz_pin] 清零钉住行并同步累加非约束自由列对角 free_diag，
        # 省去百万级二次拷贝（copy + concatenate）与花式掩码切片
        pin_data = None
        a_data = None
        nat_has_non_c = None
        free_diag_buf = None
        if stable_pattern:
            pin_data = np.empty(nnz_pin + n_state, dtype=np.float64)
            target_a_out = pin_data[:nnz_pin]
        else:
            a_data = np.empty(nnz_pin, dtype=np.float64)
            target_a_out = a_data

        if NATIVE_MASK_PIN_CSC_AND_FREE_DIAG is not None and IS_NATIVE_KERNELS_AVAILABLE():
            if cm_arr_valid is not None:
                free_diag_buf = np.empty(n_state, dtype=np.float64)
            nat_has_non_c = NATIVE_MASK_PIN_CSC_AND_FREE_DIAG(
                A_csc.indptr,
                a_indices_p,
                A_csc.data[:nnz_pin],
                pin_mask,
                target_a_out,
                cm_arr_valid,
                free_diag_buf,
            )

        if nat_has_non_c is not None:
            if cm_arr_valid is not None and nat_has_non_c and free_diag_buf is not None:
                free_pos = free_diag_buf[(~pin_mask) & (free_diag_buf > 0.0) & np.isfinite(free_diag_buf)]
                if free_pos.size > 0:
                    pin_entry = float(np.sqrt(np.median(free_pos)))
                    if not np.isfinite(pin_entry) or pin_entry <= 0.0:
                        pin_entry = 1.0
        else:
            a_data_tmp = A_csc.data[:nnz_pin].copy()
            a_data_tmp[pin_mask[a_indices_p]] = 0.0
            if stable_pattern:
                pin_data[:nnz_pin] = a_data_tmp
            else:
                a_data = a_data_tmp
            if cm_arr_valid is not None and a_data_tmp.size > 0:
                a_indptr_key = (id(A_csc.indptr), A_csc.shape, nnz_pin)
                col_ids = None
                if solver_cache is not None and solver_cache.get("_col_ids_key") == a_indptr_key:
                    col_ids = solver_cache.get("_col_ids_arr")
                if col_ids is None:
                    col_ids = np.repeat(np.arange(n_a_cols, dtype=np.int32), np.diff(A_csc.indptr))
                    if solver_cache is not None:
                        solver_cache["_col_ids_key"] = a_indptr_key
                        solver_cache["_col_ids_arr"] = col_ids
                non_c = ~cm_arr_valid[col_ids]
                if bool(np.any(non_c)):
                    free_diag = np.bincount(
                        a_indices_p[non_c],
                        weights=a_data_tmp[non_c] * a_data_tmp[non_c],
                        minlength=n_state,
                    )
                    free_pos = free_diag[(~pin_mask) & (free_diag > 0.0) & np.isfinite(free_diag)]
                    if free_pos.size > 0:
                        pin_entry = float(np.sqrt(np.median(free_pos)))
                        if not np.isfinite(pin_entry) or pin_entry <= 0.0:
                            pin_entry = 1.0

        # 钉住增广块取全对角 diag(e)（钉住状态 e=pin_entry，其余为显式 0）：A_pin 稀疏拓扑与钉住集合无关，
        # 跨不同活跃集复用同一求解器、乘积项映射与 PARDISO 符号分析。A·A^T 超集模式本已含单位对角，
        # 非钉住对角仅追加 +0.0，正规方程数值与仅增广钉住列时逐位一致。
        # 小规模（n < 3000）沿用仅增广钉住列：避免显式零抬高 nnz/n 影响 CHOLMOD/PARDISO 后端选择阈值。
        if stable_pattern:
            # 直接在 pin_data 尾部写入对角块，零二次拼接拷贝
            e_tail = pin_data[nnz_pin:]
            e_tail.fill(0.0)
            e_tail[pinned_cols] = pin_entry
            # 缓存并冻结预拼装的 A_pin CSC 结构（只读 indices / indptr），打通下游 pin_solver.solve 的 O(1) 指针短路
            tpl_key = (id(A_csc.indptr), id(A_csc.indices), A_csc.shape, nnz_pin, n_state)
            tpl = solver_cache.get("_a_pin_tpl") if solver_cache is not None else None
            if tpl is not None and tpl[0] == tpl_key:
                _, pin_indices, pin_indptr, pin_shape = tpl
            else:
                pin_indices = np.concatenate((a_indices_p.astype(np.int32, copy=False), np.arange(n_state, dtype=np.int32)))
                a_ip32 = A_csc.indptr.astype(np.int32, copy=False)
                pin_indptr = np.concatenate((a_ip32, (nnz_pin + np.arange(1, n_state + 1, dtype=np.int32))))
                pin_indices.flags.writeable = False
                pin_indptr.flags.writeable = False
                pin_shape = (n_state, n_a_cols + n_state)
                if solver_cache is not None:
                    solver_cache["_a_pin_tpl"] = (tpl_key, pin_indices, pin_indptr, pin_shape)
            A_pin = build_canonical_csc_fast(
                pin_data,
                pin_indices,
                pin_indptr,
                pin_shape,
                has_sorted_indices=bool(getattr(A_csc, "has_sorted_indices", False)),
                has_canonical_format=True,
            )
            e_cols_pin = n_state
        else:
            A_zero = build_canonical_csc_fast(
                a_data,
                a_indices_p,
                A_csc.indptr,
                A_csc.shape,
                has_sorted_indices=bool(getattr(A_csc, "has_sorted_indices", False)),
                has_canonical_format=True,
            )
            e_cols = np.arange(k + 1, dtype=np.int32)
            e_rows = pinned_cols.astype(np.int32, copy=False)
            e_data = np.full(k, pin_entry, dtype=np.float64)
            E_pin = build_canonical_csc_fast(
                e_data,
                e_rows,
                e_cols,
                (n_state, k),
                has_sorted_indices=True,
                has_canonical_format=True,
            )
            A_pin = SP_HSTACK([A_zero, E_pin], format="csc")
            e_cols_pin = int(E_pin.shape[1])

        pinned_sig = tuple(int(c) for c in pinned_cols.tolist())
        use_superset_pin = bool(stable_pattern and pardiso_superset_reuse_enabled())
        pin_key = (
            (None, n_state)
            if use_superset_pin
            else (
                None if stable_pattern else pinned_sig,
                A_csc.shape,
                int(A_csc.nnz),
                hash(A_csc.indptr.tobytes()),
                hash(A_csc.indices.tobytes()),
            )
        )
        pin_solver = None
        own_pin_solver = False
        if solver_cache is not None:
            if solver_cache.get("key") == pin_key and solver_cache.get("solver") is not None:
                pin_solver = solver_cache["solver"]
                if solver_cache.get("pinned_sig") != pinned_sig and hasattr(pin_solver, "reset_undamped_prediction_state"):
                    # 钉住集合变化即为不同问题：清空预判状态，与此前每个活跃集新建求解器的语义保持一致
                    pin_solver.reset_undamped_prediction_state()
            else:
                prev_s = solver_cache.get("solver")
                if prev_s is not None and hasattr(prev_s, "_reset_pardiso"):
                    try:
                        prev_s._reset_pardiso()
                    except Exception:
                        pass
                pin_solver = CholmodAAtNormalEquationSolver(
                    assume_fixed_pattern=(not use_superset_pin),
                    ordering_method="amd",
                    partition_separator_hint=solver_cache.get("partition_separator_hint"),
                    two_level_factorization=bool(solver_cache.get("two_level_factorization", False)),
                )
                solver_cache["key"] = pin_key
                solver_cache["solver"] = pin_solver
            solver_cache["pinned_sig"] = pinned_sig
        else:
            pin_solver = CholmodAAtNormalEquationSolver(assume_fixed_pattern=False, ordering_method="amd")
            own_pin_solver = True

        has_cholmod_pin = is_aat_normal_solver_available()
        eff_cm_pin = None
        if auto_scale and constraint_col_mask is not None:
            cm_raw = constraint_col_mask
            if isinstance(cm_raw, np.ndarray) and cm_raw.dtype == np.bool_ and cm_raw.ndim == 1:
                cm_arr = cm_raw
            else:
                cm_arr = np.asarray(cm_raw, dtype=bool).ravel()
            # stable_pattern=True 时 E_pin 为全对角 (n_state 列)，必须按 e_cols_pin 补零以严格匹配 A_pin 列数
            if cm_arr.size <= n_a_cols:
                cm_ro = not cm_arr.flags.writeable
                cm_cache_entry = solver_cache.get("_eff_cm_pin_cache") if (solver_cache is not None and cm_ro) else None
                if (
                    cm_cache_entry is not None
                    and cm_cache_entry[0] is cm_arr
                    and cm_cache_entry[1] == n_a_cols
                    and cm_cache_entry[2] == e_cols_pin
                ):
                    eff_cm_pin = cm_cache_entry[3]
                else:
                    pad_len = (n_a_cols - cm_arr.size) + e_cols_pin
                    eff_cm_pin = np.concatenate((cm_arr, np.zeros(pad_len, dtype=bool)))
                    eff_cm_pin.flags.writeable = False
                    if solver_cache is not None and cm_ro:
                        solver_cache["_eff_cm_pin_cache"] = (cm_arr, n_a_cols, e_cols_pin, eff_cm_pin)
        v_pin_extra = None
        if extra_v_csc is not None and SP_ISSPARSE(extra_v_csc) and int(getattr(extra_v_csc, "nnz", 0)) > 0:
            # 盒约束钉住路径的曲率列 V_curv 清零钉住行，直通 PARDISO 原位叠加通道以保持主矩阵 A_pin 稀疏拓扑与转置映射缓存恒定
            v_csc_raw = extra_v_csc if getattr(extra_v_csc, "format", None) == "csc" else extra_v_csc.tocsc()
            v_nnz = int(v_csc_raw.indptr[-1])
            v_idx = v_csc_raw.indices[:v_nnz]
            v_dat = np.array(v_csc_raw.data[:v_nnz], dtype=np.float64, copy=True)
            v_dat[pin_mask[v_idx]] = 0.0
            v_pin_csc = build_canonical_csc_fast(
                v_dat,
                v_idx,
                v_csc_raw.indptr,
                v_csc_raw.shape,
                has_sorted_indices=bool(getattr(v_csc_raw, "has_sorted_indices", False)),
                has_canonical_format=bool(getattr(v_csc_raw, "has_canonical_format", False)),
            )
            if pin_solver._should_use_pardiso(n_state, int(A_pin.nnz), A_pin):
                v_pin_extra = v_pin_csc
            else:
                A_pin = fast_csc_hstack_pair(A_pin, v_pin_csc)
                if eff_cm_pin is not None:
                    eff_cm_pin = np.concatenate((eff_cm_pin, np.zeros(int(v_pin_csc.shape[1]), dtype=bool)))
        try:
            dx, _ = pin_solver.solve(
                A_pin,
                rhs_pin,
                return_factor_diag=False,
                damping=beta,
                allow_slow_fallback=((not has_cholmod_pin) or n_state < 500 or beta >= 10.0),
                auto_scale=auto_scale,
                constraint_col_mask=eff_cm_pin,
                extra_v_csc=v_pin_extra,
            )
        finally:
            if own_pin_solver and hasattr(pin_solver, "_reset_pardiso"):
                try:
                    pin_solver._reset_pardiso()
                except Exception:
                    pass
        if dx.size == n_state and np.all(np.isfinite(dx)):
            dx[pinned_cols] = 0.0
            return dx, True
        return np.full(n_state, np.nan, dtype=np.float64), False

    if gain is not None:
        pin_mask_g = np.zeros(n_state, dtype=bool)
        pin_mask_g[pinned_cols] = True
        if SP_ISSPARSE(gain):
            gain_sym = full_normal_equation_from_lower(gain) if _is_strictly_lower_csc(gain) else gain
            g_diag = np.asarray(gain_sym.diagonal(), dtype=np.float64)
            free_g = g_diag[(~pin_mask_g) & (g_diag > 0.0) & np.isfinite(g_diag)]
            pin_g_val = float(np.median(free_g)) if free_g.size > 0 else 1.0
            if not np.isfinite(pin_g_val) or pin_g_val <= 0.0:
                pin_g_val = 1.0
            G_coo = gain_sym.tocoo()
            keep = (~pin_mask_g[G_coo.row]) & (~pin_mask_g[G_coo.col])
            rows = np.concatenate([G_coo.row[keep], pinned_cols])
            cols = np.concatenate([G_coo.col[keep], pinned_cols])
            vals = np.concatenate([G_coo.data[keep], np.full(k, pin_g_val, dtype=np.float64)])
            G_pin = SP_CSC_MATRIX((vals, (rows, cols)), shape=(n_state, n_state))
        else:
            G_pin = np.array(gain, dtype=np.float64, copy=True)
            g_diag = np.diag(G_pin)
            free_g = g_diag[(~pin_mask_g) & (g_diag > 0.0) & np.isfinite(g_diag)]
            pin_g_val = float(np.median(free_g)) if free_g.size > 0 else 1.0
            if not np.isfinite(pin_g_val) or pin_g_val <= 0.0:
                pin_g_val = 1.0
            G_pin[pinned_cols, :] = 0.0
            G_pin[:, pinned_cols] = 0.0
            G_pin[pinned_cols, pinned_cols] = pin_g_val
        dx, _ = NormalEquationSolver().solve(G_pin, rhs_pin, return_factor_diag=False, damping=beta, auto_scale=auto_scale)
        if dx.size == n_state and np.all(np.isfinite(dx)):
            dx[pinned_cols] = 0.0
            return dx, True
    return np.full(n_state, np.nan, dtype=np.float64), False


class AndersonAccelerator:
    """Type-II Anderson 不动点加速器，用于加速大残差 Gauss-Newton 慢线性收敛。

    将相同阻尼下连续满步迭代视为不动点映射 ``G(x_k) = x_{k+1} = x_k + f_k``：
    仅在连续满步呈现慢线性收缩（步长收缩比处于 ``[0.55, 1.05]``）时求解极小
    正则最小二乘 ``min ||f_k - dF @ gamma||^2 + reg ||gamma||^2`` 并提出外推点
    ``x_aa = x_{k+1} - (dX + dF) @ gamma``。外推点是否采纳由调用方执行严格的物理
    状态边界检查与目标函数单调下降检验 ``J(x_aa) < J(x_{k+1})`` 决定，确保零回退。
    """

    def __init__(
        self,
        m: int = 4,
        reg: float = 1e-4,
        max_gamma_norm: float = 1e6,
        min_slow_streak: int = 2,
    ) -> None:
        self.m = max(2, int(m))
        self.reg = float(reg)
        self.max_gamma_norm = float(max_gamma_norm)
        self.min_slow_streak = max(2, int(min_slow_streak))
        self._last_x: Optional[np.ndarray] = None
        self._last_f: Optional[np.ndarray] = None
        self._last_damping: Optional[float] = None
        self._dx_hist: List[np.ndarray] = []
        self._df_hist: List[np.ndarray] = []
        self._slow_streak: int = 0

    def reset(self) -> None:
        """清空历史切空间窗口与慢收缩计数。"""
        self._last_x = None
        self._last_f = None
        self._last_damping = None
        self._dx_hist.clear()
        self._df_hist.clear()
        self._slow_streak = 0

    def update_and_propose(
        self,
        x_prev: np.ndarray,
        x_next: np.ndarray,
        *,
        step_ratio: float,
        damping: float = 0.0,
        allow_propose: bool = True,
        record_history: bool = True,
    ) -> Optional[np.ndarray]:
        """记录本步满步转移并按需通过列归一化薄 QR 构造 Anderson 外推候选点。"""
        x_prev_arr = np.asarray(x_prev, dtype=np.float64)
        x_next_arr = np.asarray(x_next, dtype=np.float64)
        if x_prev_arr.ndim != 1 or x_next_arr.ndim != 1 or x_prev_arr.size == 0 or x_prev_arr.size != x_next_arr.size:
            self.reset()
            return None
        x_prev = x_prev_arr
        x_next = x_next_arr
        d_cur = float(damping)
        if not np.isfinite(d_cur):
            self.reset()
            return None
        if (self._last_x is not None and self._last_x.size != x_prev.size) or (
            self._dx_hist and self._dx_hist[-1].size != x_prev.size
        ):
            self.reset()
        if self._last_damping is not None and abs(d_cur - self._last_damping) > max(5e-5, 0.25 * max(d_cur, self._last_damping)):
            # 阻尼发生显著量级变化时不动点映射已改变，重置切空间窗口
            self.reset()
        self._last_damping = d_cur

        if not record_history:
            # 显式标记的回溯/截断步不属于同一满步不动点映射，断开切空间锚点避免污染后续外推
            self._slow_streak = 0
            self._last_x = None
            self._last_f = None
            return None
        f_cur = np.asarray(x_next - x_prev, dtype=np.float64)
        if not np.all(np.isfinite(f_cur)):
            self.reset()
            return None
        prev_f_ref = self._last_f
        if self._last_x is not None and self._last_f is not None:
            dx_pair = np.asarray(x_prev - self._last_x, dtype=np.float64)
            df_pair = np.asarray(f_cur - self._last_f, dtype=np.float64)
            if np.all(np.isfinite(dx_pair)) and np.all(np.isfinite(df_pair)):
                self._dx_hist.append(dx_pair)
                self._df_hist.append(df_pair)
                if len(self._dx_hist) > self.m:
                    self._dx_hist.pop(0)
                    self._df_hist.pop(0)
        self._last_x = np.asarray(x_prev, dtype=np.float64).copy()
        self._last_f = f_cur

        sr = float(step_ratio)
        if allow_propose and (0.40 <= sr <= 1.35):
            self._slow_streak += 1
        else:
            self._slow_streak = 0
            return None

        # 计算连续两步方向余弦，用于识别同向慢线性爬行与正残差浅凹鞍点逃逸
        collinear_cos = 0.0
        if prev_f_ref is not None and prev_f_ref.size == f_cur.size:
            nf_cur = float(np.linalg.norm(f_cur))
            nf_prev = float(np.linalg.norm(prev_f_ref))
            if nf_cur > 1e-15 and nf_prev > 1e-15:
                collinear_cos = float(np.dot(f_cur, prev_f_ref)) / (nf_cur * nf_prev)

        def _forward_overrelax(ratio_val: float) -> Optional[np.ndarray]:
            if collinear_cos < 0.80:
                return None
            if ratio_val >= 0.96:
                alpha_fwd = 24.0
            else:
                alpha_fwd = min(16.0, max(1.0, (1.0 / max(1.0 - ratio_val, 0.06)) - 1.0))
            disp_fwd = alpha_fwd * f_cur
            if not np.all(np.isfinite(disp_fwd)):
                return None
            return np.asarray(x_next, dtype=np.float64) + disp_fwd

        # 浅凹鞍点加速滑出期（step_ratio > 0.995）：经典 Anderson 不动点公式 1/(1-rho)<0 会反向拉回鞍点，
        # 改为沿当前已验证下降方向作正向超松弛外推（外层仍受严格目标下降检验保护）。
        if sr > 0.995:
            if self._slow_streak >= 1 and collinear_cos >= 0.85:
                return _forward_overrelax(sr)
            return None

        k = len(self._df_hist)
        if self._slow_streak < self.min_slow_streak:
            if self._slow_streak >= 1 and collinear_cos >= 0.92 and 0.45 <= sr <= 0.98:
                return _forward_overrelax(sr)
            return None
        if k < 2:
            return _forward_overrelax(sr)

        dF = np.column_stack(self._df_hist)
        col_norms = np.linalg.norm(dF, axis=0)
        if not np.all(np.isfinite(col_norms)) or float(np.max(col_norms)) <= 1e-15:
            return _forward_overrelax(sr)
        valid_cols = col_norms > max(1e-15, 1e-12 * float(np.max(col_norms)))
        if not np.any(valid_cols):
            return _forward_overrelax(sr)
        dF_v = dF[:, valid_cols]
        norms_v = col_norms[valid_cols]
        dF_scaled = dF_v / norms_v[None, :]
        try:
            Q, R = np.linalg.qr(dF_scaled, mode="reduced")
            gamma_s, *_ = np.linalg.lstsq(R, Q.T @ f_cur, rcond=max(self.reg, 1e-6))
        except np.linalg.LinAlgError:
            return _forward_overrelax(sr)
        gamma = gamma_s / norms_v
        f_norm = max(float(np.linalg.norm(f_cur)), 1e-30)
        if (not np.all(np.isfinite(gamma))) or float(np.linalg.norm(gamma_s)) > self.max_gamma_norm * f_norm:
            return _forward_overrelax(sr)

        dX = np.column_stack(self._dx_hist)[:, valid_cols]
        extrap_disp = -((dX + dF_v) @ gamma)
        f_inf = float(np.max(np.abs(f_cur)))
        if (
            (not np.all(np.isfinite(extrap_disp)))
            or float(np.max(np.abs(extrap_disp))) > max(2.0, 2000.0 * f_inf)
            or float(np.dot(extrap_disp, f_cur)) <= 0.0
        ):
            return _forward_overrelax(sr)
        x_aa = np.asarray(x_next, dtype=np.float64) + extrap_disp
        if not np.all(np.isfinite(x_aa)):
            return None
        return x_aa

    def on_accepted(self, step_norm: Optional[float] = None) -> None:
        """大跨度外推采纳后重置旧切空间；局部线性化半径内（<=0.02）小步外推保留滚动窗口以形成多维 Krylov 加速。"""
        if step_norm is None or (not np.isfinite(float(step_norm))) or float(step_norm) > 0.02:
            self.reset()
        else:
            # 清空上一锚点对并重置慢步计数，强制后续先走纯不动点步向滚动窗口注入新切向量，避免在旧低维子空间原地重复投影
            self._last_x = None
            self._last_f = None
            self._slow_streak = 0

    def on_rejected(self) -> None:
        """外推点未降低目标函数时清空窗口并重新积累，防止连续无效试探。"""
        self.reset()


class NielsenTrustRegionController:
    """带 Nielsen (1999) 退避倍率 ν 与反极限环安全下界记忆的信赖域阻尼控制器。

    解决无状态阻尼更新律在强非凸/大残差临界阻尼附近出现的“1/3 猛降 → 撞壁回溯/归零弹回 → 再猛降”周期极限环：
    1. 完整实现 Nielsen 退避倍率 ``nu``（每次回溯 ``lam *= nu; nu = min(16, 2*nu)``，良态满步重置 ``nu=2``）；
    2. 对流体等非光滑悬崖极微步（``alpha < cliff_step``）支持单步跃迁（``cliff_bump``）；
    3. 当探测到 2 次“降阻尼/归零 → 回溯或严重失配弹回”反弹时，锁定临界阻尼安全下界 ``bounce_floor``，
       让系统稳停在最优曲率阻尼台阶并使 Anderson 加速窗口稳定生效；
    4. 一旦目标函数相对反弹点显著下降（默认 >= 10%），说明已离开高曲率区，自动释放 ``bounce_floor`` 恢复二阶收敛。
    """

    def __init__(self) -> None:
        self.nu: float = 2.0
        self.bounce_floor: float = 0.0
        self.bounce_ref_obj: float = np.inf
        self.bounce_count: int = 0
        self._was_reduced: bool = False
        self._just_zeroed: bool = False
        self._last_safe_nonzero: float = 0.0
        self._good_streak: int = 0
        self._calm_streak: int = 0
        self._zero_bounce_count: int = 0
        self._plateau_fullstep_streak: int = 0

    def reset(self) -> None:
        self.nu = 2.0
        self.bounce_floor = 0.0
        self.bounce_ref_obj = np.inf
        self.bounce_count = 0
        self._was_reduced = False
        self._just_zeroed = False
        self._last_safe_nonzero = 0.0
        self._good_streak = 0
        self._calm_streak = 0
        self._zero_bounce_count = 0
        self._plateau_fullstep_streak = 0

    def lm_guard_damping_ladder(
        self,
        base_ladder: Tuple[float, ...] = (1e-2, 1e-1, 1.0, 10.0),
    ) -> Tuple[float, ...]:
        """构造无阻尼步触发 LM 护栏时的试探阻尼序列。

        若此前刚经历过低阻尼归零撞壁（``_zero_bounce_count > 0`` 且上次安全阻尼小于 ``1e-2``），
        优先在 ``1e-2`` 之前插入贴近上次安全阻尼的低阻尼档位，避免一跃抬升数百倍浪费十余步重爬。
        """
        if self._zero_bounce_count > 0 and 0.0 < self._last_safe_nonzero < 1e-2:
            b1 = max(1e-5, float(self._last_safe_nonzero))
            b2 = min(1e-2, max(1e-4, b1 * 5.0))
            cands = []
            for v in (b1, b2) + tuple(base_ladder):
                fv = float(v)
                if not cands or fv > cands[-1] * 1.05:
                    cands.append(fv)
            return tuple(cands)
        return tuple(base_ladder)

    def notify_damping_activated(self, new_lam: float, current_obj: float = np.inf) -> None:
        """外部由无阻尼态重新激活阻尼时调用，检测“归零即撞壁弹回”极限环。"""
        lam_v = max(0.0, float(new_lam))
        if self._just_zeroed and lam_v > 0.0:
            self._zero_bounce_count += 1
            self.bounce_count += 1
            if self.bounce_count >= 2:
                # 若外部以微阻尼 (如 1e-5) 重新激活，按真实触发尺度锁定底线，严禁硬抬 100 倍至 1e-3 冻死二阶收敛
                floor_base = max(self._last_safe_nonzero, lam_v)
                if lam_v >= 1e-3:
                    floor_base = max(floor_base, 1e-3)
                self.bounce_floor = max(self.bounce_floor, floor_base)
                if np.isfinite(current_obj):
                    self.bounce_ref_obj = min(self.bounce_ref_obj, float(current_obj))
        self._just_zeroed = False
        self._was_reduced = False
        self._good_streak = 0
        self._calm_streak = 0
        self._plateau_fullstep_streak = 0
        if lam_v > 0.0:
            self._last_safe_nonzero = max(self._last_safe_nonzero, lam_v)

    def update(
        self,
        damping: float,
        rhs: Optional[np.ndarray],
        dx: Optional[np.ndarray],
        actual_drop: float,
        step_scale: float = 1.0,
        *,
        current_obj: float = np.inf,
        half_obj: bool = True,
        diag_reg: Optional[np.ndarray] = None,
        min_damping: float = 0.0,
        max_damping: float = 100.0,
        zero_cutoff: float = 1e-4,
        dx_growing: bool = False,
        cliff_step: float = 0.0,
        cliff_bump: float = 10.0,
        rel_step_norm: Optional[float] = None,
    ) -> Tuple[float, float]:
        lam = max(0.0, float(damping))
        alpha = float(step_scale)
        d_min = max(0.0, float(min_damping))
        d_max = max(d_min, float(max_damping))

        # 目标函数相对上次反弹点下降 >= 10%、连续 8 步严苛二次匹配，或连续 20 步良态满步零回溯/零失配时，
        # 自动释放下界记忆恢复二阶收敛；若已进入局部二阶吸引域（满步单调下降且步长较小），执行指数退火消除微步爬行
        if self.bounce_floor > 0.0 and (
            (
                np.isfinite(current_obj)
                and np.isfinite(self.bounce_ref_obj)
                and float(current_obj) <= 0.90 * self.bounce_ref_obj
            )
            or self._good_streak >= 8
            or self._calm_streak >= 20
        ):
            self.bounce_floor = 0.0
            self.bounce_count = 0
            self.bounce_ref_obj = np.inf
            self.nu = 2.0
            self._good_streak = 0
            self._calm_streak = 0
        elif (
            self.bounce_floor > 0.0
            and alpha >= 0.95
            and actual_drop >= 0.0
            and (not dx_growing)
            and (
                (rel_step_norm is not None and np.isfinite(float(rel_step_norm)) and float(rel_step_norm) <= 1.5e-2)
                or self._calm_streak >= 4
            )
        ):
            if self.bounce_floor <= 1.0e-4:
                self.bounce_floor = 0.0
                self.bounce_count = 0
                self.bounce_ref_obj = np.inf
            else:
                self.bounce_floor *= 0.25

        eff_min = min(d_max, max(d_min, self.bounce_floor))
        eff_zero_cut = float(zero_cutoff)
        if self._zero_bounce_count > 0 and eff_zero_cut > 0.0:
            eff_zero_cut = max(1e-8, eff_zero_cut * (0.01 ** min(self._zero_bounce_count, 3)))
        base_new, rho = nielsen_lm_damping_update(
            lam,
            rhs,
            dx,
            actual_drop,
            alpha,
            half_obj=half_obj,
            diag_reg=diag_reg,
            min_damping=eff_min,
            max_damping=d_max,
            zero_cutoff=eff_zero_cut,
            dx_growing=dx_growing,
            damping_was_reduced=self._was_reduced,
        )
        if lam <= 0.0:
            self._just_zeroed = False
            self._good_streak = 0
            self._calm_streak = 0
            self._plateau_fullstep_streak = 0
            return 0.0, float(rho)

        rho_eff = (rho if rho <= 1.0 else max(0.0, 2.0 - rho)) if np.isfinite(rho) else 0.0
        is_backtrack = (
            (not np.isfinite(alpha))
            or (not np.isfinite(actual_drop))
            or (alpha < 0.5)
            or (np.isfinite(rho) and rho <= 0.0)
            or ((not np.isfinite(rho)) and actual_drop <= 0.0)
        )
        is_poor_model = np.isfinite(alpha) and (alpha >= 0.8) and (rho_eff < 0.45)

        if is_backtrack or is_poor_model:
            self._good_streak = 0
            self._calm_streak = 0
            self._plateau_fullstep_streak = 0
            if self._was_reduced:
                # 严格仅对“缩减阻尼后立即碰壁弹回”的真实极限环计数并记录安全下界（上限 <= 0.25 * d_max）
                self.bounce_count += 1
                if self.bounce_count >= 2:
                    floor_cap = max(d_min, 0.25 * d_max)
                    self.bounce_floor = min(floor_cap, max(self.bounce_floor, 1.25 * lam))
                    if np.isfinite(current_obj):
                        self.bounce_ref_obj = min(self.bounce_ref_obj, float(current_obj))
            if is_backtrack:
                # 温和有效下降回溯（0.15 <= alpha < 0.5 且目标实降、rho > 0.10）：
                # 属于信赖域半径略偏大而非悬崖发散，按连续比例温和收紧阻尼，杜绝 1e-3 硬地板引发 30x+ 阻尼炸升与 6 步死循环
                is_mild_descent_bt = (
                    lam > 0.0
                    and (0.15 <= alpha < 0.5)
                    and float(actual_drop) > 0.0
                    and np.isfinite(rho)
                    and float(rho) > 0.10
                )
                if is_mild_descent_bt:
                    bump = max(1.5, min(float(self.nu), 2.0))
                    new_lam = min(d_max, max(eff_min, lam * bump))
                    self.nu = min(4.0, self.nu * 1.5)
                else:
                    if cliff_step > 0.0 and alpha < float(cliff_step):
                        bump = max(self.nu, float(cliff_bump))
                    else:
                        bump = self.nu
                    bt_floor_u = 1e-3
                    if diag_reg is not None and diag_reg.size > 0:
                        _fin_du = diag_reg[np.isfinite(diag_reg) & (diag_reg > 0.0)]
                        _d90_u = float(np.percentile(_fin_du, 90)) if _fin_du.size > 0 else 0.0
                        if np.isfinite(_d90_u) and _d90_u > 5e7:
                            bt_floor_u = min(1e-3, max(1e-6, 5e3 / _d90_u))
                    new_lam = min(d_max, max(eff_min, lam * bump, bt_floor_u))
                    self.nu = min(4.0, self.nu * 2.0)
            else:
                bump = max(1.5, 0.5 * self.nu) if rho_eff >= 0.25 else max(2.0, self.nu)
                new_lam = min(d_max, max(eff_min, lam * bump))
            self._was_reduced = False
            self._just_zeroed = False
            self._last_safe_nonzero = new_lam
            return float(new_lam), float(rho)

        # 良态步：重置退避倍率，受 eff_min 保护不跌穿已探明临界阻尼下界
        if alpha >= 0.8:
            self.nu = 2.0
            if self.bounce_floor > 0.0 and rho_eff >= 0.50:
                self._calm_streak += 1
            else:
                self._calm_streak = 0
            if self.bounce_floor > 0.0 and (0.85 <= rho <= 1.15) and not dx_growing:
                self._good_streak += 1
            else:
                self._good_streak = 0
        else:
            self._good_streak = 0
            self._calm_streak = 0
        new_lam = float(base_new)
        # 破除 Nielsen 三次方律在 rho_eff in [0.50, 0.70] 的平坦死区 (1-(2*0.52-1)^3 = 0.9999)：
        # 若连续 3 步良态满步单调下降且步长未放大，阻尼却几乎纹丝不动 (new_lam > 0.90*lam)，
        # 温和减半阻尼推动信赖域扩张（若下步撞壁，bounce_floor 会立即捕获稳停）
        if (
            alpha >= 0.95
            and float(actual_drop) > 0.0
            and (not dx_growing)
            and (0.50 <= rho_eff < 0.75)
            and new_lam > 0.90 * lam
        ):
            self._plateau_fullstep_streak += 1
            if self._plateau_fullstep_streak >= 3:
                new_lam = max(eff_min, 0.5 * lam)
                self._plateau_fullstep_streak = 0
        else:
            self._plateau_fullstep_streak = 0
        if eff_min > 0.0 and new_lam < eff_min:
            new_lam = eff_min
        if new_lam <= 0.0:
            self._just_zeroed = True
            self._last_safe_nonzero = max(lam, min(float(zero_cutoff), 2.0 * lam)) if lam > 0.0 else float(zero_cutoff)
            self._was_reduced = True
        else:
            self._just_zeroed = False
            if new_lam < lam - 1e-15:
                self._was_reduced = True
            elif new_lam >= 0.99 * lam:
                self._last_safe_nonzero = new_lam
        return float(new_lam), float(rho)


def nielsen_lm_damping_update(
    damping: float,
    rhs: Optional[np.ndarray],
    dx: Optional[np.ndarray],
    actual_drop: float,
    step_scale: float = 1.0,
    *,
    half_obj: bool = True,
    diag_reg: Optional[np.ndarray] = None,
    min_damping: float = 0.0,
    max_damping: float = 100.0,
    zero_cutoff: float = 1e-4,
    dx_growing: bool = False,
    damping_was_reduced: bool = False,
) -> Tuple[float, float]:
    """基于大残差对称增益比 |ρ - 1| 的 Nielsen (1999) 连续信赖域阻尼更新律。

    对于正则正规方程 ``(G + λ D) Δx = g``（其中 ``g = rhs = H^T W r``）：
    - 目标函数 ``J = c * r^T W r``（``c = 0.5`` 当 ``half_obj=True``，否则 ``c = 1.0``）；
    - 二次模型在步长 ``α = step_scale`` 处的精确预测下降量为：
      ``ΔJ_pred = c * [α(2 - α) (g^T Δx) + α^2 λ (Δx^T D Δx)]``；
    - 对称匹配度 ``ρ_eff = 1 - |ρ - 1|``（既识别 ``ρ < 0.5`` 的高估，也识别大残差非凸 ``ρ > 1.5`` 失配）：
      * ``ρ ≈ 1``（且步长未放大）时按 ``max(1/3, 1 - (2ρ_eff - 1)^3)`` 平滑缩减阻尼；
      * ``ρ ≈ 0.5`` 或 ``1.5`` 时因子趋近 ``1.0``，自动稳停在最优曲率阻尼台阶；
      * ``ρ < 0.25`` 或 ``ρ > 1.75`` 时提前温和抬升阻尼，防止撞回溯或过冲震荡。

    返回 ``(new_damping, rho)``。
    """
    lam = max(0.0, float(damping))
    alpha = float(step_scale)
    d_min = max(0.0, float(min_damping))
    d_max = max(d_min, float(max_damping))

    if lam <= 0.0:
        return 0.0, 1.0

    rho = np.nan
    if rhs is not None and dx is not None and rhs.size > 0 and rhs.size == dx.size and alpha > 0.0:
        g_dot_dx = float(np.dot(rhs, dx))
        if diag_reg is not None and diag_reg.size == dx.size:
            # 物理空间高压可压缩流体（π = P^2 ~ 1e6~1e8）的健康列 diag_g 可低至 1e-14，
            # 严禁使用 1e-12 绝对硬下界人为放大正则二次项 100~10000 倍而锁死信赖域高阻尼；
            # 改用非负有限值保护（仅防负数/NaN），精确还原真实二次模型预测下降量。
            diag_safe = np.where(np.isfinite(diag_reg) & (diag_reg > 0.0), diag_reg, 0.0)
            reg_quad = float(np.dot(dx * dx, diag_safe))
        else:
            reg_quad = float(np.dot(dx, dx))
        pred_raw = alpha * (2.0 - alpha) * g_dot_dx + (alpha * alpha) * lam * reg_quad
        pred_drop = (0.5 * pred_raw) if half_obj else pred_raw
        if np.isfinite(pred_drop) and pred_drop > 1e-30:
            rho = float(actual_drop) / pred_drop

    if alpha >= 0.8 and np.isfinite(rho) and rho > 0.0:
        # 大残差双向对称信赖域更新律（Nielsen 1999 连续缩减 + 临界阻尼防死区抬升）：
        # - rho_eff > 0.50 且步长未放大时按 Nielsen 原始连续律 max(1/3, 1 - (2*rho_eff - 1)^3) 平滑缩减，
        #   消除 [0.50, 0.70) 人为锁死带导致平滑峡谷阻尼降不下去的问题；
        # - rho_eff in [0.45, 0.50] 稳停；
        # - rho_eff < 0.45（实际降幅不足模型一半或严重非凸失配）果断按 1.5x~2.0x 越过临界阻尼。
        rho_eff = rho if rho <= 1.0 else max(0.0, 2.0 - rho)
        if rho_eff > 0.50:
            factor = max(1.0 / 3.0, 1.0 - (2.0 * rho_eff - 1.0) ** 3)
            # 上步刚缩减阻尼且本步满步二次拟合极佳 (0.75 <= rho <= 1.25) 时，步长放大属于信赖域释放的正常响应，不冻结缩减
            expected_release_growth = bool(damping_was_reduced and alpha >= 0.90 and (0.75 <= rho <= 1.25))
            if dx_growing and (not expected_release_growth) and factor < 1.0:
                factor = 1.0
        elif rho_eff >= 0.45:
            factor = 1.0
        else:
            factor = 2.0 if rho_eff < 0.25 else 1.5
        new_lam = lam * factor
        # 超高电纳/刚性网络在 Jacobi 相对阻尼模式下，若主体刚度（90 分位 diag_reg）> 5e7，则标称 zero_cutoff=1e-3
        # 对应的主体绝对正则项 λ·d_90 仍高达 5e4~1e6，过早一刀归零会导致弱模态瞬间过冲并反复弹回重开阻尼；
        # 采用 90 分位而非 max 避免被单个零注入/换流器极端权重节点误触发，对普通网络保持 100% 零扰动。
        eff_zero_cutoff = float(zero_cutoff)
        if diag_reg is not None and diag_reg.size > 0 and eff_zero_cutoff > 0.0:
            _fin_dz = diag_reg[np.isfinite(diag_reg) & (diag_reg > 0.0)]
            d_reg_scale = float(np.percentile(_fin_dz, 90)) if _fin_dz.size > 0 else 0.0
            if np.isfinite(d_reg_scale) and d_reg_scale > 5e7:
                eff_zero_cutoff = min(eff_zero_cutoff, max(1e-7, 5e2 / d_reg_scale))
        if new_lam < eff_zero_cutoff and d_min <= 0.0 and (0.75 <= rho <= 1.25) and (not dx_growing or bool(damping_was_reduced and alpha >= 0.90)):
            new_lam = 0.0
        else:
            new_lam = min(d_max, max(d_min, new_lam))
        return float(new_lam), float(rho)

    if (
        (not np.isfinite(alpha))
        or (not np.isfinite(actual_drop))
        or alpha < 0.5
        or (np.isfinite(rho) and rho <= 0.0)
        or ((not np.isfinite(rho)) and float(actual_drop) <= 0.0)
    ):
        if np.isfinite(alpha) and lam > 0.0 and (0.15 <= alpha < 0.5) and np.isfinite(actual_drop) and float(actual_drop) > 0.0 and np.isfinite(rho) and float(rho) > 0.10:
            new_lam = min(d_max, max(lam * 2.0, d_min))
            return float(new_lam), float(rho)
        bt_floor_n = 1e-3
        if diag_reg is not None and diag_reg.size > 0:
            _fin_dn = diag_reg[np.isfinite(diag_reg) & (diag_reg > 0.0)]
            _d90_n = float(np.percentile(_fin_dn, 90)) if _fin_dn.size > 0 else 0.0
            if np.isfinite(_d90_n) and _d90_n > 5e7:
                bt_floor_n = min(1e-3, max(1e-6, 5e3 / _d90_n))
        new_lam = min(d_max, max(lam * 2.0, max(bt_floor_n, d_min)))
        return float(new_lam), float(rho) if np.isfinite(rho) else 0.0

    return float(min(d_max, max(d_min, lam))), float(rho) if np.isfinite(rho) else 0.5


def projected_box_kkt_residual(
    x: np.ndarray,
    rhs: np.ndarray,
    diag_g: np.ndarray,
    v_cols: np.ndarray,
    v_min,
    v_max,
    *,
    core_cols: Optional[np.ndarray] = None,
    margin=1e-4,
    state_scales: Optional[np.ndarray] = None,
    diag_floor: float = 1.0,
) -> Tuple[float, float]:
    """计算带盒约束非线性最小二乘的归一化投影 KKT 一阶最优性残差。

    扣除已紧贴下界/上界且梯度继续指向可行域外侧的活跃不等式约束分量后，
    按 ``|rhs_i| / (max(diag_g_i, diag_floor) * scale_i)`` 返回 ``(core_kkt, all_kkt)``。
    支持标量边界（如电侧统一电压界）或逐列异构边界数组（如流体/多能全状态盒约束）。
    """
    if rhs.size == 0 or diag_g.size != rhs.size or x.size != rhs.size:
        return np.inf, np.inf
    eff_rhs = np.asarray(rhs, dtype=np.float64).copy()
    vc = np.asarray(v_cols, dtype=np.intp)
    if vc.size > 0:
        xv = x[vc]
        rv = eff_rhs[vc]
        lo_arr = np.asarray(v_min, dtype=np.float64)
        hi_arr = np.asarray(v_max, dtype=np.float64)
        if lo_arr.ndim > 0 and lo_arr.size == x.size:
            lo_v = lo_arr[vc]
        else:
            lo_v = lo_arr
        if hi_arr.ndim > 0 and hi_arr.size == x.size:
            hi_v = hi_arr[vc]
        else:
            hi_v = hi_arr
        m_arr = np.asarray(margin, dtype=np.float64)
        if m_arr.ndim > 0 and m_arr.size == x.size:
            m_v = m_arr[vc]
        else:
            m_v = m_arr
        pin = (np.isfinite(lo_v) & (xv <= lo_v + m_v) & (rv < 0.0)) | (
            np.isfinite(hi_v) & (xv >= hi_v - m_v) & (rv > 0.0)
        )
        if np.any(pin):
            eff_rhs[vc[pin]] = 0.0
    denom = np.maximum(np.asarray(diag_g, dtype=np.float64), float(diag_floor))
    if state_scales is not None and np.asarray(state_scales).size == rhs.size:
        denom = denom * np.maximum(np.asarray(state_scales, dtype=np.float64), 1.0e-12)
    scaled = np.abs(eff_rhs) / denom
    all_kkt = float(np.max(scaled)) if scaled.size else 0.0
    if core_cols is not None and core_cols.size > 0:
        core_kkt = float(np.max(scaled[np.asarray(core_cols, dtype=np.intp)]))
    else:
        core_kkt = all_kkt
    return core_kkt, all_kkt


def compute_robust_outlier_norm_floor(
    residual: Optional[np.ndarray],
    weight: Optional[np.ndarray],
    threshold: float,
    *,
    protected_mask: Optional[np.ndarray] = None,
    n_state: int = 0,
) -> float:
    """基于加权残差鲁棒中位数尺度（Hampel-MAD）计算自适应弹性坏数据归一化残差门槛。

    - 自动剔除伪量测、零注入紧约束（``w > 1e6``）及零冗余（``|r| <= 1e-7``）行对中位数的稀释；
    - 按冗余自由度比例 ``sqrt(1 - 0.85 * n_state / m_eff)`` 折算等效标准化残差背景尺度 ``sigma_bg``；
    - 低背景噪声下门槛平滑降至 ``max(5.5, 1.8 * threshold)`` 以召回中等幅度粗差，
      高背景噪声/过紧权重下自动按 ``4.2 * sigma_bg`` 抬升以严防雪崩误删。
    """
    thr = max(1.0, float(threshold))
    fallback_floor = max(6.0, 2.0 * thr)
    if residual is None or weight is None:
        return fallback_floor
    r_arr = np.asarray(residual, dtype=np.float64).ravel()
    w_arr = np.asarray(weight, dtype=np.float64).ravel()
    if r_arr.size == 0 or r_arr.size != w_arr.size:
        return fallback_floor
    # 统计被排除的紧等式约束行（w > 1e6），在自由度折算中扣除已消元的状态维数，避免含守恒约束的管网虚抬门槛
    n_eq = int(np.count_nonzero(np.isfinite(w_arr) & (w_arr > 1.0e6)))
    valid = np.isfinite(r_arr) & np.isfinite(w_arr) & (w_arr > 1e-3) & (w_arr <= 1.0e6)
    if protected_mask is not None:
        pm = np.asarray(protected_mask, dtype=bool).ravel()
        if pm.size == r_arr.size:
            valid &= ~pm
    if not np.any(valid):
        return fallback_floor
    w_val = w_arr[valid]
    r_val = np.abs(r_arr[valid])
    # 异构权重场景（如高精度母线电压 w=1e4 与普通功率量测 w=1e2 并存）下，
    # 仅在样本量最大的主导权重数量级桶上估计全局背景噪声尺度，防止少数高权测点虚抬全网门槛漏删普通桶粗差
    if w_val.size >= 20 and (float(w_val.max()) / max(float(w_val.min()), 1e-12)) >= 1.0e3:
        w_bkt = np.floor(np.log10(np.maximum(w_val, 1e-12))).astype(np.int64)
        uniq_b, cnt_b = np.unique(w_bkt, return_counts=True)
        dom_b = int(uniq_b[int(np.argmax(cnt_b))])
        dom_m = w_bkt == dom_b
        if int(np.count_nonzero(dom_m)) >= 12:
            w_val = w_val[dom_m]
            r_val = r_val[dom_m]
    u_all = np.sqrt(w_val) * r_val
    nz = u_all > 1.0e-6
    u_nz = u_all[nz]
    if u_nz.size < 6:
        return fallback_floor
    # 若大量测点几乎零残差（主背景极度干净），禁止仅凭滤后少数被未删粗差连坐的行将门槛虚抬至崩溃
    if u_nz.size < int(0.75 * u_all.size) and float(np.median(u_all)) < 0.1:
        return float(max(5.5, 1.8 * thr))
    m_eff = float(u_nz.size)
    n_state_eff = max(0, int(n_state) - n_eq)
    dof_scale = float(np.sqrt(np.clip(1.0 - 0.85 * float(n_state_eff) / max(m_eff, 1.0), 0.30, 1.0)))
    u_std = u_nz / dof_scale
    med_s = robust_half_normal_scale(u_std)
    sigma_bg = max(1.0, med_s)
    cap_floor = max(25.0, 8.0 * thr)
    return float(min(max(5.5, 1.8 * thr, 4.5 * sigma_bg), cap_floor))


def compute_equilibrated_alm_weights(
    H,
    base_weights: np.ndarray,
    eq_rows: np.ndarray,
    *,
    state_scales: Optional[np.ndarray] = None,
    gamma: float = 5.0e3,
    min_rho: float = 1.0e5,
    max_rho: float = 5.0e9,
) -> np.ndarray:
    """按标幺状态空间逐行局部列刚度均衡原理（Row-Equilibrated Stiffness Principle）定标等式守恒罚权重。

    对每条等式守恒约束行 j in C：
    - 构造标幺雅可比 H_tilde = H * diag(s_x)，计算非守恒有效实测行在各状态列 k 上的信息刚度
      d_real[k] = sum_{i not in C} w_i * H_tilde[i, k]^2；
    - 取约束行 j 支撑列上的最大局部实测耦合刚度 K_loc[j] = max_{k: H_tilde[j,k] != 0} d_real[k]；
    - 设定逐行罚参数 rho_j = gamma * max(K_loc[j], E_med, 1.0) / ||h_tilde_j||_2^2（默认 gamma = 1e3）。
    由此保证正规方程条件数相对增量恒定受控于 O(gamma) = 1e3（彻底免除 1e18 双精度病态），且每轮
    Hestenes-Powell 乘子更新严格以压缩因子 <= 1 / (1 + gamma) ~ 1e-3 跨任意阻抗/权重量级指数闭合。
    """
    w_base = np.asarray(base_weights, dtype=np.float64)
    w_out = w_base.copy()
    eq_idx = np.asarray(eq_rows, dtype=np.intp).ravel()
    if H is None or eq_idx.size == 0 or w_base.size == 0:
        return w_out
    H_csr = (
        (H if getattr(H, "format", None) == "csr" else H.tocsr())
        if is_sparse_matrix(H)
        else SP_CSR_MATRIX(np.asarray(H, dtype=np.float64))
    )
    m, n = int(H_csr.shape[0]), int(H_csr.shape[1])
    if m != w_base.size or n <= 0:
        return w_out

    non_eq_mask = np.ones(m, dtype=bool)
    non_eq_mask[eq_idx] = False
    real_mask = non_eq_mask & np.isfinite(w_base) & (w_base > 0.0) & (w_base <= 1.0e9)
    w_real_vec = np.where(real_mask, w_base, 0.0)

    if H_csr.nnz > 0:
        if not getattr(H_csr, "has_canonical_format", True):
            H_csr = H_csr.copy()
            H_csr.sum_duplicates()
        nnz_h = int(H_csr.indptr[-1])
        h_dat = np.asarray(H_csr.data[:nnz_h], dtype=np.float64)
        h_idx = H_csr.indices[:nnz_h]
        if state_scales is not None and np.asarray(state_scales).size == n:
            _sx_raw = np.asarray(state_scales, dtype=np.float64).ravel()
            s_x = np.where(np.isfinite(_sx_raw), np.maximum(np.abs(_sx_raw), 1.0e-9), 1.0)
            d_pu = h_dat * s_x[h_idx]
        else:
            d_pu = h_dat
        d_pu_sq = d_pu * d_pu
        row_counts = np.diff(H_csr.indptr)
        row_ids = np.repeat(np.arange(m, dtype=np.intp), row_counts)
        row_sq = np.bincount(row_ids, weights=d_pu_sq, minlength=m)
        # 仅在有效正权实测行且有限导数上累加列刚度，先屏蔽再乘杜绝 0.0 * Inf = NaN 与 RuntimeWarning
        w_row_e = w_real_vec[row_ids]
        valid_stiff = (w_row_e > 0.0) & np.isfinite(d_pu_sq)
        safe_d_sq = np.where(valid_stiff, d_pu_sq, 0.0)
        stiff_w = safe_d_sq * np.where(valid_stiff, w_row_e, 0.0)
        col_stiff = np.bincount(h_idx, weights=stiff_w, minlength=n)
        col_stiff = np.where(np.isfinite(col_stiff) & (col_stiff > 0.0), col_stiff, 0.0)
    else:
        row_sq = np.zeros(m, dtype=np.float64)
        col_stiff = np.zeros(n, dtype=np.float64)

    real_row_e = w_base[real_mask] * row_sq[real_mask]
    valid_e = real_row_e[np.isfinite(real_row_e) & (real_row_e > 1.0e-12) & (real_row_e < 1.0e15)]
    e_med = float(np.median(valid_e)) if valid_e.size else 10.0
    stiff_floor = max(1.0, e_med)

    gamma_f = max(float(gamma), 10.0)
    lo_rho = float(min_rho)
    hi_rho = float(max_rho)

    h2_eq = row_sq[eq_idx]
    valid_eq_mask = np.isfinite(h2_eq) & (h2_eq > 1.0e-12)
    if np.any(valid_eq_mask):
        eq_valid = eq_idx[valid_eq_mask]
        h2_valid = h2_eq[valid_eq_mask]
        k_loc_arr = np.full(eq_valid.size, stiff_floor, dtype=np.float64)
        H_eq = H_csr[eq_valid, :].copy()
        if H_eq.nnz > 0:
            H_eq.eliminate_zeros()
        if H_eq.nnz > 0:
            eq_nnz_per_row = np.diff(H_eq.indptr)
            non_empty = eq_nnz_per_row > 0
            if np.any(non_empty):
                starts = H_eq.indptr[:-1][non_empty]
                row_max_stiff = np.maximum.reduceat(col_stiff[H_eq.indices], starts)
                k_loc_arr[non_empty] = np.maximum(row_max_stiff, stiff_floor)
        rho_arr = (gamma_f * k_loc_arr) / np.maximum(h2_valid, 1.0e-6)
        w_eq_base = np.where(np.isfinite(w_base[eq_valid]) & (w_base[eq_valid] > 0.0), w_base[eq_valid], 0.0)
        lower_arr = np.maximum(w_eq_base, lo_rho)
        w_out[eq_valid] = np.minimum(np.maximum(rho_arr, lower_arr), hi_rho)
    return w_out


def _alm_beta_ladder_search(
    ladder: Sequence[float],
    trial_fn: Callable[[float], Optional[np.ndarray]],
    trust_radius: float,
    memory: Dict[str, int],
    key: str,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], float]:
    """带记忆起点的 ALM 阻尼阶梯搜索。

    语义与“自低向高逐档试算、取首个无穷范数落入信赖域的档位”一致（步长范数随阻尼单调减小时严格等价），
    但从同一次投影内上次采纳的档位起步：命中则向下逐档验证取最低满足档，未命中则向上搜索，
    避免每次调用都从最小阻尼档开始重复数值分解。

    返回 ``(满足信赖域的步长, 全部超界时的最小范数候选, 该候选范数)``；前者非空时后两项为 ``(None, inf)``。
    """
    n_lad = len(ladder)
    if n_lad == 0:
        return None, None, np.inf
    start = min(max(int(memory.get(key, 0)), 0), n_lad - 1)
    tried: Dict[int, Tuple[Optional[np.ndarray], float]] = {}

    def _try(idx: int) -> Tuple[Optional[np.ndarray], float]:
        if idx not in tried:
            try:
                du = trial_fn(float(ladder[idx]))
            except Exception:
                du = None
            if du is None:
                tried[idx] = (None, np.inf)
            else:
                tried[idx] = (du, float(np.max(np.abs(du))) if du.size else 0.0)
        return tried[idx]

    du0, n0 = _try(start)
    if du0 is not None and n0 <= trust_radius:
        ok_idx = start
        idx = start - 1
        while idx >= 0:
            du_i, n_i = _try(idx)
            if du_i is None or n_i > trust_radius:
                break
            ok_idx = idx
            idx -= 1
        memory[key] = ok_idx
        return tried[ok_idx][0], None, np.inf
    for idx in range(start + 1, n_lad):
        du_i, n_i = _try(idx)
        if du_i is not None and n_i <= trust_radius:
            memory[key] = idx
            return du_i, None, np.inf
    # 无穷范数 ||du(beta)||_inf 不严格随 beta 单调递减：若 start 及向上档位全部超界，
    # 从 start-1 向下补扫至 0（取满足信赖域的最低阻尼档），避免记忆高位漏检合法低阻尼满步
    if start > 0:
        low_ok = None
        for idx in range(0, start):
            du_i, n_i = _try(idx)
            if du_i is not None and n_i <= trust_radius:
                low_ok = idx
                break
        if low_ok is not None:
            memory[key] = low_ok
            return tried[low_ok][0], None, np.inf
    # 全部超界：按原升序扫描的严格小于比较规则在已试档位中取最小范数候选
    best_idx = None
    best_norm = np.inf
    for idx in sorted(tried):
        du_i, n_i = tried[idx]
        if du_i is not None and n_i < best_norm:
            best_norm = n_i
            best_idx = idx
    if best_idx is None:
        return None, None, np.inf
    memory[key] = best_idx
    return None, tried[best_idx][0], best_norm


@dataclass
class ElectricProjectionCheck:
    """Quality of the terminal state, separate from the last main WLS step."""
    max_step: float = 0.0
    eq_error: Optional[float] = None
    eq_tolerance: Optional[float] = None
    free_relative_drop: float = 0.0

    def apply(self, result):
        result.projection_max_correction = self.max_step
        result.projection_eq_error = self.eq_error
        result.projection_eq_tolerance = self.eq_tolerance
        result.projection_free_relative_drop = self.free_relative_drop
        if self.eq_error is not None and not (
            self.eq_error <= self.eq_tolerance and self.free_relative_drop <= 1.0e-6
        ):
            result.converged = False


def _polish_electric_projection(
    check, x, ze, res, weights, eq, scales, evaluate, jacobian, clip, valid,
):
    """Polish nearly feasible equalities, then refit unconstrained electrical states."""
    active = weights > 0.0
    all_active = bool(np.all(active))
    w_act = weights if all_active else np.ascontiguousarray(weights[active], dtype=np.float64)
    cost_buf = np.empty(w_act.size, dtype=np.float64)

    def _as_csr_nocopy(mat):
        return mat if getattr(mat, "format", None) == "csr" else SP_CSR_MATRIX(mat)

    def cost(r):
        if all_active:
            np.multiply(w_act, r, out=cost_buf)
            return float(0.5 * np.dot(cost_buf, r))
        ra = r[active]
        np.multiply(w_act, ra, out=cost_buf)
        return float(0.5 * np.dot(cost_buf, ra))

    def eq_error(r):
        return float(np.max(np.abs(r[eq]) / scales))

    def trial(delta):
        candidate = x + delta
        if clip is not None:
            candidate = clip(x, candidate)
        if not np.all(np.isfinite(candidate)) or (valid is not None and not valid(candidate)):
            return None
        z_new, r_new = evaluate(candidate)
        if all_active:
            if not np.all(np.isfinite(r_new)):
                return None
        elif not np.all(np.isfinite(r_new[active])):
            return None
        return candidate, z_new, r_new

    # 逐行均衡最小范数序列牛顿精修（最多 3 轮）：当主 ALM 停留在 tol_eq 附近时，
    # 优先使用高速正规方程 B B^T；若检测到高条件数平方失真（线性化残差未有效收缩），
    # 自动切换至条件数不平方的 Hachtel 增广鞍点系统 [I, B^T; B, -delta I]，杜绝低压配网大 R/X 数值崩溃。
    has_fast_spd = is_aat_normal_solver_available()
    err = eq_error(res)
    if check.eq_tolerance < err <= 1000.0 * check.eq_tolerance:
        n_eq_p = int(len(eq))
        n_x_p = int(x.size)
        for _eq_pass in range(3):
            if err <= check.eq_tolerance or err > 1000.0 * check.eq_tolerance:
                break
            J = _as_csr_nocopy(jacobian(x))[eq]
            row_norm = np.sqrt(np.asarray(J.power(2).sum(axis=1)).ravel())
            inv = 1.0 / np.maximum(row_norm, 1.0e-12)
            B = SP_DIAGS(inv) @ J
            rhs_b = res[eq] * inv
            dx = None
            if has_fast_spd and n_eq_p >= 1000:
                eq_solver = CholmodAAtNormalEquationSolver(
                    assume_fixed_pattern=False, ordering_method="auto", two_level_factorization=True
                )
                try:
                    dual, _ = eq_solver.solve(
                        B.tocsc(),
                        rhs_b,
                        return_factor_diag=False,
                        damping=1.0e-10,
                        allow_slow_fallback=True,
                        auto_scale=False,
                    )
                    if np.all(np.isfinite(dual)):
                        dx = B.T @ dual
                except Exception:
                    dx = None
                finally:
                    if hasattr(eq_solver, "_reset_pardiso"):
                        try:
                            eq_solver._reset_pardiso()
                        except Exception:
                            pass
            if dx is None:
                gram = (B @ B.T + 1.0e-10 * SP_EYE(n_eq_p)).tocsc()
                try:
                    dual = SP_SPSOLVE(gram, rhs_b, permc_spec="MMD_AT_PLUS_A")
                    if np.all(np.isfinite(dual)):
                        dx = B.T @ dual
                except (RuntimeError, np.linalg.LinAlgError):
                    dx = None
            # 校验线性化等式闭合度 ||r_eq - J dx||_inf：若正规方程因条件数平方导致解失真，切换 Hachtel 增广鞍点系统
            lin_err = float("inf")
            if dx is not None and np.all(np.isfinite(dx)):
                lin_err = float(np.max(np.abs((res[eq] - (J @ dx)) / scales)))
            if (dx is None) or (not np.isfinite(lin_err)) or (lin_err > 0.25 * err):
                try:
                    B_csc = B.tocsc()
                    K_aug = SP_BMAT(
                        [
                            [SP_EYE(n_x_p, format="csc"), B_csc.T],
                            [B_csc, -1.0e-14 * SP_EYE(n_eq_p, format="csc")],
                        ],
                        format="csc",
                    )
                    rhs_aug = np.zeros(n_x_p + n_eq_p, dtype=np.float64)
                    rhs_aug[n_x_p:] = rhs_b
                    sol_aug = SP_SPSOLVE(K_aug, rhs_aug, permc_spec="MMD_AT_PLUS_A")
                    if sol_aug is not None and sol_aug.size == (n_x_p + n_eq_p) and np.all(np.isfinite(sol_aug[:n_x_p])):
                        dx_aug = sol_aug[:n_x_p]
                        lin_err_aug = float(np.max(np.abs((res[eq] - (J @ dx_aug)) / scales)))
                        if np.isfinite(lin_err_aug) and (dx is None or lin_err_aug < lin_err):
                            dx = dx_aug
                            lin_err = lin_err_aug
                except Exception:
                    pass
            if dx is None or not np.all(np.isfinite(dx)):
                break
            dx_inf = float(np.max(np.abs(dx)))
            if dx_inf <= 0.0 or dx_inf > 2.0e-2:
                break
            before = cost(res)
            accepted_eq_step = False
            for alpha_eq in (1.0, 0.5, 0.25):
                step_eq = alpha_eq * dx
                step_eq_inf = float(np.max(np.abs(step_eq)))
                if step_eq_inf > 2.0e-2:
                    continue
                candidate = trial(step_eq)
                if candidate is None:
                    continue
                cand_err = eq_error(candidate[2])
                if not (np.isfinite(cand_err) and cand_err < err):
                    continue
                cand_cost = cost(candidate[2])
                # 满足硬约束 c(x)=0 存在合法一阶拉格朗日代价 lambda^T c：
                # 当状态微移 (<= 2e-3) 且等式闭合入容差或单步显著收缩 (<= 0.5*err) 时，
                # 允许 1e-3 相对目标微调预算（超低噪声小目标下按每活跃量测 <= 1e-4、封顶 0.25 兜底），避免误拒精确闭合步。
                if step_eq_inf <= 2.0e-3 and (cand_err <= check.eq_tolerance or cand_err <= 0.5 * err):
                    n_act_p = int(w_act.size)
                    cost_budget = max(1.0e-3 * max(1.0, before), min(0.25, 1.0e-4 * float(max(n_act_p, 1))))
                elif step_eq_inf <= 1.0e-2 and cand_err <= check.eq_tolerance:
                    cost_budget = 1.0e-4 * max(1.0, before)
                else:
                    cost_budget = 1.0e-6 * max(1.0, before)
                if cand_cost <= before + cost_budget:
                    x, ze, res = candidate
                    err = cand_err
                    accepted_eq_step = True
                    break
            if not accepted_eq_step:
                break

    # Only change columns outside the hard rows' structural support. Even
    # derivatives that vanish at a flat start may reappear after a voltage step.
    H = _as_csr_nocopy(jacobian(x))
    free = np.ones(x.size, dtype=bool)
    free[H[eq].indices] = False
    columns = np.flatnonzero(free)
    # Near voltage limits, current-magnitude rows can need several damped
    # steps. Leave the final pass for checking the actual returned state.
    # 大规模场景复用多核 PARDISO / CHOLMOD 稀疏 SPD 求解器，避免多轮回退至单线程 SuperLU (spsolve)
    # 固定按全部自由列 columns 维度求解（非 moving 列权重置 0、由 damping=1e-10 保 SPD），
    # 保证 64 步精修全程仅执行 1 次 METIS 符号分析，避免每步因 moving 维数微变重建句柄。
    polish_solver = (
        CholmodAAtNormalEquationSolver(
            assume_fixed_pattern=True, ordering_method="auto", two_level_factorization=True
        )
        if (has_fast_spd and columns.size >= 800)
        else None
    )
    col_pos_map = np.full(x.size, -1, dtype=np.int32)
    if columns.size:
        col_pos_map[columns] = np.arange(columns.size, dtype=np.int32)
    sub_tpl = None
    max_steps = 64
    max_ext_steps = 128
    dx = np.zeros_like(x)
    diag_buf_p = np.empty(columns.size, dtype=np.float64) if columns.size else None
    inv_full_p = np.empty(columns.size, dtype=np.float64) if columns.size else None
    rhs_full_p = np.empty(columns.size, dtype=np.float64) if columns.size else None
    cur_cost: Optional[float] = None
    eq_n = int(eq.size)
    eq_first = int(eq[0]) if eq_n > 0 else -1
    eq_last = int(eq[-1]) if eq_n > 0 else -1
    polish_stall_streak = 0
    best_polish_drop = float("inf")
    init_polish_drop: Optional[float] = None
    chord_ready = False
    chord_frozen_steps = 0
    chord_prev_moving: Optional[np.ndarray] = None
    chord_inv: Optional[np.ndarray] = None
    prev_x_pol: Optional[np.ndarray] = None
    prev_grad_pol: Optional[np.ndarray] = None
    secant_curv = np.zeros(columns.size, dtype=np.float64) if columns.size else np.empty(0, dtype=np.float64)
    try:
        for attempt in range(max_ext_steps + 1):
            if not columns.size:
                break
            if not getattr(H, "has_canonical_format", True):
                H = H.copy()
                H.sum_duplicates()
            if not getattr(H, "has_sorted_indices", True):
                H = H.copy()
                H.sort_indices()
            h_ip = H.indptr
            h_idx = H.indices
            tpl_hit = (
                sub_tpl is not None
                and sub_tpl[0] == H.shape
                and sub_tpl[1] == int(H.nnz)
                and (
                    (not h_ip.flags.writeable and sub_tpl[2] is h_ip)
                    or (
                        (h_ip.size == 0 or (h_ip[0] == sub_tpl[4][0] and h_ip[-1] == sub_tpl[4][-1]))
                        and np.array_equal(sub_tpl[4], h_ip)
                    )
                )
                and (
                    (not h_idx.flags.writeable and sub_tpl[3] is h_idx)
                    or (
                        (h_idx.size == 0 or (h_idx[0] == sub_tpl[5][0] and h_idx[-1] == sub_tpl[5][-1]))
                        and np.array_equal(sub_tpl[5], h_idx)
                    )
                )
            )
            if not tpl_hit:
                n_m = int(H.shape[0])
                h_row_len = np.diff(h_ip)
                h_row_ids = np.repeat(np.arange(n_m, dtype=np.int32), h_row_len)
                c_mapped = col_pos_map[h_idx]
                keep_ent = active[h_row_ids] & (c_mapped >= 0)
                sub_h_pos = np.flatnonzero(keep_ent).astype(np.intp, copy=False)
                if sub_h_pos.size == 0:
                    check.free_relative_drop = 0.0
                    break
                sub_r_orig = h_row_ids[sub_h_pos]
                sub_c_new = np.array(c_mapped[sub_h_pos], dtype=np.int32, copy=True)
                row_counts = np.bincount(sub_r_orig, minlength=n_m)
                rows_idx = np.flatnonzero(active & (row_counts > 0))
                if rows_idx.size == 0:
                    check.free_relative_drop = 0.0
                    break
                a_counts = row_counts[rows_idx].astype(np.int32, copy=False)
                a_indptr = np.empty(rows_idx.size + 1, dtype=np.int32)
                a_indptr[0] = 0
                np.cumsum(a_counts, out=a_indptr[1:])
                a_indptr.flags.writeable = False
                sub_c_new.flags.writeable = False
                root_w = np.sqrt(weights[rows_idx])
                sub_sqrt_w = np.sqrt(weights[sub_r_orig])
                widths_upper = int(a_counts.astype(np.int64) @ a_counts.astype(np.int64))
                sub_tpl = (
                    H.shape,
                    int(H.nnz),
                    h_ip if not h_ip.flags.writeable else None,
                    h_idx if not h_idx.flags.writeable else None,
                    h_ip.copy(),
                    h_idx.copy(),
                    sub_h_pos,
                    sub_c_new,
                    a_indptr,
                    rows_idx,
                    root_w,
                    sub_sqrt_w,
                    widths_upper,
                )
            (
                _, _, _, _, _, _,
                sub_h_pos,
                sub_c_new,
                a_indptr,
                rows_idx,
                root_w,
                sub_sqrt_w,
                widths_upper,
            ) = sub_tpl
            a_data = H.data[sub_h_pos] * sub_sqrt_w
            if not np.any(a_data != 0.0):
                check.free_relative_drop = 0.0
                break
            rhs = root_w * res[rows_idx]
            diag = None
            if NATIVE_AAT_DIAG_PAIR is not None and IS_NATIVE_KERNELS_AVAILABLE():
                if NATIVE_AAT_DIAG_PAIR(sub_c_new, a_data, None, int(columns.size), diag_buf_p, None):
                    diag = diag_buf_p
            if diag is None:
                diag = np.bincount(sub_c_new, weights=a_data * a_data, minlength=columns.size)
            A = build_canonical_csr_fast(
                a_data,
                sub_c_new,
                a_indptr,
                (int(rows_idx.size), int(columns.size)),
                has_sorted_indices=True,
                has_canonical_format=True,
            )
            grad = np.asarray(A.T @ rhs, dtype=np.float64).ravel()
            if prev_x_pol is not None and prev_grad_pol is not None and columns.size:
                # 利用真实非线性梯度差计算逐列割线二阶正曲率补项（精准捕获近零交流电流锥尖缺失的二阶曲率，
                # 消除纯 GN 在锥尖两侧 60+ 步锯齿震荡；光滑列 secant_curv 自动衰减归零保持二次收敛）
                s_pol = x[columns] - prev_x_pol
                y_pol = grad - prev_grad_pol
                abs_s_pol = np.abs(s_pol)
                valid_s = abs_s_pol > 1.0e-12
                secant_curv *= 0.5
                if np.any(valid_s):
                    h_sec = np.zeros_like(diag)
                    h_sec[valid_s] = -y_pol[valid_s] / s_pol[valid_s]
                    # 仅对真实二阶正曲率显著超出 GN 对角近似的列（如近零电流幅值）叠加正曲率补项
                    excess = h_sec - diag
                    hi_curv = valid_s & np.isfinite(h_sec) & (h_sec > 1.5 * np.maximum(diag, 1.0e-12)) & (excess > 0.0)
                    if np.any(hi_curv):
                        cap_c = 1.0e4 * np.maximum(diag[hi_curv], 1.0)
                        add_c = np.minimum(excess[hi_curv], cap_c)
                        secant_curv[hi_curv] = np.maximum(secant_curv[hi_curv], add_c)
                secant_curv[secant_curv < 1.0e-6 * np.maximum(diag, 1.0)] = 0.0
            prev_x_pol = x[columns].copy() if columns.size else None
            prev_grad_pol = grad.copy() if columns.size else None
            diag_eff = diag + secant_curv if secant_curv.size else diag
            step = np.divide(grad, diag_eff, out=np.zeros_like(grad), where=diag_eff > 0)
            # The projected coordinate decrease accounts for active V/angle bounds.
            dx.fill(0.0)
            dx[columns] = step
            if clip is not None:
                step = (clip(x, x + dx) - x)[columns]
            drops = (grad - 0.5 * diag_eff * step) * step
            before = cost(res) if cur_cost is None else cur_cost
            cur_cost = before
            check.free_relative_drop = float(np.max(drops, initial=0.0) / max(1.0, before))
            if init_polish_drop is None:
                init_polish_drop = check.free_relative_drop
            if check.free_relative_drop <= 1.0e-10 or attempt == max_ext_steps:
                break
            if attempt >= max_steps and (
                check.free_relative_drop <= 1.0e-6
                or check.free_relative_drop > 1.0e-3
                or (init_polish_drop > 0.0 and check.free_relative_drop >= 0.95 * init_polish_drop)
            ):
                break
            if polish_stall_streak >= 1 and check.free_relative_drop <= 1.0e-6:
                # 已满足工程验收红线 (1e-6) 且单步相对降幅极微、位移已压入 <= 1e-5，直接终止避免锥尖空转
                break
            prev_best_drop = best_polish_drop
            if check.free_relative_drop < best_polish_drop:
                best_polish_drop = check.free_relative_drop

            # Solve a scaled Gauss-Newton step for all unpinned states together.
            # Avoid materializing the normal matrix for very dense local couplings.
            moving = (diag > 0) & ((step != 0) | (grad == 0))
            inv = 1.0 / np.sqrt(diag[moving])
            B = None
            use_lsmr = False
            if widths_upper > 8_000_000:
                B = (A[:, moving] @ SP_DIAGS(inv)).tocsr()
                B.eliminate_zeros()
                widths = np.diff(B.indptr).astype(np.int64)
                use_lsmr = bool(widths @ widths > 8_000_000)
            used_chord_step = False
            if use_lsmr:
                chord_ready = False
                du = SP_LSMR(B, rhs, damp=1e-5, atol=1e-12, btol=1e-12, maxiter=100)[0]
            else:
                du = None
                if (
                    chord_ready
                    and polish_solver is not None
                    and int(columns.size) >= 800
                    and chord_frozen_steps < 3
                    and check.free_relative_drop <= 1.0e-5
                    and chord_prev_moving is not None
                    and chord_inv is not None
                    and np.array_equal(moving, chord_prev_moving)
                ):
                    # Chord-Newton 冻结因子纯回代：近解处直接复用上步已分解 PARDISO 因子做 phase=33 纯回代
                    try:
                        rhs_full_p.fill(0.0)
                        rhs_full_p[moving] = grad[moving] * chord_inv
                        du_c = polish_solver.solve_with_cached_factor(rhs_full_p)
                        if du_c is not None and du_c.size == int(columns.size) and np.all(np.isfinite(du_c)):
                            du_try = du_c[moving]
                            # 严格下降性校验：grad^T (inv * du) > 0
                            if float(np.dot(grad[moving], chord_inv * du_try)) > 0.0:
                                du = du_try
                                used_chord_step = True
                    except Exception:
                        du = None
                        chord_ready = False
                if du is None and polish_solver is not None and int(columns.size) >= 800:
                    try:
                        # 保留只读固定稀疏结构 (sub_c_new, a_indptr) 不变，直接缩放数据并利用
                        # rhs_full[moving] = grad[moving] * inv 跳过构造 B 矩阵，全程 0 重分析且命中 O(1) 缓存
                        inv_full_p.fill(0.0)
                        inv_full_p[moving] = inv
                        at_data = (
                            NATIVE_SCALE_DATA_BY_INDICES(sub_c_new, a_data, inv_full_p)
                            if (NATIVE_SCALE_DATA_BY_INDICES is not None and IS_NATIVE_KERNELS_AVAILABLE())
                            else None
                        )
                        if at_data is None:
                            at_data = a_data * inv_full_p[sub_c_new]
                        B_full_T = build_canonical_csc_fast(
                            at_data,
                            sub_c_new,
                            a_indptr,
                            (int(columns.size), int(rows_idx.size)),
                            has_sorted_indices=True,
                            has_canonical_format=True,
                        )
                        B_full_T._aat_assembly_version = _next_aat_assembly_version()
                        rhs_full_p.fill(0.0)
                        rhs_full_p[moving] = grad[moving] * inv
                        du_full, _ = polish_solver.solve(
                            B_full_T,
                            rhs_full_p,
                            return_factor_diag=False,
                            damping=1.0e-10,
                            allow_slow_fallback=False,
                            auto_scale=False,
                        )
                        if du_full.size == int(columns.size) and np.all(np.isfinite(du_full)):
                            du = du_full[moving]
                            chord_ready = True
                            chord_frozen_steps = 0
                            chord_prev_moving = moving.copy()
                            chord_inv = inv.copy()
                    except Exception:
                        du = None
                        chord_ready = False
                if du is None:
                    chord_ready = False
                    if B is None:
                        B = (A[:, moving] @ SP_DIAGS(inv)).tocsr()
                    if secant_curv.size and bool(np.any(secant_curv[moving] > 0.0)):
                        reg_diag = 1.0e-10 + secant_curv[moving] * (inv * inv)
                        normal = (B.T @ B + SP_DIAGS(reg_diag)).tocsc()
                    else:
                        normal = (B.T @ B + 1.0e-10 * SP_EYE(B.shape[1])).tocsc()
                    try:
                        du = SP_SPSOLVE(normal, grad[moving] * inv, permc_spec="MMD_AT_PLUS_A")
                    except (RuntimeError, np.linalg.LinAlgError):
                        du = SP_LSMR(B, rhs, damp=1e-5, atol=1e-12, btol=1e-12, maxiter=100)[0]
            dx.fill(0)
            dx[columns[moving]] = (chord_inv if used_chord_step else inv) * du
            # Backtrack against the actual nonlinear residual. On a poor joint
            # direction, try the strongest feasible single coordinate with backtracking.
            accepted_polish = False
            accepted_factor_p = 0.0
            res_eq_cur = res[eq]
            eq_v0 = res_eq_cur[0] if eq_n > 0 else 0.0
            eq_v1 = res_eq_cur[-1] if eq_n > 0 else 0.0
            for factor in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125):
                candidate = trial(factor * dx)
                if candidate is not None:
                    r_cand = candidate[2]
                    if (
                        eq_n == 0
                        or (
                            r_cand[eq_first] == eq_v0
                            and r_cand[eq_last] == eq_v1
                            and np.array_equal(r_cand[eq], res_eq_cur)
                        )
                    ):
                        cand_cost = cost(r_cand)
                        if cand_cost < before:
                            x, ze, res = candidate
                            cur_cost = cand_cost
                            H = _as_csr_nocopy(jacobian(x))
                            accepted_polish = True
                            accepted_factor_p = factor
                            break
            if (not accepted_polish) and used_chord_step and polish_solver is not None:
                # 冻结回代方向未能下降：立即失效冻结因子并当轮重做精确分解，确保不因 Chord 近似早退
                chord_ready = False
                chord_frozen_steps = 0
                try:
                    inv_full_p.fill(0.0)
                    inv_full_p[moving] = inv
                    at_data = (
                        NATIVE_SCALE_DATA_BY_INDICES(sub_c_new, a_data, inv_full_p)
                        if (NATIVE_SCALE_DATA_BY_INDICES is not None and IS_NATIVE_KERNELS_AVAILABLE())
                        else None
                    )
                    if at_data is None:
                        at_data = a_data * inv_full_p[sub_c_new]
                    B_full_T = build_canonical_csc_fast(
                        at_data,
                        sub_c_new,
                        a_indptr,
                        (int(columns.size), int(rows_idx.size)),
                        has_sorted_indices=True,
                        has_canonical_format=True,
                    )
                    B_full_T._aat_assembly_version = _next_aat_assembly_version()
                    rhs_full_p.fill(0.0)
                    rhs_full_p[moving] = grad[moving] * inv
                    du_full, _ = polish_solver.solve(
                        B_full_T,
                        rhs_full_p,
                        return_factor_diag=False,
                        damping=1.0e-10,
                        allow_slow_fallback=False,
                        auto_scale=False,
                    )
                    if du_full.size == int(columns.size) and np.all(np.isfinite(du_full)):
                        dx.fill(0)
                        dx[columns[moving]] = inv * du_full[moving]
                        for factor in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125):
                            candidate = trial(factor * dx)
                            if candidate is not None:
                                r_cand = candidate[2]
                                if (
                                    eq_n == 0
                                    or (
                                        r_cand[eq_first] == eq_v0
                                        and r_cand[eq_last] == eq_v1
                                        and np.array_equal(r_cand[eq], res_eq_cur)
                                    )
                                ):
                                    cand_cost = cost(r_cand)
                                    if cand_cost < before:
                                        x, ze, res = candidate
                                        cur_cost = cand_cost
                                        H = _as_csr_nocopy(jacobian(x))
                                        accepted_polish = True
                                        accepted_factor_p = factor
                                        break
                except Exception:
                    pass
            if accepted_polish:
                if used_chord_step:
                    if accepted_factor_p >= 0.5:
                        chord_frozen_steps += 1
                    else:
                        chord_ready = False
                elif accepted_factor_p < 1.0:
                    chord_ready = False
                step_rel_drop_p = (before - cur_cost) / max(1.0, abs(before))
                step_dx_inf_p = float(np.max(np.abs(accepted_factor_p * dx))) if dx.size else 0.0
                if check.free_relative_drop <= 1.0e-6 and (
                    step_rel_drop_p <= 1.0e-8
                    or (step_dx_inf_p <= 1.0e-5 and step_rel_drop_p <= 1.0e-6)
                    or (accepted_factor_p < 1.0 and step_rel_drop_p <= 1.0e-6)
                    or (attempt >= 1 and check.free_relative_drop > 0.8 * prev_best_drop and step_rel_drop_p <= 1.0e-6)
                ):
                    polish_stall_streak += 1
                else:
                    polish_stall_streak = 0
            if not accepted_polish:
                chord_ready = False
                # 无阻尼联合步（damping=1e-10）回溯失败时，优先尝试 LM 阻尼联合步与全维对角梯度联合步，
                # 防止弱耦合/近贴墙非线性导致退化为万维单坐标爬行。
                for lm_damp_p in (1.0e-3, 1.0e-1):
                    du_lm_p = None
                    if polish_solver is not None and int(columns.size) >= 800 and not use_lsmr:
                        try:
                            inv_full_p.fill(0.0)
                            inv_full_p[moving] = inv
                            at_data_lm = (
                                NATIVE_SCALE_DATA_BY_INDICES(sub_c_new, a_data, inv_full_p)
                                if (NATIVE_SCALE_DATA_BY_INDICES is not None and IS_NATIVE_KERNELS_AVAILABLE())
                                else None
                            )
                            if at_data_lm is None:
                                at_data_lm = a_data * inv_full_p[sub_c_new]
                            B_lm_T = build_canonical_csc_fast(
                                at_data_lm,
                                sub_c_new,
                                a_indptr,
                                (int(columns.size), int(rows_idx.size)),
                                has_sorted_indices=True,
                                has_canonical_format=True,
                            )
                            B_lm_T._aat_assembly_version = _next_aat_assembly_version()
                            rhs_full_p.fill(0.0)
                            rhs_full_p[moving] = grad[moving] * inv
                            du_full_lm, _ = polish_solver.solve(
                                B_lm_T,
                                rhs_full_p,
                                return_factor_diag=False,
                                damping=lm_damp_p,
                                allow_slow_fallback=False,
                                auto_scale=False,
                            )
                            if du_full_lm.size == int(columns.size) and np.all(np.isfinite(du_full_lm)):
                                du_lm_p = du_full_lm[moving]
                        except Exception:
                            du_lm_p = None
                    if du_lm_p is None and not use_lsmr:
                        try:
                            if B is None:
                                B = (A[:, moving] @ SP_DIAGS(inv)).tocsr()
                            normal_lm = (B.T @ B + lm_damp_p * SP_EYE(B.shape[1])).tocsc()
                            du_lm_p = SP_SPSOLVE(normal_lm, grad[moving] * inv, permc_spec="MMD_AT_PLUS_A")
                        except Exception:
                            du_lm_p = None
                    if du_lm_p is not None and np.all(np.isfinite(du_lm_p)):
                        dx.fill(0.0)
                        dx[columns[moving]] = inv * du_lm_p
                        for factor in (1.0, 0.5, 0.25):
                            candidate = trial(factor * dx)
                            if candidate is not None:
                                r_cand = candidate[2]
                                if (
                                    eq_n == 0
                                    or (
                                        r_cand[eq_first] == eq_v0
                                        and r_cand[eq_last] == eq_v1
                                        and np.array_equal(r_cand[eq], res_eq_cur)
                                    )
                                ):
                                    cand_cost = cost(r_cand)
                                    if cand_cost < before:
                                        x, ze, res = candidate
                                        cur_cost = cand_cost
                                        H = _as_csr_nocopy(jacobian(x))
                                        accepted_polish = True
                                        step_rel_drop_p = (before - cur_cost) / max(1.0, abs(before))
                                        if check.free_relative_drop <= 1.0e-6 and step_rel_drop_p <= 1.0e-6:
                                            polish_stall_streak += 1
                                        else:
                                            polish_stall_streak = 0
                                        break
                        if accepted_polish:
                            break
            if not accepted_polish:
                # 全维对角预条件联合步（零分解开销），同步推进所有活动自由列
                dx.fill(0.0)
                dx[columns] = step
                for factor in (0.5, 0.25, 0.125, 0.0625):
                    candidate = trial(factor * dx)
                    if candidate is not None:
                        r_cand = candidate[2]
                        if (
                            eq_n == 0
                            or (
                                r_cand[eq_first] == eq_v0
                                and r_cand[eq_last] == eq_v1
                                and np.array_equal(r_cand[eq], res_eq_cur)
                            )
                        ):
                            cand_cost = cost(r_cand)
                            if cand_cost < before:
                                x, ze, res = candidate
                                cur_cost = cand_cost
                                H = _as_csr_nocopy(jacobian(x))
                                accepted_polish = True
                                step_rel_drop_p = (before - cur_cost) / max(1.0, abs(before))
                                if check.free_relative_drop <= 1.0e-6 and step_rel_drop_p <= 1.0e-6:
                                    polish_stall_streak += 1
                                else:
                                    polish_stall_streak = 0
                                break
            if not accepted_polish:
                i = int(np.argmax(drops))
                dx.fill(0)
                dx[columns[i]] = step[i]
                best_1d_cand = None
                best_1d_cost = before
                # 细粒度单坐标回溯至 5e-4，兼容大残差二阶非线性曲率远大于 GN 对角近似时的微小精确步
                for factor in (1.0, 0.5, 0.25, 0.125, 0.03125, 0.0078125, 0.001953125, 5.0e-4):
                    candidate = trial(factor * dx)
                    if candidate is not None:
                        r_cand = candidate[2]
                        if (
                            eq_n == 0
                            or (
                                r_cand[eq_first] == eq_v0
                                and r_cand[eq_last] == eq_v1
                                and np.array_equal(r_cand[eq], res_eq_cur)
                            )
                        ):
                            cand_cost = cost(r_cand)
                            if cand_cost < best_1d_cost:
                                best_1d_cost = cand_cost
                                best_1d_cand = candidate
                                if factor >= 0.125:
                                    break
                if best_1d_cand is not None:
                    x, ze, res = best_1d_cand
                    cur_cost = best_1d_cost
                    H = _as_csr_nocopy(jacobian(x))
                    accepted_polish = True
                    step_rel_drop_p = (before - cur_cost) / max(1.0, abs(before))
                    if check.free_relative_drop <= 1.0e-6 and step_rel_drop_p <= 1.0e-6:
                        polish_stall_streak += 1
                    else:
                        polish_stall_streak = 0
                elif check.free_relative_drop > 1.0e-6 and abs(float(step[i])) > 0.0:
                    # 强非线性二阶曲率检验：即使缩至 5e-4 步仍无下降，用真实割线二阶导修正该坐标真实可降幅
                    probe_f = 1.0e-3
                    cand_p = trial(probe_f * dx)
                    if cand_p is not None:
                        delta_i = float(probe_f * step[i])
                        dc_i = cost(cand_p[2]) - before
                        g_i = float(grad[i])
                        # J(x + d) - J(x) = -g_i * d + 0.5 * H_ii_true * d^2  =>  H_ii_true = 2*(dc + g_i*d)/d^2
                        h_true = 2.0 * (dc_i + g_i * delta_i) / max(delta_i * delta_i, 1.0e-30)
                        if np.isfinite(h_true) and h_true > max(float(diag[i]), 1.0e-12):
                            true_drop_i = (0.5 * g_i * g_i / h_true) / max(1.0, before)
                            if true_drop_i < check.free_relative_drop:
                                # 用真实曲率重算当前最大可降幅，仅替换受非线性高曲率主导的坐标估计
                                other_drops = drops.copy()
                                other_drops[i] = 0.0
                                check.free_relative_drop = max(
                                    float(true_drop_i),
                                    float(np.max(other_drops, initial=0.0) / max(1.0, before)),
                                )
            if not accepted_polish:
                break
    finally:
        if polish_solver is not None and hasattr(polish_solver, "_reset_pardiso"):
            try:
                polish_solver._reset_pardiso()
            except Exception:
                pass
    return x, ze, res, eq_error(res)


def run_equilibrated_alm_manifold_projection(
    x0: np.ndarray,
    z_est0: np.ndarray,
    residual0: np.ndarray,
    base_weights: np.ndarray,
    eq_rows: np.ndarray,
    *,
    evaluate_fn,
    jacobian_fn,
    eq_scales: Optional[np.ndarray] = None,
    state_scales: Optional[np.ndarray] = None,
    clip_bounds_fn=None,
    valid_state_fn=None,
    tol_eq: float = 5.0e-6,
    gamma: float = 5.0e3,
    max_outer: int = 4,
    max_inner: int = 3,
    trust_radius_pu: float = 0.35,
    electric_check: Optional[ElectricProjectionCheck] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool, float]:
    """独立于主循环的逐行刚度均衡增广拉格朗日守恒流形投影算子（含级联积极集消元与 Fletcher-Leyffer 滤子准则）。

    返回 ``(x_proj, z_est_proj, residual_proj, did_update, final_scaled_eq_err)``。
    """
    x_best = np.asarray(x0, dtype=np.float64).copy()
    ze_best = np.asarray(z_est0, dtype=np.float64).copy()
    res_best = np.asarray(residual0, dtype=np.float64).copy()
    eq_idx = np.asarray(eq_rows, dtype=np.intp).ravel()
    n_state = int(x_best.size)
    n_meas = int(res_best.size)
    if eq_idx.size == 0 or n_state == 0 or n_meas == 0:
        return x_best, ze_best, res_best, False, 0.0

    if eq_scales is not None and np.asarray(eq_scales).size == eq_idx.size:
        s_eq = np.maximum(np.abs(np.asarray(eq_scales, dtype=np.float64).ravel()), 1.0e-12)
    else:
        s_eq = np.ones(eq_idx.size, dtype=np.float64)

    best_err = float(np.max(np.abs(res_best[eq_idx]) / s_eq))
    if electric_check is not None:
        electric_check.eq_error = best_err
        electric_check.eq_tolerance = float(tol_eq)
    if not np.isfinite(best_err) or best_err <= float(tol_eq):
        return x_best, ze_best, res_best, False, best_err

    if state_scales is not None and np.asarray(state_scales).size == n_state:
        _sx_raw = np.asarray(state_scales, dtype=np.float64).ravel()
        s_x = np.where(np.isfinite(_sx_raw), np.maximum(np.abs(_sx_raw), 1.0e-9), 1.0)
        use_state_scale = True
    else:
        s_x = np.ones(n_state, dtype=np.float64)
        use_state_scale = False

    w_base_raw = np.asarray(base_weights, dtype=np.float64)
    w_base = np.where(np.isfinite(w_base_raw) & (w_base_raw > 0.0), w_base_raw, 0.0)
    non_eq_mask = np.ones(n_meas, dtype=bool)
    non_eq_mask[eq_idx] = False
    # 残余离群实测按权重量级分桶正交免疫软化（Bucketed Outlier-Decoupled Manifold Projection）：
    # 按 floor(log10(w_i)) 分桶独立估计 50% 崩溃点背景噪声尺度，防止多能跨量纲高权残差淹没低权支路残余粗差，
    # 对超阈离群实测行按 Huber 割线软化其投影刚度，切断未删完残余粗差对零注入守恒流形的法向拉扯。
    w_proj_base = w_base.copy()
    any_outlier_softened = False
    real_cand_m = non_eq_mask & np.isfinite(w_base) & (w_base > 0.0) & (w_base <= 1.0e7) & np.isfinite(res_best)
    if int(np.count_nonzero(real_cand_m)) >= 12:
        high_w_m = real_cand_m & (w_base > 0.5)
        stat_m = high_w_m if int(np.count_nonzero(high_w_m)) >= max(12, int(0.25 * np.count_nonzero(real_cand_m))) else real_cand_m
        cand_idx = np.flatnonzero(real_cand_m)
        u_init = np.sqrt(w_base[cand_idx]) * np.abs(res_best[cand_idx])
        bg_u_global = max(1.0, robust_half_normal_scale(np.sqrt(w_base[stat_m]) * np.abs(res_best[stat_m])))
        huber_c_vec = np.full(cand_idx.size, 4.0 * bg_u_global, dtype=np.float64)
        w_log_b = np.floor(np.log10(np.maximum(w_base[cand_idx], 1.0e-12))).astype(np.int64)
        uniq_wb = np.unique(w_log_b)
        if uniq_wb.size >= 2:
            for wb_v in uniq_wb.tolist():
                bm_c = w_log_b == int(wb_v)
                if int(np.count_nonzero(bm_c)) >= 10 and int(wb_v) >= 0:
                    bg_b = max(1.0, robust_half_normal_scale(u_init[bm_c]))
                    huber_c_vec[bm_c] = 3.8 * bg_b
        out_local = u_init > huber_c_vec
        if np.any(out_local):
            out_rows = cand_idx[out_local]
            u_out = u_init[out_local]
            c_out = np.maximum(huber_c_vec[out_local], 1.0e-12)
            ratio_sq_alm = (u_out / c_out) ** 2
            w_proj_base[out_rows] = w_base[out_rows] * np.maximum(1.0 / (1.0 + ratio_sq_alm), 1.0e-7)
            any_outlier_softened = True
    # 混合列式卡墙奇异高权软约束（如盒边界锁死的 PIPE_LAW, w=1e8, |r|>>0）寄生力脱钩：
    # 健康满足的软约束维持原高权；仅当 |r_i| > 0.1 且加权残差显著离群时，按 Cauchy 割线软化其投影刚度，
    # 防止单条不可达管道定律产生的 10^12 级寄生梯度劫持整个零注入流形投影。
    stiff_non_eq = non_eq_mask & np.isfinite(w_base) & (w_base > 1.0e7) & np.isfinite(res_best)
    if np.any(stiff_non_eq):
        stiff_idx = np.flatnonzero(stiff_non_eq)
        stiff_abs = np.abs(res_best[stiff_idx])
        u_stiff = np.sqrt(w_base[stiff_idx]) * stiff_abs
        bg_stiff = max(100.0, float(robust_half_normal_scale(u_stiff))) if stiff_idx.size >= 6 else 100.0
        c_stiff = max(1.0e3, 10.0 * bg_stiff)
        bad_stiff = (stiff_abs > 1.0e-1) & (u_stiff > c_stiff)
        if np.any(bad_stiff):
            bad_stiff_rows = stiff_idx[bad_stiff]
            ratio_sq_stiff = (u_stiff[bad_stiff] / c_stiff) ** 2
            w_proj_base[bad_stiff_rows] = w_base[bad_stiff_rows] * np.maximum(1.0 / (1.0 + ratio_sq_stiff), 1.0e-8)
            any_outlier_softened = True

    w_alm = np.where(np.isfinite(w_proj_base) & (w_proj_base > 0.0), w_proj_base, 0.0)
    sqrt_w_alm = np.sqrt(w_alm)
    use_aat = (
        CHOLMOD_ANALYZE_AAT is not None
        or CHOLMOD_CHOLESKY_AAT is not None
        or is_mkl_pardiso_available()
    ) and n_state >= 256
    aat_solver = (
        CholmodAAtNormalEquationSolver(
            assume_fixed_pattern=False,
            ordering_method="amd",
            two_level_factorization=True,
        )
        if use_aat
        else None
    )
    ne_solver = NormalEquationSolver(assume_fixed_pattern=False)
    _alm_a_ver = 0
    orthogonal_inactive_mask: Optional[np.ndarray] = None
    eq_direct_col_mask: Optional[np.ndarray] = None

    def _build_active_alm_subspace(H_ref) -> None:
        """提取与等式约束集连通的有效支撑状态子空间 S，严格冻结正交无关分量 S^c（如解耦热力温度/比焓列）。"""
        nonlocal orthogonal_inactive_mask, eq_direct_col_mask
        if H_ref is None or not is_sparse_matrix(H_ref):
            return
        H_csr_r = H_ref if getattr(H_ref, "format", None) == "csr" else H_ref.tocsr()
        if int(H_csr_r.shape[0]) != n_meas or int(H_csr_r.shape[1]) != n_state:
            return
        act_rows_m = (np.isfinite(w_proj_base) & (w_proj_base > 0.0)) | (~non_eq_mask)
        if NATIVE_BFS_ACTIVE_ALM_SUBSPACE is not None and IS_NATIVE_KERNELS_AVAILABLE():
            bfs_res = NATIVE_BFS_ACTIVE_ALM_SUBSPACE(H_csr_r, eq_idx, act_rows_m, n_state)
            if bfs_res is not None:
                direct_cols, visited_cols = bfs_res
                eq_direct_col_mask = direct_cols
                if not np.any(direct_cols):
                    orthogonal_inactive_mask = np.ones(n_state, dtype=bool)
                    return
                inact = ~visited_cols
                orthogonal_inactive_mask = inact if np.any(inact) else None
                return
        # 仅保留非零元素构造精确数值耦合图（_jac_term_p 已将交叉微流导数置 0.0）
        H_nz = H_csr_r.copy()
        H_nz.eliminate_zeros()
        eq_sub = H_nz[eq_idx]
        direct_cols = np.zeros(n_state, dtype=bool)
        if eq_sub.nnz > 0:
            direct_cols[eq_sub.indices] = True
        eq_direct_col_mask = direct_cols
        if not np.any(direct_cols):
            orthogonal_inactive_mask = np.ones(n_state, dtype=bool)
            return
        # 在有效非零权重行与全部目标等式行上执行稀疏二分图连通分量搜索，找出所有与 direct_cols 耦合的状态自由度
        H_act = H_nz[act_rows_m]
        H_act_csc = H_act.tocsc()
        visited_cols = direct_cols.copy()
        frontier = np.flatnonzero(direct_cols)
        visited_rows = np.zeros(int(H_act.shape[0]), dtype=bool)
        while frontier.size > 0:
            r_chunks = [
                H_act_csc.indices[int(H_act_csc.indptr[c]) : int(H_act_csc.indptr[c + 1])]
                for c in frontier.tolist()
                if H_act_csc.indptr[c + 1] > H_act_csc.indptr[c]
            ]
            if not r_chunks:
                break
            r_new = np.unique(np.concatenate(r_chunks))
            r_new = r_new[~visited_rows[r_new]]
            if r_new.size == 0:
                break
            visited_rows[r_new] = True
            c_chunks = [
                H_act.indices[int(H_act.indptr[r]) : int(H_act.indptr[r + 1])]
                for r in r_new.tolist()
                if H_act.indptr[r + 1] > H_act.indptr[r]
            ]
            if not c_chunks:
                break
            c_new = np.unique(np.concatenate(c_chunks))
            c_new = c_new[~visited_cols[c_new]]
            if c_new.size == 0:
                break
            visited_cols[c_new] = True
            frontier = c_new
        inact = ~visited_cols
        orthogonal_inactive_mask = inact if np.any(inact) else None

    sub_aat_solver = (
        CholmodAAtNormalEquationSolver(
            assume_fixed_pattern=False,
            ordering_method="amd",
            two_level_factorization=True,
        )
        if use_aat
        else None
    )
    # 同一次投影内各求解路径上次采纳的阻尼档位（相邻外迭代最终档位高度一致，免除逐档重复数值分解）
    beta_ladder_memory: Dict[str, int] = {}

    def _solve_pu_linear(
        H_pu_csr: SP_CSR_MATRIX,
        res_shifted: np.ndarray,
        pinned_mask: Optional[np.ndarray] = None,
        *,
        csc_cache: Optional[List[Optional[SP_CSC_MATRIX]]] = None,
    ) -> Optional[np.ndarray]:
        """在有效支撑子空间与 Jacobi 列对角均衡空间求解椭球信赖域受控牛顿步（CSR 零转置直通）。"""
        nonlocal _alm_a_ver
        eff_pin = orthogonal_inactive_mask.copy() if orthogonal_inactive_mask is not None else None
        if pinned_mask is not None and np.any(pinned_mask):
            eff_pin = (eff_pin | pinned_mask) if eff_pin is not None else pinned_mask.copy()
        # 大规模网络存在大量正交无关/盒固定自由度时（如热网 60,000 个温度列），直接切取有效支撑自由子空间降维求解
        if eff_pin is not None and n_state >= 256:
            n_pin_c = int(np.count_nonzero(eff_pin))
            if n_pin_c >= n_state:
                return None
            if sub_aat_solver is not None and n_pin_c * 5 >= n_state and (n_state - n_pin_c) >= 64:
                free_cols = np.flatnonzero(~eff_pin)
                n_free = int(free_cols.size)
                if csc_cache is not None and csc_cache[0] is not None:
                    H_pu_csc = csc_cache[0]
                else:
                    H_pu_csc = H_pu_csr.tocsc()
                    if csc_cache is not None:
                        csc_cache[0] = H_pu_csc
                H_sub = H_pu_csc[:, free_cols].tocsc()
                safe_res_sub = np.where(w_alm > 0.0, res_shifted, 0.0)
                H_sub_sw = _row_weighted_sparse_matrix(H_sub, sqrt_w_alm)
                rhs_sub = np.asarray(H_sub_sw.T @ (sqrt_w_alm * safe_res_sub), dtype=np.float64).ravel()
                diag_sub = sparse_col_sq_sum(H_sub, w_alm)
                d_fl_sub = 1.0e-12
                eq_dir_sub = eq_direct_col_mask[free_cols] if eq_direct_col_mask is not None else None
                if eq_dir_sub is not None and np.any(eq_dir_sub):
                    ed_v = diag_sub[eq_dir_sub & (diag_sub > 1.0e-12)]
                    if ed_v.size > 0:
                        d_fl_sub = max(d_fl_sub, 1.0e-10 * float(np.median(ed_v)))
                z_sub = (~np.isfinite(diag_sub)) | (diag_sub <= 1.0e-12)
                if eq_dir_sub is not None:
                    z_sub |= (~eq_dir_sub) & (diag_sub <= d_fl_sub)
                if np.any(z_sub):
                    rhs_sub[z_sub] = 0.0
                c_sc_sub = np.where(z_sub, 0.0, 1.0 / np.sqrt(np.maximum(diag_sub, 1.0e-12)))
                rhs_j_sub = rhs_sub * c_sc_sub
                tr_sub = max(float(trust_radius_pu), 1.0e-2)
                b_lad_sub = (1.0e-8, 1.0e-5, 1.0e-3, 1.0e-2, 1.0e-1, 1.0)
                best_sub: Optional[np.ndarray] = None
                best_n_sub = np.inf
                if sub_aat_solver is not None and n_free >= 64:
                    A_s_csr = H_sub.T.tocsr(copy=True)
                    if A_s_csr.nnz > 0:
                        _r_ids_s = np.repeat(np.arange(n_free, dtype=np.intp), np.diff(A_s_csr.indptr))
                        _sw_s = sqrt_w_alm[A_s_csr.indices]
                        # 先清零冻结非有限列与零权行底层数据，防止 Inf/NaN * 0.0 = NaN 击穿 sub_aat_solver
                        A_s_csr.data = np.where(z_sub[_r_ids_s] | (_sw_s <= 0.0), 0.0, A_s_csr.data)
                        A_s_csr.data *= _sw_s
                        A_s_csr.data *= c_sc_sub[_r_ids_s]
                    A_s_csc = A_s_csr.tocsc()
                    zc_s = np.flatnonzero(z_sub)
                    if zc_s.size > 0:
                        kz_s = int(zc_s.size)
                        Ez_s = build_canonical_csc_fast(
                            np.ones(kz_s, dtype=np.float64),
                            zc_s.astype(np.int32),
                            np.arange(kz_s + 1, dtype=np.int32),
                            (n_free, kz_s),
                        )
                        A_s_csc = fast_csc_hstack_pair(A_s_csc, Ez_s)
                    _alm_a_ver = _next_aat_assembly_version()
                    try:
                        A_s_csc._aat_assembly_version = _alm_a_ver
                    except Exception:
                        pass
                    def _trial_sub(beta_s: float) -> Optional[np.ndarray]:
                        dh_s, _ = sub_aat_solver.solve(
                            A_s_csc,
                            rhs_j_sub,
                            return_factor_diag=False,
                            damping=beta_s,
                            allow_slow_fallback=(beta_s >= 1.0e-2 or n_free < 500),
                            auto_scale=False,
                        )
                        if dh_s is None or dh_s.size != n_free or not np.all(np.isfinite(dh_s)):
                            return None
                        du_s = dh_s * c_sc_sub
                        if np.any(z_sub):
                            du_s[z_sub] = 0.0
                        return du_s

                    ok_sub, best_sub, best_n_sub = _alm_beta_ladder_search(
                        b_lad_sub, _trial_sub, tr_sub, beta_ladder_memory, "sub"
                    )
                    if ok_sub is not None:
                        out_full = np.zeros(n_state, dtype=np.float64)
                        out_full[free_cols] = ok_sub
                        return out_full
                if best_sub is not None:
                    sc_s = min(1.0, tr_sub / max(best_n_sub, 1.0e-12))
                    over_sub_cnt = int(np.count_nonzero(np.abs(best_sub) > tr_sub))
                    if sc_s < 0.25 and n_free >= 16 and over_sub_cnt * 10 < n_free:
                        du_s_fin = tr_sub * np.tanh(best_sub / tr_sub)
                        if np.any(z_sub):
                            du_s_fin[z_sub] = 0.0
                        if float(np.dot(rhs_sub, du_s_fin)) <= 0.0:
                            du_s_fin = best_sub * sc_s
                    else:
                        du_s_fin = best_sub * sc_s
                    out_full = np.zeros(n_state, dtype=np.float64)
                    out_full[free_cols] = du_s_fin
                    return out_full
        H_work = H_pu_csr
        pin_cols = None
        if eff_pin is not None and np.any(eff_pin):
            pin_cols = np.flatnonzero(eff_pin)
            if pin_cols.size >= n_state:
                return None
            if H_pu_csr.nnz > 0:
                H_work = build_canonical_csr_fast(
                    np.where(eff_pin[H_pu_csr.indices], 0.0, H_pu_csr.data),
                    H_pu_csr.indices,
                    H_pu_csr.indptr,
                    H_pu_csr.shape,
                    has_sorted_indices=bool(getattr(H_pu_csr, "has_sorted_indices", True)),
                    has_canonical_format=bool(getattr(H_pu_csr, "has_canonical_format", True)),
                )
        safe_res_alm = np.where(w_alm > 0.0, res_shifted, 0.0)
        H_work_sw = _row_weighted_sparse_matrix(H_work, sqrt_w_alm)
        rhs_pu = np.asarray(H_work_sw.T @ (sqrt_w_alm * safe_res_alm), dtype=np.float64).ravel()
        if pin_cols is not None:
            rhs_pu[pin_cols] = 0.0

        if csc_cache is not None and csc_cache[0] is not None:
            H_pu_csc_for_diag = csc_cache[0]
        else:
            H_pu_csc_for_diag = H_pu_csr.tocsc()
            if csc_cache is not None:
                csc_cache[0] = H_pu_csc_for_diag
        diag_pu = sparse_col_sq_sum(H_pu_csc_for_diag, w_alm)
        if pin_cols is not None:
            diag_pu[pin_cols] = 0.0
        diag_floor = 1.0e-12
        if eq_direct_col_mask is not None and np.any(eq_direct_col_mask):
            eq_d_vals = diag_pu[eq_direct_col_mask & (diag_pu > 1.0e-12)]
            if eq_d_vals.size > 0:
                diag_floor = max(diag_floor, 1.0e-10 * float(np.median(eq_d_vals)))
        zero_col = (~np.isfinite(diag_pu)) | (diag_pu <= 1.0e-12)
        # 非直接等式列若刚度相对主干等式列退化超过 10^10 倍（如盲区零压差孤点），予以冻结防 col_scale 奇异放大
        if eq_direct_col_mask is not None:
            zero_col |= (~eq_direct_col_mask) & (diag_pu <= diag_floor)
        if pin_cols is not None:
            zero_col[pin_cols] = True
        if np.any(zero_col):
            rhs_pu[zero_col] = 0.0
        col_scale = np.where(zero_col, 0.0, 1.0 / np.sqrt(np.maximum(diag_pu, 1.0e-12)))
        rhs_jac = rhs_pu * col_scale
        tr_rad = max(float(trust_radius_pu), 1.0e-2)
        beta_ladder = (1.0e-8, 1.0e-5, 1.0e-3, 1.0e-2, 1.0e-1, 1.0)
        best_du: Optional[np.ndarray] = None
        best_norm = np.inf

        def _bound_alm_step(raw_du: np.ndarray, b_inf: float) -> np.ndarray:
            scale_tr = min(1.0, tr_rad / max(b_inf, 1.0e-12))
            if scale_tr < 0.25 and n_state >= 16:
                # 若少量弱观自由度超界将等式直接支撑列的最大有效步长压死到 < 1e-3，改用 C^inf 保号双曲正切软限幅保留健康区收敛步
                eq_step_after = (
                    float(np.max(np.abs(raw_du[eq_direct_col_mask]))) * scale_tr
                    if (eq_direct_col_mask is not None and np.any(eq_direct_col_mask))
                    else b_inf * scale_tr
                )
                over_cnt = int(np.count_nonzero(np.abs(raw_du) > tr_rad))
                if over_cnt * 10 < n_state or eq_step_after < 1.0e-3:
                    clipped = tr_rad * np.tanh(raw_du / tr_rad)
                    if zero_col is not None and np.any(zero_col):
                        clipped[zero_col] = 0.0
                    if float(np.dot(rhs_pu, clipped)) > 0.0:
                        return clipped
            return raw_du * scale_tr

        if aat_solver is not None:
            # 零转置恒等式：规范 CSR (n_meas, n_state) 的转置天然为规范 CSC (n_state, n_meas)，
            # 直接在 H_work.data 上按完全相同的 IEEE-754 乘法顺序施加权重与列均衡，彻底省去两次全网转置
            if H_work.nnz > 0:
                _sw_a = np.repeat(sqrt_w_alm, np.diff(H_work.indptr))
                _c_ids_a = H_work.indices
                # 先清零冻结非有限列与零权行底层数据，防止 Inf/NaN * 0.0 = NaN 击穿 aat_solver
                a_data = np.where(zero_col[_c_ids_a] | (_sw_a <= 0.0), 0.0, H_work.data)
                a_data *= _sw_a
                a_data *= col_scale[_c_ids_a]
            else:
                a_data = np.empty(0, dtype=np.float64)
            A_csc = build_canonical_csc_fast(
                a_data,
                H_work.indices,
                H_work.indptr,
                (n_state, n_meas),
                has_sorted_indices=bool(getattr(H_work, "has_sorted_indices", True)),
                has_canonical_format=bool(getattr(H_work, "has_canonical_format", True)),
            )
            z_cols = np.flatnonzero(zero_col)
            if z_cols.size > 0:
                k_z = int(z_cols.size)
                E_z = build_canonical_csc_fast(
                    np.ones(k_z, dtype=np.float64),
                    z_cols.astype(np.int32),
                    np.arange(k_z + 1, dtype=np.int32),
                    (n_state, k_z),
                )
                A_csc = fast_csc_hstack_pair(A_csc, E_z)
            _alm_a_ver = _next_aat_assembly_version()
            try:
                A_csc._aat_assembly_version = _alm_a_ver
            except Exception:
                pass
            def _trial_aat(beta: float) -> Optional[np.ndarray]:
                dh, _ = aat_solver.solve(
                    A_csc,
                    rhs_jac,
                    return_factor_diag=False,
                    damping=beta,
                    allow_slow_fallback=(beta >= 1.0e-2 or n_state < 500),
                    auto_scale=False,
                )
                if dh is None or dh.size != n_state or not np.all(np.isfinite(dh)):
                    return None
                du = dh * col_scale
                if np.any(zero_col):
                    du[zero_col] = 0.0
                return du

            ok_aat, best_du, best_norm = _alm_beta_ladder_search(
                beta_ladder, _trial_aat, tr_rad, beta_ladder_memory, "aat"
            )
            if ok_aat is not None:
                return ok_aat
            if best_du is not None:
                return _bound_alm_step(best_du, best_norm)

        z_cols = np.flatnonzero(zero_col)
        H_work_ne = H_work
        if z_cols.size > 0 and H_work_ne.nnz > 0:
            H_work_ne = build_canonical_csr_fast(
                np.where(zero_col[H_work_ne.indices], 0.0, H_work_ne.data),
                H_work_ne.indices,
                H_work_ne.indptr,
                H_work_ne.shape,
                has_sorted_indices=bool(getattr(H_work_ne, "has_sorted_indices", True)),
                has_canonical_format=bool(getattr(H_work_ne, "has_canonical_format", True)),
            )
        D_col = SP_CSC_MATRIX((col_scale, (np.arange(n_state), np.arange(n_state))), shape=(n_state, n_state))
        H_jac = H_work_ne @ D_col
        G_jac, _ = build_normal_equations(H_jac, res_shifted, w_alm)
        if z_cols.size > 0:
            if SP_ISSPARSE(G_jac):
                G_coo = G_jac.tocoo()
                keep = (~zero_col[G_coo.row]) & (~zero_col[G_coo.col])
                G_jac = SP_CSC_MATRIX(
                    (
                        np.concatenate([G_coo.data[keep], np.ones(z_cols.size, dtype=np.float64)]),
                        (np.concatenate([G_coo.row[keep], z_cols]), np.concatenate([G_coo.col[keep], z_cols])),
                    ),
                    shape=(n_state, n_state),
                )
            else:
                G_jac = np.array(G_jac, dtype=np.float64, copy=True)
                G_jac[z_cols, :] = 0.0
                G_jac[:, z_cols] = 0.0
                G_jac[z_cols, z_cols] = 1.0
        def _trial_ne(beta: float) -> Optional[np.ndarray]:
            dh, _ = ne_solver.solve(G_jac, rhs_jac, return_factor_diag=False, damping=beta)
            if dh is None or dh.size != n_state or not np.all(np.isfinite(dh)):
                return None
            du = dh * col_scale
            if np.any(zero_col):
                du[zero_col] = 0.0
            return du

        ok_ne, best_du, best_norm = _alm_beta_ladder_search(
            beta_ladder, _trial_ne, tr_rad, beta_ladder_memory, "ne"
        )
        if ok_ne is not None:
            return ok_ne
        if best_du is not None:
            return _bound_alm_step(best_du, best_norm)
        return None

    x_cur = x_best.copy()
    ze_cur = ze_best.copy()
    res_cur = res_best.copy()
    # 维护物理量纲不变的真实拉格朗日对偶乘子向量：
    # 若已对残余离群实测执行 Huber 刚度软化，旧驻点对偶力包含平衡粗差的污染分量，必须归零重建；
    # 若未发生离群软化，按 min(w_base, w_alm) 限幅继承，防止行平衡罚权低于主求解器罚权时产生百倍反向过冲。
    dual_lambda = np.zeros(eq_idx.size, dtype=np.float64)
    did_update = False
    # 滤子真实量测目标同时跟踪常规物理量测行与已健康闭合的高权本构行 (w_base > 1e7)，
    # 防止为了压榨极微小的等式残差 (如 1e-6 -> 3e-7) 而将原本已闭合的 PIPE_LAW 本构或热平衡撕裂数百倍
    real_obj_mask = non_eq_mask & np.isfinite(w_base) & (w_base > 0.0) & (w_base <= 1.0e7) & np.isfinite(res_best)
    if not bool(np.any(real_obj_mask)):
        real_obj_mask = non_eq_mask & np.isfinite(w_base) & (w_base > 0.0) & np.isfinite(res_best)
    base_real_obj = (
        float(np.dot(w_proj_base[real_obj_mask], res_best[real_obj_mask] * res_best[real_obj_mask]))
        if bool(np.any(real_obj_mask))
        else 0.0
    )
    base_raw_non_eq_obj = (
        float(np.dot(w_base[real_obj_mask], res_best[real_obj_mask] * res_best[real_obj_mask]))
        if bool(np.any(real_obj_mask))
        else 0.0
    )
    base_eq_energy = float(np.dot(w_base[eq_idx], res_best[eq_idx] * res_best[eq_idx])) if eq_idx.size else 0.0
    stiff_law_mask = non_eq_mask & np.isfinite(w_base) & (w_base > 1.0e7) & np.isfinite(res_best)
    base_stiff_obj = (
        float(np.dot(w_base[stiff_law_mask], res_best[stiff_law_mask] * res_best[stiff_law_mask]))
        if bool(np.any(stiff_law_mask))
        else 0.0
    )
    init_eq_err = float(best_err)
    best_rms = float(np.sqrt(np.mean((res_best[eq_idx] / s_eq) ** 2)))
    prev_outer_err = best_err
    prev_outer_rms = best_rms
    no_improve_outer = 0

    try:
        base_max_outer = max(1, int(max_outer))
        eff_max_outer = min(max(base_max_outer * 4, 20), 28)
        # 逐约束自适应罚因子乘子：针对在混合列式中与高权 PIPE_LAW(1e8) 串联导致初始行均衡偏软的未闭合等式行，
        # 按 Nocedal-Wright 增广拉格朗日准则仅对未充分收缩的违背等式行定向加罚，既不破坏已闭合行条件数又能压制软本构反拉；
        # 若停滞等式行罚权已触及 1e14 双精度天花板仍被高权非目标行拉扯，则按有界谱条件数等效缩放原理衰减 non_eq_scale（保底 1e-4）。
        eq_row_boost = np.ones(eq_idx.size, dtype=np.float64)
        non_eq_scale = 1.0
        prev_row_err = np.abs(res_cur[eq_idx]) / s_eq
        prev_outer_res_eq = res_cur[eq_idx].copy()
        last_outer_tr_clipped = False
        prev_alm_pat_sig = None
        prev_alm_full_nz_refs = None
        for outer_k in range(eff_max_outer):
            cur_eq_err = float(np.max(np.abs(res_cur[eq_idx]) / s_eq))
            if not np.isfinite(cur_eq_err) or cur_eq_err <= float(tol_eq):
                break
            H_outer = jacobian_fn(x_cur)
            if H_outer is None:
                break
            # 同时签名总非零数、有效列索引及每行有效非零计数，杜绝跨行非零迁移撞键致正交冻结子空间陈旧
            if hasattr(H_outer, "data") and hasattr(H_outer, "indices") and hasattr(H_outer, "indptr"):
                nz_pos_m = H_outer.data != 0.0
                n_nz_cur = int(np.count_nonzero(nz_pos_m))
                all_nz = n_nz_cur == int(H_outer.data.size)
                if (
                    all_nz
                    and prev_alm_full_nz_refs is not None
                    and prev_alm_pat_sig is not None
                    and H_outer.indptr is prev_alm_full_nz_refs[0]
                    and H_outer.indices is prev_alm_full_nz_refs[1]
                    and not H_outer.indptr.flags.writeable
                    and not H_outer.indices.flags.writeable
                ):
                    cur_alm_pat_sig = prev_alm_pat_sig
                elif all_nz:
                    row_nz_u32 = np.diff(H_outer.indptr).astype(np.int32, copy=False)
                    cur_alm_pat_sig = (
                        n_nz_cur,
                        int(zlib.crc32(H_outer.indices.view(np.uint8))),
                        int(zlib.crc32(row_nz_u32.view(np.uint8))),
                    )
                    prev_alm_full_nz_refs = (H_outer.indptr, H_outer.indices)
                else:
                    row_nz_u32 = np.diff(
                        np.concatenate(([0], np.cumsum(nz_pos_m, dtype=np.int64)))[H_outer.indptr]
                    ).astype(np.int32, copy=False)
                    cur_alm_pat_sig = (
                        n_nz_cur,
                        int(zlib.crc32(H_outer.indices[nz_pos_m].view(np.uint8))),
                        int(zlib.crc32(row_nz_u32.view(np.uint8))),
                    )
                    prev_alm_full_nz_refs = None
            else:
                cur_alm_pat_sig = None
                prev_alm_full_nz_refs = None
            if outer_k == 0 or (cur_alm_pat_sig is not None and cur_alm_pat_sig != prev_alm_pat_sig):
                _build_active_alm_subspace(H_outer)
                prev_alm_pat_sig = cur_alm_pat_sig
            gamma_k = float(gamma) * (5.0 ** min(outer_k, 5))
            w_proj_eff = w_proj_base if non_eq_scale >= 1.0 else (w_proj_base * non_eq_scale)
            w_alm = compute_equilibrated_alm_weights(
                H_outer,
                w_proj_eff,
                eq_idx,
                state_scales=(s_x if use_state_scale else None),
                gamma=gamma_k,
            )
            # 保底增广罚权单调不低于主求解器原有紧零注入权重并叠加逐约束定向增罚，封顶 1e14 防双精度条件数崩溃
            w_alm[eq_idx] = np.minimum(
                1.0e14,
                np.maximum(w_alm[eq_idx], w_base[eq_idx] * (2.0 ** min(outer_k, 8))) * eq_row_boost,
            )
            w_alm = np.where(np.isfinite(w_alm) & (w_alm > 0.0), w_alm, 0.0)
            sqrt_w_alm = np.sqrt(w_alm)
            cur_res_eq = res_cur[eq_idx]
            if outer_k == 0:
                # 大初始违背度（>5.0）时从零乘子起步，避免首轮灌入巨额历史积分引发跨零过冲
                if (not any_outlier_softened) and cur_eq_err <= 5.0:
                    dual_lambda = np.minimum(w_base[eq_idx], w_alm[eq_idx]) * cur_res_eq
                else:
                    dual_lambda = np.zeros(eq_idx.size, dtype=np.float64)
            else:
                # Conn-Gould-Toint 信赖域 ALM 对偶抗饱和（Anti-Windup）：
                # 1) 刚发生跨零符号反转的约束行立即清零历史乘子，消除过冲惯性；
                # 2) 若上轮内迭代持续受信赖域步长截断（仍在边界爬行、未达当前 λ 子问题驻点），
                #    严禁叠加积分乘子，改为衰减释放历史蓄积，防止抵达流形时将状态硬推过零点。
                crossed_zero = (cur_res_eq * prev_outer_res_eq) < 0.0
                if np.any(crossed_zero):
                    dual_lambda[crossed_zero] = 0.0
                if last_outer_tr_clipped:
                    dual_lambda *= 0.5
                else:
                    upd_mask = ~crossed_zero
                    if np.any(upd_mask):
                        dual_lambda[upd_mask] = dual_lambda[upd_mask] + w_alm_prev_eq[upd_mask] * cur_res_eq[upd_mask]
            prev_outer_res_eq = cur_res_eq.copy()
            w_alm_prev_eq = w_alm[eq_idx].copy()
            lam_shift = dual_lambda / np.maximum(w_alm_prev_eq, 1.0)
            last_outer_tr_clipped = False
            any_inner_accepted = False

            for _inner_k in range(int(max_inner)):
                res_s = res_cur.copy()
                res_s[eq_idx] += lam_shift
                H_cur = H_outer if _inner_k == 0 else jacobian_fn(x_cur)
                if H_cur is None:
                    break
                H_csr = (
                    (H_cur if getattr(H_cur, "format", None) == "csr" else H_cur.tocsr())
                    if is_sparse_matrix(H_cur)
                    else SP_CSR_MATRIX(np.asarray(H_cur, dtype=np.float64))
                )
                if not getattr(H_csr, "has_canonical_format", True):
                    H_csr = H_csr.copy()
                    H_csr.sum_duplicates()
                if not getattr(H_csr, "has_sorted_indices", True):
                    H_csr = H_csr.copy()
                    H_csr.sort_indices()
                if use_state_scale and H_csr.nnz > 0:
                    H_pu_csr = build_canonical_csr_fast(
                        H_csr.data * s_x[H_csr.indices],
                        H_csr.indices,
                        H_csr.indptr,
                        H_csr.shape,
                        has_sorted_indices=True,
                        has_canonical_format=True,
                    )
                else:
                    H_pu_csr = H_csr
                H_pu_csc_box: List[Optional[SP_CSC_MATRIX]] = [None]

                du = _solve_pu_linear(H_pu_csr, res_s, None, csc_cache=H_pu_csc_box)
                if du is None:
                    break
                dx = du * s_x if use_state_scale else du
                if float(np.max(np.abs(du))) < 1.0e-15:
                    break

                # 级联活跃盒约束集消元（Cascaded Active-Set Pinning，最多 4 趟）：
                # 仅锁定“当前已贴边且沿 dx 方向继续外推”的分量，避免满步跨度较大时误将仍有合法裕度的变量锁死
                if clip_bounds_fn is not None:
                    pinned_mask = np.zeros(n_state, dtype=bool)
                    for _pin_pass in range(4):
                        # 按分量归一化探针探测贴边盒约束，避免单个大步长分量压缩全向 probe_alpha 致其他贴边分量漏检
                        abs_dx = np.abs(dx)
                        nz_dx = abs_dx > 0.0
                        probe_alpha = np.zeros_like(dx)
                        if np.any(nz_dx):
                            probe_alpha[nz_dx] = np.minimum(1.0, (1.0e-6 * s_x[nz_dx]) / abs_dx[nz_dx])
                        probe_cand = x_cur + probe_alpha * dx
                        clip_probe = clip_bounds_fn(x_cur, probe_cand)
                        tol_clip = 1.0e-12 * s_x
                        new_hits = (~pinned_mask) & nz_dx & (np.abs(clip_probe - probe_cand) > tol_clip)
                        if not np.any(new_hits):
                            break
                        pinned_mask |= new_hits
                        if int(np.count_nonzero(pinned_mask)) >= n_state:
                            break
                        du_pin = _solve_pu_linear(H_pu_csr, res_s, pinned_mask, csc_cache=H_pu_csc_box)
                        if du_pin is None:
                            break
                        dx = du_pin * s_x if use_state_scale else du_pin
                        if float(np.max(np.abs(du_pin))) < 1.0e-15:
                            break

                if float(np.max(np.abs(dx) / s_x)) < 1.0e-15:
                    break
                step_tr_hit = bool(float(np.max(np.abs(dx) / s_x)) >= 0.95 * float(trust_radius_pu))

                alm_act_mask = np.isfinite(w_alm) & (w_alm > 0.0)

                def _alm_obj_delta(cand_rs_vec: np.ndarray) -> float:
                    """在活跃非零权行上求逐元素平方差精确增量，杜绝停用行 0.0 * Inf = NaN 毒化。"""
                    if not np.any(alm_act_mask):
                        return 0.0
                    diff_r = cand_rs_vec[alm_act_mask] - res_s[alm_act_mask]
                    sum_r = cand_rs_vec[alm_act_mask] + res_s[alm_act_mask]
                    return float(np.dot(w_alm[alm_act_mask], diff_r * sum_r))

                eq_norm_ref = float(np.dot(w_alm[eq_idx], res_s[eq_idx] * res_s[eq_idx]))
                delta_tol = max(1.0e-12, 1.0e-11 * max(eq_norm_ref, 1.0))
                cur_eq_inf = float(np.max(np.abs(res_cur[eq_idx]) / s_eq))
                step_a = 1.0
                step_accepted = False
                for _ls in range(14):
                    raw_c = x_cur + step_a * dx
                    cand_x = clip_bounds_fn(x_cur, raw_c) if clip_bounds_fn is not None else raw_c
                    if valid_state_fn is not None and not valid_state_fn(cand_x):
                        step_a *= 0.5
                        continue
                    cand_ze, cand_res = evaluate_fn(cand_x)
                    if not (
                        (np.all(np.isfinite(cand_ze[alm_act_mask])) and np.all(np.isfinite(cand_res[alm_act_mask])))
                        if np.any(alm_act_mask)
                        else (np.all(np.isfinite(cand_ze)) and np.all(np.isfinite(cand_res)))
                    ):
                        step_a *= 0.5
                        continue
                    cand_rs = cand_res.copy()
                    cand_rs[eq_idx] += lam_shift
                    d_obj = _alm_obj_delta(cand_rs)
                    if np.isfinite(d_obj) and d_obj <= delta_tol:
                        cand_eq_inf = float(np.max(np.abs(cand_res[eq_idx]) / s_eq))
                        # 次线性幂律奇点（如 q ~ sign(dp)*|dp|^0.5）跨零点时大步易产生过冲反射，在前三档步长探测半步择优
                        if _ls <= 2 and (d_obj > -0.75 * max(eq_norm_ref, 1.0e-12) or cand_eq_inf >= cur_eq_inf):
                            orig_step_a = step_a
                            for half_f in (0.5, 0.25):
                                cand_a = orig_step_a * half_f
                                raw_h = x_cur + cand_a * dx
                                hx = clip_bounds_fn(x_cur, raw_h) if clip_bounds_fn is not None else raw_h
                                if valid_state_fn is not None and not valid_state_fn(hx):
                                    continue
                                h_ze, h_res = evaluate_fn(hx)
                                if not (
                                    (np.all(np.isfinite(h_ze[alm_act_mask])) and np.all(np.isfinite(h_res[alm_act_mask])))
                                    if np.any(alm_act_mask)
                                    else (np.all(np.isfinite(h_ze)) and np.all(np.isfinite(h_res)))
                                ):
                                    continue
                                h_rs = h_res.copy()
                                h_rs[eq_idx] += lam_shift
                                h_d_obj = _alm_obj_delta(h_rs)
                                h_eq_inf = float(np.max(np.abs(h_res[eq_idx]) / s_eq))
                                if np.isfinite(h_d_obj) and (
                                    h_d_obj < d_obj - max(1.0e-12, 0.05 * abs(d_obj))
                                    or (h_d_obj <= delta_tol and h_eq_inf < cand_eq_inf * 0.85)
                                ):
                                    cand_x, cand_ze, cand_res, d_obj, cand_eq_inf = hx, h_ze, h_res, h_d_obj, h_eq_inf
                                    step_a = cand_a
                                else:
                                    break
                        x_cur = cand_x
                        ze_cur = cand_ze
                        res_cur = cand_res
                        last_outer_tr_clipped = bool(step_tr_hit or step_a < 0.5)
                        step_accepted = True
                        any_inner_accepted = True
                        break
                    step_a *= 0.5
                if not step_accepted:
                    # 仅当本轮外迭代尚未接受任何内步（未到达当前 λ 子问题驻点）时才标记截断，防止已驻点停止误扣对偶乘子
                    if not any_inner_accepted:
                        last_outer_tr_clipped = True
                    break
                if float(np.max(np.abs(res_cur[eq_idx]) / s_eq)) <= float(tol_eq):
                    break

            new_row_err = np.abs(res_cur[eq_idx]) / s_eq
            new_eq_err = float(np.max(new_row_err))
            new_rms_err = float(np.sqrt(np.mean(new_row_err ** 2)))
            # 逐约束定向增罚：凡未达 tol_eq 且相对前轮未收缩至 0.5 倍以内的等式行，下轮定向提升罚权 10x（封顶 1e7）；
            # 若停滞行罚权已贴近 1e14 天花板仍受高权非目标行（如 PIPE_LAW 1e8）法向反拉，则按有界条件数原则缩比 non_eq_scale。
            stalled_eq_rows = np.isfinite(new_row_err) & (new_row_err > float(tol_eq)) & (
                new_row_err > 0.5 * np.maximum(prev_row_err, float(tol_eq))
            )
            boosted_any = bool(np.any(stalled_eq_rows & (eq_row_boost < 1.0e7)))
            if np.any(stalled_eq_rows):
                eq_row_boost[stalled_eq_rows] = np.minimum(eq_row_boost[stalled_eq_rows] * 10.0, 1.0e7)
                if (
                    outer_k >= 2
                    and non_eq_scale > 1.0e-4
                    and bool(np.any((w_alm_prev_eq[stalled_eq_rows] >= 1.0e13) | (eq_row_boost[stalled_eq_rows] >= 1.0e7)))
                ):
                    non_eq_scale = max(1.0e-4, non_eq_scale * 0.1)
                    boosted_any = True
            prev_row_err = new_row_err
            cand_real_obj = float(np.dot(w_proj_base[real_obj_mask], res_cur[real_obj_mask] * res_cur[real_obj_mask]))
            cand_raw_non_eq_obj = float(np.dot(w_base[real_obj_mask], res_cur[real_obj_mask] * res_cur[real_obj_mask]))
            # Fletcher-Leyffer 双范数滤子准则：无穷范数严格下降，或卡墙点不恶化且均方根违背度实质下降；
            # RMS 分支强制受初始 init_eq_err * 1.05 硬上界约束，防止多轮 4% 累乘滚雪球反超初值。
            eq_improved = (new_eq_err < best_err * (1.0 - 1.0e-6)) or (
                new_eq_err <= min(best_err, init_eq_err) * 1.05 + 1.0e-9 and new_rms_err < best_rms * 0.88
            )
            # 物理守恒闭合与非等式物理目标有界性联合滤子：
            # 1) 初始等式违背已极小 (<= 5e-5)：严格保护常规量测与热力/比焓平衡（<= 3x + 50/100），杜绝以撕裂热平衡换取微幅压降；
            # 2) 中等温和等式违背 (5e-5 < init_eq_err <= 1e-2)：有界放宽至 15x + 500/1000（同检未软化原权重目标），严禁千倍核爆；
            # 3) 宏观等式违背 (> 1e-2)：保留充足投影裕度但按初始等式能量有界封顶，废除 +1e12 无界放行漏洞。
            if init_eq_err <= 5.0e-5:
                real_obj_ok = (
                    np.isfinite(cand_real_obj)
                    and np.isfinite(cand_raw_non_eq_obj)
                    and cand_real_obj <= max(base_real_obj * 3.0 + 10.0, base_real_obj + 50.0)
                    and cand_raw_non_eq_obj <= max(base_raw_non_eq_obj * 3.0 + 20.0, base_raw_non_eq_obj + 100.0)
                )
            elif init_eq_err <= 1.0e-2:
                real_obj_ok = (
                    np.isfinite(cand_real_obj)
                    and np.isfinite(cand_raw_non_eq_obj)
                    and cand_real_obj <= max(base_real_obj * 15.0 + 100.0, base_real_obj + 500.0)
                    and cand_raw_non_eq_obj <= max(base_raw_non_eq_obj * 15.0 + 200.0, base_raw_non_eq_obj + 1000.0)
                )
            else:
                real_obj_mult = 200.0 if (np.isfinite(new_eq_err) and new_eq_err < best_err * 0.5) else 25.0
                eq_budget = max(1.0e5, 100.0 * base_eq_energy) if np.isfinite(base_eq_energy) else 1.0e5
                real_obj_ok = (
                    np.isfinite(cand_real_obj)
                    and np.isfinite(cand_raw_non_eq_obj)
                    and cand_real_obj <= max(base_real_obj * real_obj_mult + 1.0e4, base_real_obj + eq_budget)
                    and cand_raw_non_eq_obj <= max(base_raw_non_eq_obj * real_obj_mult + 1.0e4, base_raw_non_eq_obj + eq_budget)
                )
            if real_obj_ok and bool(np.any(stiff_law_mask)) and np.isfinite(base_stiff_obj) and base_stiff_obj <= 20.0:
                cand_stiff_obj = float(np.dot(w_base[stiff_law_mask], res_cur[stiff_law_mask] * res_cur[stiff_law_mask]))
                if not np.isfinite(cand_stiff_obj):
                    real_obj_ok = False
                elif init_eq_err <= 1.0e-4 and cand_stiff_obj > max(base_stiff_obj * 10.0 + 20.0, 50.0):
                    real_obj_ok = False
                elif init_eq_err > 1.0e-4:
                    # 高权软约束刚度本身达 1e8~1e10，按 sum(w_stiff) 归一化为无量纲物理均方根残差，
                    # 既防止千倍病态撕裂，又不因名义高权平方误杀宏观等式闭合合法投影步。
                    w_stiff_sum = float(np.sum(w_base[stiff_law_mask]))
                    rms_stiff_r = math.sqrt(max(cand_stiff_obj, 0.0) / max(w_stiff_sum, 1.0))
                    rms_stiff_lim = max(5.0 * init_eq_err, 5.0e-2) if init_eq_err <= 1.0e-2 else max(10.0 * init_eq_err, 5.0)
                    if rms_stiff_r > rms_stiff_lim:
                        real_obj_ok = False
            dual_progressing = (
                outer_k <= 3
                and np.isfinite(new_eq_err)
                and np.isfinite(new_rms_err)
                and (new_eq_err < prev_outer_err * 0.96 or new_rms_err < prev_outer_rms * 0.92)
            )
            # 超过基础 max_outer 后仅当本轮实现实质性单调收缩（>=28%降幅）或刚完成定向增罚跃升才续推，零增加正常算例耗时
            ext_shrinking = (
                np.isfinite(new_eq_err)
                and np.isfinite(new_rms_err)
                and (new_eq_err < prev_outer_err * 0.72 or new_rms_err < prev_outer_rms * 0.72)
            )
            if np.isfinite(new_eq_err) and np.isfinite(new_rms_err):
                prev_outer_err = new_eq_err
                prev_outer_rms = new_rms_err
            if np.isfinite(new_eq_err) and np.isfinite(new_rms_err) and eq_improved and real_obj_ok:
                best_err = float(new_eq_err)
                best_rms = float(new_rms_err)
                x_best = x_cur.copy()
                ze_best = ze_cur.copy()
                res_best = res_cur.copy()
                did_update = True
                no_improve_outer = 0
                if outer_k + 1 >= base_max_outer and (best_err <= float(tol_eq) or (not ext_shrinking and not boosted_any)):
                    break
            elif np.isfinite(new_eq_err) and np.isfinite(new_rms_err) and real_obj_ok and (
                (outer_k + 1 < base_max_outer and (no_improve_outer == 0 or dual_progressing or (boosted_any and no_improve_outer <= 2)))
                or (outer_k + 1 >= base_max_outer and ext_shrinking)
            ):
                # 首轮因行平衡初始罚权切换、对偶乘子从零重建或逐约束定向增罚压制高权软本构时，允许继续推进乘子迭代
                no_improve_outer += 1
            else:
                break
    finally:
        for _s_tmp in (aat_solver, sub_aat_solver, ne_solver):
            if _s_tmp is None:
                continue
            if hasattr(_s_tmp, "_reset_pardiso"):
                try:
                    _s_tmp._reset_pardiso()
                except Exception:
                    pass
            elif getattr(_s_tmp, "_pardiso_factor", None) is not None and hasattr(_s_tmp._pardiso_factor, "close"):
                try:
                    _s_tmp._pardiso_factor.close()
                except Exception:
                    pass

    if electric_check is not None and did_update:
        x_best, ze_best, res_best, best_err = _polish_electric_projection(
            electric_check, x_best, ze_best, res_best, w_base, eq_idx, s_eq,
            evaluate_fn, jacobian_fn, clip_bounds_fn, valid_state_fn,
        )
        electric_check.eq_error = best_err
        electric_check.max_step = float(np.max(np.abs(x_best - x0)))
    return x_best, ze_best, res_best, did_update, best_err


# 默认启用平台早停的估计器域：交叉对照（19 例逐例交替 + 重复）显示 AC 与多能流纯提速且 TP/FP 不变；
# DC / 交直流 / 流体域中早停会改变离群排序路径（检出更多真实坏数据但需更多删除轮次、耗时增加），
# 属辨识行为变化而非纯提速，默认保持原行为，可经 SE_BDR_PLATEAU_STOP=1 全域开启。
_BDR_PLATEAU_DEFAULT_DOMAINS = frozenset({"ac", "multi_energy"})


def _bdr_plateau_stop_enabled(domain: Optional[str] = None) -> bool:
    """BDR 中间轮次残差空间平台早停开关：SE_BDR_PLATEAU_STOP=auto（默认，仅 AC / 多能流）/ 1（全域）/ 0（关闭）。"""
    raw = str(os.environ.get("SE_BDR_PLATEAU_STOP", "auto")).strip().lower()
    if raw in ("0", "off", "false", "no"):
        return False
    if raw in ("1", "on", "true", "yes", "all"):
        return True
    return domain in _BDR_PLATEAU_DEFAULT_DOMAINS


# 残差空间平台早停参数：最少迭代、两步相对目标降幅阈值、候选集规模、离群强度门槛（相对检测阈值倍数）
_BDR_PLATEAU_MIN_ITER = 4
_BDR_PLATEAU_REL_DROP = 1.0e-3
_BDR_PLATEAU_TOPK = 20
_BDR_PLATEAU_OUTLIER_FACTOR = 2.0


def _bdr_residual_plateau_stop(
    iteration: int,
    current_obj: float,
    residual: np.ndarray,
    weights: np.ndarray,
    non_protected_mask: Optional[np.ndarray],
    base_threshold: float,
    state: Dict,
) -> bool:
    """BDR 中间轮次残差空间平台判据（物理-数学依据见下）。

    外层 BDR 中间轮次的唯一用途是给出离群量测排序 sqrt(w_i)|r_i|（及其归一化残差）以决定删除对象。
    当残余粗差主导目标函数时，继续 Gauss-Newton 迭代主要沿 W^{1/2}H 近零空间（零流管段温度、
    仅伪量测覆盖区域的压力/电压水平等弱可观方向）移动状态，残差场与离群排序几乎不变却每步付出完整分解。
    判据：迭代数 >= 4，近两步目标相对降幅 < 1e-3，前 20 离群候选集合与上一迭代完全相同，
    且仍存在显著离群（最大 sqrt(w)|r| >= 2 倍检测阈值，保证外层必继续删除、绝不以未收敛解作终解）。
    同一迭代多次调用（多个调用点）时仅以最后一次记录为准。
    """
    w = weights if (isinstance(weights, np.ndarray) and weights.dtype == np.float64 and weights.ndim == 1) else np.asarray(weights, dtype=np.float64).ravel()
    r_raw = residual if (isinstance(residual, np.ndarray) and residual.dtype == np.float64 and residual.ndim == 1) else np.asarray(residual, dtype=np.float64).ravel()
    if w.size == 0 or w.size != r_raw.size or not np.isfinite(current_obj):
        return False
    npm = None
    if non_protected_mask is not None and np.asarray(non_protected_mask).size == w.size:
        if (
            isinstance(non_protected_mask, np.ndarray)
            and non_protected_mask.dtype == np.bool_
            and non_protected_mask.ndim == 1
        ):
            npm = non_protected_mask
        else:
            npm = np.asarray(non_protected_mask, dtype=bool).ravel()

    # 同一次 estimate() 内 weights / non_protected_mask 几乎不变：
    # 若两者均已冻结为只读且对象身份命中，直接 O(1) 跳过全部大数组 zlib.crc32 扫描
    w_cache = state.get("_w_cache")
    if (
        w_cache is not None
        and w_cache[0] == w.size
        and (not w.flags.writeable and w_cache[3] is w)
        and (
            (npm is None and w_cache[6] is None)
            or (npm is not None and (not npm.flags.writeable) and w_cache[6] is npm)
        )
    ):
        valid_idx, sqrt_w_valid = w_cache[4], w_cache[5]
    else:
        w_c = np.ascontiguousarray(w, dtype=np.float64)
        w_crc = zlib.crc32(w_c)
        npm_crc = zlib.crc32(np.ascontiguousarray(npm)) if npm is not None else -1
        if (
            w_cache is not None
            and w_cache[0] == w_c.size
            and w_cache[1] == w_crc
            and w_cache[2] == npm_crc
            and (w_cache[3] is w_c)
        ):
            valid_idx, sqrt_w_valid = w_cache[4], w_cache[5]
        else:
            valid_w = np.isfinite(w_c) & (w_c > 2.0e-3) & (w_c <= 1.0e9)
            if npm is not None:
                valid_w &= npm
            valid_idx = np.flatnonzero(valid_w).astype(np.int32, copy=False)
            sqrt_w_valid = np.sqrt(np.maximum(w_c[valid_idx], 0.0)) if valid_idx.size else np.empty(0, dtype=np.float64)
            state["_w_cache"] = (w_c.size, w_crc, npm_crc, w_c, valid_idx, sqrt_w_valid, npm)

    if valid_idx.size < 12:
        return False

    nat_topk = (
        NATIVE_WEIGHTED_RESIDUAL_TOPK(valid_idx, sqrt_w_valid, r_raw, _BDR_PLATEAU_TOPK)
        if (NATIVE_WEIGHTED_RESIDUAL_TOPK is not None and IS_NATIVE_KERNELS_AVAILABLE())
        else None
    )
    if nat_topk is not None:
        top_list, max_u, n_fin = nat_topk
        if int(n_fin) < 12:
            return False
        top_set = frozenset(top_list)
    else:
        r_sub = r_raw[valid_idx]
        fin_m = np.isfinite(r_sub)
        n_fin = int(np.count_nonzero(fin_m))
        if n_fin < 12:
            return False
        if n_fin == valid_idx.size:
            vi_use = valid_idx
            u_valid = sqrt_w_valid * np.abs(r_sub)
        else:
            vi_use = valid_idx[fin_m]
            u_valid = sqrt_w_valid[fin_m] * np.abs(r_sub[fin_m])
        k = min(_BDR_PLATEAU_TOPK, max(2, n_fin // 4))
        top_local = np.argpartition(u_valid, -k)[-k:]
        top_rows = vi_use[top_local]
        top_set = frozenset(int(i) for i in top_rows.tolist())
        max_u = float(u_valid[top_local].max()) if top_local.size else 0.0

    hist = state.setdefault("hist", [])  # [(iteration, objective, top_set)]
    if hist and hist[-1][0] == int(iteration):
        hist[-1] = (int(iteration), float(current_obj), top_set)
    else:
        hist.append((int(iteration), float(current_obj), top_set))
        if len(hist) > 3:
            del hist[0]
    if int(iteration) < _BDR_PLATEAU_MIN_ITER or len(hist) < 3:
        return False
    if max_u < _BDR_PLATEAU_OUTLIER_FACTOR * max(float(base_threshold), 3.0):
        return False
    obj_two_back = hist[-3][1]
    rel_drop2 = abs(obj_two_back - float(current_obj)) / max(abs(float(current_obj)), 1.0)
    return bool(rel_drop2 < _BDR_PLATEAU_REL_DROP and hist[-1][2] == hist[-2][2])


def check_inexact_bdr_newton_stop(
    iteration: int,
    rel_max_dx: float,
    rel_rms_dx: float,
    obj_change: float,
    current_obj: float,
    residual: np.ndarray,
    weights: np.ndarray,
    *,
    non_protected_mask: Optional[np.ndarray] = None,
    base_threshold: float = 3.0,
    min_iter: int = 10,
    snr_gate: float = 7.5,
    plateau_state: Optional[Dict] = None,
) -> bool:
    """Eisenstat-Walker 非精确牛顿-BDR 动态强迫项早停判据（覆盖微中大规模全网）。

    在外层 BDR 循环期间，当内层迭代已完成宏观非线性定位（步长进入局部线性化邻域且单步相对目标降幅微弱），
    若当前残差场中仍存在高出 50% 崩溃点背景噪声尺度 >= snr_gate 倍的主导强粗差，则提前终止内层尾部磨步直接进入批删。
    若不存在显著离群粗差，则恒返回 False，保障洁净终轮严格收敛至原容差 tol。

    传入 ``plateau_state``（每次估计调用一个独立 dict）时附加残差空间平台判据（见 ``_bdr_residual_plateau_stop``），
    覆盖状态沿弱可观方向大幅漂移、步长门槛无法触发但离群排序已稳定的情形。
    """
    if plateau_state is not None and _bdr_plateau_stop_enabled(plateau_state.get("domain")):
        try:
            if _bdr_residual_plateau_stop(
                iteration, current_obj, residual, weights, non_protected_mask, base_threshold, plateau_state
            ):
                return True
        except Exception:
            pass
    if int(iteration) < int(min_iter):
        return False
    if not (np.isfinite(rel_max_dx) and np.isfinite(rel_rms_dx) and np.isfinite(current_obj) and np.isfinite(obj_change)):
        return False
    if float(rel_max_dx) > 8.0e-2 or float(rel_rms_dx) > 1.5e-2:
        return False
    rel_drop = abs(float(obj_change)) / max(abs(float(current_obj)), 1.0)
    if rel_drop > 2.0e-3:
        return False

    w = np.asarray(weights, dtype=np.float64).ravel()
    r = np.abs(np.asarray(residual, dtype=np.float64).ravel())
    if w.size == 0 or w.size != r.size:
        return False
    base_valid = np.isfinite(w) & np.isfinite(r) & (w > 2.0e-3) & (w <= 1.0e9)
    if non_protected_mask is not None and np.asarray(non_protected_mask).size == w.size:
        base_valid &= np.asarray(non_protected_mask, dtype=bool).ravel()
    if int(np.count_nonzero(base_valid)) < 8:
        return False

    hw_m = base_valid & (w > 0.5)
    mw_m = base_valid & (w <= 0.5)
    cand_masks = []
    if int(np.count_nonzero(hw_m)) >= 8:
        cand_masks.append(hw_m)
    if int(np.count_nonzero(mw_m)) >= 8:
        cand_masks.append(mw_m)
    if not cand_masks:
        cand_masks.append(base_valid)

    for m_sub in cand_masks:
        n_sub = int(np.count_nonzero(m_sub))
        if n_sub < 150 and rel_drop > (2.0e-3 if int(iteration) >= int(min_iter) + 6 else 1.2e-3):
            continue
        u = np.sqrt(w[m_sub]) * r[m_sub]
        max_u = float(np.max(u))
        min_u_gate = max(9.0, 3.0 * float(base_threshold)) if n_sub >= 150 else max(10.5, 3.5 * float(base_threshold))
        if max_u < min_u_gate:
            continue
        eff_snr = float(snr_gate) if n_sub >= 150 else max(float(snr_gate), 8.5 if n_sub >= 30 else 9.5)
        sigma_bg = max(1.0, robust_half_normal_scale(u))
        if max_u >= max(min_u_gate, eff_snr * sigma_bg):
            return True
    return False


def check_residual_curvature_damping_stall(
    iteration: int,
    rel_max_dx: float,
    tol: float,
    step_damping: float,
    accepted_step: float,
    stall_streak: int,
    window_rel_obj_drop: float,
    residual: np.ndarray,
    weights: np.ndarray,
    *,
    tight_mask: Optional[np.ndarray] = None,
    min_iter: int = 32,
    min_streak: int = 8,
    snr_gate: float = 7.0,
    min_outlier_u: float = 11.0,
    already_convexified_stage: bool = False,
    convexified_min_iter: Optional[int] = None,
) -> bool:
    """终轮纯二次 WLS 受保护残余强粗差二阶负曲率阻尼锁死检测判据。

    在无硬编码迭代上限截断的前提下，识别因边界/割边受保护关键量测携带强粗差导致二阶曲率项
    -sum(w_i * r_i * nabla^2 h_i) 局部不定、迫使信赖域阻尼或线搜索回溯长期激活的一阶线性慢爬状态。
    一旦确认存在极端残余离群应力且纯二次迭代陷入多步阻尼停滞，返回 True 以优雅移交外层无截断
    分桶 Cauchy-Lorentz 割线凸化同伦求解器快速收敛；对洁净良定网络恒返回 False。
    """
    if int(iteration) < (
        max(4, int(convexified_min_iter))
        if (already_convexified_stage and convexified_min_iter is not None)
        else int(min_iter)
    ):
        return False
    if not (np.isfinite(rel_max_dx) and np.isfinite(window_rel_obj_drop)):
        return False
    if float(rel_max_dx) <= float(tol):
        return False
    under_damping_or_backtrack = (
        float(step_damping) > 1.0e-9
        or float(accepted_step) < 0.95
        or int(stall_streak) >= int(min_streak) + 4
    )
    if not under_damping_or_backtrack:
        return False

    if already_convexified_stage:
        # 已处于割线凸化中间同伦阶梯：中间阶梯仅承担进盆地预测职责，若仍受阻尼/回溯压制且窗口降幅放缓则推进下一阶梯
        if convexified_min_iter is not None:
            stage_min = max(4, int(convexified_min_iter))
            stage_min_wide = stage_min + 15
        else:
            stage_min = max(int(min_iter), 32)
            stage_min_wide = max(int(min_iter) + 15, 45)
        if float(accepted_step) < 0.05 and float(window_rel_obj_drop) <= 0.25:
            return True
        if int(iteration) >= stage_min and float(window_rel_obj_drop) <= 0.25:
            return True
        if int(iteration) >= stage_min_wide and float(window_rel_obj_drop) <= 0.45:
            return True
        return bool(int(stall_streak) >= int(min_streak) and float(window_rel_obj_drop) <= 0.15)

    w = np.asarray(weights, dtype=np.float64).ravel()
    r = np.abs(np.asarray(residual, dtype=np.float64).ravel())
    if w.size == 0 or w.size != r.size:
        return False
    real_m = np.isfinite(w) & np.isfinite(r) & (w > 1.0e-3) & (w <= 1.0e9)
    if tight_mask is not None and np.asarray(tight_mask).size == w.size:
        real_m &= ~np.asarray(tight_mask, dtype=bool).ravel()
    if int(np.count_nonzero(real_m)) < 6:
        return False

    u_all = np.sqrt(w[real_m]) * r[real_m]
    max_u_all = float(np.max(u_all))
    if max_u_all < float(min_outlier_u):
        return False
    # 存在 >= 120 sigma 的极端强粗差时，若 10 步滑动窗口累计目标降幅 <= 10%（平均单步 <= 1%）且受阻尼/回溯压制，直接移交割线凸化
    if max_u_all >= 120.0 and float(window_rel_obj_drop) <= 0.10:
        return True
    # 存在 >= 45 sigma 受保护强粗差且迭代 >= 42 步仍受阻尼/回溯压制呈一阶慢爬（10 步降幅 <= 25%），移交割线凸化同伦
    if max_u_all >= 45.0 and int(iteration) >= max(int(min_iter) + 12, 42) and float(window_rel_obj_drop) <= 0.25:
        return True
    if int(stall_streak) < int(min_streak) or float(window_rel_obj_drop) > 4.5e-2:
        return False
    if max_u_all >= 45.0:
        return True

    w_real = w[real_m]
    b_ids = np.floor(np.log10(np.maximum(w_real, 1.0e-12)) / 2.0).astype(np.int64)
    for b_id in np.unique(b_ids):
        u_b = u_all[b_ids == b_id]
        if u_b.size < 6:
            continue
        max_ub = float(np.max(u_b))
        if max_ub < float(min_outlier_u):
            continue
        sig_b = max(1.0, robust_half_normal_scale(u_b))
        if max_ub >= float(snr_gate) * sig_b:
            return True

    sig_all = max(1.0, robust_half_normal_scale(u_all))
    return bool(max_u_all >= float(snr_gate) * sig_all)


def propagate_iqr_cleaned_voltage_prior(
    n_nodes: int,
    edge_i: np.ndarray,
    edge_j: np.ndarray,
    seed_nodes: np.ndarray,
    seed_values: np.ndarray,
    *,
    default_values: Optional[np.ndarray] = None,
    v_min: float = 0.70,
    v_max: float = 1.30,
    min_seeds: int = 2,
) -> np.ndarray:
    """基于 IQR 粗差免疫实测种子与 O(N+E) 向量化拓扑波前 BFS 构造电力网络盲区伪电压先验场。

    仅在同一拓扑连通岛内由有效真实电压量测波前自然延拓至无实测盲母线，绝不跨岛污染独立无测岛。
    在全网偏低（如 0.94 p.u.）或偏高（如 1.06 p.u.）的大面积缺测工况下，可显著消除硬填 1.0 p.u.
    引入的系统性电压偏置。
    """
    n = int(n_nodes)
    if n <= 0:
        return np.empty(0, dtype=np.float64)
    lo_safe = max(float(v_min), 0.50)
    hi_safe = min(float(v_max), 1.50)
    if hi_safe <= lo_safe + 1.0e-6:
        lo_safe, hi_safe = 0.70, 1.30
    if default_values is not None and np.asarray(default_values).size == n:
        out = np.asarray(default_values, dtype=np.float64).copy()
        bad_def = ~np.isfinite(out) | (out < lo_safe) | (out > hi_safe)
        if np.any(bad_def):
            out[bad_def] = 1.0
    else:
        out = np.ones(n, dtype=np.float64)

    s_nodes = np.asarray(seed_nodes, dtype=np.int64).ravel()
    s_vals = np.asarray(seed_values, dtype=np.float64).ravel()
    if s_nodes.size == 0 or s_vals.size != s_nodes.size:
        return np.clip(out, lo_safe, hi_safe)

    valid_s = (
        (s_nodes >= 0)
        & (s_nodes < n)
        & np.isfinite(s_vals)
        & (s_vals >= lo_safe)
        & (s_vals <= hi_safe)
    )
    if int(np.count_nonzero(valid_s)) < max(int(min_seeds), 1):
        return np.clip(out, lo_safe, hi_safe)

    sn = s_nodes[valid_s]
    sv = s_vals[valid_s]
    if sv.size >= 4:
        q25, q50, q75 = np.percentile(sv, (25.0, 50.0, 75.0))
        iqr = max(float(q75 - q25), 0.025 * max(abs(float(q50)), 1.0))
        inlier = (sv >= max(lo_safe, float(q25) - 2.0 * iqr)) & (sv <= min(hi_safe, float(q75) + 2.0 * iqr))
        if int(np.count_nonzero(inlier)) < 2:
            return np.clip(out, lo_safe, hi_safe)
        sn_in = sn[inlier]
        sv_in = sv[inlier]
    elif sv.size >= 2:
        q50 = float(np.median(sv))
        inlier = np.abs(sv - q50) <= 0.12
        if int(np.count_nonzero(inlier)) < 2:
            return np.clip(out, lo_safe, hi_safe)
        sn_in = sn[inlier]
        sv_in = sv[inlier]
    else:
        sn_in = sn
        sv_in = sv

    u_nodes, inv_n = np.unique(sn_in, return_inverse=True)
    cnt_n = np.bincount(inv_n)
    sum_n = np.bincount(inv_n, weights=sv_in)
    known = np.zeros(n, dtype=bool)
    out[u_nodes] = sum_n / np.maximum(cnt_n, 1)
    known[u_nodes] = True
    if bool(np.all(known)):
        return np.clip(out, lo_safe, hi_safe)

    ei = np.asarray(edge_i, dtype=np.int64).ravel()
    ej = np.asarray(edge_j, dtype=np.int64).ravel()
    if ei.size == 0 or ej.size != ei.size:
        return np.clip(out, lo_safe, hi_safe)
    ok_e = (ei >= 0) & (ei < n) & (ej >= 0) & (ej < n) & (ei != ej)
    if not np.any(ok_e):
        return np.clip(out, lo_safe, hi_safe)
    ei_v = ei[ok_e]
    ej_v = ej[ok_e]
    adj_csr = SP_CSR_MATRIX(
        (
            np.ones(2 * ei_v.size, dtype=np.float64),
            (np.concatenate((ei_v, ej_v)), np.concatenate((ej_v, ei_v))),
        ),
        shape=(n, n),
    )
    indptr = adj_csr.indptr
    indices = adj_csr.indices
    frontier = u_nodes
    while frontier.size > 0:
        deg = indptr[frontier + 1] - indptr[frontier]
        tot_e = int(deg.sum())
        if tot_e == 0:
            break
        src_rep = np.repeat(frontier, deg)
        starts = indptr[frontier]
        edge_off = np.arange(tot_e, dtype=np.int64) - np.repeat(np.cumsum(deg) - deg, deg) + np.repeat(starts, deg)
        dst_all = indices[edge_off]
        unk_m = ~known[dst_all]
        if not np.any(unk_m):
            break
        dst_u = dst_all[unk_m]
        val_u = out[src_rep[unk_m]]
        next_f, inv_u = np.unique(dst_u, return_inverse=True)
        cnt_u = np.bincount(inv_u)
        sum_u = np.bincount(inv_u, weights=val_u)
        out[next_f] = sum_u / np.maximum(cnt_u, 1)
        known[next_f] = True
        frontier = next_f

    return np.clip(out, lo_safe, hi_safe)








