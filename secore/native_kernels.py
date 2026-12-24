"""跨平台原生微内核（``secore._native``）薄封装与自动回退加载层。

设计目标：
- 若已编译 ``secore._native``（Windows ``.pyd`` / Linux ``.so``）且环境变量 ``SE_NATIVE_KERNELS``
  不为 ``off``，自动绑定 SciPy 内置 BLAS/LAPACK 函数指针并启用高速 C++17/OpenMP 内核；
- 若部署环境未编译扩展或显式关闭，100% 静默回退至现有纯 Python/NumPy 实现，绝不中断运行。
"""

from __future__ import annotations

import hashlib
import os
import threading
import zlib
from collections import OrderedDict
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

_NATIVE_MOD = None
_NATIVE_READY = False
_NATIVE_INIT_DONE = False
_NATIVE_INIT_LOCK = threading.Lock()
_FN_BOUND_MOD = None
_FN_SCATTER_CHUNK = None
_FN_COMPLEX_VOLTAGE = None
_FN_UPPER_CSR_TO_SYM_CSC_MAP = None
_FN_EVAL_FLUID_CLASSIC_PASSIVE = None
_FN_PACK_FIXED_WIDTH_COLS = None
_FN_EVAL_FLUID_PIPE_LAW = None
_FN_EVAL_FLUID_UPWIND_MIX = None
_FN_EVAL_FLUID_UPWIND_MIX_FULL = None
_FN_JAC_FLUID_UPWIND_MIX = None
_FN_AAT_DIAG_PAIR = None
_FN_SCALE_CSR_DATA_MASKED = None
_FN_ROW_SCALE_CSR_DATA = None
_FN_ASSEMBLE_AAT_UPPER_CSR_CACHED = None
_FN_RETRACT_PIPE_FLOWS_EXACT = None
_FN_ME_DOMAIN_CONSISTENT_DAMP_DIAG = None
_FN_UPPER_CSR_FROM_SYM_CSR = None
_FN_CSR_COL_SQ_SUM = None
_FN_STABLE_BUCKET_PARTITION = None
_FN_SCALE_DATA_BY_INDICES = None
_FN_SPEARMAN_CORR_FAST = None
_FN_QUANTILES_1D_FAST = None
_NATIVE_STATS_LOCK = threading.Lock()
_NATIVE_FALLBACK_COUNTS: Dict[str, int] = {}
_NATIVE_FALLBACK_LAST_ERROR: Dict[str, str] = {}
_NATIVE_STALE_REASON: list = [""]  # 过期二进制被拒绝时的原因（单元素列表便于原地更新）

# 高频环境变量零分配快路径：直查底层 _data dict，避免 Windows 上 os.environ.get 每次 upper()+encode()+KeyError；
# 同时校验 os.environ is _ENV_REF，100% 兼容 pytest monkeypatch.setenv / delenv / setattr(os, "environ", ...)
_ENV_REF = os.environ
_ENV_DATA = getattr(_ENV_REF, "_data", None)
_ENV_NATIVE_KEY = (
    _ENV_REF.encodekey("SE_NATIVE_KERNELS")
    if (_ENV_DATA is not None and hasattr(_ENV_REF, "encodekey"))
    else None
)


def _record_native_fallback(kernel_name: str, exc: Optional[object] = None) -> None:
    """记录原生微内核回退至纯 Python 路径的次数与最近异常信息，避免问题被完全静默掩盖。"""
    with _NATIVE_STATS_LOCK:
        _NATIVE_FALLBACK_COUNTS[kernel_name] = int(_NATIVE_FALLBACK_COUNTS.get(kernel_name, 0)) + 1
        if exc is not None:
            if isinstance(exc, BaseException):
                _NATIVE_FALLBACK_LAST_ERROR[kernel_name] = f"{type(exc).__name__}: {exc}"
            else:
                _NATIVE_FALLBACK_LAST_ERROR[kernel_name] = str(exc)


def get_native_fallback_stats() -> Dict[str, Dict[str, object]]:
    """返回各原生微内核的回退计数与最近一次错误摘要，供诊断和回归断言使用。"""
    with _NATIVE_STATS_LOCK:
        return {
            name: {
                "count": int(cnt),
                "last_error": _NATIVE_FALLBACK_LAST_ERROR.get(name, ""),
            }
            for name, cnt in _NATIVE_FALLBACK_COUNTS.items()
        }


def get_native_kernels_preference() -> str:
    """读取环境变量 ``SE_NATIVE_KERNELS``，支持 ``auto`` / ``on`` / ``off``。"""
    if _ENV_NATIVE_KEY is not None and os.environ is _ENV_REF and _ENV_NATIVE_KEY not in _ENV_DATA:
        return "auto"
    raw = os.environ.get("SE_NATIVE_KERNELS")
    if not raw:
        return "auto"
    val = str(raw).strip().lower()
    if val in ("on", "1", "true"):
        return "on"
    if val in ("off", "0", "false"):
        return "off"
    return "auto"


def native_source_digest(path: Optional[Path] = None) -> Optional[str]:
    """计算 ``_native.cpp`` 源码摘要（统一 LF 换行后 SHA-256 前 16 位，加前缀 ``h``），与 setup.py 注入规则一致。

    源码文件不存在（如仅部署二进制）时返回 ``None``，此时跳过一致性校验。
    """
    p = Path(path) if path is not None else Path(__file__).resolve().with_name("_native.cpp")
    try:
        data = p.read_bytes().replace(b"\r\n", b"\n")
    except OSError:
        return None
    return "h" + hashlib.sha256(data).hexdigest()[:16]


def check_native_source_match(native_mod, expected: Optional[str] = None) -> Tuple[bool, str]:
    """校验已编译原生模块与当前源码是否一致，防止源码更新后过期 ``.pyd/.so`` 与纯 Python 路径数值不一致。

    返回 ``(是否可用, 原因)``：源码缺失时视为可用；模块缺少摘要（旧版构建）或摘要不符时判为过期。
    """
    exp = native_source_digest() if expected is None else expected
    if exp is None:
        return True, "source_unavailable"
    got = getattr(native_mod, "SOURCE_SHA256", None)
    if got is None:
        return False, "stale native binary: missing SOURCE_SHA256 (rebuild with setup.py build_ext)"
    if str(got) != exp:
        return False, f"stale native binary: SOURCE_SHA256 {got} != source {exp} (rebuild with setup.py build_ext)"
    return True, "match"


def _init_native_module() -> bool:
    global _NATIVE_MOD, _NATIVE_READY, _NATIVE_INIT_DONE
    global _FN_BOUND_MOD, _FN_SCATTER_CHUNK, _FN_COMPLEX_VOLTAGE, _FN_UPPER_CSR_TO_SYM_CSC_MAP
    global _FN_EVAL_FLUID_CLASSIC_PASSIVE, _FN_PACK_FIXED_WIDTH_COLS
    global _FN_EVAL_FLUID_PIPE_LAW, _FN_EVAL_FLUID_UPWIND_MIX, _FN_EVAL_FLUID_UPWIND_MIX_FULL
    global _FN_JAC_FLUID_UPWIND_MIX, _FN_AAT_DIAG_PAIR, _FN_SCALE_CSR_DATA_MASKED
    global _FN_ROW_SCALE_CSR_DATA, _FN_ASSEMBLE_AAT_UPPER_CSR_CACHED
    global _FN_RETRACT_PIPE_FLOWS_EXACT, _FN_ME_DOMAIN_CONSISTENT_DAMP_DIAG
    global _FN_UPPER_CSR_FROM_SYM_CSR, _FN_CSR_COL_SQ_SUM, _FN_STABLE_BUCKET_PARTITION, _FN_SCALE_DATA_BY_INDICES
    global _FN_SPEARMAN_CORR_FAST, _FN_QUANTILES_1D_FAST
    if _NATIVE_INIT_DONE:
        return _NATIVE_READY
    with _NATIVE_INIT_LOCK:
        if _NATIVE_INIT_DONE:
            return _NATIVE_READY
        try:
            # 在首次加载静态链接 GNU libgomp 的原生扩展前设置被动等待策略，
            # 避免 libgomp 默认 300000 轮忙等自旋与 Intel MKL libiomp5md 抢核造成数十倍抖动。
            os.environ.setdefault("GOMP_SPINCOUNT", "0")
            os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

            from scipy.linalg import cython_blas as cb
            from scipy.linalg import cython_lapack as cl

            from . import _native as native_mod

            src_ok, src_reason = check_native_source_match(native_mod)
            if not src_ok:
                # 过期二进制：拒绝启用并记录原因，自动回退纯 Python 实现（保证与源码数值一致）
                _NATIVE_MOD = None
                _NATIVE_READY = False
                _FN_BOUND_MOD = None
                _NATIVE_STALE_REASON[0] = src_reason
                _record_native_fallback("_init_native_module", src_reason)
                return False

            cap_dgemm = cb.__pyx_capi__["dgemm"]
            cap_dsyrk = cb.__pyx_capi__["dsyrk"]
            cap_dtrsm = cb.__pyx_capi__["dtrsm"]
            cap_dtrtri = cl.__pyx_capi__["dtrtri"]
            ok = bool(native_mod.register_blas_capsules(cap_dgemm, cap_dsyrk, cap_dtrsm, cap_dtrtri))
            if ok:
                _NATIVE_MOD = native_mod
                _NATIVE_READY = True
                _FN_BOUND_MOD = native_mod
                _FN_SCATTER_CHUNK = getattr(native_mod, "scatter_chunk_to_csr_data", None)
                _FN_COMPLEX_VOLTAGE = getattr(native_mod, "complex_voltage", None)
                _FN_UPPER_CSR_TO_SYM_CSC_MAP = getattr(native_mod, "upper_csr_to_sym_csc_map", None)
                _FN_EVAL_FLUID_CLASSIC_PASSIVE = getattr(native_mod, "eval_fluid_classic_passive_flow", None)
                _FN_PACK_FIXED_WIDTH_COLS = getattr(native_mod, "pack_fixed_width_cols_to_csc", None)
                _FN_EVAL_FLUID_PIPE_LAW = getattr(native_mod, "eval_fluid_pipe_law", None)
                _FN_EVAL_FLUID_UPWIND_MIX = getattr(native_mod, "eval_fluid_upwind_mix", None)
                _FN_EVAL_FLUID_UPWIND_MIX_FULL = getattr(native_mod, "eval_fluid_upwind_mix_full", None)
                _FN_JAC_FLUID_UPWIND_MIX = getattr(native_mod, "jac_fluid_upwind_mix", None)
                _FN_AAT_DIAG_PAIR = getattr(native_mod, "aat_diag_and_non_constraint_diag", None)
                _FN_SCALE_CSR_DATA_MASKED = getattr(native_mod, "scale_csr_data_masked", None)
                _FN_ROW_SCALE_CSR_DATA = getattr(native_mod, "row_scale_csr_data", None)
                _FN_ASSEMBLE_AAT_UPPER_CSR_CACHED = getattr(native_mod, "assemble_aat_upper_csr_cached", None)
                _FN_RETRACT_PIPE_FLOWS_EXACT = getattr(native_mod, "retract_pipe_flows_exact", None)
                _FN_ME_DOMAIN_CONSISTENT_DAMP_DIAG = getattr(native_mod, "me_domain_consistent_damp_diag", None)
                _FN_UPPER_CSR_FROM_SYM_CSR = getattr(native_mod, "upper_csr_from_symmetric_csr", None)
                _FN_CSR_COL_SQ_SUM = getattr(native_mod, "csr_col_sq_sum", None)
                _FN_STABLE_BUCKET_PARTITION = getattr(native_mod, "stable_bucket_partition", None)
                _FN_SCALE_DATA_BY_INDICES = getattr(native_mod, "scale_data_by_indices", None)
                _FN_SPEARMAN_CORR_FAST = getattr(native_mod, "spearman_corr_fast", None)
                _FN_QUANTILES_1D_FAST = getattr(native_mod, "quantiles_1d_fast", None)
            else:
                _NATIVE_MOD = None
                _NATIVE_READY = False
                _FN_BOUND_MOD = None
        except Exception as exc:
            _NATIVE_MOD = None
            _NATIVE_READY = False
            _FN_BOUND_MOD = None
            _record_native_fallback("_init_native_module", exc)
        finally:
            _NATIVE_INIT_DONE = True
    return _NATIVE_READY


def is_native_kernels_available() -> bool:
    """判断当前环境与环境变量配置下是否启用原生 C++17/OpenMP 微内核。"""
    if _ENV_NATIVE_KEY is not None and os.environ is _ENV_REF and _ENV_NATIVE_KEY not in _ENV_DATA:
        return _NATIVE_READY if _NATIVE_INIT_DONE else _init_native_module()
    pref = get_native_kernels_preference()
    if pref == "off":
        return False
    ready = _init_native_module()
    if pref == "on" and not ready:
        detail = f" ({_NATIVE_STALE_REASON[0]})" if _NATIVE_STALE_REASON[0] else ""
        raise RuntimeError("SE_NATIVE_KERNELS=on requested, but native module secore._native is unavailable" + detail)
    return ready


def _as_contig_int_index(arr) -> np.ndarray:
    """保留 int32/int64 原位宽并强制转为本机字节序连续数组，交由 C++ Int32View 检查溢出而非静默截断。"""
    if (
        isinstance(arr, np.ndarray)
        and arr.ndim == 1
        and arr.flags.c_contiguous
        and (arr.dtype == np.int32 or arr.dtype == np.int64)
        and arr.dtype.isnative
    ):
        return arr
    a = np.asarray(arr)
    if a.dtype.kind == "i" and a.dtype.itemsize in (4, 8):
        native_dt = np.dtype(np.int32 if a.dtype.itemsize == 4 else np.int64)
        return np.ascontiguousarray(a, dtype=native_dt)
    return np.ascontiguousarray(a, dtype=np.int64)


def _as_contig_f64(arr) -> np.ndarray:
    """已是 1D C 连续 float64 时零开销原样返回，否则转为连续 float64。"""
    if (
        isinstance(arr, np.ndarray)
        and arr.ndim == 1
        and arr.dtype == np.float64
        and arr.flags.c_contiguous
        and arr.dtype.isnative
    ):
        return arr
    return np.ascontiguousarray(arr, dtype=np.float64).ravel()


def _is_native_c_writable(arr, expected_dtype) -> bool:
    """检查原位输出缓冲区是否为本机字节序、C 连续、可写且类型匹配。"""
    if arr is None:
        return True
    if not isinstance(arr, np.ndarray):
        return False
    dt = np.dtype(expected_dtype)
    return bool(
        arr.dtype == dt
        and arr.dtype.isnative
        and arr.flags.c_contiguous
        and arr.flags.writeable
    )


def _as_contig_slots(slots):
    return None if slots is None else np.ascontiguousarray(slots, dtype=np.int64)


def supernodal_selected_inverse_native(L_csc) -> Optional[np.ndarray]:
    """调用 C++17 + BLAS-3 超节点 Takahashi 选元求逆，成功返回 ``zdata``，失败返回 ``None``。"""
    if not is_native_kernels_available() or _NATIVE_MOD is None:
        return None
    try:
        n = int(L_csc.shape[0])
        indptr = _as_contig_int_index(L_csc.indptr)
        indices = _as_contig_int_index(L_csc.indices)
        ldata = np.ascontiguousarray(L_csc.data, dtype=np.float64)
        eff_nnz = int(indptr[n]) if n > 0 else 0
        if eff_nnz < 0 or eff_nnz > int(ldata.size) or (n > 0 and int(indptr[0]) != 0):
            return None
        zdata = np.zeros_like(ldata)
        ok = bool(_NATIVE_MOD.supernodal_selected_inverse(n, indptr, indices, ldata, zdata))
        if not ok or not np.all(np.isfinite(zdata[:eff_nnz])):
            _record_native_fallback("supernodal_selected_inverse")
            return None
        return zdata
    except Exception as exc:
        _record_native_fallback("supernodal_selected_inverse", exc)
        return None


def leverage_from_selected_inv_native(
    H_csr,
    Z_low_csc,
    inv_P: np.ndarray,
) -> Optional[np.ndarray]:
    """调用 OpenMP 并行原生内核计算精确量测杠杆 ``diag(H G^-1 H^T)``；若检测到缺失项返回 ``None`` 走回退补齐。"""
    if not is_native_kernels_available() or _NATIVE_MOD is None:
        return None
    try:
        n_meas = int(H_csr.shape[0])
        if n_meas == 0:
            return np.empty(0, dtype=np.float64)
        if not getattr(Z_low_csc, "has_canonical_format", True):
            Z_low_csc = Z_low_csc.copy()
            Z_low_csc.sum_duplicates()
        if not getattr(Z_low_csc, "has_sorted_indices", True):
            Z_low_csc = Z_low_csc.copy()
            Z_low_csc.sort_indices()
        h_indptr = _as_contig_int_index(H_csr.indptr)
        h_indices = _as_contig_int_index(H_csr.indices)
        h_data = np.ascontiguousarray(H_csr.data, dtype=np.float64)
        inv_p_arr = _as_contig_int_index(inv_P)
        z_indptr = _as_contig_int_index(Z_low_csc.indptr)
        z_indices = _as_contig_int_index(Z_low_csc.indices)
        z_data = np.ascontiguousarray(Z_low_csc.data, dtype=np.float64)
        lev = np.empty(n_meas, dtype=np.float64)
        missing = int(
            _NATIVE_MOD.leverage_from_selected_inv(
                h_indptr, h_indices, h_data, inv_p_arr, z_indptr, z_indices, z_data, lev
            )
        )
        if missing > 0 or not np.all(np.isfinite(lev)):
            _record_native_fallback("leverage_from_selected_inv", f"missing={missing}")
            return None
        return lev
    except Exception as exc:
        _record_native_fallback("leverage_from_selected_inv", exc)
        return None


_TRANSPOSE_MAP_CACHE: "OrderedDict[tuple, tuple]" = OrderedDict()
_TRANSPOSE_MAP_CACHE_LOCK = threading.Lock()
_TRANSPOSE_MAP_CACHE_MAX = 8


def build_csc_transpose_map_native(A_csc):
    """一次性构建 ``A_csc`` 的静态行主序转置索引映射 ``(r_ptr, r_col, r_src, col_sorted)``，并跨 BDR 轮次 LRU 复用同结构映射。"""
    if not is_native_kernels_available() or _NATIVE_MOD is None:
        return None
    fn = getattr(_NATIVE_MOD, "build_csc_transpose_map", None)
    if fn is None:
        return None
    try:
        if not getattr(A_csc, "has_canonical_format", True):
            A_csc = A_csc.copy()
            A_csc.sum_duplicates()
        n = int(A_csc.shape[0])
        m_cols = int(A_csc.shape[1])
        nnz = int(A_csc.nnz)
        ap = np.ascontiguousarray(A_csc.indptr, dtype=np.int64)
        ai = _as_contig_int_index(A_csc.indices)
        cache_key = None
        if nnz >= 8192:
            cache_key = (
                n,
                m_cols,
                nnz,
                zlib.crc32(memoryview(ap)),
                zlib.crc32(memoryview(ai)),
            )
            with _TRANSPOSE_MAP_CACHE_LOCK:
                entry = _TRANSPOSE_MAP_CACHE.get(cache_key)
                if entry is not None:
                    c_ap, c_ai, c_res = entry
                    if c_ap.shape == ap.shape and c_ai.shape == ai.shape and np.array_equal(c_ap, ap) and np.array_equal(c_ai, ai):
                        _TRANSPOSE_MAP_CACHE.move_to_end(cache_key)
                        return c_res
        r_ptr = np.empty(n + 1, dtype=np.int64)
        r_col = np.empty(nnz, dtype=np.int32)
        r_src = np.empty(nnz, dtype=np.int64)
        col_sorted = bool(fn(n, ap, ai, r_ptr, r_col, r_src))
        res = (r_ptr, r_col, r_src, col_sorted)
        if cache_key is not None:
            with _TRANSPOSE_MAP_CACHE_LOCK:
                _TRANSPOSE_MAP_CACHE[cache_key] = (ap.copy(), ai.copy(), res)
                _TRANSPOSE_MAP_CACHE.move_to_end(cache_key)
                while len(_TRANSPOSE_MAP_CACHE) > _TRANSPOSE_MAP_CACHE_MAX:
                    _TRANSPOSE_MAP_CACHE.popitem(last=False)
        return res
    except Exception as exc:
        _record_native_fallback("build_csc_transpose_map", exc)
        return None


def assemble_aat_upper_csr_native(
    A_csc,
    ia: np.ndarray,
    ja: np.ndarray,
    *,
    damping: float = 0.0,
    transpose_map=None,
) -> Optional[np.ndarray]:
    """调用 OpenMP 并行原生内核按固定超集上三角模式 ``(ia, ja)`` 直接装配 ``G = A A^T (+ beta I)`` 数值数组。"""
    if not is_native_kernels_available() or _NATIVE_MOD is None:
        return None
    try:
        if not getattr(A_csc, "has_canonical_format", True):
            A_csc = A_csc.copy()
            A_csc.sum_duplicates()
            transpose_map = None
        n = int(A_csc.shape[0])
        ap = _as_contig_int_index(A_csc.indptr)
        ai = _as_contig_int_index(A_csc.indices)
        ad = _as_contig_f64(A_csc.data)
        ia_c = _as_contig_int_index(ia)
        ja_c = _as_contig_int_index(ja)
        if ia_c.size != n + 1 or (n > 0 and int(ia_c[0]) != 0):
            return None
        eff_nnz = int(ia_c[n]) if n > 0 else 0
        if eff_nnz < 0 or eff_nnz > int(ja_c.size):
            return None
        if eff_nnz == int(ja_c.size):
            a_out = np.empty(int(ja_c.size), dtype=np.float64)
        else:
            a_out = np.zeros(int(ja_c.size), dtype=np.float64)
        cached_fn = (
            _FN_ASSEMBLE_AAT_UPPER_CSR_CACHED
            if (_NATIVE_MOD is _FN_BOUND_MOD)
            else getattr(_NATIVE_MOD, "assemble_aat_upper_csr_cached", None)
        )
        if transpose_map is None and cached_fn is not None:
            transpose_map = build_csc_transpose_map_native(A_csc)
        if transpose_map is not None and cached_fn is not None:
            r_ptr, r_col, r_src, col_sorted = transpose_map
            ok = bool(
                cached_fn(
                    n,
                    ap,
                    ai,
                    ad,
                    r_ptr,
                    r_col,
                    r_src,
                    ia_c,
                    ja_c,
                    a_out,
                    float(damping),
                    1 if col_sorted else 0,
                )
            )
            if ok:
                return a_out
            # 缓存核返回 False（超集越界或输出溢出现象）时返回 None 触发上层重建超集模式，严禁跌落不做超集检测的旧核
            _record_native_fallback("assemble_aat_upper_csr_cached", "pattern_miss")
            return None
        _record_native_fallback("assemble_aat_upper_csr", "missing_cached_kernel")
        return None
    except ValueError as exc:
        if "non-finite" in str(exc):
            raise
        _record_native_fallback("assemble_aat_upper_csr", exc)
        return None
    except Exception as exc:
        _record_native_fallback("assemble_aat_upper_csr", exc)
        return None


def complex_voltage_native(theta: np.ndarray, voltage: np.ndarray) -> Optional[np.ndarray]:
    """调用 OpenMP 并行原生核计算复电压 ``voltage * exp(1j * theta)``。"""
    if not is_native_kernels_available() or _NATIVE_MOD is None:
        return None
    fn = _FN_COMPLEX_VOLTAGE if (_NATIVE_MOD is _FN_BOUND_MOD) else getattr(_NATIVE_MOD, "complex_voltage", None)
    if fn is None:
        return None
    try:
        th = (
            theta
            if (isinstance(theta, np.ndarray) and theta.dtype == np.float64 and theta.flags.c_contiguous and theta.ndim == 1)
            else np.ascontiguousarray(theta, dtype=np.float64)
        )
        v = (
            voltage
            if (isinstance(voltage, np.ndarray) and voltage.dtype == np.float64 and voltage.flags.c_contiguous and voltage.ndim == 1)
            else np.ascontiguousarray(voltage, dtype=np.float64)
        )
        out = np.empty(th.shape[0], dtype=np.complex128)
        if fn(th, v, out):
            return out
        _record_native_fallback("complex_voltage", "returned_false")
        return None
    except Exception as exc:
        _record_native_fallback("complex_voltage", f"exc:{type(exc).__name__}")
        return None


def eval_ac_branch_power_values_native(
    values: np.ndarray,
    rows: np.ndarray,
    own: np.ndarray,
    other: np.ndarray,
    third: Optional[np.ndarray],
    is_p: np.ndarray,
    y_self: np.ndarray,
    y_mutual: np.ndarray,
    y_third: Optional[np.ndarray],
    voltage_complex: np.ndarray,
    has_third: bool,
) -> bool:
    """调用 OpenMP 并行原生核计算 AC 支路/变压器 P/Q 量测预测值并直接写入 ``values[rows]``。"""
    if not is_native_kernels_available() or _NATIVE_MOD is None:
        return False
    fn = getattr(_NATIVE_MOD, "eval_ac_branch_power_values", None)
    if fn is None:
        return False
    try:
        if not _is_native_c_writable(values, np.float64):
            _record_native_fallback("eval_ac_branch_power_values", "non_native_or_non_writable_out")
            return False
        ok = bool(
            fn(
                values,
                np.ascontiguousarray(rows, dtype=np.int64),
                np.ascontiguousarray(own, dtype=np.int64),
                np.ascontiguousarray(other, dtype=np.int64),
                np.ascontiguousarray(third, dtype=np.int64) if has_third and third is not None else None,
                np.ascontiguousarray(is_p, dtype=np.bool_),
                np.ascontiguousarray(y_self, dtype=np.complex128),
                np.ascontiguousarray(y_mutual, dtype=np.complex128),
                np.ascontiguousarray(y_third, dtype=np.complex128) if has_third and y_third is not None else None,
                np.ascontiguousarray(voltage_complex, dtype=np.complex128),
                1 if has_third else 0,
            )
        )
        if not ok:
            _record_native_fallback("eval_ac_branch_power_values", "returned_false")
        return ok
    except Exception as exc:
        _record_native_fallback("eval_ac_branch_power_values", f"exc:{type(exc).__name__}")
        return False


def fill_ac_branch_power_jacobian_native(
    own: np.ndarray,
    other: np.ndarray,
    third: Optional[np.ndarray],
    is_p: np.ndarray,
    y_self_conj: np.ndarray,
    y_mutual_conj: np.ndarray,
    y_third_conj: Optional[np.ndarray],
    voltage: np.ndarray,
    voltage_complex: np.ndarray,
    has_third: bool,
    channels,
) -> bool:
    """调用 OpenMP 并行原生核计算 AC 支路/变压器 P/Q 雅可比并按 ``channels=[(dst, slots), ...]`` 写入。"""
    if not is_native_kernels_available() or _NATIVE_MOD is None:
        return False
    fn = getattr(_NATIVE_MOD, "fill_ac_branch_power_jacobian", None)
    if fn is None:
        return False
    try:
        (d0, s0), (d1, s1), (d2, s2), (d3, s3), (d4, s4), (d5, s5) = channels
        if not all(_is_native_c_writable(dst, np.float64) for dst in (d0, d1, d2, d3, d4, d5)):
            _record_native_fallback("fill_ac_branch_power_jacobian", "non_native_or_non_writable_out")
            return False
        ok = bool(
            fn(
                np.ascontiguousarray(own, dtype=np.int64),
                np.ascontiguousarray(other, dtype=np.int64),
                np.ascontiguousarray(third, dtype=np.int64) if has_third and third is not None else None,
                np.ascontiguousarray(is_p, dtype=np.bool_),
                np.ascontiguousarray(y_self_conj, dtype=np.complex128),
                np.ascontiguousarray(y_mutual_conj, dtype=np.complex128),
                np.ascontiguousarray(y_third_conj, dtype=np.complex128) if has_third and y_third_conj is not None else None,
                np.ascontiguousarray(voltage, dtype=np.float64),
                np.ascontiguousarray(voltage_complex, dtype=np.complex128),
                1 if has_third else 0,
                d0, _as_contig_slots(s0), d1, _as_contig_slots(s1), d2, _as_contig_slots(s2),
                d3, _as_contig_slots(s3), d4, _as_contig_slots(s4), d5, _as_contig_slots(s5),
            )
        )
        if not ok:
            _record_native_fallback("fill_ac_branch_power_jacobian", "returned_false")
        return ok
    except Exception as exc:
        _record_native_fallback("fill_ac_branch_power_jacobian", exc)
        return False


def fill_ac_balance_jacobian_native(
    balance_pos: np.ndarray,
    y_bal_ptr: np.ndarray,
    y_nodes: np.ndarray,
    y_pos: np.ndarray,
    y_conj: np.ndarray,
    y_off_idx: np.ndarray,
    y_diag_conj: np.ndarray,
    voltage: np.ndarray,
    voltage_complex: np.ndarray,
    n_off: int,
    channels,
) -> bool:
    """调用 OpenMP 并行原生核单遍计算 AC 节点功率平衡雅可比（合并 off_sum/sum_all 归约）并按 ``channels`` 写入。"""
    if not is_native_kernels_available() or _NATIVE_MOD is None:
        return False
    fn = getattr(_NATIVE_MOD, "fill_ac_balance_jacobian", None)
    if fn is None:
        return False
    try:
        (do0, so0), (do1, so1), (do2, so2), (do3, so3), (dw0, sw0), (dw1, sw1), (dw2, sw2), (dw3, sw3) = channels
        if not all(_is_native_c_writable(dst, np.float64) for dst in (do0, do1, do2, do3, dw0, dw1, dw2, dw3)):
            _record_native_fallback("fill_ac_balance_jacobian", "non_native_or_non_writable_out")
            return False
        ok = bool(
            fn(
                np.ascontiguousarray(balance_pos, dtype=np.int64),
                np.ascontiguousarray(y_bal_ptr, dtype=np.int64),
                np.ascontiguousarray(y_nodes, dtype=np.int64),
                np.ascontiguousarray(y_pos, dtype=np.int64),
                np.ascontiguousarray(y_conj, dtype=np.complex128),
                _as_contig_int_index(y_off_idx),
                np.ascontiguousarray(y_diag_conj, dtype=np.complex128),
                np.ascontiguousarray(voltage, dtype=np.float64),
                np.ascontiguousarray(voltage_complex, dtype=np.complex128),
                int(n_off),
                do0, _as_contig_slots(so0), do1, _as_contig_slots(so1), do2, _as_contig_slots(so2), do3, _as_contig_slots(so3),
                dw0, _as_contig_slots(sw0), dw1, _as_contig_slots(sw1), dw2, _as_contig_slots(sw2), dw3, _as_contig_slots(sw3),
            )
        )
        if not ok:
            _record_native_fallback("fill_ac_balance_jacobian", "returned_false")
        return ok
    except Exception as exc:
        _record_native_fallback("fill_ac_balance_jacobian", exc)
        return False


def parse_meas_bulk_bytes_native(
    data_bytes: bytes,
    ncols: int,
    idx_pos: int,
    dev_type_pos: int,
    dev_name_pos: int,
    meas_type_pos: int,
    weight_pos: int,
    valid_pos: int,
    value_pos: int,
    status_pos: int,
    status_normal: int,
    status_invalid: int,
    status_removed: int,
    dt_code_map: dict,
    mt_code_map: dict,
    status_code_map: dict,
    idx_array: np.ndarray,
    weight_values: np.ndarray,
    value_values: np.ndarray,
    valid_values: np.ndarray,
    status_values: np.ndarray,
    device_type_code_array: np.ndarray,
    meas_type_code_array: np.ndarray,
    device_name_id: np.ndarray,
) -> Optional[bytes]:
    """调用 C++17 单遍解析核高速解析标准无引号 ``<Measurement>`` 字节块，成功返回 ``\\n`` 分隔唯一设备名字节串。"""
    if not is_native_kernels_available() or _NATIVE_MOD is None:
        return None
    fn = getattr(_NATIVE_MOD, "parse_meas_bulk_bytes", None)
    if fn is None:
        return None
    try:
        if not (
            _is_native_c_writable(idx_array, np.int64)
            and _is_native_c_writable(weight_values, np.float64)
            and _is_native_c_writable(value_values, np.float64)
            and _is_native_c_writable(valid_values, np.bool_)
            and _is_native_c_writable(status_values, np.int16)
            and _is_native_c_writable(device_type_code_array, np.int16)
            and _is_native_c_writable(meas_type_code_array, np.int16)
            and _is_native_c_writable(device_name_id, np.int32)
        ):
            _record_native_fallback("parse_meas_bulk_bytes", "non_native_or_non_writable_out")
            return None
        res = fn(
            data_bytes,
            int(ncols),
            int(idx_pos),
            int(dev_type_pos),
            int(dev_name_pos),
            int(meas_type_pos),
            int(weight_pos),
            int(valid_pos),
            int(value_pos),
            int(status_pos),
            int(status_normal),
            int(status_invalid),
            int(status_removed),
            dt_code_map,
            mt_code_map,
            status_code_map,
            idx_array,
            weight_values,
            value_values,
            valid_values,
            status_values,
            device_type_code_array,
            meas_type_code_array,
            device_name_id,
        )
        if isinstance(res, bytes):
            return res
        _record_native_fallback("parse_meas_bulk_bytes", "returned_none")
        return None
    except Exception as exc:
        _record_native_fallback("parse_meas_bulk_bytes", f"exc:{type(exc).__name__}")
        return None


def eval_dc_branch_power_values_native(
    values: np.ndarray,
    rows: np.ndarray,
    bi: np.ndarray,
    bj: np.ndarray,
    inv_r: np.ndarray,
    voltage: np.ndarray,
    mode: int,
) -> bool:
    """调用 C++17 单遍核计算直流支路功率/电流（mode: 0=P_FROM, 1=P_TO, 2=I_FROM, 3=I_TO）。"""
    if not is_native_kernels_available() or _NATIVE_MOD is None:
        return False
    fn = getattr(_NATIVE_MOD, "eval_dc_branch_power_values", None)
    if fn is None:
        return False
    try:
        if not _is_native_c_writable(values, np.float64):
            _record_native_fallback("eval_dc_branch_power_values", "non_native_or_non_writable_out")
            return False
        ok = bool(
            fn(
                values,
                np.ascontiguousarray(rows, dtype=np.int64),
                np.ascontiguousarray(bi, dtype=np.int64),
                np.ascontiguousarray(bj, dtype=np.int64),
                np.ascontiguousarray(inv_r, dtype=np.float64),
                np.ascontiguousarray(voltage, dtype=np.float64),
                int(mode),
            )
        )
        if not ok:
            _record_native_fallback("eval_dc_branch_power_values", "returned_false")
        return ok
    except Exception as exc:
        _record_native_fallback("eval_dc_branch_power_values", f"exc:{type(exc).__name__}")
        return False


def eval_fluid_pipe_law_native(
    x: np.ndarray,
    ei: np.ndarray,
    ej: np.ndarray,
    conductance: np.ndarray,
    pidx: np.ndarray,
    scale_e: np.ndarray,
    base_passive_flow: int,
    q_s: float,
) -> Optional[np.ndarray]:
    """调用 C++17 单遍核计算流体混合列式无源管段本构残差。"""
    if not is_native_kernels_available() or _NATIVE_MOD is None:
        return None
    fn = (
        _FN_EVAL_FLUID_PIPE_LAW
        if (_NATIVE_MOD is _FN_BOUND_MOD)
        else getattr(_NATIVE_MOD, "eval_fluid_pipe_law", None)
    )
    if fn is None:
        return None
    try:
        pidx_c = _as_contig_int_index(pidx)
        out = np.empty(pidx_c.size, dtype=np.float64)
        ok = bool(
            fn(
                _as_contig_f64(x),
                _as_contig_int_index(ei),
                _as_contig_int_index(ej),
                _as_contig_f64(conductance),
                pidx_c,
                _as_contig_f64(scale_e),
                out,
                int(base_passive_flow),
                float(q_s),
            )
        )
        if ok:
            return out
        _record_native_fallback("eval_fluid_pipe_law", "returned_false")
        return None
    except Exception as exc:
        _record_native_fallback("eval_fluid_pipe_law", f"exc:{type(exc).__name__}")
        return None


def eval_fluid_upwind_mix_native(
    x: np.ndarray,
    flow: np.ndarray,
    he_k: np.ndarray,
    he_edge: np.ndarray,
    he_inflow_sign: np.ndarray,
    self_col: np.ndarray,
    he_other_col: np.ndarray,
    he_loss: np.ndarray,
    he_amb: np.ndarray,
    eps_q: float,
    eps_gate: float,
    m_reg: float,
) -> Optional[np.ndarray]:
    """调用 C++17 单遍核计算单侧 C^1 保正迎风热混合/比焓守恒残差。"""
    if not is_native_kernels_available() or _NATIVE_MOD is None:
        return None
    fn = (
        _FN_EVAL_FLUID_UPWIND_MIX
        if (_NATIVE_MOD is _FN_BOUND_MOD)
        else getattr(_NATIVE_MOD, "eval_fluid_upwind_mix", None)
    )
    if fn is None:
        return None
    try:
        sc_c = _as_contig_int_index(self_col)
        out = np.empty(sc_c.size, dtype=np.float64)
        ok = bool(
            fn(
                _as_contig_f64(x),
                _as_contig_f64(flow),
                _as_contig_int_index(he_k),
                _as_contig_int_index(he_edge),
                _as_contig_f64(he_inflow_sign),
                sc_c,
                _as_contig_int_index(he_other_col),
                _as_contig_f64(he_loss),
                _as_contig_f64(he_amb),
                out,
                float(eps_q),
                float(eps_gate),
                float(m_reg),
            )
        )
        if ok:
            return out
        _record_native_fallback("eval_fluid_upwind_mix", "returned_false")
        return None
    except Exception as exc:
        _record_native_fallback("eval_fluid_upwind_mix", exc)
        return None


def get_native_eval_fluid_upwind_mix_full_fn():
    """返回已预绑定的 C++17 `eval_fluid_upwind_mix_full` 函数对象（零 wrapper 直调用），未就绪时返回 None。"""
    if not is_native_kernels_available() or _NATIVE_MOD is None:
        return None
    return _FN_EVAL_FLUID_UPWIND_MIX_FULL if (_NATIVE_MOD is _FN_BOUND_MOD) else getattr(_NATIVE_MOD, "eval_fluid_upwind_mix_full", None)


def get_native_eval_fluid_classic_passive_fn():
    """返回已预绑定的 C++17 `eval_fluid_classic_passive_flow` 函数对象（零 wrapper 直调用），未就绪时返回 None。"""
    if not is_native_kernels_available() or _NATIVE_MOD is None:
        return None
    return _FN_EVAL_FLUID_CLASSIC_PASSIVE if (_NATIVE_MOD is _FN_BOUND_MOD) else getattr(_NATIVE_MOD, "eval_fluid_classic_passive_flow", None)


def eval_fluid_upwind_mix_full_native(
    x: np.ndarray,
    flow: np.ndarray,
    he_k: np.ndarray,
    he_edge: np.ndarray,
    he_inflow_sign: np.ndarray,
    self_col: np.ndarray,
    he_other_col: np.ndarray,
    he_loss: np.ndarray,
    he_amb: np.ndarray,
    row_non_injector: Optional[np.ndarray],
    eps_q: float,
    eps_gate: float,
    m_reg: float,
) -> Optional[np.ndarray]:
    """调用 C++17 单遍核计算含非注入滞止闭合项的迎风热混合残差。"""
    if not is_native_kernels_available() or _NATIVE_MOD is None:
        return None
    fn = (
        _FN_EVAL_FLUID_UPWIND_MIX_FULL
        if (_NATIVE_MOD is _FN_BOUND_MOD)
        else getattr(_NATIVE_MOD, "eval_fluid_upwind_mix_full", None)
    )
    if fn is None:
        return None
    try:
        sc_c = _as_contig_int_index(self_col)
        out = np.empty(sc_c.size, dtype=np.float64)
        ni_c = (
            None
            if row_non_injector is None
            else (
                row_non_injector
                if (
                    isinstance(row_non_injector, np.ndarray)
                    and row_non_injector.dtype == np.bool_
                    and row_non_injector.flags.c_contiguous
                    and row_non_injector.ndim == 1
                )
                else np.ascontiguousarray(row_non_injector, dtype=np.bool_)
            )
        )
        ok = bool(
            fn(
                _as_contig_f64(x),
                _as_contig_f64(flow),
                _as_contig_int_index(he_k),
                _as_contig_int_index(he_edge),
                _as_contig_f64(he_inflow_sign),
                sc_c,
                _as_contig_int_index(he_other_col),
                _as_contig_f64(he_loss),
                _as_contig_f64(he_amb),
                ni_c,
                out,
                float(eps_q),
                float(eps_gate),
                float(m_reg),
            )
        )
        if ok:
            return out
        _record_native_fallback("eval_fluid_upwind_mix_full", "returned_false")
        return None
    except Exception as exc:
        _record_native_fallback("eval_fluid_upwind_mix_full", exc)
        return None


def jac_fluid_upwind_mix_native(
    x: np.ndarray,
    flow: np.ndarray,
    he_k: np.ndarray,
    he_edge: np.ndarray,
    he_inflow_sign: np.ndarray,
    self_col: np.ndarray,
    he_other_col: np.ndarray,
    he_loss: np.ndarray,
    he_amb: np.ndarray,
    row_non_injector: Optional[np.ndarray],
    eps_q: float,
    eps_gate: float,
    m_reg: float,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """调用 C++17 单遍核计算迎风热混合精确解析雅可比三元组 ``(df_du_self, df_du_other, df_dq)``。"""
    if not is_native_kernels_available() or _NATIVE_MOD is None:
        return None
    fn = (
        _FN_JAC_FLUID_UPWIND_MIX
        if (_NATIVE_MOD is _FN_BOUND_MOD)
        else getattr(_NATIVE_MOD, "jac_fluid_upwind_mix", None)
    )
    if fn is None:
        return None
    try:
        sc_c = _as_contig_int_index(self_col)
        hk_c = _as_contig_int_index(he_k)
        df_self = np.empty(sc_c.size, dtype=np.float64)
        df_other = np.empty(hk_c.size, dtype=np.float64)
        df_dq = np.empty(hk_c.size, dtype=np.float64)
        ni_c = (
            None
            if row_non_injector is None
            else (
                row_non_injector
                if (
                    isinstance(row_non_injector, np.ndarray)
                    and row_non_injector.dtype == np.bool_
                    and row_non_injector.flags.c_contiguous
                    and row_non_injector.ndim == 1
                )
                else np.ascontiguousarray(row_non_injector, dtype=np.bool_)
            )
        )
        ok = bool(
            fn(
                _as_contig_f64(x),
                _as_contig_f64(flow),
                hk_c,
                _as_contig_int_index(he_edge),
                _as_contig_f64(he_inflow_sign),
                sc_c,
                _as_contig_int_index(he_other_col),
                _as_contig_f64(he_loss),
                _as_contig_f64(he_amb),
                ni_c,
                df_self,
                df_other,
                df_dq,
                float(eps_q),
                float(eps_gate),
                float(m_reg),
            )
        )
        if ok:
            return df_self, df_other, df_dq
        _record_native_fallback("jac_fluid_upwind_mix", "returned_false")
        return None
    except Exception as exc:
        _record_native_fallback("jac_fluid_upwind_mix", exc)
        return None


def eval_fluid_classic_passive_flow_native(
    potential: np.ndarray,
    ei: np.ndarray,
    ej: np.ndarray,
    conductance: np.ndarray,
    param: float,
    mixed_mode: bool,
    *,
    need_derivative: bool = True,
) -> Optional[Tuple[np.ndarray, Optional[np.ndarray]]]:
    """调用 C++17/OpenMP 核计算无源管段本构流量及可选解析导数 ``(q_val, dq_ddelta)``。"""
    if not is_native_kernels_available() or _NATIVE_MOD is None:
        return None
    fn = (
        _FN_EVAL_FLUID_CLASSIC_PASSIVE
        if (_NATIVE_MOD is _FN_BOUND_MOD)
        else getattr(_NATIVE_MOD, "eval_fluid_classic_passive_flow", None)
    )
    if fn is None:
        return None
    try:
        ei_c = (
            ei
            if (isinstance(ei, np.ndarray) and ei.dtype == np.int32 and ei.flags.c_contiguous and ei.ndim == 1)
            else _as_contig_int_index(ei)
        )
        ej_c = (
            ej
            if (isinstance(ej, np.ndarray) and ej.dtype == np.int32 and ej.flags.c_contiguous and ej.ndim == 1)
            else _as_contig_int_index(ej)
        )
        pot_c = (
            potential
            if (isinstance(potential, np.ndarray) and potential.dtype == np.float64 and potential.flags.c_contiguous and potential.ndim == 1)
            else np.ascontiguousarray(potential, dtype=np.float64)
        )
        cond_c = (
            conductance
            if (isinstance(conductance, np.ndarray) and conductance.dtype == np.float64 and conductance.flags.c_contiguous and conductance.ndim == 1)
            else np.ascontiguousarray(conductance, dtype=np.float64)
        )
        m = int(ei_c.size)
        q_out = np.empty(m, dtype=np.float64)
        dq_out = np.empty(m, dtype=np.float64) if need_derivative else None
        ok = bool(
            fn(
                pot_c,
                ei_c,
                ej_c,
                cond_c,
                q_out,
                dq_out,
                float(param),
                1 if mixed_mode else 0,
            )
        )
        if ok:
            return q_out, dq_out
        _record_native_fallback("eval_fluid_classic_passive_flow", "returned_false")
        return None
    except Exception as exc:
        _record_native_fallback("eval_fluid_classic_passive_flow", exc)
        return None


def add_csc_vvt_to_upper_csr_native(
    V_csc,
    ia: np.ndarray,
    ja: np.ndarray,
    a_out: np.ndarray,
    row_scale: Optional[np.ndarray] = None,
) -> bool:
    """原位将稀疏曲率矩阵 ``(D V)(D V)^T`` 的上三角贡献叠加到 ``a_out``；若任一项超出 ``(ia, ja)`` 超集返回 ``False``。"""
    if not is_native_kernels_available() or _NATIVE_MOD is None:
        return False
    fn = getattr(_NATIVE_MOD, "add_csc_vvt_to_upper_csr", None)
    if fn is None:
        return False
    try:
        if not _is_native_c_writable(a_out, np.float64):
            return False
        V_use = V_csc if getattr(V_csc, "format", None) == "csc" else V_csc.tocsc()
        if not getattr(V_use, "has_canonical_format", True):
            V_use = V_use.copy()
            V_use.sum_duplicates()
        n = int(V_use.shape[0])
        if V_use.nnz == 0:
            return True
        rs_c = None if row_scale is None else np.ascontiguousarray(row_scale, dtype=np.float64)
        return bool(
            fn(
                n,
                np.ascontiguousarray(V_use.indptr, dtype=np.int64),
                _as_contig_int_index(V_use.indices),
                np.ascontiguousarray(V_use.data, dtype=np.float64),
                _as_contig_int_index(ia),
                _as_contig_int_index(ja),
                a_out,
                rs_c,
            )
        )
    except Exception as exc:
        _record_native_fallback("add_csc_vvt_to_upper_csr", exc)
        return False


def row_scale_csr_data_native(
    indptr: np.ndarray,
    data: np.ndarray,
    row_weights: np.ndarray,
    out_data: np.ndarray,
) -> bool:
    """调用 C++17/OpenMP 单遍核按行权重缩放 CSR 数值数组（非正/非有限权重安全置零）。"""
    if not is_native_kernels_available() or _NATIVE_MOD is None:
        return False
    fn = (
        _FN_ROW_SCALE_CSR_DATA
        if (_NATIVE_MOD is _FN_BOUND_MOD)
        else getattr(_NATIVE_MOD, "row_scale_csr_data", None)
    )
    if fn is None:
        return False
    try:
        if not _is_native_c_writable(out_data, np.float64):
            return False
        return bool(
            fn(
                _as_contig_int_index(indptr),
                _as_contig_f64(data),
                _as_contig_f64(row_weights),
                out_data,
            )
        )
    except Exception as exc:
        _record_native_fallback("row_scale_csr_data", exc)
        return False


def spearman_corr_fast_native(x_vec: np.ndarray, y_vec: np.ndarray) -> Optional[float]:
    """调用 C++17 单遍核计算含平均秩的 Spearman 相关系数，失败返回 ``None`` 走纯 NumPy 回退。"""
    if not is_native_kernels_available() or _NATIVE_MOD is None:
        return None
    fn = (
        _FN_SPEARMAN_CORR_FAST
        if (_NATIVE_MOD is _FN_BOUND_MOD)
        else getattr(_NATIVE_MOD, "spearman_corr_fast", None)
    )
    if fn is None:
        return None
    try:
        x_c = _as_contig_f64(x_vec)
        y_c = _as_contig_f64(y_vec)
        return float(fn(x_c, y_c))
    except Exception as exc:
        _record_native_fallback("spearman_corr_fast", exc)
        return None


def quantiles_1d_fast_native(arr: np.ndarray, qs: np.ndarray) -> Optional[np.ndarray]:
    """调用无 GIL C++17 缩界 ``nth_element`` 核一次求多个线性插值百分位数（0-ULP 对齐 ``np.percentile``）。"""
    if not is_native_kernels_available() or _NATIVE_MOD is None:
        return None
    fn = (
        _FN_QUANTILES_1D_FAST
        if (_NATIVE_MOD is _FN_BOUND_MOD)
        else getattr(_NATIVE_MOD, "quantiles_1d_fast", None)
    )
    if fn is None:
        return None
    try:
        a_c = _as_contig_f64(arr)
        q_c = _as_contig_f64(qs)
        out = np.empty(int(q_c.size), dtype=np.float64)
        if fn(a_c, q_c, out):
            return out
        return None
    except Exception as exc:
        _record_native_fallback("quantiles_1d_fast", exc)
        return None


def fill_ac_branch_current_jacobian_native(
    own: np.ndarray,
    other: np.ndarray,
    third: Optional[np.ndarray],
    y_self: np.ndarray,
    y_mutual: np.ndarray,
    y_third: Optional[np.ndarray],
    theta: np.ndarray,
    voltage: np.ndarray,
    voltage_complex: np.ndarray,
    has_third: bool,
    channels,
) -> bool:
    """调用 C++17 单遍核计算 AC 支路/变压器电流幅值雅可比（支持直接 CSR 原位 scatter）。"""
    if not is_native_kernels_available() or _NATIVE_MOD is None:
        return False
    fn = getattr(_NATIVE_MOD, "fill_ac_branch_current_jacobian", None)
    if fn is None:
        return False
    try:
        (d0, s0), (d1, s1), (d2, s2), (d3, s3), (d4, s4), (d5, s5) = channels
        for arr in (d0, d1, d2, d3, d4, d5):
            if not _is_native_c_writable(arr, np.float64):
                _record_native_fallback("fill_ac_branch_current_jacobian", "non_native_or_non_writable_out")
                return False
        ok = bool(
            fn(
                np.ascontiguousarray(own, dtype=np.int64),
                np.ascontiguousarray(other, dtype=np.int64),
                None if (not has_third or third is None) else np.ascontiguousarray(third, dtype=np.int64),
                np.ascontiguousarray(y_self, dtype=np.complex128),
                np.ascontiguousarray(y_mutual, dtype=np.complex128),
                None if (not has_third or y_third is None) else np.ascontiguousarray(y_third, dtype=np.complex128),
                np.ascontiguousarray(theta, dtype=np.float64),
                np.ascontiguousarray(voltage, dtype=np.float64),
                np.ascontiguousarray(voltage_complex, dtype=np.complex128),
                1 if has_third else 0,
                d0,
                _as_contig_slots(s0),
                d1,
                _as_contig_slots(s1),
                d2,
                _as_contig_slots(s2),
                d3,
                _as_contig_slots(s3),
                d4,
                _as_contig_slots(s4),
                d5,
                _as_contig_slots(s5),
            )
        )
        if not ok:
            _record_native_fallback("fill_ac_branch_current_jacobian", "returned_false")
        return ok
    except Exception as exc:
        _record_native_fallback("fill_ac_branch_current_jacobian", exc)
        return False


def bfs_active_alm_subspace_native(
    H_csr,
    eq_idx: np.ndarray,
    act_rows_mask: np.ndarray,
    n_state: int,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """调用 C++17 单遍核执行 ALM 有效支撑子空间二分图 BFS，返回 ``(direct_cols, visited_cols)``。"""
    if not is_native_kernels_available() or _NATIVE_MOD is None:
        return None
    fn = getattr(_NATIVE_MOD, "bfs_active_alm_subspace", None)
    if fn is None:
        return None
    try:
        direct_cols = np.empty(int(n_state), dtype=np.bool_)
        visited_cols = np.empty(int(n_state), dtype=np.bool_)
        ok = bool(
            fn(
                int(n_state),
                np.ascontiguousarray(H_csr.indptr, dtype=np.int64),
                _as_contig_int_index(H_csr.indices),
                np.ascontiguousarray(H_csr.data, dtype=np.float64),
                np.ascontiguousarray(eq_idx, dtype=np.int64),
                np.ascontiguousarray(act_rows_mask, dtype=np.bool_),
                direct_cols,
                visited_cols,
            )
        )
        if ok:
            return direct_cols, visited_cols
        _record_native_fallback("bfs_active_alm_subspace", "returned_false")
        return None
    except Exception as exc:
        _record_native_fallback("bfs_active_alm_subspace", exc)
        return None


def scale_csr_data_masked_native(
    data: np.ndarray,
    sw: np.ndarray,
    out: np.ndarray,
) -> bool:
    """调用 C++17/OpenMP 单遍核执行 ``out[i] = (sw[i] > 0) ? data[i]*sw[i] : 0.0``。"""
    if not is_native_kernels_available() or _NATIVE_MOD is None:
        return False
    fn = (
        _FN_SCALE_CSR_DATA_MASKED
        if (_NATIVE_MOD is _FN_BOUND_MOD)
        else getattr(_NATIVE_MOD, "scale_csr_data_masked", None)
    )
    if fn is None:
        return False
    try:
        if not _is_native_c_writable(out, np.float64):
            return False
        return bool(fn(_as_contig_f64(data), _as_contig_f64(sw), out))
    except Exception as exc:
        _record_native_fallback("scale_csr_data_masked", exc)
        return False


def check_finite_and_extract_diag_native(
    a: np.ndarray,
    diag_idx: Optional[np.ndarray],
    base_diag_out: Optional[np.ndarray],
    damping: float = 0.0,
    weak_factor: float = 1.0e4,
) -> Optional[int]:
    """调用 C++17/OpenMP 单遍核完成有限性检查与对角抽取。

    返回 ``0`` (存在非有限值), ``1`` (全有限无弱对角), ``2`` (全有限有弱对角), 或 ``None`` (回退纯 NumPy)。
    """
    if not is_native_kernels_available() or _NATIVE_MOD is None:
        return None
    fn = getattr(_NATIVE_MOD, "check_finite_and_extract_diag", None)
    if fn is None:
        return None
    try:
        a_c = a if (isinstance(a, np.ndarray) and a.dtype == np.float64 and a.flags.c_contiguous and a.ndim == 1) else np.ascontiguousarray(a, dtype=np.float64).ravel()
        if diag_idx is not None and base_diag_out is not None:
            if not _is_native_c_writable(base_diag_out, np.float64):
                return None
            di_c = diag_idx if (isinstance(diag_idx, np.ndarray) and diag_idx.dtype in (np.int32, np.int64) and diag_idx.flags.c_contiguous and diag_idx.ndim == 1) else _as_contig_int_index(diag_idx)
            return int(fn(a_c, di_c, base_diag_out, float(damping), float(weak_factor)))
        return int(fn(a_c, None, None, float(damping), float(weak_factor)))
    except Exception as exc:
        _record_native_fallback("check_finite_and_extract_diag", exc)
        return None


def aat_diag_and_non_constraint_diag_native(
    a_indices: np.ndarray,
    a_data: np.ndarray,
    c_idx: Optional[np.ndarray],
    n_st: int,
    diag_g_out: np.ndarray,
    diag_m_out: Optional[np.ndarray] = None,
) -> bool:
    """调用 C++17 单遍核同步累加正规方程全对角 ``diag_g`` 与非约束对角 ``diag_m``。"""
    if not is_native_kernels_available() or _NATIVE_MOD is None:
        return False
    fn = (
        _FN_AAT_DIAG_PAIR
        if (_NATIVE_MOD is _FN_BOUND_MOD)
        else getattr(_NATIVE_MOD, "aat_diag_and_non_constraint_diag", None)
    )
    if fn is None:
        return False
    try:
        if not _is_native_c_writable(diag_g_out, np.float64):
            return False
        if diag_m_out is not None and not _is_native_c_writable(diag_m_out, np.float64):
            return False
        c_c = _as_contig_int_index(c_idx) if (diag_m_out is not None and c_idx is not None) else None
        return bool(fn(_as_contig_int_index(a_indices), _as_contig_f64(a_data), c_c, int(n_st), diag_g_out, diag_m_out))
    except Exception as exc:
        _record_native_fallback("aat_diag_and_non_constraint_diag", exc)
        return False


def weighted_residual_topk_native(
    valid_idx: np.ndarray,
    sqrt_w_valid: np.ndarray,
    residual: np.ndarray,
    k_max: int = 20,
) -> Optional[Tuple[list, float, int]]:
    """调用 C++17 单遍零分配小顶堆核返回 ``(top_rows, max_u, n_fin)``。"""
    if not is_native_kernels_available() or _NATIVE_MOD is None:
        return None
    fn = getattr(_NATIVE_MOD, "weighted_residual_topk", None)
    if fn is None:
        return None
    try:
        vi_c = (
            valid_idx
            if (isinstance(valid_idx, np.ndarray) and valid_idx.dtype in (np.int32, np.int64) and valid_idx.flags.c_contiguous and valid_idx.ndim == 1)
            else _as_contig_int_index(valid_idx)
        )
        sw_c = (
            sqrt_w_valid
            if (isinstance(sqrt_w_valid, np.ndarray) and sqrt_w_valid.dtype == np.float64 and sqrt_w_valid.flags.c_contiguous and sqrt_w_valid.ndim == 1)
            else np.ascontiguousarray(sqrt_w_valid, dtype=np.float64).ravel()
        )
        r_c = (
            residual
            if (isinstance(residual, np.ndarray) and residual.dtype == np.float64 and residual.flags.c_contiguous and residual.ndim == 1)
            else np.ascontiguousarray(residual, dtype=np.float64).ravel()
        )
        res_tup = fn(vi_c, sw_c, r_c, int(k_max))
        return res_tup
    except Exception as exc:
        _record_native_fallback("weighted_residual_topk", exc)
        return None


def get_native_scatter_chunk_fn():
    """在原生核启用时直接返回预绑定的 ``scatter_chunk_to_csr_data`` C 函数指针，供热循环零包装直调。"""
    if not is_native_kernels_available() or _NATIVE_MOD is None:
        return None
    return _FN_SCATTER_CHUNK if (_NATIVE_MOD is _FN_BOUND_MOD) else getattr(_NATIVE_MOD, "scatter_chunk_to_csr_data", None)


def scatter_chunk_to_csr_data_native(
    target: np.ndarray,
    values: np.ndarray,
    unique_pos: Optional[np.ndarray],
    unique_slots: Optional[np.ndarray],
    dup_pos: Optional[np.ndarray] = None,
    dup_slots: Optional[np.ndarray] = None,
) -> bool:
    """调用 C++17 单遍核将雅可比块直接散射写入/累加到 CSR 数值缓冲，彻底替代 ``np.add.at``。"""
    if not is_native_kernels_available() or _NATIVE_MOD is None:
        return False
    fn = _FN_SCATTER_CHUNK if (_NATIVE_MOD is _FN_BOUND_MOD) else getattr(_NATIVE_MOD, "scatter_chunk_to_csr_data", None)
    if fn is None:
        return False
    try:
        if not _is_native_c_writable(target, np.float64):
            return False
        v_c = (
            values
            if (isinstance(values, np.ndarray) and values.dtype == np.float64 and values.flags.c_contiguous and values.ndim == 1)
            else np.ascontiguousarray(values, dtype=np.float64).ravel()
        )
        up_c = (
            None
            if unique_pos is None
            else (
                unique_pos
                if (isinstance(unique_pos, np.ndarray) and unique_pos.dtype in (np.int32, np.int64) and unique_pos.flags.c_contiguous and unique_pos.ndim == 1)
                else _as_contig_int_index(unique_pos)
            )
        )
        us_c = (
            None
            if unique_slots is None
            else (
                unique_slots
                if (isinstance(unique_slots, np.ndarray) and unique_slots.dtype in (np.int32, np.int64) and unique_slots.flags.c_contiguous and unique_slots.ndim == 1)
                else _as_contig_int_index(unique_slots)
            )
        )
        dp_c = (
            None
            if dup_pos is None
            else (
                dup_pos
                if (isinstance(dup_pos, np.ndarray) and dup_pos.dtype in (np.int32, np.int64) and dup_pos.flags.c_contiguous and dup_pos.ndim == 1)
                else _as_contig_int_index(dup_pos)
            )
        )
        ds_c = (
            None
            if dup_slots is None
            else (
                dup_slots
                if (isinstance(dup_slots, np.ndarray) and dup_slots.dtype in (np.int32, np.int64) and dup_slots.flags.c_contiguous and dup_slots.ndim == 1)
                else _as_contig_int_index(dup_slots)
            )
        )
        return bool(fn(target, v_c, up_c, us_c, dp_c, ds_c))
    except Exception as exc:
        _record_native_fallback("scatter_chunk_to_csr_data", exc)
        return False


def schweppe_gm_psi_native(
    h_indptr: np.ndarray,
    h_indices: np.ndarray,
    h_data: np.ndarray,
    w_lev: np.ndarray,
    real_m: np.ndarray,
    n_cols: int,
    min_ext_gate: float,
) -> Optional[np.ndarray]:
    """调用两遍 C++17 零分配原生核计算 Schweppe-GM 预白化尺度 ``psi``，严格逐位等价于纯 NumPy 路径。"""
    if not is_native_kernels_available() or _NATIVE_MOD is None:
        return None
    fn = getattr(_NATIVE_MOD, "schweppe_gm_psi", None)
    if fn is None:
        return None
    try:
        ip_c = (
            h_indptr
            if (isinstance(h_indptr, np.ndarray) and h_indptr.dtype in (np.int32, np.int64) and h_indptr.flags.c_contiguous and h_indptr.ndim == 1)
            else _as_contig_int_index(h_indptr)
        )
        idx_c = (
            h_indices
            if (isinstance(h_indices, np.ndarray) and h_indices.dtype in (np.int32, np.int64) and h_indices.flags.c_contiguous and h_indices.ndim == 1)
            else _as_contig_int_index(h_indices)
        )
        dat_c = (
            h_data
            if (isinstance(h_data, np.ndarray) and h_data.dtype == np.float64 and h_data.flags.c_contiguous and h_data.ndim == 1)
            else np.ascontiguousarray(h_data, dtype=np.float64).ravel()
        )
        wl_c = (
            w_lev
            if (isinstance(w_lev, np.ndarray) and w_lev.dtype == np.float64 and w_lev.flags.c_contiguous and w_lev.ndim == 1)
            else np.ascontiguousarray(w_lev, dtype=np.float64).ravel()
        )
        rm_c = (
            real_m
            if (isinstance(real_m, np.ndarray) and real_m.dtype == np.bool_ and real_m.flags.c_contiguous and real_m.ndim == 1)
            else np.ascontiguousarray(real_m, dtype=np.bool_).ravel()
        )
        m = int(wl_c.size)
        nnz_used = int(ip_c[-1]) if ip_c.size > 0 else 0
        safe_rows_buf = np.empty(m, dtype=np.int64)
        starts_buf = np.empty(m, dtype=np.int64)
        vals_buf = np.empty(max(nnz_used, 1), dtype=np.float64)
        n_safe_rows, n_safe_vals = fn(
            ip_c,
            idx_c,
            dat_c,
            wl_c,
            rm_c,
            safe_rows_buf,
            starts_buf,
            vals_buf,
            int(n_cols),
            float(min_ext_gate),
        )
        psi_out = np.ones(m, dtype=np.float64)
        if n_safe_rows > 0 and n_safe_vals > 0:
            s_rows = safe_rows_buf[:n_safe_rows]
            row_sq_w = np.add.reduceat(vals_buf[:n_safe_vals], starts_buf[:n_safe_rows])
            wl_s = wl_c[s_rows]
            safe_rsw = np.where((wl_s > 0.0) & np.isfinite(row_sq_w), row_sq_w, 0.0)
            h_tilde = np.clip(safe_rsw * wl_s, 0.0, 0.85)
            h_tilde = np.where(np.isfinite(h_tilde), h_tilde, 0.0)
            psi_out[s_rows] = np.sqrt(1.0 - h_tilde)
        return psi_out
    except Exception as exc:
        _record_native_fallback("schweppe_gm_psi", exc)
        return None


def mask_pin_csc_and_free_diag_native(
    a_indptr: np.ndarray,
    a_indices: np.ndarray,
    a_data: np.ndarray,
    pin_mask: np.ndarray,
    out_data: np.ndarray,
    cm_mask: Optional[np.ndarray] = None,
    free_diag: Optional[np.ndarray] = None,
) -> Optional[bool]:
    """调用单遍 C++17 核清零 CSC 钉住行并写出 ``out_data[:nnz]``，可选同步累加非约束自由列对角 ``free_diag``。

    成功时返回 ``has_non_c``（布尔值）；不可用或出错时返回 ``None`` 回退纯 NumPy 路径。
    """
    if not is_native_kernels_available() or _NATIVE_MOD is None:
        return None
    fn = getattr(_NATIVE_MOD, "mask_pin_csc_and_free_diag", None)
    if fn is None:
        return None
    try:
        if not _is_native_c_writable(out_data, np.float64):
            return None
        if free_diag is not None and not _is_native_c_writable(free_diag, np.float64):
            return None
        ip_c = (
            a_indptr
            if (isinstance(a_indptr, np.ndarray) and a_indptr.dtype in (np.int32, np.int64) and a_indptr.flags.c_contiguous and a_indptr.ndim == 1)
            else _as_contig_int_index(a_indptr)
        )
        idx_c = (
            a_indices
            if (isinstance(a_indices, np.ndarray) and a_indices.dtype in (np.int32, np.int64) and a_indices.flags.c_contiguous and a_indices.ndim == 1)
            else _as_contig_int_index(a_indices)
        )
        dat_c = (
            a_data
            if (isinstance(a_data, np.ndarray) and a_data.dtype == np.float64 and a_data.flags.c_contiguous and a_data.ndim == 1)
            else np.ascontiguousarray(a_data, dtype=np.float64).ravel()
        )
        pm_c = (
            pin_mask
            if (isinstance(pin_mask, np.ndarray) and pin_mask.dtype == np.bool_ and pin_mask.flags.c_contiguous and pin_mask.ndim == 1)
            else np.ascontiguousarray(pin_mask, dtype=np.bool_).ravel()
        )
        cm_c = None
        if cm_mask is not None and free_diag is not None:
            cm_c = (
                cm_mask
                if (isinstance(cm_mask, np.ndarray) and cm_mask.dtype == np.bool_ and cm_mask.flags.c_contiguous and cm_mask.ndim == 1)
                else np.ascontiguousarray(cm_mask, dtype=np.bool_).ravel()
            )
        has_non_c = bool(fn(ip_c, idx_c, dat_c, pm_c, cm_c, out_data, free_diag if cm_c is not None else None))
        return has_non_c
    except Exception as exc:
        _record_native_fallback("mask_pin_csc_and_free_diag", exc)
        return None


def scatter_2d_f_add_native(
    b_pack: np.ndarray,
    row_idx: np.ndarray,
    col_idx: np.ndarray,
    vals: np.ndarray,
) -> bool:
    """调用无 GIL C++17 核按序累加 ``b_pack[row_idx, col_idx] += vals``（0-ULP 替代 ``np.add.at``）。"""
    if not is_native_kernels_available() or _NATIVE_MOD is None:
        return False
    fn = getattr(_NATIVE_MOD, "scatter_2d_f_add", None)
    if fn is None:
        return False
    try:
        if (
            not isinstance(b_pack, np.ndarray)
            or b_pack.ndim != 2
            or b_pack.dtype != np.float64
            or b_pack.dtype.byteorder not in ("=", "|", "<" if np.little_endian else ">")
            or not b_pack.flags.writeable
        ):
            return False
        r_c = (
            row_idx
            if (isinstance(row_idx, np.ndarray) and row_idx.dtype in (np.int32, np.int64) and row_idx.flags.c_contiguous and row_idx.ndim == 1)
            else _as_contig_int_index(row_idx)
        )
        c_c = (
            col_idx
            if (isinstance(col_idx, np.ndarray) and col_idx.dtype in (np.int32, np.int64) and col_idx.flags.c_contiguous and col_idx.ndim == 1)
            else _as_contig_int_index(col_idx)
        )
        v_c = (
            vals
            if (isinstance(vals, np.ndarray) and vals.dtype == np.float64 and vals.flags.c_contiguous and vals.ndim == 1)
            else np.ascontiguousarray(vals, dtype=np.float64).ravel()
        )
        return bool(fn(b_pack, r_c, c_c, v_c))
    except Exception as exc:
        _record_native_fallback("scatter_2d_f_add", exc)
        return False


def scatter_weighted_rows_add_native(
    u_out: np.ndarray,
    y_pack: np.ndarray,
    dst_row: np.ndarray,
    src_row: np.ndarray,
    weights: np.ndarray,
) -> bool:
    """调用无 GIL C++17 核零分配按序累加 ``u_out[dst_row] += weights[:, None] * y_pack[src_row]``。"""
    if not is_native_kernels_available() or _NATIVE_MOD is None:
        return False
    fn = getattr(_NATIVE_MOD, "scatter_weighted_rows_add", None)
    if fn is None:
        return False
    try:
        native_bo = ("=", "|", "<" if np.little_endian else ">")
        if (
            not isinstance(u_out, np.ndarray)
            or u_out.ndim != 2
            or u_out.dtype != np.float64
            or u_out.dtype.byteorder not in native_bo
            or not u_out.flags.writeable
        ):
            return False
        if (
            not isinstance(y_pack, np.ndarray)
            or y_pack.ndim != 2
            or y_pack.dtype != np.float64
            or y_pack.dtype.byteorder not in native_bo
        ):
            y_use = np.ascontiguousarray(y_pack, dtype=np.float64)
        else:
            y_use = y_pack
        d_c = (
            dst_row
            if (isinstance(dst_row, np.ndarray) and dst_row.dtype in (np.int32, np.int64) and dst_row.flags.c_contiguous and dst_row.ndim == 1)
            else _as_contig_int_index(dst_row)
        )
        s_c = (
            src_row
            if (isinstance(src_row, np.ndarray) and src_row.dtype in (np.int32, np.int64) and src_row.flags.c_contiguous and src_row.ndim == 1)
            else _as_contig_int_index(src_row)
        )
        w_c = (
            weights
            if (isinstance(weights, np.ndarray) and weights.dtype == np.float64 and weights.flags.c_contiguous and weights.ndim == 1)
            else np.ascontiguousarray(weights, dtype=np.float64).ravel()
        )
        return bool(fn(u_out, y_use, d_c, s_c, w_c))
    except Exception as exc:
        _record_native_fallback("scatter_weighted_rows_add", exc)
        return False


def me_domain_consistent_damp_diag_native(
    d_m: np.ndarray,
    diag_full: np.ndarray,
    pot_starts: np.ndarray,
    pot_stops: np.ndarray,
    blk_starts: np.ndarray,
    blk_stops: np.ndarray,
    blk_owner_pot: np.ndarray,
    blk_pot_idx: np.ndarray,
    out_d: np.ndarray,
    out_pot_medians: np.ndarray,
    out_pot_has_pos: np.ndarray,
) -> bool:
    """调用无 GIL C++17 单遍核计算多能分域一致阻尼度量与各流体势能块中位数（0-ULP 替代万次 np.median）。"""
    if not is_native_kernels_available() or _NATIVE_MOD is None:
        return False
    fn = (
        _FN_ME_DOMAIN_CONSISTENT_DAMP_DIAG
        if (_NATIVE_MOD is _FN_BOUND_MOD)
        else getattr(_NATIVE_MOD, "me_domain_consistent_damp_diag", None)
    )
    if fn is None:
        return False
    try:
        if (
            not _is_native_c_writable(out_d, np.float64)
            or not _is_native_c_writable(out_pot_medians, np.float64)
            or not _is_native_c_writable(out_pot_has_pos, np.uint8)
        ):
            return False
        dm_c = (
            d_m
            if (isinstance(d_m, np.ndarray) and d_m.dtype == np.float64 and d_m.flags.c_contiguous and d_m.ndim == 1)
            else np.ascontiguousarray(d_m, dtype=np.float64).ravel()
        )
        dg_c = (
            diag_full
            if (isinstance(diag_full, np.ndarray) and diag_full.dtype == np.float64 and diag_full.flags.c_contiguous and diag_full.ndim == 1)
            else np.ascontiguousarray(diag_full, dtype=np.float64).ravel()
        )
        return bool(
            fn(
                dm_c,
                dg_c,
                pot_starts,
                pot_stops,
                blk_starts,
                blk_stops,
                blk_owner_pot,
                blk_pot_idx,
                out_d,
                out_pot_medians,
                out_pot_has_pos,
            )
        )
    except Exception as exc:
        _record_native_fallback("me_domain_consistent_damp_diag", exc)
        return False


def retract_pipe_flows_exact_native(
    pot: np.ndarray,
    ei: np.ndarray,
    ej: np.ndarray,
    c2: np.ndarray,
    q_s: float,
    out_q: np.ndarray,
    lo: Optional[np.ndarray] = None,
    hi: Optional[np.ndarray] = None,
) -> bool:
    """调用无 GIL C++17 单遍核执行无源管段光滑本构精确流形回拉（含可选盒约束原位钳位）。"""
    if not is_native_kernels_available() or _NATIVE_MOD is None:
        return False
    fn = (
        _FN_RETRACT_PIPE_FLOWS_EXACT
        if (_NATIVE_MOD is _FN_BOUND_MOD)
        else getattr(_NATIVE_MOD, "retract_pipe_flows_exact", None)
    )
    if fn is None:
        return False
    try:
        if not _is_native_c_writable(out_q, np.float64):
            return False
        pot_c = (
            pot
            if (isinstance(pot, np.ndarray) and pot.dtype == np.float64 and pot.flags.c_contiguous and pot.ndim == 1)
            else np.ascontiguousarray(pot, dtype=np.float64).ravel()
        )
        c2_c = (
            c2
            if (isinstance(c2, np.ndarray) and c2.dtype == np.float64 and c2.flags.c_contiguous and c2.ndim == 1)
            else np.ascontiguousarray(c2, dtype=np.float64).ravel()
        )
        ei_c = (
            ei
            if (isinstance(ei, np.ndarray) and ei.dtype in (np.int32, np.int64) and ei.flags.c_contiguous and ei.ndim == 1)
            else _as_contig_int_index(ei)
        )
        ej_c = (
            ej
            if (isinstance(ej, np.ndarray) and ej.dtype in (np.int32, np.int64) and ej.flags.c_contiguous and ej.ndim == 1)
            else _as_contig_int_index(ej)
        )
        lo_c = None
        hi_c = None
        if lo is not None and hi is not None:
            lo_c = (
                lo
                if (isinstance(lo, np.ndarray) and lo.dtype == np.float64 and lo.flags.c_contiguous and lo.ndim == 1)
                else np.ascontiguousarray(lo, dtype=np.float64).ravel()
            )
            hi_c = (
                hi
                if (isinstance(hi, np.ndarray) and hi.dtype == np.float64 and hi.flags.c_contiguous and hi.ndim == 1)
                else np.ascontiguousarray(hi, dtype=np.float64).ravel()
            )
        return bool(fn(pot_c, ei_c, ej_c, c2_c, float(q_s), lo_c, hi_c, out_q))
    except Exception as exc:
        _record_native_fallback("retract_pipe_flows_exact", exc)
        return False


def eval_ac_branch_current_complex_native(
    own: np.ndarray,
    other: np.ndarray,
    third: Optional[np.ndarray],
    y_self: np.ndarray,
    y_mutual: np.ndarray,
    y_third: Optional[np.ndarray],
    voltage_complex: np.ndarray,
    has_third: bool,
) -> Optional[np.ndarray]:
    """调用无 GIL C++17 单遍核计算 AC 支路/变压器复电流，消除 5-6 次巨型复数花式索引临时数组分配。"""
    if not is_native_kernels_available() or _NATIVE_MOD is None:
        return None
    fn = getattr(_NATIVE_MOD, "eval_ac_branch_current_complex", None)
    if fn is None:
        return None
    try:
        own_c = np.ascontiguousarray(own, dtype=np.int64)
        other_c = np.ascontiguousarray(other, dtype=np.int64)
        ys_c = np.ascontiguousarray(y_self, dtype=np.complex128)
        ym_c = np.ascontiguousarray(y_mutual, dtype=np.complex128)
        vc_c = (
            voltage_complex
            if (isinstance(voltage_complex, np.ndarray) and voltage_complex.dtype == np.complex128 and voltage_complex.flags.c_contiguous and voltage_complex.ndim == 1)
            else np.ascontiguousarray(voltage_complex, dtype=np.complex128).ravel()
        )
        third_c = np.ascontiguousarray(third, dtype=np.int64) if (has_third and third is not None) else None
        yt_c = np.ascontiguousarray(y_third, dtype=np.complex128) if (has_third and y_third is not None) else None
        out = np.empty(int(own_c.size), dtype=np.complex128)
        if fn(own_c, other_c, third_c, ys_c, ym_c, yt_c, vc_c, out, 1 if (has_third and third_c is not None and yt_c is not None) else 0):
            return out
        return None
    except Exception as exc:
        _record_native_fallback("eval_ac_branch_current_complex", exc)
        return None


def pack_fixed_width_cols_to_csc_native(
    rows_tuple: Tuple[np.ndarray, ...],
    vals_tuple: Tuple[np.ndarray, ...],
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """调用无 GIL C++17 栈上插入排序核将 1-6 元固定宽度列直接打包为规范有序 CSC 三数组（原位累加合并重复行号）。"""
    if not is_native_kernels_available() or _NATIVE_MOD is None:
        return None
    fn = (
        _FN_PACK_FIXED_WIDTH_COLS
        if (_NATIVE_MOD is _FN_BOUND_MOD)
        else getattr(_NATIVE_MOD, "pack_fixed_width_cols_to_csc", None)
    )
    if fn is None:
        return None
    try:
        w = len(rows_tuple)
        if w < 1 or w > 6 or len(vals_tuple) != w:
            return None
        r_contig = tuple(
            r if (isinstance(r, np.ndarray) and r.dtype in (np.int32, np.int64) and r.flags.c_contiguous and r.ndim == 1)
            else _as_contig_int_index(r)
            for r in rows_tuple
        )
        v_contig = tuple(
            v if (isinstance(v, np.ndarray) and v.dtype == np.float64 and v.flags.c_contiguous and v.ndim == 1)
            else np.ascontiguousarray(v, dtype=np.float64).ravel()
            for v in vals_tuple
        )
        m = int(r_contig[0].size)
        indptr = np.empty(m + 1, dtype=np.int32)
        indices = np.empty(m * w, dtype=np.int32)
        data = np.empty(m * w, dtype=np.float64)
        nnz = int(fn(r_contig, v_contig, indptr, indices, data))
        if nnz < 0:
            return None
        return data[:nnz], indices[:nnz], indptr
    except Exception as exc:
        _record_native_fallback("pack_fixed_width_cols_to_csc", exc)
        return None


def upper_csr_to_sym_csc_map_native(
    n: int,
    ia: np.ndarray,
    ja: np.ndarray,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """调用无 GIL C++17 两遍核构建上三角 CSR 到规范对称 CSC 的固定索引映射 ``(sym_indptr, sym_indices, sym_src_pos)``。

    映射结果每列行号天然严格升序且无重复；后续仅需 ``a[sym_src_pos]`` 即可 0-ULP 零转置还原对称 CSC。
    """
    if not is_native_kernels_available() or _NATIVE_MOD is None:
        return None
    fn = (
        _FN_UPPER_CSR_TO_SYM_CSC_MAP
        if (_NATIVE_MOD is _FN_BOUND_MOD)
        else getattr(_NATIVE_MOD, "upper_csr_to_sym_csc_map", None)
    )
    if fn is None:
        return None
    try:
        n_int = int(n)
        if n_int < 0:
            return None
        ia_c = (
            ia
            if (isinstance(ia, np.ndarray) and ia.dtype in (np.int32, np.int64) and ia.flags.c_contiguous and ia.ndim == 1)
            else _as_contig_int_index(ia)
        )
        ja_c = (
            ja
            if (isinstance(ja, np.ndarray) and ja.dtype in (np.int32, np.int64) and ja.flags.c_contiguous and ja.ndim == 1)
            else _as_contig_int_index(ja)
        )
        if ia_c.size < n_int + 1:
            return None
        upper_nnz = int(ia_c[n_int])
        if upper_nnz < 0 or upper_nnz > int(ja_c.size) or upper_nnz * 2 > 2147483647:
            return None
        max_sym_nnz = upper_nnz * 2
        sym_indptr = np.empty(n_int + 1, dtype=np.int32)
        sym_indices = np.empty(max_sym_nnz, dtype=np.int32)
        sym_src_pos = np.empty(max_sym_nnz, dtype=np.int64)
        total_nnz = int(fn(n_int, ia_c, ja_c, sym_indptr, sym_indices, sym_src_pos))
        if total_nnz < 0:
            return None
        return (
            sym_indptr,
            np.ascontiguousarray(sym_indices[:total_nnz]),
            np.ascontiguousarray(sym_src_pos[:total_nnz]),
        )
    except Exception as exc:
        _record_native_fallback("upper_csr_to_sym_csc_map", exc)
        return None


def upper_csr_from_symmetric_csr_native(
    n: int,
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    *,
    sorted_rows: bool = True,
    return_aux: bool = True,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]]:
    """调用无 GIL C++17 单遍核从对称 CSR 直接抽取上三角 CSR ``(ia, ja, a, upper_mask, sup_keys)``。"""
    if not is_native_kernels_available() or _NATIVE_MOD is None:
        return None
    fn = (
        _FN_UPPER_CSR_FROM_SYM_CSR
        if (_NATIVE_MOD is _FN_BOUND_MOD)
        else getattr(_NATIVE_MOD, "upper_csr_from_symmetric_csr", None)
    )
    if fn is None:
        return None
    try:
        n_int = int(n)
        if n_int < 0:
            return None
        ip_c = _as_contig_int_index(indptr)
        idx_c = _as_contig_int_index(indices)
        dat_c = _as_contig_f64(data)
        if ip_c.size < n_int + 1:
            return None
        nnz = int(ip_c[n_int]) if n_int > 0 else 0
        if nnz < 0 or nnz > idx_c.size or nnz > dat_c.size:
            return None
        # 上三角非零数最多为 nnz（当全对角或仅上三角时），直接按上限分配后按 u_nnz 视图切片
        max_u = nnz
        out_ia = np.empty(n_int + 1, dtype=np.int32)
        out_ja = np.empty(max_u, dtype=np.int32)
        out_a = np.empty(max_u, dtype=np.float64)
        out_mask = np.empty(nnz, dtype=np.bool_) if return_aux else None
        out_keys = np.empty(max_u, dtype=np.int64) if return_aux else None
        u_nnz = int(
            fn(
                n_int,
                ip_c,
                idx_c,
                dat_c,
                out_ia,
                out_ja,
                out_a,
                out_mask,
                out_keys,
                1 if sorted_rows else 0,
            )
        )
        if u_nnz < 0:
            return None
        ja_res = out_ja[:u_nnz] if u_nnz == max_u else np.ascontiguousarray(out_ja[:u_nnz])
        a_res = out_a[:u_nnz] if u_nnz == max_u else np.ascontiguousarray(out_a[:u_nnz])
        if return_aux:
            keys_res = out_keys[:u_nnz] if u_nnz == max_u else np.ascontiguousarray(out_keys[:u_nnz])
            return out_ia, ja_res, a_res, out_mask, keys_res
        return out_ia, ja_res, a_res, None, None
    except Exception as exc:
        _record_native_fallback("upper_csr_from_symmetric_csr", exc)
        return None


def csr_col_sq_sum_native(
    n_rows: int,
    n_cols: int,
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    row_weights: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:
    """调用无 GIL C++17 单遍核按行升序计算 CSR 逐列（可选行加权）平方和，严格 0-ULP。"""
    if not is_native_kernels_available() or _NATIVE_MOD is None:
        return None
    fn = (
        _FN_CSR_COL_SQ_SUM
        if (_NATIVE_MOD is _FN_BOUND_MOD)
        else getattr(_NATIVE_MOD, "csr_col_sq_sum", None)
    )
    if fn is None:
        return None
    try:
        nr = int(n_rows)
        nc = int(n_cols)
        if nr < 0 or nc < 0:
            return None
        out = np.empty(nc, dtype=np.float64)
        rw_c = None if row_weights is None else _as_contig_f64(row_weights)
        if fn(nr, nc, _as_contig_int_index(indptr), _as_contig_int_index(indices), _as_contig_f64(data), rw_c, out):
            return out
        return None
    except Exception as exc:
        _record_native_fallback("csr_col_sq_sum", exc)
        return None


def stable_bucket_partition_native(
    valid_idx: np.ndarray,
    keys: np.ndarray,
    *,
    max_span: int = 65536,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """调用无 GIL C++17 O(M+K) 稳定计数分桶核，返回 ``(b_sorted_idx, uniq_b, b_starts)``。"""
    if not is_native_kernels_available() or _NATIVE_MOD is None:
        return None
    fn = (
        _FN_STABLE_BUCKET_PARTITION
        if (_NATIVE_MOD is _FN_BOUND_MOD)
        else getattr(_NATIVE_MOD, "stable_bucket_partition", None)
    )
    if fn is None:
        return None
    try:
        idx_c = _as_contig_int_index(valid_idx)
        k_c = (
            keys
            if (isinstance(keys, np.ndarray) and keys.ndim == 1 and keys.dtype == np.int64 and keys.flags.c_contiguous and keys.dtype.isnative)
            else np.ascontiguousarray(keys, dtype=np.int64).ravel()
        )
        m = int(k_c.size)
        if idx_c.size != m:
            return None
        if m == 0:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
        cap = min(m, int(max_span))
        out_idx = np.empty(m, dtype=np.int64)
        out_uniq = np.empty(cap, dtype=np.int64)
        out_starts = np.empty(cap, dtype=np.int64)
        n_uniq = int(fn(idx_c, k_c, out_idx, out_uniq, out_starts, int(max_span)))
        if n_uniq < 0:
            return None
        return out_idx, out_uniq[:n_uniq].copy(), out_starts[:n_uniq].copy()
    except Exception as exc:
        _record_native_fallback("stable_bucket_partition", exc)
        return None


def scale_data_by_indices_native(
    indices: np.ndarray,
    data: np.ndarray,
    scale: np.ndarray,
    out: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:
    """调用无 GIL C++17 单遍核执行 ``out[k] = data[k] * scale[indices[k]]``，免花式索引临时数组。"""
    if not is_native_kernels_available() or _NATIVE_MOD is None:
        return None
    fn = (
        _FN_SCALE_DATA_BY_INDICES
        if (_NATIVE_MOD is _FN_BOUND_MOD)
        else getattr(_NATIVE_MOD, "scale_data_by_indices", None)
    )
    if fn is None:
        return None
    try:
        idx_c = _as_contig_int_index(indices)
        dat_c = _as_contig_f64(data)
        sc_c = _as_contig_f64(scale)
        nnz = int(idx_c.size)
        if dat_c.size < nnz:
            return None
        if out is None:
            out_arr = np.empty(nnz, dtype=np.float64)
        else:
            if not _is_native_c_writable(out, np.float64) or out.size < nnz:
                return None
            out_arr = out
        if fn(idx_c, dat_c, sc_c, out_arr):
            return out_arr
        return None
    except Exception as exc:
        _record_native_fallback("scale_data_by_indices", exc)
        return None
