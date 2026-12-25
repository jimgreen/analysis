"""跨平台（Windows / Linux，Intel / AMD x86_64）Intel MKL PARDISO 纯 ctypes 稀疏正定求解后端。

设计目标：
1. 零自编译依赖：运行时按平台自动探测 ``mkl_rt`` 动态库（支持 conda 与 ``pip install mkl``）。
2. 全架构与非 Intel CPU 兼容护栏：
   - 非 ``x86_64 / AMD64`` 架构（如 ARM64）直接跳过加载，零报错回退 CHOLMOD / SciPy；
   - 检测 CPU 厂商与 MKL 版本号：对于非 Intel CPU（如 AMD ``AuthenticAMD``），仅在 oneMKL >= 2021
     （已移除旧版 SSE2 降级陷阱，原生支持 AMD AVX2 / AVX-512）时自动启用；旧版 MKL 自动回退 CHOLMOD；
   - 首次加载强制执行 5x5 对称正定矩阵全流程冒烟验证（``phase 11 -> 22 -> 33 -> 331 -> -1``），
     校验线性解与半边前代杠杆恒等式误差 ``< 1e-11``，失败则永久静默降级。
3. 线程治理：默认使用物理核数 ``min(8, max(2, cpu_count // 2))``，支持 ``SE_MKL_NUM_THREADS``
   与 ``SE_LINEAR_SOLVER=auto|pardiso|cholmod|scipy`` 显式控制。
"""

from __future__ import annotations

import atexit
import ctypes
import os
import platform
import sys
import threading
import zlib
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.sparse import csc_matrix as SP_CSC_MATRIX
from scipy.sparse import csr_matrix as SP_CSR_MATRIX
from scipy.sparse import eye as SP_EYE
from scipy.sparse import triu as SP_TRIU

try:
    from sksparse.cholmod import analyze as CHOLMOD_ANALYZE
    from sksparse.cholmod import analyze_AAt as CHOLMOD_ANALYZE_AAT
    from sksparse.cholmod import cholesky as CHOLMOD_CHOLESKY
    from sksparse.cholmod import cholesky_AAt as CHOLMOD_CHOLESKY_AAT
except Exception:
    CHOLMOD_ANALYZE = None
    CHOLMOD_ANALYZE_AAT = None
    CHOLMOD_CHOLESKY = None
    CHOLMOD_CHOLESKY_AAT = None


try:
    from .native_kernels import (
        add_csc_vvt_to_upper_csr_native as NATIVE_ADD_CSC_VVT_TO_UPPER_CSR,
        assemble_aat_upper_csr_native as NATIVE_ASSEMBLE_AAT_UPPER_CSR,
        build_csc_transpose_map_native as NATIVE_BUILD_CSC_TRANSPOSE_MAP,
        check_finite_and_extract_diag_native as NATIVE_CHECK_FINITE_AND_EXTRACT_DIAG,
        is_native_kernels_available as IS_NATIVE_KERNELS_AVAILABLE,
        upper_csr_from_symmetric_csr_native as NATIVE_UPPER_CSR_FROM_SYM_CSR,
        upper_csr_to_sym_csc_map_native as NATIVE_UPPER_CSR_TO_SYM_CSC_MAP,
    )
except Exception:
    NATIVE_ADD_CSC_VVT_TO_UPPER_CSR = None
    NATIVE_ASSEMBLE_AAT_UPPER_CSR = None
    NATIVE_BUILD_CSC_TRANSPOSE_MAP = None
    NATIVE_CHECK_FINITE_AND_EXTRACT_DIAG = None
    IS_NATIVE_KERNELS_AVAILABLE = lambda: False  # noqa: E731
    NATIVE_UPPER_CSR_FROM_SYM_CSR = None
    NATIVE_UPPER_CSR_TO_SYM_CSC_MAP = None


_PARDISO_SYMBOLIC_POOL_LOCK = threading.Lock()
_PARDISO_SYMBOLIC_POOL: "OrderedDict[Tuple[int, int, bool, int, int], List[dict]]" = OrderedDict()
_PARDISO_SYMBOLIC_POOL_MAX_TOTAL = 12
_PARDISO_SYMBOLIC_POOL_MIN_N = 500
_PARDISO_SYMBOLIC_POOL_TOTAL = 0
_PARDISO_SYMBOLIC_POOL_STATS: Dict[str, int] = {"hits": 0, "puts": 0, "evicts": 0}


def _symbolic_pool_key(n: int, ia: np.ndarray, ja: np.ndarray, two_level_active: bool) -> Tuple[int, int, bool, int, int]:
    """基于 (n, nnz, two_level, crc32(ia), crc32(ja)) 构造高速无碰撞粗键（取出前仍经 array_equal 严格验证）。"""
    return (
        int(n),
        int(ja.size),
        bool(two_level_active),
        zlib.crc32(memoryview(ia)) & 0xFFFFFFFF,
        zlib.crc32(memoryview(ja)) & 0xFFFFFFFF,
    )


def _destroy_symbolic_payload(payload: dict) -> int:
    """安全调用 MKL PARDISO phase=-1 释放被淘汰或进程退出时的符号句柄内存；返回 MKL 错误码（0 表示成功）。"""
    pardiso_fn = payload.get("pardiso")
    pt = payload.get("pt")
    iparm = payload.get("iparm")
    ia = payload.get("ia")
    ja = payload.get("ja")
    perm = payload.get("perm")
    n = int(payload.get("n", 0))
    if pardiso_fn is None or pt is None or iparm is None or ia is None or ja is None or perm is None or n <= 0:
        return 0
    try:
        dummy = np.zeros(1, dtype=np.float64)
        maxfct = ctypes.c_int32(1)
        mnum = ctypes.c_int32(1)
        mtype = ctypes.c_int32(2)
        phase = ctypes.c_int32(-1)
        n_c = ctypes.c_int32(n)
        nrhs_c = ctypes.c_int32(1)
        msglvl = ctypes.c_int32(0)
        err = ctypes.c_int32(0)
        pardiso_fn(
            pt.ctypes.data_as(_C_VOID_P),
            ctypes.byref(maxfct),
            ctypes.byref(mnum),
            ctypes.byref(mtype),
            ctypes.byref(phase),
            ctypes.byref(n_c),
            dummy.ctypes.data_as(_C_DBL_P),
            ia.ctypes.data_as(_C_INT32_P),
            ja.ctypes.data_as(_C_INT32_P),
            perm.ctypes.data_as(_C_INT32_P),
            ctypes.byref(nrhs_c),
            iparm.ctypes.data_as(_C_INT32_P),
            ctypes.byref(msglvl),
            dummy.ctypes.data_as(_C_DBL_P),
            dummy.ctypes.data_as(_C_DBL_P),
            ctypes.byref(err),
        )
        pt.fill(0)
        payload["cholmod_symbolic_factor"] = None
        return int(err.value)
    except Exception:
        return -999


def _acquire_pardiso_symbolic_payload(
    n: int,
    ia: np.ndarray,
    ja: np.ndarray,
    two_level_active: bool,
) -> Optional[dict]:
    """从进程级 LRU 空闲句柄池原子借出严格匹配 (n, ia, ja, two_level_active) 的已分析符号句柄。"""
    global _PARDISO_SYMBOLIC_POOL_TOTAL
    if n < _PARDISO_SYMBOLIC_POOL_MIN_N or sys.is_finalizing():
        return None
    key = _symbolic_pool_key(n, ia, ja, two_level_active)
    with _PARDISO_SYMBOLIC_POOL_LOCK:
        bucket = _PARDISO_SYMBOLIC_POOL.get(key)
        if not bucket:
            return None
        for idx in range(len(bucket) - 1, -1, -1):
            cand = bucket[idx]
            if (
                cand["n"] == n
                and cand["two_level_active"] == two_level_active
                and np.array_equal(cand["ia"], ia)
                and np.array_equal(cand["ja"], ja)
            ):
                payload = bucket.pop(idx)
                _PARDISO_SYMBOLIC_POOL_TOTAL -= 1
                _PARDISO_SYMBOLIC_POOL_STATS["hits"] += 1
                if not bucket:
                    _PARDISO_SYMBOLIC_POOL.pop(key, None)
                else:
                    _PARDISO_SYMBOLIC_POOL.move_to_end(key)
                return payload
    return None


def _release_pardiso_symbolic_payload(payload: dict) -> bool:
    """将洁净无外部引用的 PARDISO 符号分析句柄归还进程级 LRU 池；超限时淘汰最旧条目并销毁。"""
    global _PARDISO_SYMBOLIC_POOL_TOTAL
    if sys.is_finalizing() or int(payload.get("n", 0)) < _PARDISO_SYMBOLIC_POOL_MIN_N:
        return False
    key = _symbolic_pool_key(
        int(payload["n"]),
        payload["ia"],
        payload["ja"],
        bool(payload["two_level_active"]),
    )
    evicted: List[dict] = []
    with _PARDISO_SYMBOLIC_POOL_LOCK:
        while _PARDISO_SYMBOLIC_POOL_TOTAL >= _PARDISO_SYMBOLIC_POOL_MAX_TOTAL and _PARDISO_SYMBOLIC_POOL:
            old_key, old_bucket = next(iter(_PARDISO_SYMBOLIC_POOL.items()))
            if old_bucket:
                evicted.append(old_bucket.pop(0))
                _PARDISO_SYMBOLIC_POOL_TOTAL -= 1
                _PARDISO_SYMBOLIC_POOL_STATS["evicts"] += 1
            if not old_bucket:
                _PARDISO_SYMBOLIC_POOL.pop(old_key, None)
        bucket = _PARDISO_SYMBOLIC_POOL.get(key)
        if bucket is None:
            _PARDISO_SYMBOLIC_POOL[key] = [payload]
        else:
            bucket.append(payload)
            _PARDISO_SYMBOLIC_POOL.move_to_end(key)
        _PARDISO_SYMBOLIC_POOL_TOTAL += 1
        _PARDISO_SYMBOLIC_POOL_STATS["puts"] += 1
    for ev in evicted:
        _destroy_symbolic_payload(ev)
    return True


_CHOLMOD_SYMBOLIC_CACHE_LOCK = threading.RLock()
_CHOLMOD_SYMBOLIC_CACHE: "OrderedDict[Tuple[int, int, str, int, int], List[dict]]" = OrderedDict()
_CHOLMOD_SYMBOLIC_CACHE_MAX = 16
_CHOLMOD_SYMBOLIC_CACHE_TOTAL = 0
_CHOLMOD_SYMBOLIC_CACHE_STATS: Dict[str, int] = {"hits": 0, "puts": 0, "evicts": 0}


def _cholmod_symbolic_cache_key(
    n: int,
    ia: np.ndarray,
    ja: np.ndarray,
    ordering_method: str,
) -> Tuple[int, int, str, int, int]:
    """生成进程级只读 CHOLMOD 符号分析缓存指纹键（实际命中仍以 ia/ja array_equal 严格校验）。"""
    return (
        int(n),
        int(ia[-1]) if ia.size else 0,
        str(ordering_method),
        zlib.crc32(memoryview(ia)) & 0xFFFFFFFF,
        zlib.crc32(memoryview(ja)) & 0xFFFFFFFF,
    )


def _lookup_cholmod_symbolic_cache(
    n: int,
    ia: np.ndarray,
    ja: np.ndarray,
    ordering_method: str,
) -> Tuple[Any, Any]:
    """按严格 (n, ia, ja, ordering_method) 匹配查找进程级只读 CHOLMOD 符号因子与对称 CSC 映射。"""
    if n <= 0 or sys.is_finalizing():
        return None, None
    key = _cholmod_symbolic_cache_key(n, ia, ja, ordering_method)
    with _CHOLMOD_SYMBOLIC_CACHE_LOCK:
        bucket = _CHOLMOD_SYMBOLIC_CACHE.get(key)
        if not bucket:
            return None, None
        for entry in bucket:
            if (
                entry["n"] == n
                and entry["ordering"] == str(ordering_method)
                and np.array_equal(entry["ia"], ia)
                and np.array_equal(entry["ja"], ja)
            ):
                _CHOLMOD_SYMBOLIC_CACHE.move_to_end(key)
                _CHOLMOD_SYMBOLIC_CACHE_STATS["hits"] += 1
                return entry["sym_fac"], entry["sym_csc_map"]
    return None, None


def _store_cholmod_symbolic_cache(
    n: int,
    ia: np.ndarray,
    ja: np.ndarray,
    ordering_method: str,
    sym_fac: Any,
    sym_csc_map: Any,
) -> None:
    """将支持独立 copy() 的只读 CHOLMOD 符号因子与对称 CSC 映射存入进程级 LRU 缓存（严禁存入不可拷贝因子）。"""
    global _CHOLMOD_SYMBOLIC_CACHE_TOTAL
    if n <= 0 or sym_fac is None or sys.is_finalizing() or not hasattr(sym_fac, "copy"):
        return
    ord_s = str(ordering_method)
    key = _cholmod_symbolic_cache_key(n, ia, ja, ord_s)
    ia_snap = np.array(ia, dtype=np.int32, copy=True)
    ja_snap = np.array(ja, dtype=np.int32, copy=True)
    ia_snap.setflags(write=False)
    ja_snap.setflags(write=False)
    with _CHOLMOD_SYMBOLIC_CACHE_LOCK:
        bucket = _CHOLMOD_SYMBOLIC_CACHE.get(key)
        if bucket is not None:
            for entry in bucket:
                if (
                    entry["n"] == n
                    and entry["ordering"] == ord_s
                    and np.array_equal(entry["ia"], ia_snap)
                    and np.array_equal(entry["ja"], ja_snap)
                ):
                    entry["sym_fac"] = sym_fac
                    if sym_csc_map is not None:
                        entry["sym_csc_map"] = sym_csc_map
                    _CHOLMOD_SYMBOLIC_CACHE.move_to_end(key)
                    return
        while _CHOLMOD_SYMBOLIC_CACHE_TOTAL >= _CHOLMOD_SYMBOLIC_CACHE_MAX and _CHOLMOD_SYMBOLIC_CACHE:
            old_key, old_bucket = next(iter(_CHOLMOD_SYMBOLIC_CACHE.items()))
            if old_bucket:
                old_bucket.pop(0)
                _CHOLMOD_SYMBOLIC_CACHE_TOTAL -= 1
                _CHOLMOD_SYMBOLIC_CACHE_STATS["evicts"] += 1
            if not old_bucket:
                _CHOLMOD_SYMBOLIC_CACHE.pop(old_key, None)
        entry_new = {
            "n": int(n),
            "ordering": ord_s,
            "ia": ia_snap,
            "ja": ja_snap,
            "sym_fac": sym_fac,
            "sym_csc_map": sym_csc_map,
        }
        if bucket is None:
            _CHOLMOD_SYMBOLIC_CACHE[key] = [entry_new]
        else:
            bucket.append(entry_new)
            _CHOLMOD_SYMBOLIC_CACHE.move_to_end(key)
        _CHOLMOD_SYMBOLIC_CACHE_TOTAL += 1
        _CHOLMOD_SYMBOLIC_CACHE_STATS["puts"] += 1


def get_cholmod_symbolic_cache_stats() -> Dict[str, int]:
    """返回进程级只读 CHOLMOD 符号缓存的命中/存入/淘汰与当前驻留条目数。"""
    with _CHOLMOD_SYMBOLIC_CACHE_LOCK:
        out = dict(_CHOLMOD_SYMBOLIC_CACHE_STATS)
        out["size"] = int(_CHOLMOD_SYMBOLIC_CACHE_TOTAL)
        return out


def clear_pardiso_symbolic_pool() -> None:
    """清空进程级 PARDISO 符号句柄池及只读 CHOLMOD 符号缓存，释放全部底层 C 内存。"""
    global _PARDISO_SYMBOLIC_POOL_TOTAL, _CHOLMOD_SYMBOLIC_CACHE_TOTAL
    to_free: List[dict] = []
    with _PARDISO_SYMBOLIC_POOL_LOCK:
        for bucket in _PARDISO_SYMBOLIC_POOL.values():
            to_free.extend(bucket)
        _PARDISO_SYMBOLIC_POOL.clear()
        _PARDISO_SYMBOLIC_POOL_TOTAL = 0
    with _CHOLMOD_SYMBOLIC_CACHE_LOCK:
        _CHOLMOD_SYMBOLIC_CACHE.clear()
        _CHOLMOD_SYMBOLIC_CACHE_TOTAL = 0
    for payload in to_free:
        _destroy_symbolic_payload(payload)


def get_pardiso_symbolic_pool_stats() -> Dict[str, int]:
    """返回进程级 PARDISO 符号句柄池的命中/归还/淘汰与当前驻留计数。"""
    with _PARDISO_SYMBOLIC_POOL_LOCK:
        out = dict(_PARDISO_SYMBOLIC_POOL_STATS)
        out["size"] = int(_PARDISO_SYMBOLIC_POOL_TOTAL)
        return out


atexit.register(clear_pardiso_symbolic_pool)


def _build_canonical_csc_local(
    data: np.ndarray,
    indices: np.ndarray,
    indptr: np.ndarray,
    n: int,
) -> SP_CSC_MATRIX:
    """已知 (data, indices, indptr) 为规范有序对称 CSC 时零校验快速构造 csc_matrix。"""
    mat = SP_CSC_MATRIX.__new__(SP_CSC_MATRIX)
    mat._shape = (int(n), int(n))
    mat.maxprint = 50
    mat.data = data
    mat.indices = indices
    mat.indptr = indptr
    mat._has_sorted_indices = True
    mat._has_canonical_format = True
    return mat


_C_INT32_P = ctypes.POINTER(ctypes.c_int32)
_C_DBL_P = ctypes.POINTER(ctypes.c_double)
_C_VOID_P = ctypes.c_void_p


class _MKLVersion(ctypes.Structure):
    _fields_ = [
        ("MajorVersion", ctypes.c_int),
        ("MinorVersion", ctypes.c_int),
        ("UpdateVersion", ctypes.c_int),
        ("ProductStatus", ctypes.c_char_p),
        ("Build", ctypes.c_char_p),
        ("Processor", ctypes.c_char_p),
        ("Platform", ctypes.c_char_p),
    ]


_MKL_PROBE_DONE = False
_MKL_PROBE_PREF: Optional[str] = None
_MKL_PROBE_LOCK = threading.RLock()
_MKL_TLS = threading.local()
_MKL_LIB = None
_MKL_PARDISO_FN = None
_MKL_SET_THREADS_LOCAL_FN = None
_MKL_BASE_THREADS = 1
_MKL_CLASSIC_THREADS = 1
_MKL_INFO: dict = {
    "available": False,
    "reason": "unprobed",
    "library_path": None,
    "mkl_major": 0,
    "mkl_minor": 0,
    "cpu_vendor": "",
    "arch": "",
    "threads": 0,
}
_DLL_DIR_HANDLES: Dict[str, object] = {}

_ENV_REF = os.environ
_ENV_DATA = getattr(_ENV_REF, "_data", None)
_ENV_TWO_LEVEL_KEY = (
    _ENV_REF.encodekey("SE_PARDISO_TWO_LEVEL")
    if (_ENV_DATA is not None and hasattr(_ENV_REF, "encodekey"))
    else None
)
_ENV_LINEAR_SOLVER_KEY = (
    _ENV_REF.encodekey("SE_LINEAR_SOLVER")
    if (_ENV_DATA is not None and hasattr(_ENV_REF, "encodekey"))
    else None
)
_ENV_SUPERSET_KEY = (
    _ENV_REF.encodekey("SE_PARDISO_SUPERSET_REUSE")
    if (_ENV_DATA is not None and hasattr(_ENV_REF, "encodekey"))
    else None
)


def get_pardiso_two_level_mode() -> str:
    """读取环境变量 ``SE_PARDISO_TWO_LEVEL``，返回 ``auto`` / ``on`` / ``off``。

    - ``auto``（默认）：仅对调用方显式请求且维数 ``n >= 2000`` 的电侧大网启用 Intel oneMKL 两级分解 ``iparm[23]=10``；
    - ``on``：对所有 ``n >= 2000`` 的对称正定矩阵启用；
    - ``off``：强制关闭两级分解，回退传统 ``iparm[23]=0``。
    """
    if _ENV_TWO_LEVEL_KEY is not None and os.environ is _ENV_REF and _ENV_TWO_LEVEL_KEY not in _ENV_DATA:
        return "auto"
    raw = os.environ.get("SE_PARDISO_TWO_LEVEL")
    if not raw:
        return "auto"
    val = str(raw).strip().lower()
    if val in ("on", "1", "true", "yes"):
        return "on"
    if val in ("off", "0", "false", "no"):
        return "off"
    return "auto"


def _resolve_pardiso_two_level(n: int, requested: bool) -> bool:
    """判定指定矩阵维数与调用请求下是否激活 Intel oneMKL 两级分解/回代（``iparm[23]=10``）。"""
    if int(n) < 2000:
        return False
    mode = get_pardiso_two_level_mode()
    if mode == "off":
        return False
    if mode == "on":
        return True
    return bool(requested)


def get_linear_solver_preference() -> str:
    """读取环境变量 ``SE_LINEAR_SOLVER``，返回 ``auto`` / ``pardiso`` / ``cholmod`` / ``scipy``。"""
    if _ENV_LINEAR_SOLVER_KEY is not None and os.environ is _ENV_REF and _ENV_LINEAR_SOLVER_KEY not in _ENV_DATA:
        return "auto"
    raw = os.environ.get("SE_LINEAR_SOLVER")
    if not raw:
        return "auto"
    val = str(raw).strip().lower()
    if val in ("auto", "pardiso", "mkl", "cholmod", "scipy"):
        return "pardiso" if val == "mkl" else val
    return "auto"


def _detect_cpu_arch() -> str:
    return str(platform.machine() or "").strip().lower()


def _is_x86_64_arch(arch: Optional[str] = None) -> bool:
    a = _detect_cpu_arch() if arch is None else str(arch).strip().lower()
    return a in ("x86_64", "amd64", "x64")


def _detect_cpu_vendor() -> str:
    """轻量探测 CPU 厂商标识（用于识别 Intel / AMD），不引入外部依赖。"""
    if sys.platform == "win32":
        ident = str(os.environ.get("PROCESSOR_IDENTIFIER", "") or "")
        if "GenuineIntel" in ident or "Intel" in ident:
            return "GenuineIntel"
        if "AuthenticAMD" in ident or "AMD" in ident:
            return "AuthenticAMD"
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                vendor, _ = winreg.QueryValueEx(key, "VendorIdentifier")
                return str(vendor or "").strip()
        except Exception:
            return ident.strip()
    else:
        try:
            with open("/proc/cpuinfo", "r", encoding="utf-8", errors="ignore") as fp:
                for line in fp:
                    if line.lower().startswith("vendor_id"):
                        parts = line.split(":", 1)
                        if len(parts) == 2:
                            return parts[1].strip()
        except Exception:
            pass
    return str(platform.processor() or "").strip()


def _should_allow_mkl_on_cpu(
    *,
    arch: str,
    cpu_vendor: str,
    mkl_major: int,
    preference: str = "auto",
) -> Tuple[bool, str]:
    """根据架构、CPU 厂商、MKL 主版本与用户偏好判断是否启用 MKL PARDISO。"""
    if preference in ("cholmod", "scipy"):
        return False, f"disabled_by_env:{preference}"
    if not _is_x86_64_arch(arch):
        return False, f"unsupported_arch:{arch}"
    vendor_l = str(cpu_vendor or "").lower()
    is_amd_or_non_intel = ("amd" in vendor_l) or (bool(vendor_l) and ("intel" not in vendor_l))
    if is_amd_or_non_intel and preference == "auto" and 0 < int(mkl_major) < 2021:
        # 旧版 MKL (< 2021) 在非 Intel CPU 上存在历史 SSE2 降级问题，自动模式安全回退 CHOLMOD
        return False, f"legacy_mkl_on_non_intel:{cpu_vendor}:mkl_{mkl_major}"
    return True, "ok"


def _candidate_mkl_directories() -> List[Path]:
    dirs: List[Path] = []
    seen: set = set()

    def _add(p: Optional[Path]) -> None:
        if p is None:
            return
        try:
            rp = p.resolve()
        except Exception:
            rp = p
        key = str(rp).lower() if sys.platform == "win32" else str(rp)
        if key not in seen and rp.is_dir():
            seen.add(key)
            dirs.append(rp)

    env_prefixes = [
        os.environ.get("CONDA_PREFIX"),
        os.environ.get("MKLROOT"),
        sys.prefix,
        sys.base_prefix,
    ]
    sub_dirs = ("Library/bin", "bin", "DLLs") if sys.platform == "win32" else ("lib", "lib64", "lib/intel64")
    for pref in env_prefixes:
        if not pref:
            continue
        base = Path(pref)
        for sub in sub_dirs:
            _add(base / sub)

    # pip install mkl 在虚拟环境 / site-packages 中的常见布局
    for sp in list(sys.path):
        if not sp:
            continue
        sp_path = Path(sp)
        if sp_path.name == "site-packages":
            if sys.platform == "win32":
                _add(sp_path.parent.parent / "Library" / "bin")
                _add(sp_path / "mkl" / "lib")
            else:
                _add(sp_path.parent.parent / "lib")
                _add(sp_path / "mkl" / "lib")
    return dirs


def _load_mkl_rt_library() -> Tuple[Optional[ctypes.CDLL], Optional[str]]:
    if sys.platform == "win32":
        lib_names = ("mkl_rt.3.dll", "mkl_rt.2.dll", "mkl_rt.dll")
    elif sys.platform.startswith("linux"):
        lib_names = ("libmkl_rt.so.2", "libmkl_rt.so", "libmkl_rt.so.1")
    elif sys.platform == "darwin":
        lib_names = ("libmkl_rt.2.dylib", "libmkl_rt.dylib")
    else:
        return None, None

    cand_dirs = _candidate_mkl_directories()
    # 先在已知目录按精确路径加载（避免依赖全局 PATH / LD_LIBRARY_PATH）
    for d in cand_dirs:
        d_key = str(d)
        for name in lib_names:
            full_path = d / name
            if not full_path.is_file():
                continue
            added_handle = None
            try:
                if sys.platform == "win32" and hasattr(os, "add_dll_directory") and d_key not in _DLL_DIR_HANDLES:
                    try:
                        added_handle = os.add_dll_directory(d_key)
                    except Exception:
                        added_handle = None
                lib = ctypes.CDLL(str(full_path))
                if hasattr(lib, "pardiso"):
                    if added_handle is not None:
                        _DLL_DIR_HANDLES[d_key] = added_handle
                    return lib, str(full_path)
            except Exception:
                pass
            if added_handle is not None:
                try:
                    added_handle.close()
                except Exception:
                    pass
                continue

    # 再尝试系统默认动态库搜索路径
    for name in lib_names:
        try:
            lib = ctypes.CDLL(name)
            if hasattr(lib, "pardiso"):
                return lib, name
        except Exception:
            continue
    return None, None


# oneMKL 条件数值可复现（CNR）分支常量（mkl_cbwr.h）
_MKL_CBWR_BRANCH = 1
_MKL_CBWR_AUTO = 2
_MKL_CBWR_COMPATIBLE = 3


def _configure_mkl_cnr(lib: ctypes.CDLL) -> str:
    """启用 oneMKL 条件数值可复现模式，消除多线程 PARDISO / BLAS 归约顺序随调度变化导致的逐次结果分叉。

    BDR 为“阈值判定 + 离散删除”过程，末位浮点差异会被放大为不同删除路径与不同状态解；
    实测 hydro 10k 默认 8 线程连续 5 次得到 4 种结果，启用 CNR 后逐位一致。
    必须在任何其他 MKL 调用之前执行。取值由 ``SE_MKL_CNR`` 控制：``auto``（默认，同机多线程逐次逐位可复现，
    消除 BDR 离散阈值分叉）、``off``（显式关闭以追求极致极限速度）、``compatible``（跨 CPU 逐位可复现、更慢）；
    若用户已显式设置 ``MKL_CBWR`` 环境变量则尊重其设置。
    返回实际生效模式字符串。
    """
    if str(os.environ.get("MKL_CBWR", "")).strip():
        return "env:" + str(os.environ.get("MKL_CBWR")).strip()
    mode = str(os.environ.get("SE_MKL_CNR", "auto")).strip().lower()
    if mode in ("0", "off", "false", "no", "none"):
        return "off"
    code = _MKL_CBWR_COMPATIBLE if mode == "compatible" else _MKL_CBWR_AUTO
    mode_name = "compatible" if code == _MKL_CBWR_COMPATIBLE else "auto"

    def _verify() -> Optional[int]:
        # C 接口按值传参（MKL_CBWR_Get），Fortran 接口按指针传参（mkl_cbwr_get）
        g_c = getattr(lib, "MKL_CBWR_Get", None)
        if g_c is not None:
            try:
                g_c.argtypes = [ctypes.c_int]
                g_c.restype = ctypes.c_int
                return int(g_c(_MKL_CBWR_BRANCH))
            except Exception:
                pass
        g_f = getattr(lib, "mkl_cbwr_get", None)
        if g_f is not None:
            try:
                g_f.argtypes = [ctypes.POINTER(ctypes.c_int)]
                g_f.restype = ctypes.c_int
                v = ctypes.c_int(_MKL_CBWR_BRANCH)
                return int(g_f(ctypes.byref(v)))
            except Exception:
                pass
        return None

    errs = []
    s_c = getattr(lib, "MKL_CBWR_Set", None)
    if s_c is not None:
        try:
            s_c.argtypes = [ctypes.c_int]
            s_c.restype = ctypes.c_int
            rc = int(s_c(int(code)))
            cur = _verify()
            if rc == 0 and (cur is None or cur == int(code)):
                return mode_name
            errs.append(f"c:rc={rc},branch={cur}")
        except Exception as exc:  # noqa: BLE001
            errs.append(f"c:{type(exc).__name__}")
    s_f = getattr(lib, "mkl_cbwr_set", None)
    if s_f is not None:
        try:
            s_f.argtypes = [ctypes.POINTER(ctypes.c_int)]
            s_f.restype = ctypes.c_int
            v_code = ctypes.c_int(int(code))
            rc = int(s_f(ctypes.byref(v_code)))
            cur = _verify()
            if rc == 0 and (cur is None or cur == int(code)):
                return mode_name
            errs.append(f"f:rc={rc},branch={cur}")
        except Exception as exc:  # noqa: BLE001
            errs.append(f"f:{type(exc).__name__}")
    return ("failed:" + ";".join(errs)) if errs else "unsupported"


def _query_mkl_version(lib: ctypes.CDLL) -> Tuple[int, int]:
    fn = getattr(lib, "mkl_get_version", None) or getattr(lib, "MKL_Get_Version", None)
    if fn is None:
        return 0, 0
    try:
        fn.argtypes = [ctypes.POINTER(_MKLVersion)]
        fn.restype = None
        ver = _MKLVersion()
        fn(ctypes.byref(ver))
        return int(ver.MajorVersion), int(ver.MinorVersion)
    except Exception:
        return 0, 0


def _sanitize_mkl_threads(n_threads: int, *, platform_name: Optional[str] = None) -> int:
    """规避 Intel oneMKL 2026 在 Windows 平台恰好 2 线程执行 PARDISO phase=22 时的原生访问违例缺陷。"""
    val = max(1, int(n_threads))
    plat = sys.platform if platform_name is None else str(platform_name)
    if plat == "win32" and val == 2:
        return 1
    return val


def _resolve_mkl_num_threads() -> int:
    for env_key in ("SE_MKL_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        raw = os.environ.get(env_key)
        if raw is not None and str(raw).strip():
            try:
                val = int(str(raw).strip())
                if val >= 1:
                    return _sanitize_mkl_threads(val)
            except ValueError:
                pass
    # 默认使用物理核估算值（逻辑核一半，钳位在 [2, 12]），并在 Windows 上自动避开 2 线程 PARDISO 缺陷
    logical = int(os.cpu_count() or 4)
    return _sanitize_mkl_threads(max(2, min(12, logical // 2)))


def _resolve_mkl_classic_threads(base_threads: int) -> int:
    """解析传统模式（iparm[23]=0）PARDISO 的线程数：未显式指定 MKL 线程时收敛至 4 个高频 P-core。"""
    for env_key in ("SE_MKL_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        raw = os.environ.get(env_key)
        if raw is not None and str(raw).strip():
            return _sanitize_mkl_threads(base_threads)
    return _sanitize_mkl_threads(min(4, max(1, int(base_threads))))


def _ensure_mkl_local_threads(n_threads: int) -> None:
    """按当前线程缓存的局部 MKL 线程数按需切换，仅在模式变更时调用一次 C API（热路径零开销）。"""
    fn = _MKL_SET_THREADS_LOCAL_FN
    if fn is None:
        return
    target = int(n_threads)
    if getattr(_MKL_TLS, "last_threads", None) == target:
        return
    try:
        fn(target)
        _MKL_TLS.last_threads = target
    except Exception:
        pass


def _configure_mkl_threads(lib: ctypes.CDLL, n_threads: int) -> None:
    """设置 MKL 线程数（仅调用 C ABI 值传递接口，避免误按值传递调用 Fortran 指针接口）。"""
    safe_threads = _sanitize_mkl_threads(n_threads)
    applied = False
    for fn_name in ("MKL_Set_Num_Threads_Local", "MKL_Set_Num_Threads"):
        fn = getattr(lib, fn_name, None)
        if fn is None:
            continue
        try:
            fn.argtypes = [ctypes.c_int]
            fn.restype = ctypes.c_int
            fn(int(safe_threads))
            applied = True
        except Exception:
            pass
    if not applied:
        # Fortran 符号分别尝试线程局部与全局设定，不因 local 命中而短路 global 限流
        for fn_name in ("mkl_set_num_threads_local", "mkl_set_num_threads"):
            fn = getattr(lib, fn_name, None)
            if fn is None:
                continue
            try:
                fn.argtypes = [ctypes.POINTER(ctypes.c_int)]
                fn.restype = ctypes.c_int
                c_val = ctypes.c_int(int(safe_threads))
                fn(ctypes.byref(c_val))
            except Exception:
                pass


def _smoke_test_pardiso(pardiso_fn) -> Tuple[bool, str]:
    """使用 5x5 非对角 SPD 矩阵执行完整 phase 11/22/33/331/-1 冒烟验证。"""
    try:
        A_dense = np.array(
            [
                [10.0, -2.0, 0.0, 1.5, 0.0],
                [-2.0, 9.0, -1.0, 0.0, 0.5],
                [0.0, -1.0, 8.0, -2.0, 1.0],
                [1.5, 0.0, -2.0, 11.0, -1.5],
                [0.0, 0.5, 1.0, -1.5, 7.0],
            ],
            dtype=np.float64,
        )
        Au = SP_TRIU(SP_CSR_MATRIX(A_dense), format="csr")
        Au.sort_indices()
        n = 5
        ia = np.ascontiguousarray(Au.indptr, dtype=np.int32)
        ja = np.ascontiguousarray(Au.indices, dtype=np.int32)
        a = np.ascontiguousarray(Au.data, dtype=np.float64)

        pt = np.zeros(64, dtype=np.int64)
        iparm = np.zeros(64, dtype=np.int32)
        iparm[0] = 1   # 非默认参数
        iparm[1] = 2   # METIS 嵌套剖分
        iparm[9] = 8   # SPD 小主元扰动阈值 1e-8
        iparm[17] = -1
        iparm[18] = 0
        iparm[26] = 0
        iparm[34] = 1  # 0-based 索引

        maxfct = ctypes.c_int32(1)
        mnum = ctypes.c_int32(1)
        mtype = ctypes.c_int32(2)
        n_c = ctypes.c_int32(n)
        msglvl = ctypes.c_int32(0)
        err = ctypes.c_int32(0)
        perm = np.zeros(n, dtype=np.int32)

        def _call(phase_val: int, nrhs: int, b_arr: np.ndarray, x_arr: np.ndarray) -> int:
            ph = ctypes.c_int32(phase_val)
            nr = ctypes.c_int32(nrhs)
            pardiso_fn(
                pt.ctypes.data_as(_C_VOID_P),
                ctypes.byref(maxfct),
                ctypes.byref(mnum),
                ctypes.byref(mtype),
                ctypes.byref(ph),
                ctypes.byref(n_c),
                a.ctypes.data_as(_C_DBL_P),
                ia.ctypes.data_as(_C_INT32_P),
                ja.ctypes.data_as(_C_INT32_P),
                perm.ctypes.data_as(_C_INT32_P),
                ctypes.byref(nr),
                iparm.ctypes.data_as(_C_INT32_P),
                ctypes.byref(msglvl),
                b_arr.ctypes.data_as(_C_DBL_P),
                x_arr.ctypes.data_as(_C_DBL_P),
                ctypes.byref(err),
            )
            return int(err.value)

        b1 = np.array([1.0, -2.0, 3.0, 0.5, -1.5], dtype=np.float64)
        x1 = np.zeros(n, dtype=np.float64)
        try:
            for ph in (11, 22, 33):
                code = _call(ph, 1, b1, x1)
                if code != 0:
                    return False, f"smoke_phase_{ph}_err_{code}"
            ref1 = np.linalg.solve(A_dense, b1)
            if float(np.linalg.norm(x1 - ref1) / max(1.0, float(np.linalg.norm(ref1)))) > 1e-11:
                return False, "smoke_solve_mismatch"

            # 验证半边前代 phase=331 满足 ||y||_2^2 == b^T A^-1 b（用于精确候选杠杆计算）
            B = np.asfortranarray(
                np.array(
                    [
                        [1.0, 0.0, -1.5],
                        [0.0, 2.0, 0.5],
                        [-0.5, 1.0, 0.0],
                        [2.0, -1.0, 1.0],
                        [0.0, 0.5, -2.0],
                    ],
                    dtype=np.float64,
                )
            )
            Y = np.asfortranarray(np.zeros_like(B))
            code = _call(331, B.shape[1], B, Y)
            if code != 0:
                return False, f"smoke_phase_331_err_{code}"
            lev_331 = np.einsum("ij,ij->j", Y, Y)
            lev_ref = np.einsum("ij,ij->j", B, np.linalg.solve(A_dense, B))
            max_rel = float(np.max(np.abs(lev_331 - lev_ref) / np.maximum(1.0, np.abs(lev_ref))))
            if not np.all(np.isfinite(lev_331)) or max_rel > 1e-11:
                return False, f"smoke_331_lev_mismatch:{max_rel:.2e}"
        finally:
            _call(-1, 1, b1, x1)
        return True, "ok"
    except Exception as exc:
        return False, f"smoke_exception:{type(exc).__name__}"


_MKL_CNR_CONFIGURED = False


def probe_mkl_pardiso(*, force_reprobe: bool = False) -> dict:
    """探测并初始化 MKL PARDISO 后端（进程级缓存，线程安全回退，兼容动态偏好切换）。"""
    global _MKL_PROBE_DONE, _MKL_PROBE_PREF, _MKL_LIB, _MKL_PARDISO_FN, _MKL_INFO, _MKL_CNR_CONFIGURED
    global _MKL_SET_THREADS_LOCAL_FN, _MKL_BASE_THREADS, _MKL_CLASSIC_THREADS
    pref = get_linear_solver_preference()
    if pref in ("cholmod", "scipy"):
        with _MKL_PROBE_LOCK:
            base_info = dict(_MKL_INFO)
        return {
            **base_info,
            "available": False,
            "reason": f"disabled_by_env:{pref}",
        }
    with _MKL_PROBE_LOCK:
        if _MKL_PROBE_DONE and _MKL_PROBE_PREF == pref and not force_reprobe:
            return dict(_MKL_INFO)
        if force_reprobe:
            _MKL_LIB = None
            _MKL_PARDISO_FN = None
            _MKL_PROBE_DONE = False

        arch = _detect_cpu_arch()
        vendor = _detect_cpu_vendor()
        info = {
            "available": False,
            "reason": "unavailable",
            "library_path": None,
            "mkl_major": 0,
            "mkl_minor": 0,
            "cpu_vendor": vendor,
            "arch": arch,
            "threads": 0,
        }
        if not _is_x86_64_arch(arch):
            info["reason"] = f"unsupported_arch:{arch}"
            _MKL_PARDISO_FN = None
            _MKL_INFO = info
            _MKL_PROBE_PREF = pref
            _MKL_PROBE_DONE = True
            return dict(info)

        # 在首次加载 Intel MKL 动态库前设置被动等待策略，消除 libiomp5md 默认 200ms 忙等自旋与 GNU libgomp 互抢
        os.environ.setdefault("KMP_BLOCKTIME", "0")
        os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
        lib = _MKL_LIB
        lib_path = _MKL_INFO.get("library_path") if lib is not None else None
        is_first_load = lib is None
        if lib is None:
            lib, lib_path = _load_mkl_rt_library()
        if lib is None:
            info["reason"] = "mkl_rt_not_found"
            _MKL_PARDISO_FN = None
            _MKL_INFO = info
            _MKL_PROBE_PREF = pref
            _MKL_PROBE_DONE = True
            return dict(info)

        # 条件数值可复现模式必须先于任何其他 MKL 调用（含版本查询）设置；进程内已初始化 MKL 后重探测不再重复调用避免错误码
        if not _MKL_CNR_CONFIGURED:
            info["cnr"] = _configure_mkl_cnr(lib)
            _MKL_CNR_CONFIGURED = True
        else:
            info["cnr"] = _MKL_INFO.get("cnr", "preserved")
        major, minor = _query_mkl_version(lib)
        info["library_path"] = lib_path
        info["mkl_major"] = major
        info["mkl_minor"] = minor

        allowed, reason = _should_allow_mkl_on_cpu(
            arch=arch,
            cpu_vendor=vendor,
            mkl_major=major,
            preference=pref,
        )
        if not allowed:
            info["reason"] = reason
            _MKL_PARDISO_FN = None
            _MKL_INFO = info
            _MKL_PROBE_PREF = pref
            _MKL_PROBE_DONE = True
            return dict(info)

        n_threads = _resolve_mkl_num_threads()
        _configure_mkl_threads(lib, n_threads)
        _MKL_BASE_THREADS = int(n_threads)
        _MKL_CLASSIC_THREADS = _resolve_mkl_classic_threads(n_threads)
        fn_local = getattr(lib, "MKL_Set_Num_Threads_Local", None)
        if fn_local is not None:
            try:
                fn_local.argtypes = [ctypes.c_int]
                fn_local.restype = ctypes.c_int
                _MKL_SET_THREADS_LOCAL_FN = fn_local
                _MKL_TLS.last_threads = _MKL_BASE_THREADS
            except Exception:
                _MKL_SET_THREADS_LOCAL_FN = None
        else:
            _MKL_SET_THREADS_LOCAL_FN = None
        pardiso_fn = lib.pardiso
        pardiso_fn.argtypes = [
            _C_VOID_P,
            _C_INT32_P,
            _C_INT32_P,
            _C_INT32_P,
            _C_INT32_P,
            _C_INT32_P,
            _C_DBL_P,
            _C_INT32_P,
            _C_INT32_P,
            _C_INT32_P,
            _C_INT32_P,
            _C_INT32_P,
            _C_INT32_P,
            _C_DBL_P,
            _C_DBL_P,
            _C_INT32_P,
        ]
        pardiso_fn.restype = None
        ok, smoke_reason = _smoke_test_pardiso(pardiso_fn)
        if not ok:
            info["reason"] = smoke_reason
            _MKL_PARDISO_FN = None
            _MKL_INFO = info
            _MKL_PROBE_PREF = pref
            _MKL_PROBE_DONE = True
            return dict(info)

        info["available"] = True
        info["reason"] = "ok"
        info["threads"] = n_threads
        _MKL_LIB = lib
        _MKL_PARDISO_FN = pardiso_fn
        _MKL_INFO = info
        _MKL_PROBE_PREF = pref
        _MKL_PROBE_DONE = True
        return dict(info)


def is_mkl_pardiso_available() -> bool:
    """判断当前环境与偏好设置下是否允许并可用 MKL PARDISO。"""
    pref = get_linear_solver_preference()
    if pref in ("cholmod", "scipy"):
        return False
    return bool(probe_mkl_pardiso().get("available", False))


def _upper_csr_from_symmetric_csr(
    G_csr: SP_CSR_MATRIX,
    *,
    return_aux: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """从对称 CSR 矩阵提取 0-based 上三角 CSR（ia, ja, a, upper_mask, sup_keys），优先走 C++17 单遍核。"""
    n = int(G_csr.shape[0])
    if not G_csr.has_sorted_indices:
        G_csr.sort_indices()
    indptr = G_csr.indptr
    nnz = int(indptr[-1]) if indptr.size else 0
    indices = G_csr.indices[:nnz]
    data = G_csr.data[:nnz]
    if NATIVE_UPPER_CSR_FROM_SYM_CSR is not None and IS_NATIVE_KERNELS_AVAILABLE():
        nat = NATIVE_UPPER_CSR_FROM_SYM_CSR(
            n, indptr, indices, data, sorted_rows=True, return_aux=bool(return_aux)
        )
        if nat is not None:
            return nat
    row_nnz = np.diff(indptr)
    row_idx = np.repeat(np.arange(n, dtype=indices.dtype), row_nnz)
    upper_mask = indices >= row_idx
    u_rows = row_idx[upper_mask]
    u_cols = indices[upper_mask]
    ja = np.ascontiguousarray(u_cols, dtype=np.int32)
    a = np.ascontiguousarray(data[upper_mask], dtype=np.float64)
    sup_keys = (u_rows.astype(np.int64) * np.int64(n) + u_cols.astype(np.int64)) if return_aux else None
    ia = np.empty(n + 1, dtype=np.int32)
    ia[0] = 0
    if upper_mask.size:
        # 每行上三角非零数通过 cumsum 差分一次得到，并校验总 nnz 不超 int32 上限
        csum = np.empty(upper_mask.size + 1, dtype=np.int64)
        csum[0] = 0
        np.cumsum(upper_mask, out=csum[1:])
        ia64 = np.cumsum(csum[indptr[1:]] - csum[indptr[:-1]], dtype=np.int64)
        if ia64.size and int(ia64[-1]) > np.iinfo(np.int32).max:
            raise OverflowError(f"MKL PARDISO upper-CSR nnz={int(ia64[-1])} exceeds int32 limit")
        ia[1:] = ia64.astype(np.int32, copy=False)
    else:
        ia[1:] = 0
    return ia, ja, a, (upper_mask if return_aux else None), sup_keys


def _cached_a_pattern_matches(cached_pattern: Optional[dict], A_csc_use, beta: float) -> bool:
    """判断 A_csc 稀疏拓扑是否与缓存超集创建时完全一致（阻尼 > 0 时还要求超集含完整对角）。

    仅在数组显式标记为只读不可变（``not arr.flags.writeable``）时才允许 ``is`` 身份短路，
    防止调用方原地 ``sort_indices()`` 或覆写缓冲导致旧下标错读新数据。
    """
    return bool(
        cached_pattern is not None
        and cached_pattern.get("a_shape") == A_csc_use.shape
        and cached_pattern.get("a_nnz") == int(A_csc_use.nnz)
        and (beta == 0.0 or bool(cached_pattern.get("has_full_diag", False)))
        and (
            (not A_csc_use.indptr.flags.writeable and cached_pattern.get("a_indptr_ref") is A_csc_use.indptr)
            or np.array_equal(cached_pattern["a_indptr"], A_csc_use.indptr)
        )
        and (
            (not A_csc_use.indices.flags.writeable and cached_pattern.get("a_indices_ref") is A_csc_use.indices)
            or np.array_equal(cached_pattern["a_indices"], A_csc_use.indices)
        )
    )


# 纯 NumPy 乘积项映射的总项数上限（int32 下标约 12 字节/项），超限时退回 SciPy 稀疏乘法路径
_AAT_PRODUCT_MAP_MAX_TERMS = 20_000_000


def _build_aat_product_map(A_csc_use, sup_keys: np.ndarray, n_upper: int) -> Optional[dict]:
    """为固定稀疏拓扑的 A 预计算 ``A A^T`` 上三角全部乘积项 ``A[i,k] * A[j,k]`` 的数据下标与输出位置。

    乘积项按列号 k 升序逐列生成，故同一输出位置的各项天然按 k 升序排列，``np.bincount`` 的顺序累加
    与 SciPy ``csr_matmat``（按 k 升序、从 0 起累加）完全一致，装配结果与原 ``A @ A.T`` 路径逐位相同，无需排序。
    """
    n_rows = int(A_csc_use.shape[0])
    n_cols = int(A_csc_use.shape[1])
    indptr = np.asarray(A_csc_use.indptr, dtype=np.int64)
    if indptr.ndim != 1 or indptr.size != n_cols + 1 or int(indptr[0]) != 0:
        return None
    nnz = int(indptr[-1])
    raw_rows = np.asarray(A_csc_use.indices, dtype=np.int64)
    if nnz < 0 or raw_rows.ndim != 1 or nnz > raw_rows.size:
        return None
    if nnz == 0:
        return {"ta": np.empty(0, np.int64), "tb": np.empty(0, np.int64), "pos": np.empty(0, np.intp), "n_upper": n_upper}
    rows = raw_rows[:nnz]
    col_len = np.diff(indptr)
    if np.any(col_len < 0):
        return None
    col_of = np.repeat(np.arange(col_len.size, dtype=np.int64), col_len)
    # 列内第 p 个元素与其后（行号不小于它）的同列元素配对：伙伴数 = 列末 - p
    partners = indptr[1:][col_of] - np.arange(nnz, dtype=np.int64)
    total = int(partners.sum())
    if total <= 0 or total > _AAT_PRODUCT_MAP_MAX_TERMS:
        return None
    ta = np.repeat(np.arange(nnz, dtype=np.int64), partners)
    grp_start = np.repeat(np.cumsum(partners) - partners, partners)
    tb = ta + (np.arange(total, dtype=np.int64) - grp_start)
    keys = rows[ta] * np.int64(n_rows) + rows[tb]
    # 先对查询键排序再二分（访存连续），比对随机键直接 searchsorted 快约 2.4x；位置结果与排序方式无关
    order = np.argsort(keys)
    pos = np.empty(keys.size, dtype=np.int64)
    pos[order] = np.searchsorted(sup_keys, keys[order])
    if pos.size and (int(pos.max()) >= sup_keys.size or not np.array_equal(sup_keys[pos], keys)):
        return None
    idx_dtype = np.int32 if nnz < np.iinfo(np.int32).max else np.int64
    pos_dtype = np.int32 if int(n_upper) < np.iinfo(np.int32).max else np.int64
    return {
        "ta": ta.astype(idx_dtype, copy=False),
        "tb": tb.astype(idx_dtype, copy=False),
        "pos": pos.astype(pos_dtype, copy=False),
        "n_upper": int(n_upper),
    }


def _assemble_aat_upper_from_map(a_data: np.ndarray, pmap: dict, diag_pos: Optional[np.ndarray], beta: float) -> np.ndarray:
    """按预计算乘积项映射装配上三角数值（gather → 乘 → 顺序 bincount），阻尼加在对角位置。"""
    data = np.asarray(a_data, dtype=np.float64)
    if pmap["ta"].size:
        prod = data[pmap["ta"]] * data[pmap["tb"]]
        a = np.bincount(pmap["pos"], weights=prod, minlength=pmap["n_upper"])
    else:
        a = np.zeros(pmap["n_upper"], dtype=np.float64)
    if beta != 0.0 and diag_pos is not None:
        a[diag_pos] += beta
    return np.ascontiguousarray(a, dtype=np.float64)


def pardiso_superset_reuse_enabled() -> bool:
    """MKL PARDISO 盒约束/流体稀疏微变单调超集复用与原生子集装配开关（环境变量 ``SE_PARDISO_SUPERSET_REUSE``，默认开启）。"""
    if _ENV_SUPERSET_KEY is not None and os.environ is _ENV_REF and _ENV_SUPERSET_KEY not in _ENV_DATA:
        return True
    raw = os.environ.get("SE_PARDISO_SUPERSET_REUSE")
    if raw is None:
        return True
    return str(raw).strip().lower() not in ("0", "false", "off", "no")


def build_upper_csr_from_aat(
    A_csc,
    *,
    damping: float = 0.0,
    cached_pattern: Optional[dict] = None,
    extra_v_csc=None,
    extra_v_row_scale: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """构造 ``G = A A^T (+ (D V)(D V)^T) (+ beta I)`` 的 0-based 上三角 CSR；支持同模式快速抽取及删行子集复用超集符号模式。"""
    if extra_v_csc is not None and int(getattr(extra_v_csc, "nnz", 0)) > 0:
        ia_b, ja_b, a_b, pat_b = build_upper_csr_from_aat(
            A_csc,
            damping=damping,
            cached_pattern=cached_pattern,
        )
        if (
            NATIVE_ADD_CSC_VVT_TO_UPPER_CSR is not None
            and IS_NATIVE_KERNELS_AVAILABLE()
            and NATIVE_ADD_CSC_VVT_TO_UPPER_CSR(
                extra_v_csc,
                ia_b,
                ja_b,
                a_b,
                row_scale=extra_v_row_scale,
            )
        ):
            return ia_b, ja_b, a_b, pat_b
        # 罕见超集外曲率耦合位：自动拼接后走单调超集扩张，确保数学逐位精确
        from scipy.sparse import hstack as _sp_hstack
        v_use = extra_v_csc if getattr(extra_v_csc, "format", None) == "csc" else extra_v_csc.tocsc()
        if extra_v_row_scale is not None:
            rs = np.asarray(extra_v_row_scale, dtype=np.float64)
            v_use = SP_CSC_MATRIX(
                (v_use.data * rs[v_use.indices], v_use.indices, v_use.indptr),
                shape=v_use.shape,
                copy=False,
            )
        a_aug = _sp_hstack([A_csc, v_use], format="csc")
        return build_upper_csr_from_aat(a_aug, damping=damping, cached_pattern=pat_b)
    beta = float(damping)
    if not np.isfinite(beta) or beta < 0.0:
        raise ValueError(f"build_upper_csr_from_aat requires finite non-negative damping, got {damping!r}")
    A_csc_use = A_csc if getattr(A_csc, "format", None) == "csc" else A_csc.tocsc()
    if not getattr(A_csc_use, "has_canonical_format", True):
        A_csc_use = A_csc_use.copy()
        A_csc_use.sum_duplicates()
    if not getattr(A_csc_use, "has_sorted_indices", True):
        A_csc_use = A_csc_use.copy()
        A_csc_use.sort_indices()

    n_rows = int(A_csc_use.shape[0])
    superset_reuse = pardiso_superset_reuse_enabled()
    native_ready = bool(NATIVE_ASSEMBLE_AAT_UPPER_CSR is not None and IS_NATIVE_KERNELS_AVAILABLE())
    a_pattern_same = _cached_a_pattern_matches(cached_pattern, A_csc_use, beta)
    # 超快路径 0（OpenMP 原生 Gustavson/L1 归并内核）：已融合 OpenMP 有限性校验，免除 Python 侧全数组扫描；
    # 若存在 NaN/Inf 原生核直接抛 ValueError，避免误判超集越界。
    if native_ready and a_pattern_same:
        t_map = cached_pattern.get("a_transpose_map")
        if t_map is None and NATIVE_BUILD_CSC_TRANSPOSE_MAP is not None:
            t_map = NATIVE_BUILD_CSC_TRANSPOSE_MAP(A_csc_use)
            cached_pattern["a_transpose_map"] = t_map
        a_native = NATIVE_ASSEMBLE_AAT_UPPER_CSR(
            A_csc_use,
            cached_pattern["ia"],
            cached_pattern["ja"],
            damping=beta,
            transpose_map=t_map,
        )
        if a_native is not None:
            return cached_pattern["ia"], cached_pattern["ja"], a_native, cached_pattern

    # 超快路径 0A（原生 C++ 子集超集检测装配）：同样融合 OpenMP 有限性校验，命中子集则免除 A@A.T 与 phase=11。
    native_superset_miss = False
    if (
        superset_reuse
        and (not a_pattern_same)
        and native_ready
        and NATIVE_BUILD_CSC_TRANSPOSE_MAP is not None
        and cached_pattern is not None
        and cached_pattern.get("shape") == (n_rows, n_rows)
        and (beta == 0.0 or bool(cached_pattern.get("has_full_diag", False)))
    ):
        sub_tmaps = cached_pattern.get("sub_tmaps")
        if not isinstance(sub_tmaps, list):
            sub_tmaps = []
        t_map_cur = None
        hit_idx = -1
        for i_tm, ent in enumerate(sub_tmaps):
            if (
                ent[0] == A_csc_use.shape
                and ent[1] == int(A_csc_use.nnz)
                and (
                    (not A_csc_use.indptr.flags.writeable and ent[2] is A_csc_use.indptr)
                    or np.array_equal(ent[3], A_csc_use.indptr)
                )
                and (
                    (not A_csc_use.indices.flags.writeable and ent[4] is A_csc_use.indices)
                    or np.array_equal(ent[5], A_csc_use.indices)
                )
            ):
                t_map_cur = ent[6]
                hit_idx = i_tm
                break
        if t_map_cur is None:
            t_map_cur = NATIVE_BUILD_CSC_TRANSPOSE_MAP(A_csc_use)
        if t_map_cur is not None:
            a_native = NATIVE_ASSEMBLE_AAT_UPPER_CSR(
                A_csc_use,
                cached_pattern["ia"],
                cached_pattern["ja"],
                damping=beta,
                transpose_map=t_map_cur,
            )
            if a_native is not None:
                if hit_idx > 0:
                    sub_tmaps.insert(0, sub_tmaps.pop(hit_idx))
                elif hit_idx < 0:
                    ip_snap = A_csc_use.indptr if not A_csc_use.indptr.flags.writeable else A_csc_use.indptr.copy()
                    idx_snap = A_csc_use.indices if not A_csc_use.indices.flags.writeable else A_csc_use.indices.copy()
                    sub_tmaps.insert(
                        0,
                        (
                            A_csc_use.shape,
                            int(A_csc_use.nnz),
                            A_csc_use.indptr,
                            ip_snap,
                            A_csc_use.indices,
                            idx_snap,
                            t_map_cur,
                        ),
                    )
                    if len(sub_tmaps) > 4:
                        del sub_tmaps[4:]
                    cached_pattern["sub_tmaps"] = sub_tmaps
                return cached_pattern["ia"], cached_pattern["ja"], a_native, cached_pattern
            native_superset_miss = True

    if A_csc_use.data.size and not bool(np.isfinite(A_csc_use.data).all()):
        # 非原生路径或首次建超集入口仍执行严格非有限值守卫
        raise ValueError("build_upper_csr_from_aat received non-finite entries in A_csc.data")

    # 快速路径 0B（纯 NumPy；原生内核未编译或返回 None 时到达此处）：A 拓扑不变时按预计算乘积项映射装配，
    # 结果与下方 A @ A.T 路径逐位一致；映射在该模式首次被复用时才构建，一次性模式不额外付出构建开销
    if a_pattern_same and cached_pattern.get("sup_keys") is not None:
        pmap = cached_pattern.get("aat_product_map")
        if pmap is None and not cached_pattern.get("aat_product_map_failed", False):
            pmap = _build_aat_product_map(A_csc_use, cached_pattern["sup_keys"], int(cached_pattern["ja"].size))
            if pmap is None:
                cached_pattern["aat_product_map_failed"] = True
            else:
                cached_pattern["aat_product_map"] = pmap
        if pmap is not None:
            diag_pos = cached_pattern["ia"][:-1] if beta != 0.0 else None
            a_map = _assemble_aat_upper_from_map(A_csc_use.data, pmap, diag_pos, beta)
            return cached_pattern["ia"], cached_pattern["ja"], a_map, cached_pattern

    # 当原生核可用且已确知需新建/扩张超集（无缓存或路径 0A 已确认超集越界）时，跳过多余的数值 A@A.T
    skip_numeric_spmm = bool(
        superset_reuse
        and native_ready
        and (cached_pattern is None or native_superset_miss)
    )
    G_csr = None
    g_has_beta = False
    need_eager_beta = bool(
        beta > 0.0
        and cached_pattern is not None
        and not bool(cached_pattern.get("has_full_diag", False))
    )
    if not skip_numeric_spmm:
        A_csr = A_csc_use.tocsr()
        A_t_csc = A_csc_use.T
        G_csr = A_csr @ A_t_csc
        if getattr(G_csr, "format", None) != "csr":
            G_csr = G_csr.tocsr()
        if need_eager_beta:
            G_csr = (G_csr + SP_EYE(G_csr.shape[0], format="csr", dtype=np.float64) * beta).tocsr()
            g_has_beta = True
        if not G_csr.has_sorted_indices:
            G_csr.sort_indices()

    if G_csr is not None and cached_pattern is not None and cached_pattern.get("shape") == G_csr.shape:
        nnz_g_fast = int(G_csr.indptr[-1]) if G_csr.indptr.size else 0
        g_idx_fast = G_csr.indices[:nnz_g_fast]
        g_dat_fast = G_csr.data[:nnz_g_fast]
        add_diag_beta = bool(beta > 0.0 and not g_has_beta and cached_pattern["ia"].size > 1)
        # 快速路径 1：稀疏拓扑完全一致（同轮 WLS 迭代），零拷贝抽取上三角数值
        if (
            cached_pattern.get("nnz") == nnz_g_fast
            and np.array_equal(cached_pattern["g_indptr"], G_csr.indptr)
            and np.array_equal(cached_pattern["g_indices"], g_idx_fast)
        ):
            a = np.ascontiguousarray(g_dat_fast[cached_pattern["upper_mask"]], dtype=np.float64)
            if add_diag_beta:
                a[cached_pattern["ia"][:-1]] += beta
            return cached_pattern["ia"], cached_pattern["ja"], a, cached_pattern

        # 快速路径 1B：命中最近一次删行子集映射（同轮多次 WLS 迭代免重复 searchsorted）
        last_sub = cached_pattern.get("last_sub")
        if (
            last_sub is not None
            and last_sub["nnz"] == nnz_g_fast
            and np.array_equal(last_sub["g_indptr"], G_csr.indptr)
            and np.array_equal(last_sub["g_indices"], g_idx_fast)
        ):
            a_sup = np.zeros(cached_pattern["sup_keys"].size, dtype=np.float64)
            a_sup[last_sub["pos"]] = g_dat_fast[last_sub["u_mask"]]
            if add_diag_beta:
                a_sup[cached_pattern["ia"][:-1]] += beta
            return cached_pattern["ia"], cached_pattern["ja"], a_sup, cached_pattern

        # 快速路径 2：删行后的稀疏子集映射回初始超集模式（缺失位填 0.0），彻底免除重复 phase=11 符号分析
        sup_keys = cached_pattern.get("sup_keys")
        if sup_keys is not None and int(G_csr.nnz) <= 2 * int(sup_keys.size):
            n = int(G_csr.shape[0])
            nnz_g = int(G_csr.indptr[-1]) if G_csr.indptr.size else 0
            g_indices_v = G_csr.indices[:nnz_g]
            g_data_v = G_csr.data[:nnz_g]
            row_nnz = np.diff(G_csr.indptr)
            row_idx = np.repeat(np.arange(n, dtype=g_indices_v.dtype), row_nnz)
            u_mask = g_indices_v >= row_idx
            sub_keys = row_idx[u_mask].astype(np.int64) * np.int64(n) + g_indices_v[u_mask].astype(np.int64)
            if sub_keys.size == 0:
                a_sup = np.zeros(sup_keys.size, dtype=np.float64)
                if add_diag_beta:
                    a_sup[cached_pattern["ia"][:-1]] += beta
                return cached_pattern["ia"], cached_pattern["ja"], a_sup, cached_pattern
            pos = np.searchsorted(sup_keys, sub_keys)
            if int(pos[-1]) < sup_keys.size and np.array_equal(sup_keys[pos], sub_keys):
                cached_pattern["last_sub"] = {
                    "nnz": int(G_csr.nnz),
                    "g_indptr": G_csr.indptr.copy(),
                    "g_indices": g_indices_v.copy(),
                    "u_mask": u_mask,
                    "pos": pos,
                }
                a_sup = np.zeros(sup_keys.size, dtype=np.float64)
                a_sup[pos] = g_data_v[u_mask]
                if add_diag_beta:
                    a_sup[cached_pattern["ia"][:-1]] += beta
                return cached_pattern["ia"], cached_pattern["ja"], a_sup, cached_pattern

    # 基于严格正值符号矩阵 A_bin 构造 A·A^T + I 的完整结构超集模式，彻底防止平启动时（如 theta=0）
    # 因数值偶然相消为 0 而漏收稀疏非零位，导致后续迭代丢失非对角耦合破坏正定性（error=-4）。
    A_bin = SP_CSC_MATRIX(
        (np.ones(int(A_csc_use.nnz), dtype=np.float64), A_csc_use.indices, A_csc_use.indptr),
        shape=A_csc_use.shape,
        copy=False,
    )
    G_sym = (A_bin.tocsr() @ A_bin.T + SP_EYE(n_rows, format="csr", dtype=np.float64)).tocsr()
    if (
        superset_reuse
        and cached_pattern is not None
        and cached_pattern.get("shape") == (n_rows, n_rows)
        and cached_pattern.get("ia") is not None
        and cached_pattern.get("ja") is not None
    ):
        prev_ia = cached_pattern["ia"]
        prev_ja = cached_pattern["ja"]
        # 有界单调超集并集：保留既往出现过的上三角耦合位（增量受 2x 上限保护防膨胀），杜绝迎风往复翻转反复重做 phase=11
        cur_upper_est = max(n_rows, (int(G_sym.nnz) + n_rows) // 2)
        if int(prev_ja.size) <= 2 * cur_upper_est:
            prev_u = SP_CSR_MATRIX(
                (np.ones(int(prev_ja.size), dtype=np.float64), prev_ja, prev_ia),
                shape=(n_rows, n_rows),
                copy=False,
            )
            G_sym = (G_sym + prev_u + prev_u.T).tocsr()
    if not G_sym.has_sorted_indices:
        G_sym.sort_indices()
    ia, ja, _a_sym, upper_mask, sup_keys = _upper_csr_from_symmetric_csr(G_sym)
    has_full_diag = bool(
        n_rows == 0
        or (np.all(ia[1:] > ia[:-1]) and np.array_equal(ja[ia[:-1]], np.arange(n_rows, dtype=np.int32)))
    )
    t_map = NATIVE_BUILD_CSC_TRANSPOSE_MAP(A_csc_use) if (native_ready and NATIVE_BUILD_CSC_TRANSPOSE_MAP is not None) else None
    a_val = None
    if native_ready:
        a_val = NATIVE_ASSEMBLE_AAT_UPPER_CSR(
            A_csc_use,
            ia,
            ja,
            damping=beta,
            transpose_map=t_map,
        )
    if a_val is None:
        if G_csr is None:
            G_csr = A_csc_use.tocsr() @ A_csc_use.T
            if getattr(G_csr, "format", None) != "csr":
                G_csr = G_csr.tocsr()
            if beta > 0.0 and not has_full_diag:
                G_csr = (G_csr + SP_EYE(n_rows, format="csr", dtype=np.float64) * beta).tocsr()
                g_has_beta = True
            if not G_csr.has_sorted_indices:
                G_csr.sort_indices()
        elif beta > 0.0 and not g_has_beta and not has_full_diag:
            G_csr = (G_csr + SP_EYE(n_rows, format="csr", dtype=np.float64) * beta).tocsr()
            if not G_csr.has_sorted_indices:
                G_csr.sort_indices()
            g_has_beta = True
        # 纯 Python 回退：将 G_csr 上三角精确映射回严格符号超集 sup_keys，对角阻尼原位叠加至 ia[:-1]
        nnz_g = int(G_csr.indptr[-1]) if G_csr.indptr.size else 0
        g_indices_v = G_csr.indices[:nnz_g]
        g_data_v = G_csr.data[:nnz_g]
        row_nnz = np.diff(G_csr.indptr)
        row_idx = np.repeat(np.arange(n_rows, dtype=g_indices_v.dtype), row_nnz)
        u_mask = g_indices_v >= row_idx
        sub_keys = row_idx[u_mask].astype(np.int64) * np.int64(n_rows) + g_indices_v[u_mask].astype(np.int64)
        a_val = np.zeros(sup_keys.size, dtype=np.float64)
        if sub_keys.size:
            pos = np.searchsorted(sup_keys, sub_keys)
            a_val[pos] = g_data_v[u_mask]
        if beta > 0.0 and not g_has_beta and has_full_diag and ia.size > 1:
            a_val[ia[:-1]] += beta
    nnz_gsym = int(G_sym.indptr[-1]) if G_sym.indptr.size else 0
    new_pattern = {
        "shape": G_sym.shape,
        "nnz": nnz_gsym,
        "g_indptr": G_sym.indptr.copy(),
        "g_indices": G_sym.indices[:nnz_gsym].copy(),
        "upper_mask": upper_mask,
        "sup_keys": sup_keys,
        "ia": ia,
        "ja": ja,
        "a_shape": A_csc_use.shape,
        "a_nnz": int(A_csc_use.nnz),
        "a_indptr": A_csc_use.indptr.copy(),
        "a_indices": A_csc_use.indices.copy(),
        "a_indptr_ref": A_csc_use.indptr,
        "a_indices_ref": A_csc_use.indices,
        "a_transpose_map": t_map,
        "has_full_diag": has_full_diag,
    }
    return ia, ja, a_val, new_pattern


class MKLPardisoFactorizationError(RuntimeError):
    """MKL PARDISO 数值分解（phase=22）失败异常（矩阵非正定或奇异），符号分析上下文依然有效可复用。"""


# 跨因子实例的 METIS 置换缓存：串行 METIS（iparm[1]=2）对同一稀疏模式结果确定，
# 每轮坏数据估计/钉住求解/试探求解新建同模式因子时直接经 iparm[4]=1 复用，免除重复重排且结果逐位一致
_PERM_CACHE: "OrderedDict[Tuple[int, int, int, int, int], Tuple[np.ndarray, np.ndarray, np.ndarray]]" = OrderedDict()
_PERM_CACHE_LOCK = threading.Lock()
_PERM_CACHE_MAX_ENTRIES = 32


def _perm_cache_key(n: int, ia: np.ndarray, ja: np.ndarray) -> Tuple[int, int, int, int, int]:
    """基于上三角 CSR 结构生成置换缓存键（命中后仍逐元校验，散列仅用于快速筛选）。"""
    return (int(n), int(ia.size), int(ja.size), zlib.crc32(memoryview(ia)), zlib.crc32(memoryview(ja)))


def _perm_cache_lookup(key, ia: np.ndarray, ja: np.ndarray) -> Optional[np.ndarray]:
    """查询同模式缓存置换；校验 ia/ja 完全一致才返回。"""
    with _PERM_CACHE_LOCK:
        ent = _PERM_CACHE.get(key)
        if ent is None:
            return None
        if not (np.array_equal(ent[0], ia) and np.array_equal(ent[1], ja)):
            return None
        _PERM_CACHE.move_to_end(key)
        return ent[2]


def _perm_cache_store(key, ia: np.ndarray, ja: np.ndarray, perm: np.ndarray) -> None:
    """写入 METIS 置换（LRU 淘汰）。"""
    with _PERM_CACHE_LOCK:
        _PERM_CACHE[key] = (ia.copy(), ja.copy(), perm.copy())
        _PERM_CACHE.move_to_end(key)
        while len(_PERM_CACHE) > _PERM_CACHE_MAX_ENTRIES:
            _PERM_CACHE.popitem(last=False)


def clear_pardiso_perm_cache() -> None:
    """清空跨实例 METIS 置换缓存（测试与内存回收用）。"""
    with _PERM_CACHE_LOCK:
        _PERM_CACHE.clear()


class MKLPardisoFactor:
    """封装 Intel oneMKL PARDISO 实对称正定（``mtype=2``）持久因子，兼容 CHOLMOD 因子调用协议。"""
    # R101: 不可变默认类属性（替代高频 getattr(self, ...) 反射开销，兼容 __new__ 半初始化实例）
    _lock = None

    is_mkl_pardiso_factor: bool = True

    @staticmethod
    def _validate_and_pack_csr_structure(n: int, ia: np.ndarray, ja: np.ndarray) -> Tuple[int, np.ndarray, np.ndarray]:
        """校验上三角 CSR 结构完整性与 int32 边界并打包为连续 int32 数组。"""
        n_int = int(n)
        if n_int <= 0:
            raise ValueError(f"MKLPardisoFactor requires positive matrix dimension n, got {n_int}")
        if n_int > int(np.iinfo(np.int32).max):
            raise OverflowError(f"MKLPardisoFactor dimension n={n_int} exceeds int32 limit")
        ia_arr = np.asarray(ia)
        ja_arr = np.asarray(ja)
        if ia_arr.ndim != 1 or ia_arr.size != n_int + 1:
            raise ValueError(
                f"MKLPardisoFactor expects 1D ia of length {n_int + 1}, got shape {ia_arr.shape}"
            )
        if ja_arr.ndim != 1:
            raise ValueError(f"MKLPardisoFactor expects 1D ja, got shape {ja_arr.shape}")
        ia64 = ia_arr.astype(np.int64, copy=False)
        if int(ia64[0]) != 0 or np.any(ia64[1:] < ia64[:-1]):
            raise ValueError("MKLPardisoFactor requires ia[0] == 0 and non-decreasing ia")
        nnz_upper = int(ia64[-1])
        if nnz_upper <= 0 or nnz_upper > int(np.iinfo(np.int32).max) or nnz_upper > ja_arr.size:
            raise ValueError(
                f"MKLPardisoFactor invalid upper CSR nnz={nnz_upper} for ja.size={ja_arr.size}"
            )
        if nnz_upper > 0:
            ja64 = ja_arr[:nnz_upper].astype(np.int64, copy=False)
            if int(ja64.min()) < 0 or int(ja64.max()) >= n_int:
                raise ValueError("MKLPardisoFactor column indices ja out of [0, n)")
            row_nnz_p = np.diff(ia64)
            row_ids_p = np.repeat(np.arange(n_int, dtype=np.int64), row_nnz_p)
            if bool(np.any(ja64 < row_ids_p)):
                raise ValueError("MKLPardisoFactor requires upper-triangular CSR (ja >= row)")
            if nnz_upper > 1:
                same_row = row_ids_p[1:] == row_ids_p[:-1]
                if bool(np.any(same_row & (ja64[1:] <= ja64[:-1]))):
                    raise ValueError("MKLPardisoFactor requires strictly increasing column indices per row")
        return (
            n_int,
            np.ascontiguousarray(ia64, dtype=np.int32),
            np.ascontiguousarray(ja_arr[:nnz_upper], dtype=np.int32),
        )

    def __init__(
        self,
        n: int,
        ia: np.ndarray,
        ja: np.ndarray,
        *,
        parallel_metis: bool = True,
        upper_pattern: Optional[dict] = None,
        two_level_factorization: bool = False,
    ):
        # 构造首行先初始化生命周期守卫字段，避免参数校验抛异常后 __del__ -> close() 触发 AttributeError
        self._closed = True
        self._factorized = False
        self._pt_dirty = False
        self._lock = threading.RLock()
        self._pardiso = None
        self._lib = None
        with _MKL_PROBE_LOCK:
            if not is_mkl_pardiso_available() or _MKL_PARDISO_FN is None:
                raise RuntimeError("MKL PARDISO is not available")
            self._pardiso = _MKL_PARDISO_FN
            self._lib = _MKL_LIB
        self._n, self._ia, self._ja = self._validate_and_pack_csr_structure(n, ia, ja)
        self._parallel_metis = bool(parallel_metis)
        self._upper_pattern = upper_pattern
        self._two_level_requested: bool = bool(two_level_factorization)
        self._two_level_active: bool = _resolve_pardiso_two_level(self._n, self._two_level_requested)
        self._two_level_fail_count: int = 0
        self._a: Optional[np.ndarray] = None
        self._a_owned: bool = False
        self._base_diag: Optional[np.ndarray] = None
        self._pt = np.zeros(64, dtype=np.int64)
        self._iparm = np.zeros(64, dtype=np.int32)
        self._perm = np.zeros(self._n, dtype=np.int32)
        self._perm_valid: bool = False
        self._maxfct = ctypes.c_int32(1)
        self._mnum = ctypes.c_int32(1)
        self._mtype = ctypes.c_int32(2)  # Real SPD
        self._n_c = ctypes.c_int32(self._n)
        self._msglvl = ctypes.c_int32(0)
        self._dummy = np.zeros(1, dtype=np.float64)
        self._numeric_version: int = 0
        self._last_aat_operand = None
        self._last_damping: float = 0.0
        self._has_nonuniform_damping: bool = False
        self._cholmod_materialized = None
        self._cholmod_symbolic_factor = None
        self._cholmod_symbolic_ordering: Optional[str] = None
        self._cholmod_sym_csc_map = None
        self._diag_idx: Optional[np.ndarray] = None
        # 优先从进程级 LRU 符号句柄池借出严格同结构句柄，直接跳过昂贵的串行 METIS + phase=11 符号分析（0-ULP 等价）
        pooled = _acquire_pardiso_symbolic_payload(self._n, self._ia, self._ja, self._two_level_active)
        if pooled is not None:
            self._pt = pooled["pt"]
            self._iparm = pooled["iparm"]
            self._perm = pooled["perm"]
            self._perm_valid = bool(pooled["perm_valid"])
            self._diag_idx = pooled["diag_idx"]
            self._cholmod_symbolic_factor = pooled["cholmod_symbolic_factor"]
            self._cholmod_symbolic_ordering = pooled["cholmod_symbolic_ordering"]
            self._cholmod_sym_csc_map = pooled["cholmod_sym_csc_map"]
            self._closed = False
            self._pt_dirty = False
            return

        self._refresh_diag_index()
        self._closed = False

        # 执行符号分析 phase=11
        self._run_symbolic_analysis()

    def _refresh_diag_index(self) -> None:
        """检查上三角 CSR 每行首元素是否全为对角元 (i, i)，供 O(n) 阻尼原位更新与对角元读取。"""
        if self._n == 0:
            self._diag_idx = np.empty(0, dtype=np.int32)
            return
        if self._upper_pattern is not None and "has_full_diag" in self._upper_pattern:
            has_full = bool(self._upper_pattern["has_full_diag"])
        else:
            has_full = bool(
                np.all(self._ia[1:] > self._ia[:-1])
                and np.array_equal(self._ja[self._ia[:-1]], np.arange(self._n, dtype=np.int32))
            )
        self._diag_idx = self._ia[:-1] if has_full else None

    def _configure_iparm(self) -> None:
        """配置 Intel oneMKL PARDISO 参数数组。"""
        self._iparm.fill(0)
        self._iparm[0] = 1
        # 统一使用稳定串行 METIS (2) 执行一次性 phase=11 符号重排，规避 Intel oneMKL 2026 并行 METIS (3)
        # 在 Windows 多轮大矩阵 phase=22 重分解下引发的原生段错误（access violation）；phase=22/33 仍全核并行
        self._iparm[1] = 2
        self._iparm[9] = 8
        self._iparm[17] = -1
        self._iparm[18] = 0
        if self._two_level_active:
            # Intel oneMKL 两级数值分解/回代引擎：显著消除单右端 phase=33 线程同步瓶颈（提速 10~55x）
            self._iparm[23] = 10
        self._iparm[26] = 0
        self._iparm[34] = 1  # 0-based CSR 索引

    def _run_symbolic_analysis(self) -> None:
        """执行 phase=11 符号分析；传统模式下经 iparm[4]=1 复用全局 METIS 置换，两级模式下严格使用 iparm[4]=0。"""
        if self._two_level_active:
            # Intel oneMKL iparm[23]=10 严禁与外部缓存置换 iparm[4]=1 混用，否则会静默产生错误解
            self._pt.fill(0)
            self._configure_iparm()
            self._iparm[4] = 0
            self._perm_valid = False
            err_tl = self._call_pardiso(11, 1, self._dummy, self._dummy, a_arr=self._dummy)
            if err_tl == 0:
                self._pt_dirty = False
                return
            # 两级符号分析失败时自动释放并无缝回退传统模式
            try:
                self._call_pardiso(-1, 1, self._dummy, self._dummy, a_arr=self._dummy)
            except Exception:
                pass
            self._two_level_active = False

        orig_cache_key = None
        cache_key = None
        if not (self._perm_valid and self._perm.size == self._n):
            try:
                orig_cache_key = _perm_cache_key(self._n, self._ia, self._ja)
                cache_key = orig_cache_key
                cached_perm = _perm_cache_lookup(orig_cache_key, self._ia, self._ja)
            except Exception:
                orig_cache_key = None
                cache_key = None
                cached_perm = None
            if cached_perm is not None and cached_perm.size == self._n:
                self._perm[:] = cached_perm
                self._perm_valid = True
                cache_key = None
        self._pt.fill(0)
        self._configure_iparm()
        used_cached_perm = bool(self._perm_valid and self._perm.size == self._n)
        self._iparm[4] = 1 if used_cached_perm else 2
        err = self._call_pardiso(11, 1, self._dummy, self._dummy, a_arr=self._dummy)
        if err != 0 and used_cached_perm:
            # 缓存置换重用失败时清空并回退常规 METIS 符号分析，同时保留原缓存键以便覆写修复损坏项
            if orig_cache_key is not None:
                cache_key = orig_cache_key
            try:
                self._call_pardiso(-1, 1, self._dummy, self._dummy, a_arr=self._dummy)
            except Exception:
                pass
            self._pt.fill(0)
            self._configure_iparm()
            self._iparm[4] = 2
            self._perm_valid = False
            err = self._call_pardiso(11, 1, self._dummy, self._dummy, a_arr=self._dummy)
        if err != 0:
            if used_cached_perm and orig_cache_key is not None:
                try:
                    with _PERM_CACHE_LOCK:
                        _PERM_CACHE.pop(orig_cache_key, None)
                except Exception:
                    pass
            try:
                self._call_pardiso(-1, 1, self._dummy, self._dummy, a_arr=self._dummy)
            except Exception:
                pass
            self._pt.fill(0)
            self._factorized = False
            self._closed = True
            self._pt_dirty = False
            self._perm_valid = False
            raise RuntimeError(f"MKL PARDISO symbolic analysis failed with error={err}")
        self._perm_valid = True
        self._pt_dirty = False
        if cache_key is not None and int(self._iparm[4]) == 2:
            # 仅缓存本次由 METIS 实际计算并回写的置换（含回退修复后的最新置换）
            try:
                _perm_cache_store(cache_key, self._ia, self._ja, self._perm)
            except Exception:
                pass

    def _release_dirty_pt(self) -> None:
        """数值分解失败后释放已被 MKL 污染的内部句柄 pt，保留稀疏模式与数值缓冲供下次自动重建。

        若当前处于两级模式（iparm[23]=10）且因强病态矩阵累计失败 >= 2 次，自动熔断降级至传统模式
        （iparm[23]=0）并恢复全局 METIS 置换缓存复用，避免高频重建 phase=11 反噬性能。
        """
        if not self._closed and not self._pt_dirty:
            try:
                self._call_pardiso(-1, 1, self._dummy, self._dummy, a_arr=self._dummy)
            except Exception:
                pass
        if self._two_level_active:
            self._two_level_fail_count += 1
            if self._two_level_fail_count >= 2:
                self._two_level_active = False
        self._pt.fill(0)
        self._pt_dirty = True
        self._factorized = False
        self._numeric_version += 1

    @property
    def shape(self) -> Tuple[int, int]:
        return (self._n, self._n)

    def _call_pardiso(
        self,
        phase_val: int,
        nrhs: int,
        b_arr: np.ndarray,
        x_arr: np.ndarray,
        *,
        a_arr: Optional[np.ndarray] = None,
    ) -> int:
        with self._get_lock():
            if self._closed:
                raise RuntimeError("MKLPardisoFactor has already been closed")
            # 传统模式（iparm[23]=0，覆盖流体/多能/中小电网）收敛至 4 个高频 P-core 避免 E-core 拖尾；
            # 两级模式（iparm[23]=10，覆盖电侧大网）维持基准线程数确保 0-ULP 严格可复现
            _ensure_mkl_local_threads(_MKL_BASE_THREADS if self._two_level_active else _MKL_CLASSIC_THREADS)
            a_use = self._a if a_arr is None else a_arr
            if a_use is None:
                a_use = self._dummy
            ph = ctypes.c_int32(phase_val)
            nr = ctypes.c_int32(int(nrhs))
            err = ctypes.c_int32(0)
            self._pardiso(
                self._pt.ctypes.data_as(_C_VOID_P),
                ctypes.byref(self._maxfct),
                ctypes.byref(self._mnum),
                ctypes.byref(self._mtype),
                ctypes.byref(ph),
                ctypes.byref(self._n_c),
                a_use.ctypes.data_as(_C_DBL_P),
                self._ia.ctypes.data_as(_C_INT32_P),
                self._ja.ctypes.data_as(_C_INT32_P),
                self._perm.ctypes.data_as(_C_INT32_P),
                ctypes.byref(nr),
                self._iparm.ctypes.data_as(_C_INT32_P),
                ctypes.byref(self._msglvl),
                b_arr.ctypes.data_as(_C_DBL_P),
                x_arr.ctypes.data_as(_C_DBL_P),
                ctypes.byref(err),
            )
            return int(err.value)

    def _get_lock(self) -> threading.RLock:
        lock = self._lock
        if lock is None:
            lock = threading.RLock()
            self._lock = lock
        return lock

    def factorize_inplace(
        self,
        a: np.ndarray,
        *,
        aat_operand=None,
        damping: float = 0.0,
        assume_failure: bool = False,
        exact_base_diag: Optional[np.ndarray] = None,
    ) -> None:
        """复用已缓存的符号分析与置换，原位执行多线程数值 Cholesky 分解（``phase=22``）。

        ``assume_failure=True`` 时（调用方已预判本次必定非正定）：照常更新数值缓冲与对角基准，
        但跳过 phase=22 并直接以 :class:`MKLPardisoFactorizationError` 失败返回；未调用 MKL 故句柄不受污染，无需释放 pt。
        """
        with self._get_lock():
            if self._closed:
                raise RuntimeError("MKLPardisoFactor is closed")
            beta = float(damping)
            if not np.isfinite(beta):
                raise ValueError(f"MKLPardisoFactor damping must be finite, got {damping!r}")
            a_c = np.ascontiguousarray(a, dtype=np.float64)
            req_nnz = int(self._ia[self._n])
            if a_c.ndim != 1 or a_c.size < req_nnz:
                raise ValueError(
                    f"MKLPardisoFactor.factorize_inplace expects 1D a with size >= {req_nnz}, got shape {a_c.shape}"
                )
            if a_c.size > req_nnz:
                a_c = np.ascontiguousarray(a_c[:req_nnz], dtype=np.float64)
            # C++17 单遍融合：同步完成有限性校验 + 上三角对角抽取 + 弱对角检测，免分配百万级 bool 临时数组
            nat_diag_code = None
            nat_base_d = None
            if NATIVE_CHECK_FINITE_AND_EXTRACT_DIAG is not None and IS_NATIVE_KERNELS_AVAILABLE():
                if self._diag_idx is not None and self._diag_idx.size > 0:
                    nat_base_d = np.empty(self._diag_idx.size, dtype=np.float64)
                    nat_diag_code = NATIVE_CHECK_FINITE_AND_EXTRACT_DIAG(
                        a_c, self._diag_idx, nat_base_d, beta, 1.0e4
                    )
                else:
                    nat_diag_code = NATIVE_CHECK_FINITE_AND_EXTRACT_DIAG(a_c, None, None, beta, 1.0e4)
            if nat_diag_code == 0 or (nat_diag_code is None and a_c.size > 0 and not np.all(np.isfinite(a_c))):
                self._factorized = False
                self._cholmod_materialized = None
                self._a = None
                self._base_diag = None
                self._a_owned = False
                self._last_aat_operand = None
                self._has_nonuniform_damping = False
                self._numeric_version += 1
                raise MKLPardisoFactorizationError("MKL PARDISO numerical factorization failed: non-finite matrix entry")
            if self._pt_dirty and not assume_failure:
                self._run_symbolic_analysis()
            self._a = a_c
            # 严格以内存共享与可写标志判定所有权，避免 1D 切片视图误判 _a_owned=True 写穿外部数组
            self._a_owned = bool((not np.shares_memory(a_c, a)) and a_c.flags.writeable)
            self._last_aat_operand = aat_operand
            self._factorized = False
            self._last_damping = beta
            self._has_nonuniform_damping = False
            if self._diag_idx is not None:
                if self._diag_idx.size > 0:
                    if nat_diag_code is not None and nat_base_d is not None:
                        base_d = nat_base_d
                        need_exact_weak = bool(self._last_damping != 0.0 and nat_diag_code == 2)
                    else:
                        base_d = a_c[self._diag_idx].astype(np.float64, copy=True)
                        if self._last_damping != 0.0:
                            base_d -= self._last_damping
                            need_exact_weak = bool(
                                np.any(np.abs(a_c[self._diag_idx]) <= 1e4 * abs(self._last_damping))
                            )
                        else:
                            need_exact_weak = False
                    if self._last_damping != 0.0 and need_exact_weak:
                        # 防止大阻尼下 (G_ii + beta) - beta 发生灾难性有效数字相消：
                        # 优先直接复用调用方已由 C++17 单遍核算出的精确对角 exact_base_diag，避免重扫整张百万级 A_csc
                        used_passed_diag = False
                        if exact_base_diag is not None:
                            ed = np.asarray(exact_base_diag, dtype=np.float64).ravel()
                            if ed.size == self._n and bool(np.all(np.isfinite(ed))):
                                base_d = ed.copy()
                                used_passed_diag = True
                        if (not used_passed_diag) and aat_operand is not None:
                            try:
                                a_csc_op = (
                                    aat_operand
                                    if getattr(aat_operand, "format", None) == "csc"
                                    else aat_operand.tocsc()
                                )
                                if not getattr(a_csc_op, "has_canonical_format", True):
                                    a_csc_op = a_csc_op.copy()
                                    a_csc_op.sum_duplicates()
                                if getattr(a_csc_op, "shape", (0,))[0] == self._n:
                                    nnz_op = int(a_csc_op.indptr[-1])
                                    if nnz_op > 0:
                                        exact_d = np.bincount(
                                            a_csc_op.indices[:nnz_op],
                                            weights=np.square(
                                                np.asarray(a_csc_op.data[:nnz_op], dtype=np.float64)
                                            ),
                                            minlength=self._n,
                                        )
                                    else:
                                        exact_d = np.zeros(self._n, dtype=np.float64)
                                    base_d = exact_d
                            except Exception:
                                pass
                    self._base_diag = base_d
                else:
                    self._base_diag = np.empty(0, dtype=np.float64)
            else:
                self._base_diag = None
            self._cholmod_materialized = None
            self._numeric_version += 1
            if assume_failure:
                self._factorized = False
                raise MKLPardisoFactorizationError("MKL PARDISO numerical factorization skipped: predicted not positive definite")
            err = self._call_pardiso(22, 1, self._dummy, self._dummy, a_arr=a_c)
            if err != 0:
                self._release_dirty_pt()
                raise MKLPardisoFactorizationError(f"MKL PARDISO numerical factorization failed with error={err}")
            self._factorized = True
            self._numeric_version += 1

    def can_update_damping_inplace(self) -> bool:
        """判断当前因子是否支持直接原位更新对角阻尼项而跳过 A·A^T 重算。"""
        with self._get_lock():
            return (not self._closed) and (self._a is not None) and (self._diag_idx is not None)

    def update_damping_and_factorize(self, new_damping: float, *, aat_operand=None, assume_failure: bool = False) -> None:
        """在同一 A_csc 矩阵下基于缓存无阻尼对角元原位更新阻尼并重新执行 phase=22 分解（``assume_failure`` 语义同 ``factorize_inplace``）。"""
        with self._get_lock():
            beta = float(new_damping)
            if not np.isfinite(beta) or beta < 0.0:
                raise ValueError(f"MKLPardisoFactor damping must be finite and non-negative, got {new_damping!r}")
            if not self.can_update_damping_inplace():
                raise RuntimeError("MKLPardisoFactor cannot update damping in place")
            if (self._has_nonuniform_damping or beta != self._last_damping) and self._diag_idx.size > 0:
                if (not self._a_owned) or (not self._a.flags.writeable):
                    self._a = self._a.copy()
                    self._a_owned = True
                if self._base_diag is not None and self._base_diag.size == self._diag_idx.size:
                    new_diag = self._base_diag + beta
                else:
                    new_diag = self._a[self._diag_idx] + (beta - self._last_damping)
                if not np.all(np.isfinite(new_diag)):
                    raise MKLPardisoFactorizationError("MKL PARDISO damping update overflowed to non-finite diagonal")
                self._a[self._diag_idx] = new_diag
            self._factorized = False
            self._last_damping = beta
            self._has_nonuniform_damping = False
            if aat_operand is not None:
                self._last_aat_operand = aat_operand
            self._cholmod_materialized = None
            self._numeric_version += 1
            if assume_failure:
                self._factorized = False
                raise MKLPardisoFactorizationError("MKL PARDISO numerical factorization skipped: predicted not positive definite")
            if self._pt_dirty:
                self._run_symbolic_analysis()
            err = self._call_pardiso(22, 1, self._dummy, self._dummy, a_arr=self._a)
            if err != 0:
                self._release_dirty_pt()
                raise MKLPardisoFactorizationError(f"MKL PARDISO numerical factorization failed with error={err}")
            self._factorized = True
            self._numeric_version += 1

    def update_diagonal_damping_and_factorize(
        self,
        diag_damping: np.ndarray,
        *,
        aat_operand=None,
    ) -> None:
        """在同一 A_csc 矩阵下原位施加非均匀对角阻尼 ``diag(d_i)`` 并执行 phase=22 分解。"""
        with self._get_lock():
            if not self.can_update_damping_inplace():
                raise RuntimeError("MKLPardisoFactor cannot update diagonal damping in place")
            d_vec = np.asarray(diag_damping, dtype=np.float64).ravel()
            if d_vec.size != self._diag_idx.size:
                raise ValueError(f"Expected diag_damping size {self._diag_idx.size}, got {d_vec.size}")
            if d_vec.size > 0 and (not np.all(np.isfinite(d_vec)) or bool(np.any(d_vec < 0.0))):
                raise ValueError("MKLPardisoFactor diagonal damping must be finite and non-negative")
            if self._diag_idx.size > 0:
                if (not self._a_owned) or (not self._a.flags.writeable):
                    self._a = self._a.copy()
                    self._a_owned = True
                base_d = self._base_diag
                if base_d is None or base_d.size != self._diag_idx.size:
                    base_d = self.unregularized_diagonal()
                    if base_d is not None and base_d.size == self._diag_idx.size:
                        self._base_diag = base_d.copy()
                if base_d is None or base_d.size != self._diag_idx.size:
                    raise RuntimeError("MKLPardisoFactor base diagonal is unavailable for diagonal damping update")
                new_diag = base_d + d_vec
                if not np.all(np.isfinite(new_diag)):
                    raise MKLPardisoFactorizationError("MKL PARDISO diagonal damping update overflowed to non-finite diagonal")
                self._a[self._diag_idx] = new_diag
            # 标记非均匀对角阻尼状态（严禁用 NaN 复写 _last_damping 污染回退分支），改写数值前先复位 _factorized
            self._factorized = False
            self._has_nonuniform_damping = True
            self._last_damping = 0.0
            if aat_operand is not None:
                self._last_aat_operand = aat_operand
            self._cholmod_materialized = None
            self._numeric_version += 1
            if self._pt_dirty:
                self._run_symbolic_analysis()
            err = self._call_pardiso(22, 1, self._dummy, self._dummy, a_arr=self._a)
            if err != 0:
                self._release_dirty_pt()
                raise MKLPardisoFactorizationError(f"MKL PARDISO numerical factorization failed with error={err}")
            self._factorized = True
            self._numeric_version += 1

    def unregularized_diagonal(self) -> Optional[np.ndarray]:
        """O(n) 返回无阻尼正规方程对角元 diag(A·A^T)，避免稀疏矩阵逐元平方求和与反复加减漂移。"""
        with self._get_lock():
            if self._base_diag is not None:
                return self._base_diag.copy()
            if self._has_nonuniform_damping or self._a is None or self._diag_idx is None:
                return None
            if self._diag_idx.size == 0:
                return np.empty(0, dtype=np.float64)
            diag = self._a[self._diag_idx].astype(np.float64, copy=True)
            if np.isfinite(self._last_damping) and self._last_damping != 0.0:
                diag -= self._last_damping
            return diag

    def cholesky_AAt_inplace(self, A_csc, beta: float = 0.0) -> None:
        """兼容 CHOLMOD ``factor.cholesky_AAt_inplace(A, beta=...)`` 协议，供冻结因子终轮原位刷新复用。"""
        with self._get_lock():
            if self._closed:
                raise RuntimeError("MKLPardisoFactor is closed")
            new_n = int(A_csc.shape[0])
            if new_n <= 0:
                raise ValueError("MKLPardisoFactor requires positive matrix dimension")
            prev_pattern = self._upper_pattern
            ia, ja, a, new_pattern = build_upper_csr_from_aat(
                A_csc,
                damping=float(beta),
                cached_pattern=prev_pattern,
            )
            same_struct = (
                (new_pattern is prev_pattern)
                or (
                    ia.shape == self._ia.shape
                    and ja.shape == self._ja.shape
                    and np.array_equal(ia, self._ia)
                    and np.array_equal(ja, self._ja)
                )
            )
            if not same_struct:
                # 先校验新 CSR 结构与 int32 边界，再释放旧 PARDISO 句柄并立即清零 _pt 杜绝异常路径 Double-Free
                new_n_v, ia_v, ja_v = self._validate_and_pack_csr_structure(new_n, ia, ja)
                if not self._closed and not self._pt_dirty:
                    try:
                        self._call_pardiso(-1, 1, self._dummy, self._dummy, a_arr=self._dummy)
                    except Exception:
                        pass
                    finally:
                        self._pt.fill(0)
                        self._pt_dirty = True
                        self._closed = True
                        self._factorized = False
                self._n = new_n_v
                self._ia = ia_v
                self._ja = ja_v
                self._upper_pattern = new_pattern
                self._perm = np.zeros(self._n, dtype=np.int32)
                self._perm_valid = False
                self._n_c = ctypes.c_int32(self._n)
                self._a = None
                self._base_diag = None
                self._factorized = False
                self._numeric_version += 1
                self._has_nonuniform_damping = False
                self._cholmod_symbolic_factor = None
                self._cholmod_symbolic_ordering = None
                self._cholmod_materialized = None
                self._refresh_diag_index()
                # 必须先复位句柄状态标志再执行新符号分析（否则 _call_pardiso(11) 首行 _closed 守卫必抛 RuntimeError）；
                # 包裹强异常安全恢复块，防止符号分析失败遗留半初始化句柄。
                self._closed = False
                self._pt_dirty = False
                try:
                    self._run_symbolic_analysis()
                except Exception:
                    self._pt.fill(0)
                    self._closed = True
                    self._pt_dirty = True
                    self._factorized = False
                    raise
            self._upper_pattern = new_pattern
            self.factorize_inplace(a, aat_operand=A_csc, damping=float(beta))

    def solve(self, rhs: np.ndarray) -> np.ndarray:
        """执行多线程稀疏前代+回代（``phase=33``），支持 1D ``(n,)`` 或 2D ``(n, k)`` 右端。"""
        with self._get_lock():
            if not self._factorized:
                raise RuntimeError("MKLPardisoFactor is not factorized")
            rhs_arr = np.asarray(rhs, dtype=np.float64)
            if rhs_arr.size > 0 and not np.all(np.isfinite(rhs_arr)):
                raise ValueError("MKLPardisoFactor.solve received non-finite rhs")
            if rhs_arr.ndim == 1:
                if rhs_arr.shape[0] != self._n:
                    raise ValueError(f"Expected rhs length {self._n}, got {rhs_arr.shape[0]}")
                b_c = np.array(rhs_arr, dtype=np.float64, order="C", copy=True)
                x_c = np.empty(self._n, dtype=np.float64)
                err = self._call_pardiso(33, 1, b_c, x_c)
                if err != 0:
                    raise RuntimeError(f"MKL PARDISO solve failed with error={err}")
                return x_c
            if rhs_arr.ndim == 2:
                if rhs_arr.shape[0] != self._n:
                    raise ValueError(f"Expected rhs rows {self._n}, got {rhs_arr.shape[0]}")
                k = int(rhs_arr.shape[1])
                if k == 0:
                    return np.empty((self._n, 0), dtype=np.float64)
                b_f = np.array(rhs_arr, dtype=np.float64, order="F", copy=True)
                x_f = np.empty((self._n, k), dtype=np.float64, order="F")
                err = self._call_pardiso(33, k, b_f, x_f)
                if err != 0:
                    raise RuntimeError(f"MKL PARDISO multi-rhs solve failed with error={err}")
                return x_f
            raise ValueError(f"Unsupported rhs ndim={rhs_arr.ndim}")

    def solve_L_unpermuted(self, rhs: np.ndarray) -> np.ndarray:
        """执行多线程半边前代（``phase=331``：求解 ``L y = P b``），供 ``||y||_2^2 = b^T G^-1 b`` 快速杠杆计算。"""
        with self._get_lock():
            if not self._factorized:
                raise RuntimeError("MKLPardisoFactor is not factorized")
            rhs_arr = np.asarray(rhs, dtype=np.float64)
            if rhs_arr.size > 0 and not np.all(np.isfinite(rhs_arr)):
                raise ValueError("MKLPardisoFactor.solve_L_unpermuted received non-finite rhs")
            if rhs_arr.ndim == 1:
                if rhs_arr.shape[0] != self._n:
                    raise ValueError(f"Expected rhs length {self._n}, got {rhs_arr.shape[0]}")
                b_c = np.array(rhs_arr, dtype=np.float64, order="C", copy=True)
                y_c = np.empty(self._n, dtype=np.float64)
                err = self._call_pardiso(331, 1, b_c, y_c)
                if err != 0:
                    raise RuntimeError(f"MKL PARDISO phase=331 failed with error={err}")
                return y_c
            if rhs_arr.ndim == 2:
                if rhs_arr.shape[0] != self._n:
                    raise ValueError(f"Expected rhs rows {self._n}, got {rhs_arr.shape[0]}")
                k = int(rhs_arr.shape[1])
                if k == 0:
                    return np.empty((self._n, 0), dtype=np.float64)
                b_f = np.array(rhs_arr, dtype=np.float64, order="F", copy=True)
                y_f = np.empty((self._n, k), dtype=np.float64, order="F")
                err = self._call_pardiso(331, k, b_f, y_f)
                if err != 0:
                    raise RuntimeError(f"MKL PARDISO phase=331 multi-rhs failed with error={err}")
                return y_f
            raise ValueError(f"Unsupported rhs ndim={rhs_arr.ndim}")

    def __call__(self, rhs: np.ndarray) -> np.ndarray:
        return self.solve(rhs)

    def materialize_cholmod_factor(self, *, ordering_method: str = "nesdis"):
        """仅在需要整网 Takahashi 选元求逆时，按需将当前数值系统物化为 CHOLMOD 因子以提取 ``L``。

        同稀疏模式下持久缓存 CHOLMOD 符号分析因子（``_cholmod_symbolic_factor``），
        坏数据多轮迭代重估后仅执行 ``cholesky_inplace`` 数值复分解，免去每轮重复图排序。
        """
        with self._get_lock():
            if self._closed or not self._factorized:
                return None
            if self._cholmod_materialized is not None:
                return self._cholmod_materialized
            if CHOLMOD_ANALYZE is None and CHOLMOD_CHOLESKY is None:
                return None
            try:
                # 优先直接利用缓存的上三角 CSR 还原对称 CSC 矩阵（包含均匀与非均匀对角阻尼）
                if self._a is not None:
                    # 跨实例复用进程级只读 CHOLMOD 符号因子与对称 CSC 映射（0-ULP 数学等价，取出后始终 copy 隔离分解）
                    if (
                        self._cholmod_symbolic_factor is None
                        or self._cholmod_symbolic_ordering != ordering_method
                        or self._cholmod_sym_csc_map is None
                    ):
                        cached_sym_fac, cached_sym_map = _lookup_cholmod_symbolic_cache(
                            self._n, self._ia, self._ja, ordering_method
                        )
                        if cached_sym_fac is not None and (
                            self._cholmod_symbolic_factor is None
                            or self._cholmod_symbolic_ordering != ordering_method
                        ):
                            self._cholmod_symbolic_factor = cached_sym_fac
                            self._cholmod_symbolic_ordering = ordering_method
                        if cached_sym_map is not None and self._cholmod_sym_csc_map is None:
                            self._cholmod_sym_csc_map = cached_sym_map

                    sym_map = self._cholmod_sym_csc_map
                    if (
                        sym_map is None
                        and NATIVE_UPPER_CSR_TO_SYM_CSC_MAP is not None
                        and IS_NATIVE_KERNELS_AVAILABLE()
                    ):
                        sym_map = NATIVE_UPPER_CSR_TO_SYM_CSC_MAP(self._n, self._ia, self._ja)
                        if sym_map is not None:
                            self._cholmod_sym_csc_map = sym_map
                    if sym_map is not None:
                        sym_ip, sym_idx, sym_src = sym_map
                        G_full = _build_canonical_csc_local(
                            np.ascontiguousarray(self._a[sym_src], dtype=np.float64),
                            sym_idx,
                            sym_ip,
                            self._n,
                        )
                    else:
                        ja_idx = self._ja.astype(np.intp, copy=False)
                        ia_idx = self._ia.astype(np.intp, copy=False)
                        Gu = SP_CSR_MATRIX(
                            (self._a, ja_idx, ia_idx),
                            shape=(self._n, self._n),
                        )
                        # 对称化：G = Gu + strict_upper(Gu).T，避免 setdiag 改写稀疏非零结构
                        G_full = (Gu + SP_TRIU(Gu, k=1).T).tocsc()

                    def _build_sym_pattern_csc():
                        if sym_map is not None:
                            s_ip, s_idx, _ = sym_map
                            return _build_canonical_csc_local(
                                np.ones(s_idx.size, dtype=np.float64),
                                s_idx,
                                s_ip,
                                self._n,
                            )
                        ja_p = self._ja.astype(np.intp, copy=False)
                        ia_p = self._ia.astype(np.intp, copy=False)
                        Gu_pat = SP_CSR_MATRIX(
                            (np.ones(self._a.size, dtype=np.float64), ja_p, ia_p),
                            shape=(self._n, self._n),
                        )
                        return (Gu_pat + SP_TRIU(Gu_pat, k=1).T).tocsc()

                    if CHOLMOD_ANALYZE is not None:
                        sym_fac = self._cholmod_symbolic_factor
                        if sym_fac is None or self._cholmod_symbolic_ordering != ordering_method:
                            # 基于全一超集结构矩阵做符号分析，防止首轮显式零被 Gu+Gu.T 消零导致后续原零位变非零时 cholesky_inplace 失配
                            G_pat = _build_sym_pattern_csc()
                            try:
                                sym_fac = CHOLMOD_ANALYZE(G_pat, ordering_method=ordering_method)
                            except Exception:
                                sym_fac = CHOLMOD_ANALYZE(G_pat)
                            self._cholmod_symbolic_factor = sym_fac
                            self._cholmod_symbolic_ordering = ordering_method
                            _store_cholmod_symbolic_cache(
                                self._n, self._ia, self._ja, ordering_method, sym_fac, sym_map
                            )
                        # 每次物化先拷贝独立 CHOLMOD 因子再原位分解，严禁直接暴露共享 _cholmod_symbolic_factor 句柄被后续轮次静默覆写
                        fac = sym_fac.copy() if hasattr(sym_fac, "copy") else sym_fac
                        try:
                            fac.cholesky_inplace(G_full)
                        except Exception as exc:
                            # 若为数值非正定错误则直接返回 None，严禁覆写全一超集符号缓存 _cholmod_symbolic_factor
                            if "positive definite" in str(exc).lower() or type(exc).__name__ == "CholmodNotPositiveDefiniteError":
                                return None
                            # 仅在外部结构不兼容时基于全一超集 G_pat 重建符号因子并重试一次
                            G_pat = _build_sym_pattern_csc()
                            try:
                                sym_fac = CHOLMOD_ANALYZE(G_pat, ordering_method=ordering_method)
                            except Exception:
                                sym_fac = CHOLMOD_ANALYZE(G_pat)
                            self._cholmod_symbolic_factor = sym_fac
                            self._cholmod_symbolic_ordering = ordering_method
                            _store_cholmod_symbolic_cache(
                                self._n, self._ia, self._ja, ordering_method, sym_fac, sym_map
                            )
                            fac = sym_fac.copy() if hasattr(sym_fac, "copy") else sym_fac
                            fac.cholesky_inplace(G_full)
                    else:
                        fac = CHOLMOD_CHOLESKY(G_full)
                    self._cholmod_materialized = fac
                    return fac
                if (
                    not self._has_nonuniform_damping
                    and self._last_aat_operand is not None
                    and CHOLMOD_ANALYZE_AAT is not None
                ):
                    try:
                        fac = CHOLMOD_ANALYZE_AAT(self._last_aat_operand, ordering_method=ordering_method)
                    except Exception:
                        fac = CHOLMOD_ANALYZE_AAT(self._last_aat_operand)
                    if self._last_damping > 0.0:
                        fac.cholesky_AAt_inplace(self._last_aat_operand, beta=self._last_damping)
                    else:
                        fac.cholesky_AAt_inplace(self._last_aat_operand)
                    self._cholmod_materialized = fac
                    return fac
            except Exception:
                return None
            return None

    def release_to_pool(self) -> bool:
        """若本句柄状态洁净且规模达标，将其符号分析核归还进程级 LRU 池复用；否则直接 close() 释放。"""
        with self._get_lock():
            if self._closed:
                return False
            can_pool = (
                not self._pt_dirty
                and self._pardiso is not None
                and self._n >= _PARDISO_SYMBOLIC_POOL_MIN_N
                and not sys.is_finalizing()
            )
            if can_pool:
                payload = {
                    "n": self._n,
                    "ia": self._ia,
                    "ja": self._ja,
                    "two_level_active": self._two_level_active,
                    "pt": self._pt,
                    "iparm": self._iparm,
                    "perm": self._perm,
                    "perm_valid": self._perm_valid,
                    "diag_idx": self._diag_idx,
                    "cholmod_symbolic_factor": self._cholmod_symbolic_factor,
                    "cholmod_symbolic_ordering": self._cholmod_symbolic_ordering,
                    "cholmod_sym_csc_map": self._cholmod_sym_csc_map,
                    "pardiso": self._pardiso,
                }
                if _release_pardiso_symbolic_payload(payload):
                    # 句柄所有权已移交池管理，置 _closed=True 并清空本地引用避免重复释放
                    self._closed = True
                    self._pt_dirty = False
                    self._factorized = False
                    self._numeric_version += 1
                    self._a = None
                    self._a_owned = False
                    self._base_diag = None
                    self._cholmod_materialized = None
                    self._cholmod_symbolic_factor = None
                    self._cholmod_symbolic_ordering = None
                    self._cholmod_sym_csc_map = None
                    self._upper_pattern = None
                    self._last_aat_operand = None
                    return True
        self.close()
        return False

    def close(self) -> None:
        with self._get_lock():
            if not self._closed:
                if not self._pt_dirty:
                    try:
                        self._call_pardiso(-1, 1, self._dummy, self._dummy, a_arr=self._dummy)
                    except Exception:
                        pass
                self._closed = True
                self._pt_dirty = False
                self._factorized = False
                self._numeric_version += 1
                self._a = None
                self._a_owned = False
                self._base_diag = None
                self._cholmod_materialized = None
                self._cholmod_symbolic_factor = None
                self._cholmod_symbolic_ordering = None
                self._cholmod_sym_csc_map = None
                self._upper_pattern = None
                self._last_aat_operand = None

    def __del__(self) -> None:
        if sys.is_finalizing():
            return
        try:
            # 引用计数归零时外部已无任何存活持有者，优先将洁净符号核安全归还进程级 LRU 池复用
            self.release_to_pool()
        except Exception:
            pass


class MKLPardisoSymIndefFactor:
    """轻量对称不定选主元 MKL PARDISO 求解器（``mtype=-2``，支持 1e14–1e16 病态热力/比焓子块同结构符号复用）。

    采用 Bunch-Kaufman 1×1/2×2 选主元 + 缩放与加权匹配（``iparm[10]=1, iparm[12]=1``）+ 2 步迭代精化（``iparm[7]=2``），
    中小矩阵（``n < 2048``）使用单线程消除 OpenMP 同步开销，精度不低于 SuperLU 且同稀疏结构仅执行一次 ``phase=11`` 符号分析。
    """

    def __init__(self, n: int, ia: np.ndarray, ja: np.ndarray, a_init: Optional[np.ndarray] = None):
        self._closed = True
        self._pardiso = None
        self._n = int(n)
        self._ia = np.ascontiguousarray(ia, dtype=np.int32)
        self._ja = np.ascontiguousarray(ja, dtype=np.int32)
        self._pt = np.zeros(64, dtype=np.int64)
        self._iparm = np.zeros(64, dtype=np.int32)
        self._perm = np.zeros(self._n, dtype=np.int32)
        self._dummy = np.zeros(1, dtype=np.float64)
        with _MKL_PROBE_LOCK:
            if not is_mkl_pardiso_available() or _MKL_PARDISO_FN is None:
                raise RuntimeError("MKL PARDISO is not available")
            self._pardiso = _MKL_PARDISO_FN
        self._iparm[0] = 1   # 非默认参数
        self._iparm[1] = 2   # METIS 填充最小重排
        self._iparm[7] = 2   # 最多 2 步迭代精化保障 1e15 病态精度
        self._iparm[9] = 8   # 对称不定小主元扰动门限 1e-8
        self._iparm[10] = 1  # 启用矩阵缩放
        self._iparm[12] = 1  # 启用加权匹配改善极端病态对角占优
        self._iparm[34] = 1  # 0-based CSR 索引
        self._closed = False
        a_sym = (
            np.ascontiguousarray(a_init, dtype=np.float64)
            if (a_init is not None and int(np.asarray(a_init).size) == int(self._ja.size))
            else np.ones(self._ja.size, dtype=np.float64)
        )
        err = self._call(11, a_sym, self._dummy, self._dummy)
        if err != 0:
            self.close()
            raise RuntimeError(f"MKL PARDISO mtype=-2 phase=11 failed with error={err}")

    def _call(self, phase_val: int, a_arr: np.ndarray, b_arr: np.ndarray, x_arr: np.ndarray) -> int:
        if self._closed or self._pardiso is None:
            return -1
        _ensure_mkl_local_threads(1 if self._n < 2048 else _MKL_CLASSIC_THREADS)
        maxfct = ctypes.c_int32(1)
        mnum = ctypes.c_int32(1)
        mtype = ctypes.c_int32(-2)
        ph = ctypes.c_int32(phase_val)
        n_c = ctypes.c_int32(self._n)
        nrhs = ctypes.c_int32(1)
        msglvl = ctypes.c_int32(0)
        err = ctypes.c_int32(0)
        self._pardiso(
            self._pt.ctypes.data_as(_C_VOID_P),
            ctypes.byref(maxfct),
            ctypes.byref(mnum),
            ctypes.byref(mtype),
            ctypes.byref(ph),
            ctypes.byref(n_c),
            a_arr.ctypes.data_as(_C_DBL_P),
            self._ia.ctypes.data_as(_C_INT32_P),
            self._ja.ctypes.data_as(_C_INT32_P),
            self._perm.ctypes.data_as(_C_INT32_P),
            ctypes.byref(nrhs),
            self._iparm.ctypes.data_as(_C_INT32_P),
            ctypes.byref(msglvl),
            b_arr.ctypes.data_as(_C_DBL_P),
            x_arr.ctypes.data_as(_C_DBL_P),
            ctypes.byref(err),
        )
        return int(err.value)

    def matches_pattern(self, n: int, ia: np.ndarray, ja: np.ndarray) -> bool:
        """检查上三角 CSR 结构是否与当前已分析符号句柄逐位一致。"""
        if self._closed or int(n) != self._n:
            return False
        if int(ia.size) != int(self._ia.size) or int(ja.size) != int(self._ja.size):
            return False
        if ia is self._ia and ja is self._ja:
            return True
        return bool(np.array_equal(ia, self._ia) and np.array_equal(ja, self._ja))

    def factorize_and_solve(self, a: np.ndarray, rhs: np.ndarray) -> Optional[np.ndarray]:
        """复用已缓存符号句柄执行 phase=23 联合数值分解与选主元回代；失败返回 None。"""
        if self._closed:
            return None
        a_c = np.ascontiguousarray(a, dtype=np.float64)
        b_c = np.ascontiguousarray(rhs, dtype=np.float64)
        if a_c.size != self._ja.size or b_c.size != self._n:
            return None
        x_out = np.empty(self._n, dtype=np.float64)
        err = self._call(23, a_c, b_c, x_out)
        if err != 0 or not bool(np.isfinite(x_out).all()):
            return None
        return x_out

    def close(self) -> int:
        """调用 phase=-1 释放底层 C 内存并清零句柄指针 pt，返回 MKL 错误码。"""
        if self._closed or self._pardiso is None:
            return 0
        rc = 0
        try:
            rc = self._call(-1, self._dummy, self._dummy, self._dummy)
        except Exception:
            rc = -999
        self._pt.fill(0)
        self._closed = True
        return rc

    def __del__(self) -> None:
        if sys.is_finalizing():
            return
        try:
            self.close()
        except Exception:
            pass
