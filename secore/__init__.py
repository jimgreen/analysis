"""State-estimation calculation modules."""

import os as _os

# OpenBLAS（numpy/scipy 自带与 scikit-sparse/CHOLMOD 随包两份）在 DLL 加载时读取 OPENBLAS_NUM_THREADS，
# 未设置时默认占满全部逻辑核，并与 MKL PARDISO 线程池争抢 CPU。实测：装有 MKL 时大系统走 PARDISO，
# CHOLMOD 主要承担小系统与回退路径，3 万维以下多线程分解更慢、多右端半边回代任何规模都更慢，
# 端到端 1 线程与 4 线程持平，故默认 1；仅在无 MKL 且需计算 5 万维以上大网时建议显式设为 4。
DEFAULT_OPENBLAS_NUM_THREADS = "1"


def configure_blas_threads(default: str = DEFAULT_OPENBLAS_NUM_THREADS) -> str:
    """设置 OpenBLAS 线程数默认值并返回最终生效值；用户已显式设置的环境变量优先，不被覆盖。

    须在 numpy / scikit-sparse 首次导入之前调用才对相应 OpenBLAS 生效（本包导入时自动调用）；
    若 numpy 等已先于本包导入，另由 :func:`limit_loaded_openblas_threads` 在运行期补设。
    """
    current = _os.environ.get("OPENBLAS_NUM_THREADS")
    if current is None or not str(current).strip():
        _os.environ["OPENBLAS_NUM_THREADS"] = str(default)
    return _os.environ["OPENBLAS_NUM_THREADS"]


_OPENBLAS_SETTERS = (
    "scipy_openblas_set_num_threads64_",
    "scipy_openblas_set_num_threads",
    "openblas_set_num_threads64_",
    "openblas_set_num_threads",
)


def limit_loaded_openblas_threads(num_threads=None) -> int:
    """对进程内已加载的 OpenBLAS（numpy / scipy / scikit-sparse 随包）运行期设置线程数，返回成功设置的库个数。

    OpenBLAS 只在动态库加载时读取 ``OPENBLAS_NUM_THREADS``：若调用方先 ``import numpy`` 再导入本包，
    环境变量默认值已失效，numpy 的 OpenBLAS 会以全部逻辑核运行。多线程归约顺序不固定带来浮点级差异，
    实测足以把交直流 BDR 推向另一条删除路径（20000 节点算例 16 次/383 步/32s 变为 46 次/790 步/60s），
    并与 MKL PARDISO 争抢 CPU。此处仅处理已导入包的随包动态库（不主动加载新库），任何失败静默跳过。
    """
    import sys as _sys

    if num_threads is None:
        try:
            num_threads = int(str(_os.environ.get("OPENBLAS_NUM_THREADS", DEFAULT_OPENBLAS_NUM_THREADS)).strip())
        except ValueError:
            return 0
    try:
        n_thr = max(1, int(num_threads))
    except (TypeError, ValueError):
        return 0
    try:
        import ctypes as _ctypes
        import glob as _glob
    except Exception:
        return 0
    done = 0
    seen = set()
    for pkg in ("numpy", "scipy", "sksparse"):
        mod = _sys.modules.get(pkg)
        mod_file = getattr(mod, "__file__", None) if mod is not None else None
        if not mod_file:
            continue
        pkg_dir = _os.path.dirname(mod_file)
        for lib_dir in (_os.path.join(_os.path.dirname(pkg_dir), pkg + ".libs"), _os.path.join(pkg_dir, ".libs")):
            for pattern in ("*openblas*.dll", "*openblas*.so*", "*openblas*.dylib"):
                for path in _glob.glob(_os.path.join(lib_dir, pattern)):
                    key = _os.path.normcase(_os.path.abspath(path))
                    if key in seen:
                        continue
                    seen.add(key)
                    try:
                        lib = _ctypes.CDLL(path)
                    except Exception:
                        continue
                    for sym in _OPENBLAS_SETTERS:
                        fn = getattr(lib, sym, None)
                        if fn is None:
                            continue
                        try:
                            fn.argtypes = [_ctypes.c_int]
                            fn.restype = None
                            fn(n_thr)
                            done += 1
                        except Exception:
                            pass
                        break
    return done


configure_blas_threads()
limit_loaded_openblas_threads()
