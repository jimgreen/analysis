"""State-estimation calculation modules."""

import os as _os

# OpenBLAS（numpy/scipy 自带与 scikit-sparse/CHOLMOD 随包两份）在 DLL 加载时读取 OPENBLAS_NUM_THREADS，
# 未设置时默认占满全部逻辑核，并与 MKL PARDISO 线程池争抢 CPU。实测：装有 MKL 时大系统走 PARDISO，
# CHOLMOD 主要承担小系统与回退路径，3 万维以下多线程分解更慢、多右端半边回代任何规模都更慢，
# 端到端 1 线程与 4 线程持平，故默认 1；仅在无 MKL 且需计算 5 万维以上大网时建议显式设为 4。
DEFAULT_OPENBLAS_NUM_THREADS = "1"


def configure_blas_threads(default: str = DEFAULT_OPENBLAS_NUM_THREADS) -> str:
    """设置 OpenBLAS 线程数默认值并返回最终生效值；用户已显式设置的环境变量优先，不被覆盖。

    须在 numpy / scikit-sparse 首次导入之前调用才对相应 OpenBLAS 生效（本包导入时自动调用）。
    """
    current = _os.environ.get("OPENBLAS_NUM_THREADS")
    if current is None or not str(current).strip():
        _os.environ["OPENBLAS_NUM_THREADS"] = str(default)
    return _os.environ["OPENBLAS_NUM_THREADS"]


configure_blas_threads()
