"""第十四轮：已加载 OpenBLAS 的运行期线程数限制（numpy 先于 secore 导入时环境变量已失效）。"""

from __future__ import annotations

import ctypes
import glob
import os

import numpy as np
import pytest

import secore


def _numpy_openblas_getter():
    base = os.path.dirname(os.path.dirname(np.__file__))
    for path in glob.glob(os.path.join(base, "numpy.libs", "*openblas*")) + glob.glob(
        os.path.join(os.path.dirname(np.__file__), ".libs", "*openblas*")
    ):
        try:
            lib = ctypes.CDLL(path)
        except OSError:
            continue
        for name in ("scipy_openblas_get_num_threads64_", "scipy_openblas_get_num_threads", "openblas_get_num_threads"):
            fn = getattr(lib, name, None)
            if fn is not None:
                return fn
    return None


def test_limit_loaded_openblas_threads_sets_numpy_pool():
    getter = _numpy_openblas_getter()
    if getter is None:
        pytest.skip("当前 numpy 未随包 OpenBLAS")
    assert secore.limit_loaded_openblas_threads(2) >= 1
    assert getter() == 2
    assert secore.limit_loaded_openblas_threads(1) >= 1
    assert getter() == 1


def test_limit_loaded_openblas_threads_rejects_bad_values():
    assert secore.limit_loaded_openblas_threads("abc") == 0
