"""第七轮：OpenBLAS 线程数默认值须先于 numpy / scikit-sparse 加载生效且不覆盖用户显式设置。"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

_PROBE = r"""
import json, os, sys
import {pkg}
out = {{"env": os.environ.get("OPENBLAS_NUM_THREADS"), "numpy_loaded_before": {numpy_first}}}
try:
    import ctypes, pathlib, sksparse.cholmod as c
    ob = ctypes.WinDLL(str(pathlib.Path(c.__file__).parent / ".libs" / "openblas.dll")) if sys.platform == "win32" else None
    if ob is not None:
        ob.openblas_get_num_threads.restype = ctypes.c_int
        out["cholmod_openblas_threads"] = int(ob.openblas_get_num_threads())
except Exception:
    pass
print("PROBE:" + json.dumps(out))
"""


def _probe(pkg: str, env_value=None, numpy_first: bool = False) -> dict:
    env = dict(os.environ)
    env.pop("OPENBLAS_NUM_THREADS", None)
    if env_value is not None:
        env["OPENBLAS_NUM_THREADS"] = env_value
    code = ("import numpy\n" if numpy_first else "") + _PROBE.format(pkg=pkg, numpy_first=numpy_first)
    out = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), env=env, capture_output=True, text=True, check=True)
    line = next(l for l in reversed(out.stdout.splitlines()) if l.startswith("PROBE:"))
    return json.loads(line[len("PROBE:"):])


@pytest.mark.parametrize("pkg", ["secore", "lfcore", "model"])
def test_package_import_sets_openblas_default_before_numpy(pkg):
    r = _probe(pkg)
    assert r["env"] == "1"
    if "cholmod_openblas_threads" in r:
        assert r["cholmod_openblas_threads"] == 1


def test_explicit_openblas_setting_is_respected():
    r = _probe("secore", env_value="4")
    assert r["env"] == "4"
    if "cholmod_openblas_threads" in r:
        assert r["cholmod_openblas_threads"] == 4


@pytest.mark.skipif(importlib.util.find_spec("mcp") is None, reason="mcp 未安装")
def test_mcpcore_entry_sets_openblas_default():
    assert _probe("mcpcore")["env"] == "1"


def test_configure_blas_threads_helper(monkeypatch):
    import secore

    monkeypatch.delenv("OPENBLAS_NUM_THREADS", raising=False)
    assert secore.configure_blas_threads() == "1"
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "  ")
    assert secore.configure_blas_threads("2") == "2"
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "6")
    assert secore.configure_blas_threads() == "6"
