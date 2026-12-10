"""oneMKL 条件数值可复现（CNR）配置单元测试：多线程 PARDISO 归约顺序随调度变化会使 BDR 逐次分叉。"""

from __future__ import annotations

import pytest

from secore import mkl_pardiso as mp


class _FakeFn:
    def __init__(self, impl):
        self.impl = impl
        self.calls = []
        self.argtypes = None
        self.restype = None

    def __call__(self, *args):
        self.calls.append(args)
        return self.impl(*args)


class _FakeLib:
    def __init__(self, set_rc: int = 0, honor: bool = True):
        self.state = {"branch": 0}

        def _set(v):
            if honor:
                self.state["branch"] = int(v)
            return set_rc

        def _get(_branch):
            return self.state["branch"]

        self.MKL_CBWR_Set = _FakeFn(_set)
        self.MKL_CBWR_Get = _FakeFn(_get)


def test_cnr_default_off_and_auto(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MKL_CBWR", raising=False)
    monkeypatch.delenv("SE_MKL_CNR", raising=False)
    lib_def = _FakeLib()
    assert mp._configure_mkl_cnr(lib_def) == "auto"
    assert lib_def.MKL_CBWR_Set.calls == [(mp._MKL_CBWR_AUTO,)]
    assert lib_def.state["branch"] == mp._MKL_CBWR_AUTO

    monkeypatch.setenv("SE_MKL_CNR", "off")
    lib_off = _FakeLib()
    assert mp._configure_mkl_cnr(lib_off) == "off"
    assert lib_off.MKL_CBWR_Set.calls == []

    monkeypatch.setenv("SE_MKL_CNR", "auto")
    lib = _FakeLib()
    assert mp._configure_mkl_cnr(lib) == "auto"
    assert lib.MKL_CBWR_Set.calls == [(mp._MKL_CBWR_AUTO,)]
    assert lib.state["branch"] == mp._MKL_CBWR_AUTO


def test_cnr_compatible_and_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MKL_CBWR", raising=False)
    monkeypatch.setenv("SE_MKL_CNR", "compatible")
    lib = _FakeLib()
    assert mp._configure_mkl_cnr(lib) == "compatible"
    assert lib.state["branch"] == mp._MKL_CBWR_COMPATIBLE

    monkeypatch.setenv("SE_MKL_CNR", "off")
    lib_off = _FakeLib()
    assert mp._configure_mkl_cnr(lib_off) == "off"
    assert lib_off.MKL_CBWR_Set.calls == []


def test_cnr_respects_user_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MKL_CBWR", "AVX2")
    lib = _FakeLib()
    assert mp._configure_mkl_cnr(lib) == "env:AVX2"
    assert lib.MKL_CBWR_Set.calls == []


def test_cnr_failure_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MKL_CBWR", raising=False)
    monkeypatch.setenv("SE_MKL_CNR", "auto")
    lib = _FakeLib(set_rc=-3, honor=False)
    out = mp._configure_mkl_cnr(lib)
    assert out.startswith("failed:")

    class _NoCnrLib:
        pass

    assert mp._configure_mkl_cnr(_NoCnrLib()) == "unsupported"
