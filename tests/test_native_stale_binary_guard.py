"""原生微内核过期二进制防护回归测试：源码摘要校验与过期时回退纯 Python。"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from secore import native_kernels as nk


def test_native_source_digest_normalizes_line_endings(tmp_path: Path) -> None:
    """CRLF 与 LF 版本源码应得到相同摘要（与 setup.py 注入规则一致）。"""
    a = tmp_path / "a.cpp"
    b = tmp_path / "b.cpp"
    a.write_bytes(b"int f();\r\nint g();\r\n")
    b.write_bytes(b"int f();\nint g();\n")
    da = nk.native_source_digest(a)
    assert da is not None and da.startswith("h") and len(da) == 17
    assert da == nk.native_source_digest(b)
    assert nk.native_source_digest(tmp_path / "missing.cpp") is None


def test_check_native_source_match_detects_stale_binary() -> None:
    """缺少摘要（旧构建）或摘要不符的模块应判为过期；摘要一致或源码缺失时可用。"""
    ok, reason = nk.check_native_source_match(SimpleNamespace(), expected="h0123456789abcdef")
    assert not ok and "missing SOURCE_SHA256" in reason
    ok, reason = nk.check_native_source_match(SimpleNamespace(SOURCE_SHA256="hffffffffffffffff"), expected="h0123456789abcdef")
    assert not ok and "!=" in reason
    ok, _ = nk.check_native_source_match(SimpleNamespace(SOURCE_SHA256="h0123456789abcdef"), expected="h0123456789abcdef")
    assert ok
    src = Path(nk.__file__).resolve().with_name("_native.cpp")
    if src.exists():
        ok, _ = nk.check_native_source_match(SimpleNamespace(SOURCE_SHA256=nk.native_source_digest(src)))
        assert ok


def test_loaded_native_module_matches_source_when_enabled() -> None:
    """若当前环境启用了原生内核，其编译摘要必须与源码一致（过期二进制不得被启用）。"""
    if nk.is_native_kernels_available():
        ok, reason = nk.check_native_source_match(nk._NATIVE_MOD)
        assert ok, reason


def test_setup_msvc_enables_utf8_source_charset() -> None:
    """setup.py 的 MSVC 分支必须显式传入 /utf-8，防止中文 Windows（代码页 936）编译 UTF-8 源码报错。"""
    setup_path = Path(nk.__file__).resolve().parent.parent / "setup.py"
    src = setup_path.read_text(encoding="utf-8")
    assert '"/utf-8"' in src or "'/utf-8'" in src
