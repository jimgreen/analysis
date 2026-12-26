"""支持可选跨平台 C++17/OpenMP 原生微内核（``secore._native``）的打包脚本。

- Windows（MSVC）：使用 ``/O2 /std:c++17 /openmp /utf-8``（通用 x86_64 指令集，兼容 Intel / AMD 及中文 Windows 代码页 936）；
- Linux / macOS（GCC / Clang）：使用 ``-O3 -std=c++17 -fopenmp``（兼容 x86_64 / ARM64）；
- 扩展标记为 ``optional=True``，无编译器的目标环境仍可顺利完成安装并自动回退纯 Python 实现。
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


def _native_source_digest(path: Path) -> str:
    """计算原生源码摘要（统一换行为 LF 后的 SHA-256 前 16 位），编译期注入扩展供运行期比对，防止过期二进制被误用。"""
    data = path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()[:16]


_NATIVE_SRC = Path(__file__).resolve().parent / "secore" / "_native.cpp"
_NATIVE_DIGEST = _native_source_digest(_NATIVE_SRC) if _NATIVE_SRC.exists() else "unknown"


class _OptionalBuildExt(build_ext):
    """按编译器自动注入通用优化与 OpenMP 选项；编译失败时优雅回退纯 Python。"""

    def build_extensions(self):
        ctype = self.compiler.compiler_type
        for ext in self.extensions:
            if ctype == "msvc":
                # 强制 /utf-8：避免中文 Windows（代码页 936）下将 UTF-8 中文注释误解码并吞掉后续换行符引发 C4819 / 语法错误
                ext.extra_compile_args = ["/O2", "/std:c++17", "/openmp", "/utf-8"]
            elif ctype == "mingw32":
                # Windows 便携 MinGW-w64 GCC：编译选项与 Linux GCC 完全一致；
                # 链接时 -static 静态并入 libgomp/libstdc++/libgcc/libwinpthread，
                # 使 .pyd 仅依赖 python3XX.dll 与系统 UCRT，无需随包分发运行时 DLL。
                ext.extra_compile_args = ["-O3", "-std=c++17", "-fopenmp"]
                ext.extra_link_args = ["-fopenmp", "-static"]
            elif sys.platform == "darwin":
                ext.extra_compile_args = ["-O3", "-std=c++17"]
            else:
                ext.extra_compile_args = ["-O3", "-std=c++17", "-fopenmp"]
                ext.extra_link_args = ["-fopenmp"]
        super().build_extensions()


ext_modules = [
    Extension(
        name="secore._native",
        sources=["secore/_native.cpp"],
        language="c++",
        optional=True,
        # 以裸标识符传入、源码内字符串化，规避 MSVC / GCC 对带引号宏值的转义差异
        define_macros=[("SE_NATIVE_SRC_SHA256", "h" + _NATIVE_DIGEST)],
    )
]

setup(
    ext_modules=ext_modules,
    cmdclass={"build_ext": _OptionalBuildExt},
)
