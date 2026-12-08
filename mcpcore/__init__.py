"""综合能源系统分析（潮流、状态估计、事故分析、频率仿真、厂站绘图）MCP 服务包。"""

from __future__ import annotations

# 先于 numpy 加载设置 OpenBLAS 线程默认值（覆盖 `python -m mcpcore` 与 `hybrid-analysis-mcp` 两种启动方式）
from secore import configure_blas_threads as _configure_blas_threads

_configure_blas_threads()

from mcpcore.server import create_mcp_server, main, mcp  # noqa: E402

__all__ = (
    "create_mcp_server",
    "main",
    "mcp",
)
