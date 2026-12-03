"""综合能源系统分析（潮流、状态估计、事故分析、频率仿真、厂站绘图）MCP 服务包。"""

from __future__ import annotations

from mcpcore.server import create_mcp_server, main, mcp

__all__ = (
    "create_mcp_server",
    "main",
    "mcp",
)
