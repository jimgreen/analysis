"""支持 ``python -m mcpcore`` 直接启动综合能源系统分析 MCP 服务。"""

from __future__ import annotations

from mcpcore.server import main

if __name__ == "__main__":
    raise SystemExit(main())
