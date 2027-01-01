"""综合能源系统分析 MCP Server（基于官方 mcp 2.x MCPServer，支持 2026-07-28 无状态协议）。

支持三种标准 MCP 传输模式：
- ``stdio``（默认）：供 Antigravity、Claude Desktop、Cursor 等本地 AI 客户端直接拉起；
- ``streamable-http``：现代无状态 HTTP MCP 服务端点（同时开放 ``/mcp``、``/api/mcp`` 与 ``GET /health``）；
- ``sse``：Server-Sent Events MCP 服务端点（默认 ``/sse``）。
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, TypeVar

from mcp.server.mcpserver import MCPServer
from mcp.server.transport_security import TransportSecuritySettings
from mcp_types import ToolAnnotations
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from mcpcore import service

_T = TypeVar("_T")
_STDOUT_REDIRECT_LOCK = threading.RLock()
_STDOUT_REDIRECT_DEPTH = 0
_STDOUT_ORIGINAL: Any = None

MCP_SERVER_VERSION = "0.2.0"

_READONLY_ANN = ToolAnnotations(
    read_only_hint=True,
    destructive_hint=False,
    idempotent_hint=True,
    open_world_hint=False,
)
_COMPUTE_ANN = ToolAnnotations(
    read_only_hint=False,
    destructive_hint=False,
    idempotent_hint=True,
    open_world_hint=False,
)


def _run_silent_stdout(func: Callable[..., _T], *args: Any, **kwargs: Any) -> _T:
    """线程安全地将底层求解器标准输出重定向至 stderr，防止并发竞态导致 sys.stdout 永久偏移。"""
    global _STDOUT_REDIRECT_DEPTH, _STDOUT_ORIGINAL
    with _STDOUT_REDIRECT_LOCK:
        if _STDOUT_REDIRECT_DEPTH == 0:
            _STDOUT_ORIGINAL = sys.stdout
            sys.stdout = sys.stderr
        _STDOUT_REDIRECT_DEPTH += 1
    try:
        return func(*args, **kwargs)
    finally:
        with _STDOUT_REDIRECT_LOCK:
            _STDOUT_REDIRECT_DEPTH -= 1
            if _STDOUT_REDIRECT_DEPTH == 0 and _STDOUT_ORIGINAL is not None:
                sys.stdout = _STDOUT_ORIGINAL
                _STDOUT_ORIGINAL = None


def create_mcp_server(
    *,
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "WARNING",
) -> MCPServer:
    """创建并注册全部 12 个综合能源分析 Tools 与 3 个 Resources 的 MCPServer 实例。"""
    server = MCPServer(
        name="hybrid-energy-analysis",
        title="Hybrid Energy System Analysis MCP",
        version=MCP_SERVER_VERSION,
        instructions=(
            "综合能源系统分析 MCP 服务（MCP 2026-07-28），支持交直流电力及天然气、热力、氢能/水力、蒸汽多能耦合网络的"
            "统一潮流计算、高可靠病态潮流三阶段求解/可解性判别/最小代价恢复、稀疏状态估计（含零阻抗开关支路、"
            "交流电流有效值二阶切向曲率增广、预过滤、可观测性补齐与分桶坏数据辨识）、N-0/N-1 静态安全分析、"
            "一次调频时域仿真、E-file 检视与厂站正交拓扑 SVG 绘图。"
        ),
        log_level=log_level,
    )

    @server.tool(annotations=_READONLY_ANN)
    def get_system_capabilities() -> Dict[str, Any]:
        """获取分析引擎运行环境、Python/MCP 版本、原生/稀疏加速内核状态、支持能域与默认数据路径。"""
        return _run_silent_stdout(service.get_system_capabilities)

    @server.tool(annotations=_READONLY_ANN)
    def list_project_data_files(
        directory: Optional[str] = None,
        extensions: Optional[List[str]] = None,
        max_files: int = 200,
    ) -> Dict[str, Any]:
        """扫描项目 data 目录或指定目录下的模型 (.e)、量测 (.meas)、参数 (.para) 与安全限值 (.calmt) 文件。"""
        return _run_silent_stdout(
            service.list_project_data_files,
            directory=directory,
            extensions=extensions,
            max_files=max_files,
        )

    @server.tool(annotations=_READONLY_ANN)
    def inspect_efile(
        file_path: Optional[str] = None,
        efile_text: Optional[str] = None,
        table_names: Optional[List[str]] = None,
        preview_rows: int = 10,
    ) -> Dict[str, Any]:
        """解析 E-file 文件或内联文本，返回数据表清单、表头、行数及前若干行预览。"""
        return _run_silent_stdout(
            service.inspect_efile,
            file_path=file_path,
            efile_text=efile_text,
            table_names=table_names,
            preview_rows=preview_rows,
        )

    @server.tool(annotations=_READONLY_ANN)
    def get_algorithm_parameters(
        kind: str = "all",
        lf_parameter_file: Optional[str] = None,
        se_parameter_file: Optional[str] = None,
    ) -> Dict[str, Any]:
        """读取潮流计算 ('lf')、状态估计 ('se') 或全部 ('all') 算法参数配置；默认文件缺失时自动返回内置标准默认值。"""
        return _run_silent_stdout(
            service.get_algorithm_parameters,
            kind=kind,
            lf_parameter_file=lf_parameter_file,
            se_parameter_file=se_parameter_file,
        )

    @server.tool(annotations=_READONLY_ANN)
    def run_power_flow(
        model_file: Optional[str] = None,
        model_text: Optional[str] = None,
        parameter_file: Optional[str] = None,
        tol: Optional[float] = None,
        max_iter: Optional[int] = None,
        min_voltage: Optional[float] = None,
        linear_solver: Optional[str] = None,
        solver_mode: str = "auto",
        enforce_q_limits: bool = False,
        result_mode: str = "full",
        max_rows: int = 100,
    ) -> Dict[str, Any]:
        """执行交直流及气/热/氢/水/蒸汽多能统一潮流计算；支持标准 NR / ESPR 病态求解模式与无功限值 PV–PQ 切换。"""
        return _run_silent_stdout(
            service.run_power_flow,
            model_file=model_file,
            model_text=model_text,
            parameter_file=parameter_file,
            tol=tol,
            max_iter=max_iter,
            min_voltage=min_voltage,
            linear_solver=linear_solver,
            solver_mode=solver_mode,
            enforce_q_limits=enforce_q_limits,
            result_mode=result_mode,
            max_rows=max_rows,
        )

    @server.tool(annotations=_READONLY_ANN)
    def screen_power_flow_solvability(
        model_file: Optional[str] = None,
        model_text: Optional[str] = None,
        parameter_file: Optional[str] = None,
        tol: float = 1e-8,
        enable_homotopy_verify: bool = True,
    ) -> Dict[str, Any]:
        """对交直流混联（含纯 AC/DC）或六域多能流断面执行两层零假阳性可解性判别，输出可解结论、裕度与瓶颈能域。"""
        return _run_silent_stdout(
            service.screen_power_flow_solvability,
            model_file=model_file,
            model_text=model_text,
            parameter_file=parameter_file,
            tol=tol,
            enable_homotopy_verify=enable_homotopy_verify,
        )

    @server.tool(annotations=_READONLY_ANN)
    def restore_power_flow_feasibility(
        model_file: Optional[str] = None,
        model_text: Optional[str] = None,
        parameter_file: Optional[str] = None,
        tol: float = 1e-8,
        safety_margin: float = 1.04,
        v_safe: float = 0.0,
        pot_safe_ratio: float = 0.0,
        max_rows: int = 100,
    ) -> Dict[str, Any]:
        """对不可解或病态交直流/六域多能流断面执行最小代价可行性恢复，返回控制动作清单与恢复后潮流收敛校核。"""
        return _run_silent_stdout(
            service.restore_power_flow_feasibility,
            model_file=model_file,
            model_text=model_text,
            parameter_file=parameter_file,
            tol=tol,
            safety_margin=safety_margin,
            v_safe=v_safe,
            pot_safe_ratio=pot_safe_ratio,
            max_rows=max_rows,
        )

    @server.tool(annotations=_COMPUTE_ANN)
    def run_state_estimation(
        model_file: Optional[str] = None,
        model_text: Optional[str] = None,
        meas_file: Optional[str] = None,
        meas_text: Optional[str] = None,
        parameter_file: Optional[str] = None,
        remove_bad_data: bool = True,
        flat_start: Optional[bool] = None,
        tol: Optional[float] = None,
        max_iter: Optional[int] = None,
        bad_threshold: Optional[float] = None,
        max_remove: Optional[int] = None,
        max_remove_per_round: Optional[int] = None,
        enable_measurement_prefilter: Optional[bool] = None,
        result_mode: str = "summary",
        output_e_file: Optional[str] = None,
        max_rows: int = 100,
    ) -> Dict[str, Any]:
        """执行多能/交直流/微电网稀疏状态估计（含零阻抗开关支路、交流电流有效值曲率增广、预过滤、可观测性补齐与 BDR）。"""
        return _run_silent_stdout(
            service.run_state_estimation,
            model_file=model_file,
            model_text=model_text,
            meas_file=meas_file,
            meas_text=meas_text,
            parameter_file=parameter_file,
            remove_bad_data=remove_bad_data,
            flat_start=flat_start,
            tol=tol,
            max_iter=max_iter,
            bad_threshold=bad_threshold,
            max_remove=max_remove,
            max_remove_per_round=max_remove_per_round,
            enable_measurement_prefilter=enable_measurement_prefilter,
            result_mode=result_mode,
            output_e_file=output_e_file,
            max_rows=max_rows,
        )

    @server.tool(annotations=_READONLY_ANN)
    def analyze_observability_and_prefilter(
        model_file: Optional[str] = None,
        model_text: Optional[str] = None,
        meas_file: Optional[str] = None,
        meas_text: Optional[str] = None,
        parameter_file: Optional[str] = None,
        max_rows: int = 100,
    ) -> Dict[str, Any]:
        """仅执行量测预过滤诊断与网络可观测性秩分析，快速定位异常量测原因分类与不可观自由度。"""
        return _run_silent_stdout(
            service.analyze_observability_and_prefilter,
            model_file=model_file,
            model_text=model_text,
            meas_file=meas_file,
            meas_text=meas_text,
            parameter_file=parameter_file,
            max_rows=max_rows,
        )

    @server.tool(annotations=_COMPUTE_ANN)
    def run_contingency_analysis(
        model_file: Optional[str] = None,
        model_text: Optional[str] = None,
        limit_file: Optional[str] = None,
        limit_text: Optional[str] = None,
        scan_n1: bool = True,
        parameter_file: Optional[str] = None,
        n0_output_file: Optional[str] = None,
        n1_output_file: Optional[str] = None,
        calc_info_file: Optional[str] = None,
        max_rows: int = 100,
    ) -> Dict[str, Any]:
        """执行交直流 N-0 基态越限校核与 N-1 预想故障开断静态安全分析，返回风险等级、风险明细并可选导出标准 E-file 结果。"""
        return _run_silent_stdout(
            service.run_contingency_analysis,
            model_file=model_file,
            model_text=model_text,
            limit_file=limit_file,
            limit_text=limit_text,
            scan_n1=scan_n1,
            parameter_file=parameter_file,
            n0_output_file=n0_output_file,
            n1_output_file=n1_output_file,
            calc_info_file=calc_info_file,
            max_rows=max_rows,
        )

    @server.tool(annotations=_READONLY_ANN)
    def simulate_frequency_response(
        system: Dict[str, Any],
        disturbance: Dict[str, Any],
        duration_s: float = 30.0,
        dt_s: float = 0.05,
        diesels: Optional[List[Dict[str, Any]]] = None,
        storages: Optional[List[Dict[str, Any]]] = None,
        max_points: int = 200,
    ) -> Dict[str, Any]:
        """执行功率缺额扰动下含多台柴发调速器与构网型储能的一次调频时域仿真，返回频率最低点、稳态频差及降采样时序曲线。"""
        return _run_silent_stdout(
            service.simulate_frequency_response,
            system=system,
            disturbance=disturbance,
            duration_s=duration_s,
            dt_s=dt_s,
            diesels=diesels,
            storages=storages,
            max_points=max_points,
        )

    @server.tool(annotations=_COMPUTE_ANN)
    def render_station_svg(
        model_file: Optional[str] = None,
        model_text: Optional[str] = None,
        output_svg_file: Optional[str] = None,
        title: str = "厂站接线图",
        include_svg_content: bool = True,
    ) -> Dict[str, Any]:
        """解析 E-file 厂站接线并渲染正交布线 SVG 拓扑图，可保存到指定路径并返回节点/支路/交叉统计与 SVG 文本。"""
        return _run_silent_stdout(
            service.render_station_svg,
            model_file=model_file,
            model_text=model_text,
            output_svg_file=output_svg_file,
            title=title,
            include_svg_content=include_svg_content,
        )

    @server.resource("energy://capabilities", mime_type="application/json")
    def resource_capabilities() -> str:
        """只读资源：综合能源分析引擎能力与环境信息 JSON。"""
        return json.dumps(_run_silent_stdout(service.get_system_capabilities), ensure_ascii=False, indent=2)

    @server.resource("energy://parameters/lf", mime_type="application/json")
    def resource_lf_parameters() -> str:
        """只读资源：潮流计算默认算法参数 JSON。"""
        return json.dumps(
            _run_silent_stdout(service.get_algorithm_parameters, kind="lf"),
            ensure_ascii=False,
            indent=2,
        )

    @server.resource("energy://parameters/se", mime_type="application/json")
    def resource_se_parameters() -> str:
        """只读资源：状态估计默认算法参数 JSON。"""
        return json.dumps(
            _run_silent_stdout(service.get_algorithm_parameters, kind="se"),
            ensure_ascii=False,
            indent=2,
        )

    return server


def build_streamable_http_app(
    server: Optional[MCPServer] = None,
    *,
    host: str = "127.0.0.1",
    primary_path: str = "/mcp",
    alias_path: str = "/api/mcp",
    stateless_http: bool = True,
    json_response: bool = True,
    transport_security: Optional[TransportSecuritySettings] = None,
) -> ASGIApp:
    """构建支持 `/mcp`、`/api/mcp` 别名路由与 `GET /health` 的 Streamable HTTP ASGI 应用（完整保留 lifespan）。"""
    srv = server or create_mcp_server()
    sec = transport_security or TransportSecuritySettings(enable_dns_rebinding_protection=False)
    inner_app = srv.streamable_http_app(
        streamable_http_path=primary_path,
        stateless_http=stateless_http,
        json_response=json_response,
        transport_security=sec,
        host=host,
    )

    class _StreamableHTTPWrapper:
        """转发 ASGI lifespan 与 HTTP 请求，附加 /health 与 /api/mcp 别名支持。"""

        def __init__(self, app: ASGIApp) -> None:
            self._app = app
            self.router = getattr(app, "router", None)

        async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
            if scope["type"] == "http":
                path = scope.get("path", "")
                if path == "/health" and scope.get("method", "GET").upper() == "GET":
                    resp = JSONResponse(
                        {
                            "status": "ok",
                            "service": "hybrid-energy-analysis",
                            "version": MCP_SERVER_VERSION,
                            "transport": "streamable-http",
                            "protocol_version": "2026-07-28",
                            "endpoints": [primary_path, alias_path],
                        }
                    )
                    await resp(scope, receive, send)
                    return
                if alias_path and path == alias_path:
                    scope = dict(scope)
                    scope["path"] = primary_path
                    if "raw_path" in scope:
                        scope["raw_path"] = primary_path.encode("utf-8")
            await self._app(scope, receive, send)

    return _StreamableHTTPWrapper(inner_app)


mcp = create_mcp_server()


def main(argv: Optional[Sequence[str]] = None) -> int:
    """MCP 服务命令行入口，支持 stdio / streamable-http / sse 三种传输模式。"""
    parser = argparse.ArgumentParser(
        prog="hybrid-analysis-mcp",
        description="综合能源系统分析 MCP 服务（支持潮流、病态潮流判别/恢复、状态估计、N-1 安全分析、一次调频与 SVG 绘图）。",
    )
    parser.add_argument(
        "--transport",
        choices=("stdio", "streamable-http", "sse"),
        default="stdio",
        help="MCP 传输协议（默认: stdio）。",
    )
    parser.add_argument("--host", default="127.0.0.1", help="HTTP/SSE 绑定主机地址（默认: 127.0.0.1）。")
    parser.add_argument("--port", type=int, default=8000, help="HTTP/SSE 监听端口（默认: 8000）。")
    parser.add_argument("--path", default="/mcp", help="Streamable HTTP 主端点路径（默认: /mcp，同时兼容 /api/mcp）。")
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"),
        default="WARNING",
        help="服务端日志级别（默认: WARNING）。",
    )
    args = parser.parse_args(argv)
    if args.port < 1 or args.port > 65535:
        parser.error(f"--port 必须在 [1, 65535] 范围内，当前为: {args.port}")

    server = create_mcp_server(log_level=args.log_level)
    if args.transport == "streamable-http":
        import uvicorn

        app = build_streamable_http_app(
            server,
            host=args.host,
            primary_path=args.path,
            alias_path="/api/mcp",
            stateless_http=True,
            json_response=True,
        )
        uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level.lower())
    elif args.transport == "sse":
        server.run(transport="sse", host=args.host, port=args.port)
    else:
        server.run(transport="stdio")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
