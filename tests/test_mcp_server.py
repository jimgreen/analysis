# -*- coding: utf-8 -*-
"""综合能源系统分析 MCP 服务（mcpcore）全功能与 Python >=3.11 兼容性回归测试。"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import subprocess
import sys
import tomllib
from typing import Any, Dict

import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from mcpcore.server import create_mcp_server
from mcpcore import service


SAMPLE_AC4_MODEL_TEXT = """<Model>
@ p_base u_unit p_unit i_unit
# 100.0 kV MW kA
</Model>
<ACNode>
@ idx name vbase voltage angle isl run_stat
# 1 bus_1 110.0 110.0 0.0 1 1
# 2 bus_2 110.0 110.0 0.0 1 1
# 3 bus_3 110.0 110.0 0.0 1 1
# 4 bus_4 110.0 110.0 0.0 1 1
</ACNode>
<ACBranch>
@ idx name i_node j_node r x b run_stat
# 1 br_1 1 2 0.008 0.030 0.010 1
# 2 br_2 2 3 0.009 0.035 0.010 1
# 3 br_3 3 4 0.007 0.028 0.010 1
# 4 br_4 1 4 0.010 0.032 0.010 1
</ACBranch>
<ACGenerator>
@ idx name node control_type p_set q_set v_set alpha run_stat
# 1 gen_1 1 SLACK 0.0 0.0 112.0 1.0 1
</ACGenerator>
<ACLoad>
@ idx name node pbase pv0 pv1 pv2 qbase qv0 qv1 qv2 run_stat
# 1 load_1 2 25.0 1.0 0.0 0.0 8.0 1.0 0.0 0.0 1
# 2 load_2 3 30.0 1.0 0.0 0.0 10.0 1.0 0.0 0.0 1
# 3 load_3 4 20.0 1.0 0.0 0.0 6.0 1.0 0.0 0.0 1
</ACLoad>
"""

SAMPLE_AC4_LIMIT_TEXT = """<ACNode>
@ idx name v_min v_max
# 1 bus_1 0.90 1.10
# 2 bus_2 0.90 1.10
# 3 bus_3 0.90 1.10
# 4 bus_4 0.90 1.10
</ACNode>
"""


def _build_ac4_meas_text(tmp_path: Path, *, inject_bad: bool = True, inject_pf_probe: bool = False) -> str:
    """基于 4 节点交流算例精确潮流结果构造标准 .meas 量测文本。"""
    from lfcore.ac_lf import ACPowerFlowCalc
    from model.ac_array_model import build_ac_ppc_from_e_file

    e_file = tmp_path / "ac4_for_meas.e"
    e_file.write_text(SAMPLE_AC4_MODEL_TEXT, encoding="utf-8")
    ppc = build_ac_ppc_from_e_file(e_file)
    calc = ACPowerFlowCalc(ppc, parameters=service._default_lf_parameters(), keep_node_objects=False, verbose=False)
    calc.prepare()
    assert calc.run(result_mode="array") == 0

    bus_res = calc.result["bus"]
    br_res = calc.result["branch"]
    p_base = float(calc.ppc["base"]["p_base"])

    lines = ["<Measurement>", "@ idx name dev_type dev_name meas_type weight valid value"]
    m_idx = 1
    for i in range(bus_res.shape[0]):
        err = 60.0 if (inject_bad and i == 2) else 0.0
        lines.append(f"# {m_idx} m_{m_idx} ACNode bus_{i + 1} V 100.0 1 {bus_res[i, 2] * bus_res[i, 1] + err:.6f}")
        m_idx += 1
    for i in range(br_res.shape[0]):
        for mtype, col in (("P_FROM", 7), ("Q_FROM", 8), ("P_TO", 10), ("Q_TO", 11)):
            lines.append(f"# {m_idx} m_{m_idx} ACBranch br_{i + 1} {mtype} 25.0 1 {br_res[i, col] * p_base:.6f}")
            m_idx += 1
    if inject_pf_probe:
        # 注入极端越限电压探针（9999 kV），验证预过滤捕获
        lines.append(f"# {m_idx} m_pf_probe ACNode bus_2 V 100.0 1 9999.0")
    lines.append("</Measurement>")
    return "\n".join(lines) + "\n"


def _extract_tool_payload(call_result: Any) -> Dict[str, Any]:
    """兼容不同版本 FastMCP call_tool 返回格式并解析 JSON 负载。"""
    if isinstance(call_result, tuple) and len(call_result) == 2:
        content_list, structured = call_result
        if isinstance(structured, dict):
            if "result" in structured and len(structured) == 1 and isinstance(structured["result"], dict):
                return structured["result"]
            return structured
        if isinstance(content_list, list) and content_list:
            text = getattr(content_list[0], "text", None)
            if isinstance(text, str):
                return json.loads(text)
    if isinstance(call_result, list) and call_result:
        first = call_result[0]
        text = getattr(first, "text", None)
        if isinstance(text, str):
            return json.loads(text)
    if isinstance(call_result, dict):
        return call_result
    raise AssertionError(f"无法解析 MCP Tool 返回结果: {call_result!r}")


def test_pyproject_python311_and_mcp_packaging():
    """验证 pyproject.toml 声明 Python >=3.11、包含 mcp 依赖、mcpcore 包及 CLI 入口。"""
    data = tomllib.loads((ROOT_DIR / "pyproject.toml").read_text(encoding="utf-8"))
    project = data["project"]
    assert project["requires-python"] == ">=3.11"
    deps = project["dependencies"]
    assert any(d.lower().startswith("mcp") for d in deps)
    assert project["scripts"]["hybrid-analysis-mcp"] == "mcpcore.server:main"
    assert "mcpcore" in data["tool"]["setuptools"]["packages"]["find"]["include"]
    assert data["tool"]["ruff"]["target-version"] == "py311"


def test_mcp_server_registers_all_tools_and_resources():
    """验证 FastMCP 实例完整注册 10 个核心 Tools 与 3 个只读 Resources。"""
    server = create_mcp_server()
    tools = asyncio.run(server.list_tools())
    tool_names = {t.name for t in tools}
    expected_tools = {
        "get_system_capabilities",
        "list_project_data_files",
        "inspect_efile",
        "get_algorithm_parameters",
        "run_power_flow",
        "run_state_estimation",
        "analyze_observability_and_prefilter",
        "run_contingency_analysis",
        "simulate_frequency_response",
        "render_station_svg",
    }
    assert expected_tools == tool_names

    resources = asyncio.run(server.list_resources())
    resource_uris = {str(r.uri) for r in resources}
    assert {
        "energy://capabilities",
        "energy://parameters/lf",
        "energy://parameters/se",
    }.issubset(resource_uris)


def test_mcp_tools_end_to_end(tmp_path: Path):
    """通过 FastMCP call_tool 与 read_resource 端到端验证全部 10 个工具与 3 个资源。"""
    server = create_mcp_server()

    # 1. get_system_capabilities & resource
    caps = _extract_tool_payload(asyncio.run(server.call_tool("get_system_capabilities", {})))
    assert caps["python_requirement"] == ">=3.11"
    assert "power_flow" in caps["capabilities"]
    assert "state_estimation" in caps["capabilities"]

    res_caps = asyncio.run(server.read_resource("energy://capabilities"))
    assert res_caps and "hybrid-energy-analysis" in str(res_caps[0].content)

    # 2. list_project_data_files
    sample_e = tmp_path / "demo.e"
    sample_e.write_text(SAMPLE_AC4_MODEL_TEXT, encoding="utf-8")
    listing = _extract_tool_payload(
        asyncio.run(server.call_tool("list_project_data_files", {"directory": str(tmp_path)}))
    )
    assert listing["exists"] is True
    assert listing["total_files"] >= 1

    # 3. inspect_efile
    inspected = _extract_tool_payload(
        asyncio.run(
            server.call_tool(
                "inspect_efile",
                {"efile_text": SAMPLE_AC4_MODEL_TEXT, "table_names": ["ACNode", "ACBranch"], "preview_rows": 2},
            )
        )
    )
    assert inspected["table_count"] == 5
    assert inspected["filtered_table_count"] == 2
    assert len(inspected["tables"][0]["preview_rows"]) == 2

    # 4. get_algorithm_parameters & resources
    params = _extract_tool_payload(asyncio.run(server.call_tool("get_algorithm_parameters", {"kind": "all"})))
    assert "lf" in params and "se" in params
    assert params["lf"]["parameters"]["tol"] > 0
    assert params["se"]["parameters"]["bad_threshold"] > 0

    res_lf = asyncio.run(server.read_resource("energy://parameters/lf"))
    res_se = asyncio.run(server.read_resource("energy://parameters/se"))
    assert res_lf and "tol" in str(res_lf[0].content)
    assert res_se and "bad_threshold" in str(res_se[0].content)

    # 5. run_power_flow
    pf = _extract_tool_payload(
        asyncio.run(server.call_tool("run_power_flow", {"model_text": SAMPLE_AC4_MODEL_TEXT, "max_rows": 10}))
    )
    assert pf["converged"] is True
    assert pf["return_code"] == 0
    assert pf["subsystems"]["ac"]["node_count"] == 4
    assert pf["subsystems"]["ac"]["converged"] is True

    # 6. run_state_estimation (含坏数据剔除与结果 E-file 导出)
    meas_text = _build_ac4_meas_text(tmp_path, inject_bad=True, inject_pf_probe=False)
    out_se_e = tmp_path / "se_out.e"
    se = _extract_tool_payload(
        asyncio.run(
            server.call_tool(
                "run_state_estimation",
                {
                    "model_text": SAMPLE_AC4_MODEL_TEXT,
                    "meas_text": meas_text,
                    "remove_bad_data": True,
                    "flat_start": True,
                    "output_e_file": str(out_se_e),
                },
            )
        )
    )
    assert se["converged"] is True
    assert se["observable"] is True
    assert se["removed_bad_data_count"] >= 1
    assert out_se_e.exists() and out_se_e.stat().st_size > 0

    # 7. analyze_observability_and_prefilter (含极端越限预过滤探针)
    meas_pf_text = _build_ac4_meas_text(tmp_path, inject_bad=False, inject_pf_probe=True)
    obs_pf = _extract_tool_payload(
        asyncio.run(
            server.call_tool(
                "analyze_observability_and_prefilter",
                {"model_text": SAMPLE_AC4_MODEL_TEXT, "meas_text": meas_pf_text},
            )
        )
    )
    assert obs_pf["observability"]["observable"] is True
    assert obs_pf["prefilter"]["enabled"] is True
    assert obs_pf["prefilter"]["total_prefiltered"] >= 1
    assert obs_pf["prefilter"]["reason_counts"].get("voltage_out_of_range", 0) >= 1

    # 8. run_contingency_analysis (N-0 + N-1)
    ca = _extract_tool_payload(
        asyncio.run(
            server.call_tool(
                "run_contingency_analysis",
                {
                    "model_text": SAMPLE_AC4_MODEL_TEXT,
                    "limit_text": SAMPLE_AC4_LIMIT_TEXT,
                    "scan_n1": True,
                },
            )
        )
    )
    assert ca["scan_n1"] is True
    assert "risk_level" in ca
    assert isinstance(ca["n0_risk_count"], int)
    assert isinstance(ca["n1_risk_count"], int)

    # 9. simulate_frequency_response
    freq = _extract_tool_payload(
        asyncio.run(
            server.call_tool(
                "simulate_frequency_response",
                {
                    "system": {"f_nom_hz": 50.0, "s_base_mw": 20.0, "inertia_s": 4.0, "damping_mw_per_hz": 1.0},
                    "disturbance": {"start_s": 1.0, "deficit_mw": 2.0},
                    "duration_s": 10.0,
                    "dt_s": 0.05,
                    "diesels": [
                        {
                            "name": "dg_1",
                            "reserve_mw": 3.0,
                            "droop_mw_per_hz": 4.0,
                            "time_constant_s": 1.5,
                            "ramp_mw_per_s": 1.0,
                        }
                    ],
                    "storages": [
                        {
                            "name": "bess_1",
                            "discharge_limit_mw": 2.0,
                            "charge_limit_mw": 2.0,
                            "droop_mw_per_hz": 5.0,
                            "energy_mwh": 2.0,
                        }
                    ],
                    "max_points": 50,
                },
            )
        )
    )
    assert freq["summary"]["nadir_hz"] < 50.0
    assert freq["summary"]["nadir_hz"] > 48.0
    assert freq["summary"]["returned_points"] <= 51
    assert len(freq["series"]["time_s"]) == freq["summary"]["returned_points"]

    # 10. render_station_svg
    out_svg = tmp_path / "station.svg"
    svg_res = _extract_tool_payload(
        asyncio.run(
            server.call_tool(
                "render_station_svg",
                {
                    "model_text": SAMPLE_AC4_MODEL_TEXT,
                    "output_svg_file": str(out_svg),
                    "title": "测试4节点站",
                    "include_svg_content": True,
                },
            )
        )
    )
    assert svg_res["node_count"] == 4
    assert svg_res["edge_count"] == 4
    assert out_svg.exists()
    assert "<svg" in svg_res["svg_content"]


def test_mcp_stdio_jsonrpc_handshake():
    """启动真实 python -m mcpcore 子进程，验证 stdio JSON-RPC initialize 与 tools/list 握手无 stdout 污染。"""
    proc = subprocess.Popen(
        [sys.executable, "-m", "mcpcore", "--transport", "stdio"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        cwd=str(ROOT_DIR),
    )
    try:
        assert proc.stdin is not None and proc.stdout is not None
        init_req = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "pytest-mcp-client", "version": "1.0"},
            },
        }
        proc.stdin.write(json.dumps(init_req) + "\n")
        proc.stdin.flush()
        init_line = proc.stdout.readline()
        assert init_line, f"MCP 服务未返回 initialize 响应，stderr={proc.stderr.read() if proc.stderr else ''}"
        init_resp = json.loads(init_line)
        assert init_resp["id"] == 1
        assert "result" in init_resp
        assert init_resp["result"]["serverInfo"]["name"] == "hybrid-energy-analysis"

        proc.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")
        proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}) + "\n")
        proc.stdin.flush()
        tools_line = proc.stdout.readline()
        assert tools_line
        tools_resp = json.loads(tools_line)
        assert tools_resp["id"] == 2
        names = {item["name"] for item in tools_resp["result"]["tools"]}
        assert "run_power_flow" in names
        assert "run_state_estimation" in names
        assert len(names) == 10
    finally:
        try:
            proc.terminate()
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
