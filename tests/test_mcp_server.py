# -*- coding: utf-8 -*-
"""综合能源系统分析 MCP 服务（mcpcore, mcp 2.4.1 / 2026-07-28）全功能回归测试。"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import tomllib
import unittest
from typing import Any, Dict

from starlette.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from mcpcore.server import build_streamable_http_app, create_mcp_server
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

SAMPLE_AC4_OVERLOAD_MODEL_TEXT = """<Model>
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
# 1 br_1 1 2 0.050 0.200 0.002 1
# 2 br_2 2 3 0.060 0.240 0.002 1
# 3 br_3 3 4 0.050 0.220 0.002 1
</ACBranch>
<ACGenerator>
@ idx name node control_type p_set q_set v_set alpha run_stat
# 1 gen_1 1 SLACK 0.0 0.0 110.0 1.0 1
</ACGenerator>
<ACLoad>
@ idx name node pbase pv0 pv1 pv2 qbase qv0 qv1 qv2 run_stat
# 1 load_1 2 120.0 1.0 0.0 0.0 40.0 1.0 0.0 0.0 1
# 2 load_2 3 150.0 1.0 0.0 0.0 60.0 1.0 0.0 0.0 1
# 3 load_3 4 180.0 1.0 0.0 0.0 70.0 1.0 0.0 0.0 1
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
        lines.append(f"# {m_idx} m_pf_probe ACNode bus_2 V 100.0 1 9999.0")
    lines.append("</Measurement>")
    return "\n".join(lines) + "\n"


def _extract_tool_payload(call_result: Any) -> Dict[str, Any]:
    """解析 mcp 2.4.1 CallToolResult 中的 JSON 负载。"""
    structured = getattr(call_result, "structured_content", None)
    if isinstance(structured, dict):
        if "result" in structured and len(structured) == 1 and isinstance(structured["result"], dict):
            return structured["result"]
        return structured
    content = getattr(call_result, "content", None)
    if isinstance(content, list) and content:
        text = getattr(content[0], "text", None)
        if isinstance(text, str):
            return json.loads(text)
    raise AssertionError(f"无法解析 MCP Tool 返回结果: {call_result!r}")


class TestAnalysisMCPServer(unittest.TestCase):
    """验证 mcp 2.4.1 MCPServer 注册、全部 12 工具与 3 资源、stdio 与 Streamable HTTP 2026-07-28 协议。"""

    def test_pyproject_python311_and_mcp_packaging(self) -> None:
        data = tomllib.loads((ROOT_DIR / "pyproject.toml").read_text(encoding="utf-8"))
        project = data["project"]
        self.assertEqual(project["requires-python"], ">=3.11")
        deps = project["dependencies"]
        self.assertTrue(any(d.lower().startswith("mcp>=2.4.1") for d in deps))
        self.assertEqual(project["scripts"]["hybrid-analysis-mcp"], "mcpcore.server:main")
        self.assertIn("mcpcore", data["tool"]["setuptools"]["packages"]["find"]["include"])
        self.assertEqual(data["tool"]["ruff"]["target-version"], "py311")

    def test_mcp_server_registers_all_tools_and_resources(self) -> None:
        server = create_mcp_server()
        tools = asyncio.run(server.list_tools())
        tool_names = {t.name for t in tools}
        expected_tools = {
            "get_system_capabilities",
            "list_project_data_files",
            "inspect_efile",
            "get_algorithm_parameters",
            "run_power_flow",
            "screen_power_flow_solvability",
            "restore_power_flow_feasibility",
            "run_state_estimation",
            "analyze_observability_and_prefilter",
            "run_contingency_analysis",
            "simulate_frequency_response",
            "render_station_svg",
        }
        self.assertEqual(expected_tools, tool_names)
        for t in tools:
            self.assertIsNotNone(t.annotations)

        resources = asyncio.run(server.list_resources())
        resource_uris = {str(r.uri) for r in resources}
        self.assertTrue(
            {"energy://capabilities", "energy://parameters/lf", "energy://parameters/se"}.issubset(resource_uris)
        )

    def test_mcp_tools_end_to_end(self) -> None:
        server = create_mcp_server()
        with tempfile.TemporaryDirectory() as td:
            tmp_path = Path(td)

            # 1. get_system_capabilities & resource
            caps = _extract_tool_payload(asyncio.run(server.call_tool("get_system_capabilities", {})))
            self.assertEqual(caps["python_requirement"], ">=3.11")
            self.assertEqual(caps["mcp_protocol_version"], "2026-07-28")
            self.assertIn("ill_conditioned_power_flow", caps["capabilities"])
            self.assertIn("state_estimation", caps["capabilities"])

            res_caps = list(asyncio.run(server.read_resource("energy://capabilities")))
            self.assertTrue(res_caps and "hybrid-energy-analysis" in str(res_caps[0].content))

            # 2. list_project_data_files
            sample_e = tmp_path / "demo.e"
            sample_e.write_text(SAMPLE_AC4_MODEL_TEXT, encoding="utf-8")
            listing = _extract_tool_payload(
                asyncio.run(server.call_tool("list_project_data_files", {"directory": str(tmp_path)}))
            )
            self.assertTrue(listing["exists"])
            self.assertGreaterEqual(listing["total_files"], 1)

            # 3. inspect_efile
            inspected = _extract_tool_payload(
                asyncio.run(
                    server.call_tool(
                        "inspect_efile",
                        {"efile_text": SAMPLE_AC4_MODEL_TEXT, "table_names": ["ACNode", "ACBranch"], "preview_rows": 2},
                    )
                )
            )
            self.assertEqual(inspected["table_count"], 5)
            self.assertEqual(inspected["filtered_table_count"], 2)
            self.assertEqual(len(inspected["tables"][0]["preview_rows"]), 2)

            # 4. get_algorithm_parameters & resources
            params = _extract_tool_payload(asyncio.run(server.call_tool("get_algorithm_parameters", {"kind": "all"})))
            self.assertIn("lf", params)
            self.assertIn("se", params)
            res_lf = list(asyncio.run(server.read_resource("energy://parameters/lf")))
            res_se = list(asyncio.run(server.read_resource("energy://parameters/se")))
            self.assertTrue(res_lf and "tol" in str(res_lf[0].content))
            self.assertTrue(res_se and "bad_threshold" in str(res_se[0].content))

            # 5. run_power_flow (espr mode)
            pf = _extract_tool_payload(
                asyncio.run(
                    server.call_tool(
                        "run_power_flow",
                        {"model_text": SAMPLE_AC4_MODEL_TEXT, "solver_mode": "espr", "max_rows": 10},
                    )
                )
            )
            self.assertTrue(pf["converged"])
            self.assertEqual(pf["return_code"], 0)
            self.assertEqual(pf["solver_mode"], "espr")
            self.assertEqual(pf["subsystems"]["ac"]["node_count"], 4)

            # 6. screen_power_flow_solvability
            screen_ok = _extract_tool_payload(
                asyncio.run(server.call_tool("screen_power_flow_solvability", {"model_text": SAMPLE_AC4_MODEL_TEXT}))
            )
            self.assertEqual(screen_ok["engine"], "hybrid_electric")
            self.assertEqual(str(screen_ok["verdict"]).lower(), "solvable")

            # 7. restore_power_flow_feasibility (on overloaded unsolvable AC4)
            restore_res = _extract_tool_payload(
                asyncio.run(
                    server.call_tool(
                        "restore_power_flow_feasibility",
                        {"model_text": SAMPLE_AC4_OVERLOAD_MODEL_TEXT, "safety_margin": 1.04},
                    )
                )
            )
            self.assertEqual(restore_res["engine"], "hybrid_electric")
            self.assertTrue(restore_res["restored"])
            self.assertTrue(restore_res["post_nr_converged"])

            # 8. run_state_estimation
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
            self.assertTrue(se["converged"])
            self.assertTrue(se["observable"])
            self.assertGreaterEqual(se["removed_bad_data_count"], 1)
            self.assertTrue(out_se_e.exists() and out_se_e.stat().st_size > 0)

            # 9. analyze_observability_and_prefilter
            meas_pf_text = _build_ac4_meas_text(tmp_path, inject_bad=False, inject_pf_probe=True)
            obs_pf = _extract_tool_payload(
                asyncio.run(
                    server.call_tool(
                        "analyze_observability_and_prefilter",
                        {"model_text": SAMPLE_AC4_MODEL_TEXT, "meas_text": meas_pf_text},
                    )
                )
            )
            self.assertTrue(obs_pf["observability"]["observable"])
            self.assertGreaterEqual(obs_pf["prefilter"]["total_prefiltered"], 1)

            # 10. run_contingency_analysis
            ca = _extract_tool_payload(
                asyncio.run(
                    server.call_tool(
                        "run_contingency_analysis",
                        {"model_text": SAMPLE_AC4_MODEL_TEXT, "limit_text": SAMPLE_AC4_LIMIT_TEXT, "scan_n1": True},
                    )
                )
            )
            self.assertTrue(ca["scan_n1"])
            self.assertIn("risk_level", ca)

            # 11. simulate_frequency_response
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
            self.assertLess(freq["summary"]["nadir_hz"], 50.0)
            self.assertGreater(freq["summary"]["nadir_hz"], 48.0)

            # 12. render_station_svg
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
            self.assertEqual(svg_res["node_count"], 4)
            self.assertEqual(svg_res["edge_count"], 4)
            self.assertTrue(out_svg.exists())
            self.assertIn("<svg", svg_res["svg_content"])

    def test_streamable_http_modern_2026_protocol(self) -> None:
        """验证 Streamable HTTP `/mcp`、`/api/mcp` 与 `/health` 原生支持 2026-07-28 无状态协议。"""
        app = build_streamable_http_app(stateless_http=True, json_response=True)
        headers = {
            "Accept": "application/json, text/event-stream",
            "MCP-Protocol-Version": "2026-07-28",
        }
        meta = {
            "io.modelcontextprotocol/protocolVersion": "2026-07-28",
            "io.modelcontextprotocol/clientCapabilities": {},
            "io.modelcontextprotocol/clientInfo": {"name": "unittest-mcp-client", "version": "1.0"},
        }
        with TestClient(app, base_url="http://127.0.0.1:8000") as client:
            r_health = client.get("/health")
            self.assertEqual(r_health.status_code, 200)
            self.assertEqual(r_health.json()["protocol_version"], "2026-07-28")

            for ep in ("/mcp", "/api/mcp"):
                r_disc = client.post(
                    ep,
                    headers={**headers, "MCP-Method": "server/discover"},
                    json={"jsonrpc": "2.0", "id": 1, "method": "server/discover", "params": {"_meta": meta}},
                )
                self.assertEqual(r_disc.status_code, 200, msg=r_disc.text)
                disc = r_disc.json()
                self.assertIn("2026-07-28", disc["result"]["supportedVersions"])
                self.assertEqual(
                    disc["result"]["_meta"]["io.modelcontextprotocol/serverInfo"]["name"],
                    "hybrid-energy-analysis",
                )

                r_tools = client.post(
                    ep,
                    headers={**headers, "MCP-Method": "tools/list"},
                    json={"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {"_meta": meta}},
                )
                self.assertEqual(r_tools.status_code, 200, msg=r_tools.text)
                names = {t["name"] for t in r_tools.json()["result"]["tools"]}
                self.assertEqual(len(names), 12)
                self.assertIn("screen_power_flow_solvability", names)
                self.assertIn("restore_power_flow_feasibility", names)

                r_call = client.post(
                    ep,
                    headers={**headers, "MCP-Method": "tools/call", "MCP-Name": "get_system_capabilities"},
                    json={
                        "jsonrpc": "2.0",
                        "id": 3,
                        "method": "tools/call",
                        "params": {"name": "get_system_capabilities", "arguments": {}, "_meta": meta},
                    },
                )
                self.assertEqual(r_call.status_code, 200, msg=r_call.text)
                call_res = r_call.json()["result"]
                self.assertFalse(call_res.get("isError", False))

    def test_mcp_stdio_jsonrpc_modern_discover_and_tools(self) -> None:
        """启动真实 python -m mcpcore 子进程，验证 stdio 无 stdout 污染与最新 2025-11-25 握手协议互通。"""
        payload = (
            "\n".join(
                [
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": 1,
                            "method": "initialize",
                            "params": {
                                "protocolVersion": "2025-11-25",
                                "capabilities": {},
                                "clientInfo": {"name": "unittest-mcp-client", "version": "1.0"},
                            },
                        }
                    ),
                    json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
                    json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}),
                ]
            )
            + "\n"
        )
        proc = subprocess.run(
            [sys.executable, "-m", "mcpcore", "--transport", "stdio"],
            input=payload,
            capture_output=True,
            text=True,
            encoding="utf-8",
            cwd=str(ROOT_DIR),
            timeout=20,
            check=False,
        )
        lines = [line for line in proc.stdout.splitlines() if line.strip()]
        self.assertGreaterEqual(len(lines), 2, msg=f"rc={proc.returncode}, stdout={proc.stdout!r}, stderr={proc.stderr!r}")
        disc_resp = json.loads(lines[0])
        self.assertEqual(disc_resp["id"], 1)
        self.assertEqual(disc_resp["result"]["protocolVersion"], "2025-11-25")
        self.assertEqual(disc_resp["result"]["serverInfo"]["name"], "hybrid-energy-analysis")

        tools_resp = json.loads(lines[1])
        self.assertEqual(tools_resp["id"], 2)
        names = {item["name"] for item in tools_resp["result"]["tools"]}
        self.assertEqual(len(names), 12)
        self.assertIn("screen_power_flow_solvability", names)


if __name__ == "__main__":
    unittest.main()
