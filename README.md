# Hybrid Power System Analysis

综合能源系统（交直流电力、天然气、热力、氢能/水力、蒸汽及多能耦合）潮流计算、状态估计与安全分析引擎，支持以 Python 库或标准 **MCP (Model Context Protocol)** 服务供 AI 调用。

## 核心模块

- **多能/交直流潮流计算**：`lfcore`（AC/DC/气/热/氢/水/蒸汽及多能耦合统一潮流）
- **多能/交直流状态估计**：`secore`（量测预过滤、可观测性分析、伪量测生成、WLS/稳健估计、BDR 坏数据辨识、紧零注入流形投影）
- **多能流网络模型**：`model`
- **静态安全与 N-1 事故分析**：`cacore`
- **厂站接线正交拓扑 SVG 绘图**：`drawcore`
- **一次调频时域仿真**：`simu`
- **MCP AI 服务封装**：`mcpcore`
- **E-file 读取、算法参数与单位系统**：根目录模块

代码保留原有的顶层模块接口（例如 `from lfcore.ac_lf import ...`），在仓库根目录运行脚本或安装可编辑包后即可使用。

## 环境与安装

- **Python 版本要求**：`>= 3.11`（已在 Python 3.11 与 Python 3.14 双环境全量验证）
- **核心依赖**：`numpy>=1.24`、`scipy>=1.11`、`mcp>=1.12.0`

```bash
pip install -e .
```

可选加速后端与运行环境变量：

| 环境变量 | 默认 | 说明 |
|---|---|---|
| `OPENBLAS_NUM_THREADS` | `1` | 导入 `secore` / `lfcore` / `model` / `mcpcore` 时自动设置（已显式设置则不覆盖），须先于 numpy 生效；无 MKL 且计算 5 万维以上大网时建议设为 `4` |
| `SE_LINEAR_SOLVER` | `auto` | 稀疏正规方程后端：`auto` / `pardiso` / `cholmod` / `scipy` |
| `SE_MKL_NUM_THREADS` | 物理核估算（≤8） | MKL PARDISO 线程数 |
| `SE_UNDAMPED_FAIL_PREDICT_LIMIT` | `4` | 无阻尼 SPD 分解失败预判上限（误判被证实后自动停用；`0` 关闭） |

- MKL PARDISO：`pip install mkl`
- CHOLMOD：需 `scikit-sparse 0.4.x`（0.5 起移除了 `analyze_AAt` / `cholesky_AAt` 等接口，不兼容）

## MCP 服务使用指南

### 1. 启动方式

安装后可通过 `python -m mcpcore` 或命令行入口 `hybrid-analysis-mcp` 启动，支持三种标准 MCP 传输协议：

```bash
# 1) stdio 模式（默认，适配 Antigravity / Claude Desktop / Cursor 等本地 AI 客户端）
python -m mcpcore --transport stdio

# 2) streamable-http 模式（现代 HTTP MCP 端点，默认 /mcp）
python -m mcpcore --transport streamable-http --host 127.0.0.1 --port 8000

# 3) SSE 模式（兼容旧版 SSE MCP 客户端，默认 /sse）
python -m mcpcore --transport sse --host 127.0.0.1 --port 8000
```

### 2. AI 客户端 `mcp_config.json` 配置示例

```json
{
  "mcpServers": {
    "hybrid-energy-analysis": {
      "command": "python",
      "args": ["-m", "mcpcore", "--transport", "stdio"],
      "cwd": "d:/codex/analysis"
    }
  }
}
```

### 3. 已暴露的 MCP Tools（10 个）与 Resources（3 个）

| 名称 | 类型 | 功能说明 |
| :--- | :---: | :--- |
| `get_system_capabilities` | Tool | 获取 Python 版本、原生/MKL/CHOLMOD 加速状态、支持能域与默认数据路径 |
| `list_project_data_files` | Tool | 扫描项目或指定目录下的 `.e` / `.meas` / `.para` / `.calmt` 数据文件 |
| `inspect_efile` | Tool | 解析 E-file 文件或内联文本的表清单、表头、行数与预览 |
| `get_algorithm_parameters` | Tool | 读取潮流（`lf`）或状态估计（`se`）算法参数（缺省文件时自动返回内置默认值） |
| `run_power_flow` | Tool | 执行交直流及气/热/氢/水/蒸汽多能统一潮流计算（支持文件路径或内联文本） |
| `run_state_estimation` | Tool | 执行完整状态估计、坏数据辨识（BDR）并可选导出标准结果 E-file |
| `analyze_observability_and_prefilter` | Tool | 快速执行量测预过滤诊断与网络可观测性秩分析 |
| `run_contingency_analysis` | Tool | 执行交直流 N-0 基态越限校核与 N-1 预想故障开断扫描 |
| `simulate_frequency_response` | Tool | 执行多柴发调速器与构网型储能一次调频时域仿真 |
| `render_station_svg` | Tool | 解析 E-file 厂站接线并渲染正交布线 SVG 拓扑图 |
| `energy://capabilities` | Resource | 只读系统能力清单 JSON |
| `energy://parameters/lf` | Resource | 只读潮流默认参数 JSON |
| `energy://parameters/se` | Resource | 只读状态估计默认参数 JSON |

## 数据与验证

本仓库默认不附带大体积案例 `data/` 目录；运行具体案例时可通过文件路径参数传入，或直接向 MCP 工具传入内联 E-file 文本。

```bash
# 全仓单元测试（Python 3.11+）
python -m pytest -q
```
