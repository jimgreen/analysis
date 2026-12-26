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
| `OPENBLAS_NUM_THREADS` | `1` | 导入 `secore` / `lfcore` / `model` / `mcpcore` 时自动设置（已显式设置则不覆盖）；若 numpy / scipy 已先于 `secore` 导入，`secore` 会在运行期对已加载的随包 OpenBLAS 补设同一线程数（多线程归约的浮点差异会改变 BDR 删除路径）；无 MKL 且计算 5 万维以上大网时建议设为 `4` |
| `SE_LINEAR_SOLVER` | `auto` | 稀疏正规方程后端：`auto` / `pardiso` / `cholmod` / `scipy` |
| `SE_MKL_NUM_THREADS` | 物理核估算（≤8） | MKL PARDISO 线程数 |
| `SE_MKL_CNR` | `off` | oneMKL 条件数值可复现模式：`off`（默认，速度优先）、`auto`（同机逐次结果逐位一致，超大规模耗时约增加 15%~20%，A/B 验证与审计时建议开启）、`compatible`（跨 CPU 可复现，更慢）。多线程 PARDISO / BLAS 归约顺序随线程调度变化，会让 BDR 的离散删除路径逐次分叉（流体域尤为明显）；已显式设置 `MKL_CBWR` 环境变量时以其为准 |
| `SE_UNDAMPED_FAIL_PREDICT_LIMIT` | `4` | 无阻尼 SPD 分解失败预判上限（误判被证实后自动停用；`0` 关闭） |
| `SE_NATIVE_KERNELS` | `auto` | C++ 原生内核：`auto`（已编译则启用）/ `off`（强制纯 Python） |
| `SE_BDR_PLATEAU_STOP` | `auto` | BDR 中间轮次残差空间平台早停（目标平台且前 20 离群候选稳定即进入删除）：`auto` 仅 AC / 多能流（纯提速、TP/FP 不变）；`1` 全域（DC/交直流/流体域检出更多坏数据但耗时可能增加）；`0` 关闭 |
| `SE_AC_SECANT_STAGE_MIN_ITER` | `18` | 交流终轮割线凸化中间同伦阶梯的最小迭代数（中间阶梯只负责进盆地预测，不必耗满 32 步）；`0` 恢复通用 32 步 |
| `SE_AC_CURV_SLOTS` | `1` | 交流二阶曲率增广列固定槽位：活跃电流量测进出时保持增广操作数列结构稳定，复用 CHOLMOD 符号分析（`V V^T` 数值不变）；`0` 关闭 |
| `SE_ME_SANITIZE_GUARD` | `1` | 多能 BDR 温启动净化守卫（试探删除、可行性证书、重锚、解锁全解、终轮精确求解 5 处）：净化复位使相应量测行加权目标恶化 2 倍以上时改用原始温启动点，避免打破紧零注入平衡；`0` 关闭 |
| `SE_HYBRID_FALLBACK_CAP_GUARD` | `1` | 交直流混合网 BDR 兜底初值限步截断防空转守卫：当删坏试探因当前解不可温启动而退回兜底初值（平启动或旧锚点）且限步截断内目标仍高于当前深层解 5% 以上时，跳过必败的半批与连续单删平启动重试并避免误加永久保护；`0` 关闭 |
| `SE_PARDISO_SUPERSET_REUSE` | `1` | MKL PARDISO 稀疏微变单调超集复用与原生子集装配：大维盒约束求解器按维数复用、跨流体/多能 BDR 轮次共享主求解器与盒约束缓存、电/气/水/热混合列式及对流换向一次性预种全正联合结构超集，消除零导数/动态本构切换触发的重复 `phase=11` 符号分析；`0` 关闭 |
| `SE_PARDISO_SCALED_DAMP` | `1` | 约束感知/列均衡阻尼步复用 MKL PARDISO 多线程句柄（独立缩放键隔离未缩放因子，支持 LM 同矩阵阶梯调阻尼原位更新），并缓存阻尼度量与零拷贝缩放视图，避免电侧带阻尼迭代跌落至单线程 CHOLMOD；`0` 关闭 |
| `SE_BDR_UNCONV_GUARD` | `1` | 超大规模 BDR 精度与速度联合守卫：同步电侧精检后自适应行门限 `cur_row_thr`、对异权重势变量桶采用物理去权逐行亚高斯包络并严格分离半正态高斯分布、未收敛态暂缓低读数交流支路电流幅值假环流候选、跳过降权终轮必败的原始权重重纳入试探，以及超大规模多能网限步停滞平台及时熔断移交终轮 ALM 精算；`0` 关闭 |
| `SE_BDR_FINAL_RESTART` | `1` | 电侧（AC / DC / 交直流混联）BDR 终轮平启动重解：终解由割线凸化 / Huber 降权收敛且发生过删除时，在清洗后的量测集上从平启动重做稳健求解并采用其收敛解，避免终解停留在坏数据大量存在时形成的有偏局部稳健解（原始权重目标对残留轻度坏数据有偏，不用于择优）；`0` 关闭 |
| `SE_BDR_DEFER_UNCONV` | `0` | 实验开关：未收敛态不依据未收敛残差删除量测，先求无截断精确解或割线稳健收敛解再判别；`1` / `electric` 仅电侧，`all` 含多能联合估计。开启时 BDR 尺度记忆只读、稳健解上仅硬删明显粗差、稳健终解对小残差被删量测直接一致性恢复。对超大规模 AC 可显著降低误删，但中小网收益不稳定且耗时增加，默认关闭 |
| `SE_BDR_DEFER_ROB_RATIO` | `3.0` | 配合 `SE_BDR_DEFER_UNCONV`：稳健收敛解上硬删除所需的“标准化残差 / 行门限”最小倍数，低于该倍数的轻度离群交由终轮割线凸化软降权 |

- MKL PARDISO：`pip install mkl`
- CHOLMOD：需 `scikit-sparse 0.4.x`（0.5 起移除了 `analyze_AAt` / `cholesky_AAt` 等接口，不兼容）

### C++ 原生内核（`secore._native`，可选）

源码 `secore/_native.cpp`（C++17 + OpenMP），覆盖 A·A^T 上三角装配、超节点选元求逆、交流雅可比填充、流体管道方程等热点；
未编译时自动回退纯 Python 实现，结果在 1e-16 相对误差内一致。

```bash
# Linux（GCC / Clang）
python setup.py build_ext --inplace          # 自动使用 -O3 -std=c++17 -fopenmp

# Windows，MSVC Build Tools（需管理员安装）
python setup.py build_ext --inplace          # /O2 /std:c++17 /openmp /utf-8

# Windows，免管理员便携 GCC（与 Linux 相同的编译选项，静态链接运行时，无需随包 DLL）
# 1) 下载并解压 WinLibs UCRT 版（例如 winlibs-x86_64-posix-seh-gcc-*-mingw-w64ucrt-*.zip）
# 2) 仅对当前终端临时加入 PATH 后构建：
$env:PATH = "<解压目录>\mingw64\bin;$env:PATH"
python setup.py build_ext --inplace --compiler=mingw32
```

验证：`python -c "from secore import native_kernels as nk; print(nk.is_native_kernels_available())"` 输出 `True`。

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
