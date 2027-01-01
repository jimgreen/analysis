# Hybrid Power System Analysis

综合能源系统（交直流电力、天然气、热力、氢能/水力、蒸汽及多能耦合）潮流计算、状态估计与安全分析引擎，支持以 Python 库或标准 **MCP (Model Context Protocol)** 服务供 AI 调用。

## 核心模块

- **多能/交直流潮流计算**：`lfcore`（AC/DC/气/热/氢/水/蒸汽多能统一潮流、高可靠病态潮流三阶段引擎 `ill_conditioned_solver.py` / `multi_energy_ill_solver.py` 及无功限值 PV–PQ 切换 `reactive_limits.py`）
- **多能/交直流状态估计**：`secore`（量测预过滤、可观测性分析与盲区最小伪量测补齐、WLS/稳健估计、零阻抗开关支路显式建模［默认标幺阈值 `1e-4`］、交流电流有效值秩-1 PSD 切向曲率增广、两阶段 SPD-ALM 紧等式求解、分桶 BDR 坏数据辨识与 MKL PARDISO/CHOLMOD 符号复用）
- **多能流网络模型**：`model`
- **静态安全与 N-1 事故分析**：`cacore`
- **厂站接线正交拓扑 SVG 绘图**：`drawcore`
- **一次调频时域仿真**：`simu`
- **MCP AI 服务封装**：`mcpcore`
- **E-file 读取、算法参数与单位系统**：根目录模块

代码保留原有的顶层模块接口（例如 `from lfcore.ac_lf import ...`），在仓库根目录运行脚本或安装可编辑包后即可使用。

## 环境与安装

- **Python 版本要求**：`>= 3.11`（已在 Python 3.11 与 Python 3.14 双环境全量验证）
- **核心依赖**：`numpy>=1.24`、`scipy>=1.11`、`mcp>=2.4.1,<3`

```bash
pip install -e .
```

可选加速后端与运行环境变量：

| 环境变量 | 默认 | 说明 |
|---|---|---|
| `OPENBLAS_NUM_THREADS` | `1` | 导入 `secore` / `lfcore` / `model` / `mcpcore` 时自动设置（已显式设置则不覆盖）；若 numpy / scipy 已先于 `secore` 导入，`secore` 会在运行期对已加载的随包 OpenBLAS 补设同一线程数（多线程归约的浮点差异会改变 BDR 删除路径）；无 MKL 且计算 5 万维以上大网时建议设为 `4` |
| `SE_LINEAR_SOLVER` | `auto` | 稀疏正规方程后端：`auto` / `pardiso` / `cholmod` / `scipy` |
| `SE_MKL_NUM_THREADS` | 物理核估算（≤8） | MKL PARDISO 线程数 |
| `SE_MKL_CNR` | `auto` | oneMKL 条件数值可复现模式：`auto`（默认，同机多线程逐次结果逐位一致，消除 BDR 离散阈值分叉）、`off`（显式关闭以追求极限速度，超大规模约快 15%~20%）、`compatible`（跨 CPU 可复现，更慢）；已显式设置 `MKL_CBWR` 环境变量时以其为准 |
| `SE_PARDISO_TWO_LEVEL` | `auto` | Intel oneMKL 两级分解/回代（`iparm[23]=10`）：`auto`（默认，仅对调用方请求且 `n >= 2000` 的电侧大网启用）、`on`（对所有 `n >= 2000` SPD 矩阵启用）、`off`（强制关闭，回退 `iparm[23]=0`） |
| `SE_PARTITION_PARALLEL` | `auto` | 精确舒尔补 BBD 分区并行求解开关：`auto`（默认，按规模与后端自动择优）、`on`、`off`（需 CHOLMOD 可用） |
| `SE_PARTITION_WORKERS` | 物理核估算（≤10） | 精确 BBD 分区并行线程池工作线程数（实际取值不超过分片数） |
| `SE_EQ_LU_MEMO` | `1` | 均衡 SuperLU 岭档位起步记忆：多能/流体病态杠杆率增益直接从上次成功岭档起步（结果逐位一致，失败回退完整原序列且每 16 次完整复探）；`0` 关闭 |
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

源码 `secore/_native.cpp`（C++17 + OpenMP），覆盖上三角 CSR/固定宽 CSC 装配、`A·A^T` 线程局部装配、重复行合并、超节点选元求逆、交流雅可比填充、无源流导数跳过、多能阻尼/流形回拉、流体管道方程及基数排序/缩界分位数等 0-ULP 热点；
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

# 2) streamable-http 模式（现代无状态 HTTP MCP 端点，同时开放 /mcp、/api/mcp 与 /health）
python -m mcpcore --transport streamable-http --host 127.0.0.1 --port 8000
# 或使用 PowerShell 后台启动脚本：.\start_mcp.ps1 -Port 8000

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

### 3. 已暴露的 MCP Tools（12 个）与 Resources（3 个，协议 `2026-07-28`）

| 名称 | 类型 | 功能说明 |
| :--- | :---: | :--- |
| `get_system_capabilities` | Tool | 获取 Python/MCP 版本、原生/MKL/CHOLMOD 加速状态、支持能域与默认数据路径 |
| `list_project_data_files` | Tool | 扫描项目或指定目录下的 `.e` / `.meas` / `.para` / `.calmt` 数据文件 |
| `inspect_efile` | Tool | 解析 E-file 文件或内联文本的表清单、表头、行数与预览 |
| `get_algorithm_parameters` | Tool | 读取潮流（`lf`）或状态估计（`se`）算法参数（缺省文件时自动返回内置默认值） |
| `run_power_flow` | Tool | 执行交直流及气/热/氢/水/蒸汽多能统一潮流计算（支持 `auto`/`standard`/`espr` 模式与无功限值 PV–PQ 切换） |
| `screen_power_flow_solvability` | Tool | 执行交直流混联或六域多能流两层零假阳性可解性判别与瓶颈能域归因 |
| `restore_power_flow_feasibility` | Tool | 执行不可解/病态交直流或六域多能流最小代价可行性恢复及恢复后潮流校核 |
| `run_state_estimation` | Tool | 执行完整状态估计、坏数据辨识（BDR）并可选导出标准结果 E-file |
| `analyze_observability_and_prefilter` | Tool | 快速执行量测预过滤诊断与网络可观测性秩分析 |
| `run_contingency_analysis` | Tool | 执行交直流 N-0 基态越限校核与 N-1 预想故障开断扫描 |
| `simulate_frequency_response` | Tool | 执行多柴发调速器与构网型储能一次调频时域仿真 |
| `render_station_svg` | Tool | 解析 E-file 厂站接线并渲染正交布线 SVG 拓扑图 |
| `energy://capabilities` | Resource | 只读系统能力清单 JSON |
| `energy://parameters/lf` | Resource | 只读潮流默认参数 JSON |
| `energy://parameters/se` | Resource | 只读状态估计默认参数 JSON |

MCP 文件读写路径白名单可选环境变量：

| 环境变量 | 默认 | 说明 |
|---|---|---|
| `HYBRID_MCP_STRICT_TEMP` | `0` | 设为 `1`/`true`/`yes` 时，将临时目录访问收紧至 `<tempdir>/hybrid_mcp_workspace` |
| `HYBRID_MCP_ALLOWED_DIRS` | 空 | 额外允许读取的目录列表（多路径按操作系统 `os.pathsep` 分隔） |
| `HYBRID_MCP_OUTPUT_DIRS` | 空 | 额外允许读写的导出目录列表（多路径按操作系统 `os.pathsep` 分隔） |

## 高可靠病态潮流引擎（`lfcore`）

针对交直流混联电网（兼顾纯交流、纯直流）与六域多能流系统（电/气/热/氢/蒸汽/水）在重负荷、高 $R/X$、跨尺度病态（雅可比量纲跨度达 $10^8$）、零流量管道奇异及恶劣初值下常规牛顿法易发散的问题，提供三阶段高可靠求解与恢复接口：

- **交直流混联病态潮流（`lfcore/ill_conditioned_solver.py`）**：
  - `screen_hybrid_solvability`：两层可解性判别（线性解析界初筛 + Ruiz 均衡牛顿试探 + $2n\times 2n$ SQD 边界驻点判别 + 在线局部正则校验 + 按需同伦），无流向/模式切换光滑邻域理论零假阳性（`FP=0`）。
  - `run_espr_newton_hybrid` / `run_espr_newton_ac`：自适应 Ruiz 均衡 + 复导纳物理热启 + 限幅非单调步与 Shamanskii LU 复用 + $2n\times 2n$ SQD-LM 与复用因子二阶校正（SOC）。
  - `solve_hybrid_with_q_limits` / `lfcore/reactive_limits.py`：计及发电机无功限值的 PV–PQ 切换求解闭环。
  - `restore_hybrid_feasibility_min_cost`：基于边界外法向与稀疏 SQD-KKT 的无解断面最小代价可行性恢复（支持方阵积极集电压安全下界 $V_{\mathrm{safe}}$）。
- **六域多能流病态潮流（`lfcore/multi_energy_ill_solver.py`）**：
  - `screen_multi_energy_solvability`：多能两层零假阳性可解性判别与正交残差能量占比瓶颈能域识别。
  - `run_me_espr_newton`：无记忆多域线性热启 + M-矩阵 Golub–Pereyra 热力/蒸汽变量投影 + 自适应 Ruiz 均衡 + 异步流体子域水力校正 + SQD-LM/SOC 求解。
  - `restore_multi_energy_feasibility_min_cost`：分层多能柔性控制、交流机组再调度、耦合转移与平滑 $\ell_1$ 等效切负荷协同恢复（支持电压与流体势安全下界）。
  - `solve_me_with_q_limits`：计及电侧无功限值的多能流求解接口。

## 稀疏状态估计引擎（`secore`）

面向超大规模交直流混联电网、六域多能管网耦合系统及交直流/纯交/纯直微电网，采用固定默认参数提供端到端稀疏状态估计与不良数据辨识：

- **大规模交直流与多能统一估计（`secore/ac_se.py`、`secore/hybrid_electric_se.py`、`secore/multi_energy_se.py`）**：
  - 紧零注入与换流器损耗两阶段 SPD-ALM 求解（含局部 Hachtel 兜底精修）、无源管道正则化反函数与 $C^1$ Hermite 迎风热力/比焓输运、块对角快速可观测性判据与八类管网盲区最小伪量测补齐，以及跨电压 / 按物理量分桶的多能 BDR 不良数据辨识（含无量纲相对负残差二阶曲率门控与清洁态亚阈值失稳单删连续熔断）。
  - MKL PARDISO 两级分解/单调超集符号复用 + 进程级只读 CHOLMOD 符号缓存 + C++17 0-ULP 原生内核；兼顾中小网（`n < 2000`）自由态高精度早停收口与超大规模系统吞吐。
  - **全库 441 个公开模型 / 9,698 次严格平启动基准验证（100.00% 收敛、100.00% 满秩、0 报错）**：210 个电力网（4,616 工况，最高 82,000 节点 / 254,988 状态）误删降低 `79.2%`、BDR 精准度 `82.31%`、耗时呈 $O(N^{0.94})\text{--}O(N^{0.98})$ 近线性扩展；231 个多能管网与电耦合系统（5,082 工况，最高 28,900 节点 / 86,360 状态）BDR 精准度 `94.34%`、中位求解 `100.6 ms`、盲区水力压差 MAE 降低 `14.4×–3,124×`。
- **交直流混联微电网专项增强（兼顾纯交流、纯直流微电网）**：
  - 两轮并查集安全零阻抗转换（默认标幺阈值 `1e-4`，保留并联对地导纳）+ 生成森林弦边消除无直测开关环零空间，避免人工小阻抗导致的条件数恶化。
  - 交流无符号电流有效值量测（$|I|\ge 0$）双曲光滑 + 秩-1 PSD 切向曲率增广列（不增加 Cholesky 填充）+ 无量纲相对无功反号判据触发两步电流权重同伦，消除轻载零点不可微与镜像局部根问题。

## 学术论文与实验复现（`docs/paper`）

仓库 `docs/paper/` 收录 5 篇完整中英文 IEEE 论文（含 LaTeX/Markdown 源码、矢量图表、双语 PDF 及可确定性复现的基准测试脚本）：

| 目录 | 主题与目标期刊 | 中英文 PDF | 核心实验与制图脚本 |
| :--- | :--- | :--- | :--- |
| `docs/paper/ieee_tps_ill_pf` | 交直流混联病态潮流（兼顾纯 AC/DC）：可解性判别、均衡 SQD 求解与最小代价恢复（*IEEE TPS*） | `paper_hybrid_ill_pf_en.pdf` (11页) / `paper_hybrid_ill_pf_zh.pdf` | `run_all_experiments.py`、`run_p1_revision_experiments.py`、`run_p1_pure_ac_dc_experiments.py` |
| `docs/paper/ieee_tsg_me_ill_pf` | 六域病态综合多能流：跨尺度判别、热力变量投影与最小代价恢复（*IEEE TSG*） | `paper_me_ill_pf_en.pdf` (11页) / `paper_me_ill_pf_zh.pdf` | `run_me_experiments.py`、`run_p2_revision_experiments.py` |
| `docs/paper/ieee_tps_acdc_se` | 大规模交直流混联电力系统的等式约束稀疏状态估计与不良数据辨识（*IEEE TPS*） | `paper_ieee_tps_en.pdf` (11页) / `paper_ieee_tps_zh.pdf` (10页) | `run_tps_revision_experiments.py`、`run_tps_round2_experiments.py`、`generate_tps_figures.py` |
| `docs/paper/ieee_tsg_imes_se` | 大规模多能管网与电耦合系统的统一稀疏状态估计与可观测性补齐（*IEEE TSG*） | `paper_ieee_tsg_en.pdf` (12页) / `paper_ieee_tsg_zh.pdf` (10页) | `run_tsg_revision_experiments.py`、`run_tsg_round2_experiments.py`、`generate_tsg_figures.py` |
| `docs/paper/ieee_tsg_microgrid_se` | 考虑零阻抗开关支路和交流电流有效值量测的交直流混联微电网稀疏状态估计（兼顾纯 AC/DC，*IEEE TSG*） | `paper_ieee_tsg_mg_en.pdf` (11页) / `paper_ieee_tsg_mg_zh.pdf` (11页) | `run_mg_revision_all.py`、`run_mg_experiments.py`、`run_ieee33_69_experiments.py`、`run_pure_ac_dc_mg.py` |

两篇大规模状态估计论文图表重绘与中英文双栏 PDF 离线导出命令：

```bash
python docs/paper/ieee_tps_acdc_se/scripts/generate_tps_figures.py
python docs/paper/ieee_tsg_imes_se/scripts/generate_tsg_figures.py
python docs/paper/export_ieee_papers_pdf.py
```

## 数据与验证

本仓库默认不附带大体积案例 `data/` 目录；运行具体案例时可通过文件路径参数传入，或直接向 MCP 工具传入内联 E-file 文本。

```bash
# 全仓单元测试（Python 3.11+；若未安装 pytest 可改用 python -m unittest discover -s tests）
python -m pytest -q

# 高可靠病态潮流专项验证（交直流混联 + 六域多能流）
python -m pytest -q tests/test_ill_conditioned_pf.py tests/test_multi_energy_ill_pf.py
```
