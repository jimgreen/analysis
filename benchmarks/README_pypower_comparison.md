# PYPOWER 与 ac_lf 对比

本脚本比较当前仓库的 `ac_lf` 与实际安装的 PYPOWER，**没有执行原生 MATPOWER**，不能将结果解释为 MATLAB/Octave 下 MATPOWER 的速度。

运行环境需要 NumPy、SciPy、PYPOWER、PyKLU、threadpoolctl。数据目录和默认算法参数文件不是前置条件；脚本显式传入算法参数，并生成独立的 MAT 输入快照。

在 `D:\codex\analysis` 执行：

```powershell
python benchmarks\compare_pypower_ac_lf.py --legacy-repo D:\codex\elec_power_flow\hybrid_power_system_analysis --cases case9 case14 case24_ieee_rts case30 case39 case57 case118 case300 case14_load120 case14_phase case14_outage ieee3k ieee1w ieee3w --warmups 3 --repeats 24 --output output\pypower_ac_lf_20261122
```

不需要旧仓库时，省略 `--legacy-repo` 和 `--cases` 即可测试 8 个标准案例及 3 个扰动状态。旧仓库的大案例仅通过 `git show` 读取，不恢复或修改其工作区。它们是合成扩展案例，导出时已合并零阻抗连接、将 ZIP 负荷固定为 V=1 时的 P/Q。

默认输入为未压缩 MATLAB Level-5 MAT 文件。添加 `--compressed` 可对相同数值模型生成压缩 MAT 文件，双方仍读取同一个输入文件；例如用 `--cases case300 ieee3k ieee3w --compressed` 补测压缩格式。请为补测指定独立的 `--output`，不要将两种格式的耗时混为一组。

## 对比口径

- 两边读取同一个未求解 MAT 文件，统一平启动，收敛阈值 `1e-8 pu`，最多 50 次迭代；关闭无功越限导致的 PV/PQ 切换。
- 每轮重新读文件、新建内部模型、拓扑和求解器，不缓存网络，不沿用上次潮流解。进程及库已加载，操作系统文件缓存不清空。
- `pypower_scipy` 使用 `runpf` 默认牛顿方法与 SciPy/SuperLU；`ac_array_pyklu`、`ac_full_pyklu` 和 `ac_array_scipy` 分别显示输出模式及线性求解后端的影响。
- `e2e_ms` 包含读取、模型转换、拓扑、准备、求解、输出；`nr_ms` 仅计牛顿迭代。后者通过临时计时包装取得，不修改计算公式。临时方法覆盖在调用后移除，避免增加对象引用环。
- 对按需生成设备字典的 `full` 模式，`e2e_return_ms` 记录调用返回时间，`materialize_ms` 记录完整读取设备结果的追加耗时，`e2e_ms` 包含这部分成本。报告中的 full 加速比使用完整读取口径，并额外校验设备对象与结果数组一致。
- 预热后，四种实现轮换顺序并反向执行，JSON 保存每轮耗时、配对倍率与四分位数。线程限制只作用于基准进程。日常工作站存在其他进程，接近 1 倍的结果不应解读为稳定优势。
- `ac_lf.iterations` 包含最终残差检查；报告扣除该次检查后显示迭代更新数，不能将其视为重新构造 Jacobian 或分解 LU 的次数。
- 含 `AdaptiveNewtonFactor` 的 `ac_lf` 版本在单次求解内根据残差收缩条件复用 LU，属于自适应修正牛顿法；PYPOWER 使用标准牛顿法。脚本自动记录这一算法差异，每个案例另做一次不计入耗时统计的剖析，记录新分解次数、复用次数和最终残差。所有 LU 因子在本轮求解中生成，不跨调用保留。

## 精度与输出边界

检查母线电压、相角、支路两端有功/无功、母线总发电、导纳矩阵，以及独立重算的功率平衡和结果回写一致性。固定按原始行号匹配并联支路，母线按 ID 对齐。

同母线多机的有功/无功分摊策略可能不同，因此同时记录“单台机组原始差异”和“母线总发电差异”，不能把二者混淆。含充电电纳的变压器在 `ac_lf` 中将末端 B/2 建模为单独并联设备，比较时合并到支路末端；原始未合并差异也保留。

`comparison.json` 包含模型与程序 SHA256、代码提交、依赖版本、逐轮数据及阈值；`benchmark_executed.py` 保留执行脚本原文；`comparison.html` 提供可直接打开的结果表。本基准只验证已列案例的数值一致性，不证明真实电网误差，也不覆盖 Q 限切换、所有孤岛或 AC/DC 混联系统。

2026-11-22 的报告另存了 `source_snapshot`，以避免其他工作区编辑影响正在执行的基准。该目录的 `source_manifest.json` 保存源文件哈希和快照时的 Git 状态，报告目录的 `reproduce.ps1` 可以用固定源码重新运行。源码快照只固定程序版本，不保存或复用任何网络模型、求解结果或 LU 因子。
