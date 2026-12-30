# 第 79 轮　13,659 节点重载连续潮流和无功限值

2026-12-14。使用本地 PEGASE 的基准与 `sc1_heavy_load` 数据。未改变基准文件、原目标数据、常规牛顿法的迭代预算或收敛容差。

## 结论

从基准解出发，固定原有拓扑、电压控制和参考角，沿给定注入变化方向跟踪。默认小阻抗等效阈值下，加载比例 λ 在 **0.64634658 附近由升转降**。λ=0 对应基准，λ=1 对应原重载目标。该比例衡量两组方程之间的注入增量进度，不能据此推算系统负载率或全局最大输送能力。

**原重载目标仍未求得收敛解。** 常规求解耗时 45.54 秒，累计 268 步，残差 0.064687297，容差 10⁻⁶。连续潮流在 5.91 秒内返回本条解支的折点诊断。后者没有返回原目标的潮流解。两种计时范围不同，前者含读文件，后者从内存中的两份 PPC 开始，不能直接算作加速倍数。局部折返不排除不相连的解或其他控制方式下的解。

![折点和雅可比病态诊断](fold.png)

| 目标占原始注入增量 | 常规潮流 | 连续潮流 |
|---|---|---|
| 64.634% | 16 步收敛，残差 4.13×10⁻⁷ | 到达目标，新建求解器回代 2.40×10⁻¹² |
| 64.636% | 300 步后未收敛，残差 1.95×10⁻³ | 检出 64.634658% 附近的折点 |
| 100% | 268 步后未收敛，残差 6.47×10⁻² | 检出相同折点，未发布目标解 |

对 64.634% 断面的输出逐母线复算，交流有功、无功的最大不平衡分别为 1.61×10⁻¹² 和 2.57×10⁻¹² 标幺以内。普通可收敛断面仍可优先使用常规求解，本例常规路径约 0.57 秒，诊断路径约 5.15 秒。

## 折点与病态程度

- [连续潮流实现](../../lfcore/continuation.py) 取 ΔF=F重载−F基准，跟踪 F重载(x)−(1−λ)ΔF=0。仅支持固定控制和固定电压相关系数的交流 PPC。计算前核对输入表、ZIP 负荷的电压相关系数和状态排列。
- 使用伪弧长预测与校正。零阻抗支路的辅助电位参与方程，弧长度量使用相角、电压幅值和 λ。通常复用一次稀疏 LU 分解消去附加变量，在雅可比奇异或线性残差过大时改解增广系统。切线的 λ 分量变号后沿局部弦长细分。预算用尽、校正失败与折点使用不同状态码。
- 以切线的状态分量 v 计算 `||Jv||∞ / (||J||∞ ||v||∞)`。这是条件数倒数的上界，取决于变量的标度。默认跟踪中从基准约 1.90×10⁻⁷ 降至折点附近最低约 1.26×10⁻¹⁴，随后回升。接近机器精度的量级只作病态提示。折点判断还使用解支方向、方程回代及步长对照。
- 步长上限从 0.08 减半为 0.04，峰值 λ 分别为 0.64634657965 和 0.64634657964。将小阻抗等效阈值从 5×10⁻⁴ 调为 10⁻⁷，峰值移到约 0.63854452。后者仅作模型敏感性对照，不改变默认值。
- [五组结果](summary.csv) 和 [198 个跟踪点](points.csv) 中，`fraction` 是本次试验路径的比例，`fraction_of_original`、`peak_fraction` 均换算为相对原重载增量的比例。折点细分点按解支方向排列，序号不代表等间距弧长。

## 无功限值和同母线分配

检查到 4,091 台在线 PV 机组及 1 台平衡机。此 PEGASE 文件没有发电机无功上下限，不能将折返归因于限值动作。未填造额定容量或上下限。以下行为在独立的两节点算例上复验。

1. [公共分配器](../../lfcore/common.py) 原先可能从超限设定直接分配净差额，同组有余量时仍留下个别设备越限。例如第一台设定 0.17、上限 0.02，第二台设定 0、上限 0.20，总需求 0.17，原先净差额为零就保持原值。现从界内设定起算，将余量分给同组设备。总需求超出整组能力时仍按既有约定守恒并显式保留超限。
2. [可选限值外循环](../../lfcore/reactive_limits.py) 检查在线设备。电压控制参与者分摊后，越限的 PV 机组固定在相应无功边界，切换为 PQ 并重建、重算。若后续切换造成电压偏差反向，允许解除限值。固定出力或参考机仍超限、切换循环、求解失败、次数用尽均不发布合格解。
3. 两个入口分开调用。连续潮流沿固定控制方式跟踪，无功限值外循环求解单个断面。尚未实现沿整条连续潮流解支的自动限值事件定位和切换。常规 `run()` 不会自动开启限值外循环。

## 调用与复现

```python
from lfcore.continuation import trace_ac_continuation
from lfcore.reactive_limits import solve_ac_with_q_limits

# base_ppc、target_ppc 为 ac_ppc_v1，params 为现有 PowerFlowParameters。
trace = trace_ac_continuation(base_ppc, target_ppc, parameters=params)
if trace.status == "target":
    solved = trace.solution.result
elif trace.status == "fold":
    print(trace.peak.fraction, trace.peak.residual)

limited = solve_ac_with_q_limits(target_ppc, parameters=params)
if limited.status == "solved":
    print(limited.limited_rows)  # 发电机表从零开始的行号
```

在仓库根目录执行以下命令，基准目录为仓库同级的 `se_benchmarks`。跟踪脚本向标准输出写入每组摘要和逐点 JSON。绘图脚本使用本轮归档的 CSV。

```powershell
$env:PYTHONPATH = ".;tests;reviews/round76;$env:PYTHONPATH"
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
python -m pytest -q --tb=short
python -m pytest -q --import-mode=importlib reviews/round73/checks.py reviews/round76/checks.py reviews/round77/checks.py
python -m pytest -q -s reviews/round78/heavy.py
python reviews/round76/scan.py
python reviews/round79/pegase.py
python reviews/round79/plot.py
```

[新增 21 项回归测试](../../tests/test_round79_ac_continuation.py)，包括解析两节点折点、目标恰好位于折点、略超折点、奇异雅可比下的增广方程、零增量、控制变化、同母线分配和无功上下限。全套 1,086 项通过、31 项跳过、6 条警告，0 项失败。另有 72 项独立检查通过。[375 个潮流断面](lf_results.csv) 中 374 个成功，迭代步数、方程回代、交流有功和无功及直流有功最大不平衡与第 78 轮逐项一致。
