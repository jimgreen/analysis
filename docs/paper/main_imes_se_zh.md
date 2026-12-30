# 面向极端量测缺失与强异构粗差的交-直-氢-热-水-汽综合能源系统高可靠超大规模状态估计方法

**High-Reliability Ultra-Large-Scale State Estimation for Integrated AC-DC-Hydrogen-Heat-Water-Steam Energy Systems Under Severe Measurement Unavailability and Heterogeneous Gross Errors**

> **目标期刊对标**：*IEEE Transactions on Power Systems* / *IEEE Transactions on Smart Grid*
> **配套英文双栏源码**：`docs/paper/main_ieee_tpwrs_en.tex` & `docs/paper/references.bib`
> **实验复现与制图脚本**：`docs/paper/scripts/run_campus_6domain_case_and_plot.py`

---

## 摘要

随着高比例可再生能源并网、柔性交直流混联输配电以及电制氢（P2H）、热电联产（CHP）、变频电动给水与高参数工业蒸汽联供的深度耦合，现代综合能源系统已演进为涵盖**交流（AC）- 直流（DC）- 氢（Hydrogen）- 热（Heat）- 水（Water）- 蒸汽（Steam）**的六域强耦合巨维非线性网络。然而，多能异质传感器采样体制差异导致的**跨 $8\sim 11$ 个数量级权重异构性**、通信黑障引发的**局部区域量测大比例缺失（$\ge 50\%$）**、现场全量测宽幅随机噪声（$5\%\sim 30\%$）与**高比例强相关粗差（$1\%\sim 20\%$）**，使传统多能加权最小二乘（WLS）与抗差状态估计面临结构不可观测、脏初值发散、高权微流阈值掩蔽、零注入大背景浮点吞没及万节点级组合重构耗时爆炸等严峻瓶颈。

针对上述挑战，本文从底层多物理场光滑建模与稀疏数值代数第一性原理出发，提出一套具备严格收敛保障与近似线性可扩展性的六域综合能源系统高可靠状态估计理论与算法框架：
1. **统一状态空间与 $C^1$ 正则化耦合建模**：建立融合交直流零阻抗断路器/刀闸显式电流态、广义幂律压势（水/热网 $\alpha=1$，氢/汽网 $\alpha=2$）全局光滑流量核以及热力供回水温度与蒸汽迎风比焓输运的统一微分代数观测模型，精确刻画电-氢、电-热、电-水、汽-电双向能量转换接口；
2. **图论最小伪量测修复与双阶段鲁棒热启动净化**：提出零对象装箱的列式向量化预过滤与基于 Hopcroft-Karp 二分图最大匹配的最小拓扑感知伪量测注入定理，结合零矩阵分解前向分位数/截尾均方初值净化、共享 CHOLMOD 符号因子的自适应 Huber-IRLS 预热及 Nielsen 信赖域阻尼牛顿法，克服重度缺测欠秩与污染热启动局部极小陷阱；
3. **二维校准子桶隔离抗掩蔽定理与持久化锚点快速批删 BDR**：构建“物理量组 $\times$ 对数权重阶 $\lfloor\log_{10} w_i\rfloor$”二维复合分桶自适应阈值估计器，严格证明已校准子桶隔离律以根除高权微流残差对主干支路的粗差掩蔽；融合雅可比列覆盖度 $O(\mathrm{nnz})$ 删前防奇异筛选、$d$-跳拓扑独立集批量剔除、持久化锚点 Block Woodbury 低秩更新与超大规模非精确牛顿步数截断，实现十万维状态空间坏数据的高速安全出清；
4. **抗浮点大数吞没的均衡缩放增广拉格朗日（Equilibrated ALM）流形投影**：针对未标幺蒸汽比焓背景目标（$10^{11}$ 量级）吞没零注入微调梯度的 IEEE-754 双精度灾难性相消问题，推导保持正态矩阵对称正定（SPD）的行范数均衡缩放乘子迭代与逐元素平方差精确增量线搜索判据，实现物理守恒流形的高精度收口。

在 **91 节点园区六域全耦合系统**、**100 例中大规模（$1,000\sim 5,000$ 节点）随机恶劣基准集**以及 **10 例超大规模（$10,000\sim 50,000$ 节点，状态维数最高达 $132,594$）极限压力测试集**上的实证表明：在 $50\%\sim 77\%$ 测点缺失、宽幅噪声与最高 $20\%$ 粗差冲击下，所提方法在全部 $111$ 个测试算例上实现 **$100\%$ 可观测性恢复与 $100\%$ 收敛率**；园区六域状态均方根误差下降 **$79.7\%\sim 99.6\%$**；万至五万节点全集实现单轮迭代 $>80$ 步样本清零（五万节点交流大网 $11$ 轮 BDR 全流程仅耗时 $157.0\text{ s}$，提速 $3.51$ 倍），干净测点误删率降低 $48.9\%$，电力零注入残差压降至 $10^{-7}\sim 10^{-5}\text{ p.u.}$，蒸汽网零注入均方根残差降低 $59.5\%$。

**关键词**：综合能源系统；交-直-氢-热-水-汽耦合；状态估计；可观测性修复；坏数据辨识；增广拉格朗日流形投影；超大规模稀疏求解

---

## 符号表（Nomenclature）

| 符号 | 物理或数学含义 |
| :--- | :--- |
| $\mathcal{D} = \{\mathrm{ac}, \mathrm{dc}, \mathrm{h_2}, \mathrm{ht}, \mathrm{wt}, \mathrm{st}\}$ | 交流、直流、氢、热、水、蒸汽六个异质能域集合 |
| $\boldsymbol{x} \in \mathbb{R}^{n}$ | 六域联合状态向量，$n = \sum_{d \in \mathcal{D}} n_d$ |
| $\boldsymbol{\theta}_{\mathrm{ac}}, \boldsymbol{V}_{\mathrm{ac}}, \boldsymbol{\xi}_{\mathrm{sw,ac}}$ | 交流节点相角、电压幅值及闭合零阻抗断路器/刀闸显式有功/无功流状态 |
| $\boldsymbol{V}_{\mathrm{dc}}, \boldsymbol{\xi}_{\mathrm{sw,dc}}$ | 直流极母线电压及直流零阻抗开关显式电流状态 |
| $\boldsymbol{p}_f, \boldsymbol{\Pi}_f, \alpha_f$ | 流体子域 $f \in \{\mathrm{h_2}, \mathrm{ht}, \mathrm{wt}, \mathrm{st}\}$ 节点压力、广义压势（$\Pi_{f,i} = p_{f,i}^{\alpha_f}$）与幂指数（水/热 $\alpha_f=1$，氢/汽 $\alpha_f=2$） |
| $\boldsymbol{m}_{\mathrm{reg},f}$ | 流体网络受控调节支路（氢气压缩机、给水增压泵、调节阀、蒸汽减压器）显式质量流量状态 |
| $\boldsymbol{T}_{\mathrm{sup}}, \boldsymbol{T}_{\mathrm{ret}}, \boldsymbol{h}_{\mathrm{st}}$ | 热网节点供/回水温度向量与蒸汽网节点比焓向量 |
| $\boldsymbol{z} \in \mathbb{R}^{m}, \boldsymbol{h}(\boldsymbol{x}), \boldsymbol{W}$ | 量测向量、非线性量测函数向量及对角权重矩阵 $\boldsymbol{W}=\mathrm{diag}(w_1,\dots,w_m)$ |
| $\boldsymbol{c}(\boldsymbol{x}) = \boldsymbol{0}$ | 零注入节点功率/流量平衡、零阻抗开关等势及跨能域能量转换守恒等式流形约束 |
| $\boldsymbol{H}(\boldsymbol{x}), \boldsymbol{C}(\boldsymbol{x})$ | 量测雅可比矩阵 $\partial \boldsymbol{h}/\partial \boldsymbol{x}$ 与等式约束雅可比矩阵 $\partial \boldsymbol{c}/\partial \boldsymbol{x}$ |
| $\phi_\varepsilon(\Delta \Pi)$ | 流体管道流量方向反转处 $C^1$ 正则化平方根核函数，$\varepsilon > 0$ 为光滑过渡阈值 |
| $\mathcal{B}_{(g, k)}, \tau_i$ | 物理量类别 $g$ 与对数权重阶 $k=\lfloor \log_{10} w_i \rfloor$ 构成的二维复合校准子桶及第 $i$ 条量测自适应粗差门限 |
| $\boldsymbol{\lambda}, \boldsymbol{D}_c, \rho_{\mathrm{alm}}$ | 零注入等式约束拉格朗日乘子向量、约束行范数均衡对角阵与适度增广罚标量 |

---

## I. 引言（Introduction）

### A. 研究背景与工程痛点

在电力系统深度脱碳与工业园区综合能源互补利用的驱动下，现代能源基础设施正由孤立运行的单能网络向涵盖**交流输配电网（AC）、柔性直流配电/多端直流网（DC）、绿氢输配管网（Hydrogen）、区域供热网（Heat）、工业与市政给水网（Water）以及高参数工业蒸汽网（Steam）**的六域紧耦合综合能源系统（IMES）演进 [1]–[4]。电压源换流器（VSC）、质子交换膜电解槽（P2H）、氢燃料电池（HFC）、电极锅炉/热泵、变频电动给水泵及热电联产背压汽轮机（CHP）在六个物理子域间建立起强非线性双向功率流与物质流闭环。

高精度实时状态估计（SE）是综合能源管理系统（IEMS）在线安全预警与多能协同优化调度的数据基石 [5], [6]。然而，真实工业与城域现场的 IMES 状态估计长期受困于四重严苛挑战的叠加：
1. **局部通信黑障与高比例量测不可用（$\ge 50\%$）**：光纤中断、远动终端（RTU）区域失联以及地下管网传感器天然稀疏配置，常导致 $50\%\sim 77\%$ 潜在测点失效，产生跨能域结构不可观测孤岛；
2. **宽幅随机噪声（$5\%\sim 30\%$）与高比例多模式粗差（$1\%\sim 20\%$）**：涡街流量计脉动、热电阻温漂、互感器极性接反（符号翻转）、死数归零及成簇误码，令高密度离群值深嵌于宽幅背景波动之中；
3. **跨 $8\sim 11$ 个数量级的异构尺度与权重失配**：标幺化高压母线/支路权重（$10^5\sim 2.5\times 10^7$）与未标幺蒸汽比焓（$2500\sim 3500\text{ kJ/kg}$）、热网微流支路权重跨度逾十个数量级，且现场固定经验 SCADA 权重常与真实测量方差严重失配；
4. **万至五万节点超大规模在线求解时效约束**：城域与省级骨干多能网节点规模达 $10^4\sim 5\times 10^4$（状态维数超 $1.3\times 10^5$），亟需在数分钟内完成可观测修复、多轮坏数据剔除（BDR）及严格守恒收敛。

### B. 文献综述与瓶颈剖析

现有多能状态估计研究（表 I）多聚焦于电-气 [7] 或电-热 [8]–[10] 双域系统及百节点级电-气-热分布式 Gauss-Newton / ADMM 求解 [11], [12]。将其推广至六域超大规模 IMES 时，存在四个悬而未决的理论与算法瓶颈：
1. **非光滑管流奇异与迎风耦合退化**：常规管道压降本构 $m|m| \propto \Delta\Pi$ 在零流量反转处导数 $|\Delta\Pi|^{-1/2}\to\infty$ [13]，叠加蒸汽网压力-迎风比焓强耦合切换，在脏初值冲击下极易诱发雅可比病态与牛顿步发散；
2. **重度缺测数值秩分解退化与脏初值盆地陷阱**：传统数值 QR/SVD 可观测分析复杂度达 $O(n^3)$ [14]，而未经净化的污染热启动在 $60\%$ 缺测网络中易滑入非物理低压/撕裂相角局部极小点；
3. **跨阶异构权重下的阈值掩蔽与误删雪崩**：经典最大标准化残差（LNR）[5]、投影统计广义极大似然估计（GM-estimator）[17], [18] 与最小绝对值线性规划（LAV）[16], [23] 在万节点规模下或计算不可行，或因高权微流支路残差膨胀污染同组主干门限而漏检成百上千条真粗差；
4. **零注入惩罚病态与双精度浮点大背景吞没**：虚拟零注入大权重法（$10^7\sim 10^8$）[19] 恶化增益矩阵条件数，Hachtel 鞍点增广矩阵法 [20], [21] 使维数翻倍且失去正定性；而在标准增广拉格朗日法（ALM）[22] 中，本文首次发现当蒸汽比焓残差使非等式背景目标升至 $\sim 5\times 10^{11}$（双精度机器末位精度 $\mathrm{ulp} \approx 6.1\times 10^{-5}$）时，传统全目标相减线搜索会发生灾难性有效数字相消，彻底吞没 $10^{-6}$ 级零注入微调收益。

**表 I：本文方法与现有代表性状态估计方法的综合对比**

| 对比维度 | 经典电力 WLS+LNR [5], [19] | 双/三域抗差 MESE [7]–[12] | LAV / 线性规划抗差 SE [16], [23] | 本文所提六域高可靠 SE 框架 |
| :--- | :--- | :--- | :--- | :--- |
| **覆盖能域范围** | 仅 AC 或 AC/DC | 电-气 或 电-热（2~3 域） | 主要为单域 AC | **AC-DC-氢-热-水-汽 六域统一覆盖** |
| **零阻抗开关与换流损耗** | 母线拓扑聚合近似 | 忽略开关级拓扑与损耗 | 罕见支路级显式建模 | **显式零阻抗开关流状态 + 二次损耗 VSC** |
| **$\ge 50\%$ 重度缺测自愈** | 矩阵奇异直接失败 | 依赖人工预设参考锚点 | 线性规划不可行或解非唯一 | **Hopcroft-Karp 二分匹配最小伪量测自愈** |
| **跨 8 阶异构权重抗掩蔽** | 全局卡方/高斯门限崩溃 | 组级残差膨胀掩蔽粗差 | 对高杠杆尺度跨度敏感 | **二维 `(物理组, 对数权阶)` 校准子桶隔离律** |
| **超大规模 BDR 复杂度** | 逐点重分解 $O(N_{\mathrm{bad}} n^2)$ | 反复全矩阵数值分解 | LP/SOCP 难扩展至 $5\times 10^3$ 节点上 | **列覆盖防奇异批删 + 持久锚点 Woodbury + 步数截断** |
| **零注入物理守恒精度** | 巨额罚权破坏正定条件数 | 软罚漂移（$10^{-2}\sim 10^{0}$） | 受限于内点障碍容差 | **保持 SPD 的行均衡 ALM + 无损平方差增量线搜索** |
| **最大实证网络规模** | $10^3\sim 10^4$ 节点 | $10^1\sim 10^3$ 节点 | $10^2\sim 3\times 10^3$ 节点 | **$50,000$ 节点（状态维数 $132,594$）** |

---

## II. 交-直-氢-热-水-汽综合能源系统统一状态空间与光滑耦合建模

设六域综合能源系统的联合状态向量为 $\boldsymbol{x} = [\boldsymbol{x}_{\mathrm{ac}}^\top, \boldsymbol{x}_{\mathrm{dc}}^\top, \boldsymbol{x}_{\mathrm{h_2}}^\top, \boldsymbol{x}_{\mathrm{wt}}^\top, \boldsymbol{x}_{\mathrm{ht}}^\top, \boldsymbol{x}_{\mathrm{st}}^\top]^\top \in \mathbb{R}^{n}$。

### A. 含零阻抗开关显式建模的交直流混联电力子网

为保留变电站断路器/隔离开关的可观测性并直接辨识刀闸流粗差，对闭合零阻抗支路引入显式有功/无功及直流电流状态 $\boldsymbol{p}_{\mathrm{sw,ac}}, \boldsymbol{q}_{\mathrm{sw,ac}}, \boldsymbol{i}_{\mathrm{sw,dc}}$，施加严格等势约束 $V_i - V_j = 0$、$\theta_i - \theta_j = 0$。常规交流阻抗/变压器支路 $(i,j)$ 功率方程为：

$$
P_{ij}(\boldsymbol{x}_{\mathrm{ac}}) = V_i^2 (g_{ij} + g_{si}) - V_i V_j \bigl(g_{ij}\cos\theta_{ij} + b_{ij}\sin\theta_{ij}\bigr)
$$

$$
Q_{ij}(\boldsymbol{x}_{\mathrm{ac}}) = -V_i^2 (b_{ij} + b_{si}) - V_i V_j \bigl(g_{ij}\sin\theta_{ij} - b_{ij}\cos\theta_{ij}\bigr)
$$

交直流 VSC 换流站 $u$ 满足计及交直流二次损耗的有功平衡约束：

$$
c_{\mathrm{conv},u}(\boldsymbol{x}_{\mathrm{ac}}, \boldsymbol{x}_{\mathrm{dc}}) = P_{\mathrm{ac},u} + P_{\mathrm{dc},u} + \bigl(a_u + b_u I_{\mathrm{ac},u} + c_u I_{\mathrm{ac},u}^2\bigr) = 0
$$

### B. 氢-水-热-汽广义幂律压势与 $C^1$ 正则化热流传输模型

定义流体子域 $f \in \{\mathrm{h_2}, \mathrm{wt}, \mathrm{ht}, \mathrm{st}\}$ 的广义节点压势 $\Pi_{f,i} = p_{f,i}^{\alpha_f}$：不可压缩给水网与区域热网取 $\alpha_{\mathrm{wt}} = \alpha_{\mathrm{ht}} = 1$，可压缩低摩尔质量氢气管网（$M_{\mathrm{H_2}} = 2.016\times 10^{-3}\text{ kg/mol}$）与工业蒸汽网取 $\alpha_{\mathrm{h_2}} = \alpha_{\mathrm{st}} = 2$。为消除零压差驻点 $\Delta \Pi_e = \Pi_{f,i} - \Pi_{f,j} = 0$ 处的导数奇异性，构造全局 $C^1$ 正则化平方根流量算子：

$$
m_e(\Delta \Pi_e) = G_e \phi_\varepsilon(\Delta \Pi_e), \qquad \phi_\varepsilon(u) = \frac{u}{\bigl(u^2 + \varepsilon^2\bigr)^{1/4}}
$$

其一阶导数在整个实轴上连续严格正定且一致有界：

$$
\frac{\partial m_e}{\partial \Delta \Pi_e} = G_e \frac{\tfrac{1}{2} u^2 + \varepsilon^2}{\bigl(u^2 + \varepsilon^2\bigr)^{5/4}} \in \bigl(0, \, G_e \varepsilon^{-1/2}\bigr]
$$

区域热网状态向量 $\boldsymbol{x}_{\mathrm{ht}} = [\boldsymbol{\Pi}_{\mathrm{ht}}^\top, \boldsymbol{m}_{\mathrm{reg,ht}}^\top, \boldsymbol{T}_{\mathrm{sup}}^\top, \boldsymbol{T}_{\mathrm{ret}}^\top]^\top$ 遵循苏霍夫指数温降定律与节点热混合守恒；工业蒸汽网状态向量 $\boldsymbol{x}_{\mathrm{st}} = [\boldsymbol{\Pi}_{\mathrm{st}}^\top, \boldsymbol{m}_{\mathrm{reg,st}}^\top, \boldsymbol{h}_{\mathrm{st}}^\top]^\top$ 耦合可压缩质量平衡与迎风比焓输运方程：

$$
c_{\mathrm{st,enth},i}(\boldsymbol{x}_{\mathrm{st}}) = \sum_{e \in \mathcal{E}_i^{\mathrm{in}}(m)} |m_e| \bigl(h_i - h_{\mathrm{out},e}\bigr) + m_{\mathrm{src},i}^+ \bigl(h_i - h_{\mathrm{src},i}\bigr) = 0
$$

### C. 跨能域双向转换耦合与统一约束加权最小二乘表述

跨能域耦合设备统一施加端口能量/质量转换守恒约束：
- **电-氢双向耦合（P2H 电解槽 / HFC 氢燃料电池）**：$c_{\mathrm{e2h},\ell} = m_{\mathrm{h_2},\ell} - \kappa_{\mathrm{e2h},\ell}\eta_{\mathrm{e2h},\ell} P_{\mathrm{e},\ell} = 0$；
- **电-热耦合（电极锅炉 / 热泵）**：$c_{\mathrm{e2ht},\ell} = \Phi_{\mathrm{ht},\ell}(\boldsymbol{m}_{\mathrm{ht}}, \boldsymbol{T}_{\mathrm{sup}}, \boldsymbol{T}_{\mathrm{ret}}) - \mathrm{COP}_\ell P_{\mathrm{e},\ell} = 0$；
- **电-水耦合（变频电动给水增压泵）**：$c_{\mathrm{e2wt},\ell} = \Delta p_{\mathrm{wt},\ell} m_{\mathrm{wt},\ell} / (\rho_{\mathrm{wt}}\eta_{\mathrm{pump},\ell}) - P_{\mathrm{e},\ell} = 0$；
- **汽-电耦合（背压式 CHP 汽轮机）**：$c_{\mathrm{s2e},\ell} = P_{\mathrm{e},\ell} - \eta_{\mathrm{turb},\ell} m_{\mathrm{st},\ell}(h_{\mathrm{st,in},\ell} - h_{\mathrm{fw},\ell}) = 0$。

全系统状态估计归结为带非线性物理守恒等式流形与盒式可行域的优化问题：

$$
\min_{\boldsymbol{x} \in \mathbb{R}^n} \; J(\boldsymbol{x}) = \frac{1}{2} \bigl(\boldsymbol{z} - \boldsymbol{h}(\boldsymbol{x})\bigr)^\top \boldsymbol{W} \bigl(\boldsymbol{z} - \boldsymbol{h}(\boldsymbol{x})\bigr) \quad \text{s.t.} \quad \boldsymbol{c}(\boldsymbol{x}) = \boldsymbol{0}, \;\; \boldsymbol{x}_{\min} \le \boldsymbol{x} \le \boldsymbol{x}_{\max}
$$

---

## III. 深度缺测与极端坏数据下的高可靠超大规模状态估计方法

### A. 向量化先验预过滤与图论二分匹配最小伪量测自愈

在矩阵组装前，通过零对象装箱的 $O(m)$ 列式数组扫描剔除状态码异常、非有限值（$\mathrm{NaN}/\mathrm{Inf}$）、停运死岛非零读数、全局物理越界及超出设备铭牌安全裕度 $\gamma_{\mathrm{dev}}$ 的极端离群值。针对 $\ge 50\%$ 缺测导致的实测雅可比 $\boldsymbol{H}_{\mathrm{real}}$ 欠秩，构建二分图 $\mathcal{G}_{\mathrm{bip}} = (\mathcal{U}_{\mathrm{row}}, \mathcal{V}_{\mathrm{col}}, \mathcal{E}_{\mathrm{nz}})$ 并执行 Hopcroft-Karp 最大匹配 $\mathcal{M}^*$。

> **命题 1（最小拓扑感知结构满秩恢复）**：令未匹配列集合 $\mathcal{V}_{\mathrm{un}} = \mathcal{V}_{\mathrm{col}} \setminus V(\mathcal{M}^*)$ 导出的不可观测连通子网分量为 $\{\mathcal{C}_q\}_{q=1}^Q$。在各 $\mathcal{C}_q$ 内对缺失基准的状态注入标称弱伪量测（$w_{\mathrm{ps}} \in [10^{-6}, 10^{-4}]$）并对无实测支撑的显式辅助支路状态补充先验平衡伪行后，增广雅可比满足 $\mathrm{sprank}([\boldsymbol{H}_{\mathrm{real}}^\top, \boldsymbol{H}_{\mathrm{ps}}^\top]^\top) = n$，且在可观测子空间 $\mathrm{row}(\boldsymbol{H}_{\mathrm{real}})$ 上引入的渐近偏差受控于 $O(w_{\mathrm{ps}} / \min_{i \in \mathcal{I}_{\mathrm{real}}} w_i)$。

### B. 零分解前向热启动净化与共享符号因子 Huber-IRLS 预热

采用表级保护掩码 $\mathcal{I}_{\mathrm{real}} = \{i \mid \neg \mathrm{prot}_i \wedge w_i > 0\}$（完整保留标幺制下 $10^5\sim 2.5\times 10^7$ 的高压母线与支路实测），以零矩阵分解开销评估热启动 $\boldsymbol{x}_{\mathrm{warm}}^{(0)}$ 与平启动 $\boldsymbol{x}_{\mathrm{flat}}^{(0)}$ 的加权残差 $\xi_i = \sqrt{w_i}|z_i - h_i(\boldsymbol{x})|$。当 $Q_{50}, Q_{85}$ 或 $85\%$ 截尾均方 $\mathrm{TMS}_{85}$ 判定热启动显著劣化时立即切换平启动。若首轮粗估后仍存在非平启动严重畸变，则复用 CHOLMOD $\boldsymbol{A}\boldsymbol{A}^\top$ 符号分析计划执行轻量 Huber-IRLS 预热与 Nielsen 连续信赖域阻尼控制。

### C. 二维校准子桶隔离抗掩蔽定理与持久化锚点快速批删 BDR

将真实活跃量测按**物理量纲组 $g_i$** 与**对数权重阶 $k_i = \lfloor \log_{10} w_i \rfloor$** 划分为二维复合子桶 $\mathcal{B}_{(g,k)}$。对满足 $|\mathcal{B}_{(g,k)}| \ge N_{\min}$ 的子桶独立计算中位数绝对偏差（MAD）尺度 $\hat{\sigma}_{(g,k)}$ 与局部自适应门限 $\tau_{(g,k)} = \max(\tau_{\mathrm{base}}, c_\sigma \hat{\sigma}_{(g,k)})$。

> **定理 1（二维校准子桶隔离抗掩蔽律）**：记已校准全集 $\mathcal{M}_{\mathrm{cal}} = \bigcup_{|\mathcal{B}_{(g,k)}| \ge N_{\min}} \mathcal{B}_{(g,k)}$。若将物理组兜底门限 $\tau_g^{\mathrm{grp}}$ 严格约束于未校准稀疏补集 $\mathcal{B}_g \setminus \mathcal{M}_{\mathrm{cal}}$：
> $$
> \tau_i = \begin{cases} \tau_{(g_i, k_i)}, & i \in \mathcal{M}_{\mathrm{cal}} \\ \max\bigl(\tau_i^{\mathrm{init}}, \, \tau_{g_i}^{\mathrm{grp}}\bigr), & i \notin \mathcal{M}_{\mathrm{cal}} \end{cases}
> $$
> 则任意已校准主干子桶 $\mathcal{B}_{(g, k_{\mathrm{mid}})} \subset \mathcal{M}_{\mathrm{cal}}$ 在桶内粗差率 $<50\%$ 时具备 $50\%$ 崩溃点，且对同物理组高权微流子桶 $\mathcal{B}_{(g, k_{\mathrm{hi}})}$ 的任意残差膨胀保持严格零敏感度（$\partial \tau_{(g,k_{\mathrm{mid}})} / \partial r_{\mathrm{N},j} \equiv 0$）。

每轮 BDR 协同执行四项稀疏加速机制：① 在耦合图 $\boldsymbol{H}\boldsymbol{H}^\top$ 上抽取 $d$-跳独立候选集；② $O(\mathrm{nnz})$ 活跃列度保护与删前二分图结构满秩预检（$n < 80,000$）；③ 跨轮持久化锚点 Block Woodbury 低秩电容矩阵更新与杠杆传播；④ 兼容 $w_i \le 10^9$ 的非精确牛顿早停及超大规模中间试探安全步数上限 $K_{\mathrm{cap}} \in [32, 36]$（终轮自动按原严格容差精化收口）。

### D. 抗浮点大数吞没的均衡缩放增广拉格朗日（Equilibrated ALM）流形投影

对终端等式约束施加行范数几何均衡缩放 $\tilde{\boldsymbol{c}}(\boldsymbol{x}) = \boldsymbol{D}_c \boldsymbol{c}(\boldsymbol{x})$（$D_{c,ll} = \|\boldsymbol{C}_{l,:}\|_2^{-1}$）与适度罚参数 $\rho_{\mathrm{alm}} = \beta_{\mathrm{alm}} \bar{s}_{\mathrm{real}}^2$，在保持正态矩阵稀疏模式与严格 SPD 的同时更新乘子 $\boldsymbol{\lambda}^{(\nu+1)} = \boldsymbol{\lambda}^{(\nu)} + \rho_{\mathrm{alm}}\tilde{\boldsymbol{c}}(\boldsymbol{x}^{(\nu+1)})$。

> **命题 2（无大数相消的平方差精确增量线搜索）**：当蒸汽比焓等未标幺残差令背景目标 $\Phi_{\mathrm{bg}} = \frac{1}{2}\boldsymbol{r}_s^\top \boldsymbol{W}_s \boldsymbol{r}_s \sim 10^{11}$ 且流形投影真实下降量 $|\Delta \mathcal{L}| < \frac{1}{2}\mathrm{ulp}(\Phi_{\mathrm{bg}})$ 时，利用平方差分解直接计算逐元素增量：
> $$
> \Delta \mathcal{L}_{\mathrm{ALM}}(\boldsymbol{x}_{\mathrm{cand}}; \boldsymbol{x}_{\mathrm{cur}}, \boldsymbol{\lambda}) = \frac{1}{2}\sum_{i=1}^{m_s} w_{s,i}\bigl(r_{s,i}^{\mathrm{cand}} - r_{s,i}^{\mathrm{cur}}\bigr)\bigl(r_{s,i}^{\mathrm{cand}} + r_{s,i}^{\mathrm{cur}}\bigr) + \sum_{l=1}^{p} \lambda_l\bigl(\tilde{c}_l^{\mathrm{cand}} - \tilde{c}_l^{\mathrm{cur}}\bigr) + \frac{\rho_{\mathrm{alm}}}{2}\sum_{l=1}^{p}\bigl(\tilde{c}_l^{\mathrm{cand}} - \tilde{c}_l^{\mathrm{cur}}\bigr)\bigl(\tilde{c}_l^{\mathrm{cand}} + \tilde{c}_l^{\mathrm{cur}}\bigr)
> $$
> 可在求和前完全消去 $O(\Phi_{\mathrm{bg}})$ 常数项，对任意微小修正步保持 $O(\epsilon_{\mathrm{mach}})$ 相对精度。

---

## IV. 算例验证与深度性能审计（Case Studies）

### A. 算例一：91 节点园区级“交-直-氢-热-水-汽”六域全耦合透明算例

构建包含 20 节点双电压 AC 环网、11 节点 $\pm 10\text{ kV}$ DC 配网（经 2 座 VSC 互联）、16 节点 $18.5\text{ bar}$ 氢气管网（耦合 P2H 电解槽）、16 节点区域供回水热网（耦合电极锅炉）、14 节点 $5.8\text{ bar}$ 工业给水网（耦合变频电动增压泵）及 14 节点 $14.8\text{ bar}$ 过热蒸汽网（耦合背压式 CHP 汽轮机）的 91 节点六域全耦合系统。全网施加 $>50\%$ 量测缺失（含节点 6~9 区域 $92\%$ RTU 黑障盲区）、$1\%\sim 3\%$ 背景噪声、污染热启动及 $12.5\%$ 多模式强粗差。

![图1：91节点六域全耦合园区系统逐节点状态跟踪对比图](figures/fig1_campus_6domain_tracking.png)

如图 1 所示，传统无防护 WLS 基线在粗差与盲区耦合拉扯下出现剧烈幅值越界与压温失真，而本文方法在全部六个物理子域均精准贴合真实潮流曲线：
- **AC 母线电压 $\mathrm{RMSE}$**：由 $0.06336\text{ p.u.}$ 降至 **$0.00834\text{ p.u.}$（降低 $86.8\%$）**；
- **DC 极母线电压 $\mathrm{RMSE}$**：由 $0.10195\text{ p.u.}$ 降至 **$0.01021\text{ p.u.}$（降低 $90.0\%$）**；
- **氢气管网气压 $\mathrm{RMSE}$**：由 $0.9156\text{ bar}$ 降至 **$0.0686\text{ bar}$（降低 $92.5\%$）**；
- **供热管网供水温度 $\mathrm{RMSE}$**：由 $40.82\,^\circ\mathrm{C}$ 降至 **$5.05\,^\circ\mathrm{C}$（降低 $87.6\%$）**；
- **工业给水管网水压 $\mathrm{RMSE}$**：由 $30.16\text{ bar}$ 降至 **$0.1144\text{ bar}$（降低 $99.6\%$）**；
- **工业蒸汽网比焓 $\mathrm{RMSE}$**：由 $216.83\text{ kJ/kg}$ 降至 **$44.05\text{ kJ/kg}$（降低 $79.7\%$）**。

---

### B. 算例二：100 例中大规模（$1,000\sim 5,000$ 节点）多场景统计验证

在覆盖五大系统类别、5 种网络参数工况与 3 种权重体制的 100 个随机恶劣算例（缺测率 $50.3\%\sim 76.7\%$、全量测随机偏差 $5\%\sim 30\%$、粗差率 $1.05\%\sim 19.90\%$）上，预过滤器极端离群命中率达 $99.19\%$（$9,577/9,655$），异常状态码命中率达 $99.92\%$；**$100/100$ 原始欠秩不可观测算例经最小伪量测自愈后 $100\%$ 恢复可观测并全部收敛**（表 II、图 2）。均衡缩放 ALM 投影将交流系统零注入残差 $P_{90}$ 压降 $151$ 倍至 $2.86\times 10^{-5}\text{ p.u.}$，混联系统 $P_{90}$ 压降至 $3.62\times 10^{-6}\text{ p.u.}$。

**表 II：100 例中大规模基准集（$1,000\sim 5,000$ 节点）收敛性能与精度统计结果**

| 系统类别（样本数） | 原始欠秩 $\to$ 修复后可观测 | 收敛率 | 终轮迭代 $P_{50} \, / \, P_{90}$ | 零注入 $\|\boldsymbol{c}_{\mathrm{zi}}\|_\infty$ ($P_{50} \, / \, P_{90}$) | 零注入 $\mathrm{RMS}(\boldsymbol{c}_{\mathrm{zi}})$ ($P_{50} \, / \, P_{90}$) | 状态真值 $\mathrm{RMSE}$ ($P_{50} \, / \, P_{90}$) | 中位耗时 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **AC 交流网 (25)** | $25/25 \to 25/25$ | **$100\%$** | $9.0 \, / \, 27.0$ | $3.50\times 10^{-6} \, / \, 2.86\times 10^{-5}$ | $1.00\times 10^{-7} \, / \, 1.06\times 10^{-6}$ | $0.0425 \, / \, 0.1181$ | $6.98\text{ s}$ |
| **DC 直流网 (20)** | $20/20 \to 20/20$ | **$100\%$** | $4.0 \, / \, 24.3$ | $1.15\times 10^{-6} \, / \, 1.72\times 10^{-5}$ | $5.00\times 10^{-8} \, / \, 1.06\times 10^{-6}$ | $0.1005 \, / \, 0.1838$ | $2.62\text{ s}$ |
| **HYB 交直流混联 (20)** | $20/20 \to 20/20$ | **$100\%$** | $20.5 \, / \, 74.4$ | $4.50\times 10^{-7} \, / \, 3.62\times 10^{-6}$ | $0.00 \, / \, 2.00\times 10^{-7}$ | $0.0594 \, / \, 0.1090$ | $15.73\text{ s}$ |
| **FLUID 氢/热/水/汽 (20)** | $20/20 \to 20/20$ | **$100\%$** | $52.0 \, / \, 66.4$ | $8.08\times 10^{-3} \, / \, 9.62\times 10^{-1}$ | $4.01\times 10^{-4} \, / \, 4.16\times 10^{-2}$ | $0.2478 \, / \, 2.0270$ | $16.91\text{ s}$ |
| **ME 多能联合系统 (15)** | $15/15 \to 15/15$ | **$100\%$** | $44.0 \, / \, 74.2$ | 电侧 $P_{50}=7.13\times 10^{-5}$ | $3.93\times 10^{-3} \, / \, 5.56\times 10^{-2}$ | $0.0156 \, / \, 0.0428$ | $42.67\text{ s}$ |

![图2：100例千至五千节点基准集零注入残差压降箱线图与状态RMSE经验累积分布](figures/fig4_r8_100cases_distributions.png)

---

### C. 算例三：10 例万至五万节点超大规模极限压力测试与核心机理消融分析

在节点规模 $10,000\sim 50,000$（状态维数 $16,201\sim 132,594$）的 10 个超大规模极限算例上（表 III），预过滤器极端异常拦截率达 **$99.87\%$**、异常状态码拦截率达 **$100\%$**、对 $464,313$ 条含噪干净测点保持 **$0$ 误伤**；全部 10 例在 $0.02\sim 0.43\text{ s}$ 内完成可观测自愈并 $100\%$ 收敛，且**终轮与全部中间 BDR 轮次迭代 $>80$ 步的算例数双双清零（全局最大 $r_{\max} = 72$）**。

**表 III：10 例万至五万节点（$10,000\sim 50,000$ 节点）超大规模全链路遥测与精度结果**

| 编号 | 场景与节点规模 $N$ | 状态维数 $n$ | 缺测率 / 粗差率 | 原始缺秩 $\delta \to$ 伪量测 | 迭代 `it (rmax, 总步/轮)` | 零注入最大残差 $\|\boldsymbol{c}_{\mathrm{zi}}\|_\infty$ | 零注入 $\mathrm{RMS}(\boldsymbol{c}_{\mathrm{zi}})$ | 电压/压力真值 $\mathrm{RMSE}$ | 预处理 / 估计耗时 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `#01` | `Heat` 供热网 ($10,000$) | $25,089$ | $60.1\% \, / \, 15.4\%$ | $13,324 \to 11,006$ | `42 (72, 786/27r)` | $1.83\times 10^{-1}$ ($P_{95}=7.89\times 10^{-5}$) | $4.93\times 10^{-3}$ | $\mathrm{WRMS}=1.811$ | $0.09\text{ s} \, / \, 42.8\text{ s}$ |
| `#02` | `HYB` 柔直混联 ($12,000$) | $22,090$ | $54.1\% \, / \, 17.9\%$ | $448 \to 12,908$ | `32 (34, 233/12r)` | **$6.90\times 10^{-6}$** | **$1.00\times 10^{-7}$** | $0.1854$ | $0.02\text{ s} \, / \, 35.4\text{ s}$ |
| `#03` | `AC` 开关变电站 ($14,000$) | $34,438$ | $67.2\% \, / \, 9.7\%$ | $455 \to 24,457$ | `5 (36, 412/23r)` | **$1.70\times 10^{-6}$** | **$0.00$** | $0.0465$ | $0.05\text{ s} \, / \, 95.7\text{ s}$ |
| `#04` | `DC` 直流开关网 ($18,000$) | $16,201$ | $60.8\% \, / \, 12.0\%$ | $424 \to 33,787$ | `3 (26, 46/7r)` | **$0.00$** | **$0.00$** | $0.1497$ | $0.02\text{ s} \, / \, 2.6\text{ s}$ |
| `#05` | `Steam` 蒸汽网 ($22,000$) | $44,012$ | $53.0\% \, / \, 1.9\%$ | $12,375 \to 12,130$ | `30 (30, 65/3r)` | $5.58$ ($P_{95}=1.89\times 10^{-2}$) | $7.90\times 10^{-2}$ | $0.8555$ | $0.32\text{ s} \, / \, 39.4\text{ s}$ |
| `#06` | `ME` 多能耦合 ($30,000$) | $46,221$ | $65.1\% \, / \, 10.5\%$ | $3,885 \to 27,353$ | `56 (56, 142/6r)` | 电侧 $1.45\times 10^{-4}$；流侧 $7.06\times 10^{-2}$ | $7.78\times 10^{-4}$ | **$0.0125$** (电侧) | $0.05\text{ s} \, / \, 184.0\text{ s}$ |
| `#07` | `HYB` 多端柔直 ($35,000$) | $72,751$ | $67.2\% \, / \, 6.2\%$ | $3,621 \to 59,942$ | `7 (36, 155/15r)` | **$4.50\times 10^{-6}$** | **$1.00\times 10^{-7}$** | **$0.0213$** | $0.11\text{ s} \, / \, 106.5\text{ s}$ |
| `#08` | `Gas/H2` 高压气氢 ($40,000$) | $40,012$ | $74.0\% \, / \, 8.3\%$ | $17,062 \to 6,462$ | `71 (71, 377/20r)` | $5.42\times 10^{-2}$ ($P_{95}=1.46\times 10^{-4}$) | $5.51\times 10^{-4}$ | **$0.0384$** | $0.43\text{ s} \, / \, 109.9\text{ s}$ |
| `#09` | `DC` 超大直流 ($45,000$) | $45,502$ | $70.3\% \, / \, 3.5\%$ | $520 \to 37,335$ | `2 (27, 269/53r)` | **$2.60\times 10^{-6}$** | **$1.00\times 10^{-7}$** | **$0.0364$** | $0.10\text{ s} \, / \, 74.4\text{ s}$ |
| `#10` | `AC` 极限环网 ($50,000$) | **$132,594$** | $59.0\% \, / \, 14.3\%$ | $2,108 \to 71,585$ | `32 (36, 212/11r)` | **$7.73\times 10^{-5}$** ($P_{95}=4.00\times 10^{-7}$) | **$7.00\times 10^{-7}$** | $0.3855$ | $0.14\text{ s} \, / \, 157.0\text{ s}$ |

![图3：二维校准子桶隔离抗掩蔽包络机理与超大规模管网BDR消融对比](figures/fig2_subbucket_antimasking.png)

![图4：超大规模BDR累计迭代压缩轨迹与大背景无损增量ALM零注入投影曲线](figures/fig3_alm_and_bdr_convergence.png)

![图5：万至五万节点超大规模计算可扩展性标度律与单轮最大迭代压降对比](figures/fig5_r9_ultrascale_scalability.png)

结合图 3–图 5 的消融实验可见：
1. **消除跨数量级粗差掩蔽与健康测点误删（图 3）**：在 `#01 Heat 10k` 上，定理 1 的校准子桶隔离机制使真粗差检出数由 $3$ 跃升 **$181$ 倍** 至 **$543$**，真实量测加权残差 `WRMS` 由 $21.36$ 压降至 **$1.81$**；在 `#05 Steam 22k` 上，干净测点误删数由 $6,590$（$15.01\%$）暴降 **$12.1$ 倍** 至 **$544$**（$1.24\%$），使全测试集总体误删率下降 **$48.9\%$**。
2. **攻克 $10^{11}$ 比焓背景下的浮点大数吞没（图 4b）**：在 `#05 Steam 22k`（非等式背景目标 $\approx 5.6\times 10^{11}$）上，传统全目标相减线搜索因双精度舍入吞没完全停滞（`RMS` 维持 $0.1951$），而命题 2 的平方差无损增量线搜索将零注入 `RMS` 压降 **$59.5\%$**（至 **$0.0790$**）、$P_{95}$ 残差压降 **$74.2\%$**（至 **$0.0189$**）。
3. **十万维状态空间的亚二次近似线性扩展性（图 4a、图 5）**：删前二分图结构满秩预检将 `#08 Gas/H2 40k` 求解耗时由 $256.6\text{ s}$ 压缩至 **$109.9\text{ s}$（提速 $2.33$ 倍）**；在规模最大的 `#10 AC 50k`（$50,000$ 节点、$132,594$ 状态、$219,019$ 行有效与伪量测）上，前向初值净化与非精确步数上限控制将单轮峰值步数由 $150$ 压至 **$36$**，全链路 $11$ 轮 BDR 加终端 ALM 投影总耗时由 $550.8\text{ s}$ 降至 **$157.0\text{ s}$（提速 $3.51$ 倍，平均单步线性求解仅 $0.74\text{ s}$）**。

---

## V. 结论（Conclusion）

本文提出了一套面向**交流-直流-氢-热-水-蒸汽**六域综合能源系统的高可靠超大规模状态估计理论与算法体系。通过建立广义幂律压势与 $C^1$ 正则化耦合模型、Hopcroft-Karp 最小伪量测可观测自愈、零分解前向热启动净化、二维校准子桶隔离抗掩蔽快速批删 BDR 以及无损平方差增量均衡缩放 ALM 流形投影，在跨越 $91$ 节点至 $50,000$ 节点（$132,594$ 维状态）的全部 $111$ 个极端缺失与强异构粗差测试算例上实现了 $100\%$ 可观测恢复、$100\%$ 稳健收敛与高精度物理守恒。未来工作将融合氢气管存（Linepack）与供热热惯性动态过程，进一步研究支持混氢比例在线协同辨识的准动态多能状态估计方法。

---

## 参考文献（References）

完整 BibTeX 文献库见同目录 `references.bib`（共收录 26 篇 *IEEE Trans. Power Syst.*、*IEEE Trans. Smart Grid*、*IEEE Trans. Sustain. Energy*、*Appl. Energy* 与 *ACM Trans. Math. Softw.* 经典及前沿文献）。
