# IEEE TSG 第 3 篇微电网状态估计论文投稿预自查与修订核销报告

- **论文目录**：[ieee_tsg_microgrid_se](file:///d:/codex/analysis/docs/paper/ieee_tsg_microgrid_se)
- **英文稿**：[main_ieee_tsg_mg_en.tex](file:///d:/codex/analysis/docs/paper/ieee_tsg_microgrid_se/main_ieee_tsg_mg_en.tex) → [paper_ieee_tsg_mg_en.pdf](file:///d:/codex/analysis/docs/paper/ieee_tsg_microgrid_se/paper_ieee_tsg_mg_en.pdf)（2075.2 KB）
- **中文对照稿**：[main_ieee_tsg_mg_zh.md](file:///d:/codex/analysis/docs/paper/ieee_tsg_microgrid_se/main_ieee_tsg_mg_zh.md) → [paper_ieee_tsg_mg_zh.pdf](file:///d:/codex/analysis/docs/paper/ieee_tsg_microgrid_se/paper_ieee_tsg_mg_zh.pdf)（3076.4 KB）
- **唯一实测真值数据源**：[mg_revision_data.json](file:///d:/codex/analysis/docs/paper/ieee_tsg_microgrid_se/data/mg_revision_data.json)（[run_mg_revision_all.py](file:///d:/codex/analysis/docs/paper/ieee_tsg_microgrid_se/scripts/run_mg_revision_all.py) 生成）
- **自动审计脚本**：[audit_mg_paper.py](file:///d:/codex/analysis/docs/paper/ieee_tsg_microgrid_se/scripts/audit_mg_paper.py)（全项通过，exit 0）

---

## 一、自动化静态、去 AI 味与 JSON-正文对账审计结果（100% PASS）

| 核查维度 | 实测结果 | 状态 |
|---|---|---|
| 英文摘要词数（IEEE TSG 建议 $\le 250$ 词） | **248 词** | PASS |
| Bib 引用闭环（`references_mg.bib`） | **37 定义 / 37 引用**，0 缺失 / 0 未用 | PASS |
| 公式全引用与中英文编号一致 | **14 / 14** 全部显式引用，中英文严格对齐 | PASS |
| 图定义顺序、Fig. 2 图文算例一致性与矢量图存在性 | **5 / 5** 严格递增，Fig. 2 图题与坐标轴（`IEEE69-S1`, `IEEE33-S2`）完全一致 | PASS |
| 表定义顺序与双语对齐 | **6 / 6** 严格递增，中英文严格一一对应 | PASS |
| 中英文正文章节与参考文献顺序 | **6 章 / 37 条文献** 首次出现顺序 100% 一致 | PASS |
| 去 AI 味与内部工程词黑名单扫描 | `leaks_en=[]`, `leaks_zh=[]`, `thm_envs=[]`（零门控/指印/证书/势阱/守门/精修/保秩/gated/fingerprint/guard/polish/crucially 等） | PASS |
| JSON-正文自动数值对账（`mg_revision_data.json`） | `json_mismatches=[]`（Table I、IEEE 33/69 维度、核心耗时/RMSE 及无自测误遥信 $\chi^2$ 零偏差） | PASS |
| 中英文双版 PDF 导出 | EN `2075.2 KB` / ZH `3076.4 KB` | PASS |

---

## 二、评阅意见（C1–C5 & m1–m5）及文风要求逐条核销

| 编号 | 核心问题 | 最终核销结果 | 状态 |
|---|---|---|---|
| **C1** | 权重口径与噪声标准差不一致、$J$ 缺乏卡方统计意义 | 全量实验严格采用 $w_k = s_0/\sigma_k^2$（$s_0=10^{-2}$），噪声严格按对应标幺标准差 $\sigma_k$ 生成，无量纲卡方直接等于 $\chi^2 = 2 J_{\mathrm{real}}/s_0$。 | 已解决 |
| **C2** | Fig. 2 图题与坐标轴算例冲突 | 中英文 Fig. 2 图题统一修订为 `IEEE69-S1` 与 `IEEE33-S2`，并纳入 `audit_mg_paper.py` 自动断言。 | 已解决 |
| **C3** | 未收敛常规求解器全局 RMSE 被稀释，缺局部振荡与终止步长判据 | Table II 与 Table VI 均新增轻载支路最大电流误差 $I_{\mathrm{light}}^{\max}$（`|I_true|<0.03 p.u.`），正文补充未收敛求解器的终端更新步长（`3.6e-5–1.2e-3`）及 `StdLM` 局部误差上升证据。 | 已解决 |
| **C4** | 断路器误遥信实验依赖开关自身零读数且与脚本不一致 | 统一为 IEEE 33 `ac_bk_tie_12_22` 且**完全不配该开关自身量测**；误报合闸时 $\chi^2 = 268.0$（超 $\chi^2_{0.99}(158)=202.3$），试断开该开关后 $\chi^2$ 降至 `150.4`（$V_{\mathrm{ac}}$ RMSE 降 $3.94\times$），而试断开健康联络开关 `ac_bk_tie_8_21` 仍为 `191.2`，一键可复现。 | 已解决 |
| **C5** | 同引擎消融模块分工与 Power-GSE 直接对比缺失 | Section V-B 明确拆解“CHOLMOD + 双曲平滑 + 连续 Nielsen 信赖域保 100% 收敛底线，$\bm{V}_{\mathrm{curv}}$ 解决零流切向曲率失配并提速 $1.14\times\text{--}2.17\times$”；Section V-D 补充低电压（$V_3=0.831\text{ p.u.}$）30 轮显式复电流 vs. 功率型 GSE 对照（平均迭代 `7.5` vs. `8.5` 步，且支持精确二阶项）。 | 已解决 |
| **m1–m5** | Fig. 1/4/5 排版去遮挡、Algorithm 流程、参数敏感性、孤岛边界与 VSC 参数 | Fig. 1 全转 LaTeX 数学排版且汇流箭头无交叉，Fig. 4 零曲线穿字，Fig. 5 零图例压柱；Section IV-B 补充七步完整流程与 $O(\mathrm{nnz}(\bm{L}))+O(n_{\mathrm{curv}})$ 复杂度；Section V-D 补充 $z_{\mathrm{th}}$ 与 $\epsilon_c$ 敏感性验证；明确主从孤岛构网边界与 VSC 损耗参数 $a_k,b_k,c_k$。 | 已解决 |
| **文风** | 去除 AI 味、禁止造新词与长难句、贴近电气工程博士手写体 | 中英文通篇改为短句平实、从物理问题出发的学术表述，全面清零“门控/闭环/证书/指印/势阱/刚度壁/守门/精修/保秩/gated/fingerprint/guard/polish/crucially/notably”等用词，并由 `audit_mg_paper.py` 强制黑名单锁定。 | 已解决 |
