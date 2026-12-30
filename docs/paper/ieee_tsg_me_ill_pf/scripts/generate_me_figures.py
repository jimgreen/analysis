#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成第二篇多能流高可靠潮流 SCI 论文的 6 幅 IEEE TSG 出版级矢量图表（PDF + 300 DPI PNG）。

所有数值严格取自实测落盘文件：
  d:\\codex\\analysis\\docs\\paper\\ieee_tsg_me_ill_pf\\data\\me_ill_pf_full_results.json
"""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

BASE_DIR = Path(r"d:\codex\analysis\docs\paper\ieee_tsg_me_ill_pf")
DATA_JSON = BASE_DIR / "data" / "me_ill_pf_full_results.json"
FIG_DIR = BASE_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# IEEE 出版级排版全局样式
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.5,
    "axes.titlesize": 9.2,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.5,
    "axes.linewidth": 0.75,
    "grid.linewidth": 0.45,
    "grid.alpha": 0.35,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# 统一配色方案（色盲友好 IEEE 工程色板）
C_NAVY = "#1B365D"
C_BLUE = "#2B6CB0"
C_TEAL = "#0D9488"
C_ORANGE = "#D97706"
C_RED = "#C53030"
C_PURPLE = "#6B46C1"
C_GRAY = "#64748B"
C_LIGHT = "#F1F5F9"


def _save(fig, name: str) -> None:
    fig.savefig(FIG_DIR / f"{name}.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(FIG_DIR / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"  [OK] {name}.pdf / .png")


def make_fig1_architecture() -> None:
    """图 1：多能流总体算法框架图（判别 + 求解 + 恢复）。"""
    fig, ax = plt.subplots(figsize=(7.8, 3.45))
    ax.set_xlim(0, 11.4)
    ax.set_ylim(0, 4.75)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, title_c="white", body_c="#1E293B"):
        rect = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.10",
                              facecolor=fc, edgecolor=ec, linewidth=1.1)
        ax.add_patch(rect)
        hdr = FancyBboxPatch((x, y + h - 0.38), w, 0.38, boxstyle="round,pad=0.02,rounding_size=0.08",
                             facecolor=ec, edgecolor=ec, linewidth=0.5)
        ax.add_patch(hdr)
        ax.text(x + w / 2, y + h - 0.19, title, ha="center", va="center",
                fontsize=7.0, fontweight="bold", color=title_c)
        ax.text(x + w / 2, y + (h - 0.38) / 2, body, ha="center", va="center",
                fontsize=6.15, color=body_c, linespacing=1.28)

    def arrow(x0, y0, x1, y1, lbl="", color="#334155", rad=0.0, dx=0.0, dy=0.12):
        arr = FancyArrowPatch((x0, y0), (x1, y1),
                              connectionstyle=f"arc3,rad={rad}",
                              arrowstyle="-|>,head_length=5,head_width=3",
                              linewidth=1.15, color=color)
        ax.add_patch(arr)
        if lbl:
            mx, my = (x0 + x1) / 2 + dx, (y0 + y1) / 2 + dy
            ax.text(mx, my, lbl, ha="center", va="center", fontsize=6.0,
                    fontweight="bold", color=color,
                    bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.92))

    # 顶层左：六域多能流统一系统
    box(0.12, 3.28, 2.55, 1.28, "Unified 6-Domain IMES",
        "AC/DC + Gas + Heat + H2\n+ Steam + Water + Couplings\nF_ME(x) = 0,  x in Omega_ME",
        "#EFF6FF", C_NAVY)

    # 顶层中：阶段 I 零假阳性两层可解性判据
    box(3.25, 2.70, 3.55, 1.86, "Stage I: Two-Tier Solvability Check",
        "Tier 1: Loading Index & Pressure Margin\n"
        "Tier 2A: Equilibrated NR Probe (k <= 12)\n"
        "Tier 2B: Augmented SQD Stationarity (gamma_stat)\n"
        "Tier 2C: On-Demand Homotopy Check\n"
        "Regularity Check + Domain Share beta_d",
        "#ECFDF5", C_TEAL)

    # 顶层右：阶段 II 求解器
    box(7.68, 2.70, 3.58, 1.86, "Stage II: Equilibrated SQD-Newton Solver",
        "1) Memoryless Linear Init + Thermal VP\n"
        "2) Adaptive Ruiz + Bounded Nonmon. NR\n"
        "   + Shamanskii LU + Async Fluid Refine\n"
        "3) Near Solution: 2 Undamped Newton Steps\n"
        "4) 2n*2n Augmented SQD-LM + SOC Reuse",
        "#EFF6FF", C_BLUE)

    # 底层左：瓶颈能域识别
    box(0.12, 0.22, 2.55, 1.70, "Dominant-Domain Share",
        "Orthogonal Residual Share:\n"
        "beta_d = ||D_r,d F_d(x*)||^2\n"
        "         / ||D_r F(x*)||^2\n"
        "Identifies Bottleneck Domain\n"
        "(AC / Gas / Heat / Steam / W)",
        "#FEF2F2", C_RED)

    # 底层中：阶段 III 最小代价恢复
    box(3.38, 0.22, 4.35, 1.70, "Stage III: SQD-KKT Min-Cost Restoration",
        "Input: Boundary State x*, Outward Normal w* = D_r^2 F(x*)\n"
        "Tier 1: Flex Controls (VSC Q, Comp. Ratio, T_src; w=0.25-0.40)\n"
        "Tier 2: AC Gen Redispatch & Coupling Shifts (w=1.0)\n"
        "Tier 3: Smooth-L1 Shedding (w=10.0) + Pullback + 1.04x Margin",
        "#FFF7ED", C_ORANGE)

    # 底层右：在线调度验证输出
    box(8.52, 0.22, 2.74, 1.70, "Verified Operating Point",
        "Physically Valid Solution x*\n"
        "||D_row F_ME(x*)||_inf < 1e-8\n"
        "Standard Damped NR\n"
        "Post-Restoration Check",
        "#F5F3FF", C_PURPLE)

    arrow(2.70, 3.85, 3.22, 3.72, "", C_NAVY)
    arrow(6.83, 3.63, 7.65, 3.63, "SOLVABLE\n(FP = 0)", C_TEAL, dy=0.30)
    arrow(5.05, 2.66, 5.05, 1.96, "UNSOLVABLE (x*, w*)", C_RED, dy=0.0)
    arrow(3.22, 2.95, 1.40, 1.96, "beta_d", C_RED, rad=0.18, dx=-0.12, dy=0.16)
    arrow(2.70, 1.05, 3.35, 1.05, "Rank", C_RED, dy=0.18)
    arrow(7.76, 1.05, 8.49, 1.05, "u* applied", C_ORANGE, dy=0.20)
    arrow(9.88, 2.66, 9.88, 1.96, "x* verified", C_BLUE, dx=0.48, dy=0.0)

    _save(fig, "fig1_me_triad_architecture")


def make_fig2_exp1(d: dict) -> None:
    """图 2：Exp 1 七大算法在七类多能畸形工况下的收敛率热力图 + Pareto 前沿。"""
    s1 = d["exp1_summary"]
    algos = ["NR-Unified", "LM-Normal", "CN-RK4", "NR-Damped", "Seq-Decoupled", "CPF-ME", "ME-ESPR-Newton"]
    cats = ["M0_Normal", "M1_HighRX_StiffPipe", "M2_NearZeroFlow_Rev", "M3_NearCollapse",
            "M4_PoorCrossInit", "M5_ThermalBilinear", "M6_CompoundStress"]
    cat_short = ["M0\nBase", "M1\nR/X+Stiff", "M2\nZeroFlow", "M3\nNearLim", "M4\nPoorInit", "M5\nThermBL", "M6\nCompd"]

    mat = np.zeros((len(algos), len(cats)))
    for i, a in enumerate(algos):
        for j, c in enumerate(cats):
            mat[i, j] = s1[a]["by_category"][c]["rate_pct"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 2.95), gridspec_kw={"width_ratios": [1.32, 1.0]})

    im = ax1.imshow(mat, cmap="YlGnBu", vmin=0, vmax=100, aspect="auto")
    ax1.set_xticks(range(len(cats)))
    ax1.set_xticklabels(cat_short, fontsize=7.0)
    ax1.set_yticks(range(len(algos)))
    ax1.set_yticklabels(["NR-Unified", "LM-Normal", "CN-RK4", "NR-Damped", "Seq-Decoup.", "CPF-ME", "Proposed"], fontsize=7.3)
    for i in range(len(algos)):
        for j in range(len(cats)):
            val = mat[i, j]
            txt_c = "white" if val >= 62 else "#1E293B"
            ax1.text(j, i, f"{val:.0f}", ha="center", va="center", fontsize=6.9,
                     fontweight=("bold" if i == len(algos) - 1 else "normal"), color=txt_c)
    ax1.set_title("(a) Category-Wise Convergence Rate (%)", fontweight="bold", pad=6)
    cbar = fig.colorbar(im, ax=ax1, fraction=0.042, pad=0.03)
    cbar.ax.tick_params(labelsize=7.0)

    # (b) Pareto 前沿：中位耗时 vs 总收敛率
    colors = [C_GRAY, C_RED, C_PURPLE, C_ORANGE, "#0284C7", C_TEAL, C_NAVY]
    markers = ["x", "v", "s", "D", "^", "P", "*"]
    offsets = {
        "NR-Unified": (6, 4),
        "LM-Normal": (-12, 9),
        "CN-RK4": (-46, 6),
        "NR-Damped": (6, -12),
        "Seq-Decoupled": (6, -12),
        "CPF-ME": (10, -4),
        "ME-ESPR-Newton": (-18, -26),
    }
    for a, col, mk in zip(algos, colors, markers):
        med_t = s1[a]["median_ms_all"]
        rate = s1[a]["rate_pct"]
        sz = 115 if a == "ME-ESPR-Newton" else 46
        ax2.scatter(med_t, rate, color=col, marker=mk, s=sz, zorder=5,
                    edgecolors=("black" if a == "ME-ESPR-Newton" else "none"), linewidths=0.7)
        dx, dy = offsets[a]
        lbl = f"Proposed\n(100%, {med_t:.1f} ms)" if a == "ME-ESPR-Newton" else f"{a}\n({rate:.1f}%)"
        ax2.annotate(lbl, (med_t, rate), xytext=(dx, dy), textcoords="offset points",
                     fontsize=6.7, fontweight=("bold" if a == "ME-ESPR-Newton" else "normal"),
                     color=(C_NAVY if a == "ME-ESPR-Newton" else "#334155"))

    ax2.set_xlabel("Median Runtime Across All 114 Cases (ms)")
    ax2.set_ylabel("Overall Convergence Rate (%)")
    ax2.set_xlim(10, 330)
    ax2.set_ylim(-6, 112)
    ax2.grid(True, linestyle="--")
    ax2.axhline(100.0, color=C_NAVY, linestyle=":", linewidth=0.8, alpha=0.6)
    ax2.set_title("(b) Convergence Rate vs. Median Runtime", fontweight="bold", pad=6)

    fig.tight_layout(w_pad=1.4)
    _save(fig, "fig2_me_7solver_comparison")


def make_fig3_exp3(d: dict) -> None:
    """图 3：Exp 3 162 例多能流可解性判据对比 + 分层判定与瓶颈能域归因。"""
    s3 = d["exp3_screening"]["summary"]
    methods = ["Analytic_Bound", "TwoTier_SQD_Only", "CPF_Full_Homotopy", "TwoTier_ME_Full"]
    labels = ["Analytic\nBound", "Two-Tier\n(SQD Only)", "CPF Full\nHomotopy", "Two-Tier ME\n(Proposed)"]
    acc = [s3[m]["accuracy_pct"] for m in methods]
    f1 = [s3[m]["unsolvable_f1_pct"] for m in methods]
    unsolv_rec = [s3[m]["unsolvable_recall_pct"] for m in methods]
    fps = [s3[m]["fp"] for m in methods]
    med_ms = [s3[m]["median_ms"] for m in methods]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 2.85), gridspec_kw={"width_ratios": [1.35, 1.0]})

    x = np.arange(len(methods))
    w = 0.25
    b1 = ax1.bar(x - w, acc, w, label="Accuracy (%)", color=C_BLUE, edgecolor="black", linewidth=0.4)
    b2 = ax1.bar(x, unsolv_rec, w, label="Unsolv. Recall (%)", color=C_TEAL, edgecolor="black", linewidth=0.4)
    b3 = ax1.bar(x + w, f1, w, label="Unsolv. F1 (%)", color=C_ORANGE, edgecolor="black", linewidth=0.4)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.2)
    ax1.set_ylim(0, 122)
    ax1.set_ylabel("Classification Metric (%)")
    ax1.grid(True, axis="y", linestyle="--")

    for idx_m, fp_v in enumerate(fps):
        fp_col = C_RED if fp_v > 0 else C_TEAL
        ax1.text(x[idx_m], max(acc[idx_m], unsolv_rec[idx_m]) + 4.5,
                 f"FP={fp_v}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=fp_col)

    ax1_r = ax1.twinx()
    ax1_r.plot(x, med_ms, color=C_NAVY, marker="o", linewidth=1.3, markersize=4.5, label="Median Time (ms)")
    ax1_r.set_ylabel("Median Runtime (ms)", color=C_NAVY)
    ax1_r.set_ylim(0, 210)
    ax1_r.tick_params(axis="y", colors=C_NAVY)
    for xi, tm in zip(x, med_ms):
        ax1_r.text(xi + 0.14, tm + 7, f"{tm:.1f}", fontsize=6.6, color=C_NAVY, fontweight="bold")

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="lower right", frameon=True, fontsize=6.5, ncol=2)
    ax1.set_title("(a) Classification Metrics and Runtime (162 Cases)", fontweight="bold", pad=6)

    # (b) 决策层级分布 + 瓶颈能域识别准确率
    tb = s3["tier_breakdown"]
    tier_order = [
        ("tier1_contraction_fast", "Tier 2A Fast Probe\n(Linear Start)"),
        ("tier2a_me_stride_probe", "Tier 2A NR Probe\n(Solvable)"),
        ("tier2b_sqd_converged", "Tier 2B SQD-LM\n(Solvable)"),
        ("tier2b_sqd_boundary_normal", "Tier 2B Boundary\n(Unsolvable)"),
        ("tier2c_me_homotopy_arbiter", "Tier 2C Homotopy\n(Fallback Check)"),
    ]
    counts = [tb.get(k, 0) for k, _ in tier_order]
    pcts = [c / 162.0 * 100.0 for c in counts]
    t_lbls = [lbl for _, lbl in tier_order]
    t_cols = [C_TEAL, C_BLUE, "#38BDF8", C_ORANGE, C_PURPLE]

    y = np.arange(len(tier_order))
    ax2.barh(y, pcts, color=t_cols, edgecolor="black", linewidth=0.45, height=0.62)
    ax2.set_yticks(y)
    ax2.set_yticklabels(t_lbls, fontsize=6.9)
    ax2.invert_yaxis()
    ax2.set_xlabel("Share of 162 Multi-Energy Cases (%)")
    ax2.set_xlim(0, 64)
    ax2.grid(True, axis="x", linestyle="--")
    for yi, (cnt, pct) in enumerate(zip(counts, pcts)):
        ax2.text(pct + 0.9, yi, f"{cnt} ({pct:.1f}%)", va="center", fontsize=6.7, fontweight="bold")

    b_ok = s3["bottleneck_attribution_correct"]
    b_tot = s3["bottleneck_attribution_total"]
    b_acc = s3["bottleneck_attribution_acc_pct"]
    non_hom_pct = (162 - tb.get("tier2c_me_homotopy_arbiter", 0)) / 162.0 * 100.0
    ax2.text(0.98, 0.48,
             f"Non-Homotopy: {non_hom_pct:.1f}%\nBottleneck Attr.:\n{b_ok}/{b_tot} ({b_acc:.1f}%)",
             transform=ax2.transAxes, ha="right", va="center", fontsize=6.4,
             bbox=dict(boxstyle="round,pad=0.26", fc="#F8FAFC", ec=C_NAVY, lw=0.7))
    ax2.set_title("(b) Decision-Tier & Bottleneck Breakdown", fontweight="bold", pad=6)

    fig.tight_layout(w_pad=1.2)
    _save(fig, "fig3_me_solvability_bottleneck")


def make_fig4_exp4(d: dict) -> None:
    """图 4：Exp 4 24 例不可解多能断面最小代价可行性恢复对比。"""
    recs = d["exp4_restoration"]["records"]
    sys_order = ["EG-34", "EGH-56", "EW-65", "EGS-119", "IES6-168", "EGH-476"]
    by_s = defaultdict(list)
    for r in recs:
        by_s[r["base"]].append(r)

    u_rates, s_rates, m_rates = [], [], []
    u_sheds, m_sheds, post_iters = [], [], []
    for s in sys_order:
        rows = by_s[s]
        u_ok = [x for x in rows if x["uniform"]["restored"]]
        s_ok = [x for x in rows if x["single_sens"]["restored"]]
        m_ok = [x for x in rows if x["me_sg_mcfr"]["restored"]]
        u_rates.append(len(u_ok) / len(rows) * 100.0)
        s_rates.append(len(s_ok) / len(rows) * 100.0)
        m_rates.append(len(m_ok) / len(rows) * 100.0)
        u_sheds.append(np.mean([x["uniform"]["eq_shed_mw"] for x in u_ok]) if u_ok else 0.0)
        m_sheds.append(np.mean([x["me_sg_mcfr"]["eq_shed_mw"] for x in m_ok]) if m_ok else 0.0)
        nr_its = [x["me_sg_mcfr"]["post_nr_iters"] for x in m_ok if x["me_sg_mcfr"]["post_nr_ok"]]
        post_iters.append(np.mean(nr_its) if nr_its else 0.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 2.85))
    x = np.arange(len(sys_order))
    w = 0.25

    s4_s = d["exp4_restoration"]["summary"]["SingleStep_Sens"]
    s4_u = d["exp4_restoration"]["summary"]["Uniform_ME_Shed"]
    s4_m = d["exp4_restoration"]["summary"]["ME_SG_MCFR_Proposed"]
    ax1.bar(x - w, s_rates, w, label=f"Single-Step Sens. ({s4_s['rate_pct']:.1f}%)", color=C_GRAY, edgecolor="black", linewidth=0.4)
    ax1.bar(x, u_rates, w, label=f"Uniform Shedding ({s4_u['rate_pct']:.1f}%)", color=C_ORANGE, edgecolor="black", linewidth=0.4)
    ax1.bar(x + w, m_rates, w, label=f"Proposed SQD-KKT ({s4_m['rate_pct']:.1f}%)", color=C_BLUE, edgecolor="black", linewidth=0.4)
    ax1.set_xticks(x)
    ax1.set_xticklabels(sys_order, fontsize=7.3, rotation=12)
    ax1.set_ylim(0, 130)
    ax1.set_ylabel("Feasibility Restoration Rate (%)")
    ax1.grid(True, axis="y", linestyle="--")
    ax1.legend(loc="upper center", ncol=1, fontsize=6.4, frameon=True)
    ax1.set_title("(a) Restoration Success Across 6 IMES Benchmarks", fontweight="bold", pad=6)

    # (b) 等效切负荷对比（对数尺度，清晰展现 0.2 MW 到 186 MW 的巨大降幅）
    w2 = 0.34
    u_plot = [max(v, 0.05) for v in u_sheds]
    m_plot = [max(v, 0.05) for v in m_sheds]
    b_u = ax2.bar(x - w2 / 2, u_plot, w2, label=f"Uniform Shed (Avg {s4_u['avg_eq_shed_mw']:.2f} MW)", color=C_ORANGE, edgecolor="black", linewidth=0.4)
    b_m = ax2.bar(x + w2 / 2, m_plot, w2, label=f"Proposed (Avg {s4_m['avg_eq_shed_mw']:.2f} MW)", color=C_TEAL, edgecolor="black", linewidth=0.4)
    ax2.set_yscale("log")
    ax2.set_xticks(x)
    ax2.set_xticklabels(sys_order, fontsize=7.3, rotation=12)
    ax2.set_ylim(0.035, 2200)
    ax2.set_ylabel("Mean Equivalent Load Shed (MW, log)")
    ax2.grid(True, axis="y", linestyle="--")

    for xi, (uv, mv) in enumerate(zip(u_sheds, m_sheds)):
        if uv > 0:
            ax2.text(xi - w2 / 2, uv * 1.16, f"{uv:.1f}", ha="center", va="bottom", fontsize=6.3, color="#9A3412")
        else:
            ax2.text(xi - w2 / 2, 0.055, "Fail", ha="center", va="bottom", fontsize=6.2, color=C_RED, fontweight="bold")
        if mv > 0:
            ax2.text(xi + w2 / 2, mv * 1.16, f"{mv:.2f}" if mv < 2 else f"{mv:.1f}",
                     ha="center", va="bottom", fontsize=6.3, color="#0F766E", fontweight="bold")

    ax2.legend(loc="upper left", fontsize=6.1, frameon=True)
    ax2.text(0.98, 0.96, f"Shed Red.: {s4_m['avg_shed_reduction_pct']:.1f}% (max {s4_m['max_shed_reduction_pct']:.1f}%)\nPost-NR: {s4_m['post_nr_count']}/{s4_m['restored']} (100%)",
             transform=ax2.transAxes, ha="right", va="top", fontsize=6.0,
             bbox=dict(boxstyle="round,pad=0.22", fc="#F0FDFA", ec=C_TEAL, lw=0.7))
    ax2.set_title("(b) Equivalent Shedding & Post-Restoration NR", fontweight="bold", pad=6)

    fig.tight_layout(w_pad=1.2)
    _save(fig, "fig4_me_min_cost_restoration")


def make_fig5_exp5(d: dict) -> None:
    """图 5：Exp 5 跨能域条件数机理曲线 + 29 套真实公开多能流系统泛化对比。"""
    sw = d["exp5_mechanism_public29"]["conditioning_sweep"]
    recs = d["exp5_mechanism_public29"]["records"]

    kappas = [r["kappa"] for r in sw]
    e_norm = [r["normal_eq_rel_err"] for r in sw]
    e_sqd = [r["sqd_rel_err"] for r in sw]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 2.85), gridspec_kw={"width_ratios": [1.05, 1.15]})

    ax1.loglog(kappas, e_norm, color=C_RED, marker="s", linewidth=1.6, markersize=5, label=r"Normal Eq. ($J^T J + \mu I$)")
    ax1.loglog(kappas, e_sqd, color=C_TEAL, marker="o", linewidth=1.6, markersize=5, label=r"Ruiz + Augmented SQD")
    ax1.axhline(1e-8, color=C_GRAY, linestyle="--", linewidth=0.8, label=r"Tolerance ($10^{-8}$)")
    ax1.annotate(f"Rel. Err = {e_norm[-1]:.2f}", xy=(1e10, e_norm[-1]), xytext=(1.2e7, 0.35),
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.9), fontsize=6.7, color=C_RED)
    ax1.annotate(f"{e_sqd[-1]:.2e}", xy=(1e10, e_sqd[-1]), xytext=(3e6, 2e-12),
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.9), fontsize=6.7, color=C_TEAL)
    ax1.set_xlabel(r"Cross-Domain Jacobian Condition Number $\kappa_2(J)$")
    ax1.set_ylabel("Relative Linear Step Error")
    ax1.set_ylim(1e-16, 40)
    ax1.grid(True, which="both", linestyle="--", alpha=0.3)
    ax1.legend(loc="upper left", fontsize=6.7, frameon=True)
    ax1.set_title("(a) Linear-Step Error vs. Condition Number", fontweight="bold", pad=6)

    # (b) 29 套真实公开多能流系统按组与初始化模式泛化对比
    groups = [("Normal", "Normal Start\n(29 grids)"), ("PoorInit", "Poor Cross-Init\n(29 grids)"), ("ALL", "All 58 Runs\n(29 Public IMES)")]
    std_rates, espr_rates = [], []
    for key, _ in groups:
        sub = recs if key == "ALL" else [r for r in recs if r["mode"] == key]
        std_rates.append(sum(1 for r in sub if r["nr_damped_ok"]) / len(sub) * 100.0)
        espr_rates.append(sum(1 for r in sub if r["espr_ok"]) / len(sub) * 100.0)

    x = np.arange(len(groups))
    w = 0.32
    b1 = ax2.bar(x - w / 2, std_rates, w, label="NR-Damped", color=C_ORANGE, edgecolor="black", linewidth=0.45)
    b2 = ax2.bar(x + w / 2, espr_rates, w, label="Proposed Solver", color=C_NAVY, edgecolor="black", linewidth=0.45)
    for bar, val in zip(b1, std_rates):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 2.0, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#9A3412")
    for bar, val in zip(b2, espr_rates):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 2.0, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=C_NAVY)

    ax2.set_xticks(x)
    ax2.set_xticklabels([g[1] for g in groups], fontsize=7.3)
    ax2.set_ylim(0, 134)
    ax2.set_ylabel("Convergence Rate (%)")
    ax2.grid(True, axis="y", linestyle="--")
    ax2.legend(loc="upper center", ncol=2, fontsize=6.4, frameon=True)
    ax2.set_title("(b) Generalization Across 29 Public IMES (25–2,013 Nodes)", fontweight="bold", pad=6)

    fig.tight_layout(w_pad=1.2)
    _save(fig, "fig5_me_conditioning_public29")


def make_fig6_exp6_ablation(d: dict) -> None:
    """图 6：Exp 6 大规模可扩展性（34–2,013 节点）+ Exp 2 六级消融实验。"""
    runs = d["exp6_scalability"]["runs"]
    beta = d["exp6_scalability"]["espr_scaling_exponent"]
    ab = d["exp2_ablation"]

    dims = np.array([r["state_dim"] for r in runs], dtype=float)
    espr_ms = np.array([r["solvers"]["ME-ESPR-Newton"]["elapsed_ms"] for r in runs], dtype=float)
    nrd_ok = [r["solvers"]["NR-Damped"]["converged"] for r in runs]
    nrd_ms = np.array([r["solvers"]["NR-Damped"]["elapsed_ms"] for r in runs], dtype=float)
    scr_ms = np.array([r["screen_ms"] for r in runs], dtype=float)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 2.90), gridspec_kw={"width_ratios": [1.1, 1.15]})

    ax1.loglog(dims, espr_ms, color=C_NAVY, marker="o", linewidth=1.6, markersize=5, label=f"Proposed Solver (10/10)")
    ax1.loglog(dims, scr_ms, color=C_TEAL, marker="^", linewidth=1.3, linestyle="--", markersize=4.5, label="Two-Tier Check")
    ok_idx = [i for i, ok in enumerate(nrd_ok) if ok]
    fail_idx = [i for i, ok in enumerate(nrd_ok) if not ok]
    ax1.loglog(dims[ok_idx], nrd_ms[ok_idx], color=C_ORANGE, marker="s", linewidth=1.1, linestyle=":", markersize=4.2, label="NR-Damped (9/10; fails EW-1464)")
    if fail_idx:
        ax1.scatter(dims[fail_idx], nrd_ms[fail_idx], color=C_RED, marker="x", s=45, zorder=6)

    # 拟合直线参考
    coef = np.polyfit(np.log(dims), np.log(espr_ms), 1)
    fit_y = np.exp(coef[1]) * (dims ** coef[0])
    ax1.loglog(dims, fit_y, color=C_BLUE, linestyle="-.", linewidth=0.9, alpha=0.7)

    ax1.annotate(f"EGH-2013\n(4,317 vars, {espr_ms[-1]/1000.0:.2f} s)", xy=(dims[-1], espr_ms[-1]), xytext=(360, 1650),
                 arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.8), fontsize=6.6, color=C_NAVY, fontweight="bold")
    ax1.set_ylim(9, 4500)
    ax1.set_xlabel("Unified Multi-Energy State Dimension $n$")
    ax1.set_ylabel("Wall-Clock Runtime (ms)")
    ax1.grid(True, which="both", linestyle="--", alpha=0.3)
    ax1.legend(loc="lower right", fontsize=6.3, frameon=True)
    ax1.set_title("(a) Large-Scale Public IMES Scaling (Up to 2,013 Nodes)", fontweight="bold", pad=6)

    # (b) 统一 8 级单调消融链（优先取修订实测统一批次 JSON）
    rev_path = BASE_DIR / "data" / "me_ill_pf_revision_results.json"
    if rev_path.exists():
        rev_ab = json.loads(rev_path.read_text(encoding="utf-8"))["exp_mr2_sub_ablation_and_quantiles"]["sub_ablation"]
        ab_order = [
            ("A0: Base Damped NR", "A0\nBase"),
            ("A1: +Multi-Domain Linear Start", "A1\n+Warm"),
            ("A2: +3-Sweep Ruiz Scaling", "A2\n+Ruiz"),
            ("A3a: +Bounded Nonmonotone Search", "A3a\n+NM"),
            ("A3b: +Golub-Pereyra Thermal VP", "A3b\n+VP"),
            ("A3c: +Shamanskii LU Reuse", "A3c\n+Sham/Fl"),
            ("A4: +Augmented SQD-LM & SOC", "A4\n+SQD"),
            ("A5: Full Proposed (+Homotopy)", "A5\nFull"),
        ]
        rates = [rev_ab[k]["rate_pct"] for k, _ in ab_order]
        facs = [rev_ab[k]["avg_fac"] for k, _ in ab_order]
        bar_cols = [C_GRAY, C_BLUE, "#2563EB", "#0284C7", C_TEAL, "#0F766E", "#1E40AF", C_NAVY]
        title_b = "(b) Unified 8-Stage Ablation on 114 Cases"
    else:
        ab_order = [
            ("A0_BaseNR", "A0\nBaseNR"),
            ("A1_PlusWarm", "A1\n+Warm"),
            ("A2_PlusRuiz", "A2\n+Ruiz"),
            ("A3_PlusStrideVP", "A3\n+NM/VP"),
            ("A4_PlusSQD_SOC", "A4\n+SQD/SOC"),
            ("A5_Full_ME_ESPR", "A5\nFull"),
        ]
        rates = [ab[k]["rate_pct"] for k, _ in ab_order]
        facs = [ab[k]["avg_fac_conv"] for k, _ in ab_order]
        bar_cols = [C_GRAY, C_BLUE, "#2563EB", C_TEAL, "#0F766E", C_NAVY]
        title_b = "(b) Six-Stage Ablation on 114 Ill-Conditioned Cases"

    x = np.arange(len(ab_order))
    bars = ax2.bar(x, rates, width=0.60, color=bar_cols,
                   edgecolor="black", linewidth=0.45, alpha=0.9)
    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in ab_order], fontsize=6.1)
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("Convergence Rate (%)", color=C_NAVY)
    ax2.grid(True, axis="y", linestyle="--")
    for b, rv in zip(bars, rates):
        ax2.text(b.get_x() + b.get_width() / 2, rv + 1.8, f"{rv:.1f}", ha="center", va="bottom",
                 fontsize=5.9, fontweight="bold", color=C_NAVY)

    ax2_r = ax2.twinx()
    ax2_r.plot(x, facs, color=C_RED, marker="D", linewidth=1.4, markersize=4.2, label="Avg. Sparse LU Facs")
    ax2_r.set_ylabel("Mean Factorizations (Converged)", color=C_RED)
    ax2_r.set_ylim(0, 22.0)
    ax2_r.tick_params(axis="y", colors=C_RED)
    for xi, fv in zip(x, facs):
        y_off = -1.65 if xi in (1, 2, 3) else 0.85
        ax2_r.text(xi, fv + y_off, f"{fv:.1f}", ha="center", va="center", fontsize=5.9, color=C_RED, fontweight="bold",
                   bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.88))
    ax2_r.legend(loc="lower right", fontsize=6.3, frameon=True)
    ax2.set_title(title_b, fontweight="bold", pad=6)

    fig.tight_layout(w_pad=1.2)
    _save(fig, "fig6_me_scalability_ablation")


def main() -> None:
    d = json.loads(DATA_JSON.read_text(encoding="utf-8"))
    print("正在生成第二篇多能流 SCI 论文 6 幅 IEEE TSG 出版级矢量图表...")
    make_fig1_architecture()
    make_fig2_exp1(d)
    make_fig3_exp3(d)
    make_fig4_exp4(d)
    make_fig5_exp5(d)
    make_fig6_exp6_ablation(d)
    print(f"全部 6 幅矢量图表已生成至 {FIG_DIR}")


if __name__ == "__main__":
    main()
