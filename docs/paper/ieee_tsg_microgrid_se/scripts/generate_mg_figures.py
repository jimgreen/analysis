#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 IEEE TSG 第3篇论文全部 5 张出版级矢量图表。
100% 源自严格方差倒数比例权重与零均值噪声实测 JSON: data/mg_revision_data.json。
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

BASE_DIR = Path(r"d:\codex\analysis\docs\paper\ieee_tsg_microgrid_se")
DATA_PATH = BASE_DIR / "data" / "mg_revision_data.json"
FIG_DIR = BASE_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.4,
    "axes.titlesize": 8.8,
    "axes.labelsize": 8.2,
    "xtick.labelsize": 7.3,
    "ytick.labelsize": 7.3,
    "legend.fontsize": 6.8,
    "axes.linewidth": 0.75,
    "grid.linewidth": 0.45,
    "grid.alpha": 0.35,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_NAVY = "#1B4F72"
C_BLUE = "#2E86C1"
C_TEAL = "#138D75"
C_ORANGE = "#D35400"
C_RED = "#B03A2E"
C_PURPLE = "#6C3483"
C_GRAY = "#566573"


def save_fig(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"  [OK] {stem}.pdf/.png")


def make_fig1_architecture() -> None:
    """Fig. 1: 三模块稀疏状态估计架构图（全 LaTeX 数学排版、平实工程表述、无交叉箭头）。"""
    fig, ax = plt.subplots(figsize=(7.16, 3.18))
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")

    inputs = [
        ("AC/DC Breakers\n& Short Busbars", "#EBF5FB", C_BLUE),
        ("Switchgear $P, Q, I$\nMeasurements", "#E8F8F5", C_TEAL),
        ("Unsigned AC CT\n($|I|\\geq 0$, Light/Zero)", "#FEF5E7", C_ORANGE),
        ("Optional VSCs\n& Sparse Bus $V,P,Q$", "#F5EEF8", C_PURPLE),
    ]
    ax.text(0.105, 0.978, "Microgrid Inputs", ha="center", va="top", fontsize=7.6, fontweight="bold", color="#1C2833")
    for idx, (lbl, fc, ec) in enumerate(inputs):
        yy = 0.742 - idx * 0.214
        b = FancyBboxPatch((0.010, yy), 0.190, 0.162, boxstyle="round,pad=0.006,rounding_size=0.014",
                           facecolor=fc, edgecolor=ec, lw=0.95)
        ax.add_patch(b)
        ax.text(0.105, yy + 0.081, lbl, ha="center", va="center", fontsize=6.4, fontweight="bold", color="#1C2833")
        ax.annotate("", xy=(0.224, yy + 0.081), xytext=(0.203, yy + 0.081),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.14,head_length=0.22", lw=0.85, color=ec))

    modules = [
        (0.228, 0.665, 0.520, 0.262, "Stage 1 (Sec. II): Switch & Short-Impedance Formulation",
         r"$\bullet$ Union-find short-$Z$ screen ($|r|,|x|<5\times 10^{-4}$, $\leq 1$ voltage source)" "\n"
         r"$\bullet$ Explicit AC $(I_{\mathrm{re}}, I_{\mathrm{im}})$ & DC $I_{\mathrm{sw}}$ states with $O(1)$ tie equations" "\n"
         r"$\bullet$ Spanning-forest weak chord terms remove switch-loop nullspaces",
         "#EBF5FB", C_NAVY),
        (0.228, 0.358, 0.520, 0.262, "Stage 2 (Sec. III): Non-Negative RMS Current Solver",
         r"$\bullet$ Reject invalid $z_I<0$, keep $z_I=0$, smooth $\tilde{I}=\sqrt{|I|^2+\epsilon_I^2}$" "\n"
         r"$\bullet$ Two-phase rank-1 PSD tangential columns $\mathbf{V}_{\mathrm{curv}}$ (zero extra fill-in)" "\n"
         r"$\bullet$ Sparse SPD system $(\mathbf{H}^\top\mathbf{W}\mathbf{H}+\mathbf{V}_{\mathrm{curv}}\mathbf{V}_{\mathrm{curv}}^\top+\mu\mathbf{D})\Delta\mathbf{x}=\mathbf{H}^\top\mathbf{W}\mathbf{r}$",
         "#FEF5E7", C_ORANGE),
        (0.228, 0.050, 0.520, 0.262, "Stage 3 (Sec. IV): Homotopy Escape & Two-Stage SPD-ALM",
         r"$\bullet$ Relative $Q$ sign-reversal test catches even-symmetric local roots" "\n"
         r"$\bullet$ Two-step current homotopy ($10^{-4}w_I \rightarrow w_I$) accepted if $J$ drops $>50\%$" "\n"
         r"$\bullet$ One-channel-per-device BDR + two-stage SPD-ALM ($<5\times 10^{-6}$ p.u.)",
         "#E8F8F5", C_TEAL),
    ]
    for x, y, w, h, title, body, fc, ec in modules:
        box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.015",
                             facecolor=fc, edgecolor=ec, lw=1.05)
        ax.add_patch(box)
        ax.text(x + 0.012, y + h - 0.024, title, ha="left", va="top", fontsize=6.85, fontweight="bold", color=ec)
        ax.text(x + 0.012, y + h - 0.086, body, ha="left", va="top", fontsize=5.95, color="#1C2833", linespacing=1.38)

    for y_top, y_bot in ((0.661, 0.624), (0.354, 0.316)):
        ax.annotate("", xy=(0.488, y_bot), xytext=(0.488, y_top),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.16,head_length=0.22", lw=1.05, color=C_GRAY))

    # 右侧汇流总线（垂直汇流线 + 单一水平输出箭头，无交叉）
    bus_x = 0.768
    for yy in (0.796, 0.489, 0.181):
        ax.plot([0.754, bus_x], [yy, yy], color=C_NAVY, lw=0.95)
    ax.plot([bus_x, bus_x], [0.181, 0.796], color=C_NAVY, lw=0.95)
    ax.annotate("", xy=(0.790, 0.489), xytext=(bus_x, 0.489),
                arrowprops=dict(arrowstyle="-|>,head_width=0.15,head_length=0.22", lw=1.05, color=C_NAVY))

    out_box = FancyBboxPatch((0.792, 0.150), 0.198, 0.680, boxstyle="round,pad=0.008,rounding_size=0.015",
                             facecolor="#F8F9F9", edgecolor=C_NAVY, lw=1.05)
    ax.add_patch(out_box)
    ax.text(0.891, 0.805, "Estimated States", ha="center", va="top", fontsize=7.3, fontweight="bold", color=C_NAVY)
    out_items = [
        ("AC/DC Bus $V, \\theta$\n& VSC Port $P, Q$", C_TEAL, 0.648),
        ("Explicit Breaker\nCurrents $I_{\\mathrm{sw}}$", C_BLUE, 0.492),
        ("SPD Conditioning\n4\u20137 Orders Lower $\\kappa(\\mathbf{G})$", C_ORANGE, 0.336),
        ("Topology & Bad\nData Diagnostics", C_PURPLE, 0.180),
    ]
    for txt, col, yy in out_items:
        ib = FancyBboxPatch((0.804, yy), 0.174, 0.118, boxstyle="round,pad=0.004,rounding_size=0.010",
                            facecolor="white", edgecolor=col, lw=0.85)
        ax.add_patch(ib)
        ax.text(0.891, yy + 0.059, txt, ha="center", va="center", fontsize=6.05, fontweight="bold", color=col)

    save_fig(fig, "fig1_mg_architecture")


def make_fig2_existing_handling(data: dict) -> None:
    """Fig. 2: 与已有处理策略对比（IEEE69-S1 & IEEE33-S2 + 26-312 条件数）。"""
    i33_s2 = data["exp3_ieee33_69"]["benchmarks"]["IEEE33_ACDC_S2_cone"]
    i69_s1 = data["exp3_ieee33_69"]["benchmarks"]["IEEE69_ACDC_S1_std"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.60), gridspec_kw={"width_ratios": [1.22, 1.0]})

    metrics_labels = ["AC $V$ RMSE\n(IEEE69-S1)", "DC $V$ RMSE\n(IEEE69-S1)", "Branch $I$ RMSE\n(IEEE33-S2)", "Switch $I$ RMSE\n(IEEE33-S2)"]
    m_keys = ["Proposed", "ArtSmallX_1e-5", "DropZIBMeas", "DropACCurr"]
    m_disp = ["Proposed", "ArtSmallX ($10^{-5}$)", "Drop ZIB Meas.", "Drop AC Curr."]
    colors = [C_NAVY, C_RED, C_ORANGE, C_PURPLE]

    raw_vals = {
        m: [
            i69_s1[m]["v_ac_rmse"] / i69_s1["Proposed"]["v_ac_rmse"],
            i69_s1[m]["v_dc_rmse"] / i69_s1["Proposed"]["v_dc_rmse"],
            i33_s2[m]["i_br_rmse"] / i33_s2["Proposed"]["i_br_rmse"],
            i33_s2[m]["i_sw_rmse"] / i33_s2["Proposed"]["i_sw_rmse"],
        ]
        for m in m_keys
    }

    x = np.arange(len(metrics_labels))
    w = 0.19
    ymax = max(max(v) for v in raw_vals.values())
    for idx, (mk, md, col) in enumerate(zip(m_keys, m_disp, colors)):
        vals = raw_vals[mk]
        bars = ax1.bar(x + (idx - 1.5) * w, vals, width=w, color=col, label=md, edgecolor="white", lw=0.4)
        for b, v in zip(bars, vals):
            if v >= 1.45:
                ax1.text(b.get_x() + b.get_width() / 2, v + 0.06, f"{v:.2f}x", ha="center", va="bottom", fontsize=5.9, fontweight="bold", color=col)
    ax1.axhline(1.0, color=C_GRAY, ls="--", lw=0.7)
    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics_labels, fontsize=6.8)
    ax1.set_ylabel("Normalized RMSE Ratio (Proposed = 1.0)")
    ax1.set_ylim(0, max(3.6, ymax * 1.32))
    ax1.set_title("(a) Accuracy Comparison Against Existing Treatments")
    ax1.grid(axis="y", ls=":")
    ax1.legend(loc="upper left", frameon=True, ncol=2, framealpha=0.95, fontsize=6.1)

    exp1 = data["exp1_scalability"]
    names = [r["name"] for r in exp1]
    c_prop = [r["proposed"]["cond_g"] for r in exp1]
    c_art = [r["art_small_x"]["cond_g"] for r in exp1]
    xs = np.arange(len(names))
    ax2.semilogy(xs, c_art, "s--", color=C_RED, lw=1.4, ms=5.0, label="ArtSmallX ($x=10^{-5}$ p.u.)")
    ax2.semilogy(xs, c_prop, "o-", color=C_NAVY, lw=1.5, ms=5.2, label="Proposed (Explicit ZIB)")
    ax2.axhline(1e16, color=C_GRAY, ls=":", lw=0.85)
    ax2.text(2.0, 2.2e15, "IEEE-754 float64 limit ($10^{16}$)", fontsize=6.1, color=C_GRAY, ha="center")
    ax2.annotate("~5 orders\nlower", xy=(1.0, c_prop[1] * 1.4), xytext=(1.0, 2.2e11),
                 arrowprops=dict(arrowstyle="<->", color=C_TEAL, lw=1.0),
                 fontsize=6.5, fontweight="bold", color=C_TEAL, ha="center")
    ax2.annotate("", xy=(1.0, c_art[1] * 0.65), xytext=(1.0, 1.3e12),
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.0))
    ax2.set_xticks(xs)
    ax2.set_xticklabels(names, fontsize=7.1)
    ax2.set_ylabel(r"Gain Matrix Condition No. $\kappa(\mathbf{G})$")
    ax2.set_ylim(1e7, 3e16)
    ax2.set_title("(b) Numerical Conditioning Across Microgrid Scales")
    ax2.grid(True, which="both", ls=":")
    ax2.legend(loc="center right", bbox_to_anchor=(0.98, 0.50), frameon=True, framealpha=0.95)

    fig.tight_layout(w_pad=1.2)
    save_fig(fig, "fig2_mg_existing_handling")


def make_fig3_cone_and_solvers(data: dict) -> None:
    """Fig. 3: IEEE 69-S2 4 代表性全量测方法对比 + 同 CHOLMOD 引擎单因素消融 (w/o V_curv)。"""
    i69_s2 = data["exp3_ieee33_69"]["benchmarks"]["IEEE69_ACDC_S2_cone"]
    mc = data["exp2_mc_benchmark"]
    i33_s2 = data["exp3_ieee33_69"]["benchmarks"]["IEEE33_ACDC_S2_cone"]
    exp1 = data["exp1_scalability"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.58), gridspec_kw={"width_ratios": [1.05, 1.10]})

    solvers = ["Proposed", "Proposed_wo_Curv", "ArtSmallX_1e-5", "GN_LS_WLS"]
    s_labels = ["Proposed\n(Full)", "w/o $V_{\\mathrm{curv}}$\n(Same Eng.)", "ArtSmallX\n($10^{-5}$)", "GN-LS"]
    s_colors = [C_NAVY, C_BLUE, C_ORANGE, C_RED]
    convs = [i69_s2[s]["conv_pct"] for s in solvers]
    times = [i69_s2[s]["med_ms"] for s in solvers]

    x = np.arange(len(solvers))
    bars = ax1.bar(x, convs, width=0.48, color=s_colors, alpha=0.88, edgecolor="white", lw=0.4)
    for b, c in zip(bars, convs):
        ax1.text(b.get_x() + b.get_width() / 2, max(c + 2.5, 4.0), f"{c:.0f}%", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color="#1C2833")
    ax1.set_xticks(x)
    ax1.set_xticklabels(s_labels, fontsize=6.6)
    ax1.set_ylabel("Convergence Rate (%)")
    ax1.set_ylim(0, 122)
    ax1.grid(axis="y", ls=":")
    ax1.set_title("(a) IEEE69-S2 Light-Load (30 Trials, Same CHOLMOD)")

    ax1_r = ax1.twinx()
    ax1_r.plot(x, times, "D-", color="#1C2833", lw=1.40, ms=4.5, label="Median Solve Time (ms)")
    tmax = max(times)
    offsets = [(0, -22, "top"), (0, 14, "bottom"), (0, -22, "top"), (0, 14, "bottom")]
    for idx_t, (xi, ti, (dx, dy, va)) in enumerate(zip(x, times, offsets)):
        bbox_kw = dict(facecolor="white", edgecolor="none", pad=1.0, alpha=0.88) if idx_t in (0, 2) else None
        ax1_r.text(xi + dx, ti + dy, f"{ti:.0f} ms", ha="center", va=va, fontsize=6.2, fontweight="bold", color="#1C2833", bbox=bbox_kw)
    ax1_r.set_ylabel("Median Solve Time (ms)", color="#1C2833")
    ax1_r.set_ylim(0, max(410, tmax * 1.36))
    ax1_r.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=6.2)

    ab_labels = ["MG26\nS2", "MG52\nS2", "MG104\nLight", "MG312\nLight", "IEEE33\nS2", "IEEE69\nS2"]
    t_full = [
        mc["MG26_S2_cone"]["Proposed"]["med_ms"],
        mc["MG52_S2_cone"]["Proposed"]["med_ms"],
        exp1[2]["proposed"]["med_ms"],
        exp1[4]["proposed"]["med_ms"],
        i33_s2["Proposed"]["med_ms"],
        i69_s2["Proposed"]["med_ms"],
    ]
    t_woc = [
        mc["MG26_S2_cone"]["Proposed_wo_Curv"]["med_ms"],
        mc["MG52_S2_cone"]["Proposed_wo_Curv"]["med_ms"],
        exp1[2]["wo_curv"]["med_ms"],
        exp1[4]["wo_curv"]["med_ms"],
        i33_s2["Proposed_wo_Curv"]["med_ms"],
        i69_s2["Proposed_wo_Curv"]["med_ms"],
    ]
    xa = np.arange(len(ab_labels))
    wa = 0.34
    ax2.bar(xa - wa / 2, t_full, width=wa, color=C_NAVY, label="Proposed (with $\\mathbf{V}_{\\mathrm{curv}}$)", edgecolor="white", lw=0.4)
    b_woc = ax2.bar(xa + wa / 2, t_woc, width=wa, color=C_ORANGE, label="w/o $\\mathbf{V}_{\\mathrm{curv}}$ (Same CHOLMOD)", edgecolor="white", lw=0.4)
    for b, tf, tw in zip(b_woc, t_full, t_woc):
        ratio = tw / tf
        ax2.text(b.get_x() + b.get_width() / 2, tw + 12.0, f"{ratio:.2f}x", ha="center", va="bottom", fontsize=5.9, fontweight="bold", color=C_ORANGE)
    ax2.set_xticks(xa)
    ax2.set_xticklabels(ab_labels, fontsize=6.6)
    ax2.set_ylabel("Median Solve Time (ms)")
    ax2.set_ylim(0, max(t_woc) * 1.32)
    ax2.set_title("(b) Single-Factor Ablation of $\\mathbf{V}_{\\mathrm{curv}}$ (Same Engine)")
    ax2.grid(axis="y", ls=":")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=6.1)

    fig.tight_layout(w_pad=1.2)
    save_fig(fig, "fig3_mg_cone_and_solvers")


def make_fig4_24h_profile(data: dict) -> None:
    """Fig. 4: MG-52 24 小时昼夜光储曲线（彻底消除曲线穿透文字标注）。"""
    prof = data["exp4_24h_profile"]
    hrs = [r["hour"] for r in prof]
    it_p = [r["proposed"]["iters"] for r in prof]
    it_woc = [r["wo_curv"]["iters"] for r in prof]
    it_gn = [r["gn_ls"]["iters"] for r in prof]

    ibr_p = [r["proposed"]["i_br_rmse"] * 1e3 for r in prof]
    ibr_nc = [r["drop_ac_curr"]["i_br_rmse"] * 1e3 for r in prof]

    c_p = sum(1 for r in prof if r["proposed"]["conv"])
    c_woc = sum(1 for r in prof if r["wo_curv"]["conv"])
    c_gn = sum(1 for r in prof if r["gn_ls"]["conv"])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.16, 3.60), sharex=True, gridspec_kw={"height_ratios": [1.08, 1.0]})

    for ax in (ax1, ax2):
        ax.axvspan(-0.5, 5.5, color="#FDEBD0", alpha=0.50, zorder=0)
        ax.axvspan(21.5, 23.5, color="#FDEBD0", alpha=0.50, zorder=0)

    ax1.plot(hrs, it_gn, "x--", color=C_RED, lw=1.25, ms=4.5, label=f"GN-LS ({c_gn}/24 conv.)")
    ax1.plot(hrs, it_woc, "s:", color=C_ORANGE, lw=1.30, ms=4.0, label=f"w/o $V_{{\\mathrm{{curv}}}}$ ({c_woc}/24 conv.)")
    ax1.plot(hrs, it_p, "o-", color=C_NAVY, lw=1.65, ms=4.4, label=f"Proposed ({c_p}/24 conv.)")
    # 标注置于顶部空白带（y=92），完全避免任何曲线穿越
    ax1.text(2.5, 92.5, "Night Standby ($I\\approx 0$)", ha="center", va="center", fontsize=6.4,
             color="#935116", fontweight="bold", bbox=dict(facecolor="#FEF5E7", edgecolor="none", pad=1.6, alpha=0.90))
    ax1.text(12.5, 92.5, "Midday PV Reverse Flow", ha="center", va="center", fontsize=6.4,
             color=C_GRAY, fontweight="bold", bbox=dict(facecolor="white", edgecolor="none", pad=1.6, alpha=0.88))
    ax1.set_ylabel("Iterations (cap = 80)")
    ax1.set_ylim(0, 118)
    ax1.set_yticks([0, 20, 40, 60, 80])
    ax1.set_title("(a) MG-52 24-Hour Flat-Start Convergence & Iteration Profile")
    ax1.grid(True, ls=":")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.50, 0.99), ncol=3, frameon=True, framealpha=0.95, fontsize=6.2, columnspacing=1.2)

    avg_nc = float(np.mean(ibr_nc))
    avg_p = float(np.mean(ibr_p))
    ax2.plot(hrs, ibr_nc, "^--", color=C_PURPLE, lw=1.35, ms=4.2, label=f"Drop AC Curr. (Avg. {avg_nc:.2f}e-3 p.u.)")
    ax2.plot(hrs, ibr_p, "o-", color=C_NAVY, lw=1.65, ms=4.4, label=f"Proposed (Avg. {avg_p:.2f}e-3 p.u.)")
    ax2.fill_between(hrs, ibr_p, ibr_nc, color=C_PURPLE, alpha=0.10)
    ax2.set_xlabel("Hour of Day (h)")
    ax2.set_ylabel(r"Branch Current RMSE ($\times 10^{-3}$ p.u.)")
    ax2.set_xticks(range(0, 24, 2))
    ax2.set_xlim(-0.5, 23.5)
    ax2.set_ylim(0, max(ibr_nc) * 1.32)
    ax2.set_title("(b) Branch Current Estimation Accuracy Over 24-Hour Cycle")
    ax2.grid(True, ls=":")
    ax2.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.95)

    fig.tight_layout(h_pad=0.65)
    save_fig(fig, "fig4_mg_24h_profile")


def make_fig5_ablation_and_scalability(data: dict) -> None:
    """Fig. 5: 镜像伪根跨容量对比 + 26-312 集群耗时缩放（彻底消除图例遮挡柱顶与数据点）。"""
    mirs = data["exp5_special"]["mirror_homotopy_comparison"]
    exp1 = data["exp1_scalability"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.70), gridspec_kw={"width_ratios": [1.05, 1.15]})

    tags = ["0.20 pu\n(Small)", "0.35 pu\n(Med.)", "0.50 pu\n(Heavy)", "0.85 pu\n(Grid)"]
    rmse_no = [c["rmse_no_hom"] for c in mirs]
    rmse_old = [c["rmse_new_hom"] if c["old_abs_rule_triggered"] else c["rmse_no_hom"] for c in mirs]
    rmse_new = [c["rmse_new_hom"] for c in mirs]

    x = np.arange(len(tags))
    w = 0.25
    ax1.bar(x - w, rmse_no, width=w, color=C_RED, label="No Homotopy", edgecolor="white", lw=0.4)
    ax1.bar(x, rmse_old, width=w, color=C_ORANGE, label="Legacy Abs. ($z_Q\\hat{z}_Q<-0.5$)", edgecolor="white", lw=0.4)
    ax1.bar(x + w, rmse_new, width=w, color=C_NAVY, label="Proposed Relative Rule", edgecolor="white", lw=0.4)
    ax1.set_yscale("log")
    # 增大 y 轴上限，把图例完全置于柱顶上方的空白带
    ax1.set_ylim(1e-8, 35.0)
    ax1.set_yticks([1e-8, 1e-6, 1e-4, 1e-2, 1e0])
    ax1.set_xticks(x)
    ax1.set_xticklabels(tags, fontsize=6.9)
    ax1.set_ylabel("Bus Voltage RMSE (p.u., log)")
    ax1.set_title("(a) Mirror-Root Escape Across Per-Unit $Q$ Scales")
    ax1.grid(axis="y", which="both", ls=":")
    ax1.legend(loc="upper center", frameon=True, framealpha=0.95, fontsize=5.8, ncol=1)
    ax1.annotate("Missed by\nlegacy rule", xy=(2.0, 0.055), xytext=(2.75, 0.16),
                 arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=0.95),
                 fontsize=6.0, fontweight="bold", color=C_ORANGE, ha="center")

    buses = [r["n_total_bus"] for r in exp1]
    t_prop = [r["proposed"]["med_ms"] for r in exp1]
    t_woc = [r["wo_curv"]["med_ms"] for r in exp1]
    t_art = [r["art_small_x"]["med_ms"] for r in exp1]
    t_gn = [r["gn_ls"]["med_ms"] for r in exp1]

    ratio_312 = t_woc[-1] / t_prop[-1]
    ratio_art = t_art[-1] / t_prop[-1]

    ax2.plot(buses, t_art, "d--", color=C_ORANGE, lw=1.35, ms=4.5, label="ArtSmallX (ill-cond.)")
    ax2.plot(buses, t_woc, "s:", color=C_PURPLE, lw=1.40, ms=4.4, label="w/o $\\mathbf{V}_{\\mathrm{curv}}$ (Same CHOLMOD)")
    ax2.plot(buses, t_gn, "x--", color=C_RED, lw=1.25, ms=4.7, label="GN-LS (0% at 312-bus)")
    ax2.plot(buses, t_prop, "o-", color=C_NAVY, lw=1.80, ms=5.0, label="Proposed Full (10-trial med.)")
    ax2.annotate(f"{t_prop[-1]:.1f} ms\n({ratio_312:.2f}x vs. w/o $\\mathbf{{V}}_{{\\mathrm{{curv}}}}$\n{ratio_art:.2f}x vs. ArtSmallX)",
                 xy=(312, t_prop[-1]), xytext=(236, 92),
                 arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.95),
                 fontsize=5.8, fontweight="bold", color=C_NAVY, ha="center",
                 bbox=dict(facecolor="white", edgecolor="none", pad=1.4, alpha=0.92))
    ax2.set_xlabel("Total AC/DC Microgrid Buses ($N_{\\mathrm{bus}}$)")
    ax2.set_ylabel("Median Solve Time (ms)")
    ax2.set_xticks(buses)
    ax2.set_ylim(0, max(max(t_art), max(t_woc)) * 1.38)
    ax2.set_title("(b) Scalability on 26\u2013312 Bus Clusters (10 Trials)")
    ax2.grid(True, ls=":")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=5.6, ncol=1)

    fig.tight_layout(w_pad=1.2)
    save_fig(fig, "fig5_mg_ablation_and_scalability")


def main() -> None:
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    print("Regenerating 5 polished IEEE TSG figures from strict unbiased mg_revision_data.json...")
    make_fig1_architecture()
    make_fig2_existing_handling(data)
    make_fig3_cone_and_solvers(data)
    make_fig4_24h_profile(data)
    make_fig5_ablation_and_scalability(data)
    print("All 5 figures updated.")


if __name__ == "__main__":
    main()
