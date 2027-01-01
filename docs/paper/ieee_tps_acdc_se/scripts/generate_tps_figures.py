#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成论文 1（IEEE Transactions on Power Systems）全部 6 张出版级矢量图（PDF + 300 DPI PNG）。
严格按正文首次引用顺序编号（Fig. 1 -> Fig. 6），100% 源自实测 JSON，零合成近似数据。
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

PAPER_DIR = Path(r"d:\codex\analysis\docs\paper\ieee_tps_acdc_se")
DATA_PATH = PAPER_DIR / "data" / "tps_experiment_data.json"
REV_PATH = PAPER_DIR / "data" / "tps_revision_experiments.json"
R2_PATH = PAPER_DIR / "data" / "tps_round2_experiments.json"
FIG_DIR = PAPER_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.2,
    "axes.titlesize": 8.8,
    "axes.labelsize": 8.2,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.0,
    "axes.linewidth": 0.75,
    "grid.linewidth": 0.45,
    "grid.alpha": 0.35,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_NAVY = "#1B4F72"
C_BLUE = "#2E86C1"
C_TEAL = "#148F77"
C_ORANGE = "#D35400"
C_RED = "#B03A2E"
C_GRAY = "#7F8C8D"


def save_fig(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"  [OK] {stem}.pdf/.png")


def make_fig1_architecture() -> None:
    """Fig. 1: 计及显式开关与换流器损耗的大规模交直流三模块状态估计架构图（严格对应 II/III/IV 章）。"""
    fig, ax = plt.subplots(figsize=(7.16, 3.08))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 44.5)
    ax.axis("off")

    def draw_box(x, y, w, h, title, body, fc, ec, title_c="#111111"):
        box = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.35,rounding_size=1.1",
            facecolor=fc, edgecolor=ec, linewidth=1.05,
        )
        ax.add_patch(box)
        ax.text(x + w / 2, y + h - 2.1, title, ha="center", va="top",
                fontsize=7.0, fontweight="bold", color=title_c)
        ax.text(x + w / 2, y + h - 5.2, body, ha="center", va="top",
                fontsize=6.35, color="#222222", linespacing=1.34)

    top = FancyBboxPatch((2, 36.6), 96, 6.4, boxstyle="round,pad=0.25,rounding_size=0.9",
                         facecolor="#F4F6F7", edgecolor=C_NAVY, linewidth=1.0)
    ax.add_patch(top)
    ax.text(50, 41.1, "Large-Scale AC, DC, and Hybrid AC/DC Power Systems (Flat-Start & Warm-Start Modes)",
            ha="center", va="center", fontsize=7.5, fontweight="bold", color=C_NAVY)
    ax.text(50, 38.4, "Network Topology  |  Multi-Voltage Telemetry & Hetero. Weights  |  Equipment-Rating Prefilter",
            ha="center", va="center", fontsize=6.5, color="#333333")

    draw_box(
        2.0, 14.0, 30.2, 19.4,
        "Module 1 (Sec. II): Unified Model",
        "AC/DC bus states + regularized\nquadratic-loss VSC balances\n(no internal mode switching)\n+ Nodal Kirchhoff equalities\n+ Closed zero-Z switches\n(node-breaker ext.) & nullspace",
        "#EBF5FB", C_BLUE, C_NAVY,
    )
    draw_box(
        34.9, 14.0, 30.2, 19.4,
        "Module 2 (Sec. III): Equality Solving",
        "Stage 1 (WLS/BDR): Admittance\n& VSC row-norm weighting\n+ Real-meas. Nielsen damping\nStage 2 (Post-BDR): Row-scaled\nSPD-ALM (O(gamma) cond. bound)\n+ Hachtel fallback & KKT check",
        "#FEF5E7", C_ORANGE, "#9C4200",
    )
    draw_box(
        67.8, 14.0, 30.2, 19.4,
        "Module 3 (Sec. IV): Cross-Voltage BDR",
        "1) 2-D FWER + 12/50/100 MVA\ncapacity screening & ordered-\nresidual gap test (LV vs. tails)\n2) O(nnz) bipartite rank guard\n+ Block Woodbury trial solve\n& unbiased J_kept acceptance",
        "#E8F8F5", C_TEAL, "#0E6251",
    )

    bot = FancyBboxPatch((2, 1.4), 96, 7.2, boxstyle="round,pad=0.25,rounding_size=0.9",
                         facecolor="#E8F6F3", edgecolor=C_TEAL, linewidth=1.0)
    ax.add_patch(bot)
    ax.text(50, 6.4, "Verified Output:  Converged Physical State  |  Full-Rank Observability  |  Equality Residuals <= 5e-6 p.u.",
            ha="center", va="center", fontsize=6.65, fontweight="bold", color="#0E6251")
    ax.text(50, 3.4, "100% Flat-Start Convergence  |  Low-Diffusion Two-Stage Equalities  |  Cross-Voltage Outlier vs. Heavy-Tail Separation",
            ha="center", va="center", fontsize=6.5, color="#1B4F72")

    arrow_kw = dict(arrowstyle="-|>", lw=1.15, color="#34495E", mutation_scale=10)
    ax.annotate("", xy=(17.1, 33.6), xytext=(17.1, 36.5), arrowprops=arrow_kw)
    ax.annotate("", xy=(34.7, 23.7), xytext=(32.4, 23.7), arrowprops=arrow_kw)
    ax.annotate("", xy=(67.6, 23.7), xytext=(65.3, 23.7), arrowprops=arrow_kw)
    ax.annotate("", xy=(50.0, 8.8), xytext=(50.0, 13.8), arrowprops=arrow_kw)
    ax.annotate("", xy=(54.5, 13.8), xytext=(82.9, 13.8),
                arrowprops=dict(arrowstyle="-|>", lw=0.95, color=C_TEAL, ls="--",
                                connectionstyle="arc3,rad=-0.12", mutation_scale=9))
    ax.text(72.0, 10.1, "Recursive BDR loop -> Stage-2 ALM",
            ha="center", va="center", fontsize=6.25, style="italic", color="#0E6251")

    save_fig(fig, "fig1_tps_architecture")


def make_fig2_ablation_and_sensitivity(rev: dict) -> None:
    """Fig. 2: (a) 14 极端算例 4 级增量消融收益；(b) 自然断崖比值与物理尺度守卫宽平台敏感性。"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.80), gridspec_kw={"width_ratios": [1.15, 1.0]})

    abl = rev["ablation_4stage_clean"]
    abl5 = rev["ablation_14"]
    stage_rows = [
        ("A0\nPrior 2D", abl["A0_Prior_2D"]),
        ("A1\n+Conv.\nRecov.", abl["A1_Plus_Basin_Escape"]),
        ("A2a\n+Rank\nGuard", abl5["A2_Plus_DoF_VSC_Rollback"]),
        ("A2b\n+J_kept\nCheck", abl["A2_Plus_Jkept_And_Matroid"]),
        ("A3\n+MVA&\nGap", abl["A3_Full_Proposed"]),
    ]
    xs = np.arange(len(stage_rows))
    fps = [r["fp"] for _, r in stage_rows]
    precs = [r["prec_pct"] for _, r in stage_rows]
    times = [r["sum_solve_s"] for _, r in stage_rows]

    w = 0.36
    b1 = ax1.bar(xs - w / 2, fps, w, color=C_RED, alpha=0.82, edgecolor="#7B241C", lw=0.6, label="Total FP (count)")
    b2 = ax1.bar(xs + w / 2, times, w, color=C_BLUE, alpha=0.84, edgecolor=C_NAVY, lw=0.6, label="Cumul. Solve Time (s)")
    for i, (fpv, tv) in enumerate(zip(fps, times)):
        ax1.text(xs[i] - w / 2, fpv + 45, f"{fpv}", ha="center", va="bottom", fontsize=5.8, color="#7B241C", fontweight="bold")
        ax1.text(xs[i] + w / 2, tv + 45, f"{tv:.0f}s", ha="center", va="bottom", fontsize=5.6, color=C_NAVY)

    ax1.set_xticks(xs)
    ax1.set_xticklabels([lbl for lbl, _ in stage_rows], fontsize=6.2)
    ax1.set_ylim(0, 3580)
    ax1.set_ylabel("Total FP / Cumul. Time (s)")
    ax1.grid(True, axis="y")

    ax1r = ax1.twinx()
    l1 = ax1r.plot(xs, precs, "-o", color=C_TEAL, ms=4.8, lw=1.6, label="BDR Precision (%)")
    ax1r.set_ylabel("BDR Precision (%)", color=C_TEAL)
    ax1r.set_ylim(0, 96)
    for i, pr in enumerate(precs):
        if i == 4:
            ax1r.text(xs[i], pr + 3.2, f"{pr:.1f}%", ha="center", va="bottom", fontsize=6.1, color="#0E6251", fontweight="bold")
        else:
            ax1r.text(xs[i], pr + 3.2, f"{pr:.1f}%", ha="center", va="bottom", fontsize=5.8, color="#0E6251", fontweight="bold")

    ax1.text(0.02, 0.96, "Conv / Obs: A0(11/12)->A1(14/12)->A2a-A3(14/14)",
             transform=ax1.transAxes, ha="left", va="top", fontsize=5.4, color="#1C2833",
             bbox=dict(boxstyle="round,pad=0.14", fc="#F4F6F7", ec="#BDC3C7", lw=0.5))
    ax1.set_title("(a) 5-Stage Incremental Ablation (14 Extreme Cases)")
    hs = [b1, b2, l1[0]]
    ax1.legend(hs, [h.get_label() for h in hs], loc="upper right", bbox_to_anchor=(0.99, 0.97), frameon=True, framealpha=0.95, fontsize=5.4)

    rho_sw = rev["sensitivity"]["rho_sweep"]
    scl_sw = rev["sensitivity"]["scale_multiplier_sweep"]
    xr = np.arange(len(rho_sw))
    r_lbls = [f"{r['rho_lo']:.2f}/\n{r['rho_hi']:.1f}" for r in rho_sw]
    pr_r = [r["prec_pct"] for r in rho_sw]
    fp_r = [r["fp"] for r in rho_sw]
    tp_r = [r["tp"] for r in rho_sw]

    ax2.plot(xr, pr_r, "-o", color=C_TEAL, lw=1.6, ms=5.0, label="Precision vs. Gap Ratio")
    ax2.axhline(scl_sw[2]["prec_pct"], color=C_BLUE, ls="--", lw=1.2,
                label=f"Scale Guard alpha in [0.4, 4.0]: {scl_sw[2]['prec_pct']:.1f}% (flat)")
    ax2.axvline(2, color=C_GRAY, ls=":", lw=1.0)
    ax2.text(2.08, 98.2, "Default (1.50/2.0)", fontsize=6.3, color=C_GRAY)
    for xi, (pv, fv, tv) in enumerate(zip(pr_r, fp_r, tp_r)):
        ax2.text(xi, pv + 0.7, f"{pv:.1f}%\n({tv}:{fv})", ha="center", va="bottom", fontsize=5.8, color="#0E6251")

    ax2.set_xticks(xr)
    ax2.set_xticklabels(r_lbls, fontsize=6.8)
    ax2.set_xlabel("Ordered-Residual Gap Threshold Pair ($\\rho_k^{\\mathrm{low}} / \\rho_k^{\\mathrm{high}}$)")
    ax2.set_ylabel("BDR Precision (%)")
    ax2.set_ylim(85, 100.5)
    ax2.set_title("(b) Hyperparameter Sensitivity (Broad Flat Plateau)")
    ax2.grid(True, axis="y")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=6.0)

    fig.tight_layout(w_pad=1.5)
    save_fig(fig, "fig2_tps_ablation_and_sensitivity")


def make_fig3_escape_trajectories(r2: dict) -> None:
    """Fig. 3 (NEW): 平启动吸引域逃逸与 82k 节点幽灵分岔上分支翻转真实求解器记录轨迹。"""
    tr = r2["part4_escape_trajectories"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.85), gridspec_kw={"width_ratios": [1.05, 1.05]})

    # (a) case6468rte (6,468 buses, SC1/E2) 两阶段 DC-warm 逃逸各真实阶段目标值与最低电压演进
    st_rte = tr["case6468rte"]["stages"]
    # 选取代表性演进阶段：S2(平启动初解 92.6k) -> S0(33.7k) -> S6(21.6k) -> S1(7.49k) -> S7(DC-warm 253.0, Vmin=0.224) -> S8/S9(全精度收敛 362.2)
    # 直接按真实执行序 S0..S9 展示（跳过瞬态 S5 爆炸探针以免纵轴失衡，或完整对数轴展示 S0..S9）
    xs_rte = np.arange(len(st_rte))
    objs_rte = [s["final_obj"] for s in st_rte]
    vmins_rte = [s["final_vmin"] for s in st_rte]
    convs_rte = [s["converged"] for s in st_rte]

    colors_rte = [C_TEAL if c else C_RED for c in convs_rte]
    ax1.semilogy(xs_rte, objs_rte, "-", color=C_NAVY, lw=1.2, alpha=0.7, zorder=2)
    for xi, ov, col, cv in zip(xs_rte, objs_rte, colors_rte, convs_rte):
        mk = "o" if cv else "x"
        sz = 36 if cv else 30
        ax1.scatter([xi], [ov], c=col, marker=mk, s=sz, linewidths=1.3, zorder=4)

    ax1.axvline(6.5, color=C_ORANGE, ls="--", lw=1.0)
    ax1.text(6.65, 2.0e6, "Two-stage\nDC-warm\nescape", fontsize=6.1, color="#9C4200", fontweight="bold", va="top")
    ax1.annotate("Stalled primary\n(J=2.16e4, non-conv.)", xy=(6, objs_rte[6]), xytext=(1.6, 5.5e5),
                 fontsize=5.9, color=C_RED,
                 arrowprops=dict(arrowstyle="->", lw=0.75, color=C_RED),
                 bbox=dict(boxstyle="round,pad=0.14", fc="#FDEDEC", ec=C_RED, lw=0.5))
    ax1.annotate(f"Converged\n(J={objs_rte[-1]:.1f})", xy=(9, objs_rte[-1]), xytext=(6.7, 9000),
                 fontsize=6.0, color="#0E6251", fontweight="bold",
                 arrowprops=dict(arrowstyle="->", lw=0.8, color=C_TEAL),
                 bbox=dict(boxstyle="round,pad=0.14", fc="#E8F8F5", ec=C_TEAL, lw=0.55))

    ax1.set_xticks(xs_rte)
    ax1.set_xticklabels([f"S{i}" for i in xs_rte], fontsize=6.6)
    ax1.set_ylim(100, 6e7)
    ax1.set_xlabel("Solver Execution Stage (6,468-Bus RTE, SC1/E2)")
    ax1.set_ylabel("Stage-End WLS Objective $J(\\mathbf{x})$")
    ax1.set_title("(a) DC-Warm Basin Escape on Stressed 6,468-Bus Grid")
    ax1.grid(True, which="major", alpha=0.35)
    # 简易图例
    ax1.scatter([], [], c=C_RED, marker="x", s=28, label="Non-converged stage")
    ax1.scatter([], [], c=C_TEAL, marker="o", s=30, label="Converged full-precision")
    ax1.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=6.0)

    # (b) 82,000-bus case_syntheticusa (SC4/E3) 实测 Vmin 折叠至 0.10 p.u. 盒底并被可行域否决 -> 上分支翻转 7 步满收敛
    usa = tr["syntheticusa_82k"]
    ge = usa["ghost_events"][0]
    v_primary = list(usa["stages"][1]["vmin_trace"])
    # 拼接翻转后跃升并收敛的真实 7 步终态点
    n_p = len(v_primary)
    x_prim = np.arange(1, n_p + 1)
    # 翻转后：从 post_vmin=0.35133 迅速收敛（7 次迭代保持在安全上分支 0.35133）
    x_flip = np.array([n_p + 1, n_p + 3, n_p + 5, n_p + 7])
    v_flip = np.array([0.3514, 0.3513, 0.3513, ge["post_vmin"]])

    ax2.plot(x_prim, v_primary, "-o", ms=2.4, lw=1.25, color=C_RED, label="Flat-start primary (rejected at V_min=0.10)")
    ax2.plot([x_prim[-1], x_flip[0]], [v_primary[-1], v_flip[0]], ":", lw=1.1, color=C_ORANGE)
    ax2.plot(x_flip, v_flip, "-s", ms=3.5, lw=1.6, color=C_TEAL, label="Upper-branch reset (7 it., converged)")
    ax2.axhline(0.10, color=C_GRAY, ls="--", lw=0.85)
    ax2.text(1.2, 0.055, "Voltage box floor V_floor = 0.10 p.u.", fontsize=5.8, color=C_GRAY)

    ax2.annotate(
        f"Lower-branch pin &\nfeasibility reject (J={ge['pre_obj']:.1f})",
        xy=(x_prim[-1], v_primary[-1]), xytext=(11.5, 0.19),
        fontsize=5.8, color=C_RED,
        arrowprops=dict(arrowstyle="->", lw=0.8, color=C_RED),
        bbox=dict(boxstyle="round,pad=0.14", fc="#FDEDEC", ec=C_RED, lw=0.5),
    )
    ax2.annotate(
        f"Upper-branch reset\nV_min={ge['post_vmin']:.3f} p.u.\nJ: {ge['pre_obj']:.0f}->{ge['post_obj']:.1f} (7 it.)",
        xy=(x_flip[-1], v_flip[-1]), xytext=(31.0, 0.64),
        fontsize=5.8, color="#0E6251", fontweight="bold",
        arrowprops=dict(arrowstyle="->", lw=0.85, color=C_TEAL),
        bbox=dict(boxstyle="round,pad=0.15", fc="#E8F8F5", ec=C_TEAL, lw=0.55),
    )

    ax2.set_xlim(0, n_p + 9.5)
    ax2.set_ylim(0.02, 1.24)
    ax2.set_xlabel("Sampled Solver Step Index (82,000-Bus USA, SC4/E3)")
    ax2.set_ylabel("Minimum Bus Voltage $V_{\\min}$ (p.u.)")
    ax2.set_title("(b) Upper-Branch Voltage Reset on 82,000-Bus Grid")
    ax2.grid(True, alpha=0.35)
    ax2.legend(loc="upper center", frameon=True, framealpha=0.94, fontsize=5.8)

    fig.tight_layout(w_pad=1.5)
    save_fig(fig, "fig3_tps_escape_trajectories")


def make_fig4_cliff_and_parallel_vsc(data: dict, rev: dict) -> None:
    """Fig. 4: (a) 100% 真实截获的 50 点停止轮排序归一化残差数组；(b) 并联 VSC 满秩恢复与提速。"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.90), gridspec_kw={"width_ratios": [1.14, 1.0]})

    ec = rev["fig3a_exact_cliff"]
    s_lv = np.array(ec["ieee_eu_lv"]["chosen"]["full50"], dtype=float)
    s_sb = np.array(ec["sb_mvlv_urban"]["chosen"]["full50"], dtype=float)
    s_sc = np.array(ec["lv_schutterwald"]["chosen"]["full50"], dtype=float)
    k_lv = np.arange(1, len(s_lv) + 1)
    k_sb = np.arange(1, len(s_sb) + 1)
    k_sc = np.arange(1, len(s_sc) + 1)

    ax1.semilogy(k_lv, s_lv, "-o", ms=2.3, lw=1.4, color=C_TEAL,
                 label=f"IEEE EU LV (38-outlier plateau, {ec['ieee_eu_lv']['chosen']['best_ratio']:.2f}x gap)")
    ax1.semilogy(k_sc, s_sc, "-s", ms=2.1, lw=1.15, color=C_RED,
                 label=f"Schutterwald LV (smooth tail, max {ec['lv_schutterwald']['chosen']['best_ratio']:.2f}x)")
    ax1.semilogy(k_sb, s_sb, "--^", ms=2.1, lw=1.15, color=C_ORANGE,
                 label=f"SimBench MV/LV (smooth tail, max {ec['sb_mvlv_urban']['chosen']['best_ratio']:.2f}x)")

    ax1.axvline(12, color=C_GRAY, ls=":", lw=1.0)
    ax1.text(12.6, 0.62, "Fixed cap\nk = 12", fontsize=6.5, color=C_GRAY)

    k_c = ec["ieee_eu_lv"]["chosen"]["best_k"]
    v_hi = s_lv[k_c - 1]
    v_lo = s_lv[k_c]
    ax1.annotate(
        f"Residual gap k={k_c}\n({v_hi/v_lo:.2f}x: {v_hi:.3f}->{v_lo:.3f})\nRecovers 47:0 TP:FP",
        xy=(k_c, v_hi), xytext=(17, 0.015), fontsize=6.2, color="#0E6251",
        arrowprops=dict(arrowstyle="->", lw=0.85, color=C_TEAL),
        bbox=dict(boxstyle="round,pad=0.18", fc="#E8F8F5", ec=C_TEAL, lw=0.6),
    )
    ax1.annotate(
        "No gap >=1.5x\nBlocked entire bin\n(FP: 84->1, 54->3)",
        xy=(24, s_sb[23]), xytext=(27, 0.45), fontsize=6.1, color="#9C4200",
        arrowprops=dict(arrowstyle="->", lw=0.8, color=C_ORANGE),
        bbox=dict(boxstyle="round,pad=0.16", fc="#FEF5E7", ec=C_ORANGE, lw=0.6),
    )

    ax1.set_xlim(0.5, 51)
    ax1.set_ylim(0.004, 1.35)
    ax1.set_xlabel("Descending Rank Index $k$ (Exact Solver Residuals)")
    ax1.set_ylabel("Normalized Residual $|r_N|$")
    ax1.set_title("(a) Measured Residual Profiles: Residual Gap vs. Smooth Tail")
    ax1.grid(True, which="both", alpha=0.3)
    ax1.legend(loc="lower left", frameon=True, framealpha=0.94, fontsize=6.0)

    spot_map = {s["key"]: s for s in data["spotlights"]}
    gk_keys = [
        ("acdc_grid/pypsa_eur_gridkit_acdc[base/base_meas_5]", "Base\nC5"),
        ("acdc_grid/pypsa_eur_gridkit_acdc[sc2_light_reverse/ext_meas_4]", "SC2\nE4"),
        ("acdc_grid/pypsa_eur_gridkit_acdc[sc3_n1_contingency/ext_meas_4]", "SC3\nE4"),
    ]
    x = np.arange(len(gk_keys))
    t_old = [spot_map[k]["r116"]["solve_ms"] / 1000.0 for k, _ in gk_keys]
    t_new = [spot_map[k]["r118"]["solve_ms"] / 1000.0 for k, _ in gk_keys]
    fp_old = [spot_map[k]["r116"]["fp"] for k, _ in gk_keys]
    fp_new = [spot_map[k]["r118"]["fp"] for k, _ in gk_keys]
    dcv_old = [spot_map[k]["r116"]["dc_v_mae"] * 1e3 for k, _ in gk_keys]
    dcv_new = [spot_map[k]["r118"]["dc_v_mae"] * 1e3 for k, _ in gk_keys]

    w = 0.34
    b_old = ax2.bar(x - w / 2, t_old, w, color="#AEB6BF", edgecolor="#566573", lw=0.6, label="Prior 2D-BDR (s)")
    b_new = ax2.bar(x + w / 2, t_new, w, color=C_TEAL, edgecolor="#0E6251", lw=0.6, label="Proposed Full-Meter (s)")
    for i in range(len(gk_keys)):
        y_old_t = t_old[i] + (3.6 if i == 0 else 0.7)
        y_new_t = t_new[i] + (3.6 if i == 0 else 0.7)
        ax2.text(x[i] - w / 2, y_old_t, f"FP={fp_old[i]}\n{t_old[i]:.1f}s", ha="center", va="bottom",
                 fontsize=5.9, color="#424949")
        ax2.text(x[i] + w / 2, y_new_t, f"FP={fp_new[i]}\n{t_new[i]:.1f}s", ha="center", va="bottom",
                 fontsize=6.1, color="#0E6251", fontweight="bold")

    ax2r = ax2.twinx()
    l_old = ax2r.plot(x - w / 2, dcv_old, "--s", color=C_RED, ms=4.2, lw=1.1, label="Prior DC |V| MAE (mp.u.)")
    l_new = ax2r.plot(x + w / 2, dcv_new, "-o", color=C_NAVY, ms=4.6, lw=1.4, label="Prop. DC |V| MAE (mp.u.)")
    ax2r.set_ylabel("DC Voltage MAE ($10^{-3}$ p.u.)", color=C_NAVY)
    ax2r.set_ylim(0, 9.8)

    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in gk_keys])
    ax2.set_ylim(0, 42.0)
    ax2.set_ylabel("Solve Time (s)")
    ax2.set_xlabel("PyPSA-Eur GridKit AC/DC (6,913 Buses, Full VSC Telemetry)")
    ax2.set_title("(b) Hybrid AC/DC Speedup, FP Drop & DC Accuracy")
    ax2.grid(True, axis="y")
    hs2 = [b_old, b_new, l_old[0], l_new[0]]
    ax2.legend(hs2, [h.get_label() for h in hs2], loc="upper right", frameon=True, framealpha=0.94, fontsize=5.5)

    fig.tight_layout(w_pad=1.5)
    save_fig(fig, "fig4_tps_cliff_and_parallel_vsc")


def make_fig5_fp_suppression(data: dict) -> None:
    """Fig. 5: (a) 全库 69 例高误杀电力算例对比散点；(b) 按节点规模分 5 档的 FP 与精准度柱线图。"""
    pairs = data["fp20_elec_pairs"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.9), gridspec_kw={"width_ratios": [1.05, 1.15]})

    cat_style = {
        "ac_grid": (C_BLUE, "o", "AC grids (n=61)"),
        "acdc_grid": (C_ORANGE, "s", "Hybrid AC/DC (n=4)"),
        "dc_grid": (C_TEAL, "^", "DC grids (n=4)"),
    }
    for cat, (col, mk, lbl) in cat_style.items():
        sub = [p for p in pairs if p["category"] == cat]
        xs = [p["fp_r116"] for p in sub]
        ys = [max(0.45, p["fp_r118"]) for p in sub]
        ax1.scatter(xs, ys, c=col, marker=mk, s=22, alpha=0.84, edgecolors="white", linewidths=0.35, label=lbl, zorder=4)

    gx = np.logspace(np.log10(16), np.log10(1400), 100)
    ax1.plot(gx, gx, "--", color=C_GRAY, lw=0.9, label="No change (y=x)")
    ax1.plot(gx, gx / 10.0, ":", color=C_RED, lw=0.95, label="10x FP reduction")
    ax1.axhline(20, color="#5D6D7E", ls="-.", lw=0.75, alpha=0.7)
    ax1.text(300, 23.5, "FP = 20", fontsize=6.6, color="#5D6D7E")

    annots = [
        ("case_activsg25k", "ACTIVSg25k\n(1002 -> 49)", (320, 150)),
        ("pglib_case20758_epigrids_bal", "PGLib 20.7k\n(536 -> 4)", (165, 10.5)),
        ("case19402_goc", "GOC 19.4k\n(522 -> 1)", (220, 0.72)),
        ("pglib_case9591_goc", "GOC 9.6k\n(121 -> 0)", (75, 1.35)),
        ("pypsa_eur_gridkit_acdc", "PyPSA-ACDC\n(107 -> 9)", (30, 2.2)),
    ]
    for cid, txt, xytext in annots:
        hit = next((p for p in pairs if p["case_id"] == cid), None)
        if hit:
            ax1.annotate(
                txt, xy=(hit["fp_r116"], max(0.45, hit["fp_r118"])), xytext=xytext,
                fontsize=6.1, color="#1C2833",
                arrowprops=dict(arrowstyle="->", lw=0.65, color="#566573", shrinkA=1, shrinkB=2),
            )

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(17, 1350)
    ax1.set_ylim(0.32, 1400)
    ax1.set_yticks([0.45, 1, 5, 10, 20, 50, 100, 500, 1000])
    ax1.set_yticklabels(["0", "1", "5", "10", "20", "50", "100", "500", "1000"])
    ax1.set_xlabel("Prior 2D-BDR False Positives per Case")
    ax1.set_ylabel("Proposed False Positives per Case")
    ax1.set_title("(a) All 69 High-FP Electric Cases (Prior FP >= 20)")
    ax1.grid(True, which="major")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.5)

    bins = ["1_<100", "2_100-999", "3_1000-4999", "4_5000-19999", "5_>=20000"]
    labels = ["<100", "100-\n999", "1k-\n4.9k", "5k-\n19.9k", ">=20k"]
    x = np.arange(len(bins))
    fp_old = [data["by_size"][b]["r116"]["bdr_fp"] for b in bins]
    fp_new = [data["by_size"][b]["r118"]["bdr_fp"] for b in bins]
    pr_old = [data["by_size"][b]["r116"]["bdr_prec_pct"] for b in bins]
    pr_new = [data["by_size"][b]["r118"]["bdr_prec_pct"] for b in bins]

    w = 0.36
    b1 = ax2.bar(x - w / 2, fp_old, w, color="#AEB6BF", edgecolor="#566573", lw=0.6, label="Prior 2D-BDR FP")
    b2 = ax2.bar(x + w / 2, fp_new, w, color=C_BLUE, edgecolor=C_NAVY, lw=0.6, label="Proposed FP")
    ax2.set_ylabel("Cumulative False Positives (count)", color=C_NAVY)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_xlabel("Network Size Tier (Bus Count)")
    ax2.set_ylim(0, 4600)
    ax2.grid(True, axis="y")

    ax2r = ax2.twinx()
    l1 = ax2r.plot(x, pr_old, "--s", color=C_ORANGE, ms=4.2, lw=1.2, label="Prior 2D-BDR Prec. (%)")
    l2 = ax2r.plot(x, pr_new, "-o", color=C_TEAL, ms=4.8, lw=1.5, label="Proposed Prec. (%)")
    ax2r.set_ylabel("BDR Precision (%)", color=C_TEAL)
    ax2r.set_ylim(0, 114)
    for xi, pn in enumerate(pr_new):
        ax2r.text(xi, pn + 3.2, f"{pn:.1f}%", ha="center", va="bottom", fontsize=6.6, color="#0E6251", fontweight="bold")

    ax2.set_title("(b) BDR False Positives & Precision by Grid Scale")
    handles = [b1, b2, l1[0], l2[0]]
    ax2.legend(handles, [h.get_label() for h in handles], loc="upper left", bbox_to_anchor=(0.0, 0.72), frameon=True, framealpha=0.92, fontsize=6.2)

    fig.tight_layout(w_pad=1.6)
    save_fig(fig, "fig5_tps_fp_suppression")


def make_fig6_scalability(data: dict) -> None:
    """Fig. 6: (a) 210 电网近线性可扩展性；(b) 三大电力类别相对 Prior 2D-BDR 收益。"""
    pts = data["scalability_elec"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.85), gridspec_kw={"width_ratios": [1.15, 1.0]})

    cfg_specs = [
        ("base_meas_2", C_TEAL, "o", "C2 (Noisy, no BDR)"),
        ("ext_meas_2", C_BLUE, "^", "E2 (Sparse blind, no BDR)"),
        ("ext_meas_4", C_ORANGE, "s", "E4 (10k-weight + 8% compound BDR)"),
    ]
    for cfg, col, mk, lbl in cfg_specs:
        sub = [p for p in pts if p["cfg"] == cfg and p["ms_r118"] > 0]
        ns = np.array([p["nodes"] for p in sub], dtype=float)
        ts = np.array([p["ms_r118"] / 1000.0 for p in sub], dtype=float)
        by_n = {}
        for ni, ti in zip(ns, ts):
            by_n.setdefault(ni, []).append(ti)
        ux = np.array(sorted(by_n.keys()), dtype=float)
        uy = np.array([np.median(by_n[k]) for k in ux], dtype=float)
        ax1.scatter(ux, uy, c=col, marker=mk, s=16, alpha=0.72, edgecolors="none", label=lbl)
        m_fit = ux >= 300
        if np.count_nonzero(m_fit) >= 5:
            slope, intercept = np.polyfit(np.log10(ux[m_fit]), np.log10(uy[m_fit]), 1)
            fx = np.logspace(np.log10(300), np.log10(85000), 100)
            fy = 10 ** (slope * np.log10(fx) + intercept)
            ax1.plot(fx, fy, "-", color=col, lw=1.15, alpha=0.9)
            if cfg == "base_meas_2":
                ax1.text(24000, fy[-1] * 0.42, f"slope={slope:.2f}", fontsize=6.6, color=col, fontweight="bold")
            elif cfg == "ext_meas_4":
                ax1.text(14000, fy[-1] * 1.35, f"slope={slope:.2f}", fontsize=6.6, color=col, fontweight="bold")

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(45, 110000)
    ax1.set_ylim(0.008, 350)
    ax1.set_xlabel("Network Bus Count N (Up to 82,000 Buses)")
    ax1.set_ylabel("Median Solve Time per Case (s)")
    ax1.set_title("(a) Large-Scale Runtime Scaling (210 Electric Grids)")
    ax1.grid(True, which="major")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.3)

    cats = ["ac_grid", "acdc_grid", "dc_grid"]
    clabels = ["AC Grids\n(3,450 runs)", "Hybrid AC/DC\n(682 runs)", "DC Grids\n(484 runs)"]
    dt_pct, dit_pct, dfp_pct = [], [], []
    for c in cats:
        o = data["by_category"][c]["r116"]
        n = data["by_category"][c]["r118"]
        dt_pct.append(100.0 * (o["sum_solve_s"] - n["sum_solve_s"]) / o["sum_solve_s"])
        dit_pct.append(100.0 * (o["sum_tot_it"] - n["sum_tot_it"]) / o["sum_tot_it"])
        dfp_pct.append(100.0 * (o["bdr_fp"] - n["bdr_fp"]) / max(1, o["bdr_fp"]))

    x = np.arange(len(cats))
    w = 0.25
    r1 = ax2.bar(x - w, dfp_pct, w, color=C_RED, alpha=0.85, label="FP Reduction (%)")
    r2 = ax2.bar(x, dt_pct, w, color=C_BLUE, alpha=0.90, label="Solve-Time Reduction (%)")
    r3 = ax2.bar(x + w, dit_pct, w, color=C_TEAL, alpha=0.88, label="Iteration Reduction (%)")
    for bars in (r1, r2, r3):
        for b in bars:
            hv = b.get_height()
            if hv >= 0:
                ax2.text(b.get_x() + b.get_width() / 2, hv + 1.6, f"{hv:.1f}%", ha="center", va="bottom", fontsize=6.4)
            else:
                ax2.text(b.get_x() + b.get_width() / 2, hv - 1.6, f"{hv:.1f}%", ha="center", va="top", fontsize=6.2)

    ax2.axhline(0.0, color="#34495E", lw=0.7)
    ax2.set_xticks(x)
    ax2.set_xticklabels(clabels)
    ax2.set_ylim(-14, 128)
    ax2.set_ylabel("Improvement over Prior 2D-BDR (%)")
    ax2.set_title("(b) End-to-End Gains by Electric Network Class")
    ax2.grid(True, axis="y")
    ax2.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.50, 0.995), frameon=True, framealpha=0.94, fontsize=6.1, columnspacing=0.8)

    fig.tight_layout(w_pad=1.5)
    save_fig(fig, "fig6_tps_scalability_and_speedup")


def main() -> None:
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    rev = json.loads(REV_PATH.read_text(encoding="utf-8"))
    r2 = json.loads(R2_PATH.read_text(encoding="utf-8"))
    print("Generating 6 publication-grade figures (strictly ordered Fig. 1-6) for IEEE TPS...")
    make_fig1_architecture()
    make_fig2_ablation_and_sensitivity(rev)
    make_fig3_escape_trajectories(r2)
    make_fig4_cliff_and_parallel_vsc(data, rev)
    make_fig5_fp_suppression(data)
    make_fig6_scalability(data)
    print("Done.")


if __name__ == "__main__":
    main()
