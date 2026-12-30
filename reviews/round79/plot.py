"""Plot the local turn and Jacobian diagnostics from the archived trace."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FormatStrFormatter

root = Path(__file__).resolve().parent
with (root / "points.csv").open(encoding="utf8") as f:
    rows = [row for row in csv.DictReader(f) if row["case"] == "default"]


def column(key):
    return np.array([float(row[key]) for row in rows])


slope = column("tangent_fraction") * 1e5
fraction = column("fraction") * 100
rcond = column("rcond_upper")
ink, teal, orange = "#172d43", "#007c79", "#bc4e22"
plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
                     "axes.unicode_minus": False, "font.size": 11, "text.color": ink,
                     "xtick.color": ink, "ytick.color": ink, "axes.labelcolor": ink})
fig, (a, b) = plt.subplots(1, 2, figsize=(12.2, 5.2))
fig.subplots_adjust(left=.103, right=.98, bottom=.19, top=.75, wspace=.32)
fig.text(.037, .899, "13,659 节点 PEGASE   /   重载解支的折返点", size=18, weight="bold")
fig.text(.037, .83, "加载比例按基准到重载的注入差计算。左图放大折点附近的轨迹，右图显示整段跟踪过程。", color="#475e75")
for ax in (a, b):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#99afbd")
    ax.tick_params(length=0, pad=7)
    ax.grid(axis="y", color="#e2e9ee", linewidth=.85)
    ax.set_axisbelow(True)
a.axvline(0, color="#95a8b4", lw=1, ls=":")
a.axhline(64.636, color=orange, linestyle="--", lw=1.2)
a.text(4.04, 64.63612, "64.636%  超过本支折点", color=orange)
a.axhline(64.634, color=teal, linestyle="--", lw=1.2)
a.text(0., 64.63355, "64.634%  已回代", color=teal, ha="center")
a.plot(slope, fraction, color=ink, marker="o", lw=1.7, ms=4)
a.set(xlim=(4.3, -4.3), ylim=(64.632, 64.6368), xlabel="沿跟踪方向的切线分量  dλ/ds × 10⁵", ylabel="加载比例（%）")
a.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
a.text(0., 64.63496, "折点 64.63466%", weight="bold", ha="center")
b.semilogy(rcond, ".-", color=teal, ms=6, lw=1.7)
idx = int(np.argmin(rcond))
b.plot(idx, rcond[idx], "o", color=orange, ms=6)
b.text(idx-1.2, rcond[idx], f"{rcond[idx]:.2e}", ha="right", va="center", color=orange)
b.set(xlabel="跟踪点序号（含折点细分）", ylabel="雅可比条件数倒数的上界", ylim=(3e-15, 1e-6))
fig.savefig(root / "fold.png", dpi=145)
