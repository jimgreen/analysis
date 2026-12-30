"""Plot the verified endpoints in the upper-limit sweep."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent
with (root / "sweep.csv").open(encoding="utf8") as f:
    rows = [r for r in csv.DictReader(f) if float(r["upper"]) == .1]
p = [float(r["target"]) for r in rows]
hit = np.sqrt(.39)
ink, teal, orange = "#172d43", "#007874", "#b74616"
plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
                     "axes.unicode_minus": False, "font.size": 11, "text.color": ink,
                     "xtick.color": ink, "ytick.color": ink, "axes.labelcolor": ink})
fig, axes = plt.subplots(2, 1, figsize=(10.8, 6.2), sharex=True)
fig.subplots_adjust(left=.12, right=.96, bottom=.14, top=.78, hspace=.10)
fig.text(.045, .917, "无功上限下的反向潮流   /   两节点解析对照", size=17, weight="bold")
fig.text(.045, .855, "从 −0.90 扫描到 +0.90 标幺。圆点为独立目标求解结果，曲线为理论值。", color="#475e75")
grid = np.linspace(-.9, .9, 701)
q = np.minimum(.1, 2-np.sqrt(4-grid**2))
v = np.sqrt((1+q+np.sqrt(1+2*q-grid**2))/2.)
for ax, label, col, series in zip(axes, ("发电机无功（标幺）", "电压幅值（标幺）"), ("q", "v"), (q, v)):
    ax.spines[["top","right","left"]].set_visible(False)
    ax.spines["bottom"].set_color("#aabcca")
    ax.tick_params(length=0, pad=7)
    ax.grid(axis="y", color="#d6e0e9", linewidth=.7)
    for x0, x1, color in ((-.9,-hit,orange),(-hit,hit,teal),(hit,.9,orange)):
        ax.axvspan(x0, x1, facecolor=color, alpha=.055)
    for x in (-hit, hit):
        ax.axvline(x, color=orange, ls="--", lw=1.)
    ax.plot(grid, series, lw=1.9, color=teal)
    ax.scatter(p, [float(r[col]) for r in rows], s=20, edgecolors=ink, facecolors="white", zorder=3)
    ax.set_ylabel(label)
    ax.margins(y=.14)
    ax.set_xlim(-.91,.91)
for x, label in [(-.76, "PQ 限幅"), (0., "PV 定压"), (.76, "PQ 限幅")]:
    axes[0].text(x, 1.04, label, transform=axes[0].get_xaxis_transform(),
                 ha="center", color=orange if x else teal, weight="bold")
axes[1].set_xticks([-.9,-hit,-.3,0,.3,hit,.9], ["−0.9", "−0.6245", "−0.3", "0", "0.3", "0.6245", "0.9"])
axes[1].set_xlabel("负荷有功（标幺）")
fig.savefig(root / "sweep.png", dpi=130)
