"""Regenerate the two camera-ready paper figures from results/main_results.json.

Figures are drawn at their final printed width (about 15.5 cm) so that fonts
and line weights stay legible in a black-and-white printout.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
results = json.loads((ROOT / "results/main_results.json").read_text(encoding="utf-8"))

for candidate in [Path("C:/Windows/Fonts/simhei.ttf"), Path("C:/Windows/Fonts/msyh.ttc")]:
    if candidate.exists():
        font_manager.fontManager.addfont(str(candidate))
        name = font_manager.FontProperties(fname=str(candidate)).get_name()
        plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
        break
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 10.5

BLACK = "#000000"
DARK_GRAY = "#404040"
MID_GRAY = "#6E6E6E"
LIGHT_GRAY = "#E6E6E6"
PALE_GRAY = "#F4F4F4"
WHITE = "#FFFFFF"

# ---------------- Figure 1: method overview ----------------
fig, ax = plt.subplots(figsize=(7.0, 3.45))
ax.set_xlim(0, 7.0)
ax.set_ylim(0, 3.45)
ax.axis("off")


def box(x, y, w, h, face, edge, radius=0.12):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h,
            boxstyle=f"round,pad=0.01,rounding_size={radius}",
            linewidth=1.3, facecolor=face, edgecolor=edge, zorder=1,
        )
    )


def arrow(x1, y1, x2, y2):
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=14,
            linewidth=2.0, color=DARK_GRAY, zorder=2,
        )
    )


box(0.18, 1.35, 1.55, 1.55, PALE_GRAY, MID_GRAY)
ax.text(0.955, 2.62, "客户端 k", ha="center", va="center", fontsize=13.5, color=BLACK, weight="bold")
ax.text(0.955, 2.28, "本地训练 E 步", ha="center", va="center", fontsize=11.5, color=BLACK)
ax.text(0.955, 1.92, r"$\Delta_k=w_k-w_t$", ha="center", va="center", fontsize=13, color=BLACK, fontfamily="DejaVu Sans")
ax.text(0.955, 1.57, "更新向量 + 样本量", ha="center", va="center", fontsize=10.7, color=DARK_GRAY)

box(2.04, 0.85, 2.78, 2.25, WHITE, MID_GRAY)
ax.text(3.43, 2.79, "服务器端：幅值感知加权", ha="center", va="center", fontsize=13.2, color=BLACK, weight="bold")
ax.text(3.43, 2.43, "读入各客户端已有更新", ha="center", va="center", fontsize=10.8, color=DARK_GRAY)
ax.text(3.43, 2.05, r"$d_k=\|\Delta_k\|_2$", ha="center", va="center", fontsize=13.2, color=BLACK, fontfamily="DejaVu Sans")
ax.text(3.43, 1.67, r"$\tilde p_k\propto n_k d_k^{\gamma}$", ha="center", va="center", fontsize=14.0, color=BLACK, fontfamily="DejaVu Sans")
ax.text(3.43, 1.25, r"$w_{t+1}=w_t+\sum_k\tilde p_k\Delta_k$", ha="center", va="center", fontsize=13.5, color=BLACK, fontfamily="DejaVu Sans")

box(5.22, 1.35, 1.60, 1.55, LIGHT_GRAY, MID_GRAY)
ax.text(6.02, 2.62, "全局模型", ha="center", va="center", fontsize=13.5, color=BLACK, weight="bold")
ax.text(6.02, 2.16, r"$w_{t+1}$", ha="center", va="center", fontsize=19, color=BLACK, fontfamily="DejaVu Sans")
ax.text(6.02, 1.65, "无额外通信消息", ha="center", va="center", fontsize=10.7, color=BLACK, weight="bold")

arrow(1.76, 2.10, 2.01, 2.10)
arrow(4.85, 2.10, 5.19, 2.10)
ax.text(1.885, 2.29, "上传", ha="center", va="bottom", fontsize=9.8, color=DARK_GRAY)
ax.text(5.02, 2.29, "广播", ha="center", va="bottom", fontsize=9.8, color=DARK_GRAY)
ax.text(3.48, 0.42, "γ = 0 时，式（1）严格退化为按样本量加权的 FedAvg",
        ha="center", va="center", fontsize=11.0, color=BLACK)
fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
fig.savefig(ROOT / "figures/fig1_fedua_overview.png", dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig)

# ---------------- Figure 2: learning curves for the two hard settings ----------------
fig, axes = plt.subplots(1, 2, figsize=(7.0, 4.0), sharey=True)
methods = [
    ("fedavg", "FedAvg", MID_GRAY, "-", 1.8, "o"),
    ("fedprox", "FedProx", DARK_GRAY, "--", 1.5, "s"),
    ("fedmedian", "FedMedian", "#8A8A8A", "-.", 1.5, "^"),
    ("trimmed", "FedTrimmedMean", "#555555", ":", 1.8, "D"),
    ("fedua", "FedUA（本文）", BLACK, "-", 2.4, "o"),
]
titles = {0.05: "α = 0.05（强异质）", 0.1: "α = 0.10（中等异质）"}
for ax, alpha in zip(axes, (0.05, 0.1)):
    for method, label, color, ls, lw, marker in methods:
        runs = [r for r in results if r["method"] == method and abs(r["alpha"] - alpha) < 1e-9]
        rounds = [h["round"] for h in runs[0]["history"]]
        matrix = np.array([[h["acc"] * 100 for h in r["history"]] for r in runs])
        mean, std = matrix.mean(axis=0), matrix.std(axis=0, ddof=1)
        ax.plot(
            rounds, mean, label=label, color=color, linestyle=ls, linewidth=lw,
            marker=marker, markersize=4.0, markevery=2,
            markerfacecolor=(BLACK if method == "fedua" else WHITE), markeredgewidth=0.9,
        )
        if method in ("fedavg", "fedua"):
            ax.fill_between(
                rounds, mean - std, mean + std, color=color,
                alpha=0.10 if method == "fedua" else 0.06, linewidth=0,
            )
    ax.set_title(titles[alpha], fontsize=12.5, color=BLACK, weight="bold")
    ax.set_xlim(10, 100)
    ax.set_xticks([10, 30, 50, 70, 90])
    ax.set_ylim(35, 96.5)
    ax.set_xlabel("通信轮次", fontsize=11.5)
    ax.tick_params(labelsize=10.5)
    ax.grid(alpha=0.18, linestyle="--", linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("测试准确率（%）", fontsize=11.5)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False,
           fontsize=9.0, bbox_to_anchor=(0.5, 0.005), handlelength=1.8,
           columnspacing=0.85, handletextpad=0.45)
fig.subplots_adjust(left=0.10, right=0.99, top=0.87, bottom=0.27, wspace=0.11)
fig.savefig(ROOT / "figures/fig2_learning_curves.png", dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig)
print("figures saved to", ROOT / "figures")
