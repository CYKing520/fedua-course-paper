"""Regenerate the two paper figures from results/main_results.json."""
import json
import sys
from collections import defaultdict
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
plt.rcParams["font.size"] = 10

BLACK = "#000000"
NEAR_BLACK = "#1A1A1A"
DARK_GRAY = "#404040"
MID_GRAY = "#6E6E6E"
LIGHT_GRAY = "#E6E6E6"
PALE_GRAY = "#F4F4F4"
WHITE = "#FFFFFF"

# ---------------- Figure 1: method overview ----------------
fig, ax = plt.subplots(figsize=(10.6, 4.35))
ax.set_xlim(0, 10.6)
ax.set_ylim(0, 4.35)
ax.axis("off")

def box(x, y, w, h, face, edge, radius=0.14):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.01,rounding_size={radius}",
                       linewidth=1.2, facecolor=face, edgecolor=edge, zorder=1)
    ax.add_patch(p)

def arrow(x1, y1, x2, y2, color=DARK_GRAY, width=1.8, style="-|>", rad=0.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=13,
                                 linewidth=width, color=color, connectionstyle=f"arc3,rad={rad}", zorder=2))

box(0.25, 1.62, 2.35, 2.05, PALE_GRAY, MID_GRAY)
ax.text(1.42, 3.36, "客户端 k", ha="center", va="center", fontsize=14, color=BLACK, weight="bold")
ax.text(1.42, 2.98, "本地训练 E 步", ha="center", va="center", fontsize=11.5, color=BLACK)
ax.text(1.42, 2.55, r"$\Delta_k=w_k-w_t$", ha="center", va="center", fontsize=16, color=BLACK, fontfamily="DejaVu Sans")
ax.text(1.42, 2.12, "返回：更新向量、样本量", ha="center", va="center", fontsize=10.3, color=DARK_GRAY)
ax.text(1.42, 1.83, "（与 FedAvg 完全相同的消息）", ha="center", va="center", fontsize=9.4, color=DARK_GRAY)

box(3.16, 1.25, 4.35, 2.65, WHITE, MID_GRAY)
ax.text(5.335, 3.56, "服务器端：幅值感知加权", ha="center", va="center", fontsize=14, color=BLACK, weight="bold")
ax.text(5.335, 3.09, "读取每个客户端已有更新幅值", ha="center", va="center", fontsize=11, color=DARK_GRAY)
ax.text(5.335, 2.58, r"$p_k\ \propto\ n_k\cdot(\|\Delta_k\|_2/\mathrm{mean}_j\|\Delta_j\|_2)^\gamma$", ha="center", va="center", fontsize=14.0, color=BLACK, fontfamily="DejaVu Sans")
ax.text(5.335, 2.08, r"$w_{t+1}=w_t+\sum_k p_k\Delta_k/\sum_k p_k$", ha="center", va="center", fontsize=14.6, color=BLACK, fontfamily="DejaVu Sans")
ax.text(5.335, 1.58, "γ = 0 时严格退化为样本量加权 FedAvg", ha="center", va="center", fontsize=10.4, color=DARK_GRAY)

box(8.20, 1.62, 2.15, 2.05, LIGHT_GRAY, MID_GRAY)
ax.text(9.275, 3.36, "全局模型", ha="center", va="center", fontsize=14, color=BLACK, weight="bold")
ax.text(9.275, 2.86, r"$w_{t+1}$", ha="center", va="center", fontsize=24, color=BLACK, fontfamily="DejaVu Sans")
ax.text(9.275, 2.28, "广播给下一轮客户端", ha="center", va="center", fontsize=10.3, color=DARK_GRAY)
ax.text(9.275, 1.84, "无额外通信开销", ha="center", va="center", fontsize=10.4, color=BLACK, weight="bold")

arrow(2.62, 2.66, 3.12, 2.66, DARK_GRAY, 2.2)
arrow(7.53, 2.66, 8.17, 2.66, DARK_GRAY, 2.2)
ax.text(5.335, 0.62, "直觉：Non-IID 下被少数类/高损失样本拖慢的客户端产生更大更新；按幅值放大其贡献，可视为轻量的“欠拟合校正”。",
        ha="center", va="center", fontsize=10.5, color=BLACK)
ax.text(5.335, 0.22, "注意：该方法面向 Non-IID 收敛，不是拜占庭容错机制。",
        ha="center", va="center", fontsize=9.5, color=DARK_GRAY)
fig.subplots_adjust(left=0.02, right=0.99, top=0.99, bottom=0.02)
fig.savefig(ROOT / "figures/fig1_fedua_overview.png", dpi=260, bbox_inches="tight", facecolor="white")
plt.close(fig)

# ---------------- Figure 2: learning curves ----------------
fig, axes = plt.subplots(1, 3, figsize=(12.2, 5.0), sharey=True)
methods = [
    ("fedavg", "FedAvg", MID_GRAY, "-", 1.8, "o"),
    ("fedprox", "FedProx (μ=0.01)", DARK_GRAY, "--", 1.5, "s"),
    ("fedmedian", "FedMedian", "#8A8A8A", "-.", 1.5, "^"),
    ("trimmed", "FedTrimmedMean", "#555555", ":", 1.8, "D"),
    ("fedua", "FedUA (本文)", BLACK, "-", 2.5, "o"),
]
titles = {0.05: "α = 0.05（强异质）", 0.1: "α = 0.10（中等异质）", 0.5: "α = 0.50（较温和）"}
for ax, alpha in zip(axes, (0.05, 0.1, 0.5)):
    for mi, (method, label, color, ls, lw, marker) in enumerate(methods):
        runs = [r for r in results if r["method"] == method and abs(r["alpha"] - alpha) < 1e-9]
        rounds = [h["round"] for h in runs[0]["history"]]
        matrix = np.array([[h["acc"] * 100 for h in r["history"]] for r in runs])
        mean, std = matrix.mean(axis=0), matrix.std(axis=0, ddof=1)
        ax.plot(rounds, mean, label=label, color=color, linestyle=ls, linewidth=lw,
                marker=marker, markersize=4.2, markevery=2,
                markerfacecolor=(BLACK if method == "fedua" else WHITE),
                markeredgewidth=0.9)
        if method in ("fedavg", "fedua"):
            ax.fill_between(rounds, mean - std, mean + std, color=color, alpha=0.10 if method == "fedua" else 0.06, linewidth=0)
    ax.set_title(titles[alpha], fontsize=12.5, color=BLACK, weight="bold")
    ax.set_xlim(10, 100)
    ax.set_xticks([10, 30, 50, 70, 90])
    ax.set_ylim(35, 96.5)
    ax.set_xlabel("通信轮次", fontsize=10.5)
    ax.grid(alpha=0.17, linestyle="--", linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("测试准确率（%）", fontsize=10.5)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=10, bbox_to_anchor=(0.5, -0.005))
fig.subplots_adjust(left=0.065, right=0.99, top=0.86, bottom=0.24, wspace=0.13)
fig.savefig(ROOT / "figures/fig2_learning_curves.png", dpi=260, bbox_inches="tight", facecolor="white")
plt.close(fig)
print("figures saved to", ROOT / "figures")
