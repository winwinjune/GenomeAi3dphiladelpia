"""Percent-only version of the panel results row (no n/N counts), 2026-12-05. Panel results row: karyogram confusion matrix + metaphase judgment bars (Claude, 2026-12-02).

Numbers from handoffs/claude-ai.md: v6 unseen karyogram test 22 (positive 9/9, normal 13/13);
metaphase exploratory test, hand boxes 157/165, AI boxes 115/127.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

OUT = Path(__file__).resolve().parent
font_manager.fontManager.addfont("C:/Windows/Fonts/malgun.ttf")
font_manager.fontManager.addfont("C:/Windows/Fonts/malgunbd.ttf")
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#BDBDBD", "xtick.color": "#444444", "ytick.color": "#222222"})
BLUE, ORANGE = "#257de0", "#f47230"

fig = plt.figure(figsize=(13.65, 3.0), dpi=260)

# left: confusion matrix
ax = fig.add_axes([0.085, 0.2, 0.19, 0.57])
cm = [["100%", "0%"], ["0%", "100%"]]
colors = [["#2E75B6", "#F3F4F6"], ["#F3F4F6", "#2E75B6"]]
for r in range(2):
    for c in range(2):
        ax.add_patch(plt.Rectangle((c, 1 - r), 1, 1, color=colors[r][c], ec="white", lw=3))
        ax.text(c + 0.5, 1.5 - r, cm[r][c], ha="center", va="center", fontsize=19, fontweight="bold",
                color="white" if r == c else "#6B7280")
ax.set_xlim(0, 2); ax.set_ylim(0, 2)
ax.set_xticks([0.5, 1.5], ["「의심」", "「기준 미초과」"], fontsize=11.5)
ax.set_yticks([1.5, 0.5], ["t(9;22)\n양성", "정상"], fontsize=11.5)
ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
ax.set_xlabel("판정 결과", fontsize=11, color="#555555", labelpad=2)
ax.xaxis.set_label_position("bottom")
ax.set_ylabel("실제", fontsize=11, color="#555555")
fig.text(0.015, 0.95, "처음 보는 핵형도 (판정 모델 v6)", fontsize=14, fontweight="bold", va="top")
fig.text(0.015, 0.84, "양성 100% · 정상 100%", fontsize=11.5, color="#555555", va="top")

# right: metaphase judgment
ax = fig.add_axes([0.40, 0.2, 0.58, 0.56])
cats = ["가상 t(9;22) → 「의심」", "정상 → 「기준 미초과」", "가짜 절단 → 「기준 미초과」"]
hand = [(49, 54), (55, 57), (53, 54)]
ai = [(40, 44), (37, 42), (38, 41)]
w = 0.36
for off, data, col, lab in ((-1, hand, BLUE, "사람이 그린 상자 95.2%"),
                            (1, ai, ORANGE, "AI가 찾은 상자 90.6%")):
    xs = [i + off * (w / 2 + 0.01) for i in range(3)]
    ax.bar(xs, [a / b * 100 for a, b in data], w, color=col, label=lab)
    for xi, (a, b) in zip(xs, data):
        ax.text(xi, a / b * 100 + 2, f"{a / b * 100:.1f}%", ha="center", fontsize=11)
ax.set_xticks(range(3), cats, fontsize=11.5)
ax.set_ylim(0, 118)
ax.set_yticks([0, 50, 100], ["0", "50", "100%"], fontsize=10.5)
ax.tick_params(axis="x", length=0)
ax.grid(axis="y", color="#EEEEEE"); ax.set_axisbelow(True)
ax.legend(loc="upper right", frameon=False, fontsize=11, ncol=2, bbox_to_anchor=(1.0, 1.45))
fig.text(0.37, 0.95, "중기세포 판정 (탐색 단계)", fontsize=14, fontweight="bold", va="top")
fig.text(0.37, 0.84, "양성은 모두 가상 전좌 · 가짜 절단 = 잘랐다 제자리에 붙인 사진", fontsize=11, color="#555555", va="top")
fig.savefig(OUT / "fig9_panel_results_pct.png", facecolor="white")
print("saved")
