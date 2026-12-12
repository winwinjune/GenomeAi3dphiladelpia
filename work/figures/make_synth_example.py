"""Concept figure: normal TVG chr9/chr22 pieces -> synthetic t(9;22) (Claude, 2026-12-02).

Uses ph_synth_v1 split/join with the mean cut fractions (9q tip 5.6 %, 22 keeps 46 %). Illustration only.
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent / "work"))
import ph_synth_v1 as ps  # noqa: E402

font_manager.fontManager.addfont("C:/Windows/Fonts/malgun.ttf")
font_manager.fontManager.addfont("C:/Windows/Fonts/malgunbd.ttf")
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False})

index = int(sys.argv[1]) if len(sys.argv) > 1 else 0
cases = ps.load_bank("val")
pieces = cases[index]["pieces"]
pieces = [ps._trim(*p) for p in pieces]
tip, keep = ps.CUT9_TIP[0], ps.CUT22_KEEP[0]
a9, b9 = ps._split(pieces[0], 1 - tip)
a22, b22 = ps._split(pieces[2], keep)
der9, der22 = ps._join(a9, b22), ps._join(a22, b9)

normal = [("9", pieces[0], 1 - tip), ("9", pieces[1], None), ("22", pieces[2], keep), ("22", pieces[3], None)]
synth = [("der(9)", der9, None), ("9", pieces[1], None), ("der(22)", der22, None), ("22", pieces[3], None)]
scale = max(p[0].shape[0] for _, p, _ in normal + synth)

fig = plt.figure(figsize=(12, 5.2), dpi=220)
fig.text(0.02, 0.95, "가상 t(9;22) 만들기", fontsize=19, fontweight="bold", va="top")
fig.text(0.02, 0.875, "공개 정상 염색체를 유전자 위치(ABL1 · BCR)에서 잘라 서로 바꿔 붙인다", fontsize=12.5, color="#555555", va="top")


def draw(row, x0, title):
    fig.text(x0 + 0.2, 0.77, title, fontsize=14, fontweight="bold", ha="center")
    for k, (name, (g, m), cut) in enumerate(row):
        ax = fig.add_axes([x0 + k * 0.1, 0.12, 0.09, 0.6])
        img = np.where(m, g, 255)
        h, w = img.shape
        canvas = np.full((scale, max(w, 40)), 255, np.float32)
        canvas[:h, (canvas.shape[1] - w) // 2:(canvas.shape[1] - w) // 2 + w] = img
        ax.imshow(canvas, cmap="gray", vmin=0, vmax=255, aspect="equal")
        if cut is not None:
            rows = np.nonzero(m.any(1))[0]
            y = rows[0] + (rows[-1] - rows[0] + 1) * cut
            ax.axhline(y, color="#E5484D", lw=2, ls="--")
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        color = "#C2410C" if name.startswith("der") else "#222222"
        ax.set_title(name, fontsize=13, color=color, fontweight="bold" if name.startswith("der") else "normal", y=-0.12)


draw(normal, 0.03, "정상 (공개 TVG 사진)")
draw(synth, 0.56, "가상 t(9;22)")
fig.patches.append(matplotlib.patches.FancyArrowPatch((0.455, 0.45), (0.545, 0.45), transform=fig.transFigure,
                                                      arrowstyle="-|>", mutation_scale=28, color="#555555", lw=2.5))
fig.text(0.5, 0.52, "자르고\n바꿔 붙이기", ha="center", fontsize=11.5, color="#555555")
fig.text(0.02, 0.025, "빨간 점선 = 절단 위치 (9번 끝 약 5.6% · 22번 위쪽 약 46%만 남김, GRCh38 기준). "
         "대조군: 같은 자리를 잘랐다 제자리에 붙인 사진.", fontsize=10, color="#555555")
fig.savefig(OUT / "fig7_synthetic_example.png", facecolor="white")
print("saved", cases[index]["name"])
