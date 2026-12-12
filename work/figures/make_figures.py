"""SCOPE presentation charts. Every number comes from handoffs/claude-ai.md (Claude, 2026-12-02)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

OUT = Path(__file__).resolve().parent
font_manager.fontManager.addfont("C:/Windows/Fonts/malgun.ttf")
font_manager.fontManager.addfont("C:/Windows/Fonts/malgunbd.ttf")
plt.rcParams.update({
    "font.family": "Malgun Gothic", "axes.unicode_minus": False,
    "axes.edgecolor": "#BDBDBD", "axes.labelcolor": "#666666",
    "xtick.color": "#666666", "ytick.color": "#191919", "text.color": "#191919",
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "#FFFFFF", "axes.facecolor": "#FFFFFF", "savefig.dpi": 200,
})
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9E9E9E"
INK2 = "#666666"


def finish(fig, ax, title, sub, note, name, grid="y"):
    fig.text(0.03, 0.95, title, fontsize=17, fontweight="bold", va="top")
    fig.text(0.03, 0.885, sub, fontsize=11.5, color=INK2, va="top")
    if note:
        fig.text(0.03, 0.03, note, fontsize=9.5, color=INK2, va="bottom")
    ax.grid(axis=grid, color="#EEEEEE", linewidth=0.8)
    ax.set_axisbelow(True)
    fig.savefig(OUT / name)
    plt.close(fig)
    print("saved", name)


def hbar(ax, labels, values, colors, texts, xmax=100):
    y = range(len(labels))[::-1]
    ax.barh(list(y), values, color=colors, height=0.56, edgecolor="white", linewidth=2)
    for yi, v, t in zip(y, values, texts):
        ax.text(v + xmax * 0.012, yi, t, va="center", fontsize=11.5, color="#191919")
    ax.set_yticks(list(y), labels, fontsize=11.5)
    ax.set_xlim(0, xmax * 1.22)
    if xmax == 100:
        ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.tick_params(axis="y", length=0)


# 1. karyogram unseen tests
fig, ax = plt.subplots(figsize=(10, 5.2))
fig.subplots_adjust(left=0.27, right=0.97, top=0.78, bottom=0.16)
labels = ["1차 시험 (규칙 v3)", "2차 시험 (규칙 v3)", "3차 시험 (규칙 v3)", "3차 시험 (규칙 v6, 현재)", "v3 누적 (1+2+3차)"]
vals = [100, 30 / 33 * 100, 100, 100, 78 / 81 * 100]
texts = ["26/26  100%", "30/33  90.9%", "22/22  100%", "22/22  100%", "78/81  96.3%"]
hbar(ax, labels, vals, [BLUE, BLUE, BLUE, ORANGE, GRAY], texts)
ax.set_xlabel("정답률 (%)")
finish(fig, ax, "핵형도 t(9;22) 판정: 처음 보는 사진 시험",
       "기준을 잠근 뒤 한 번만 채점 · 논문 그림 핵형도",
       "v6 시험 22장: 양성 9/9 · 정상 13/13, 95% 신뢰 하한 84.6%. 마스크 품질 검사를 통과한 사진만 포함.", "fig1_karyogram_tests.png", "x")

# 2. judgment model progress
fig, ax = plt.subplots(figsize=(10, 5.2))
fig.subplots_adjust(left=0.08, right=0.97, top=0.78, bottom=0.2)
stages = ["v1\n가상 전좌만 학습", "v2\n+ 길이·면적 비교", "v3\n+ 윤곽 오류 대비", "v6 (현재)\n+ 실제 사진 미세조정"]
vals = [67.9, 84.0, 100, 100]
texts = ["67.9%\n(실제 28건)", "84%\n(21/25)", "100%\n(26/26)", "100%\n(22/22)"]
bars = ax.bar(range(4), vals, color=[GRAY, GRAY, BLUE, ORANGE], width=0.55, edgecolor="white", linewidth=2)
for i, (v, t) in enumerate(zip(vals, texts)):
    ax.text(i, v + 2, t, ha="center", va="bottom", fontsize=11.5)
ax.set_xticks(range(4), stages, fontsize=11)
ax.set_ylim(0, 125)
ax.set_yticks([0, 25, 50, 75, 100])
ax.set_ylabel("실제 사진 정답률 (%)")
ax.tick_params(axis="x", length=0)
finish(fig, ax, "판정 모델 발전 과정",
       "합성만으로 학습한 v1에서 실제 사진 미세조정 v6까지",
       "단계마다 시험 사진 묶음이 다르다(각각 그 시점에 처음 보는 사진). 동일한 사진으로 비교한 값이 아니다.", "fig2_model_progress.png")

# 3. detector versions
fig, ax = plt.subplots(figsize=(10, 5.2))
fig.subplots_adjust(left=0.08, right=0.97, top=0.74, bottom=0.2)
vers = ["v1\n정상만 학습", "v2b\n+ 가상 전좌", "v3", "v4\n입력 크기 키움", "v5 (현재)\n전체 데이터"]
normal = [16 / 58, 16 / 58, 18 / 58, 33 / 58, 41 / 58]
synth = [3 / 55, 11 / 55, 16 / 55, 35 / 55, 42 / 55]
x = range(5)
w = 0.36
ax.bar([i - w / 2 - 0.01 for i in x], [v * 100 for v in normal], w, color=BLUE, label="정상 중기세포 (58장)")
ax.bar([i + w / 2 + 0.01 for i in x], [v * 100 for v in synth], w, color=ORANGE, label="가상 t(9;22) 중기세포 (55장)")
for i in (0, 4):
    ax.text(i - w / 2, normal[i] * 100 + 1.5, f"{round(normal[i]*58)}/58", ha="center", fontsize=10)
    ax.text(i + w / 2, synth[i] * 100 + 1.5, f"{round(synth[i]*55)}/55", ha="center", fontsize=10)
ax.set_xticks(list(x), vers, fontsize=11)
ax.set_ylim(0, 100)
ax.set_ylabel("4개를 정확히 찾은 사진 (%)")
ax.tick_params(axis="x", length=0)
ax.legend(loc="upper left", frameon=False, fontsize=11, ncol=2, bbox_to_anchor=(0, 1.13))
finish(fig, ax, "중기세포 9번·22번 위치 찾기 AI: 버전별 성능",
       "9번 2개 · 22번 2개, 모두 4개를 정확히 찾은 비율 · 동일한 시험 사진",
       "v1~v4는 학습 사진 일부가 시험 사진과 동일한 사례였다(v5에서 제외). 가상 전좌 시험도 합성 사진이다.", "fig3_detector_versions.png")

# 4. metaphase judgment
fig, ax = plt.subplots(figsize=(10, 5.2))
fig.subplots_adjust(left=0.08, right=0.97, top=0.74, bottom=0.17)
cats = ["가상 t(9;22)\n→ 「의심」", "정상\n→ 「기준 미초과」", "가짜 절단\n→ 「기준 미초과」"]
hand = [(49, 54), (55, 57), (53, 54)]
ai = [(40, 44), (37, 42), (38, 41)]
for off, data, col, lab in ((-1, hand, BLUE, "사람이 그린 상자 (157/165 = 95.2%)"),
                            (1, ai, ORANGE, "AI가 찾은 상자 (115/127 = 90.6%)")):
    xs = [i + off * (w / 2 + 0.01) for i in range(3)]
    ax.bar(xs, [a / b * 100 for a, b in data], w, color=col, label=lab)
    for xi, (a, b) in zip(xs, data):
        ax.text(xi, a / b * 100 + 1.2, f"{a}/{b}", ha="center", fontsize=10.5)
ax.set_xticks(range(3), cats, fontsize=11)
ax.set_ylim(0, 112)
ax.set_yticks([0, 25, 50, 75, 100])
ax.set_ylabel("올바른 판정 (%)")
ax.tick_params(axis="x", length=0)
ax.legend(loc="upper left", frameon=False, fontsize=11, ncol=2, bbox_to_anchor=(0, 1.13))
finish(fig, ax, "중기세포 사진 t(9;22) 판정 (탐색 단계)",
       "판정 기준은 핵형도와 동일한 값을 그대로 사용 · 시험 사진 1회 채점",
       "양성은 모두 가상 전좌다(실제 환자 중기세포 시험 없음). 가짜 절단 = 동일한 자리를 잘랐다 제자리에 붙인 사진.", "fig4_metaphase_judgment.png")

# 5. data scale
fig, ax = plt.subplots(figsize=(10, 5.6))
fig.subplots_adjust(left=0.33, right=0.95, top=0.74, bottom=0.15)
rows = [("위치 찾기 AI 학습 사진", 8948, BLUE, "8,948장"),
        ("공개 원천 데이터 (TVG)", 5000, BLUE, "5,000장"),
        ("판정 AI 미세조정 실제 사진", 112, BLUE, "112건"),
        ("위치 찾기 AI 시험", 169, ORANGE, "169장"),
        ("중기세포 판정 시험", 165, ORANGE, "165장"),
        ("핵형도 처음 보는 시험 (누적)", 81, ORANGE, "81장")]
y = list(range(len(rows)))[::-1]
ax.barh(y, [r[1] for r in rows], color=[r[2] for r in rows], height=0.56, edgecolor="white", linewidth=2)
for yi, r in zip(y, rows):
    ax.text(r[1] * 1.12, yi, r[3], va="center", fontsize=11.5)
ax.set_xscale("log")
ax.set_xlim(30, 40000)
ax.set_xticks([100, 1000, 10000], ["100", "1,000", "10,000"])
ax.minorticks_off()
ax.set_yticks(y, [r[0] for r in rows], fontsize=11.5)
ax.tick_params(axis="y", length=0)
ax.set_xlabel("사진 수 (로그 눈금)")
fig.text(0.33, 0.77, "■ 학습", color=BLUE, fontsize=11)
fig.text(0.42, 0.77, "■ 시험", color=ORANGE, fontsize=11)
finish(fig, ax, "사용한 데이터 규모",
       "병원 자료 없이 공개 데이터와 논문 그림만 사용",
       "위치 찾기 AI 학습 = 정상 4,561 + 가상 t(9;22) 4,387. 시험 사진은 학습에 쓰지 않았다.", "fig5_data_scale.png", "x")

# 6. speed
fig, ax = plt.subplots(figsize=(10, 4.6))
fig.subplots_adjust(left=0.3, right=0.95, top=0.76, bottom=0.17)
labels = ["서버 켠 뒤 첫 분석 (개선 전)", "서버 켠 뒤 첫 분석 (개선 후)", "위치 찾기", "판정까지 전체", "3D 모형 만들기"]
vals = [23, 2.5, 1, 3, 4]
hbar(ax, labels, vals, [GRAY, ORANGE, BLUE, BLUE, BLUE], ["23초", "2.5초", "약 1초", "약 3초", "약 4초"], xmax=23)
ax.set_xlabel("걸린 시간 (초)")
finish(fig, ax, "처리 속도 (시연 리허설 측정)",
       "한 대의 PC GPU에서 실행 · 2026-12-02 측정",
       "서버를 켤 때 AI를 미리 준비하도록 바꿔 첫 분석 대기를 없앴다.", "fig6_speed.png", "x")
