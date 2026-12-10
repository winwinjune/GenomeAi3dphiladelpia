"""Generate the layered SCOPE architecture SVG (white background)."""
import sys
from xml.sax.saxutils import escape as esc

OUT = sys.argv[1]
W, H = 1800, 1175
parts = []
add = parts.append

COL = {  # row: (light fill, strong, dark text)
    1: ("#EFF6FF", "#3B82F6", "#1D4ED8"),
    2: ("#ECFEFF", "#0891B2", "#0E7490"),
    3: ("#F3F4F6", "#6B7280", "#374151"),
    4: ("#F5F3FF", "#7C3AED", "#5B21B6"),
    5: ("#FFFBEB", "#D97706", "#B45309"),
    6: ("#F0FDF4", "#16A34A", "#15803D"),
}
ROWS = {1: (80, 130), 2: (230, 150), 3: (400, 130), 4: (550, 200), 5: (770, 140), 6: (930, 150)}
LABELS = {1: ("1. 사용자 계층", ""), 2: ("2. 웹 UI 계층", "(브라우저)"), 3: ("3. 로컬 서버 계층", "(같은 PC)"),
          4: ("4. AI 분석 계층", "(GPU)"), 5: ("5. 로컬 리소스 계층", "(파일)"), 6: ("6. 학습 계층", "(오프라인, 미리 실행)")}
ARROW = {"B": "#2563EB", "G": "#16A34A", "O": "#EA580C", "P": "#7C3AED", "K": "#6B7280"}


def text(x, y, s, size=12.5, weight=400, fill="#374151", anchor="start", mono=False):
    fam = ' font-family="Consolas, monospace"' if mono else ""
    add(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{fill}" text-anchor="{anchor}"{fam}>{esc(s)}</text>')


def box(row, x, y, w, h, title, lines, hl=False, mono_title=False):
    _, strong, dark = COL[row]
    if hl:
        add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="#FFF7ED" stroke="#EA580C" stroke-width="2.5"/>')
        dark = "#C2410C"
    else:
        add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="#FFFFFF" stroke="{strong}" stroke-width="1.5"/>')
    text(x + w / 2, y + 26, title, 14.5 if not mono_title else 14, 700, dark, "middle", mono_title)
    for i, line in enumerate(lines):
        text(x + 14, y + 50 + i * 19, line)


def arrow(d, c, dashed=False):
    dash = ' stroke-dasharray="6 5"' if dashed else ""
    add(f'<path d="{d}" fill="none" stroke="{ARROW[c]}" stroke-width="2.2"{dash} marker-end="url(#a{c})"/>')


add(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
    'font-family="\'Malgun Gothic\',\'Apple SD Gothic Neo\',sans-serif">')
add("<defs>")
for c, col in ARROW.items():
    add(f'<marker id="a{c}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
        f'<path d="M0,0 L10,5 L0,10 z" fill="{col}"/></marker>')
add("</defs>")
add(f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>')
text(30, 50, "SCOPE 시스템 아키텍처", 28, 700, "#111827")
text(370, 50, "사진 한 장 → 9번·22번 찾기 → t(9;22) 판정 → 3D 보기 · 연구·교육용 시제품", 15, 400, "#4B5563")

# rows + labels
for r, (y, h) in ROWS.items():
    light, strong, dark = COL[r]
    add(f'<rect x="20" y="{y}" width="1440" height="{h}" rx="12" fill="{light}" stroke="{strong}" stroke-width="1.2" stroke-opacity="0.6"/>')
    add(f'<rect x="30" y="{y+10}" width="172" height="{h-20}" rx="8" fill="{strong}" fill-opacity="0.12" stroke="{strong}" stroke-width="1.2"/>')
    t, sub = LABELS[r]
    cy = y + h / 2
    text(116, cy + (0 if sub else 6), t, 15.5, 700, dark, "middle")
    if sub:
        text(116, cy + 22, sub, 12.5, 400, dark, "middle")

# row 1
box(1, 225, 95, 280, 100, "사용자", ["연구자 · 학생 · 교수님", "웹 브라우저로 접속"])
box(1, 535, 95, 340, 100, "입력", ["· 핵형도 또는 중기세포 사진 업로드", "· 사진 종류 선택 · 상자·윤곽 수정"])
box(1, 905, 95, 540, 100, "출력", ["· t(9;22) 판정: 의심 / 기준 미초과 / 보류",
                                   "· 점수 · 기준과의 차이 · 검증 성적 · 사진 기반 3D 모형"])

X6 = [225, 431, 637, 843, 1049, 1255]
r2 = [("업로드 화면", ["· 사진 파일 선택", "· 사진 종류 선택", "· 분석 시작"]),
      ("위치 확인", ["· AI가 찾은 상자", "· 핵형도 3D 보기", "· 상자 직접 수정"]),
      ("윤곽 편집", ["· 자동 윤곽 표시", "· 붓으로 고치기", "· 되돌리기 · 재분석"]),
      ("결과 카드", ["· t(9;22) 판정", "· 점수 · 기준 차이", "· 시험 성적 표시", "· 보조 지표는 작게"]),
      ("자세히 보기", ["· 염색체 클릭 확대", "· 밴드 진하기 그래프", "· 길이 · 면적 비율"]),
      ("3D 실습 탭", ["· 9번 · 22번 3D 모형", "· 회전 · 확대 · 정면", "· 짝과 모양 비교"])]
for x, (t, ls) in zip(X6, r2):
    box(2, x, 245, 190, 120, t, ls)

r3 = [("입력 검사", ["· 사진 크기 · 형식 확인", "· 같은 PC 요청만 허용"], False),
      ("위치 찾기 요청", ["9번·22번 위치만 찾음", "(판정은 아직 안 함)"], False),
      ("윤곽 분리 요청", ["상자 안 염색체를", "배경과 분리"], False),
      ("판정 요청", ["t(9;22) 판정 + 보조 지표", "작업을 하나씩 처리"], False),
      ("미리 불러오기", ["· 켤 때 AI 미리 준비", "· 첫 분석 23초 → 2.5초"], False),
      ("3D 모형 요청", ["선택한 염색체로", "3D 모형 만들기"], False)]
for x, (t, ls, mono) in zip(X6, r3):
    box(3, x, 415, 190, 100, t, ls, mono_title=mono)

r4 = [("핵형도 위치 찾기", ["· 표준 배열 순서 규칙", "· 인쇄된 번호 읽기 AI", "· 결과는 사람이 확인"], False),
      ("중기세포 검출기 v5", ["· 흩어진 사진에서", "  9번·22번 찾기 AI", "· 정상+가상 약 9천장", "· 4개 정확 70.7%", "  (가상 전좌 76.4%)"], False),
      ("윤곽 분리", ["· 밝기로 분리", "· 실패하면 분할 AI", "· 염색체 세워 정렬"], False),
      ("t(9;22) 판정 v6", ["· 모양 판정 AI", "· + 길이·면적 비교", "· 두 점수를 합쳐", "  기준을 넘으면 의심", "· 모델 지문 확인 후 실행", "· 중기세포는 탐색 단계"], True),
      ("보조 지표", ["· 이전 두 모델 결과", "· 대표 결과 아님", "· 기준 변경 없음"], False),
      ("3D 메시 생성", ["· 윤곽 · 밝기 → 표면", "· 9번 1개 · 22번 1개", "· 두께는 시각화"], False)]
for x, (t, ls, hl) in zip(X6, r4):
    box(4, x, 565, 190, 170, t, ls, hl=hl)

X4 = [225, 535, 845, 1155]
r5 = [("학습된 AI 모델", ["· 위치 찾기 AI (검출기 v5)", "· 판정 AI · 길이 비교 모델", "· 윤곽 분할 AI · 번호 읽기 AI"]),
      ("잠금 기록", ["· 모델 · 프로그램 지문 기록", "· 시험 전에 잠금", "· 다르면 실행 거부"]),
      ("판정 기준 · 시험 기록", ["· 판정 기준 고정", "· 결과 보고 바꾸지 않음", "· 시험 결과 보관"]),
      ("웹 화면 파일", ["· 업로드 화면 · 결과 화면", "· 3D 화면 · 디자인", "· 서버가 브라우저로 전달"])]
for x, (t, ls) in zip(X4, r5):
    box(5, x, 785, 290, 110, t, ls)

X5 = [225, 473, 721, 969, 1217]
r6 = [("공개 데이터", ["· TVG 중기세포 5,000장", "· CC BY-SA 4.0", "· 병원 자료 없음"]),
      ("가상 t(9;22) 생성", ["· BCR · ABL1 자리 절단", "· 서로 바꿔 붙임", "· 가짜 절단 음성 포함"]),
      ("학습", ["· 판정 AI · 길이 비교", "· 위치 찾기 AI (약 9천장)", "· 검증 사진으로만 선택"]),
      ("실제 사진 미세조정", ["· 논문 그림 112건", "· v6 규칙 고정 · 잠금"]),
      ("잠금 후 1회 시험", ["· 핵형도 100%", "· 누적 96.3% (v3)", "· 중기세포 95.2%"])]
for x, (t, ls) in zip(X5, r6):
    box(6, x, 950, 228, 115, t, ls)
for x in (453, 701, 949, 1197):
    arrow(f"M{x},1007 H{x+18}", "K")

# arrows: input (blue)
arrow("M600,195 V213 H320 V243", "B")
arrow("M732,195 V243", "B")
for x in (320, 526, 732):
    arrow(f"M{x},365 V413", "B")
# judgment (orange): request down, result up
arrow("M928,365 V413", "O")
arrow("M948,415 V367", "O")
arrow("M938,245 V197", "O")
arrow("M928,515 V563", "O")
arrow("M948,565 V517", "O")
arrow("M1010,515 V540 H1144 V563", "O")
# 3D (purple)
arrow("M1350,245 V197", "P")
arrow("M1340,365 V413", "P")
arrow("M1360,415 V367", "P")
arrow("M1340,515 V563", "P")
arrow("M1360,565 V517", "P")
# AI internal (green)
arrow("M526,515 V563", "G")
arrow("M480,515 V540 H320 V563", "G")
arrow("M732,515 V563", "G")
arrow("M827,650 H841", "G")
# supply (gray dashed)
arrow("M370,785 V737", "K", True)
arrow("M680,785 V758 H900 V737", "K", True)
arrow("M990,785 V737", "K", True)
arrow("M835,950 V925 H400 V897", "K", True)
arrow("M1083,950 V915 H700 V897", "K", True)
text(1100, 762, "가중치 · 기준 공급", 12, 400, "#4B5563")
text(1100, 922, "학습 결과 저장", 12, 400, "#4B5563")

# right panel
add('<rect x="1478" y="80" width="300" height="1000" rx="12" fill="#F8FAFC" stroke="#0F766E" stroke-width="2"/>')
text(1628, 125, "로컬 처리", 22, 700, "#0F766E", "middle")
text(1628, 152, "외부 서버 사용 없음", 15, 700, "#0F766E", "middle")
add('<line x1="1500" y1="172" x2="1756" y2="172" stroke="#99F6E4" stroke-width="1.5"/>')
notes = [["모든 분석은 같은 PC의", "GPU에서 실행"],
         ["사진을 외부 서버로", "보내지 않음"],
         ["모델 지문을 잠금 기록과", "비교해 다르면 실행 거부"],
         ["AI가 찾은 위치는", "사람이 확인한 뒤 판정"],
         ["판정은 세 가지:", "의심 / 기준 미초과 / 보류", "(확률이 아님)"],
         ["기준은 잠근 뒤", "한 번만 채점,", "결과 보고 바꾸지 않음"],
         ["중기세포 양성은", "가상 전좌로만 시험"],
         ["연구 · 교육용 시제품", "진단 도구 아님"]]
y = 210
for n in notes:
    text(1500, y, "•", 14, 700, "#0F766E")
    for i, line in enumerate(n):
        text(1516, y + i * 21, line, 14, 400, "#1F2937")
    y += len(n) * 21 + 26

# legend
add('<rect x="20" y="1100" width="1758" height="56" rx="10" fill="#FFFFFF" stroke="#D1D5DB" stroke-width="1.2"/>')
text(45, 1134, "범례", 16, 700, "#111827")
items = [("B", False, "입력 흐름"), ("G", False, "AI 분석 흐름"), ("O", False, "판정 흐름 (↓요청 · ↑결과)"),
         ("P", False, "3D 흐름"), ("K", True, "가중치 · 기준 공급")]
lx = 130
for c, dashed, label in items:
    arrow(f"M{lx},1129 H{lx+50}", c, dashed)
    text(lx + 62, 1134, label, 14, 400, "#1F2937")
    lx += 62 + len(label) * 13 + 60
text(1460, 1134, "주황 테두리 = 핵심 판정 모듈", 14, 400, "#C2410C")
add("</svg>")
open(OUT, "w", encoding="utf-8").write("\n".join(parts))
print("wrote", OUT)
