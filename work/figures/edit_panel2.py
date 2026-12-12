"""Second pass: restyle the SCOPE panel toward the example (tables, result figure, <...> captions).
Works on panel_y (unpacked SCOPE-panel-final_수정.pptx). Claude, 2026-12-02."""
import re
import shutil
from pathlib import Path

from PIL import Image

D = Path(__file__).resolve().parent / "panel_y"
FIG = Path(r"C:\Users\sdfg0\Documents\Codex\2026-11-04\rmw\figures")
CM = 360000
slide_p = D / "ppt/slides/slide1.xml"
rels_p = D / "ppt/slides/_rels/slide1.xml.rels"
x = slide_p.read_text(encoding="utf8")
rels = rels_p.read_text(encoding="utf8")
FONT = '<a:latin typeface="맑은 고딕"/><a:ea typeface="맑은 고딕"/>'


def remove_shape(shape_id):
    global x
    pat = r'<p:(sp|pic)><p:nv(?:Sp|Pic)Pr><p:cNvPr id="%s" .*?</p:\1>' % shape_id
    x, n = re.subn(pat, "", x, count=1, flags=re.S)
    assert n == 1, shape_id


def set_xfrm(shape_id, xcm=None, ycm=None, wcm=None, hcm=None):
    global x
    m = re.search(r'<p:cNvPr id="%s" .*?<a:off x="(\d+)" y="(\d+)"/><a:ext cx="(\d+)" cy="(\d+)"/>' % shape_id, x, re.S)
    old = m.group(0)
    vals = [m.group(k) for k in range(1, 5)]
    for k, v in enumerate((xcm, ycm, wcm, hcm)):
        if v is not None:
            vals[k] = str(int(v * CM))
    new = old[: old.rfind("<a:off")] + f'<a:off x="{vals[0]}" y="{vals[1]}"/><a:ext cx="{vals[2]}" cy="{vals[3]}"/>'
    x = x.replace(old, new)


# drop the first-pass additions in the results box and the two bullet boxes of 전처리
for sid in ["3001", "3002", "3003", "3004", "3005", "3006", "3007", "3008", "2101", "2102"]:
    remove_shape(sid)
rels = re.sub(r'<Relationship Id="rId10[5-7]"[^>]*/>', "", rels)
for k in (5, 6, 7):
    (D / f"ppt/media/image{k}.png").unlink()

next_id = [3100]


def nid():
    next_id[0] += 1
    return next_id[0]


def run(text, sz, bold=False, color="1F2937"):
    return (f'<a:r><a:rPr lang="ko-KR" altLang="en-US" sz="{sz}" b="{1 if bold else 0}" dirty="0">'
            f'<a:solidFill><a:srgbClr val="{color}"/></a:solidFill>{FONT}</a:rPr><a:t>{text}</a:t></a:r>')


def textbox(xcm, ycm, wcm, hcm, paras, algn="ctr"):
    i = nid()
    body = "".join(f'<a:p><a:pPr algn="{algn}"/>{p}</a:p>' for p in paras)
    return (f'<p:sp><p:nvSpPr><p:cNvPr id="{i}" name="글상자 {i}"/><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr>'
            f'<p:spPr><a:xfrm><a:off x="{int(xcm*CM)}" y="{int(ycm*CM)}"/><a:ext cx="{int(wcm*CM)}" cy="{int(hcm*CM)}"/></a:xfrm>'
            '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:noFill/></p:spPr>'
            '<p:txBody><a:bodyPr wrap="square" lIns="0" tIns="0" rIns="0" bIns="0"><a:noAutofit/></a:bodyPr><a:lstStyle/>'
            f'{body}</p:txBody></p:sp>')


def caption(xcm, ycm, wcm, text, note=None):
    paras = [run(f"&lt;{text}&gt;", 2200, True)]
    if note:
        paras.append(run(note, 1700, False, "4B5563"))
    return textbox(xcm, ycm, wcm, 1.0 if not note else 1.8, paras)


def pic(src, xcm, ycm, wcm, descr):
    global rels
    k = next_id[0]
    name = f"panel2_{k}.png"
    shutil.copy(src, D / "ppt/media" / name)
    rid = f"rId{k}"
    rels = rels.replace("</Relationships>", f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="../media/{name}"/></Relationships>')
    w, h = Image.open(src).size
    hcm = wcm * h / w
    i = nid()
    return (f'<p:pic><p:nvPicPr><p:cNvPr id="{i}" name="{descr}" descr="{descr}"/><p:cNvPicPr><a:picLocks noChangeAspect="1"/></p:cNvPicPr><p:nvPr/></p:nvPicPr>'
            f'<p:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></p:blipFill>'
            f'<p:spPr><a:xfrm><a:off x="{int(xcm*CM)}" y="{int(ycm*CM)}"/><a:ext cx="{int(wcm*CM)}" cy="{int(hcm*CM)}"/></a:xfrm>'
            '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:ln w="9525"><a:solidFill><a:srgbClr val="D1D5DB"/></a:solidFill></a:ln></p:spPr></p:pic>'), hcm


LINE = '<a:solidFill><a:srgbClr val="9DB8DC"/></a:solidFill>'


def cell(lines, header, sz):
    paras = "".join(f'<a:p><a:pPr algn="ctr"/>{run(t, sz, header or b, "1F2937")}</a:p>'
                    for t, b in [(l[1:], True) if l.startswith("*") else (l, False) for l in lines])
    fill = "DDEBF7" if header else "FFFFFF"
    borders = "".join(f'<a:{s} w="12700">{LINE}</a:{s}>' for s in ("lnL", "lnR", "lnT", "lnB"))
    return (f'<a:tc><a:txBody><a:bodyPr/><a:lstStyle/>{paras}</a:txBody>'
            f'<a:tcPr marL="72000" marR="72000" marT="54000" marB="54000" anchor="ctr">{borders}'
            f'<a:solidFill><a:srgbClr val="{fill}"/></a:solidFill></a:tcPr></a:tc>')


def table(xcm, ycm, widths, rows, heights, sz=2000, name="표"):
    i = nid()
    grid = "".join(f'<a:gridCol w="{int(w*CM)}"/>' for w in widths)
    trs = "".join(f'<a:tr h="{int(h*CM)}">' + "".join(cell(c if isinstance(c, list) else [c], r == 0, sz + (100 if r == 0 else 0)) for c in row) + "</a:tr>"
                  for r, (row, h) in enumerate(zip(rows, heights)))
    return (f'<p:graphicFrame><p:nvGraphicFramePr><p:cNvPr id="{i}" name="{name}"/><p:cNvGraphicFramePr><a:graphicFrameLocks noGrp="1"/></p:cNvGraphicFramePr><p:nvPr/></p:nvGraphicFramePr>'
            f'<p:xfrm><a:off x="{int(xcm*CM)}" y="{int(ycm*CM)}"/><a:ext cx="{int(sum(widths)*CM)}" cy="{int(sum(heights)*CM)}"/></p:xfrm>'
            '<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/table">'
            f'<a:tbl><a:tblPr firstRow="1"/><a:tblGrid>{grid}</a:tblGrid>{trs}</a:tbl></a:graphicData></a:graphic></p:graphicFrame>')


new = []
L, W = 2.9, 33.6   # 전처리 box content column

# --- 전처리 및 모델 학습 ---
y = 70.4
new.append(table(L, y, [8.4] * 4,
                 [["핵형도", "중기세포", "윤곽 분리", "사용자 확인"],
                  [["배열 순서·인쇄", "번호로 9·22번", "후보 찾기"], ["위치 찾기 AI(v5)로", "9·22번", "후보 찾기"],
                   ["배경을 지우고", "염색체를 세워", "정렬"], ["후보 위치·윤곽을", "고친 뒤", "다시 분석"]]],
                 [1.4, 4.3], name="입력 이미지 전처리 표"))
y += 5.7 + 0.25
new.append(caption(L, y, W, "입력 이미지 전처리"))
y += 1.7
new.append(table(L, y, [11.2] * 3,
                 [["위치 찾기 AI 학습", "판정 AI 미세조정", "시험 (학습에 안 씀)"],
                  [["*8,948장", "정상 4,561", "+ 가상 t(9;22) 4,387"], ["*112건", "논문 그림 핵형도", "(실제 환자 사진)"],
                   ["*핵형도 22장", "중기세포 165장", "기준 고정 후 1회 채점"]]],
                 [1.4, 4.3], name="학습 데이터 구성 표"))
y += 5.7 + 0.25
new.append(caption(L, y, W, "학습·시험 데이터 구성 (병원 자료 없음)"))
y += 1.7
p, h = pic(FIG / "fig7_synthetic_example.png", L, y, W, "가상 t(9;22) 만들기")
new.append(p)
y += h + 0.2
new.append(caption(L, y, W, "공개 정상 사진으로 가상 전좌 만들기"))
y += 1.7
new.append(table(L, y, [5.6, 15.4, 12.6],
                 [["단계", "학습·방법", "결과 (그때 처음 보는 사진)"],
                  ["v1", "가상 전좌만 학습", "실제 사진 67.9% (28건)"],
                  ["v2", "+ 길이·면적 비교", "84% (21/25)"],
                  ["v3", "+ 윤곽 오류 대비", "100% (26/26)"],
                  ["*v6 (현재)", "*+ 논문 그림 112건 미세조정", "*100% (22/22)"]],
                 [1.45, 1.45, 1.45, 1.45, 1.45], name="모델 개발 단계 표"))
y += 7.25 + 0.25
new.append(caption(L, y, W, "판정 모델 개발 단계", "단계마다 시험 사진 묶음이 다르다 · 기준을 고정한 뒤 1회 평가 [4]"))

# --- 시스템 아키텍처: shrink a little to make room for the caption ---
set_xfrm("2100", 41.7, 45.0, 45.4, 45.4 * 30.7 / 47.0)
new.append(caption(41.5, 45.0 + 45.4 * 30.7 / 47.0 + 0.1, 46.6, "시스템 아키텍처"))

# --- 개발결과 ---
R, RW = 41.5, 45.6
set_xfrm("2103", R, 79.6, RW, 2.0)
ny = 82.0
cw, gap = 14.6, 0.9
for k, (big, l1, l2) in enumerate([("22/22", "처음 보는 핵형도 (v6)", "95% 신뢰 하한 84.6% [4]"),
                                    ("78/81", "이전 규칙 누적 96.3%", "핵형도 3회 시험 [4]"),
                                    ("95.2%", "중기세포 157/165", "AI 위치 90.6% · 양성은 가상 [4]")]):
    i = nid()
    new.append(f'<p:sp><p:nvSpPr><p:cNvPr id="{i}" name="결과 카드 {i}"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>'
               f'<p:spPr><a:xfrm><a:off x="{int((R + k*(cw+gap))*CM)}" y="{int(ny*CM)}"/><a:ext cx="{int(cw*CM)}" cy="{int(4.8*CM)}"/></a:xfrm>'
               '<a:prstGeom prst="roundRect"><a:avLst><a:gd name="adj" fmla="val 10000"/></a:avLst></a:prstGeom>'
               '<a:solidFill><a:srgbClr val="EEF4FB"/></a:solidFill><a:ln w="28575"><a:solidFill><a:srgbClr val="2E75B6"/></a:solidFill></a:ln></p:spPr>'
               '<p:txBody><a:bodyPr wrap="square" lIns="36000" tIns="18000" rIns="36000" bIns="18000" anchor="ctr"><a:noAutofit/></a:bodyPr><a:lstStyle/>'
               f'<a:p><a:pPr algn="ctr"/>{run(big, 5400, True, "FF0000")}</a:p>'
               f'<a:p><a:pPr algn="ctr"/>{run(l1, 2000, True)}</a:p>'
               f'<a:p><a:pPr algn="ctr"/>{run(l2, 1600, False, "4B5563")}</a:p></p:txBody></p:sp>')
ny += 4.8 + 0.4
p, h = pic(FIG / "fig8_panel_results.png", R + 1.3, ny, RW - 2.6, "판정 결과 그래프")
new.append(p)
ny += h + 0.1
new.append(caption(R, ny, RW, "판정 결과 (혼동 행렬 · 중기세포)"))
ny += 1.15
cwid = 16.5
hc = cwid * 327 / 1375
hcol = 2 * hc + 0.25
w3 = hcol * 1120 / 640
x0 = R + (RW - (cwid + 1.0 + w3)) / 2
p1, _ = pic(FIG / "site_result_card_normal.png", x0, ny, cwid, "사이트 결과 화면 (정상 예시)")
p0, _ = pic(FIG / "site_result_card.png", x0, ny + hc + 0.25, cwid, "사이트 결과 화면 (의심 예시)")
p2, _ = pic(FIG / "site_3d_model.png", x0 + cwid + 1.0, ny, w3, "사진 기반 3D 모형")
new += [p1, p0, p2]
ny += hcol + 0.05
new.append(caption(x0, ny, cwid, "UI 정상 / 의심 화면"))
new.append(caption(x0 + cwid + 1.0, ny, w3, "3D 모형"))
ny += 1.1
set_xfrm("2104", R, ny, RW, 1.2)
set_xfrm("2105", R, ny + 1.4, RW, 4.4)
print("results bottom (refs end) ~", round(ny + 1.4 + 4.2, 1), "cm; box ends 114.6; left end", round(y + 1.8, 1))

m = re.search(r'<p:sp><p:nvSpPr><p:cNvPr id="2104" .*?</p:sp>', x, re.S)
x = x.replace(m.group(0), m.group(0).replace('sz="2600"', 'sz="2200"'))
m = re.search(r'<p:sp><p:nvSpPr><p:cNvPr id="2105" .*?</p:sp>', x, re.S)
x = x.replace(m.group(0), m.group(0).replace('sz="2400"', 'sz="2100"'))
x = x.replace("</p:spTree>", "".join(new) + "</p:spTree>")
slide_p.write_text(x, encoding="utf8")
rels_p.write_text(rels, encoding="utf8")
ct = D / "[Content_Types].xml"
c = ct.read_text(encoding="utf8")
assert 'Extension="png"' in c
print("ok")
