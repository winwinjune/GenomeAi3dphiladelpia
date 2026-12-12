"""Panel edits 2026-12-05: new UI cards, percent-only numbers, medical 기대효과, non-code 해결방안."""
import copy, sys
from pathlib import Path
from PIL import Image
from pptx import Presentation
from pptx.util import Pt, Cm, Emu
from pptx.enum.text import MSO_ANCHOR

D = Path(__file__).parent / "panel_1205"
p = Presentation(D / "panel.pptx"); s = p.slides[0]

def find(sid, shapes=None):
    for sh in (shapes if shapes is not None else s.shapes):
        if sh.shape_id == sid: return sh
        if sh.shape_type == 6:
            r = find(sid, sh.shapes)
            if r: return r

def set_para(para, text):
    runs = para.runs
    runs[0].text = text
    for r in runs[1:]: r._r.getparent().remove(r._r)

# 해결방안
sol = find(1068).text_frame.paragraphs
for para, t in zip(sol, [
    "공개된 정상 염색체 사진의 9번·22번을 ABL1·BCR 위치에서 잘라 서로 바꿔 붙여, 병원 자료 없이 가상 t(9;22) 전좌 사진을 만든다.",
    "가상 전좌 사진과 논문 속 실제 환자 핵형도로 AI를 학습시켜, 사진 속 9·22번의 모양과 길이 비율로 전좌 의심 여부를 판정한다.",
    "판정 결과를 근거와 함께 보여 주고, 사진으로 만든 3D 모형으로 정상과 전좌 염색체의 형태 차이를 비교해 볼 수 있게 한다."]):
    set_para(para, t)

# 기대효과: title + one-line description, centered in each box
items = [(49, 26, "전좌 의심 사례 재검토 보조", "놓치기 쉬운 t(9;22) 의심 사례를 다시 확인"),
         (50, 41, "FISH·PCR 확인 검사 연계", "의심 사례를 확인 검사 검토에 참고"),
         (51, 45, "다른 희귀 전좌로 확장", "가상 전좌 방식으로 자료 없는 전좌도 학습"),
         (52, 47, "의료진·환자 교육", "3D 모형으로 전좌 원리를 쉽게 설명")]
for tid, bid, title, desc in items:
    tb, bg = find(tid), find(bid)
    tf = tb.text_frame
    first = tf.paragraphs[0]
    for extra in tf.paragraphs[1:]: extra._p.getparent().remove(extra._p)
    set_para(first, title)
    first.runs[0].font.size = Pt(40); first.runs[0].font.bold = True
    newp = copy.deepcopy(first._p); first._p.addnext(newp)
    second = tf.paragraphs[1]
    second.runs[0].text = desc; second.runs[0].font.size = Pt(24); second.runs[0].font.bold = False
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE; tf.word_wrap = True
    tb.top = bg.top + Cm(0.15); tb.height = bg.height - Cm(0.3)

# numbers: no n/N counts in text
t = find(3107).table
t.cell(0, 2).text_frame.paragraphs[0].runs[0].text = "정확도 (처음 보는 사진)"
for r, v in zip(range(1, 5), ["67.9%", "84%", "100%", "100%"]):
    set_para(t.cell(r, 2).text_frame.paragraphs[0], v)
c = find(3103).table.cell(1, 2).text_frame.paragraphs
set_para(c[0], "처음 보는 사진"); set_para(c[1], "핵형도 · 중기세포")

# pictures: replace keeping z-order, fit inside old frame, centered
def swap(sid, img, crop_bottom=0):
    old = find(sid); im = Image.open(img)
    if crop_bottom:
        im = im.crop((0, 0, im.width, im.height - crop_bottom)); img = D / (Path(img).stem + "_c.png"); im.save(img)
    ar = im.width / im.height; fw, fh = old.width, old.height
    w, h = (fw, int(fw / ar)) if fw / fh < ar else (int(fh * ar), fh)
    pic = s.shapes.add_picture(str(img), old.left + (fw - w) // 2, old.top + (fh - h) // 2, w, h)
    pic.name = old.name
    old._element.addprevious(pic._element); old._element.getparent().remove(old._element)
    print(sid, "->", Path(img).name, round(Emu(w).cm, 1), "x", round(Emu(h).cm, 1))

swap(3115, D / "ui_normal.png", crop_bottom=36)
swap(3116, D / "ui_suspect.png", crop_bottom=36)
swap(3113, r"C:\Users\sdfg0\Documents\Codex\2026-11-04\rmw\figures\fig9_panel_results_pct.png")
swap(2100, D / "arch_pct.png")
p.save(D / "panel_edit.pptx"); print("saved")
