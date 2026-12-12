"""Build the linked, offline Wellcome review demo from a known-positive image."""

import base64
import io
import json
from pathlib import Path
import sys

from PIL import Image

from build_chromosome_meshes import make_dna, make_mesh, sample_fields


def image_data(image, max_size):
    image = image.convert("RGB")
    image.thumbnail(max_size)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=92)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def build_review(photo, layout_boxes, destination):
    workspace = Path(__file__).resolve().parent
    sys.path.insert(0, str(workspace.parent / "outputs"))
    from philadelphia_pair_picker import measure_axis

    photo = photo.convert("RGB")
    data = {"original": image_data(photo, (1600, 1600)), "t922": {}, "tvg": {}, "review": {}, "measurements": {}}
    buttons = []
    for number in ("9", "22"):
        boxes = sorted(layout_boxes.get(number, []))
        if len(boxes) != 2:
            raise ValueError(f"Expected two located boxes for chr{number}")
        crops = [photo.crop(box) for box in boxes]
        fields = [sample_fields(crop) for crop in crops]
        height = max(field[3] for field in fields)
        data["measurements"][number] = [
            {
                "image": image_data(crop, (500, 500)),
                "mesh": make_mesh(field, height),
                "dna": make_dna(field, height),
                "lengths": [measure_axis(crop, step / 100) for step in range(10, 31, 2)],
                "box": [100 * value / dimension for value, dimension in zip(box, photo.size * 2)],
            }
            for crop, field, box in zip(crops, fields, boxes)
        ]
        data["tvg"][number] = []
        buttons.append(f'<button type="button" class="candidate-box" value="{number}" aria-pressed="false" hidden></button>')

    template = (workspace / "3d_index.template.html").read_text(encoding="utf-8")
    script = (workspace / "chromosome_viewer.js").read_text(encoding="utf-8")
    script += """
const candidateButtons = [...document.querySelectorAll('.candidate-box')];
candidateButtons.forEach(button => {
  button.addEventListener('click', () => {
    numberButtons.find(number => number.dataset.number === button.value).click();
  });
});
get('auto-analyze').addEventListener('click', () => {
  const notes = [];
  for (const button of candidateButtons) {
    const number = button.value;
    const pair = data.measurements[number];
    const votes = [0, 0];
    pair[0].lengths.forEach((left, index) => {
      const right = pair[1].lengths[index];
      if (Number.isFinite(left) && Number.isFinite(right)
          && Math.abs(right - left) > 1e-8 + 1e-5 * Math.abs(right)) {
        votes[Number(number === '9' ? right > left : right < left)]++;
      }
    });
    const selected = votes[1] > votes[0] ? 1 : 0;
    const count = votes[selected];
    const label = count === pair[0].lengths.length ? `der(${number}) 후보` : `${number}번 검토 필요`;
    const note = `${label} · ${count}/${pair[0].lengths.length}개 기준에서 같은 조각`;
    notes.push(note);
    button.hidden = count <= pair[0].lengths.length / 2;
    if (button.hidden) continue;
    data.review[number] = {note};
    data.t922[number] = [
      {...pair[1 - selected], label: `${number}번 비교 조각`},
      {...pair[selected], label},
    ];
    const [left, top, right, bottom] = pair[selected].box;
    Object.assign(button.style, {left: `${left}%`, top: `${top}%`,
      width: `${right - left}%`, height: `${bottom - top}%`});
    button.classList.toggle('uncertain', count !== pair[0].lengths.length);
    button.setAttribute('aria-label', label);
  }
  get('analysis-result').textContent = notes.join(' / ');
  const first = candidateButtons.find(button => !button.hidden);
  numberButtons.forEach(button => { button.hidden = !data.t922[button.dataset.number]; });
  if (first) {
    get('review-viewer').hidden = false;
    first.click();
  }
});
"""
    css = """
    .candidate-box{position:absolute;background:transparent;border:2px solid #9e0034;padding:0}
    .candidate-box.uncertain{border:2px dashed #9b4900}
    .candidate-box[aria-pressed="true"]{box-shadow:0 0 0 2px #fff}
    #source-picture img{aspect-ratio:var(--photo-ratio);object-fit:fill}
    #analysis-result{margin:8px 0;color:var(--muted)}
    #exchange{margin:12px 14px;padding:12px;border:1px solid var(--line);border-radius:8px}
    #exchange-title{font-size:14px;margin:0 0 8px}
    #exchange-bar{display:flex;align-items:stretch;gap:3px;font-size:12px}
    #exchange-base,#exchange-tip{padding:6px 10px;border-radius:4px;color:#080d20}
    #exchange-base{flex:1;background:#b8d5ff}
    #exchange-tip{background:#ffb987;font-weight:700}
    #exchange-bar[data-number="22"] #exchange-tip{background:#cab8ff}
    #exchange p{margin-top:6px;color:var(--muted);font-size:12px}
    """
    start = template.index('      <div class="modes"')
    end = template.index('    </div>\n    <div class="layout">', start)
    template = template[:start] + template[end:]
    template = template.replace("</style>", css + "</style>")
    template = template.replace("원본 조각의 윤곽과 밴드를 입체로 살펴보세요.",
                                '양성으로 알려진 Wellcome 예시의 조각 길이를 비교해요. <a href="#exchange-lab">절단과 교환 실습</a>')
    template = template.replace('<section class="panel" aria-labelledby="viewer-title">',
                                '<section id="review-viewer" class="panel" aria-labelledby="viewer-title" hidden>')
    template = template.replace('<h2 id="source-title">원본과 조각</h2>',
                                '<h2 id="source-title">원본과 조각</h2>'
                                '<button class="choice" type="button" id="auto-analyze" aria-pressed="true">자동 분석</button>'
                                '<p id="analysis-result" role="status">버튼을 누르면 확인할 조각이 표시됩니다.</p>')
    template = template.replace('<div id="source-picture" class="source-picture">',
                                f'<div id="source-picture" class="source-picture" style="--photo-ratio:{photo.width}/{photo.height}">')
    template = template.replace('width="575" height="279" alt="T922 부분 핵형 원본에서 9번과 22번의 정상 상동 및 파생 조각을 표시한 사진"',
                                f'width="{photo.width}" height="{photo.height}" alt="Wellcome 9번·22번 전좌 핵형도"')
    template = template.replace('<span id="frame" class="frame" data-number="9" aria-hidden="true"></span>',
                                '<span id="frame" hidden></span>' + "".join(buttons))
    exchange = """
        <div id="exchange">
          <h3 id="exchange-title"></h3>
          <div id="exchange-bar"><span id="exchange-base"></span><span id="exchange-tip"></span></div>
          <p>알려진 t(9;22)의 교환을 설명하는 모식도이며 구간 길이는 개략적입니다.</p>
        </div>
    """
    template = template.replace('<p class="scene-caption">', exchange + '<p class="scene-caption">')
    start = template.index('      <p>Adam Smith')
    end = template.index('    </details>', start)
    template = template[:start] + """
      <p>원본 및 조각과 모형의 출처는 Wessex Reg. Genetics Centre, <a href="https://wellcomecollection.org/works/t4dsq2x7">Wellcome Collection</a>입니다.
      <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>. 원본 축소 및 자동 추출 조각으로 모형을 만들었습니다.</p>
""" + template[end:]
    exchange_panel = (workspace / "philadelphia_exchange_panel.html").read_text(encoding="utf-8")
    template = template.replace('    <details class="foot">', exchange_panel + '    <details class="foot">')
    destination = Path(destination)
    destination.write_text(template.replace("@@SPECIMEN_DATA@@", json.dumps(data, ensure_ascii=False))
                           .replace("@@VIEWER_SCRIPT@@", script), encoding="utf-8")
    return destination
