"""합성 t(9;22) 만들기.

정상 TVG 사진의 9번·22번을 하나씩 세워서 9q34·22q11 근사 위치에서 자르고 끝부분을 교환한다.
같은 방식으로 세우되 교환하지 않은 대조 그림도 함께 만든다. 절단 비율과 p-ter 방향은 근사·무작위이므로
합성 결과는 학습·점검용이며 실제 양성 평가를 대신하지 않는다.
"""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
from scipy import ndimage as ndi

workspace = Path(__file__).resolve().parents[1]  # was the fixed development path C:/Users/.../rmw (same folder)
sys.path.insert(0, str(workspace / "outputs"))
from philadelphia_candidate_gate import screen_case

calibration = json.loads(
    (workspace / "outputs/philadelphia_candidate_calibration.json").read_text(encoding="utf-8")
)
tvg_root = Path(r"C:/chromosome_ai/tvg_stage2")
coco_dir = workspace / "work/tvg_9_22_detector_data"

# p-ter에서 잰 절단 위치 비율. 9q34·22q11의 대략적 위치를 쓴 근사값입니다.
CUT = {"9": 0.88, "22": 0.35}


def load_normal_cases(split):
    manifest = Path(rf"C:/chromosome_ai/philadelphia_data/manifests/normal_chr9_chr22_{split}_v1.csv")
    normal = set(pd.read_csv(manifest)["source_image"])
    coco = json.loads((coco_dir / f"{split}_chr9_chr22_coco.json").read_text(encoding="utf-8"))
    names = {1: "9", 2: "22"}
    cases = {}
    for image in coco["images"]:
        if Path(image["file_name"]).name in normal:
            cases[image["id"]] = {"path": tvg_root / image["file_name"], "boxes": {"9": [], "22": []}}
    for row in coco["annotations"]:
        if row["image_id"] in cases:
            x, y, w, h = row["bbox"]
            cases[row["image_id"]]["boxes"][names[row["category_id"]]].append([x, y, x + w, y + h])
    return [c for c in cases.values() if all(len(b) == 2 for b in c["boxes"].values())]


def upright(photo, box, level=0.18):
    """상자 안의 가장 큰 염색체를 찾아 긴 축이 세로가 되게 돌립니다."""
    gray = np.asarray(photo.crop(box).convert("L"), dtype=np.float32)
    border = np.concatenate((gray[0], gray[-1], gray[:, 0], gray[:, -1]))
    background = float(np.median(border))
    contrast = background - float(np.percentile(gray, 3))
    if contrast < 12:
        return None
    foreground = ndi.gaussian_filter(gray, 0.6) < background - max(6, contrast * level)
    labels, count = ndi.label(foreground, np.ones((3, 3)))
    if count == 0:
        return None
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    mask = ndi.binary_fill_holes(labels == sizes.argmax())
    ys, xs = np.nonzero(mask)
    vx, vy = np.linalg.eigh(np.cov(np.vstack([xs - xs.mean(), ys - ys.mean()])))[1][:, -1]
    base = np.degrees(np.arctan2(vy, vx))
    pad = max(gray.shape)
    g0 = np.pad(np.where(mask, gray, background), pad, constant_values=background)
    m0 = np.pad(mask, pad).astype(float)
    best = None
    for angle in (base - 90, 90 - base, base + 90, -base - 90):
        m = ndi.rotate(m0, angle, reshape=False, order=1) > 0.5
        rows, cols = np.nonzero(m)
        if len(rows) == 0:
            continue
        ratio = (np.ptp(rows) + 1) / (np.ptp(cols) + 1)
        if best is None or ratio > best[0]:
            best = (ratio, angle, m, rows, cols)
    _, angle, m, rows, cols = best
    g = ndi.rotate(g0, angle, reshape=False, order=1, cval=background)
    region = (slice(rows.min(), rows.max() + 1), slice(cols.min(), cols.max() + 1))
    return {"gray": g[region], "mask": m[region], "background": background}


def flip(piece):
    return {**piece, "gray": piece["gray"][::-1], "mask": piece["mask"][::-1]}


def stack(top, bottom):
    """두 조각을 세로로 이어 붙입니다. 폭이 다르면 가운데 맞춤합니다."""
    width = max(top["gray"].shape[1], bottom["gray"].shape[1])
    grays, masks = [], []
    for part in (top, bottom):
        extra = width - part["gray"].shape[1]
        left = extra // 2
        grays.append(np.pad(part["gray"], ((0, 0), (left, extra - left)), constant_values=255))
        masks.append(np.pad(part["mask"], ((0, 0), (left, extra - left))))
    return {"gray": np.vstack(grays), "mask": np.vstack(masks)}


def split_at(piece, fraction):
    row = max(1, min(piece["gray"].shape[0] - 1, int(round(piece["gray"].shape[0] * fraction))))
    top = {"gray": piece["gray"][:row], "mask": piece["mask"][:row]}
    bottom = {"gray": piece["gray"][row:], "mask": piece["mask"][row:]}
    return top, bottom


def exchange(chr9, chr22):
    top9, bottom9 = split_at(chr9, CUT["9"])
    top22, bottom22 = split_at(chr22, CUT["22"])
    return stack(top9, bottom22), stack(top22, bottom9)  # der(9), der(22)


def compose(pieces, background, gap=30, margin=10):
    """조각 4개를 [9, 9, 22, 22] 순서로 한 장에 배치하고 상자를 돌려줍니다."""
    height = max(p["gray"].shape[0] for p in pieces) + 2 * gap
    width = sum(p["gray"].shape[1] for p in pieces) + gap * (len(pieces) + 1)
    canvas = np.full((height, width), background, dtype=np.float32)
    boxes, x = [], gap
    for p in pieces:
        h, w = p["gray"].shape
        y = (height - h) // 2
        region = canvas[y:y + h, x:x + w]
        region[p["mask"]] = p["gray"][p["mask"]]
        boxes.append([max(0, x - margin), max(0, y - margin), min(width, x + w + margin), min(height, y + h + margin)])
        x += w + gap
    image = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8)).convert("RGB")
    return image, {"9": boxes[:2], "22": boxes[2:]}


def make_pair_images(case, rng):
    with Image.open(case["path"]) as source:
        photo = source.convert("RGB")
    pieces = {n: [upright(photo, box) for box in case["boxes"][n]] for n in ("9", "22")}
    if any(p is None for ps in pieces.values() for p in ps):
        return None
    background = float(np.median([p["background"] for ps in pieces.values() for p in ps]))
    a9, b9 = pieces["9"]
    a22, b22 = pieces["22"]
    # 어느 끝이 p-ter인지 모르므로 방향은 무작위로 정합니다.
    if rng.random() < 0.5:
        b9 = flip(b9)
    if rng.random() < 0.5:
        b22 = flip(b22)
    der9, der22 = exchange(b9, b22)
    control = compose([a9, b9, a22, b22], background)
    synthetic = compose([a9, der9, a22, der22], background)
    return control, synthetic


def show(image, boxes, title, ax):
    ax.imshow(image)
    for number, color in (("9", "dodgerblue"), ("22", "darkorange")):
        for x1, y1, x2, y2 in boxes[number]:
            ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=color, linewidth=1.5))
    ax.set_title(title, fontsize=10)
    ax.axis("off")


def describe(result):
    if "pair_scores" not in result:
        return f"{result['status']} ({result['reason']})"
    s = result["pair_scores"]
    return f"9: {s['9']:.3f} | 22: {s['22']:.3f} | joint {result['joint_score']:.3f} / {result['threshold']:.3f}"
