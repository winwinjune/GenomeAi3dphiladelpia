"""Synthetic t(9;22) METAPHASES for the chr9/chr22 detector (Claude, 2026-12-01).

Each output is a real TVG metaphase in which one chr9 and one chr22 are replaced in place by der(9) and der(22):
the chromosome is segmented inside its labelled box, turned upright, cut and rejoined with ph_synth_v1._split/_join
at the same breakpoints the t(9;22) CNN uses (9q34 tip ~3-10 %, 22q11.2 at ~36-56 % of the length), turned back and
pasted at its old centre over a background-filled hole. Boxes are updated to the new chromosomes; the classes stay
chr9 / chr22 (der(9) is still the chr9 slot, der(22) = Ph is the chr22 slot). The p/q end is unknown (random), the
same approximation as the CNN's synthetic set. Source images (C:\\chromosome_ai) are only read.

    python tvg_synth_metaphase.py            # train x2 + validation x1 + test x1, contact sheet for a visual check
"""
import json
import os
import random
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

os.environ.setdefault("PH_PROFILE", "v3")
import ph_synth_v1 as S

ROOT = Path(__file__).resolve().parents[1]
TVG = Path(r"C:\chromosome_ai\tvg_stage2")
LABELS = ROOT/"work/tvg_9_22_detector_data"
OUT = ROOT/"work/tvg_synth_data"
COPIES = {"train": 2, "validation": 1, "test": 1}


def segment(gray, box):
    """Mask of the chromosome inside box (x1, y1, x2, y2) -> (mask in box coords, ok)."""
    x1, y1, x2, y2 = box
    crop = gray[y1:y2, x1:x2]
    if crop.size < 30:
        return None
    bg, dark = float(np.percentile(gray, 90)), float(np.percentile(crop, 3))
    m = ndi.gaussian_filter(crop, .7) < bg-max(18., (bg-dark)*.25)
    h, w = m.shape

    def pick(mm):
        lab, n = ndi.label(mm)
        if n == 0:
            return None
        cy, cx = slice(h//4, h-h//4 or 1), slice(w//4, w-w//4 or 1)
        central = np.bincount(lab[cy, cx].ravel(), minlength=n+1)[1:]
        if central.max() == 0:
            return None
        return ndi.binary_fill_holes(lab == int(np.argmax(central))+1)

    def edge_share(mm):
        border = np.concatenate((mm[0], mm[-1], mm[:, 0], mm[:, -1]))
        return border.mean()

    best = pick(m)
    if best is not None and edge_share(best) > .22:          # neighbours reach into the box corners: cut bridges
        r = max(1, round(.12*min(h, w)))
        yy, xx = np.ogrid[-r:r+1, -r:r+1]
        opened = ndi.binary_opening(m, xx**2+yy**2 <= r*r)
        best = pick(opened)
        if best is not None:
            best = ndi.binary_dilation(best, iterations=1) & m
    if best is None or edge_share(best) > .22 or best.sum() < .12*best.size:
        return None
    ys, xs = np.nonzero(best)
    if np.ptp(ys)+1 < .7*h-4 and np.ptp(xs)+1 < .7*w-4:         # the box is tight around its chromosome
        return None
    return best


def upright(gray_crop, mask):
    """Rotate so the long axis is vertical. Returns (piece_gray, piece_mask, angle_deg)."""
    ys, xs = np.nonzero(mask)
    cov = np.cov(np.vstack((xs-xs.mean(), ys-ys.mean())))
    w, v = np.linalg.eigh(cov)
    major = v[:, np.argmax(w)]
    angle = np.degrees(np.arctan2(major[0], major[1]))         # angle of the long axis from vertical
    pad = max(mask.shape)
    g = np.pad(np.where(mask, gray_crop, 255.), pad, constant_values=255.)
    m = np.pad(mask, pad)
    g = ndi.rotate(g, -angle, reshape=True, order=1, cval=255.)
    m = ndi.rotate(m.astype(float), -angle, reshape=True, order=1) > .5
    t = S._trim(g, m)
    return t[0], t[1], angle


def place(canvas, piece_g, piece_m, angle, center):
    """Rotate the upright piece back and paste it centred at center (x, y). Returns the new box or None."""
    pad = max(piece_m.shape)
    g = ndi.rotate(np.pad(piece_g, pad, constant_values=255.), angle, reshape=True, order=1, cval=255.)
    m = ndi.rotate(np.pad(piece_m, pad).astype(float), angle, reshape=True, order=1)
    ys, xs = np.nonzero(m > .5)
    if not len(xs):
        return None
    g, m = g[ys.min():ys.max()+1, xs.min():xs.max()+1], m[ys.min():ys.max()+1, xs.min():xs.max()+1]
    h, w = m.shape
    H, W = canvas.shape
    x0, y0 = int(round(center[0]-w/2)), int(round(center[1]-h/2))
    if x0 < 0 or y0 < 0 or x0+w > W or y0+h > H:
        return None
    a = np.clip(ndi.gaussian_filter(m, .6), 0, 1)
    region = canvas[y0:y0+h, x0:x0+w]
    canvas[y0:y0+h, x0:x0+w] = a*np.minimum(g, 255.)+(1-a)*region
    return [x0, y0, x0+w, y0+h]


def make(image_path, objs, rng, sham=False):
    """objs: COCO annotations of one image (2 chr9 + 2 chr22). Returns (PIL image, new annotations) or None."""
    im = Image.open(image_path).convert("L")
    gray = np.asarray(im, np.float32).copy()
    H, W = gray.shape
    bg = float(np.percentile(gray, 90))
    nine = [o for o in objs if o["category_id"] == 1]
    two = [o for o in objs if o["category_id"] == 2]
    o9, o22 = rng.choice(nine), rng.choice(two)
    parts = {}
    for key, o in (("9", o9), ("22", o22)):
        x, y, w, h = o["bbox"]
        box = [max(0, int(x)-2), max(0, int(y)-2), min(W, int(x+w)+2), min(H, int(y+h)+2)]
        m = segment(gray, box)
        if m is None:
            return None
        crop = gray[box[1]:box[3], box[0]:box[2]]
        g, pm, ang = upright(crop, m)
        if pm.shape[0] < 8:
            return None
        if rng.random() < .5:                                    # unknown p/q end
            g, pm = g[::-1], pm[::-1]
        ys, xs = np.nonzero(m)
        parts[key] = dict(o=o, box=box, mask=m, piece=(g, pm), angle=ang,
                          center=(box[0]+xs.mean(), box[1]+ys.mean()))
    tip = float(np.clip(rng.gauss(*S.CUT9_TIP), .03, .10))
    keep = float(np.clip(rng.gauss(*S.CUT22_KEEP), .36, .56))
    a9, b9 = S._split(parts["9"]["piece"], 1-tip)
    a22, b22 = S._split(parts["22"]["piece"], keep)
    # sham: same cuts, each part rejoined to its own chromosome (seam and paste artefacts without an exchange)
    der9, der22 = (S._join(a9, b9), S._join(a22, b22)) if sham else (S._join(a9, b22), S._join(a22, b9))
    # erase the two originals (dilated mask -> local background with mild noise)
    for p in parts.values():
        x1, y1, x2, y2 = p["box"]
        hole = ndi.binary_dilation(p["mask"], iterations=2)
        # local background: the brighter pixels around the box, not the whole-image percentile
        X1, Y1, X2, Y2 = max(0, x1-12), max(0, y1-12), min(W, x2+12), min(H, y2+12)
        ring = gray[Y1:Y2, X1:X2]
        local = float(np.percentile(ring, 75))
        noise = np.random.default_rng(rng.randint(0, 1 << 30)).normal(0, 2., hole.shape)
        fill = ndi.gaussian_filter(np.where(hole, local, gray[y1:y2, x1:x2]), 1.)+noise
        gray[y1:y2, x1:x2] = np.where(hole, fill, gray[y1:y2, x1:x2])
    new = {}
    for key, piece in (("9", der9), ("22", der22)):
        p = parts[key]
        b = place(gray, piece[0], piece[1], p["angle"], p["center"])
        if b is None:
            return None
        new[key] = b
    anns = []
    for o in objs:
        o = dict(o)
        for key in ("9", "22"):
            if o is parts[key]["o"] or (o["id"] == parts[key]["o"]["id"]):
                x1, y1, x2, y2 = new[key]
                o["bbox"] = [x1, y1, x2-x1, y2-y1]
                o["area"] = (x2-x1)*(y2-y1)
        anns.append(o)
    out = Image.fromarray(np.clip(gray, 0, 255).astype(np.uint8)).convert("RGB")
    return out, anns


def build(copies_by_split=None, seed=922, tag="", sham=False):
    rng = random.Random(seed)
    stats = {}
    for split, copies in (copies_by_split or COPIES).items():
        src = json.loads((LABELS/f"{split}_chr9_chr22_coco.json").read_text(encoding="utf8"))
        by = {}
        for a in src["annotations"]:
            by.setdefault(a["image_id"], []).append(a)
        (OUT/(split+tag)).mkdir(parents=True, exist_ok=True)
        images, anns, fail = [], [], 0
        for row in src["images"]:
            for c in range(copies):
                got = None
                for _ in range(4):                               # a few tries (other chr9/chr22 choice, cuts)
                    got = make(TVG/row["file_name"], by[row["id"]], rng, sham=sham)
                    if got is not None:
                        break
                if got is None:
                    fail += 1
                    continue
                img, a = got
                iid = len(images)+1
                path = OUT/(split+tag)/f"{Path(row['file_name']).stem}_{'sham' if sham else 't922'}_{c}.png"
                img.save(path)
                images.append(dict(id=iid, file_name=str(path), width=img.width, height=img.height,
                                   source=row["file_name"]))
                for k in a:
                    anns.append(dict(k, id=len(anns)+1, image_id=iid))
        (OUT/f"{split}{tag}_t922_coco.json").write_text(json.dumps(dict(images=images, annotations=anns,
                                                                   categories=src["categories"]), indent=1),
                                                   encoding="utf8")
        stats[split] = dict(made=len(images), failed=fail)
        print(split, stats[split], flush=True)
    (OUT/f"build_report{tag}.json").write_text(json.dumps(stats, indent=1), encoding="utf8")


def sheet(n=6):
    """Original next to synthetic (crops around the changed chromosomes) for a visual check."""
    data = json.loads((OUT/"validation_t922_coco.json").read_text(encoding="utf8"))
    src = json.loads((LABELS/"validation_chr9_chr22_coco.json").read_text(encoding="utf8"))
    src_by = {r["file_name"]: r for r in src["images"]}
    tiles = []
    for row in data["images"][:n]:
        a = Image.open(TVG/row["source"]).convert("RGB").resize((364, 296))
        b = Image.open(row["file_name"]).convert("RGB").resize((364, 296))
        t = Image.new("RGB", (740, 300), "black"); t.paste(a, (0, 2)); t.paste(b, (376, 2)); tiles.append(t)
    out = Image.new("RGB", (740, 300*len(tiles)), "black")
    for i, t in enumerate(tiles):
        out.paste(t, (0, 300*i))
    out.save(OUT/"contact_validation.png")
    return OUT/"contact_validation.png"


if __name__ == "__main__":
    import sys
    if sys.argv[1:2] == ["full"]:            # one synthetic copy of every photo in the full-TVG detector train set
        build({"train_full": 1}, seed=925)
    elif sys.argv[1:2] == ["sham"]:             # negatives with the same artefacts, validation + test only
        build({"validation": 1, "test": 1}, seed=924, tag="_sham", sham=True)
    elif sys.argv[1:2] == ["extra"]:          # more TRAIN copies with another seed (validation/test untouched)
        build({"train": 2}, seed=923, tag="_extra")
    else:
        build()
        print(sheet())
