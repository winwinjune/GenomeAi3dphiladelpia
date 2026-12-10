"""Read the printed pair numbers of a karyogram (1-22, X, Y) and find chr9 / chr22 above their labels
(Claude, 2026-12-01). No downloaded OCR: a small CNN trained on digits rendered with the Windows fonts, plus
chromosome crops and other text as the 'other' class. Detector aid only; the user still confirms the boxes.

    python karyo_label_ocr.py train      # ~3 min on GPU -> outputs/karyo_label_ocr/model.pt
"""
import random
import sys
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT/"outputs/karyo_label_ocr/model.pt"
CLASSES = [str(i) for i in range(1, 23)]+["X", "Y", "other"]
H_IN, W_IN = 32, 48
FONTS = ["arial", "arialbd", "calibri", "calibrib", "consola", "cour", "courbd", "georgia", "georgiab", "segoeui",
         "segoeuib", "tahoma", "tahomabd", "times", "timesbd", "trebuc", "verdana", "verdanab"]
OTHER_TEXT = ["23", "0", "46", "XX", "XY", "A", "B", "C", "D", "a", "b", "p", "q", "t", "der", "(", ")", ";", ",", "+",
              "-", "?", "i", "mar", "inv", "del", "%", "Ph", "#1", "#2", "x", "y", "1q", "9q", "kb", "→"]


# ---------- preprocessing shared by training and inference ----------
def to_input(crop):
    """Grayscale crop (dark ink on light) -> float32 [H_IN, W_IN], aspect kept, padded with white."""
    g = crop.convert("L")
    w, h = g.size
    s = min(H_IN/h, W_IN/w)
    g = g.resize((max(1, round(w*s)), max(1, round(h*s))), Image.BILINEAR)
    canvas = Image.new("L", (W_IN, H_IN), 255)
    canvas.paste(g, ((W_IN-g.width)//2, (H_IN-g.height)//2))
    a = np.asarray(canvas, np.float32)/255.
    lo, hi = a.min(), a.max()
    return (a-lo)/max(hi-lo, 1e-3)


def gray_of(photo):
    """Luminance: coloured numbers (green, red) stay dark enough to read; chromosomes and labels both dark."""
    return np.asarray(photo.convert("L"), np.float32)


def tokens(photo):
    """Text-sized dark components grouped into words: [dict(box, h)] in photo coordinates."""
    g = gray_of(photo)
    H, W = g.shape
    bg, dark = float(np.percentile(g, 90)), float(np.percentile(g, 1))
    m = g < bg-max(35., (bg-dark)*.35)
    lab, n = ndi.label(m, np.ones((3, 3)))
    comps = []
    for sl in ndi.find_objects(lab):
        if sl is None:
            continue
        h, w = sl[0].stop-sl[0].start, sl[1].stop-sl[1].start
        if 5 <= h <= max(10, .07*H) and w <= 1.4*h and h*w >= 12:
            comps.append([sl[1].start, sl[0].start, sl[1].stop, sl[0].stop])
    comps.sort()
    words, used = [], [False]*len(comps)
    for i, c in enumerate(comps):
        if used[i]:
            continue
        box, used[i] = list(c), True
        for j in range(i+1, len(comps)):
            d = comps[j]
            if used[j] or d[0]-box[2] > .6*(box[3]-box[1]):
                if not used[j] and d[0]-box[2] > .6*(box[3]-box[1]):
                    break
                continue
            hb, hd = box[3]-box[1], d[3]-d[1]
            ov = min(box[3], d[3])-max(box[1], d[1])
            if ov > .6*min(hb, hd) and max(hb, hd) < 1.5*min(hb, hd):
                box = [min(box[0], d[0]), min(box[1], d[1]), max(box[2], d[2]), max(box[3], d[3])]
                used[j] = True
        words.append(dict(box=box, h=box[3]-box[1]))
    return words


# ---------- synthetic training data ----------
def _render(text, rng):
    font = ImageFont.truetype(f"C:/Windows/Fonts/{rng.choice(FONTS)}.ttf", rng.randint(14, 44))
    img = Image.new("L", (240, 120), 255)
    d = ImageDraw.Draw(img)
    ink = rng.randint(0, 90)
    d.text((20, 20), text, font=font, fill=ink, stroke_width=rng.choice([0, 0, 0, 1]), stroke_fill=ink)
    a = np.asarray(img)
    ys, xs = np.nonzero(a < 200)
    if len(xs) == 0:
        return None
    p = rng.randint(0, 3)
    return img.crop((max(0, xs.min()-p), max(0, ys.min()-p), xs.max()+1+p, ys.max()+1+p))


def _degrade(crop, rng):
    h = rng.randint(7, 26)                                     # printed label height in a paper figure
    w = max(1, round(crop.width*h/crop.height))
    crop = crop.resize((w, h), Image.BILINEAR)
    if rng.random() < .5:
        crop = crop.filter(ImageFilter.GaussianBlur(rng.uniform(.2, .9)))
    a = np.asarray(crop, np.float32)
    lo = rng.uniform(150, 255)                                 # paper / background tone
    a = a/255.*lo+np.random.default_rng(rng.randint(0, 1 << 30)).normal(0, rng.uniform(0, 8), a.shape)
    crop = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    if rng.random() < .5:
        buf = BytesIO()
        crop.save(buf, "JPEG", quality=rng.randint(30, 90))
        crop = Image.open(buf).convert("L")
    return crop


def _chromosome_crops():
    """Negative crops: small chromosome blobs from the detector-development karyograms (fresh3 never used)."""
    sys.path.insert(0, str(ROOT/"work"))
    import karyo_detect_eval as K
    import karyogram_detect_v1 as kd
    out = []
    for _, _, path, _ in K.cases("dev"):
        ph = Image.open(path).convert("RGB")
        g = Image.fromarray(gray_of(ph).astype(np.uint8))
        for b in kd.blobs(ph):
            x1, y1, x2, y2 = b["box"]
            out.append(g.crop((x1, y1, x2, y2)))
            if b["h"] > 20:                                    # a piece of a bigger chromosome too
                yy = random.randint(y1, y2-12)
                out.append(g.crop((x1, yy, x2, yy+random.randint(10, 20))))
    return out


def make_set(n_per_class, rng):
    X, y = [], []
    negs = _chromosome_crops()
    for ci, c in enumerate(CLASSES):
        k = 0
        while k < n_per_class:
            if c == "other":
                crop = rng.choice(negs) if rng.random() < .6 else _render(rng.choice(OTHER_TEXT+[str(rng.randint(23, 99))]), rng)
                if crop is None or crop.width < 2 or crop.height < 2:
                    continue
                crop = _degrade(crop, rng) if rng.random() < .7 else crop
            else:
                crop = _render(c, rng)
                if crop is None:
                    continue
                crop = _degrade(crop, rng)
            X.append(to_input(crop)); y.append(ci); k += 1
    return np.stack(X)[:, None], np.array(y)


# ---------- model ----------
def net():
    import torch.nn as nn
    def block(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.Conv2d(o, o, 3, padding=1),
                             nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
    return nn.Sequential(block(1, 32), block(32, 64), block(64, 128), nn.Flatten(), nn.Dropout(.3),
                         nn.Linear(128*4*6, 256), nn.ReLU(), nn.Linear(256, len(CLASSES)))


def train():
    import torch
    rng = random.Random(0)
    torch.manual_seed(0)
    X, y = make_set(2400, rng)
    Xv, yv = make_set(200, random.Random(1))
    dev = torch.device("cuda")
    m = net().to(dev)
    opt = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=1e-4)
    Xt, yt = torch.tensor(X), torch.tensor(y)
    steps = 3000
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    for s in range(steps):
        idx = torch.randint(0, len(Xt), (256,))
        xb = Xt[idx].to(dev)
        shift = torch.randint(-2, 3, (2,))
        xb = torch.roll(xb, (int(shift[0]), int(shift[1])), (2, 3))
        loss = torch.nn.functional.cross_entropy(m(xb), yt[idx].to(dev))
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if s % 500 == 0 or s == steps-1:
            m.eval()
            with torch.no_grad():
                acc = (m(torch.tensor(Xv).to(dev)).argmax(1).cpu().numpy() == yv).mean()
            m.train()
            print(f"step {s} loss {loss.item():.3f} synthetic val acc {acc:.3f}", flush=True)
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(model=m.state_dict(), classes=CLASSES), MODEL)
    print("saved", MODEL)


_M = None


def classify(photo, words):
    """-> [(label, prob)] per word."""
    global _M
    import torch
    if _M is None:
        _M = net()
        _M.load_state_dict(torch.load(MODEL, map_location="cpu", weights_only=True)["model"])
        _M.eval()
    if not words:
        return []
    g = Image.fromarray(gray_of(photo).astype(np.uint8))
    batch = []
    for w in words:
        x1, y1, x2, y2 = w["box"]
        batch.append(to_input(g.crop((max(0, x1-1), max(0, y1-1), x2+1, y2+1))))
    with torch.no_grad():
        p = torch.softmax(_M(torch.tensor(np.stack(batch)[:, None])), 1).numpy()
    return [(CLASSES[int(k)], float(r[k])) for r, k in zip(p, p.argmax(1))]


def _overlap(a, b):
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def locate(photo, items, min_labels=8, min_prob=.9):
    """items = karyogram_detect_v1.blobs(photo). Returns (list of {"9": [b, b], "22": [b, b]}, reason).
    Only labels that sit just under a chromosome count; the figure must show >= min_labels distinct numbers."""
    allw = tokens(photo)
    labs = classify(photo, allw)
    allw = [dict(w, lab=l, p=p) for w, (l, p) in zip(allw, labs)]
    words = [w for w in allw if w["lab"] != "other" and w["p"] >= min_prob]
    if not words:
        return [], "labels_none"
    hconf = float(np.median([w["h"] for w in words]))
    # printed numbers can pass the chromosome blob filter: drop blobs sitting on any label-sized word
    chroms = [b for b in items if not any(_overlap(b["box"], w["box"]) and .6*hconf <= w["h"] <= 1.6*hconf
                                          and b["h"] < 1.8*w["h"] and not (w["lab"] == "other" and w["p"] > .5)
                                          for w in allw)]
    if len(chroms) < 8:
        return [], "labels_none"
    tall = sorted(chroms, key=lambda b: b["h"])[len(chroms)//2:]
    med_w = float(np.median([b["w"] for b in tall]))

    def above(w):
        x1, y1, x2, y2 = w["box"]
        cx = (x1+x2)/2
        got = [b for b in chroms if y1-2.5*w["h"] <= b["box"][3] <= y1+.3*w["h"] and abs(b["cx"]-cx) <= 1.7*med_w
               and b["box"][1] < y1]
        return sorted(got, key=lambda b: abs(b["cx"]-cx))

    sup = [dict(w, up=above(w)) for w in words]
    sup = [w for w in sup if w["up"]]
    if len({w["lab"] for w in sup}) < min_labels:
        return [], "labels_few"
    # unread labels: text-sized words under a chromosome, in the row of the read labels; value from neighbours
    hmed = float(np.median([w["h"] for w in sup]))
    pool = [dict(w, up=above(w)) for w in allw if .6*hmed <= w["h"] <= 1.6*hmed
            and not (w["lab"] == "other" and w["p"] > .97)]
    pool = [w for w in pool if w["up"]]
    VAL = {**{str(i): i for i in range(1, 23)}, "X": 23, "Y": 24}
    rows = []
    for w in sorted(pool, key=lambda w: (w["box"][1]+w["box"][3])/2):
        cy = (w["box"][1]+w["box"][3])/2
        if rows and abs(cy-rows[-1]["cy"]) < .8*hmed:
            rows[-1]["m"].append(w)
        else:
            rows.append(dict(cy=cy, m=[w]))
    sup = list(sup)
    for r in rows:
        m = sorted(r["m"], key=lambda w: w["box"][0])
        known = {i: VAL[w["lab"]] for i, w in enumerate(m) if w["lab"] in VAL and w["p"] >= min_prob}
        for j, w in enumerate(m):
            if j in known:
                continue
            left, right = known.get(j-1), known.get(j+1)
            v = (left+1 if right is None or right == left+2 else None) if left is not None else                 (right-1 if right is not None else None)
            if v in (9, 22) and not any(s["lab"] == str(v) and s["box"] == w["box"] for s in sup):
                sup.append(dict(w, lab=str(v), inferred=True))
    nines = [w for w in sup if w["lab"] == "9"]
    twos = [w for w in sup if w["lab"] == "22"]
    if not nines or not twos:
        return [], "labels_no_9_or_22"
    import karyogram_detect_v1 as kd
    out = []
    for w9 in nines:
        # same karyogram: in the ISCN layout chr22 (row 4, 4th pair) sits roughly under chr9 (row 2, 4th pair)
        c9 = (w9["box"][0]+w9["box"][2])/2
        below = [w for w in twos if w["box"][1] > w9["box"][3] and abs((w["box"][0]+w["box"][2])/2-c9) < 8*med_w]
        if not below:
            continue
        w22 = min(below, key=lambda w: abs(w["box"][1]-w9["box"][1])+abs(w["box"][0]-w9["box"][0]))
        found = {}
        for n, w in (("9", w9), ("22", w22)):
            up = w["up"]
            if len(up) >= 2:
                found[n] = [kd._pad(b["box"], photo) for b in sorted(up[:2], key=lambda b: b["cx"])]
            elif up[0]["w"] >= 1.6*med_w:                       # touching homologues: one wide blob
                import scope_ef_screening as scope
                s, _ = scope.split_pair(photo, kd._pad(up[0]["box"], photo))
                if s is None:
                    break
                found[n] = s["boxes"]
            else:
                break
        else:
            a9 = np.mean([(b[2]-b[0])*(b[3]-b[1]) for b in found["9"]])
            a22 = np.mean([(b[2]-b[0])*(b[3]-b[1]) for b in found["22"]])
            if a9 > 1.5*a22:
                out.append(found)
    return out, (None if out else "labels_unusable")


if __name__ == "__main__" and sys.argv[1:] == ["train"]:
    train()
