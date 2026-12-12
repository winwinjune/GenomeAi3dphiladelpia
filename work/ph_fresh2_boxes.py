"""Pair region -> trimmed region (rule line removed) -> split_pair -> boxes; overlay at one scale per image. No scoring."""
import json, sys, numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, r"C:\Users\sdfg0\Documents\Codex\2026-11-04\rmw\work")
import scope_ef_screening as scope, ph_holdout_masks as HM


def trim(photo, rg):
    """Rule (fixed before any score): a karyogram underline is a THIN row (>= 70 % of the region width dark, while the
    row 3 px above is < 50 % dark), searched from 55 % of the region height down to 6 px below it. The region bottom
    is set 3 px above the topmost such row, so the mask clip (+1 px) stays 2 px above the line as in round 1."""
    l, t, r, b = map(int, rg)
    bb = min(photo.height, b+6)
    g = np.asarray(photo.convert("L").crop((l, t, r, bb)), np.float32)
    dark = g < min(200., np.percentile(g, 95)-40)
    rows = [y for y in range(max(3, int(.55*(b-t))), g.shape[0]) if dark[y].mean() >= .7 and dark[y-3].mean() < .5]
    return [l, t, r, min(b, t+rows[0]-3)] if rows else [l, t, r, b]


def run(file, regions):
    photo = Image.open(file).convert("RGB")
    boxes, fail, trimmed = {}, [], {}
    for n, rg in zip(("9", "22"), regions):
        tr = trim(photo, rg); trimmed[n] = tr
        res, why = scope.split_pair(photo, tr)
        if res is None:
            fail.append(f"{n}:{why}"); continue
        boxes[n] = [[round(v) for v in bb] for bb in res["boxes"]]
    return photo, boxes, fail, trimmed


def tile(k, photo, boxes):
    h9 = max(b[3]-b[1] for b in boxes["9"])
    f = max(1, round(90/h9))
    crops = []
    for n in ("9", "22"):
        for b in boxes[n]:
            g, m, _ = HM.clipped_mask(photo, b)
            rgb = np.stack([g]*3, -1).astype(np.uint8)
            rgb[m] = (rgb[m]*.5+np.array([255, 0, 0])*.5).astype(np.uint8)
            im = Image.fromarray(rgb); crops.append(im.resize((im.width*f, im.height*f), Image.NEAREST))
    t = Image.new("RGB", (sum(c.width+6 for c in crops)+90, max(c.height for c in crops)+4), "white")
    ImageDraw.Draw(t).text((2, 2), f"{k} h9={h9}", fill=(0, 0, 0)); x = 90
    for c in crops:
        t.paste(c, (x, 2)); x += c.width+6
    return t


def sheets(tiles, prefix):
    for p in range(0, len(tiles), 8):
        T = tiles[p:p+8]; W = max(t.width for t in T)
        sh = Image.new("RGB", (W, sum(t.height for t in T)), (200, 200, 200)); y = 0
        for t in T:
            sh.paste(t, (0, y)); y += t.height
        sh.save(f"{prefix}{p//8}.png")
