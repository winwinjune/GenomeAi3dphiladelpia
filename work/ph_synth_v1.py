"""Synthetic t(9;22)(q34;q11.2) cases from normal TVG chr9/chr22 pieces + shared renderer (Claude, 2026-11-27).

Breakpoints from GRCh38 (scope_evidence_v1.GRCH38): ABL1 9q34.12 at ~130.7 of 138.4 Mb -> der(22) receives the
distal ~5.6 % of chr9; BCR 22q11.23 at ~23.2 of 50.8 Mb -> der(22) keeps the proximal ~46 % of chr22.
Pieces have unknown p/q orientation after uprighting (in TVG metaphases and at inference), so the cut end is
chosen at random; this is a known approximation (half the synthetic cuts start from the p end).

Label 1 = reciprocal exchange (der(9) + der(22) replace one chr9 and one chr22).
Label 0 = original pieces, or "sham" (same cuts, rejoined to the same chromosome) so that the seam alone is not a cue.

render(pieces, rng, train) is used for both synthetic and real cases so the model sees one input format.
"""
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
BANK = ROOT/"data_external/tvg_full/pieces"
CUT9_TIP = (0.056, 0.015)     # mean, sd of the chr9 fraction moved to der(22)
CUT22_KEEP = (0.46, 0.035)    # mean, sd of the chr22 fraction kept on der(22)
H, W, SLOT = 144, 176, 44     # canvas: 4 slots (9, 9, 22, 22)
# Profile (env PH_PROFILE, read at import so DataLoader workers agree). v1 = first run, unchanged.
# v2 (2026-11-27, round 2): relaxed straightness, condensation + stronger low-resolution/print style.
PROFILE = os.environ.get("PH_PROFILE", "v1")
# v3 (2026-11-27, round 3): v2 + label-independent mask-error augmentation (partial capture of light bands,
# clipped ends, 1-px erosion/dilation), the cause of all three holdout false positives.
# v5 (2026-11-28): v3 + figure-style normal pieces from printed PMC karyograms (data_external/pmc_fig_normals), train
# split only, repeated FIG_REPEAT times; articles of every evaluation set are excluded when that bank is built.
STRAIGHT = {"v1": (1.7, .8), "v2": (2.0, 1.1), "v3": (2.0, 1.1), "v5": (2.0, 1.1)}[PROFILE]
V2PLUS = PROFILE in ("v2", "v3", "v5")
FIG_BANK = ROOT/"data_external/pmc_fig_normals/pieces"
FIG_REPEAT = 6


def straight(g, m, wmax=1.7, dev=.8):
    """Straight, single chromosome: row widths within 1.7x the median width and centreline drift < 0.8 widths.
    Applied per case to all four pieces BEFORE labels are assigned (no label-dependent filtering)."""
    rows = np.nonzero(m.any(1))[0]
    if len(rows) < 6:
        return False
    w = m.sum(1)[rows].astype(float)
    cx = np.array([np.nonzero(m[r])[0].mean() for r in rows])
    medw = np.median(w)
    return bool(w.max()/medw < wmax and np.ptp(cx)/medw < dev)


def load_bank(split, require_straight=True):
    index = json.loads((BANK/"index.json").read_text(encoding="utf8"))
    cases = []
    for item in index["items"]:
        if item["split"] != split or not (item["pair9"] and item["pair22"]):
            continue
        with np.load(BANK/item["file"]) as f:
            pieces = [(f["g"+k].astype(np.float32), f["m"+k].astype(bool)) for k in ("9_0", "9_1", "22_0", "22_1")]
        if require_straight and not all(straight(*p, *STRAIGHT) for p in pieces):
            continue
        cases.append(dict(name=item["name"], pieces=pieces))
    if PROFILE == "v5" and split == "train" and (FIG_BANK/"index.json").exists():
        fig = json.loads((FIG_BANK/"index.json").read_text(encoding="utf8"))
        reject = set(json.loads((FIG_BANK/"qc_reject.json").read_text(encoding="utf8")))             if (FIG_BANK/"qc_reject.json").exists() else set()
        for item in fig["items"]:
            if item["name"] in reject:
                continue
            with np.load(FIG_BANK/item["file"]) as f:
                pieces = [(f["g"+k].astype(np.float32), f["m"+k].astype(bool)) for k in ("9_0", "9_1", "22_0", "22_1")]
            if require_straight and not all(straight(*p, *STRAIGHT) for p in pieces):
                continue
            cases += [dict(name="fig:"+item["name"], pieces=pieces)]*FIG_REPEAT
    return cases


def _trim(g, m):
    rows = np.nonzero(m.any(1))[0]
    cols = np.nonzero(m.any(0))[0]
    if not len(rows):
        return None
    sl = slice(rows[0], rows[-1]+1), slice(cols[0], cols[-1]+1)
    return g[sl], m[sl]


def _split(p, frac):
    g, m = p
    rows = np.nonzero(m.any(1))[0]
    r = int(round(rows[0]+(rows[-1]-rows[0]+1)*frac))
    r = min(max(r, rows[0]+1), rows[-1])
    return (g[:r], m[:r]), (g[r:], m[r:])


def _join(top, bottom):
    top, bottom = _trim(*top), _trim(*bottom)
    w = max(top[0].shape[1], bottom[0].shape[1])
    gs, ms = [], []
    for g, m in (top, bottom):
        # centre each part on its own mask centroid so the chromatids line up
        cx = np.nonzero(m)[1].mean()
        left = int(round(w/2-cx))
        left = min(max(left, 0), w-g.shape[1])
        gs.append(np.pad(g, ((0, 0), (left, w-g.shape[1]-left)), constant_values=255))
        ms.append(np.pad(m, ((0, 0), (left, w-m.shape[1]-left))))
    g, m = np.vstack(gs), np.vstack(ms)
    seam = top[0].shape[0]
    sm = ndi.gaussian_filter(np.where(m, g, 255), .6)
    g = g.copy()
    g[max(0, seam-1):seam+1] = sm[max(0, seam-1):seam+1]
    return g, m


def _flip(p):
    return p[0][::-1], p[1][::-1]


def synth(pieces, label, rng):
    """pieces: [9a, 9b, 22a, 22b] (gray, mask). Returns 4 pieces (+ which indices changed)."""
    pieces = [(_flip(p) if rng.random() < .5 else p) for p in pieces]
    if label == 0 and rng.random() < .5:
        return pieces, []
    i9, i22 = int(rng.integers(0, 2)), int(rng.integers(2, 4))
    tip = float(np.clip(rng.normal(*CUT9_TIP), .03, .10))
    keep = float(np.clip(rng.normal(*CUT22_KEEP), .36, .56))
    a9, b9 = _split(pieces[i9], 1-tip)          # b9 = distal 9q tip (bottom)
    a22, b22 = _split(pieces[i22], keep)        # a22 = 22pter->q11, b22 = distal 22q
    out = list(pieces)
    if label == 1:
        out[i9], out[i22] = _join(a9, b22), _join(a22, b9)
    else:
        out[i9], out[i22] = _join(a9, b9), _join(a22, b22)
    return out, [i9, i22]


def _length(p):
    return float(np.ptp(np.nonzero(p[1].any(1))[0])+1)


def render(pieces, rng, train=True, l9=None):
    """4 pieces -> HxW uint8 canvas. Scale: mean chr9 length -> l9 px (train: log-uniform 22..110;
    eval: native length clamped to that range). Homologue order within each pair is shuffled."""
    if train and V2PLUS and rng.random() < .7:
        pieces = _condense(pieces, rng)
    if train and PROFILE in ("v3", "v5") and rng.random() < .6:
        pieces = mask_error(pieces, rng)
    native = np.mean([_length(p) for p in pieces[:2]])
    if l9 is None:
        l9 = float(np.exp(rng.uniform(np.log(22), np.log(110)))) if train else float(np.clip(native, 22, 110))
    s = l9/native
    order = [*(rng.permutation(2)), *(2+rng.permutation(2))] if train else [0, 1, 2, 3]
    canvas = np.full((H, W), 255., np.float32)
    for slot, k in enumerate(order):
        g, m = pieces[k]
        g = np.where(m, g, 255.)
        if train:
            g = ndi.rotate(g, rng.uniform(-8, 8), reshape=True, order=1, cval=255.)
        img = Image.fromarray(g.clip(0, 255).astype(np.uint8))
        nw, nh = max(1, round(img.width*s)), max(1, round(img.height*s))
        if nh > H-4:
            f = (H-4)/nh
            nw, nh = max(1, round(nw*f)), H-4
        if nw > SLOT-2:
            nw = SLOT-2
        img = np.asarray(img.resize((nw, nh), Image.Resampling.LANCZOS), np.float32)
        top, left = (H-nh)//2, slot*SLOT+(SLOT-nw)//2
        canvas[top:top+nh, left:left+nw] = np.minimum(canvas[top:top+nh, left:left+nw], img)
    if train:
        canvas = _style(canvas, rng)
    return canvas.clip(0, 255).astype(np.uint8)


def mask_error(pieces, rng, p_piece=.45):
    """Imitate segmentation errors on real karyograms, independently per chromosome and regardless of label:
    light (G-negative) bands falling below the ink threshold, a clipped end, or a 1-px boundary shift."""
    out = []
    for g, m in pieces:
        if rng.random() >= p_piece or m.sum() < 30:
            out.append((g, m))
            continue
        r = rng.random()
        mm = m.copy()
        if r < .5:
            q = np.quantile(g[m], rng.uniform(.55, .95))
            mm = m & (g <= q)
            it = int(rng.integers(0, 3))
            if it:
                mm = ndi.binary_closing(mm, np.ones((3, 3)), iterations=it)
            mm = ndi.binary_fill_holes(mm) & m
            lab, n = ndi.label(mm, np.ones((3, 3)))
            if n:
                sz = np.bincount(lab.ravel()); sz[0] = 0
                mm = np.isin(lab, np.nonzero(sz >= rng.uniform(.15, 1.)*sz.max())[0])
        elif r < .75:
            rows = np.nonzero(m.any(1))[0]
            k = int(round(len(rows)*rng.uniform(.04, .2)))
            if rng.random() < .5:
                mm[rows[0]:rows[0]+k] = False
            else:
                mm[rows[-1]-k+1:rows[-1]+1] = False
        else:
            mm = ndi.binary_erosion(m) if rng.random() < .6 else ndi.binary_dilation(m) & (g < 250)
        out.append((g, mm) if mm.sum() >= .35*m.sum() else (g, m))
    return out


def _condense(pieces, rng):
    """Bone-marrow metaphases are more condensed than amniotic TVG ones: shorter, wider, fewer resolvable bands.
    One factor per case (all four chromosomes alike), vertical band smoothing proportional to the shortening."""
    f = rng.uniform(.65, 1.)
    wide = rng.uniform(1., 1.3)
    out = []
    for g, m in pieces:
        h, w = g.shape
        nh, nw = max(4, round(h*f)), max(2, round(w*wide))
        gi = Image.fromarray(np.where(m, g, 255.).clip(0, 255).astype(np.uint8)).resize((nw, nh), Image.Resampling.BILINEAR)
        mi = Image.fromarray(m.astype(np.uint8)*255).resize((nw, nh), Image.Resampling.BILINEAR)
        gg = np.asarray(gi, np.float32)
        gg = ndi.gaussian_filter1d(gg, sigma=rng.uniform(0, 2.5)*(1.-f)/.35+1e-3, axis=0)
        mm = np.asarray(mi) > 127
        out.append((np.where(mm, gg, 255.), mm))
    return out


def _style(c, rng):
    """Photometric augmentation toward printed / low-resolution published karyograms."""
    ink = 255.-c
    ink *= rng.uniform(.7, 1.5)
    c = 255.-ink.clip(0, 255)
    c = 255.*(c/255.)**rng.uniform(.6, 1.6)
    if rng.random() < .7:
        c = ndi.gaussian_filter(c, rng.uniform(0, 1.2))
    bg = rng.uniform(200, 255)
    c = c*bg/255.
    c += rng.normal(0, rng.uniform(0, 8), c.shape)
    if V2PLUS and rng.random() < .5:      # render small, display large (low-resolution scan)
        f = rng.uniform(.35, .8)
        small = Image.fromarray(c.clip(0, 255).astype(np.uint8)).resize((max(8, round(W*f)), max(8, round(H*f))),
                                                                        Image.Resampling.BILINEAR)
        c = np.asarray(small.resize((W, H), Image.Resampling.BILINEAR), np.float32)
    if V2PLUS and rng.random() < .3:      # high-contrast print: push toward black/white
        c = 255./(1.+np.exp(-(c-rng.uniform(110, 190))/rng.uniform(12, 30)))
    if rng.random() < .5:
        from io import BytesIO
        buf = BytesIO()
        Image.fromarray(c.clip(0, 255).astype(np.uint8)).save(buf, "JPEG", quality=int(rng.integers(30, 95)))
        c = np.asarray(Image.open(buf), np.float32)
    return c


def contact_sheet(split="val", n=16, seed=0, path=None):
    rng = np.random.default_rng(seed)
    cases = load_bank(split)[:n]
    tiles = []
    for c in cases:
        row = []
        for label in (0, 1):
            pieces, _ = synth(c["pieces"], label, rng)
            row.append(render(pieces, rng, train=True))
        tiles.append(np.hstack([row[0], np.full((H, 6), 0, np.uint8), row[1]]))
    sheet = np.vstack([np.vstack([t, np.full((4, t.shape[1]), 0, np.uint8)]) for t in tiles])
    Image.fromarray(sheet).save(path or ROOT/"outputs/ph_synth_v1_contact.png")
    return path
