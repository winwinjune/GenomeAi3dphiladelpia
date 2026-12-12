"""SCOPE E/F screening for one uploaded photo, with framing range and review status (Claude, 2026-11-25).

AI-side module for the site (Codex wires it into the server; this file does not touch site code).
Fixed E/F heads and thresholds only - no thresholds are changed, G is not used (v35 evaluation: no improvement).
Response contract: outputs/G_framing_training_plan_v35.md §8 (one object per model, framing range over V views).

    from scope_ef_screening import screen
    result = screen(photo, {"9": [box, box], "22": [box, box]}, request_id="...", input_id="...")

Scores are research scores, not diagnostic probabilities. A flagged result is "review suggested", never a diagnosis.
"""
import hashlib
import json
import math
from pathlib import Path

import numpy as np

import framing_views_v35 as fv

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT/"outputs/paper_evidence_v23/fixed_model_plan.json"
MODELS = ("E_length_negative_shape_positive", "F_style_augmented_fit_same_calibration")
POLICY = "V_v35"
SCHEMA = "scope_ef_screening_v1"
NOTICE = ("연구용 점수이며 진단 확률이 아닙니다. 기준 초과는 전문가 검토 권고일 뿐 t(9;22) 확정이 아닙니다. "
          "화면 배치에 따라 판정이 달라질 수 있습니다.")
_ENGINE = None


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Engine:
    """Loads segmentation, frozen encoder and fixed E/F heads once."""
    def __init__(self):
        import review_reference_masks_v8 as review
        from evaluate_normal37_v3 import score
        plan = json.loads(PLAN.read_text(encoding="utf8"))
        self.heads, self.policy = {}, {}
        for name in MODELS:
            h = plan["heads"][name]
            if _sha(h["path"]) != h["sha256"]:
                raise ValueError("Fixed head changed: "+name)
            with np.load(h["path"], allow_pickle=False) as f:
                self.heads[name] = {k: f[k].copy() for k in f.files}
            if float(self.heads[name]["threshold"]) != h["threshold"]:
                raise ValueError("Threshold changed: "+name)
            self.policy[name] = f"{name[0]}_fixed_sha{h['sha256'][:8]}"
        _, _, segmentation = review.context(review.DEFAULT_AUDIT)
        self.predictor = review.Predictor(segmentation)
        try:
            self.encoder = review.ImageFeatures()
            self.encoder_missing = None
        except FileNotFoundError as error:  # repository copy without the 1.2 GB TVG base classifier
            self.encoder, self.encoder_missing = None, str(error)
        self.score = score

    def scores(self, pieces, side, dx=0, dy=0):
        return self.scores_many([(pieces, side, dx, dy)])[0]

    def scores_many(self, jobs):
        """Score many (pieces, side, dx, dy) jobs. Deliberately one ImageFeatures call (batch of 8 images) per job:
        a batched bf16 forward changed scores by up to 0.066 and broke reproduction of the saved E/F scores (22/26),
        and the fixed thresholds were calibrated with this exact path (2026-11-25 check)."""
        out = []
        for pieces, side, dx, dy in jobs:
            imgs, reason = fv.images(pieces, side, dx, dy)
            if imgs is None:
                out.append((None, reason))
                continue
            feature = self.encoder(imgs)
            out.append(({n: float(self.score(feature, h)) for n, h in self.heads.items()}, None))
        return out


def engine():
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = Engine()
    return _ENGINE


def auto_pieces(photo, boxes, eng=None, arm="learned"):
    """Automatic-mask pieces in order chr9_0, chr9_1, chr22_0, chr22_1, with the same scorability rules as
    compare_segmented_translocation_v3.prepare_case. arm='learned' (segmentation model, primary) or
    'heuristic' (threshold tracing, used only as a mask-sensitivity cross-check). Returns (pieces|None, records)."""
    from compare_segmented_translocation_v3 import upright_mask
    from audit_synthetic_masks_v2 import trace
    eng = eng or engine()
    pieces, records = [], []
    for number in ("9", "22"):
        for index, box in enumerate(boxes[number]):
            if arm == "learned":
                learned = eng.predictor.predict(photo, box)
                gray, mask, bounds = learned["old"]["gray"], learned["selected"], learned["old"]["bounds"]
                flags = list(learned["record"]["flags"])
            elif arm == "karyogram":
                gray, mask, bounds = karyogram_mask(photo, box)
                flags = []
            else:
                base = trace(photo, box, .15)
                gray, mask, bounds = base["gray"], base["mask"], base["bounds"]
                flags = [base["record"]["reason"]] if base["record"]["reason"] != "no_edge_or_size_flag" else []
            x1, y1, x2, y2 = map(int, map(round, box))
            left, top = bounds[:2]
            area = int(mask.sum())
            inside = int(mask[y1-top:y2-top, x1-left:x2-left].sum())/max(1, area)
            edge = bool(mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any())
            reason = "small_mask" if area < 20 else "crop_edge" if edge else "outside_box" if inside < .65 else None
            piece = upright_mask(gray, mask) if reason is None else None
            if piece is None and reason is None:
                reason = "rotation_failed"
            records.append(dict(id=f"chr{number}_{index}", box=list(map(float, box)), scorable=reason is None,
                                reason=reason, review_flags=flags, mask_area=area,
                                bounds=[int(v) for v in bounds], mask_png_base64=encode_mask(mask), _raw=(gray, mask)))
            pieces.append(piece)
    return (pieces if all(p is not None for p in pieces) else None), records


def karyogram_mask(photo, box):
    """White-background threshold mask for printed karyograms: crop = box padded by 25%, coloured pixels ignored,
    largest connected component overlapping the box. On the 13 real panels (52 chromosomes) its median IoU with the
    reviewed masks was 0.83 vs 0.61 for the TVG-trained segmentation model (2026-11-25 check).
    Returns (gray float32, mask bool, bounds [l,t,r,b])."""
    from scipy import ndimage as ndi
    x1, y1, x2, y2 = map(int, map(round, box))
    pw, ph = x2-x1, y2-y1
    l, t = max(0, x1-pw//4), max(0, y1-ph//4)
    r, b = min(photo.width, x2+pw//4), min(photo.height, y2+ph//4)
    crop = photo.crop((l, t, r, b))
    rgb = np.asarray(crop.convert("RGB"), np.float32)
    g = np.where(rgb.max(2)-rgb.min(2) > 60, 255., rgb.mean(2))
    bg, dark = float(np.percentile(g, 90)), float(np.percentile(g, 2))
    m = ndi.gaussian_filter(g, .8) < bg-max(20., (bg-dark)*.22)
    m = ndi.binary_fill_holes(ndi.binary_closing(m, np.ones((3, 3))))
    lab, n = ndi.label(m, np.ones((3, 3)))
    gray = np.asarray(crop.convert("L"), dtype=np.float32)
    if n == 0:
        return gray, np.zeros(gray.shape, bool), [l, t, r, b]
    inbox = lab[y1-t:y2-t, x1-l:x2-l]
    counts = np.bincount(inbox.ravel(), minlength=n+1)
    counts[0] = 0
    return gray, lab == int(counts.argmax()), [l, t, r, b]


def split_pair(photo, region):
    """One box around a homologue PAIR -> two homologue boxes (left, right), or (None, reason).
    Light-background threshold inside the region; if the two largest components are both substantial they are the
    homologues; if the homologues touch (one dominant component), the component is cut at the thinnest column in the
    middle 25-75% of its width (side-by-side layout). Intended for printed karyograms and for the site's
    'draw one box per pair' input."""
    from scipy import ndimage as ndi
    l, t, r, b = map(int, map(round, region))
    l, t = max(0, l), max(0, t)
    r, b = min(photo.width, r), min(photo.height, b)
    if r-l < 6 or b-t < 6:
        return None, "region_too_small"
    rgb = np.asarray(photo.crop((l, t, r, b)).convert("RGB"), np.float32)
    g = np.where(rgb.max(2)-rgb.min(2) > 60, 255., rgb.mean(2))
    bg, dark = float(np.percentile(g, 90)), float(np.percentile(g, 2))
    m = ndi.binary_fill_holes(ndi.gaussian_filter(g, .8) < bg-max(20., (bg-dark)*.22))
    lab, n = ndi.label(m, np.ones((3, 3)))
    if n == 0:
        return None, "no_foreground"
    areas = np.bincount(lab.ravel())[1:]
    order = np.argsort(areas)[::-1]
    if n >= 2 and areas[order[1]] >= .25*areas[order[0]]:
        parts = [lab == order[0]+1, lab == order[1]+1]
        method = "two_components"
    else:
        comp = lab == order[0]+1
        cols = comp.sum(0)
        xs = np.nonzero(cols)[0]
        x0, x1 = xs.min(), xs.max()
        lo, hi = x0+int(.25*(x1-x0)), x0+int(.75*(x1-x0))
        if hi <= lo:
            return None, "pair_not_separable"
        cut = lo+int(np.argmin(cols[lo:hi+1]))
        left, right = comp.copy(), comp.copy()
        left[:, cut:] = False
        right[:, :cut] = False
        if left.sum() < .25*right.sum() or right.sum() < .25*left.sum():
            return None, "pair_not_separable"
        parts = [left, right]
        method = "column_cut"
    boxes = []
    for p in parts:
        ys, xs = np.nonzero(p)
        boxes.append([l+int(xs.min())-2, t+int(ys.min())-2, l+int(xs.max())+3, t+int(ys.max())+3])
    boxes = [[max(0, x1), max(0, y1), min(photo.width, x2), min(photo.height, y2)] for x1, y1, x2, y2 in boxes]
    return dict(boxes=sorted(boxes, key=lambda q: q[0]), method=method), None


def screen_pair_regions(photo, regions, request_id=None, input_id=None, eng=None, mask_arm="karyogram"):
    """Site input with one box per pair: {"9": [l,t,r,b], "22": [l,t,r,b]} -> split_pair -> screen()."""
    boxes, how = {}, {}
    for n in ("9", "22"):
        res, reason = split_pair(photo, regions[n])
        if res is None:
            eng = eng or engine()
            return dict(schema=SCHEMA, request_id=request_id, input_id=input_id, notice=NOTICE, chromosomes=[],
                        models=_held_models(eng, request_id, input_id, "auto", "pair_split_failed", [f"chr{n}:{reason}"]),
                        overall=dict(status="held", reason="pair_split_failed"), next_step="select_boxes")
        boxes[n], how[n] = res["boxes"], res["method"]
    result = screen(photo, boxes, request_id=request_id, input_id=input_id, eng=eng, mask_arm=mask_arm)
    result["boxes"], result["pair_split"] = boxes, how
    return result


def white_background(photo):
    """Printed figure / karyogram on a light background (vs a metaphase photo)."""
    g = np.asarray(photo.convert("L").resize((256, max(1, round(256*photo.height/photo.width)))), np.float32)
    return float(np.percentile(g, 60)) >= 235


def encode_mask(mask):
    """Binary mask (crop coordinates = bounds) as base64 PNG, so the site can draw and edit it."""
    import base64
    from io import BytesIO
    from PIL import Image
    buf = BytesIO()
    Image.fromarray(np.asarray(mask, dtype=np.uint8)*255).save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def decode_mask(text):
    """Inverse of encode_mask: base64 PNG -> 2-D bool array."""
    import base64
    from io import BytesIO
    from PIL import Image
    with Image.open(BytesIO(base64.b64decode(text))) as im:
        return np.asarray(im.convert("L")) > 127


def mask_pieces(photo, masks):
    """User-corrected masks -> pieces. masks: list of 4 dicts in order chr9_0, chr9_1, chr22_0, chr22_1,
    each {"id", "bounds": [left, top, right, bottom], "mask": 2-D bool array of shape (bottom-top, right-left)}.
    Gray comes from the photo crop (same as the reviewed-mask path used for the 13 real panels)."""
    from compare_segmented_translocation_v3 import upright_mask
    expected = ["chr9_0", "chr9_1", "chr22_0", "chr22_1"]
    if [m.get("id") for m in masks] != expected:
        raise ValueError("Masks must be chr9_0, chr9_1, chr22_0, chr22_1 in order")
    pieces, records = [], []
    for m in masks:
        left, top, right, bottom = map(int, m["bounds"])
        if not (0 <= left < right <= photo.width and 0 <= top < bottom <= photo.height):
            raise ValueError("Mask bounds outside the image: "+m["id"])
        mask = decode_mask(m["mask_png_base64"]) if "mask_png_base64" in m else np.asarray(m["mask"], dtype=bool)
        gray = np.asarray(photo.crop((left, top, right, bottom)).convert("L"), dtype=np.float32)
        if mask.shape != gray.shape:
            raise ValueError("Mask shape does not match bounds: "+m["id"])
        area = int(mask.sum())
        piece = upright_mask(gray, mask) if area >= 20 else None
        reason = None if piece is not None else ("small_mask" if area < 20 else "rotation_failed")
        records.append(dict(id=m["id"], box=None, bounds=[left, top, right, bottom], scorable=piece is not None,
                            reason=reason, review_flags=[], mask_area=area, _raw=(gray, mask)))
        pieces.append(piece)
    return (pieces if all(p is not None for p in pieces) else None), records


def _held_models(eng, request_id, input_id, mask_source, reason, detail):
    return [dict(request_id=request_id, input_id=input_id, model_id=n, score_method="single",
                 threshold_policy_id=eng.policy[n], threshold=float(eng.heads[n]["threshold"]),
                 mask_source=mask_source, frame="primary", baseline_canvas_side=None, actual_canvas_side=None,
                 score=None, exceeds=None,
                 framing=dict(policy_id=POLICY, n_expected=len(fv.V_VIEWS), n_valid=0, excluded=[], range=None,
                              range_partial=False, stable=None, views={}),
                 status="held", reason=reason, detail=detail) for n in MODELS]


def _baseline_flags(pieces, eng):
    side = max(max(p["gray"].shape) for p in pieces)+12
    s, _ = eng.scores(pieces, side)
    return {n: dict(score=s[n], exceeds=bool(s[n] > float(eng.heads[n]["threshold"]))) for n in MODELS}


def _finite(x):
    return x if x is not None and math.isfinite(x) else None


def model_objects(pieces, base_side, eng, mask_source, frame="primary", request_id=None, input_id=None):
    """One §8 object per model from 4 upright pieces on base side S, scoring every V view."""
    results = eng.scores_many([(pieces, *fv.geometry(v, base_side)) for v in fv.V_VIEWS])
    per_view = {v["id"]: (s, reason, fv.side_of(v, base_side)) for v, (s, reason) in zip(fv.V_VIEWS, results)}
    out = []
    for name in MODELS:
        t = float(eng.heads[name]["threshold"])
        base, base_reason, _ = per_view["baseline"]
        excluded = [dict(framing_id=vid, reason=r) for vid, (s, r, _) in per_view.items() if s is None]
        valid = {vid: s[name] for vid, (s, _, _) in per_view.items() if s is not None}
        score = _finite(base[name]) if base else None
        complete = len(valid) == len(fv.V_VIEWS)
        flags = {vid: val > t for vid, val in valid.items()}
        if base is None:
            status, reason, stable = "held", base_reason or "frame_overflow", None
        elif not complete:
            status, reason, stable = "review", "framing_incomplete", None
        elif len(set(flags.values())) > 1:
            status, reason, stable = "review", "framing_unstable", False
        else:
            stable = True
            status, reason = ("suspect", None) if score > t else ("not_met", None)
        out.append(dict(
            request_id=request_id, input_id=input_id, model_id=name, score_method="single",
            threshold_policy_id=eng.policy[name], threshold=t, mask_source=mask_source, frame=frame,
            baseline_canvas_side=int(base_side), actual_canvas_side=int(base_side) if base else None,
            score=score, exceeds=None if score is None else bool(score > t),
            framing=dict(policy_id=POLICY, n_expected=len(fv.V_VIEWS), n_valid=len(valid), excluded=excluded,
                         range=None if not valid else dict(min=min(valid.values()), max=max(valid.values())),
                         range_partial=bool(valid) and not complete, stable=stable,
                         views={vid: dict(score=valid.get(vid), exceeds=flags.get(vid), canvas_side=cs)
                                for vid, (_, _, cs) in per_view.items()}),
            status=status, reason=reason))
    return out


def screen(photo, boxes, request_id=None, input_id=None, eng=None, masks=None, mask_arm=None):
    """E/F screening of one RGB PIL photo with two chr9 and two chr22 boxes [x1,y1,x2,y2].
    masks=None: automatic learned masks, plus a heuristic-mask cross-check (mask_check).
    masks=[...]: user-corrected masks (see mask_pieces); no cross-check, mask_source='user_reviewed'."""
    eng = eng or engine()
    mask_source = "auto" if masks is None else "user_reviewed"
    # mask_arm='karyogram' for printed karyograms (threshold masks were closer to reviewed masks on real figures);
    # default 'learned' = the TVG-trained segmentation used to build E/F's training inputs (metaphase photos).
    # Background brightness cannot tell them apart (36/37 TVG photos are light-background), so the caller decides.
    arm = mask_arm or "learned"
    pieces, records = auto_pieces(photo, boxes, eng, arm=arm) if masks is None else mask_pieces(photo, masks)
    result = dict(schema=SCHEMA, request_id=request_id, input_id=input_id, notice=NOTICE, mask_source=mask_source,
                  chromosomes=records, mask_review_suggested=any(r["review_flags"] for r in records))
    if pieces is None:
        bad = [f"{r['id']}:{r['reason']}" for r in records if not r["scorable"]]
        result["models"] = _held_models(eng, request_id, input_id, mask_source, "mask_unscorable", bad)
        result["overall"] = dict(status="held", reason="mask_unscorable")
        result["next_step"] = "correct_masks"
        _strip(records)
        return result
    if eng.encoder is None:
        # E/F are auxiliary scores; without the base classifier they are held, the rest of the result is unchanged
        result["models"] = _held_models(eng, request_id, input_id, mask_source, "encoder_not_installed",
                                         [eng.encoder_missing])
        result["overall"] = dict(status="held", reason="encoder_not_installed")
        import scope_evidence_v1 as evidence_module
        result["evidence"] = evidence_module.evidence(pieces)
        result["evidence"]["figure_png_base64"] = evidence_module.evidence_figure(pieces, result["evidence"])
        import scope_inspect_v1
        result["inspection"] = scope_inspect_v1.inspect(pieces)
        result["preliminary"] = masks is None
        if masks is None:
            result["mask_method"] = arm
            result["next_step"] = "confirm_masks"
        _strip(records)
        return result
    base_side = max(max(p["gray"].shape) for p in pieces)+12
    result["models"] = model_objects(pieces, base_side, eng, mask_source, request_id=request_id, input_id=input_id)
    add_uncertainty(result["models"], pieces, records, eng)
    result["overall"] = overall(result["models"])
    # interpretable pair-size evidence (reference: normal TVG train pairs); informational, never changes status
    import scope_evidence_v1 as evidence_module
    result["evidence"] = evidence_module.evidence(pieces)
    result["evidence"]["figure_png_base64"] = evidence_module.evidence_figure(pieces, result["evidence"])
    # detail view material (images, band profiles). The derivative-structure comparison is NOT sent: on the 13 panels
    # it fitted normals as well as positives (2026-11-26), so it is not shown as evidence.
    import scope_inspect_v1
    result["inspection"] = scope_inspect_v1.inspect(pieces)
    # On the 13 real panels, automatic vs reviewed masks changed the overall status in 6/13 (2026-11-25 check),
    # so an automatic-mask result is always preliminary until the user confirms or corrects the masks.
    result["preliminary"] = masks is None
    if masks is None:
        result["mask_method"] = arm
        result["mask_check"] = mask_check(photo, boxes, eng, result["models"],
                                          other="learned" if arm == "karyogram" else "heuristic")
        if result["mask_check"]["sensitive"] and result["overall"]["status"] != "held":
            result["overall"] = dict(status="review", reason="mask_sensitive")
        result["next_step"] = "confirm_masks"
    _strip(records)
    return result


def _strip(records):
    for r in records:
        r.pop("_raw", None)


MASK_VARIANTS = ("original", "erode", "dilate")


def variant_pieces(records):
    """Piece sets for the original masks and for all four masks eroded / dilated by r = max(1, 1% of the mask's
    longer side) - the size of a typical boundary disagreement. Returns {name: pieces|None}."""
    from scipy import ndimage as ndi
    from compare_segmented_translocation_v3 import upright_mask
    out = {}
    for name in MASK_VARIANTS:
        pieces = []
        for rec in records:
            gray, mask = rec["_raw"]
            ys, xs = np.nonzero(mask)
            r = max(1, round(.01*max(np.ptp(ys)+1, np.ptp(xs)+1))) if len(ys) else 1
            k = np.ones((2*r+1, 2*r+1), bool)
            m = mask if name == "original" else (ndi.binary_erosion(mask, k) if name == "erode" else ndi.binary_dilation(mask, k))
            pieces.append(upright_mask(gray, m) if m.sum() >= 20 else None)
        out[name] = pieces if all(p is not None for p in pieces) else None
    return out


def add_uncertainty(models, pieces, records, eng):
    """Joint mask x framing range: 3 mask variants x 9 V views per model. stable = every valid combination gives the
    same decision. A framing-stable result whose decision flips under a 1-pixel-scale mask change becomes
    review/mask_unstable. This is a sensitivity range, not a confidence interval."""
    sets = variant_pieces(records)
    scores = {n: [] for n in MODELS}
    excluded = []
    jobs, tags = [], []
    for vname, ps in sets.items():
        if ps is None:
            excluded.append(dict(variant=vname, reason="mask_unscorable"))
            continue
        side = max(max(p["gray"].shape) for p in ps)+12
        for v in fv.V_VIEWS:
            jobs.append((ps, *fv.geometry(v, side)))
            tags.append((vname, v["id"]))
    for (vname, vid), (s, reason) in zip(tags, eng.scores_many(jobs)):
        if s is None:
            excluded.append(dict(variant=vname, framing_id=vid, reason=reason))
            continue
        for n in MODELS:
            scores[n].append(s[n])
    expected = len(MASK_VARIANTS)*len(fv.V_VIEWS)
    for m in models:
        vals, t = scores[m["model_id"]], m["threshold"]
        decisions = {v > t for v in vals}
        complete = len(vals) == expected
        stable = None if not complete else len(decisions) == 1
        m["uncertainty"] = dict(policy_id="mask3xV_v1", n_expected=expected, n_valid=len(vals), excluded=excluded,
                                range=None if not vals else dict(min=min(vals), max=max(vals)), stable=stable)
        if m["status"] in ("suspect", "not_met") and stable is False:
            m["status"], m["reason"] = "review", "mask_unstable"
        elif m["status"] in ("suspect", "not_met") and stable is None:
            m["status"], m["reason"] = "review", "uncertainty_incomplete"


def mask_check(photo, boxes, eng, models, other="heuristic"):
    """Score the same boxes with heuristic masks at the baseline frame. If either model's above/below-threshold
    decision differs from the learned-mask baseline (or heuristic masks are unscorable), the result is mask-sensitive.
    This is a cross-check only; heuristic scores are never reported as the result."""
    pieces, records = auto_pieces(photo, boxes, eng, arm=other)
    if pieces is None:
        return dict(sensitive=True, reason=other+"_unscorable", method=other,
                    detail=[f"{r['id']}:{r['reason']}" for r in records if not r["scorable"]])
    heur = _baseline_flags(pieces, eng)
    learned = {m["model_id"]: m["exceeds"] for m in models}
    differs = [n for n in MODELS if learned[n] is not None and heur[n]["exceeds"] != learned[n]]
    return dict(sensitive=bool(differs), reason="decision_differs" if differs else None, method=other,
                models_differing=differs, other_baseline=heur)


DETECTOR = ROOT/"work/tvg-detector-package"
CHR22_SECOND_MIN = 0.50   # same rule as the current server (serve_philadelphia_screening.CHR22_REVIEW_SCORE)
CANDIDATE_LIMIT = 10


def detect_boxes(photo, layout="auto"):
    """Find two chr9 and two chr22 boxes. Returns dict(status, reason, boxes|None, candidates)."""
    import sys
    if layout == "wellcome":
        if str(ROOT/"outputs") not in sys.path:
            sys.path.insert(0, str(ROOT/"outputs"))
        from philadelphia_karyogram_layout import locate_layout_pairs
        found = locate_layout_pairs(photo)
        ok = all(found[n]["status"] == "pair_found" for n in ("9", "22"))
        return dict(status="found" if ok else "review", reason=None if ok else "layout_pair_not_found",
                    boxes={n: found[n]["boxes"] for n in ("9", "22")} if ok else None,
                    candidates={n: [dict(box_xyxy=b) for b in found[n]["boxes"]] for n in ("9", "22")}, method="layout")
    if layout in ("karyogram", "auto"):
        import karyogram_detect_v1 as kd
        found = kd.detect(photo)
        if found["boxes"] is not None or found["candidates"] or layout == "karyogram":
            # several karyograms in one figure -> review; candidate box sets are offered for the user to pick
            return dict(status=found["status"], reason=found["reason"], boxes=found["boxes"],
                        candidates={"karyograms": found["candidates"]},
                        method="karyogram_"+(found["layout"] or "layout"))
        layout = "metaphase"                          # auto: fall back to the metaphase detector
    if layout != "metaphase":
        raise ValueError("Choose a supported layout")
    if str(DETECTOR) not in sys.path:
        sys.path.insert(0, str(DETECTOR))
    from detect_tvg_9_22 import detect
    ranked = detect(photo, DETECTOR/"tvg_9_22_detector.pt", include_below_threshold=True)
    candidates, boxes, problems = {}, {}, []
    for n in ("9", "22"):
        rows = sorted((r for r in ranked if r["chromosome"] == f"chr{n}"), key=lambda r: r["score"], reverse=True)
        candidates[n] = [dict(rank=i, score=float(r["score"]), passes_threshold=r["passes_threshold"],
                              box_xyxy=r["box_xyxy"]) for i, r in enumerate(rows[:CANDIDATE_LIMIT], 1)]
        passing = [r for r in rows if r["passes_threshold"]]
        if len(passing) != 2:
            problems.append(f"chr{n}_count_{len(passing)}")
        else:
            boxes[n] = [list(map(float, r["box_xyxy"])) for r in passing]
    if not problems and len(candidates["22"]) >= 2 and candidates["22"][1]["score"] < CHR22_SECOND_MIN:
        problems.append("chr22_low_score")
    if problems:
        return dict(status="review", reason=",".join(problems), boxes=None, candidates=candidates, method="detector")
    return dict(status="found", reason=None, boxes=boxes, candidates=candidates, method="detector")


def analyze_photo(photo, layout="auto", request_id=None, input_id=None, eng=None):
    """Photo only: detect chr9/chr22, then E/F screening. If detection is not clean, return candidates and
    status 'held' so the user can correct the boxes and call screen(photo, boxes)."""
    detection = detect_boxes(photo, layout)
    if detection["boxes"] is None:
        return dict(schema=SCHEMA, request_id=request_id, input_id=input_id, notice=NOTICE,
                    detection=detection, chromosomes=[], models=[],
                    overall=dict(status="held", reason="detection_"+detection["status"]+":"+detection["reason"]),
                    next_step="select_boxes")
    arm = "karyogram" if detection["method"].startswith("karyogram") or detection["method"] == "layout" else "learned"
    result = screen(photo, detection["boxes"], request_id=request_id, input_id=input_id, eng=eng, mask_arm=arm)
    result["detection"] = detection
    result["boxes"] = detection["boxes"]
    # Automatic boxes can land on the wrong chromosome; the site must show them for user confirmation.
    result["boxes_need_confirmation"] = True
    return result


def overall(models):
    """Conservative summary across E and F for the headline: any held -> held; any review or disagreement -> review."""
    st = [m["status"] for m in models]
    if "held" in st:
        return dict(status="held", reason=next(m["reason"] for m in models if m["status"] == "held"))
    if "review" in st:
        return dict(status="review", reason=next(m["reason"] for m in models if m["status"] == "review"))
    if len(set(st)) > 1:
        return dict(status="review", reason="model_disagreement")
    return dict(status=st[0], reason=None)


def selftest(limit=None):
    """GPU check: reviewed-mask real panels -> baseline E/F must reproduce the saved v26/v31 scores (tol .02)."""
    import canvas_scale_probe_v31 as probe
    eng = engine()
    entries = probe._pieces()
    rows = []
    for src, e in list(sorted(entries.items()))[:limit]:
        side, saved, frame = probe._reference(e)
        objs = model_objects(e["pieces"], side, eng, "user_reviewed", frame=frame)
        for o in objs:
            ref = saved.get(o["model_id"])
            rows.append(dict(source=src, model=o["model_id"][0], saved=ref, score=o["score"],
                             ok=ref is not None and o["score"] is not None and abs(o["score"]-ref) <= .02,
                             status=o["status"], reason=o["reason"], n_valid=o["framing"]["n_valid"],
                             range=o["framing"]["range"]))
    bad = [r for r in rows if not r["ok"]]
    for r in rows:
        rg = r["range"]
        print(f"{r['source']:<28} {r['model']} saved {r['saved']:+.3f} now {r['score']:+.3f} "
              f"{'OK ' if r['ok'] else 'BAD'} {r['status']:<8} {r['reason'] or '':<17} "
              f"range [{rg['min']:+.2f},{rg['max']:+.2f}] n={r['n_valid']}")
    print("reproduced:", len(rows)-len(bad), "/", len(rows))
    return rows
