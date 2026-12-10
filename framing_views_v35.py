"""Shared framing-view definitions for G plan v35 (Claude, 2026-11-24). No model weights here.

Spec: outputs/G_framing_training_plan_v35.md §3-§5.
A view a = (side rule, dx, dy) applied to base side S:
    margin m  -> S+m ;  scale k -> int(round(S*k)) (Python 3 round) ;  shift (dx,dy) common to all 4 pieces.
Paste offset per piece: ((side-w)//2+dx, (side-h)//2+dy); every piece must fit fully or the view is invalid.
Averaged scorer: a∘v = A side rule applied to S_v (=v side rule on S), shift taken from v.
"""
import numpy as np
from PIL import Image

RULES_VERSION = "v35-views:int_round,common_shift,invalid_skip,T_dedupe_reweight,A_all_or_null,V_drop"


def view(vid, margin=None, scale=None, dx=0, dy=0):
    return dict(id=vid, margin=margin, scale=scale, dx=dx, dy=dy)


BASELINE = view("baseline")
T_VIEWS = (BASELINE, view("m-4", margin=-4), view("m-2", margin=-2), view("m+2", margin=2), view("m+4", margin=4),
           view("x1.15", scale=1.15), view("x1.3", scale=1.3), view("x1.5", scale=1.5), view("shift+2+2", dx=2, dy=2))
A_VIEWS = (BASELINE, view("m-2", margin=-2), view("m+2", margin=2), view("x1.25", scale=1.25), view("x1.5", scale=1.5))
V_VIEWS = (BASELINE, view("m-1", margin=-1), view("m+1", margin=1), view("m-3", margin=-3), view("m+3", margin=3),
           view("x1.2", scale=1.2), view("x1.4", scale=1.4), view("x1.75", scale=1.75), view("shift-1+1", dx=-1, dy=1))


def side_of(v, base_side):
    if v["scale"] is not None:
        return int(round(base_side*v["scale"]))
    return base_side+(v["margin"] or 0)


def geometry(v, base_side):
    """(side, dx, dy) of a single view."""
    return side_of(v, base_side), v["dx"], v["dy"]


def compose(a, v, base_side):
    """Geometry of a∘v: v's side rule on S, then a's side rule on S_v; shift from v (A has no shift)."""
    if a["dx"] or a["dy"]:
        raise ValueError("A views must not shift")
    return side_of(a, side_of(v, base_side)), v["dx"], v["dy"]


def offsets(pieces, side, dx, dy):
    """Per-piece paste offsets or (None, reason)."""
    result = []
    for p in pieces:
        h, w = p["gray"].shape
        ox, oy = (side-w)//2+dx, (side-h)//2+dy
        if w > side or h > side:
            return None, "would_clip"
        if ox < 0 or oy < 0 or ox+w > side or oy+h > side:
            return None, "shift_out_of_bounds"
        result.append((ox, oy))
    return result, None


def images(pieces, side, dx=0, dy=0):
    """Same rendering as synthetic_pair_v2.images, with an optional common shift. Returns (list|None, reason)."""
    places, reason = offsets(pieces, side, dx, dy)
    if places is None:
        return None, reason
    out = []
    for p, (ox, oy) in zip(pieces, places):
        pixels = np.where(p["mask"], p["gray"], 255).clip(0, 255).astype(np.uint8)
        canvas = Image.new("RGB", (side, side), "white")
        canvas.paste(Image.fromarray(pixels).convert("RGB"), (ox, oy))
        out.append(canvas)
    return out, None


def describe(views):
    return [dict(v) for v in views]


def self_check():
    """CPU-only sanity checks; raises on failure."""
    import synthetic_pair_v2 as synth
    rng = np.random.default_rng(0)
    pieces = []
    for h, w in ((41, 17), (40, 18), (23, 11), (22, 12)):
        gray = rng.integers(0, 255, (h, w)).astype(np.float32)
        mask = rng.random((h, w)) > .2
        pieces.append(dict(gray=gray, mask=mask))
    side = max(max(p["gray"].shape) for p in pieces)+12
    ref = synth.images(pieces, side)
    mine, reason = images(pieces, side)
    assert reason is None and all(np.array_equal(np.asarray(a), np.asarray(b)) for a, b in zip(ref, mine)), "baseline render differs"
    assert images(pieces, 41-1)[1] == "would_clip"
    assert images(pieces, 41, dy=1)[1] == "shift_out_of_bounds"
    assert compose(A_VIEWS[3], V_VIEWS[5], 50) == (int(round(int(round(50*1.2))*1.25)), 0, 0)
    assert compose(A_VIEWS[1], V_VIEWS[8], 50) == (48, -1, 1)
    for name, vs in (("T", T_VIEWS), ("A", A_VIEWS), ("V", V_VIEWS)):
        assert len({v["id"] for v in vs}) == len(vs), name
    return "framing_views_v35 self-check OK"
