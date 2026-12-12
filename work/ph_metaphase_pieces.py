"""chr9/chr22 pieces from a METAPHASE photo, made exactly like the TVG piece bank the t(9;22) CNN was trained on
(ph_data_v1.extract): clean threshold isolation first (synthetic_pair_v2.prepare); if a neighbour touches, the
box-conditioned TVG U-Net mask with the same rejection rules, then uprighting (Claude, 2026-12-01).

    pieces(photo, boxes) -> ([(gray float32, mask bool) x4 in order 9a, 9b, 22a, 22b], status) or (None, status)
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
_PRED = None


def scaled(boxes, f, W, H):
    """Every box scaled by f about its centre, clipped to the photo."""
    out = {}
    for n, bs in boxes.items():
        out[n] = []
        for x1, y1, x2, y2 in bs:
            cx, cy, w, h = (x1+x2)/2, (y1+y2)/2, (x2-x1)*f, (y2-y1)*f
            out[n].append([max(0, cx-w/2), max(0, cy-h/2), min(W, cx+w/2), min(H, cy+h/2)])
    return out


def _predictor():
    global _PRED
    if _PRED is None:
        sys.path.insert(0, str(ROOT/"work"))
        import review_reference_masks_v8 as review
        _, _, segmentation = review.context(review.DEFAULT_AUDIT)
        _PRED = review.Predictor(segmentation)
    return _PRED


def pieces(photo, boxes):
    sys.path.insert(0, str(ROOT/"work"))
    from compare_segmented_translocation_v3 import upright_mask
    from synthetic_pair_v2 import prepare
    out, status = [], {}
    for n in ("9", "22"):
        for i, box in enumerate(boxes[n]):
            key = f"{n}_{i}"
            piece, _ = prepare(photo, list(map(float, box)))
            method = "threshold"
            if piece is None:
                method = "unet"
                try:
                    res = _predictor().predict(photo, list(map(float, box)))
                except (IndexError, ValueError):
                    status[key] = "trace_failed"
                    return None, status
                r = res["record"]
                if ("small_mask" in r["flags"] or "crop_edge" in r["flags"] or r["inside_fraction"] < .65
                        or min(r["span_x"], r["span_y"]) < .5):
                    status[key] = "unet_rejected"
                    return None, status
                piece = upright_mask(res["old"]["gray"], res["selected"])
            if piece is None:
                status[key] = "upright_failed"
                return None, status
            g = np.asarray(piece["gray"]).clip(0, 255).astype(np.uint8).astype(np.float32)
            out.append((g, np.asarray(piece["mask"], bool)))
            status[key] = method
    return out, status
