"""Holdout piece extraction (Claude, 2026-11-27, fixed before any holdout score):
karyogram_mask, then clipped to the hand-drawn homologue box (+1 px) and reduced to its largest component,
because overlays showed underline / neighbour captures. Returns upright pieces (gray, mask) or None."""
import numpy as np
from scipy import ndimage as ndi


def clipped_mask(photo, box):
    import scope_ef_screening as s
    gray, mask, (l, t, r, b) = s.karyogram_mask(photo, box)
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    keep = np.zeros_like(mask)
    keep[max(0, y1-t-1):y2-t+1, max(0, x1-l-1):x2-l+1] = True
    # Banded high-resolution chromosomes fragment under the threshold: close + fill, then keep every component
    # inside the box with >= 15 % of the largest component's area (2026-11-27 amendment, before any holdout score).
    m = ndi.binary_fill_holes(ndi.binary_closing(mask, np.ones((3, 3)), iterations=2)) & keep
    lab, n = ndi.label(m, np.ones((3, 3)))
    if n == 0:
        return gray, m, (l, t, r, b)
    sizes = np.bincount(lab.ravel()); sizes[0] = 0
    big = np.nonzero(sizes >= .15*sizes.max())[0]
    return gray, ndi.binary_fill_holes(np.isin(lab, big)), (l, t, r, b)


def pieces(photo, boxes):
    from compare_segmented_translocation_v3 import upright_mask
    out = []
    for n in ("9", "22"):
        for box in boxes[n]:
            gray, m, _ = clipped_mask(photo, box)
            p = upright_mask(gray, m) if m.sum() >= 20 else None
            if p is None:
                return None
            out.append((np.asarray(p["gray"], np.float32), np.asarray(p["mask"], bool)))
    return out
