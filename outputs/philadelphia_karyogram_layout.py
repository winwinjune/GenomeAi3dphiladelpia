"""Locate chromosome pairs on a karyogram using the Wellcome print layout."""

import numpy as np
from scipy import ndimage as ndi


# Broad windows above the printed 9 and 22 labels in this layout.
PAIR_WINDOWS = {
    "9": (0.46, 0.35, 0.56, 0.49),
    "22": (0.60, 0.86, 0.685, 0.94),
}
BACKGROUND_DROP = {"9": 32, "22": 25}
BOX_PADDING = {"9": 0.0025, "22": 0.010}


def locate_layout_pairs(photo):
    """Return boxes in original pixels, or mark a pair for review."""
    width, height = photo.size
    if width < 150 or height < 150:
        return {number: {"status": "review_required", "boxes": []} for number in PAIR_WINDOWS}
    gray = photo.convert("L")
    results = {}
    for number, window in PAIR_WINDOWS.items():
        left, top, right, bottom = [
            round(fraction * dimension)
            for fraction, dimension in zip(window, (width, height, width, height))
        ]
        patch = np.asarray(gray.crop((left, top, right, bottom)))
        # Use a light-background threshold to keep faint terminal bands.
        level = float(np.percentile(patch, 80)) - BACKGROUND_DROP[number]
        mask = ndi.gaussian_filter(patch.astype(np.float32), max(0.6, height / 3000)) < level
        labels, _ = ndi.label(mask, structure=np.ones((3, 3)))
        counts = np.bincount(labels.ravel())
        candidates = []
        for label, bounds in enumerate(ndi.find_objects(labels), 1):
            if bounds is None:
                continue
            y, x = bounds
            h, w = y.stop - y.start, x.stop - x.start
            if h < 0.016 * height or w < 0.004 * width or h < 0.85 * w:
                continue
            if counts[label] < 0.20 * h * w:
                continue
            if x.start == 0 or y.start == 0 or x.stop == patch.shape[1] or y.stop == patch.shape[0]:
                continue
            pad = max(2, round(height * BOX_PADDING[number]))
            candidates.append([
                left + max(0, x.start - pad), top + max(0, y.start - pad),
                left + min(patch.shape[1], x.stop + pad),
                top + min(patch.shape[0], y.stop + pad),
            ])
        results[number] = {
            "status": "pair_found" if len(candidates) == 2 else "review_required",
            "boxes": sorted(candidates),
        }
    return results
