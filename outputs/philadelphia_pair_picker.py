"""Rank derivative candidates from two unlabeled boxes for each chromosome.

Both boxes must come from the same unscaled image. The caller supplies chromosome
numbers and boxes. The function returns a ranking under the t(9;22) hypothesis.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra


def thin(mask):
    mask = mask.copy()
    while True:
        changed = False
        for phase in (0, 1):
            center = mask[1:-1, 1:-1]
            p = [mask[:-2, 1:-1], mask[:-2, 2:], mask[1:-1, 2:], mask[2:, 2:],
                 mask[2:, 1:-1], mask[2:, :-2], mask[1:-1, :-2], mask[:-2, :-2]]
            count = np.sum(p, axis=0)
            transitions = np.sum([~a & b for a, b in zip(p, p[1:] + p[:1])], axis=0)
            triples = [(0, 2, 4), (2, 4, 6)] if phase == 0 else [(0, 2, 6), (0, 4, 6)]
            remove = center & (count >= 2) & (count <= 6) & (transitions == 1)
            for a, b, c in triples:
                remove &= ~(p[a] & p[b] & p[c])
            if remove.any():
                center[remove] = False
                changed = True
        if not changed:
            return mask


def measure_axis(crop, contrast_fraction=0.18, *, include_profile=False, selected_mask=None):
    gray = np.asarray(crop.convert("L"), dtype=np.float32)
    if selected_mask is None:
        border = np.concatenate((gray[0], gray[-1], gray[:, 0], gray[:, -1]))
        background = float(np.median(border))
        contrast = background - float(np.percentile(gray, 3))
        if contrast < 12:
            return None
        foreground = ndi.gaussian_filter(gray, 0.6) < background - max(6, contrast * contrast_fraction)
        labels, count = ndi.label(foreground, np.ones((3, 3)))
        if count == 0:
            return None
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        selected_mask = ndi.binary_fill_holes(labels == sizes.argmax())
    else:
        selected_mask = np.asarray(selected_mask, dtype=bool)
        if selected_mask.shape != gray.shape:
            raise ValueError("Selected mask must have the same shape as the crop")
    mask = np.pad(selected_mask, 1)
    points = np.argwhere(thin(mask))
    if len(points) < 2:
        return None

    lookup = {tuple(point): index for index, point in enumerate(points)}
    rows, columns, weights = [], [], []
    for index, (y, x) in enumerate(points):
        for dy, dx in ((1, 0), (1, 1), (0, 1), (-1, 1)):
            neighbor = lookup.get((y + dy, x + dx))
            if neighbor is not None:
                rows.extend([index, neighbor])
                columns.extend([neighbor, index])
                weights.extend([np.hypot(dx, dy)] * 2)
    graph = csr_matrix((weights, (rows, columns)), shape=(len(points), len(points)))
    distances = dijkstra(graph, indices=0)
    first = int(np.argmax(np.where(np.isfinite(distances), distances, -1)))
    distances, parents = dijkstra(graph, indices=first, return_predecessors=True)
    last = int(np.argmax(np.where(np.isfinite(distances), distances, -1)))
    radius = ndi.distance_transform_edt(mask)
    length = float(distances[last] + radius[tuple(points[first])] + radius[tuple(points[last])])
    if not include_profile:
        return length
    if last == first:
        return None

    route = [last]
    while route[-1] != first:
        route.append(int(parents[route[-1]]))
    axis = points[route[::-1]].astype(float)
    arc = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(axis, axis=0), axis=1))))
    targets = np.linspace(arc[-1] * 0.05, arc[-1] * 0.95, 32)
    y, x = [np.interp(targets, arc, axis[:, i]) for i in (0, 1)]
    y = ndi.gaussian_filter1d(y, 0.9, mode="nearest")
    x = ndi.gaussian_filter1d(x, 0.9, mode="nearest")
    dy, dx = np.gradient(y), np.gradient(x)
    norm = np.maximum(np.hypot(dy, dx), 1e-6)
    spread = ndi.map_coordinates(radius, [y, x], order=1) * 0.30
    padded = np.pad(gray, 1, mode="edge")
    profile = np.mean([
        ndi.map_coordinates(padded, [y - t * dx / norm * spread, x + t * dy / norm * spread], order=1)
        for t in (-1, 0, 1)
    ], axis=0)
    return length, profile


def pick_derivative(image, boxes, chromosome):
    if chromosome not in ("9", "22") or len(boxes) != 2:
        raise ValueError("Expected two boxes for chromosome 9 or 22")
    for x1, y1, x2, y2 in boxes:
        if not (0 <= x1 < x2 <= image.width and 0 <= y1 < y2 <= image.height):
            raise ValueError("A crop box lies outside the image")

    crops = [image.crop(box) for box in boxes]
    lengths = [[measure_axis(crop, fraction) for crop in crops] for fraction in (0.12, 0.18, 0.24)]
    votes = []
    for first, second in lengths:
        if first is None or second is None or np.isclose(first, second):
            votes.append(None)
            continue
        votes.append(int(second > first) if chromosome == "9" else int(second < first))

    # Require the rank order to survive each foreground threshold.
    candidate = votes[0] if len(set(votes)) == 1 else None
    return {
        "chromosome": chromosome,
        "candidate_index": candidate,
        "candidate_box_xyxy": boxes[candidate] if candidate is not None else None,
        "status": "candidate" if candidate is not None else "review_required",
        "axis_lengths_px": [[round(value, 2) if value is not None else None for value in pair] for pair in lengths],
        "candidate_votes": votes,
        "rule": "longer_axis" if chromosome == "9" else "shorter_axis",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("boxes", type=Path, help='JSON with keys "9" and "22", each containing two [x1,y1,x2,y2] boxes')
    parser.add_argument("--annotated", type=Path, help="Save a separate image with candidate boxes")
    args = parser.parse_args()
    if args.annotated and args.annotated.resolve() == args.image.resolve():
        parser.error("Choose a separate path for the annotated copy")
    boxes = json.loads(args.boxes.read_text(encoding="utf-8-sig"))
    with Image.open(args.image) as source:
        image = source.convert("RGB")
    results = [pick_derivative(image, boxes[number], number) for number in ("9", "22")]
    if args.annotated:
        draw = ImageDraw.Draw(image)
        for result in results:
            box = result["candidate_box_xyxy"]
            if box is not None:
                draw.rectangle(box, outline="#148dff", width=max(2, image.width // 300))
                draw.text((box[0], max(0, box[1] - 14)), f"{result['chromosome']} candidate", fill="#0051a8")
        image.save(args.annotated)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
