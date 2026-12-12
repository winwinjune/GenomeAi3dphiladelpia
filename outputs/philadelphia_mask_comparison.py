"""Compare paired chromosomes with the notebook's expanded-box Otsu masks."""

from math import ceil, floor

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from philadelphia_candidate_gate import band_distance
from philadelphia_pair_picker import measure_axis, thin


def select_mask(photo, box, *, margin_fraction=0.25):
    x1, y1, x2, y2 = box
    margin = max(12, ceil(margin_fraction * max(x2 - x1, y2 - y1)))
    left, top = max(0, floor(x1) - margin), max(0, floor(y1) - margin)
    right = min(photo.width, ceil(x2) + margin)
    bottom = min(photo.height, ceil(y2) + margin)
    gray = np.asarray(photo.crop((left, top, right, bottom)).convert("L"))
    histogram = np.bincount(gray.ravel(), minlength=256)
    left_count = histogram.cumsum()
    right_count = gray.size - left_count
    left_sum = (histogram * np.arange(256)).cumsum()
    valid = (left_count > 0) & (right_count > 0)
    if not valid.any():
        return None

    separation = np.full(256, -1.0)
    numerator = left_sum[-1] * left_count[valid] - left_sum[valid] * gray.size
    separation[valid] = numerator.astype(float) ** 2 / (
        left_count[valid].astype(float) * right_count[valid]
    )
    labels, _ = ndi.label(gray <= separation.argmax(), structure=np.ones((3, 3)))
    inside = labels[floor(y1) - top:ceil(y2) - top, floor(x1) - left:ceil(x2) - left]
    overlap = np.bincount(inside.ravel())
    overlap[0] = 0
    if overlap.max() == 0:
        return None

    mask = ndi.binary_fill_holes(labels == overlap.argmax())
    touches_edge = mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any()
    return {
        "gray": gray,
        "mask": mask,
        "touches_edge": touches_edge,
        "box": (x1 - left, y1 - top, x2 - left, y2 - top),
    }


def measure_mask_pair(pair):
    if len(pair) != 2 or any(item is None or item["touches_edge"] for item in pair):
        return None
    measured = [
        measure_axis(Image.fromarray(item["gray"]), include_profile=True, selected_mask=item["mask"])
        for item in pair
    ]
    if any(item is None for item in measured):
        return None
    (first_length, first_profile), (second_length, second_profile) = measured
    difference = band_distance(first_profile, second_profile)
    if difference is None:
        return None
    return {
        "band_difference": difference,
        "length_ratio": max(first_length, second_length) / min(first_length, second_length),
    }


def measure_branches(mask):
    """Return the main skeleton path and the longest path away from it."""
    points = np.argwhere(thin(np.pad(mask, 1))) - 1
    if len(points) < 2:
        return None

    index = {tuple(point): i for i, point in enumerate(points)}
    starts, ends, weights = [], [], []
    for i, (y, x) in enumerate(points):
        for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
            j = index.get((y + dy, x + dx))
            if j is None:
                continue
            # Skip diagonal shortcuts wherever an orthogonal route exists.
            if dy and dx and ((y + dy, x) in index or (y, x + dx) in index):
                continue
            starts.extend((i, j))
            ends.extend((j, i))
            weights.extend((np.hypot(dy, dx),) * 2)
    graph = csr_matrix((weights, (starts, ends)), shape=(len(points), len(points)))
    distances = dijkstra(graph, indices=0)
    if not np.isfinite(distances).all():
        return None
    start = int(distances.argmax())
    distances, previous = dijkstra(graph, indices=start, return_predecessors=True)
    end = int(distances.argmax())
    main_length = float(distances[end])
    trunk = [end]
    while trunk[-1] != start:
        trunk.append(int(previous[trunk[-1]]))
    offsets, parents, roots = dijkstra(graph, indices=trunk, min_only=True, return_predecessors=True)
    tip = int(offsets.argmax())
    branch_length = float(offsets[tip])
    branch = [tip]
    while branch[-1] != roots[tip]:
        branch.append(int(parents[branch[-1]]))
    return {
        "main_path": points[trunk],
        "branch_path": points[branch],
        "branch_pixels": branch_length,
        "branch_ratio": branch_length / main_length,
    }


def split_touching(item, *, neighbor_clearance=0.10, neighbor_core=0.0):
    """Propose a box-guided split and flag unstable cuts for visual review."""
    if item is None:
        return None, "no mask"

    mask = item["mask"]
    x1, y1, x2, y2 = item["box"]
    inside = np.zeros_like(mask)
    inside[floor(y1):ceil(y2), floor(x1):ceil(x2)] = True
    outside = mask & ~inside
    if not item["touches_edge"] and outside.sum() < 0.15 * mask.sum():
        return item, "original"
    if not outside.any():
        return None, "review"

    radius = ndi.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
    target_radius = np.max(radius[inside & mask])
    distance_outside = ndi.distance_transform_edt(~inside)
    clearance = max(3, neighbor_clearance * min(x2 - x1, y2 - y1))
    outer_seed = outside & (distance_outside >= clearance) & (radius >= neighbor_core * target_radius)
    if not outer_seed.any():
        return None, "review"

    y, x = np.where(mask)
    index = np.full(mask.shape, -1)
    index[y, x] = np.arange(len(y))
    edges, neighbors, costs = [], [], []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        ny, nx = y + dy, x + dx
        valid = (ny < mask.shape[0]) & (nx >= 0) & (nx < mask.shape[1])
        source = np.flatnonzero(valid)
        destination = index[ny[valid], nx[valid]]
        linked = destination >= 0
        source, destination = source[linked], destination[linked]
        edges.append(source)
        neighbors.append(destination)
        costs.append(np.hypot(dy, dx) / np.minimum(radius[y[source], x[source]], radius[y[destination], x[destination]]))
    graph = csr_matrix(
        (np.concatenate(costs), (np.concatenate(edges), np.concatenate(neighbors))),
        shape=(len(y), len(y)),
    )
    outside_ids = index[outer_seed]
    outside_distance = dijkstra(graph, directed=False, indices=outside_ids, min_only=True)

    masks = []
    for fraction in (0.55, 0.70):
        target_ids = index[inside & mask & (radius >= fraction * target_radius)]
        target_distance = dijkstra(graph, directed=False, indices=target_ids, min_only=True)
        selected = np.zeros_like(mask)
        selected[y, x] = target_distance < outside_distance
        masks.append(selected)
    selected, alternative = masks
    structure = np.ones((3, 3))
    connected = ndi.label(selected, structure)[1] == 1
    stable = (selected & alternative).sum() >= 0.85 * (selected | alternative).sum()
    retains_inside = (selected & inside).sum() >= 0.65 * (mask & inside).sum()
    touches_edge = selected[0].any() or selected[-1].any() or selected[:, 0].any() or selected[:, -1].any()
    cut = selected & ndi.binary_dilation(mask & ~selected, structure)
    cut_radius_ratio = float(radius[cut].max(initial=0) / target_radius)
    result = {
        **item, "mask": selected, "touches_edge": touches_edge,
        "cut_radius_ratio": cut_radius_ratio,
    }
    return result, "split proposal" if connected and stable and retains_inside and not touches_edge else "review"
