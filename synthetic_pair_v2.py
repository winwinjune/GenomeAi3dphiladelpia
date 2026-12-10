"""Controlled image exchange experiments; labels describe synthesis, not disease."""
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

import synthetic_translocation as original

WORKSPACE = Path(__file__).resolve().parents[1]
METHOD = "matched_original_sham_exchange_v2"


def source_rng(path, seed, variant=0):
    digest = hashlib.sha256(f"{seed}:{Path(path).name}:{variant}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def prepare(photo, box):
    """Select a component overlapping the supplied box; reject crop-edge contacts."""
    x1, y1, x2, y2 = map(int, map(round, box))
    margin = max(6, round(max(x2-x1, y2-y1)*.15))
    left, top = max(0, x1-margin), max(0, y1-margin)
    right, bottom = min(photo.width, x2+margin), min(photo.height, y2+margin)
    gray = np.asarray(photo.crop((left, top, right, bottom)).convert("L"), dtype=np.float32)
    border = np.concatenate((gray[0], gray[-1], gray[:, 0], gray[:, -1]))
    background = float(np.median(border))
    contrast = background-float(np.percentile(gray, 3))
    if contrast < 12:
        return None, "low_contrast"
    blurred = ndi.gaussian_filter(gray, .6)
    histogram = np.bincount(blurred.astype(np.uint8).ravel(), minlength=256)
    weight = histogram.cumsum()
    cumulative = (histogram*np.arange(256)).cumsum()
    valid = (weight > 0) & (weight < gray.size)
    separation = np.full(256, -1.)
    separation[valid] = (cumulative[-1]*weight[valid]/gray.size-cumulative[valid])**2 / (
        weight[valid].astype(float)*(gray.size-weight[valid]))
    threshold = min(float(separation.argmax()), background-max(6, contrast*.18))
    mask = blurred <= threshold
    labels, _ = ndi.label(mask, np.ones((3, 3)))
    overlap = np.bincount(labels[y1-top:y2-top, x1-left:x2-left].ravel())
    if len(overlap) < 2:
        return None, "empty_mask"
    overlap[0] = 0
    mask = ndi.binary_fill_holes(labels == overlap.argmax())
    if mask.sum() < 20:
        return None, "small_foreground"
    if mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any():
        return None, "edge_contact"
    if overlap.max()/mask.sum() < .65:
        return None, "large_neighbor_outside_box"
    # Whiten everything except the selected component, then rotate using the same
    # method for every class. No other chromosome is filled into the background.
    isolated = Image.fromarray(np.where(mask, gray, 255).astype(np.uint8))
    piece = original.upright(isolated, (0, 0, isolated.width, isolated.height))
    if piece is None or min(piece["gray"].shape) < 3 or piece["mask"].sum() < 20:
        return None, "upright_failed"
    return piece, None


def reconnect(top, bottom):
    """Apply identical joining and seam filtering to sham and exchanged pieces."""
    joined = original.stack(top, bottom)
    gray = joined["gray"].copy()
    seam = top["gray"].shape[0]
    smoothed = ndi.gaussian_filter(gray, .45)
    gray[max(0, seam-1):seam+1] = smoothed[max(0, seam-1):seam+1]
    return {"gray": gray, "mask": joined["mask"]}


def make_triplet(case, seed=42, variant=0, prepare_fn=None):
    rng = source_rng(case["path"], seed, variant)
    with Image.open(case["path"]) as stream:
        photo = stream.convert("RGB")
    pieces = []
    prepare_operation = prepare if prepare_fn is None else prepare_fn
    for number in ("9", "22"):
        for box in case["boxes"][number]:
            piece, reason = prepare_operation(photo, box)
            if piece is None:
                return None, {"source": case["path"].name, "reason": reason, "number": number}
            if rng.random() < .5:
                piece = original.flip(piece)
            pieces.append(piece)
    # These are geometric augmentation ranges. p/q orientation is unknown;
    # neither cut is annotated as 9q34, 22q11, or a molecular breakpoint.
    fractions = (float(rng.uniform(.70, .90)), float(rng.uniform(.30, .60)))
    first, second = int(rng.integers(0, 2)), int(rng.integers(2, 4))
    top9, tip9 = original.split_at(pieces[first], fractions[0])
    top22, tip22 = original.split_at(pieces[second], fractions[1])
    if any(not p["mask"].any() for p in (top9, tip9, top22, tip22)):
        return None, {"source": case["path"].name, "reason": "empty_cut_fragment"}
    sham, exchange = list(pieces), list(pieces)
    sham[first], sham[second] = reconnect(top9, tip9), reconnect(top22, tip22)
    exchange[first], exchange[second] = reconnect(top9, tip22), reconnect(top22, tip9)
    rows = [
        {"kind": "original", "label": 0, "pieces": pieces},
        {"kind": "sham_rejoin", "label": 0, "pieces": sham},
        {"kind": "cross_exchange", "label": 1, "pieces": exchange},
    ]
    side = max(max(p["gray"].shape) for row in rows for p in row["pieces"])+12
    metadata = {"source": case["path"].name, "fractions": fractions,
                "changed_indices": [first, second], "canvas_side": side, "variant": variant}
    return rows, metadata


def images(pieces, side):
    result = []
    for piece in pieces:
        pixels = np.where(piece["mask"], piece["gray"], 255).clip(0, 255).astype(np.uint8)
        crop = Image.fromarray(pixels).convert("RGB")
        canvas = Image.new("RGB", (side, side), "white")
        canvas.paste(crop, ((side-crop.width)//2, (side-crop.height)//2))
        result.append(canvas)
    return result


def preview(split="train", limit=6, seed=42):
    import matplotlib.pyplot as plt
    usable = []
    rejected = []
    for case in original.load_normal_cases(split):
        rows, meta = make_triplet(case, seed)
        if rows is None:
            rejected.append(meta)
            continue
        usable.append((case, rows, meta))
        if len(usable) >= limit:
            break
    if not usable:
        raise ValueError("No usable masks. Inspect quality exclusions before training.")
    fig, axes = plt.subplots(len(usable), 3, figsize=(13, len(usable)*3), squeeze=False)
    for r, (case, rows, meta) in enumerate(usable):
        for c, row in enumerate(rows):
            photo, boxes = original.compose(row["pieces"], 255)
            original.show(photo, boxes, f"{case['path'].name} / {row['kind']}", axes[r, c])
    plt.tight_layout()
    plt.show()
    print(f"Preview: {len(usable)} source photos; {len(rejected)} exclusions before these photos")
    return {"shown": len(usable), "excluded": rejected}


def review_sources(filenames=("1056761.jpg", "1080041.jpg"), split="train"):
    """Show original context and masks; branch scores are review hints, not truth."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from philadelphia_mask_comparison import measure_branches
    cases = {case["path"].name: case for case in original.load_normal_cases(split)}
    reports = []
    for filename in filenames:
        case = cases[filename]
        fig, axes = plt.subplots(4, 3, figsize=(10, 10))
        with Image.open(case["path"]) as stream:
            photo = stream.convert("RGB")
        row = 0
        for number in ("9", "22"):
            for index, box in enumerate(case["boxes"][number]):
                x1, y1, x2, y2 = map(int, map(round, box))
                pad = max(12, round(max(x2-x1, y2-y1)*.4))
                left, top = max(0, x1-pad), max(0, y1-pad)
                region = photo.crop((left, top, min(photo.width, x2+pad), min(photo.height, y2+pad)))
                axes[row, 0].imshow(region)
                axes[row, 0].add_patch(Rectangle((x1-left, y1-top), x2-x1, y2-y1,
                                                fill=False, edgecolor="red"))
                axes[row, 0].set_title(f"chr{number} #{index+1} / original context")
                piece, reason = prepare(photo, box)
                branch = measure_branches(piece["mask"]) if piece is not None else None
                ratio = None if branch is None else float(branch["branch_ratio"])
                if piece is not None:
                    axes[row, 1].imshow(piece["mask"], cmap="gray")
                    axes[row, 2].imshow(images([piece], max(piece["gray"].shape)+12)[0])
                axes[row, 1].set_title("Selected mask")
                axes[row, 2].set_title(f"branch ratio: {ratio:.3f}" if ratio is not None else str(reason or "unmeasurable"))
                for ax in axes[row]:
                    ax.axis("off")
                reports.append({"source": filename, "number": number, "index": index,
                                "branch_ratio": ratio, "mask_exclusion": reason})
                row += 1
        fig.suptitle(filename)
        plt.tight_layout()
        plt.show()
    return reports
