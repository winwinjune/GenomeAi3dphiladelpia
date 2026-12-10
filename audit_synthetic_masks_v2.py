"""Read-only diagnosis of excluded validation masks; never approves replacements."""
import csv
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

import synthetic_pair_v2 as synth

ROOT = Path(__file__).resolve().parents[1]


def trace(photo, box, fraction=.15):
    x1, y1, x2, y2 = map(int, map(round, box))
    margin = max(6, round(max(x2-x1, y2-y1)*fraction))
    left, top = max(0, x1-margin), max(0, y1-margin)
    right, bottom = min(photo.width, x2+margin), min(photo.height, y2+margin)
    gray = np.asarray(photo.crop((left, top, right, bottom)).convert("L"), dtype=np.float32)
    border = np.concatenate((gray[0], gray[-1], gray[:, 0], gray[:, -1]))
    background = float(np.median(border))
    contrast = background-float(np.percentile(gray, 3))
    blurred = ndi.gaussian_filter(gray, .6)
    histogram = np.bincount(blurred.astype(np.uint8).ravel(), minlength=256)
    weights = histogram.cumsum()
    cumulative = (histogram*np.arange(256)).cumsum()
    valid = (weights > 0) & (weights < gray.size)
    separation = np.full(256, -1.)
    separation[valid] = (cumulative[-1]*weights[valid]/gray.size-cumulative[valid])**2 / (
        weights[valid].astype(float)*(gray.size-weights[valid]))
    threshold = min(float(separation.argmax()), background-max(6, contrast*.18))
    labels, _ = ndi.label(blurred <= threshold, np.ones((3, 3)))
    inside = labels[y1-top:y2-top, x1-left:x2-left]
    overlap = np.bincount(inside.ravel())
    overlap[0] = 0
    index = int(overlap.argmax()) if overlap.max() else 0
    mask = ndi.binary_fill_holes(labels == index) if index else np.zeros_like(gray, dtype=bool)
    edge = bool(mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any())
    area = int(mask.sum())
    retained = int(mask[y1-top:y2-top, x1-left:x2-left].sum())
    count = int(np.count_nonzero(overlap))
    reason = ("low_contrast" if contrast < 12 else "empty_inside_box" if not index
              else "small_foreground" if area < 20 else "edge_contact" if edge
              else "large_neighbor_outside_box" if retained/max(1, area) < .65 else "no_edge_or_size_flag")
    return {"gray": gray, "mask": mask, "bounds": [left, top, right, bottom],
            "record": {"margin_fraction": fraction, "threshold": threshold,
                       "contrast": contrast, "mask_area": area, "inside_fraction": retained/max(1, area),
                       "touches_edge": edge, "components_inside_box": count, "reason": reason}}


def mask_iou(a, b):
    left, top = max(a["bounds"][0], b["bounds"][0]), max(a["bounds"][1], b["bounds"][1])
    right, bottom = min(a["bounds"][2], b["bounds"][2]), min(a["bounds"][3], b["bounds"][3])
    if right <= left or bottom <= top:
        return 0.
    def crop(item):
        x, y = item["bounds"][:2]
        return item["mask"][top-y:bottom-y, left-x:right-x]
    intersection = int((crop(a) & crop(b)).sum())
    return intersection/max(1, int(a["mask"].sum()+b["mask"].sum())-intersection)


def run(report_path):
    report_path = Path(report_path)
    report = json.loads(report_path.read_text(encoding="utf8"))
    if report.get("limit_per_partition") is not None:
        raise ValueError("Use the full-run report, not the limited smoke run")
    excluded = {r["source"] for r in report["exclusions"]["validation"]}
    cases = synth.original.load_normal_cases("validation")
    rows, visual = [], []
    photo_summary = []
    for case in cases:
        baseline = []
        trial_pass = {fraction: [] for fraction in (.15, .40, .60)}
        with Image.open(case["path"]) as stream:
            photo = stream.convert("RGB")
        first_failure = None
        for number in ("9", "22"):
            for index, box in enumerate(case["boxes"][number]):
                _, actual_reason = synth.prepare(photo, box)
                baseline.append(actual_reason is None)
                variants = [trace(photo, box, f) for f in trial_pass]
                for item in variants:
                    overlap = mask_iou(variants[0], item)
                    candidate = item["record"]["reason"] == "no_edge_or_size_flag"
                    trial_pass[item["record"]["margin_fraction"]].append(candidate)
                    record = {"source": case["path"].name, "number": number, "index": index,
                              "original_excluded_photo": case["path"].name in excluded,
                              "actual_baseline_reason": actual_reason or "passed",
                              **item["record"], "mask_iou_vs_15percent": overlap}
                    rows.append(record)
                if actual_reason and first_failure is None:
                    first_failure = {"source": case["path"].name, "number": number, "index": index,
                                     "box": box, "path": case["path"], "variants": variants}
        passed = all(baseline)
        if passed == (case["path"].name in excluded):
            raise ValueError(f"Current preprocessing does not reproduce report: {case['path'].name}")
        photo_summary.append({"source": case["path"].name, "baseline_all_four_pass": passed,
                              "geometric_checks_only": {str(k): all(v) for k, v in trial_pass.items()}})
        if first_failure is not None:
            visual.append(first_failure)
    destination = ROOT / "outputs/synthetic_mask_audit_v2" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    destination.mkdir(parents=True, exist_ok=False)
    baseline_rows = [r for r in rows if r["margin_fraction"] == .15]
    summary = {
        "input_report": str(report_path.resolve()), "validation_photos": len(cases),
        "baseline_usable_photos": sum(r["baseline_all_four_pass"] for r in photo_summary),
        "baseline_excluded_photos": len(visual), "audited_crops": len(baseline_rows),
        "baseline_crop_reasons": dict(Counter(r["actual_baseline_reason"] for r in baseline_rows)),
        "margin_geometric_only_photos": {str(f): sum(r["geometric_checks_only"][str(f)] for r in photo_summary)
                                         for f in (.15, .40, .60)},
        "limitations": ["Margin changes are diagnostic, not approved masks",
                        "Threshold changes with crop histogram; cleared edge does not prove correct separation",
                        "No pixel ground truth and no automatic clinical classification",
                        "No model, decision threshold, or production preprocessing changed"],
        "photos": photo_summary, "crop_trials": rows,
    }
    (destination / "audit.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf8")
    with (destination / "crop_trials.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    _pages(visual, destination)
    print("Validation: usable", summary["baseline_usable_photos"], "/", len(cases),
          "excluded", len(visual))
    print("All 148 crops:", summary["baseline_crop_reasons"])
    print("Margin geometric checks only:", summary["margin_geometric_only_photos"])
    print("Saved:", destination)
    return summary, destination


def _pages(visual, destination):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    for start in range(0, len(visual), 6):
        subset = visual[start:start+6]
        fig, axes = plt.subplots(len(subset), 4, figsize=(13, 2.8*len(subset)), squeeze=False)
        for row, example in enumerate(subset):
            variants = example["variants"]
            a = variants[-1]
            left, top, right, bottom = a["bounds"]
            with Image.open(example["path"]) as photo:
                axes[row, 0].imshow(photo.crop((left, top, right, bottom)))
            x1, y1, x2, y2 = example["box"]
            axes[row, 0].add_patch(Rectangle((x1-left, y1-top), x2-x1, y2-y1, fill=False, edgecolor="red"))
            axes[row, 0].set_title(f"{example['source']} / chr{example['number']} #{example['index']+1}", fontsize=9)
            for col, item in enumerate(variants, 1):
                axes[row, col].imshow(item["gray"], cmap="gray", vmin=0, vmax=255)
                axes[row, col].contour(item["mask"], levels=[.5], colors=["deepskyblue"], linewidths=.8)
                record = item["record"]
                axes[row, col].set_title(f"{record['margin_fraction']:.0%} / {record['reason']}", fontsize=8)
            for ax in axes[row]:
                ax.axis("off")
        fig.tight_layout()
        fig.savefig(destination / f"review_{start//6+1:02d}.png", dpi=135)
        plt.close(fig)


def show_page(destination, page=1):
    from IPython.display import display, Image as DisplayImage
    display(DisplayImage(filename=str(Path(destination)/f"review_{page:02d}.png")))
