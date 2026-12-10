"""Conservative mask proposals with fixed source threshold; NOT training approvals."""
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

import synthetic_pair_v2 as synth
from audit_synthetic_masks_v2 import trace
from philadelphia_mask_comparison import measure_branches

ROOT = Path(__file__).resolve().parents[1]
STEPS = (0, 4, 8, 12, 16, 20, 24)


def propose(photo, box):
    base, expanded = trace(photo, box, .15), trace(photo, box, .40)
    x1, y1, x2, y2 = map(int, map(round, box))
    left, top = expanded["bounds"][:2]
    inside = np.zeros_like(expanded["mask"])
    inside[y1-top:y2-top, x1-left:x2-left] = True
    anchor = np.zeros_like(inside)
    bl, bt, br, bb = base["bounds"]
    anchor[bt-top:bb-top, bl-left:br-left] = base["mask"]
    anchor &= inside
    blurred = ndi.gaussian_filter(expanded["gray"], .6)
    threshold = base["record"]["threshold"]
    anchor_y, anchor_x = np.nonzero(anchor)
    attempts = []
    for step in STEPS:
        labels, _ = ndi.label(blurred <= threshold-step, np.ones((3, 3)))
        overlap = np.bincount(labels[anchor].ravel())
        if not len(overlap):
            overlap = np.zeros(1, dtype=int)
        overlap[0] = 0
        chosen = int(overlap.argmax()) if overlap.max() else 0
        mask = ndi.binary_fill_holes(labels == chosen) if chosen else np.zeros_like(inside)
        retained = int((mask & anchor).sum())/max(1, int(anchor.sum()))
        purity = int((mask & inside).sum())/max(1, int(mask.sum()))
        edge = bool(mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any())
        y, x = np.nonzero(mask & inside)
        span = min((np.ptp(y)+1)/max(1, np.ptp(anchor_y)+1),
                   (np.ptp(x)+1)/max(1, np.ptp(anchor_x)+1)) if len(y) and len(anchor_y) else 0.
        bbox_x = float((np.ptp(x)+1)/max(1, x2-x1)) if len(x) else 0.
        bbox_y = float((np.ptp(y)+1)/max(1, y2-y1)) if len(y) else 0.
        geometric = bool(retained >= .85 and purity >= .80 and span >= .85 and not edge
                         and mask.sum() >= 20 and bbox_x >= .65 and bbox_y >= .65)
        branches = measure_branches(mask) if geometric else None
        branch_ratio = float(branches["branch_ratio"]) if branches is not None else None
        viable = bool(geometric and branch_ratio is not None and branch_ratio < .20)
        attempts.append({"mask": mask, "step": step, "retention": retained,
                         "inside_fraction": purity, "span_retention": float(span),
                         "bbox_span_x": bbox_x, "bbox_span_y": bbox_y,
                         "branch_ratio": branch_ratio, "edge": edge, "viable": viable})
    chosen = None
    for a, b in zip(attempts, attempts[1:]):
        stability = float((a["mask"] & b["mask"]).sum()/max(1, (a["mask"] | b["mask"]).sum()))
        a["next_step_iou"] = stability
        if chosen is None and a["viable"] and b["viable"] and stability >= .90:
            chosen = a
    return {"base": base, "expanded": expanded, "anchor": anchor,
            "attempts": attempts, "candidate": chosen}


def run():
    rows, examples, photos = [], [], []
    for case in synth.original.load_normal_cases("validation"):
        with Image.open(case["path"]) as source:
            photo = source.convert("RGB")
        ready = True
        baseline_ready = True
        for number in ("9", "22"):
            for index, box in enumerate(case["boxes"][number]):
                _, reason = synth.prepare(photo, box)
                if reason is None:
                    continue
                baseline_ready = False
                result = propose(photo, box)
                candidate = result["candidate"]
                ready &= candidate is not None
                row = {"source": case["path"].name, "number": number, "index": index,
                       "baseline_reason": reason, "status": "review_candidate" if candidate is not None else "still_review",
                       "attempts": [{k: v for k, v in a.items() if k != "mask"} for a in result["attempts"]],
                       "candidate_step": candidate["step"] if candidate is not None else None}
                rows.append(row)
                examples.append({"row": row, "box": box, "result": result})
        photos.append({"source": case["path"].name, "baseline_ready": baseline_ready,
                       "all_failed_crops_have_proposals": bool(ready)})
    folder = ROOT / "outputs/neighbor_mask_proposals_v3" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True, exist_ok=False)
    report = {"purpose": "visual_review_only_no_model_or_preprocessing_changes",
              "threshold_steps": STEPS, "retention_min": .85, "inside_fraction_min": .80,
              "span_min": .85, "adjacent_threshold_iou_min": .90,
              "bbox_span_min": .65, "branch_ratio_max": .20,
              "development_note": "Extent and branch checks added after inspecting failed development proposals; not independent validation.",
              "failed_crops": len(rows), "review_candidates": sum(r["status"] == "review_candidate" for r in rows),
              "baseline_usable_photos": sum(p["baseline_ready"] for p in photos),
              "photos_with_all_proposals_including_baseline": sum(p["all_failed_crops_have_proposals"] for p in photos),
              "warning": "Heuristics explored on development images; no pixel ground truth. Review candidates may still contain neighbors or lose faint chromosome material.",
              "photos": photos, "crops": rows}
    (folder / "report.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    _pages(examples, folder)
    print("Failed crops:", report["failed_crops"], "visual-review proposals:", report["review_candidates"])
    print("Baseline photos:", report["baseline_usable_photos"], "photos with proposals (NOT approved):",
          report["photos_with_all_proposals_including_baseline"])
    print("Saved:", folder)
    return report, folder


def _pages(examples, folder):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    # Proposed replacements first, then unresolved cases. No training consumes these.
    ordered = sorted(examples, key=lambda e: e["row"]["status"] != "review_candidate")
    for start in range(0, len(ordered), 6):
        subset = ordered[start:start+6]
        fig, axes = plt.subplots(len(subset), 3, figsize=(11, 2.6*len(subset)), squeeze=False)
        for i, example in enumerate(subset):
            row, result = example["row"], example["result"]
            expanded = result["expanded"]
            for j in range(3):
                axes[i, j].imshow(expanded["gray"], cmap="gray", vmin=0, vmax=255)
                axes[i, j].axis("off")
            x1, y1, x2, y2 = example["box"]
            left, top = expanded["bounds"][:2]
            axes[i, 0].add_patch(Rectangle((x1-left, y1-top), x2-x1, y2-y1, fill=False, edgecolor="red"))
            axes[i, 0].set_title(f"{row['source']} chr{row['number']} #{row['index']+1}", fontsize=9)
            for j, item in enumerate([result["attempts"][0], result["candidate"]], 1):
                if item is not None:
                    axes[i, j].contour(item["mask"], levels=[.5], colors=["deepskyblue"], linewidths=.9)
                axes[i, j].set_title("Locked original threshold" if j == 1 else
                                     f"Review proposal (-{item['step']})" if item is not None else "No conservative proposal", fontsize=9)
        fig.tight_layout()
        fig.savefig(folder / f"review_{start//6+1:02d}.png", dpi=135)
        plt.close(fig)


def show_page(folder, page=1):
    from IPython.display import display, Image as DisplayImage
    display(DisplayImage(filename=str(Path(folder) / f"review_{page:02d}.png")))
