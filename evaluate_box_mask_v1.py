"""Apply the pilot segmenter to TVG validation; geometry checks are not accuracy."""
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
import torch
from tqdm import tqdm

import synthetic_pair_v2 as synth
from audit_synthetic_masks_v2 import trace
from philadelphia_mask_comparison import measure_branches
from train_box_mask_v1 import BoxMaskNet, encode

ROOT = Path(__file__).resolve().parents[1]


class Predictor:
    def __init__(self, folder):
        self.folder = Path(folder)
        checkpoint = torch.load(self.folder / "best.pt", map_location="cpu", weights_only=True)
        if checkpoint["architecture"] != "box_conditioned_unet_16_32_64_v1":
            raise ValueError("Unsupported segmentation architecture")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = BoxMaskNet().to(self.device).eval()
        self.model.load_state_dict(checkpoint["model"])
        self.source_manifest = json.loads((self.folder / "manifest.json").read_text())

    def predict(self, photo, box, heuristic_only=False):
        old = trace(photo, box, .40)
        crop = photo.crop(old["bounds"]).convert("RGB")
        if heuristic_only:
            raw = old["mask"]
        else:
            x, _ = encode(crop, Image.new("L", crop.size), box, old["bounds"])
            with torch.inference_mode():
                probability = self.model(x[None].to(self.device)).sigmoid()[0, 0].cpu().numpy()
            size = 192
            scale = size/max(crop.size)
            width, height = max(1, round(crop.width*scale)), max(1, round(crop.height*scale))
            left, top = (size-width)//2, (size-height)//2
            # Remove padding and restore original pixel coordinates.
            probability = np.asarray(Image.fromarray(probability[top:top+height, left:left+width]).resize(
                crop.size, Image.Resampling.BILINEAR))
            raw = probability > .5
        labels, _ = ndi.label(raw, np.ones((3, 3)))
        x1, y1, x2, y2 = map(int, map(round, box))
        bx, by = old["bounds"][:2]
        inside = np.zeros_like(raw)
        inside[y1-by:y2-by, x1-bx:x2-bx] = True
        overlap = np.bincount(labels[inside].ravel())
        overlap[0] = 0
        main = int(overlap.argmax()) if overlap.max() else 0
        selected = labels == main if main else np.zeros_like(raw)
        area = int(selected.sum())
        outside_components = int((raw & ~selected).sum())
        y, xx = np.nonzero(selected & inside)
        span_x = float((np.ptp(xx)+1)/max(1, x2-x1)) if len(xx) else 0.
        span_y = float((np.ptp(y)+1)/max(1, y2-y1)) if len(y) else 0.
        fraction = float((selected & inside).sum()/max(1, area))
        edge = bool(selected[0].any() or selected[-1].any() or selected[:, 0].any() or selected[:, -1].any())
        branches = measure_branches(selected) if area >= 20 else None
        branch_ratio = float(branches["branch_ratio"]) if branches else None
        flags = []
        if area < 20: flags.append("small_mask")
        if edge: flags.append("crop_edge")
        if fraction < .65: flags.append("neighbor_outside_box")
        if min(span_x, span_y) < .65: flags.append("short_extent")
        if outside_components > max(5, .05*area): flags.append("detached_components")
        if branch_ratio is None or branch_ratio >= .20: flags.append("branch_review")
        return {"old": old, "raw": raw, "selected": selected,
                "record": {"status": "passes_geometry" if not flags else "review", "flags": flags,
                           "area": area, "other_component_pixels": outside_components,
                           "inside_fraction": fraction, "span_x": span_x, "span_y": span_y,
                           "branch_ratio": branch_ratio, "crop_bounds": old["bounds"]}}


def run(model_folder):
    predictor = Predictor(model_folder)
    source_hashes = {r["source_sha256"] for r in predictor.source_manifest["rows"]}
    folder = ROOT / "outputs/box_mask_validation_v1" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True, exist_ok=False)
    rows, photos, examples = [], [], []
    for case in tqdm(synth.original.load_normal_cases("validation"), desc="Validation segmentation"):
        digest = hashlib.sha256(case["path"].read_bytes()).hexdigest()
        if digest in source_hashes:
            raise ValueError("Validation source overlaps segmentation training annotations")
        with Image.open(case["path"]) as source:
            photo = source.convert("RGB")
        baseline_ok, baseline_geometry, model_ok, first_failed = [], [], [], None
        masks = {}
        for number in ("9", "22"):
            for index, box in enumerate(case["boxes"][number]):
                _, reason = synth.prepare(photo, box)
                result = predictor.predict(photo, box)
                old_geometry = predictor.predict(photo, box, heuristic_only=True)["record"]
                record = {"source": case["path"].name, "number": number, "index": index,
                          "baseline_reason": reason or "passed", "heuristic_same_geometry": old_geometry, **result["record"]}
                rows.append(record)
                baseline_ok.append(reason is None)
                baseline_geometry.append(old_geometry["status"] == "passes_geometry")
                model_ok.append(record["status"] == "passes_geometry")
                masks[f"chr{number}_{index}_raw"] = result["raw"].astype(np.uint8)
                masks[f"chr{number}_{index}_selected"] = result["selected"].astype(np.uint8)
                if reason is not None and first_failed is None:
                    first_failed = {"path": case["path"], "box": box, "row": record, "result": result}
        np.savez_compressed(folder / (case["path"].stem + "_predictions.npz"), **masks)
        photos.append({"source": case["path"].name, "baseline_all_four": all(baseline_ok),
                       "heuristic_all_four_same_geometry": all(baseline_geometry),
                       "all_four_pass_geometry": all(model_ok)})
        if first_failed is not None:
            examples.append(first_failed)
    report = {"model_folder": str(Path(model_folder).resolve()),
              "checkpoint_sha256": hashlib.sha256((Path(model_folder)/"best.pt").read_bytes()).hexdigest(),
              "photos": len(photos), "crops": len(rows),
              "baseline_all_four": sum(p["baseline_all_four"] for p in photos),
              "heuristic_all_four_same_geometry": sum(p["heuristic_all_four_same_geometry"] for p in photos),
              "heuristic_crop_same_geometry_pass": sum(r["heuristic_same_geometry"]["status"] == "passes_geometry" for r in rows),
              "model_all_four_geometry": sum(p["all_four_pass_geometry"] for p in photos),
              "crop_geometry_pass": sum(r["status"] == "passes_geometry" for r in rows),
              "new_geometry_cases": [p["source"] for p in photos if p["all_four_pass_geometry"] and not p["heuristic_all_four_same_geometry"]],
              "lost_geometry_cases": [p["source"] for p in photos if p["heuristic_all_four_same_geometry"] and not p["all_four_pass_geometry"]],
              "limitations": ["No reviewed pixel masks exist for these 37 validation photos: Dice/IoU accuracy is unknown",
                              "Geometry checks do not prove correct chromosome separation",
                              "Uses annotated target boxes, not automatic detector boxes",
                              "Pixel sigmoid is not calibrated reliability",
                              "No translocation prediction or deployed model changed"],
              "photo_results": photos, "crop_results": rows}
    (folder / "report.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    _pages(examples, folder)
    print("Photos:", report["photos"], "crops:", report["crops"])
    print("Same geometry rules: heuristic all-four", report["heuristic_all_four_same_geometry"],
          "model all-four", report["model_all_four_geometry"])
    print("Earlier pipeline usable (different rules, not directly comparable):", report["baseline_all_four"])
    print("Pixel accuracy is unknown on this split; review contours before accepting masks.")
    print("Saved:", folder)
    return report, folder


def _pages(examples, folder):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    for start in range(0, len(examples), 6):
        subset = examples[start:start+6]
        fig, axes = plt.subplots(len(subset), 3, figsize=(11, 2.6*len(subset)), squeeze=False)
        for i, e in enumerate(subset):
            result = e["result"]
            for ax in axes[i]:
                ax.imshow(result["old"]["gray"], cmap="gray", vmin=0, vmax=255)
                ax.axis("off")
            x1, y1, x2, y2 = e["box"]
            left, top = result["old"]["bounds"][:2]
            axes[i, 0].add_patch(Rectangle((x1-left, y1-top), x2-x1, y2-y1, fill=False, edgecolor="red"))
            axes[i, 0].set_title(f"{e['row']['source']} chr{e['row']['number']} #{e['row']['index']+1}", fontsize=9)
            if result["old"]["mask"].any():
                axes[i, 1].contour(result["old"]["mask"], [.5], colors=["deepskyblue"], linewidths=.8)
            if result["raw"].any():
                axes[i, 2].contour(result["raw"], [.5], colors=["limegreen"], linewidths=.8)
            axes[i, 1].set_title("Old heuristic (40% margin)", fontsize=9)
            axes[i, 2].set_title("Model / "+e["row"]["status"], fontsize=9)
        fig.tight_layout()
        fig.savefig(folder / f"review_{start//6+1:02d}.png", dpi=135)
        plt.close(fig)


def show_page(folder, page=1):
    from IPython.display import Image as DisplayImage, display
    display(DisplayImage(filename=str(Path(folder)/f"review_{page:02d}.png")))
