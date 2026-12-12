"""Fixed-head evaluation on all 37 normal validation photos, including review inputs."""
import importlib
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

import compare_segmented_translocation_v3 as comparison
from evaluate_box_mask_v1 import Predictor
from train_synthetic_pair_v2 import ImageFeatures, sha256

ROOT = Path(__file__).resolve().parents[1]


def score(feature, head):
    # Match sklearn's in-place float32 StandardScaler arithmetic.
    x = np.asarray(feature, dtype=np.float32).copy()
    x -= head["mean"]
    x /= head["scale"]
    return float(x @ head["weights"] + head["bias"])


def _summary(rows):
    scored = [r for r in rows if r.get("score") is not None]
    return {"photos": len(rows), "scored": len(scored),
            "exploratory_flags": sum(r["exploratory_flagged"] for r in scored),
            "scorable_but_mask_review": sum(r["mask_needs_review"] for r in scored),
            "operational_status": dict(Counter(r["operational_status"] for r in rows))}


def run(comparison_folder):
    importlib.reload(comparison.synth)
    comparison_folder = Path(comparison_folder)
    baseline = json.loads((comparison_folder / "report.json").read_text())
    if baseline.get("limit_per_partition") is not None:
        raise ValueError("Use the full comparison run, not a limited smoke run")
    model_folder = Path(baseline["segmentation_folder"])
    if sha256(model_folder/"best.pt") != baseline["segmentation_checkpoint_sha256"]:
        raise ValueError("Segmentation checkpoint changed")
    encoder_path = Path(r"C:\chromosome_ai\tvg_stage2\models\number_652_dual_finetune_v1\best.pth")
    if sha256(encoder_path) != baseline["encoder_checkpoint_sha256"]:
        raise ValueError("Image encoder changed")
    with np.load(comparison_folder / "learned_head.npz", allow_pickle=False) as stream:
        head = {k: stream[k].copy() for k in stream.files}
    threshold = float(head["threshold"])
    if not np.isclose(threshold, baseline["arms"]["learned"]["threshold"]):
        raise ValueError("Saved head and comparison threshold differ")
    common = set(baseline["common_scorable_sources"]["validation"])
    expected = {r["source"]: r["score"] for r in baseline["arms"]["learned"]["evaluations"]["validation"]["predictions"]
                if r["kind"] == "original"}
    with np.load(comparison_folder / "learned_validation_features.npz", allow_pickle=False) as stream:
        cached = {str(n): x.copy() for n, k, x in zip(stream["sources"], stream["kinds"], stream["features"])
                  if str(k) == "original"}
    predictor, encoder = Predictor(model_folder), ImageFeatures()
    rows, pictures = [], []
    features = []
    for case in tqdm(comparison.synth.original.load_normal_cases("validation"), desc="Fixed model / all 37 normals"):
        name = case["path"].name
        digest = sha256(case["path"])
        record = baseline["source_hashes"].get(digest)
        if record is None or record["split"] != "validation" or record["source"] != name:
            raise ValueError(f"Validation source identity changed: {name}")
        operations, masks = comparison.prepare_case(case, predictor)
        generated, metadata = {}, {}
        for arm in comparison.ARMS:
            generated[arm], metadata[arm] = comparison.synth.make_triplet(
                case, baseline["seed"], prepare_fn=operations[arm])
        flags = [{"number": r["number"], "index": r["index"], "flags": r["review_flags"],
                  "basic_reason": r["reason"]} for r in masks["learned"]
                 if r["review_flags"] or not r["scorable"]]
        if generated["learned"] is None:
            rows.append({"source": name, "subset": "common" if name in common else "additional",
                         "score": None, "operational_status": "review", "reason": metadata["learned"],
                         "mask_needs_review": True, "mask_flags": flags})
            continue
        # Reproduce common-six framing exactly. For a new case, use the learned
        # triplet's common canvas (same originals/shams/synthetic-cut policy).
        side = max(metadata[arm]["canvas_side"] for arm in comparison.ARMS if generated[arm] is not None)
        original = next(r for r in generated["learned"] if r["kind"] == "original")
        feature = encoder(comparison.synth.images(original["pieces"], side))
        value = score(feature, head)
        if name in expected:
            # Recompute for reproducibility, then use the saved original feature
            # to eliminate tiny GPU arithmetic differences at the threshold.
            error = float(np.max(np.abs(feature-cached[name])))
            cached_score = score(cached[name], head)
            if error > 5e-3 or not np.isclose(cached_score, expected[name], atol=1e-4):
                raise ValueError(f"Common-case preprocessing or saved score changed: {name}")
            value = cached_score
        else:
            error = None
        flagged = value > threshold
        mask_review = bool(flags)
        row = {"source": name, "subset": "common" if name in common else "additional",
               "score": value, "threshold": threshold, "exploratory_flagged": flagged,
               "mask_needs_review": mask_review,
               "operational_status": "review" if mask_review else "suspect" if flagged else "below_threshold",
               "mask_flags": flags, "common_feature_max_difference": error, "canvas_side": side}
        rows.append(row)
        features.append((name, feature))
        if flagged:
            pictures.append((case, row))
    folder = ROOT / "outputs/normal37_fixed_v3" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True, exist_ok=False)
    report = {"input_comparison": str(comparison_folder.resolve()), "threshold": threshold,
              "head_sha256": sha256(comparison_folder/"learned_head.npz"),
              "all": _summary(rows), "common_six": _summary([r for r in rows if r["subset"] == "common"]),
              "additional_31": _summary([r for r in rows if r["subset"] == "additional"]),
              "limitations": ["Fixed model and threshold; no fitting or threshold tuning",
                              "Normal validation only; sensitivity cannot be measured here",
                              "Score flags on review masks are exploratory, not approved diagnoses",
                              "Annotated target boxes used; not end-to-end detection",
                              "Validation used in prior project development; not independent clinical testing",
                              "New 31 photos use learned framing when heuristic input is unavailable",
                              "No website or deployed model changed"], "results": rows}
    (folder / "report.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    np.savez_compressed(folder / "features.npz", sources=np.asarray([n for n, _ in features]),
                        features=np.asarray([f for _, f in features]))
    _plots(pictures, predictor, folder)
    for key in ("all", "common_six", "additional_31"):
        print(key, report[key])
    print("Exploratory flags are counted even when mask review blocks a final decision.")
    print("Saved:", folder)
    return report, folder


def _plots(pictures, predictor, folder):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    pictures = sorted(pictures, key=lambda pair: pair[1]["score"], reverse=True)
    for start in range(0, len(pictures), 4):
        subset = pictures[start:start+4]
        fig, axes = plt.subplots(len(subset), 4, figsize=(12, 3*len(subset)), squeeze=False)
        for i, (case, row) in enumerate(subset):
            with Image.open(case["path"]) as stream:
                photo = stream.convert("RGB")
            j = 0
            for number in ("9", "22"):
                for index, box in enumerate(case["boxes"][number]):
                    item = predictor.predict(photo, box)
                    ax = axes[i, j]
                    ax.imshow(item["old"]["gray"], cmap="gray", vmin=0, vmax=255)
                    if item["raw"].any(): ax.contour(item["raw"], [.5], colors=["limegreen"], linewidths=.8)
                    x1, y1, x2, y2 = box
                    left, top = item["old"]["bounds"][:2]
                    ax.add_patch(Rectangle((x1-left, y1-top), x2-x1, y2-y1, fill=False, edgecolor="orange", linewidth=.6))
                    ax.set_title(f"{case['path'].name} chr{number} #{index+1}\nscore {row['score']:.3f} / {row['operational_status']}", fontsize=8)
                    ax.axis("off")
                    j += 1
        fig.tight_layout()
        fig.savefig(folder / f"flagged_review_{start//4+1:02d}.png", dpi=135)
        plt.close(fig)


def show_page(folder, page=1):
    from IPython.display import display, Image as DisplayImage
    path = Path(folder) / f"flagged_review_{page:02d}.png"
    if path.exists(): display(DisplayImage(filename=str(path)))
    else: print("No flagged-case image exists for that page.")
