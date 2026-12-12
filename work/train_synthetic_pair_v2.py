"""Jupyter-callable frozen image-encoder comparison baseline, kept off the website."""
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from tqdm.auto import tqdm

import synthetic_pair_v2 as synth

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "outputs"))


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


class ImageFeatures:
    def __init__(self):
        import torch
        from torchvision import transforms
        from philadelphia_chr22_rerank import load_classifier
        from scope_paths import chromosome_ai, encoder_path
        if not encoder_path().exists():
            raise FileNotFoundError(f"E/F base classifier not installed: {encoder_path()}")
        classifier, _, self.device = load_classifier(chromosome_ai() / "tvg_stage2")
        self.encoder = classifier.encoder.eval()
        self.encoder.requires_grad_(False)
        self.torch = torch
        self.transform = transforms.Compose([
            transforms.Resize((224, 224), antialias=True),
            transforms.Grayscale(num_output_channels=3), transforms.ToTensor(),
            transforms.Normalize([.485, .456, .406], [.229, .224, .225]),
        ])
        del classifier

    def __call__(self, pictures):
        torch = self.torch
        # Average both vertical directions: synthesis does not know p-ter.
        batch = torch.stack([self.transform(im) for picture in pictures
                             for im in (picture, ImageOps.flip(picture))]).to(self.device)
        with torch.inference_mode(), torch.autocast(
                self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            features = self.encoder(batch).float().reshape(4, 2, -1).mean(1)
            features = torch.nn.functional.normalize(features, dim=1).cpu().numpy()
        return np.concatenate((np.abs(features[0]-features[1]),
                               np.abs(features[2]-features[3]))).astype(np.float32)


def audit_sources(cases):
    seen, duplicates = {}, []
    for split, rows in cases.items():
        unique = []
        for case in rows:
            digest = sha256(case["path"])
            if digest in seen:
                previous = seen[digest]
                if previous["split"] != split:
                    raise ValueError(f"Cross-split duplicate source: {previous} / {split}:{case['path'].name}")
                duplicates.append({"split": split, "kept": previous["source"],
                                   "excluded": case["path"].name, "sha256": digest})
                continue
            seen[digest] = {"split": split, "source": case["path"].name}
            unique.append(case)
        cases[split] = unique
    return seen, duplicates


def collect(cases, split, encoder, seed, limit=None):
    x, rows, exclusions, synthesis = [], [], [], []
    selected = cases if limit is None else cases[:limit]
    for case in tqdm(selected, desc=f"v2 {split} image features"):
        triplet, meta = synth.make_triplet(case, seed)
        if triplet is None:
            exclusions.append(meta)
            continue
        synthesis.append(meta)
        for row in triplet:
            x.append(encoder(synth.images(row["pieces"], meta["canvas_side"])))
            rows.append({"source": case["path"].name, "kind": row["kind"], "label": row["label"]})
    if not x:
        raise ValueError(f"No usable {split} cases. Inspect masks.")
    return np.asarray(x), rows, exclusions, synthesis


def evaluate(x, rows, scaler, classifier, threshold):
    score = classifier.decision_function(scaler.transform(x))
    labels = np.asarray([r["label"] for r in rows])
    result = {"rows": len(rows), "source_photos": len({r['source'] for r in rows}),
              "synthetic_auc": float(roc_auc_score(labels, score)) if len(set(labels)) == 2 else None,
              "by_kind": {}, "predictions": []}
    for kind in sorted({r["kind"] for r in rows}):
        values = score[[r["kind"] == kind for r in rows]]
        result["by_kind"][kind] = {"count": len(values), "flagged": int((values > threshold).sum()),
                                   "median_score": float(np.median(values))}
    result["predictions"] = [{**r, "score": float(s), "flagged": bool(s > threshold)}
                             for r, s in zip(rows, score)]
    return result


def reference_cases():
    paths = {
        "T922_CML": Path(r"C:\chromosome_ai\philadelphia_data\reference_images\T922_CML.jpg"),
        "CELL_Atlas_CML": ROOT / "work/cell_atlas_cml_partial.jpg",
        "CELL_Atlas_ALL": ROOT / "work/cell_atlas_all_partial.jpg",
        "Mroczkowska_2022_patient": ROOT / "work/mroczkowska2022_figure1.png",
        "Vinhas_2018_patient": ROOT / "work/vinhas2018_figure1.jpg",
    }
    result = {}
    pilot = json.loads((ROOT / "outputs/philadelphia_pair_picker_pilot.json").read_text(encoding="utf8"))
    for row in pilot["results"]:
        name = row["case"]
        result.setdefault(name, {"path": paths[name], "boxes": {}})["boxes"][row["chromosome"]] = row["input_boxes_xyxy"]
    metadata = json.loads(Path(r"C:\chromosome_ai\philadelphia_data\crops\Wellcome_B0000302\crop_metadata.json").read_text(encoding="utf8"))
    result["Wellcome"] = {"path": Path(r"C:\chromosome_ai\philadelphia_data\reference_images\wellcome_B0000302.jpg"),
                          "boxes": {n: [r["box_xyxy"] for r in metadata["crops"] if r["chromosome"] == n]
                                    for n in ("9", "22")}}
    return result


def evaluate_references(encoder, scaler, classifier, threshold):
    rows = []
    for name, case in tqdm(reference_cases().items(), desc="Real reference exploration"):
        pieces = []
        for number in ("9", "22"):
            for box in case["boxes"][number]:
                with Image.open(case["path"]) as stream:
                    piece, reason = synth.prepare(stream.convert("RGB"), box)
                if piece is None:
                    break
                pieces.append(piece)
            if piece is None:
                break
        if len(pieces) != 4:
            rows.append({"source": name, "status": "review", "reason": reason})
            continue
        side = max(max(p["gray"].shape) for p in pieces)+12
        features = encoder(synth.images(pieces, side))[None]
        score = float(classifier.decision_function(scaler.transform(features))[0])
        rows.append({"source": name, "status": "scored", "score": score, "flagged": score > threshold})
    return {"usage": "reused_reference_exploration_not_independent_validation",
            "total": len(rows), "flagged": sum(r.get("flagged", False) for r in rows),
            "review": sum(r["status"] == "review" for r in rows), "results": rows}


def run(seed=42, limit=None, evaluate_real=True):
    """Extract image features and fit a NEW head; never modify deployed models.

    limit is for smoke checks only. It is recorded in every result, and omitted
    sources are not treated as successful or negative predictions.
    """
    cases = {split: synth.original.load_normal_cases(split) for split in ("train", "validation")}
    source_hashes, duplicate_sources = audit_sources(cases)
    rng = np.random.default_rng(seed)
    train = [cases["train"][i] for i in rng.permutation(len(cases["train"]))]
    # Partition original photos BEFORE generating any synthetic siblings.
    calibration_count = max(2, round(len(train)*.20))
    groups = {"fit": train[calibration_count:], "calibration": train[:calibration_count],
              "validation": cases["validation"]}
    checkpoint = Path(r"C:\chromosome_ai\tvg_stage2\models\number_652_dual_finetune_v1\best.pth")
    checkpoint_sha = sha256(checkpoint)
    encoder = ImageFeatures()
    print("Frozen encoder:", encoder.device, "| original photos:", {k: len(v) for k, v in groups.items()}, flush=True)
    sets = {key: collect(value, key, encoder, seed, limit) for key, value in groups.items()}
    names = [{r["source"] for r in values[1]} for values in sets.values()]
    if any(names[i] & names[j] for i in range(len(names)) for j in range(i)):
        raise ValueError("Source-photo leakage between fitting and evaluation")
    x, rows, _, _ = sets["fit"]
    if len(names[0]) < 4:
        raise ValueError("Need at least four usable fitting photos")
    y = [r["label"] for r in rows]
    scaler = StandardScaler().fit(x)
    classifier = LogisticRegression(C=.1, class_weight="balanced", max_iter=2000, random_state=seed)
    classifier.fit(scaler.transform(x), y)
    cx, cr, _, _ = sets["calibration"]
    controls = cx[[r["label"] == 0 for r in cr]]
    threshold = float(np.quantile(classifier.decision_function(scaler.transform(controls)), .95, method="higher"))
    report = {
        "method": synth.METHOD, "seed": seed, "limit_per_partition": limit,
        "target": "synthetic_cross_exchange_vs_matched_controls_not_clinical_t9_22",
        "encoder_checkpoint_sha256": checkpoint_sha,
        "encoder": "frozen_existing_ViT_1024_mean_vertical_flip",
        "pair_features": "abs_difference_chr9_then_chr22_2048",
        "fixed_hyperparameters": {"C": .1, "class_weight": "balanced"},
        "threshold": threshold, "threshold_source": "fit_train_photo_holdout_controls_95percentile",
        "source_photo_counts": {k: len(v) for k, v in groups.items()},
        "source_hashes": source_hashes,
        "duplicate_source_exclusions": duplicate_sources,
        "evaluations": {k: evaluate(v[0], v[1], scaler, classifier, threshold) for k, v in sets.items()},
        "exclusions": {k: v[2] for k, v in sets.items()},
        "synthesis": {k: v[3] for k, v in sets.items()},
        "limitations": ["Original-photo grouping; patient identity unavailable",
                        "Synthetic joins and length cues may dominate",
                        "Validation and references were used in earlier project development",
                        "TVG test partition not read or tuned in this run",
                        "Website and deployed classifier unchanged"],
    }
    if evaluate_real:
        report["real_reference_exploratory"] = evaluate_references(encoder, scaler, classifier, threshold)
    destination = ROOT / "outputs/synthetic_pair_v2" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    destination.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(destination / "linear_head.npz", mean=scaler.mean_, scale=scaler.scale_,
                        weights=classifier.coef_[0], bias=classifier.intercept_[0], threshold=threshold)
    for key, (features, rows, _, _) in sets.items():
        np.savez_compressed(destination / f"{key}_features.npz", features=features,
                            labels=np.asarray([r["label"] for r in rows]),
                            sources=np.asarray([r["source"] for r in rows]),
                            kinds=np.asarray([r["kind"] for r in rows]))
    (destination / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    for key, values in report["evaluations"].items():
        print(key, "usable photos", values["source_photos"], "AUC", round(values["synthetic_auc"], 3),
              "flags", {k: f"{v['flagged']}/{v['count']}" for k, v in values["by_kind"].items()})
        print(" exclusions:", dict(Counter(r["reason"] for r in report["exclusions"][key])))
    if evaluate_real:
        result = report["real_reference_exploratory"]
        print("Real references: flagged", result["flagged"], "/", result["total"], "review", result["review"])
    print("Saved:", destination)
    return report, destination
