"""Expand TRAIN normal controls; keep prior normal37 evaluation and all variants visible."""
import importlib
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

import compare_segmented_translocation_v3 as comparison
from evaluate_box_mask_v1 import Predictor
from evaluate_normal37_v3 import score
from train_synthetic_pair_v2 import ImageFeatures, audit_sources, evaluate, reference_cases, sha256

ROOT = Path(__file__).resolve().parents[1]


def load_features(path):
    with np.load(path, allow_pickle=False) as f:
        x = f["features"].copy()
        rows = [{"source": str(n), "kind": str(k), "label": int(y)}
                for n, k, y in zip(f["sources"], f["kinds"], f["labels"])]
    return x, rows


def extra_controls(cases, existing, predictor, encoder, seed, limit):
    features, rows, audits = [], [], []
    selected = [c for c in cases if c["path"].name not in existing]
    if limit is not None:
        selected = selected[:limit]
    for case in tqdm(selected, desc="Additional TRAIN normal controls"):
        operations, records = comparison.prepare_case(case, predictor)
        generated, metadata = {}, {}
        for arm in comparison.ARMS:
            generated[arm], metadata[arm] = comparison.synth.make_triplet(case, seed, prepare_fn=operations[arm])
        if generated["learned"] is None:
            audits.append({"source": case["path"].name, "status": "excluded", "reason": metadata["learned"],
                           "mask_records": records["learned"]})
            continue
        side = max(metadata[a]["canvas_side"] for a in comparison.ARMS if generated[a] is not None)
        for row in generated["learned"]:
            if row["label"] != 0:
                continue  # No extra synthetic positives from difficult masks.
            features.append(encoder(comparison.synth.images(row["pieces"], side)))
            rows.append({"source": case["path"].name, "kind": row["kind"], "label": 0})
        audits.append({"source": case["path"].name, "status": "normal_control_added",
                       "mask_review_needed": any(r["review_flags"] for r in records["learned"]),
                       "mask_records": records["learned"]})
    return (np.asarray(features) if features else np.empty((0, 2048), dtype=np.float32)), rows, audits


def reference_features(predictor, encoder):
    features, names = [], []
    for name, case in tqdm(reference_cases().items(), desc="Fixed reference images"):
        operations, _ = comparison.prepare_case(case, predictor)
        pieces = {a: [] for a in comparison.ARMS}
        for arm in comparison.ARMS:
            for number in ("9", "22"):
                for box in case["boxes"][number]:
                    piece, reason = operations[arm](None, box)
                    if reason:
                        raise ValueError(f"Prior reference preprocessing no longer matches: {name}")
                    pieces[arm].append(piece)
        side = max(max(p["gray"].shape) for ps in pieces.values() for p in ps)+12
        features.append(encoder(comparison.synth.images(pieces["learned"], side)))
        names.append(name)
    return np.asarray(features), names


def calibrate(scaler, classifier, controls):
    return float(np.quantile(classifier.decision_function(scaler.transform(controls)), .95, method="higher"))


def as_head(scaler, classifier, threshold):
    return {"mean": scaler.mean_, "scale": scaler.scale_, "weights": classifier.coef_[0],
            "bias": classifier.intercept_[0], "threshold": threshold}


def assess(head, normal_x, normal_rows, reference_x, reference_names):
    threshold = float(head["threshold"])
    normal = []
    for feature, old in zip(normal_x, normal_rows):
        value = score(feature, head)
        flagged = value > threshold
        normal.append({"source": old["source"], "subset": old["subset"], "score": value,
                       "flagged": flagged, "mask_needs_review": old["mask_needs_review"],
                       "operational_status": "review" if old["mask_needs_review"] else "suspect" if flagged else "below_threshold"})
    refs = [{"source": name, "score": score(x, head), "flagged": score(x, head) > threshold}
            for x, name in zip(reference_x, reference_names)]
    return {"threshold": threshold,
            "normal37_flags": sum(r["flagged"] for r in normal),
            "common6_flags": sum(r["flagged"] for r in normal if r["subset"] == "common"),
            "additional31_flags": sum(r["flagged"] for r in normal if r["subset"] == "additional"),
            "normal37_operational": dict(Counter(r["operational_status"] for r in normal)),
            "reference6_flags": sum(r["flagged"] for r in refs),
            "normal_results": normal, "reference_results": refs}


def run(comparison_folder, normal37_folder, limit_additional=None):
    importlib.reload(comparison.synth)
    comparison_folder, normal37_folder = Path(comparison_folder), Path(normal37_folder)
    baseline = json.loads((comparison_folder / "report.json").read_text())
    normal_report = json.loads((normal37_folder / "report.json").read_text())
    if baseline["limit_per_partition"] is not None:
        raise ValueError("Use the full v3 comparison report")
    if Path(normal_report["input_comparison"]).resolve() != comparison_folder.resolve():
        raise ValueError("Normal37 cache belongs to another comparison")
    if sha256(comparison_folder/"learned_head.npz") != normal_report["head_sha256"]:
        raise ValueError("Saved baseline head changed")
    if sha256(Path(baseline["segmentation_folder"])/"best.pt") != baseline["segmentation_checkpoint_sha256"]:
        raise ValueError("Segmentation weights changed")
    checkpoint = Path(r"C:\chromosome_ai\tvg_stage2\models\number_652_dual_finetune_v1\best.pth")
    if sha256(checkpoint) != baseline["encoder_checkpoint_sha256"]:
        raise ValueError("Image encoder changed")
    with np.load(normal37_folder / "features.npz", allow_pickle=False) as f:
        normal_x, normal_names = f["features"].copy(), [str(n) for n in f["sources"]]
    normal_lookup = {r["source"]: r for r in normal_report["results"]}
    normal_rows = [normal_lookup[n] for n in normal_names]
    with np.load(comparison_folder / "learned_head.npz", allow_pickle=False) as f:
        old_head = {k: f[k].copy() for k in f.files}
    assert all(np.isclose(score(x, old_head), r["score"], atol=1e-4) for x, r in zip(normal_x, normal_rows))
    # Reconstruct exactly the v3 source plan; all segmentation annotation sources
    # remain excluded from classifier calibration, including epoch-selection ones.
    cases = {"train": comparison.synth.original.load_normal_cases("train")}
    hashes, duplicates = audit_sources(cases)
    if any(h not in baseline["source_hashes"] or baseline["source_hashes"][h] != r for h, r in hashes.items()):
        raise ValueError("Training sources changed since baseline")
    protected = set(baseline["protected_segmentation_source_hashes"])
    order = np.random.default_rng(baseline["seed"]).permutation(len(cases["train"]))
    train = [cases["train"][i] for i in order]
    eligible = [c for c in train if sha256(c["path"]) not in protected]
    calibration = eligible[:baseline["source_counts"]["calibration"]]
    calibration_names = {c["path"].name for c in calibration}
    groups = {"fit": [c for c in train if c["path"].name not in calibration_names], "calibration": calibration}
    base_sets = {k: load_features(comparison_folder/f"learned_{k}_features.npz") for k in groups}
    for key, (_, rows) in base_sets.items():
        if not {r["source"] for r in rows} <= {c["path"].name for c in groups[key]}:
            raise ValueError("Source partition changed")
    predictor, encoder = Predictor(baseline["segmentation_folder"]), ImageFeatures()
    extra = {k: extra_controls(value, {r["source"] for r in base_sets[k][1]}, predictor, encoder,
                               baseline["seed"], limit_additional) for k, value in groups.items()}
    x = np.vstack((base_sets["fit"][0], extra["fit"][0]))
    fit_rows = base_sets["fit"][1]+extra["fit"][1]
    calibration_x = np.vstack((base_sets["calibration"][0], extra["calibration"][0]))
    calibration_rows = base_sets["calibration"][1]+extra["calibration"][1]
    assert not {r["source"] for r in fit_rows} & {r["source"] for r in calibration_rows}
    assert not ({r["source"] for r in fit_rows+calibration_rows} & set(normal_names))
    scaler = StandardScaler().fit(x)
    classifier = LogisticRegression(C=.1, class_weight="balanced", max_iter=2000, random_state=baseline["seed"])
    classifier.fit(scaler.transform(x), [r["label"] for r in fit_rows])
    cx, cr = base_sets["calibration"]
    old_controls = cx[[r["label"] == 0 for r in cr]]
    all_controls = calibration_x[[r["label"] == 0 for r in calibration_rows]]
    thresholds = {"B_expanded_fit_same_calibration": calibrate(scaler, classifier, old_controls),
                  "C_expanded_fit_expanded_calibration": calibrate(scaler, classifier, all_controls)}
    reference_x, reference_names = reference_features(predictor, encoder)
    expected_refs = {r["source"]: r["score"] for r in baseline["real_references"]["learned"]}
    if not all(np.isclose(score(x, old_head), expected_refs[n], atol=.02) for x, n in zip(reference_x, reference_names)):
        raise ValueError("Reference preprocessing does not reproduce baseline")
    heads = {"A_saved_baseline": old_head,
             **{k: as_head(scaler, classifier, threshold) for k, threshold in thresholds.items()}}
    report = {"purpose": "expanded_normal_controls_development_ablation", "seed": baseline["seed"],
              "limit_additional_per_partition": limit_additional, "input_comparison": str(comparison_folder.resolve()),
              "input_normal37": str(normal37_folder.resolve()), "protected_source_hashes": sorted(protected),
              "fit_source_names": sorted({r["source"] for r in fit_rows}),
              "calibration_source_names": sorted({r["source"] for r in calibration_rows}),
              "training_counts": {"old_fit_sources": len({r["source"] for r in base_sets["fit"][1]}),
                                  "new_fit_sources": len({r["source"] for r in fit_rows}),
                                  "old_calibration_sources": len({r["source"] for r in cr}),
                                  "new_calibration_sources": len({r["source"] for r in calibration_rows}),
                                  "synthetic_positive_rows_unchanged": sum(r["label"] == 1 for r in fit_rows)},
              "additional_normal_audits": {k: v[2] for k, v in extra.items()},
              "variants": {k: assess(h, normal_x, normal_rows, reference_x, reference_names) for k, h in heads.items()},
              "limitations": ["Additional data are normal TRAIN controls, not confirmed clinical negatives",
                              "Difficult synthetic positives are not added; positive source set stays fixed",
                              "All cases with mask-review flags remain subject to review",
                              "Normal37 and reference6 reused development data; do not select a clinical threshold from them",
                              "B isolates fit-data expansion, C also changes calibration population with fixed quantile",
                              "No TVG test evaluation, website update or confidence calibration"]}
    validation_set = load_features(comparison_folder / "learned_validation_features.npz")
    report["common_synthetic_validation"] = {k: evaluate(*validation_set, scaler, classifier, t) for k, t in thresholds.items()}
    folder = ROOT / "outputs/expanded_normal_v4" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True, exist_ok=False)
    for key, head in heads.items(): np.savez_compressed(folder / f"{key}_head.npz", **head)
    np.savez_compressed(folder/"expanded_fit.npz", features=x, sources=np.asarray([r["source"] for r in fit_rows]),
                        kinds=np.asarray([r["kind"] for r in fit_rows]), labels=np.asarray([r["label"] for r in fit_rows]))
    np.savez_compressed(folder/"expanded_calibration.npz", features=calibration_x,
                        sources=np.asarray([r["source"] for r in calibration_rows]),
                        kinds=np.asarray([r["kind"] for r in calibration_rows]), labels=np.asarray([r["label"] for r in calibration_rows]))
    (folder/"report.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print("TRAIN source counts:", report["training_counts"])
    for name, values in report["variants"].items():
        print(name, "normal flags", values["normal37_flags"], "/37", "reference flags", values["reference6_flags"], "/6",
              "threshold", round(values["threshold"], 3))
    print("Saved:", folder)
    return report, folder
