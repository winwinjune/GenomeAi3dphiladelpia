"""Synthetic-task ablation: length negatives and shape-preserved content exchanges.

These augmentation labels are NOT clinical normal/translocation ground truth.
"""
import importlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

import compare_segmented_translocation_v3 as comparison
from evaluate_box_mask_v1 import Predictor
from evaluate_normal37_v3 import score
from expand_normal_controls_v4 import as_head, assess, calibrate, load_features, reference_features
from probe_length_band_v5 import variants, KINDS
from train_synthetic_pair_v2 import ImageFeatures, sha256

ROOT = Path(__file__).resolve().parents[1]


def train_head(features, rows, controls, seed):
    scaler = StandardScaler().fit(features)
    model = LogisticRegression(C=.1, class_weight="balanced", max_iter=2000, random_state=seed)
    model.fit(scaler.transform(features), [r["label"] for r in rows])
    return as_head(scaler, model, calibrate(scaler, model, controls))


def run(expansion_folder, probe_folder, limit_training_sources=None):
    importlib.reload(comparison.synth)
    expansion_folder, probe_folder = Path(expansion_folder), Path(probe_folder)
    expansion = json.loads((expansion_folder/"report.json").read_text())
    probes = json.loads((probe_folder/"report.json").read_text())
    if expansion["limit_additional_per_partition"] is not None or probes["limit"] is not None:
        raise ValueError("Use full v4 expansion and full v5 probe reports")
    if Path(probes["input_expansion"]).resolve() != expansion_folder.resolve():
        raise ValueError("Probe features belong to another baseline")
    baseline = json.loads((Path(expansion["input_comparison"])/"report.json").read_text())
    segmentation = Path(baseline["segmentation_folder"])
    if sha256(segmentation/"best.pt") != baseline["segmentation_checkpoint_sha256"]:
        raise ValueError("Segmentation weights changed")
    if sha256(Path(r"C:\chromosome_ai\tvg_stage2\models\number_652_dual_finetune_v1\best.pth")) != baseline["encoder_checkpoint_sha256"]:
        raise ValueError("Image encoder changed")
    x_base, base_rows = load_features(expansion_folder/"expanded_fit.npz")
    x_cal, calibration_rows = load_features(expansion_folder/"expanded_calibration.npz")
    fit_names = {r["source"] for r in base_rows}
    calibration_names = {r["source"] for r in calibration_rows}
    positive_names = {r["source"] for r in base_rows if r["label"] == 1}
    if fit_names & calibration_names:
        raise ValueError("Source leakage")
    controls = x_cal[[r["label"] == 0 for r in calibration_rows]]
    cases = {c["path"].name: c for c in comparison.synth.original.load_normal_cases("train")}
    selected = sorted(fit_names)
    if limit_training_sources is not None:
        selected = selected[:limit_training_sources]
    predictor, encoder = Predictor(segmentation), ImageFeatures()
    lengths, length_rows, exchanges, exchange_rows, exclusions, audits = [], [], [], [], [], []
    for name in tqdm(selected, desc="TRAIN length-controls / content exchanges"):
        case = cases[name]
        digest = sha256(case["path"])
        if baseline["source_hashes"].get(digest) != {"source": name, "split": "train"}:
            raise ValueError("Training source identity changed")
        operations, records = comparison.prepare_case(case, predictor)
        generated, metadata = {}, {}
        for arm in comparison.ARMS:
            generated[arm], metadata[arm] = comparison.synth.make_triplet(case, baseline["seed"], prepare_fn=operations[arm])
        if generated["learned"] is None:
            exclusions.append({"source": name, "reason": metadata["learned"]})
            continue
        transformed = variants(generated["learned"], metadata["learned"])
        side = max(metadata[a]["canvas_side"] for a in comparison.ARMS if generated[a] is not None)
        lengths.append(encoder(comparison.synth.images(transformed["length_only"], side)))
        length_rows.append({"source": name, "kind": "length_only", "label": 0})
        # Keep the original positive source population fixed: avoid silently
        # declaring all difficult masks trustworthy synthetic-positive sources.
        if name in positive_names:
            exchanges.append(encoder(comparison.synth.images(transformed["shape_preserved_exchange"], side)))
            exchange_rows.append({"source": name, "kind": "shape_preserved_exchange", "label": 1})
        audits.append({"source": name, "mask_review_needed": any(r["review_flags"] for r in records["learned"]),
                       "review_records": records["learned"]})
    length_x = np.asarray(lengths, dtype=np.float32).reshape(-1, 2048)
    exchange_x = np.asarray(exchanges, dtype=np.float32).reshape(-1, 2048)
    if not len(length_x) or not len(exchange_x):
        raise ValueError("Not enough diagnostic augmentations; increase source limit")
    x_d, rows_d = np.vstack((x_base, length_x)), base_rows+length_rows
    x_e, rows_e = np.vstack((x_d, exchange_x)), rows_d+exchange_rows
    heads = {}
    for name in expansion["variants"]:
        with np.load(expansion_folder/f"{name}_head.npz", allow_pickle=False) as f:
            heads[name] = {k: f[k].copy() for k in f.files}
    heads["D_length_negative"] = train_head(x_d, rows_d, controls, baseline["seed"])
    heads["E_length_negative_shape_positive"] = train_head(x_e, rows_e, controls, baseline["seed"])
    normal_folder = Path(expansion["input_normal37"])
    normal_report = json.loads((normal_folder/"report.json").read_text())
    with np.load(normal_folder/"features.npz", allow_pickle=False) as f:
        normal_x, names = f["features"].copy(), [str(n) for n in f["sources"]]
    lookup = {r["source"]: r for r in normal_report["results"]}
    normal_rows = [lookup[n] for n in names]
    if (fit_names | calibration_names) & set(names):
        raise ValueError("Training and normal evaluation overlap")
    reference_x, reference_names = reference_features(predictor, encoder)
    a_name = "A_saved_baseline"
    expected = {r["source"]: r["score"] for r in expansion["variants"][a_name]["reference_results"]}
    if not all(np.isclose(score(x, heads[a_name]), expected[n], atol=.02) for x,n in zip(reference_x, reference_names)):
        raise ValueError("Reference preprocessing changed")
    with np.load(probe_folder/"features.npz", allow_pickle=False) as f:
        probe_x, probe_sources, probe_kinds = f["features"].copy(), f["sources"].copy(), f["kinds"].copy()
    if (fit_names | calibration_names) & set(map(str, probe_sources)):
        raise ValueError("Training and diagnostic probes overlap")
    probe_scores = {}
    for name, head in heads.items():
        probe_scores[name] = {}
        for kind in KINDS:
            values = [score(x, head) for x,k in zip(probe_x, probe_kinds) if str(k) == kind]
            probe_scores[name][kind] = {"count": len(values),
                                      "threshold_exceeded": sum(v > float(head["threshold"]) for v in values),
                                      "median_score": float(np.median(values))}
    report = {"purpose": "synthetic_invariance_training_ablation_not_clinical_validation",
              "limit_training_sources": limit_training_sources, "input_expansion": str(expansion_folder.resolve()),
              "input_probes": str(probe_folder.resolve()), "segmentation_checkpoint_sha256": baseline["segmentation_checkpoint_sha256"],
              "encoder_checkpoint_sha256": baseline["encoder_checkpoint_sha256"],
              "training_sources": sorted(fit_names), "calibration_sources": sorted(calibration_names),
              "added_length_controls": len(length_rows), "added_shape_exchanges": len(exchange_rows),
              "original_positive_sources": len(positive_names), "exclusions": exclusions, "mask_audits": audits,
              "label_definition": {"0": "nonexchange augmentation control", "1": "synthetic exchange augmentation"},
              "fixed_parameters": {"C": .1, "class_weight": "balanced", "calibration": "same full v4 original/sham controls, 95percentile"},
              "evaluations": {name: assess(h, normal_x, normal_rows, reference_x, reference_names) for name,h in heads.items()},
              "probe_responses": probe_scores,
              "limitations": ["Length and pixel-profile transformations are artificial, not clinical labels",
                              "D/E thresholds use the same unchanged calibration sources and quantile policy",
                              "Validation37 and reference6 are reused development data",
                              "No hyperparameter search or model selection from these evaluation results",
                              "Mask-review states remain; no deployment or calibrated reliability"]}
    folder = ROOT/"outputs/invariant_training_v6"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True, exist_ok=False)
    for name, head in heads.items(): np.savez_compressed(folder/f"{name}_head.npz", **head)
    np.savez_compressed(folder/"additional_features.npz", length_features=length_x,
                        length_sources=np.asarray([r["source"] for r in length_rows]),
                        shape_features=exchange_x, shape_sources=np.asarray([r["source"] for r in exchange_rows]))
    (folder/"report.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print("Added length controls:",len(length_rows),"shape-preserved exchanges:",len(exchange_rows))
    for name, result in report["evaluations"].items():
        print(name,"normal flags",result["normal37_flags"],"/37","reference flags",result["reference6_flags"],"/6")
        print(" diagnostic probes:",{k:v["threshold_exceeded"] for k,v in probe_scores[name].items()})
    print("Saved:", folder)
    return report, folder
