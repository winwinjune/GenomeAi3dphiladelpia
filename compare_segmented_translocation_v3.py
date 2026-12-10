"""Matched source-photo experiment: heuristic vs learned masks, kept off website.

The target is synthetic exchange. Scorable inputs can still require mask review.
All sources used in segmentation fitting OR epoch selection stay out of classifier
calibration. This is development research, not clinical validation.
"""
import json
import importlib
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

import synthetic_pair_v2 as synth
from audit_synthetic_masks_v2 import trace
from evaluate_box_mask_v1 import Predictor
from train_synthetic_pair_v2 import ImageFeatures, audit_sources, evaluate, reference_cases, sha256

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("heuristic", "learned")


def upright_mask(gray, mask):
    """Rotate the supplied mask; do not threshold a learned mask a second time."""
    y, x = np.nonzero(mask)
    if len(x) < 20:
        return None
    vx, vy = np.linalg.eigh(np.cov(np.vstack((x-x.mean(), y-y.mean()))))[1][:, -1]
    base = np.degrees(np.arctan2(vy, vx))
    pad = max(gray.shape)
    g = np.pad(np.where(mask, gray, 255), pad, constant_values=255)
    m = np.pad(mask.astype(float), pad)
    best = None
    for angle in (base-90, 90-base, base+90, -base-90):
        rotated = ndi.rotate(m, angle, reshape=False, order=1) > .5
        yy, xx = np.nonzero(rotated)
        if not len(yy):
            continue
        ratio = (np.ptp(yy)+1)/(np.ptp(xx)+1)
        if best is None or ratio > best[0]:
            best = ratio, angle, rotated, yy, xx
    if best is None:
        return None
    _, angle, rotated, yy, xx = best
    region = slice(yy.min(), yy.max()+1), slice(xx.min(), xx.max()+1)
    gray = ndi.rotate(g, angle, reshape=False, order=1, cval=255)[region]
    return {"gray": gray, "mask": rotated[region], "background": 255.}


def prepare_case(case, predictor):
    caches = {arm: {} for arm in ARMS}
    records = {arm: [] for arm in ARMS}
    with Image.open(case["path"]) as source:
        photo = source.convert("RGB")
    for number in ("9", "22"):
        for index, box in enumerate(case["boxes"][number]):
            base = trace(photo, box, .15)
            learned = predictor.predict(photo, box)
            for arm in ARMS:
                if arm == "heuristic":
                    gray, mask, bounds = base["gray"], base["mask"], base["bounds"]
                    review_flags = [base["record"]["reason"]] if base["record"]["reason"] != "no_edge_or_size_flag" else []
                else:
                    gray, mask, bounds = learned["old"]["gray"], learned["selected"], learned["old"]["bounds"]
                    review_flags = learned["record"]["flags"]
                x1, y1, x2, y2 = map(int, map(round, box))
                left, top = bounds[:2]
                area = int(mask.sum())
                inside = int(mask[y1-top:y2-top, x1-left:x2-left].sum())/max(1, area)
                edge = bool(mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any())
                # Identical BASIC scorability rules in both arms. Additional
                # shape flags stay visible: scoring does not approve the mask.
                reason = "small_mask" if area < 20 else "crop_edge" if edge else "outside_box" if inside < .65 else None
                piece = upright_mask(gray, mask) if reason is None else None
                if piece is None and reason is None:
                    reason = "rotation_failed"
                caches[arm][tuple(box)] = piece, reason
                records[arm].append({"number": number, "index": index, "scorable": reason is None,
                                     "reason": reason, "review_flags": review_flags})
    triplets, metadata = {}, {}
    for arm in ARMS:
        def operation(photo, box, arm=arm):
            return caches[arm][tuple(box)]
        triplets[arm], metadata[arm] = operation, records[arm]
    return triplets, metadata


def prepare_partition(cases, predictor, seed, limit=None):
    prepared, exclusions, coverage = [], [], []
    selected = cases if limit is None else cases[:limit]
    for case in tqdm(selected, desc="Paired mask preparation"):
        operations, records = prepare_case(case, predictor)
        coverage.append({"source": case["path"].name, "masks": records})
        rows, meta = {}, {}
        for arm in ARMS:
            rows[arm], meta[arm] = synth.make_triplet(case, seed, prepare_fn=operations[arm])
        if any(rows[arm] is None for arm in ARMS):
            exclusions.append({"source": case["path"].name,
                               "arm_reasons": {arm: meta[arm] if rows[arm] is None else "scorable" for arm in ARMS}})
            continue
        # Keep canvas size identical between arms, avoiding a framing shortcut.
        side = max(meta[arm]["canvas_side"] for arm in ARMS)
        assert meta["heuristic"]["fractions"] == meta["learned"]["fractions"]
        assert meta["heuristic"]["changed_indices"] == meta["learned"]["changed_indices"]
        prepared.append({"source": case["path"].name, "rows": rows, "side": side,
                         "metadata": meta, "masks": records})
    return prepared, exclusions, coverage


def extract(prepared, encoder):
    result = {}
    for arm in ARMS:
        features, rows = [], []
        for case in tqdm(prepared, desc=f"{arm} image features"):
            for row in case["rows"][arm]:
                features.append(encoder(synth.images(row["pieces"], case["side"])))
                rows.append({"source": case["source"], "kind": row["kind"], "label": row["label"]})
        result[arm] = (np.asarray(features) if features else np.empty((0, 2048), dtype=np.float32), rows)
    return result


def fit_head(fit, calibration, seed):
    x, rows = fit
    scaler = StandardScaler().fit(x)
    model = LogisticRegression(C=.1, class_weight="balanced", max_iter=2000, random_state=seed)
    model.fit(scaler.transform(x), [r["label"] for r in rows])
    cx, cr = calibration
    controls = cx[[r["label"] == 0 for r in cr]]
    threshold = float(np.quantile(model.decision_function(scaler.transform(controls)), .95, method="higher"))
    return scaler, model, threshold


def run(segmentation_folder, seed=42, limit=None):
    # A Jupyter kernel may still have the pre-prepare_fn generator imported.
    importlib.invalidate_caches()
    importlib.reload(synth)
    predictor = Predictor(segmentation_folder)
    protected = {r["source_sha256"] for r in predictor.source_manifest["rows"]}
    cases = {s: synth.original.load_normal_cases(s) for s in ("train", "validation")}
    hashes, duplicates = audit_sources(cases)
    if any(d in protected and row["split"] != "train" for d, row in hashes.items()):
        raise ValueError("Segmentation annotations leak into classifier evaluation")
    order = np.random.default_rng(seed).permutation(len(cases["train"]))
    train = [cases["train"][i] for i in order]
    eligible = [c for c in train if sha256(c["path"]) not in protected]
    count = max(2, round(len(train)*.20))
    if len(eligible) < count:
        raise ValueError("Insufficient calibration sources outside segmentation annotation pool")
    calibration = eligible[:count]
    calibration_names = {c["path"].name for c in calibration}
    groups = {"fit": [c for c in train if c["path"].name not in calibration_names],
              "calibration": calibration, "validation": cases["validation"]}
    material = {key: prepare_partition(value, predictor, seed, limit) for key, value in groups.items()}
    if len(material["fit"][0]) < 4 or len(material["calibration"][0]) < 2:
        raise ValueError("Not enough COMMON scorable sources for a paired pilot; increase limit or inspect masks")
    encoder = ImageFeatures()
    sets = {key: extract(value[0], encoder) for key, value in material.items()}
    names = [{c["source"] for c in value[0]} for value in material.values()]
    if any(names[i]&names[j] for i in range(len(names)) for j in range(i)):
        raise ValueError("Source leakage")
    folder = ROOT / "outputs/segmented_translocation_v3" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True, exist_ok=False)
    report = {"purpose": "matched_synthetic_exchange_development_comparison", "seed": seed,
              "limit_per_partition": limit, "segmentation_folder": str(Path(segmentation_folder).resolve()),
              "segmentation_checkpoint_sha256": sha256(Path(segmentation_folder)/"best.pt"),
              "encoder_checkpoint_sha256": sha256(Path(r"C:\chromosome_ai\tvg_stage2\models\number_652_dual_finetune_v1\best.pth")),
              "protected_segmentation_source_hashes": sorted(protected), "source_hashes": hashes,
              "duplicates": duplicates, "source_counts": {k: len(v) for k, v in groups.items()},
              "attempted_source_counts": {k: len(v[2]) for k, v in material.items()},
              "basic_input_policy": {"minimum_area": 20, "minimum_inside_fraction": .65,
                                     "crop_edge": "reject", "additional_geometry_flags": "retain_as_review_not_approval"},
              "fixed_head_parameters": {"C": .1, "class_weight": "balanced", "normal_calibration_quantile": .95},
              "common_scorable_sources": {k: [c["source"] for c in v[0]] for k, v in material.items()},
              "exclusions": {k: v[1] for k, v in material.items()},
              "mask_review_records": {k: v[2] for k, v in material.items()}, "arms": {},
              "limitations": ["Fixed basic scorability checks; additional mask review flags do not disappear",
                              "Common-source conditional results must be read with excluded counts",
                              "Segmentation annotated sources excluded from head calibration",
                              "Frozen number encoder used TVG training sources in prior work",
                              "Synthetic joins, source domain differences and prior development reuse remain",
                              "TVG test unused; no website or deployed model changed"]}
    report["arm_coverage"] = {
        key: {arm: {"basic_scorable_photos": sum(all(c["scorable"] for c in r["masks"][arm]) for r in value[2]),
                    "no_additional_review_flags_photos": sum(all(c["scorable"] and not c["review_flags"] for c in r["masks"][arm]) for r in value[2]),
                    "mask_review_flag_counts": dict(Counter(flag for r in value[2] for c in r["masks"][arm] for flag in c["review_flags"]))}
              for arm in ARMS} for key, value in material.items()}
    heads = {}
    for arm in ARMS:
        scaler, model, threshold = fit_head(sets["fit"][arm], sets["calibration"][arm], seed)
        heads[arm] = scaler, model, threshold
        report["arms"][arm] = {"threshold": threshold,
            "evaluations": {k: evaluate(*value[arm], scaler, model, threshold) if len(value[arm][1])
                            else {"source_photos": 0, "status": "no_common_inputs"} for k, value in sets.items()}}
        np.savez_compressed(folder / (arm+"_head.npz"), mean=scaler.mean_, scale=scaler.scale_,
                            weights=model.coef_[0], bias=model.intercept_[0], threshold=threshold)
        for key, values in sets.items():
            x, rows = values[arm]
            np.savez_compressed(folder / f"{arm}_{key}_features.npz", features=x,
                                sources=np.asarray([r["source"] for r in rows]),
                                kinds=np.asarray([r["kind"] for r in rows]),
                                labels=np.asarray([r["label"] for r in rows]))
    report["real_references"] = _references(predictor, encoder, heads)
    (folder / "report.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print("Common source photos:", {k: len(v) for k, v in report["common_scorable_sources"].items()})
    print("Validation mask coverage (scorable does not mean approved):", report["arm_coverage"]["validation"])
    for arm in ARMS:
        result = report["arms"][arm]["evaluations"]["validation"]
        print(arm, "validation", result.get("by_kind", result), flush=True)
        print(arm, "reference flags", sum(r.get("flagged", False) for r in report["real_references"][arm]),
              "/6", "scored", sum(r["status"] == "scored" for r in report["real_references"][arm]))
    print("Saved:", folder)
    return report, folder


def _references(predictor, encoder, heads):
    result = {arm: [] for arm in ARMS}
    for name, case in reference_cases().items():
        operations, records = prepare_case(case, predictor)
        pieces = {arm: [] for arm in ARMS}
        reasons = {arm: None for arm in ARMS}
        for arm in ARMS:
            for n in ("9", "22"):
                for box in case["boxes"][n]:
                    piece, reason = operations[arm](None, box)
                    if reason:
                        reasons[arm] = reason
                    pieces[arm].append(piece)
        common = all(reason is None for reason in reasons.values())
        side = max(max(p["gray"].shape) for ps in pieces.values() for p in ps) + 12 if common else None
        for arm in ARMS:
            if not common:
                result[arm].append({"source": name, "status": "review", "arm_reasons": reasons})
                continue
            scaler, model, threshold = heads[arm]
            score = float(model.decision_function(scaler.transform(encoder(synth.images(pieces[arm], side))[None]))[0])
            result[arm].append({"source": name, "status": "scored", "score": score,
                                "flagged": score > threshold, "mask_review_flags": records[arm]})
    return result
