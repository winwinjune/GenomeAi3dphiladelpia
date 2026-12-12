"""G candidate: frozen encoder + framing-augmented synthetic-task head (Claude, 2026-11-24).

Spec: outputs/G_framing_training_plan_v35.md (draft under Codex re-review; code written in parallel by user decision
to meet the 2-week deadline). E/F heads and thresholds are never modified. Writes a NEW folder each run.

Jupyter (GPU, user-run):
    import sys; sys.path.insert(0, r'C:\\Users\\sdfg0\\Documents\\Codex\\2026-11-04\\rmw\\work')
    import train_framing_controls_v35 as g
    g.plan()                                   # no model weights; input locks, counts, E reproduction (CPU)
    report, folder = g.run(limit_training_sources=10)   # software pilot - do not interpret
    report, folder = g.run()                   # full fit (resumes cached sources)
"""
import hashlib
import json
import platform
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
from tqdm import tqdm

import framing_views_v35 as fv

ROOT = Path(__file__).resolve().parents[1]
V6 = ROOT/"outputs/invariant_training_v6/20261121_235210_475417"
V11 = ROOT/"outputs/image_style_probe_v11/20261122_034525_926730"
PLAN = ROOT/"outputs/paper_evidence_v23/fixed_model_plan.json"
OUT = ROOT/"outputs/framing_training_v35"
CACHE = ROOT/"outputs/framing_training_cache_v35"
E = "E_length_negative_shape_positive"
G = "G_framing_augmented"
KINDS = ("original", "sham_rejoin", "cross_exchange", "shape_preserved_exchange")
LOCKED_SHA = {  # v35 §2; any change stops the run
    "v6_report": "8f0aad0ef50d197fce93b4e2a10b1c70bcc09fbdcbb30353f2f47f2ff9c9cb18",
    "expanded_fit": "e7db0f7ad115417ff6b4c5827cfd95d7965fa870db512dfe3b9ae8cee88578eb",
    "expanded_calibration": "1ada2cc1a998cebde9616b242d55ffa988b3f706120a95cd1e2d201cb909e09e",
    "additional_features": "f71ce9c06a4b14c4d737fc71737c0b506a6f85ae8dcf752a422db8ade8bb57bb",
}
EXPECTED = dict(groups=1597, label0=1419, label1=178, fit_sources=473, cal_sources=118, controls=236, e_rows=148)
REPRO_TOL = .03
BASELINE_ATOL, BASELINE_RTOL = .002, .01
INTERPOLATION = "torchvision Resize((224,224),antialias=True) default bilinear; Grayscale(3); ImageNet Normalize; vflip-avg; L2; bf16"
CODE = ("train_framing_controls_v35.py", "framing_views_v35.py", "train_style_controls_v12.py",
        "probe_length_band_v5.py", "synthetic_pair_v2.py", "compare_segmented_translocation_v3.py",
        "train_synthetic_pair_v2.py", "expand_normal_controls_v4.py")


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _text_sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def _load(path):
    from expand_normal_controls_v4 import load_features
    return load_features(path)


def inputs():
    """Locked feature inputs and populations (CPU only)."""
    v6_report = V6/"report.json"
    if _sha(v6_report) != LOCKED_SHA["v6_report"]:
        raise ValueError("v6 report changed")
    training = json.loads(v6_report.read_text())
    if training["limit_training_sources"] is not None:
        raise ValueError("v6 must be the full run")
    expansion_folder = Path(training["input_expansion"])
    files = {"expanded_fit": expansion_folder/"expanded_fit.npz",
             "expanded_calibration": expansion_folder/"expanded_calibration.npz",
             "additional_features": V6/"additional_features.npz"}
    for key, path in files.items():
        if _sha(path) != LOCKED_SHA[key]:
            raise ValueError(f"Locked feature file changed: {key}")
    expansion = json.loads((expansion_folder/"report.json").read_text())
    comparison_report = Path(expansion["input_comparison"])/"report.json"
    baseline = json.loads(comparison_report.read_text())
    x, rows = _load(files["expanded_fit"])
    cal, cal_rows = _load(files["expanded_calibration"])
    with np.load(files["additional_features"], allow_pickle=False) as f:
        lengths, shapes = f["length_features"].copy(), f["shape_features"].copy()
        length_names, shape_names = list(map(str, f["length_sources"])), list(map(str, f["shape_sources"]))
    rows = rows+[dict(source=n, kind="length_only", label=0) for n in length_names]
    rows += [dict(source=n, kind="shape_preserved_exchange", label=1) for n in shape_names]
    x = np.vstack((x, lengths, shapes))
    keys = [(r["source"], r["kind"]) for r in rows]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate base group")
    fit_names, cal_names = set(training["training_sources"]), set(training["calibration_sources"])
    if {r["source"] for r in rows} != fit_names or {r["source"] for r in cal_rows} != cal_names or fit_names & cal_names:
        raise ValueError("Training/calibration population changed")
    control_mask = [r["label"] == 0 for r in cal_rows]
    controls, control_rows = cal[control_mask], [r for r, m in zip(cal_rows, control_mask) if m]
    labels = [r["label"] for r in rows]
    counts = dict(groups=len(rows), label0=labels.count(0), label1=labels.count(1), fit_sources=len(fit_names),
                  cal_sources=len(cal_names), controls=len(control_rows))
    for k, v in counts.items():
        if v != EXPECTED[k]:
            raise ValueError(f"Count changed: {k}={v}, expected {EXPECTED[k]}")
    positives = sorted({r["source"] for r in rows if r["label"] == 1})
    return dict(training=training, expansion_folder=expansion_folder, baseline=baseline, files=files,
                comparison_report=comparison_report, x=x, rows=rows, controls=controls, control_rows=control_rows,
                fit_names=sorted(fit_names), cal_names=sorted(cal_names), positives=positives, counts=counts,
                row_order_sha=_text_sha([[r["source"], r["kind"], r["label"]] for r in rows]),
                control_order_sha=_text_sha([[r["source"], r["kind"], r["label"]] for r in control_rows]))


def fixed_heads():
    plan_json = json.loads(PLAN.read_text(encoding="utf8"))
    heads = {}
    for name, h in plan_json["heads"].items():
        if _sha(h["path"]) != h["sha256"]:
            raise ValueError("Fixed head changed: "+name)
        with np.load(h["path"], allow_pickle=False) as f:
            heads[name] = {k: f[k].copy() for k in f.files}
        if float(heads[name]["threshold"]) != h["threshold"]:
            raise ValueError("Threshold changed: "+name)
    return heads, {n: h["sha256"] for n, h in plan_json["heads"].items()}


def validation_baseline():
    """148 E-check rows: validation37 x 4 kinds, baseline style, from the saved v11 probe features."""
    with np.load(V11/"features.npz", allow_pickle=False) as f:
        feats = f["features"].copy()
        meta = list(zip(map(str, f["sources"]), map(str, f["kinds"]), map(str, f["styles"]), map(str, f["cohorts"])))
    keep = [i for i, (s, k, st, c) in enumerate(meta) if c == "validation" and st == "baseline" and k in KINDS]
    rows = [dict(source=meta[i][0], kind=meta[i][1]) for i in keep]
    if len(rows) != EXPECTED["e_rows"]:
        raise ValueError(f"E check rows {len(rows)} != {EXPECTED['e_rows']}")
    return feats[keep], rows


def e_reproduction(data, heads):
    """Refit the unaugmented path; v35 §2 rules. Returns (ok, detail)."""
    from evaluate_normal37_v3 import score
    from train_style_controls_v12 import fit_weighted
    head_e = heads[E]
    refit, audit = fit_weighted(data["x"], data["rows"], data["controls"], data["baseline"]["seed"])
    feats, rows = validation_baseline()
    old_t, new_t = float(head_e["threshold"]), float(refit["threshold"])
    detail, bad_score, bad_flag, boundary = [], 0, 0, 0
    for f, r in zip(feats, rows):
        old, new = score(f, head_e), score(f, refit)
        near = abs(old-old_t) <= REPRO_TOL or abs(new-new_t) <= REPRO_TOL
        mismatch = (old > old_t) != (new > new_t)
        bad_score += abs(old-new) > REPRO_TOL
        bad_flag += mismatch and not near
        boundary += mismatch and near
        detail.append(dict(r, old_score=old, old_threshold=old_t, new_score=new, new_threshold=new_t,
                           abs_diff=abs(old-new), flag_mismatch=mismatch, boundary=near))
    ok = bad_score == 0 and abs(old_t-new_t) <= REPRO_TOL and bad_flag == 0
    return ok, dict(ok=ok, rows=len(detail), score_failures=bad_score, threshold_diff=abs(old_t-new_t),
                    nonboundary_flag_mismatches=bad_flag, boundary_exceptions=boundary, weight_audit=audit,
                    tolerance=REPRO_TOL, results=detail)


def recipe(data):
    t = data["training"]
    return dict(encoder=t["encoder_checkpoint_sha256"], segmentation=t["segmentation_checkpoint_sha256"],
                seed=data["baseline"]["seed"], T=fv.describe(fv.T_VIEWS), rules=fv.RULES_VERSION,
                interpolation=INTERPOLATION, fit_sources_sha=_text_sha(data["fit_names"]),
                cal_sources_sha=_text_sha(data["cal_names"]), positive_sources_sha=_text_sha(data["positives"]),
                row_order_sha=data["row_order_sha"], control_order_sha=data["control_order_sha"],
                feature_sha={k: LOCKED_SHA[k] for k in ("expanded_fit", "expanded_calibration", "additional_features")},
                v6_report_sha=LOCKED_SHA["v6_report"], comparison_report_sha=_sha(data["comparison_report"]),
                code_sha={n: _sha(ROOT/"work"/n) for n in CODE})


def plan():
    """CPU only: locks, counts, views, E reproduction. Safe to run any time."""
    print(fv.self_check())
    data = inputs()
    heads, head_sha = fixed_heads()
    print("counts:", data["counts"], "| row-order sha:", data["row_order_sha"][:12])
    print("fixed heads OK:", {k: v[:8] for k, v in head_sha.items()})
    ok, detail = e_reproduction(data, heads)
    print(f"E reproduction: {'OK' if ok else 'FAILED - do not train'} | score failures {detail['score_failures']}, "
          f"threshold diff {detail['threshold_diff']:.4f}, non-boundary flag mismatches {detail['nonboundary_flag_mismatches']}, "
          f"boundary exceptions {detail['boundary_exceptions']}")
    print("weight audit:", detail["weight_audit"])
    print("recipe id:", hashlib.sha256(json.dumps(recipe(data), sort_keys=True).encode()).hexdigest()[:20])
    return ok, detail


def _source_views(name, case, kinds, data, lookup, encoder, predictor):
    """Encode T non-baseline views for one training source. Returns (features, rows, exclusions)."""
    import compare_segmented_translocation_v3 as comparison
    from probe_length_band_v5 import variants
    operations, _ = comparison.prepare_case(case, predictor)
    generated, meta = {}, {}
    for arm in comparison.ARMS:
        generated[arm], meta[arm] = comparison.synth.make_triplet(case, data["baseline"]["seed"], prepare_fn=operations[arm])
    if generated["learned"] is None:
        raise ValueError(f"Training preparation changed: {name}")
    prepared = variants(generated["learned"], meta["learned"])
    side = max(meta[a]["canvas_side"] for a in comparison.ARMS if generated[a] is not None)
    values, rows, skipped = [], [], []
    for kind in kinds:
        pieces = prepared[kind]
        base_imgs, reason = fv.images(pieces, side)
        if base_imgs is None:
            raise ValueError(f"Baseline view invalid ({reason}): {name}/{kind}")
        base_value = encoder(base_imgs)
        if not np.allclose(base_value, data["x"][lookup[(name, kind)]], atol=BASELINE_ATOL, rtol=BASELINE_RTOL):
            raise ValueError(f"Training baseline changed: {name}/{kind}")
        seen = {fv.geometry(fv.BASELINE, side)}
        for v in fv.T_VIEWS[1:]:
            geo = fv.geometry(v, side)
            if geo in seen:
                skipped.append(dict(source=name, kind=kind, view=v["id"], reason="duplicate_view"))
                continue
            imgs, reason = fv.images(pieces, *geo)
            if imgs is None:
                skipped.append(dict(source=name, kind=kind, view=v["id"], reason=reason))
                continue
            seen.add(geo)
            values.append(encoder(imgs))
            rows.append(dict(source=name, kind=kind, view=v["id"], canvas_side=geo[0], base_side=side,
                             label=data["rows"][lookup[(name, kind)]]["label"]))
    return np.asarray(values, dtype=np.float32).reshape(-1, data["x"].shape[1]), rows, skipped


def run(limit_training_sources=None):
    """Full fit with None; a source limit is a software pilot, not an experiment."""
    if limit_training_sources is not None and (type(limit_training_sources) is not int or limit_training_sources < 1):
        raise ValueError("Use a positive source limit or None")
    import compare_segmented_translocation_v3 as comparison
    import review_reference_masks_v8 as review
    from evaluate_normal37_v3 import score
    from train_style_controls_v12 import fit_weighted
    data = inputs()
    heads, head_sha = fixed_heads()
    ok, e_check = e_reproduction(data, heads)
    if not ok:
        raise ValueError("E reproduction failed; G is not fitted (v35 §2). Run plan() for details.")
    rec = recipe(data)
    recipe_id = hashlib.sha256(json.dumps(rec, sort_keys=True).encode()).hexdigest()[:20]
    cache_folder = CACHE/recipe_id
    cache_folder.mkdir(parents=True, exist_ok=True)
    lookup = {(r["source"], r["kind"]): i for i, r in enumerate(data["rows"])}
    selected = data["fit_names"] if limit_training_sources is None else data["fit_names"][:limit_training_sources]
    cases = {c["path"].name: c for c in comparison.synth.original.load_normal_cases("train")}
    _, _, segmentation = review.context(review.DEFAULT_AUDIT)
    predictor = encoder = None
    augmented, aug_rows, exclusions = [], [], []
    for name in tqdm(selected, desc="TRAIN framing views (resume cached sources)"):
        case = cases[name]
        digest = review.sha256(case["path"])
        if data["baseline"]["source_hashes"].get(digest) != {"source": name, "split": "train"}:
            raise ValueError("Training image changed: "+name)
        kinds = [r["kind"] for r in data["rows"] if r["source"] == name]
        view_ids = [v["id"] for v in fv.T_VIEWS]
        identity = dict(source=name, source_sha256=digest, recipe=recipe_id, kinds=kinds, views=view_ids)
        cache_file = cache_folder/(hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()+".npz")
        if cache_file.exists():
            with np.load(cache_file, allow_pickle=False) as f:
                values, metadata = f["features"].copy(), json.loads(str(f["metadata"]))
            if any(metadata.get(k) != v for k, v in identity.items()):
                raise ValueError("Cache identity changed: "+name)
        else:
            if predictor is None:
                predictor, encoder = review.Predictor(segmentation), review.ImageFeatures()
            values, rows, skipped = _source_views(name, case, kinds, data, lookup, encoder, predictor)
            metadata = dict(identity, rows=rows, exclusions=skipped)
            temp = cache_file.with_suffix(".tmp")
            with temp.open("wb") as stream:
                np.savez_compressed(stream, features=values, metadata=json.dumps(metadata))
            temp.replace(cache_file)
        if len(values) != len(metadata["rows"]):
            raise ValueError("Feature cache row mismatch: "+name)
        for r in metadata["rows"]:
            if r["label"] != data["rows"][lookup[(name, r["kind"])]]["label"]:
                raise ValueError("Cached training labels changed: "+name)
        augmented.append(values)
        aug_rows += metadata["rows"]
        exclusions += metadata["exclusions"]
    all_x = np.vstack([data["x"]]+augmented)
    all_rows = [dict(r, view="baseline") for r in data["rows"]]+aug_rows
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        head, weight_audit = fit_weighted(all_x, all_rows, data["controls"], data["baseline"]["seed"])
    if weight_audit["base_groups"] != EXPECTED["groups"] or abs(weight_audit["total_balanced_weight"]-EXPECTED["groups"]) > 1e-6:
        raise ValueError(f"Weight audit failed: {weight_audit}")
    view_counts = {}
    for r in aug_rows:
        view_counts[r["view"]] = view_counts.get(r["view"], 0)+1
    excl_counts = {}
    for r in exclusions:
        excl_counts[f"{r['view']}:{r['reason']}"] = excl_counts.get(f"{r['view']}:{r['reason']}", 0)+1
    feats, vrows = validation_baseline()
    quick = {}
    for name, h in ((E, heads[E]), (G, head)):
        t = float(h["threshold"])
        quick[name] = {k: f"{sum(score(f, h) > t for f, r in zip(feats, vrows) if r['kind'] == k)}/37" for k in KINDS}
    import sklearn, scipy, PIL, torch, torchvision
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder = OUT/stamp
    folder.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(folder/f"{G}_head.npz", **head)
    report = dict(schema="framing_training_v35", author="Claude", recorded_on=stamp,
                  status="software_pilot_do_not_interpret" if limit_training_sources else "fitted_awaiting_evaluation",
                  spec="outputs/G_framing_training_plan_v35.md (draft under Codex re-review)",
                  limit_training_sources=limit_training_sources, augmented_sources=len(selected),
                  recipe=rec, recipe_id=recipe_id, cache_folder=str(cache_folder), counts=data["counts"],
                  fixed_head_sha256=head_sha, g_head_sha256=_sha(folder/f"{G}_head.npz"),
                  g1_threshold=float(head["threshold"]), threshold_policy="cal236 baseline q95 higher (G1)",
                  base_rows=len(data["rows"]), augmented_rows=len(aug_rows), view_counts=view_counts,
                  exclusion_counts=excl_counts, exclusions=exclusions, weight_audit=weight_audit,
                  e_reproduction={k: v for k, v in e_check.items() if k != "results"}, e_reproduction_rows=e_check["results"],
                  validation_baseline_flags_preview=quick,
                  environment=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                                   sklearn=sklearn.__version__, pillow=PIL.__version__, torch=torch.__version__,
                                   torchvision=torchvision.__version__, cuda=torch.version.cuda),
                  threshold_changed_for_E_F=False, deployed=False,
                  limitations=["Synthetic exchange labels are interventions, not clinical t(9;22) truth",
                               "Validation37 baseline preview is NOT the v35 §6 decision; run evaluate_framing_v35",
                               "Frozen encoder saw TVG training sources; patient independence unknown",
                               "Mask variation and domain shift are not addressed"])
    (folder/"report.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print("augmented sources:", len(selected), "/", len(data["fit_names"]), "| added rows:", len(aug_rows),
          "| exclusions:", excl_counts)
    print("G1 threshold:", round(float(head["threshold"]), 4), "| weight audit:", weight_audit)
    print("validation37 baseline flags (preview only):", quick)
    print("saved:", folder)
    return report, folder
