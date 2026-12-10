"""Step-3c framing sensitivity on TVG validation37 (Claude, 2026-11-24). Fixed E/F; NO training.

Question: step 3b showed real-panel scores swing several units when only the canvas margin or
size changes. How much do the SAME framing changes move TVG validation37 normal originals,
sham rejoins and synthetic exchanges? This is the baseline needed to interpret 3b.

Inputs are rebuilt exactly as probe_image_style_v11.run() did (same segmentation predictor,
seed, make_triplet, variants, canvas rule). Baseline framing must reproduce the saved
style_training_v12 'baseline' E/F scores within TOL per (source, kind); mismatches are listed and
the run is marked do-not-interpret. Framings were fixed before running:
    side-2, side+2, round(side*1.25), round(side*1.5)   (side-2 skipped if it would clip)
Writes a NEW folder outputs/validation_framing_probe_v32/<stamp>. Exploratory only.

Jupyter (GPU, user-run):
    import sys; sys.path.insert(0, r'C:\\Users\\sdfg0\\Documents\\Codex\\2026-11-04\\rmw\\work')
    import validation_framing_probe_v32 as v
    v.plan()                    # no model weights loaded; checks cases and saved baselines
    report, folder = v.run()    # segmentation predictor + frozen encoder + fixed E/F heads
    v.show(folder)
"""
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/validation_framing_probe_v32"
PLAN = ROOT / "outputs/paper_evidence_v23/fixed_model_plan.json"
V12 = ROOT / "outputs/style_training_v12/20261122_155730_471528/report.json"
E = "E_length_negative_shape_positive"
F = "F_style_augmented_fit_same_calibration"
KINDS = ("original", "sham_rejoin", "cross_exchange", "shape_preserved_exchange")
FRAMINGS = ("baseline", "minus2", "plus2", "x1.25", "x1.5")
TOL = 0.02


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _side_for(framing, side):
    return {"baseline": side, "minus2": side-2, "plus2": side+2,
            "x1.25": round(side*1.25), "x1.5": round(side*1.5)}[framing]


def _saved_baselines():
    v12 = json.loads(V12.read_text(encoding="utf8"))
    saved = {}
    for name in (E, F):
        for r in v12["evaluations"][name]["results"]:
            if r["cohort"] == "validation" and r["style"] == "baseline":
                saved[(r["source"], r["kind"], name)] = r["score"]
    return saved


def plan():
    """No model weights. Confirms the case list, fixed heads and the saved baselines line up."""
    import probe_image_style_v11 as style
    saved = _saved_baselines()
    cases = style.comparison.synth.original.load_normal_cases("validation")
    names = [c["path"].name for c in cases]
    have = {s for s, _, _ in saved}
    plan_json = json.loads(PLAN.read_text(encoding="utf8"))
    for name, h in plan_json["heads"].items():
        if _sha(h["path"]) != h["sha256"]:
            raise ValueError("Fixed head changed: "+name)
    print(f"validation cases: {len(cases)}, with saved v12 baseline: {sum(n in have for n in names)}")
    print("framings:", FRAMINGS, "| kinds:", KINDS, "| tolerance:", TOL)
    print("fixed heads OK:", list(plan_json["heads"]))
    return cases


def run():
    import probe_image_style_v11 as style
    from probe_length_band_v5 import variants
    comparison, review = style.comparison, style.review
    plan_json = json.loads(PLAN.read_text(encoding="utf8"))
    heads = {}
    for name, h in plan_json["heads"].items():
        if _sha(h["path"]) != h["sha256"]:
            raise ValueError("Fixed head changed: "+name)
        with np.load(h["path"], allow_pickle=False) as f:
            heads[name] = {k: f[k].copy() for k in f.files}
        if float(heads[name]["threshold"]) != h["threshold"]:
            raise ValueError("Threshold changed: "+name)
    saved = _saved_baselines()
    audit, training_folder, segmentation = review.context(review.DEFAULT_AUDIT)
    training = json.loads((training_folder/"report.json").read_text())
    expansion = json.loads((Path(training["input_expansion"])/"report.json").read_text())
    baseline_cmp = json.loads((Path(expansion["input_comparison"])/"report.json").read_text())
    predictor, encoder = review.Predictor(segmentation), review.ImageFeatures()
    cases = comparison.synth.original.load_normal_cases("validation")
    rows, exclusions, checks = [], [], []
    for case in cases:
        name = case["path"].name
        if baseline_cmp["source_hashes"].get(review.sha256(case["path"])) != {"source": name, "split": "validation"}:
            raise ValueError("Validation source changed: "+name)
        operations, records = comparison.prepare_case(case, predictor)
        generated, metadata = {}, {}
        for arm in comparison.ARMS:
            generated[arm], metadata[arm] = comparison.synth.make_triplet(
                case, baseline_cmp["seed"], prepare_fn=operations[arm])
        if generated["learned"] is None:
            exclusions.append(dict(source=name, reason="learned_preparation_failed"))
            continue
        transformed = variants(generated["learned"], metadata["learned"])
        side = max(metadata[a]["canvas_side"] for a in comparison.ARMS if generated[a] is not None)
        review_flag = any(r["review_flags"] for r in records["learned"])
        for kind in KINDS:
            pieces = transformed[kind]
            need = max(max(p["gray"].shape) for p in pieces)
            base = {}
            for framing in FRAMINGS:
                s = _side_for(framing, side)
                if s < need:
                    exclusions.append(dict(source=name, kind=kind, framing=framing, reason="would_clip"))
                    continue
                feature = encoder(review.synth.images(pieces, s))
                for hname, head in heads.items():
                    value = review.score(feature, head)
                    thr = float(head["threshold"])
                    if framing == "baseline":
                        base[hname] = value
                    rows.append(dict(source=name, kind=kind, framing=framing, canvas_side=s, base_side=side,
                                     model=hname, score=value, threshold=thr, flagged=value > thr,
                                     mask_review_needed=review_flag))
            for hname in heads:
                ref = saved.get((name, kind, hname))
                diff = None if ref is None else abs(base[hname]-ref)
                checks.append(dict(source=name, kind=kind, model=hname, saved=ref, reproduced=base[hname],
                                   abs_diff=diff, ok=diff is not None and diff <= TOL))
    # paired summaries vs baseline framing
    index = {(r["source"], r["kind"], r["framing"], r["model"]): r for r in rows}
    summary = {}
    for kind in KINDS:
        for framing in FRAMINGS:
            for hname in heads:
                sel = [r for r in rows if r["kind"] == kind and r["framing"] == framing and r["model"] == hname]
                pairs = [(r, index.get((r["source"], kind, "baseline", hname))) for r in sel]
                pairs = [(r, b) for r, b in pairs if b is not None]
                d = np.array([r["score"]-b["score"] for r, b in pairs]) if pairs else np.array([np.nan])
                summary.setdefault(kind, {}).setdefault(framing, {})[hname[0]] = dict(
                    count=len(sel), flagged=sum(r["flagged"] for r in sel),
                    flips=sum(r["flagged"] != b["flagged"] for r, b in pairs),
                    median_abs_delta=float(np.nanmedian(np.abs(d))), p90_abs_delta=float(np.nanpercentile(np.abs(d), 90)),
                    median_signed_delta=float(np.nanmedian(d)))
    bad = [c for c in checks if not c["ok"]]
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder = OUT/stamp
    folder.mkdir(parents=True, exist_ok=False)
    report = dict(schema="validation_framing_probe_v32", author="Claude", recorded_on=stamp,
                  status="baseline_mismatch_do_not_interpret" if bad else "complete_exploratory",
                  framings=FRAMINGS, kinds=KINDS, tolerance=TOL, baseline_mismatches=len(bad),
                  head_sha256={n: plan_json["heads"][n]["sha256"] for n in heads},
                  segmentation_sha256=training["segmentation_checkpoint_sha256"],
                  encoder_sha256=training["encoder_checkpoint_sha256"], seed=baseline_cmp["seed"],
                  summary=summary, baseline_checks=checks, results=rows, exclusions=exclusions,
                  code_sha256={p: _sha(ROOT/"work"/p) for p in (
                      "validation_framing_probe_v32.py", "probe_image_style_v11.py",
                      "compare_segmented_translocation_v3.py", "synthetic_pair_v2.py", "probe_length_band_v5.py")},
                  training_started=False, threshold_changed=False,
                  limitations=["Reused development data (validation37); not independent evidence",
                               "Synthetic exchange labels are interventions, not clinical t(9;22) truth",
                               "Ground-truth boxes with learned masks; mask-review flags retained",
                               "Framing set fixed in advance; no best-framing selection or threshold change"])
    (folder/"report.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    _markdown(report, folder)
    print("baseline 재현:", f"불일치 {len(bad)}건 — 해석 금지" if bad else f"{len(checks)}/{len(checks)} 일치 (허용 {TOL})")
    print("저장:", folder)
    return report, folder


def _markdown(report, folder):
    L = ["# TVG 검증37 화면 배치 민감도 v32 (탐색 전용)", "",
         f"{report['recorded_on']}. Claude 작성. 고정 E/F·기준, 학습 없음. 상태: {report['status']} "
         f"(baseline 불일치 {report['baseline_mismatches']}건).", "",
         "| 종류 | 배치 | E 초과 | E 뒤집힘 | E |Δ| 중앙/90% | F 초과 | F 뒤집힘 | F |Δ| 중앙/90% |",
         "|---|---|---:|---:|---:|---:|---:|---:|"]
    for kind, d in report["summary"].items():
        for framing, m in d.items():
            e, f = m["E"], m["F"]
            L.append(f"| {kind} | {framing} | {e['flagged']}/{e['count']} | {e['flips']} | "
                     f"{e['median_abs_delta']:.2f}/{e['p90_abs_delta']:.2f} | {f['flagged']}/{f['count']} | {f['flips']} | "
                     f"{f['median_abs_delta']:.2f}/{f['p90_abs_delta']:.2f} |")
    L += ["", "뒤집힘 = 같은 사례에서 baseline 배치 대비 기준 초과 여부가 바뀐 수. |Δ| = baseline 대비 점수 변화 절댓값.",
          "", f"제외(잘림 등): {len(report['exclusions'])}건.", "", "제한: " + " / ".join(report["limitations"])]
    (folder/"report.md").write_text("\n".join(L)+"\n", encoding="utf8")


def show(folder):
    from IPython.display import Markdown, display
    display(Markdown((Path(folder)/"report.md").read_text(encoding="utf8")))
