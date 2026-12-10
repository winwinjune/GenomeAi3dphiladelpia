"""Step-3b canvas-scale probe (Claude, 2026-11-24). Exploratory; fixed E/F heads; NO training.

Question: does the apparent chromosome size inside the 224px encoder input (set by the per-source
canvas side) move E/F scores enough to explain step-2's pattern (all >=2x-upsampled panels scored
strongly negative regardless of label)?

Method (inputs/heads/thresholds unchanged):
  1. Same user-reviewed masks as the saved scores (latest reviewed record, v27 SHA-checked).
  2. Same upright rotation and canvas paste as the scoring pipeline.
  3. Baseline check: the original canvas side must reproduce the saved comparison.json score
     (Wellcome: the saved 479px sensitivity score) within TOL, otherwise the run stops.
  4. Re-score the same pieces on other canvas sides; never clip (sides smaller than a piece are skipped).
Results go to a NEW folder outputs/canvas_scale_probe_v31/<stamp>. They are a separate exploratory
table and must not replace or be pooled with the primary comparison.

Jupyter (GPU, user-run):
    import sys; sys.path.insert(0, r'C:\\Users\\sdfg0\\Documents\\Codex\\2026-11-04\\rmw\\work')
    import canvas_scale_probe_v31 as p
    p.plan()                    # no model: lists sides per source, checks masks
    report, folder = p.run()    # loads frozen encoder + fixed E/F heads, scores, saves
    p.show(folder)
"""
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np

import input_quality_v29 as iq

ROOT = iq.ROOT
OUT = ROOT / "outputs/canvas_scale_probe_v31"
PLAN = ROOT / "outputs/paper_evidence_v23/fixed_model_plan.json"
E, F = iq.E, iq.F
FACTORS = (0.85, 1.0, 1.25, 1.5, 2.0)   # fixed before any probe score was seen
# Arm B (native resolution): shrink pieces AND canvas by r -> same apparent size, less detail.
# Step 2 showed each canvas is ~tight to its largest piece, so apparent size barely varies across
# sources while native resolution varies 6x (Vinhas 36px vs Wellcome 479px). Arm B targets that.
RES_FACTORS = (1.0, 0.7, 0.5, 0.35, 0.25)
MIN_SIDE = 24
TIGHT_MARGIN = 12                       # mirrors per_image_shared_canvas_plus_12
TOL = 0.02                              # bf16 autocast nondeterminism allowance


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _pieces():
    """Return {source: dict(pieces=[4], base_side, meta)} using step-2 loading rules."""
    from PIL import Image
    comp = json.loads(iq.COMPARISON.read_text(encoding="utf8"))
    rows = {r["source"]: r for r in comp["rows"]}
    v27 = {v["id"]: v["sha256"] for r in comp["rows"] for k in ("models", "sensitivity_models")
           for p in (r.get(k) or {}).values() if p and p.get("mask_versions") for v in p["mask_versions"]}
    out = {}
    for rel in iq.REVIEWS:
        folder = ROOT/rel
        manifest = json.loads((folder/"manifest.json").read_text(encoding="utf8"))
        for task in sorted(manifest["tasks"], key=lambda t: (t["source"], int(t["number"]), t["index"])):
            rec = iq.latest(folder/"records"/task["id"])
            if rec is None or rec["status"] != "reviewed":
                raise ValueError("Not reviewed: "+task["id"])
            mpath = folder/"records"/task["id"]/rec["mask_file"]
            msha = _sha(mpath)
            if task["id"] in v27 and v27[task["id"]] != msha:
                raise ValueError("Mask differs from scored version: "+task["id"])
            if _sha(task["path"]) != task["source_sha256"]:
                raise ValueError("Source image changed: "+task["source"])
            with Image.open(task["path"]) as im:
                gray = np.asarray(im.crop(task["bounds"]).convert("L"), dtype=np.float32)
            mask = np.asarray(Image.open(mpath)) > 0
            if mask.shape != gray.shape:
                raise ValueError("Mask coordinates changed: "+task["id"])
            src = task["source"]
            entry = out.setdefault(src, dict(pieces=[], raw=[], base_side=manifest["canvas_sides"][src],
                                             row=rows[src], review_folder=rel, mask_versions=[]))
            entry["raw"].append((gray, mask))
            entry["pieces"].append(iq.upright_mask(gray, mask))
            entry["mask_versions"].append(dict(id=task["id"], mask_file=rec["mask_file"], sha256=msha))
    for src, e in out.items():
        if len(e["pieces"]) != 4:
            raise ValueError("Four pieces required: "+src)
    return out


def _reference(e):
    """Saved score to reproduce, and the side it was computed on."""
    r = e["row"]
    if r.get("primary_frame_status"):  # Wellcome: primary held, use saved sensitivity frame
        s = r["sensitivity_models"]
        return s[E]["canvas_side"], {E: s[E]["score"], F: s[F]["score"]}, "sensitivity_frame"
    return e["base_side"], {E: r["models"][E]["score"], F: r["models"][F]["score"]}, "primary_frame"


def _sides(e):
    ref_side, _, _ = _reference(e)
    need = max(max(p["gray"].shape) for p in e["pieces"])
    cand = {round(ref_side*f) for f in FACTORS} | {need + TIGHT_MARGIN}
    return need, sorted(s for s in cand if s >= need)


def _shrink(piece, r):
    """Arm B: bilinear gray / nearest mask resample of an upright piece by factor r."""
    from PIL import Image
    if r == 1.0:
        return piece
    h, w = piece["gray"].shape
    size = (max(1, round(w*r)), max(1, round(h*r)))
    gray = np.asarray(Image.fromarray(piece["gray"].astype(np.float32))  # float32 -> mode "F"
                      .resize(size, Image.Resampling.BILINEAR), dtype=np.float32)
    mask = np.asarray(Image.fromarray(piece["mask"].astype(np.uint8)*255)
                      .resize(size, Image.Resampling.NEAREST)) > 127
    return {"gray": gray, "mask": mask, "background": 255.}


def _res_arms(e):
    ref_side, _, _ = _reference(e)
    arms = []
    for r in RES_FACTORS:
        side = round(ref_side*r)
        if side < MIN_SIDE:
            continue
        pieces = [_shrink(p, r) for p in e["pieces"]]
        if max(max(p["gray"].shape) for p in pieces) > side:
            continue  # never clip
        arms.append((r, side, pieces))
    return arms


def plan():
    data = _pieces()
    print(f"{'source':30s} ref_side  max_piece  armA sides | armB (r:side)")
    for src, e in data.items():
        ref_side, ref, kind = _reference(e)
        need, sides = _sides(e)
        res = [f"{r}:{s}" for r, s, _ in _res_arms(e)]
        print(f"{src:30s} {ref_side:8d} {need:10d}  {sides} | {res}  ({kind})")
    return data


def run():
    import compare_segmented_translocation_v3 as pipe   # real pipeline functions
    from evaluate_normal37_v3 import score
    from train_synthetic_pair_v2 import ImageFeatures
    plan_json = json.loads(PLAN.read_text(encoding="utf8"))
    heads = {}
    for name, h in plan_json["heads"].items():
        if _sha(h["path"]) != h["sha256"]:
            raise ValueError("Fixed head changed: "+name)
        with np.load(h["path"], allow_pickle=False) as f:
            heads[name] = {k: f[k].copy() for k in f.files}
        if float(heads[name]["threshold"]) != h["threshold"]:
            raise ValueError("Threshold changed: "+name)
    data = _pieces()
    # The copied rotation must equal the pipeline's, otherwise stop.
    for src, e in data.items():
        for (gray, mask), piece in zip(e["raw"], e["pieces"]):
            real = pipe.upright_mask(gray, mask)
            if real["gray"].shape != piece["gray"].shape or not np.array_equal(real["mask"], piece["mask"]):
                raise ValueError("Rotation copy diverged from pipeline: "+src)
    encoder = ImageFeatures()
    results, checks = [], []
    for src, e in data.items():
        ref_side, ref, kind = _reference(e)
        need, sides = _sides(e)
        base = {}
        for side in sides:
            feature = encoder(pipe.synth.images(e["pieces"], side))
            for name, head in heads.items():
                value = score(feature, head)
                thr = float(head["threshold"])
                if side == ref_side:
                    base[name] = value
                results.append(dict(arm="A_canvas_size", source=src, model=name, canvas_side=side,
                                    reference_side=ref_side, side_ratio=side/ref_side,
                                    object_scale_vs_reference=ref_side/side,
                                    score=value, threshold=thr, exceeds_threshold=value > thr,
                                    is_reference_side=side == ref_side))
        for r, side, pieces in _res_arms(e):
            if r == 1.0:
                continue  # identical to arm A reference side
            feature = encoder(pipe.synth.images(pieces, side))
            for name, head in heads.items():
                value = score(feature, head)
                thr = float(head["threshold"])
                results.append(dict(arm="B_native_resolution", source=src, model=name, canvas_side=side,
                                    reference_side=ref_side, resolution_factor=r,
                                    score=value, threshold=thr, exceeds_threshold=value > thr,
                                    is_reference_side=False))
        for name in heads:
            diff = abs(base[name]-ref[name])
            checks.append(dict(source=src, model=name, saved=ref[name], reproduced=base[name],
                               abs_diff=diff, frame=kind, ok=diff <= TOL))
    bad = [c for c in checks if not c["ok"]]
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder = OUT/stamp
    folder.mkdir(parents=True, exist_ok=False)
    report = dict(schema="canvas_scale_probe_v31", author="Claude", recorded_on=stamp,
                  status="baseline_mismatch_do_not_interpret" if bad else "complete_exploratory",
                  factors=FACTORS, resolution_factors=RES_FACTORS, min_side=MIN_SIDE,
                  tight_margin=TIGHT_MARGIN, tolerance=TOL,
                  head_sha256={n: plan_json["heads"][n]["sha256"] for n in heads},
                  baseline_checks=checks, results=results,
                  mask_versions={s: e["mask_versions"] for s, e in data.items()},
                  group_ids={s: e["row"]["group_id"] for s, e in data.items()},
                  panel_labels={s: e["row"]["expected_panel_label"] for s, e in data.items()},
                  code_sha256={p: _sha(ROOT/"work"/p) for p in (
                      "canvas_scale_probe_v31.py", "input_quality_v29.py", "compare_segmented_translocation_v3.py",
                      "synthetic_pair_v2.py", "evaluate_normal37_v3.py", "train_synthetic_pair_v2.py")},
                  training_started=False, threshold_changed=False,
                  limitations=[
                      "Exploratory input-framing change; not comparable to or pooled with the primary comparison",
                      "13 panels, not 13 patients; timepoints share groups",
                      "Canvas change alters effective resolution and object size together",
                      "No TVG normal controls under the same change in this probe",
                      "No threshold tuning, retraining, or model selection from these scores"])
    (folder/"report.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    _markdown(report, folder)
    print("baseline 재현:", "실패 — 해석 금지" if bad else f"{len(checks)}/{len(checks)} 일치 (허용 {TOL})")
    print("저장:", folder)
    return report, folder


def _markdown(report, folder):
    L = ["# canvas 배율 탐색 v31 (탐색 전용, 기본 비교표와 분리)", "",
         f"{report['recorded_on']}. Claude 작성. 고정 E/F·기준, 학습 없음. 상태: {report['status']}.", "",
         "## baseline 재현", "", "| 출처 | 헤드 | 저장 | 재현 | 차이 | 화면 |", "|---|---|---:|---:|---:|---|"]
    for c in report["baseline_checks"]:
        L.append(f"| {c['source']} | {c['model'][0]} | {c['saved']:.3f} | {c['reproduced']:.3f} | {c['abs_diff']:.4f} | {c['frame']} |")
    mark = lambda r: f"{r['score']:.2f}{' ▲' if r['exceeds_threshold'] else ''}"
    L += ["", "## B. 원본 해상도 축소 (같은 화면 내 크기, 디테일만 감소; r=1이 저장 점수)", "",
          "| 출처 | 라벨 | " + " | ".join(f"r={r}" for r in RES_FACTORS) + " |",
          "|---|---:|" + "---:|"*len(RES_FACTORS)]
    for src in dict.fromkeys(r["source"] for r in report["results"]):
        cells = []
        for r in RES_FACTORS:
            if r == 1.0:
                pick = [x for x in report["results"] if x["source"] == src and x["arm"] == "A_canvas_size" and x["is_reference_side"]]
            else:
                pick = [x for x in report["results"] if x["source"] == src and x["arm"] == "B_native_resolution" and x["resolution_factor"] == r]
            e = next((x for x in pick if x["model"] == E), None)
            f = next((x for x in pick if x["model"] == F), None)
            cells.append("-" if e is None else f"{mark(e)} / {mark(f)}")
        L.append(f"| {src} | {report['panel_labels'][src]} | " + " | ".join(cells) + " |")
    L += ["", "셀 = E / F.", "", "## A. canvas 크기별 점수 (물체 배율 = 기준 화면 대비; 1.00이 저장 점수와 같은 화면)", ""]
    for src in dict.fromkeys(r["source"] for r in report["results"]):
        rs = [r for r in report["results"] if r["source"] == src and r["arm"] == "A_canvas_size"]
        sides = sorted({r["canvas_side"] for r in rs})
        L += [f"### {src} (라벨 {report['panel_labels'][src]})", "",
              "| canvas | 물체 배율 | E | F |", "|---:|---:|---:|---:|"]
        for s in sides:
            e = next(r for r in rs if r["canvas_side"] == s and r["model"] == E)
            f = next(r for r in rs if r["canvas_side"] == s and r["model"] == F)
            L.append(f"| {s}{' *' if e['is_reference_side'] else ''} | {e['object_scale_vs_reference']:.2f} | {mark(e)} | {mark(f)} |")
        L.append("")
    L += ["▲ = 고정 기준 초과, * = 저장 점수 화면.", "", "제한: " + " / ".join(report["limitations"])]
    (folder/"report.md").write_text("\n".join(L)+"\n", encoding="utf8")


def show(folder):
    from IPython.display import Markdown, display
    display(Markdown((Path(folder)/"report.md").read_text(encoding="utf8")))
