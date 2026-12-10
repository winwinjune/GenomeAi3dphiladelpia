"""Step-3a style-response analysis (Claude, 2026-11-24). Read-only, saved results only.

Summarises scores the fixed E/F heads already produced in style_training_v12 for:
  - the 3 missed reviewed references under 7 predefined image styles;
  - TVG validation37 originals, sham rejoins and synthetic exchanges under the same styles.
No model loading, no inference, no training, no threshold change. Writes a NEW folder.

Style meaning (probe_image_style_v11.change, applied to the 224px encoder input):
  width_085/115 = horizontal squeeze/stretch; contrast_080/120 = darkness scaling about white;
  resolution_112/56 = down-then-up bilinear blur. None of them changes object size inside the
  canvas, so they do NOT test the canvas-scale confound found in step 2.

Jupyter: import style_response_v30 as s; r, f = s.run(); s.show(f)
"""
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
V12 = "outputs/style_training_v12/20261122_155730_471528/report.json"
V6 = "outputs/invariant_training_v6/20261121_235210_475417/report.json"
COMPARISON = "outputs/real_evidence_v26/comparison.json"
OUT = ROOT / "outputs/style_response_v30"
E = "E_length_negative_shape_positive"
F = "F_style_augmented_fit_same_calibration"
SHORT = {E: "E", F: "F"}


def load(rel, inputs):
    data = (ROOT/rel).read_bytes()
    inputs[rel] = hashlib.sha256(data).hexdigest()
    return json.loads(data)


def run():
    inputs = {}
    v12, v6, comp = load(V12, inputs), load(V6, inputs), load(COMPARISON, inputs)
    for name in (E, F):
        if v12["evaluations"][name]["threshold"] != comp["fixed_heads"][name]["threshold"]:
            raise ValueError("Threshold differs from fixed plan: "+name)
    if v12["baseline_head_sha256"] != comp["fixed_heads"][E]["sha256"]:
        raise ValueError("E head identity mismatch")
    styles = v12["styles"]
    out = dict(schema="style_response_v30", author="Claude", styles=styles,
               thresholds={SHORT[n]: v12["evaluations"][n]["threshold"] for n in (E, F)})

    # A. missed reviewed references
    refs = {}
    for name in (E, F):
        ev = v12["evaluations"][name]
        for r in ev["results"]:
            if r["cohort"] == "reviewed_reference":
                refs.setdefault(r["source"], {}).setdefault(SHORT[name], {})[r["style"]] = r["score"]
    out["missed_references"] = {
        src: {m: dict(scores=v, max_style=max(v, key=v.get), max_score=max(v.values()),
                      margin_to_threshold=max(v.values())-out["thresholds"][m],
                      any_flagged=any(s > out["thresholds"][m] for s in v.values()))
              for m, v in d.items()} for src, d in refs.items()}

    # B. validation cohorts by kind x style
    cohorts = {}
    for name in (E, F):
        ev, thr = v12["evaluations"][name], v12["evaluations"][name]["threshold"]
        rows = [r for r in ev["results"] if r["cohort"] == "validation"]
        base = {(r["source"], r["kind"]): r["score"] for r in rows if r["style"] == "baseline"}
        for kind in sorted({r["kind"] for r in rows}):
            for style in styles:
                sel = [r for r in rows if r["kind"] == kind and r["style"] == style]
                sc = np.array([r["score"] for r in sel])
                dl = np.array([r["score"]-base[(r["source"], kind)] for r in sel])
                cohorts.setdefault(kind, {}).setdefault(style, {})[SHORT[name]] = dict(
                    count=len(sel), flagged=int((sc > thr).sum()), median_score=float(np.median(sc)),
                    median_signed_delta=float(np.median(dl)), median_abs_delta=float(np.median(np.abs(dl))))
    out["validation"] = cohorts

    # C. E vs F agreement per kind at baseline (same source+kind pairs)
    agree = {}
    sc = {SHORT[n]: {(r["source"], r["kind"], r["style"]): r["score"] for r in v12["evaluations"][n]["results"]
                     if r["cohort"] == "validation"} for n in (E, F)}
    for kind in cohorts:
        for style in ("baseline",):
            keys = [k for k in sc["E"] if k[1] == kind and k[2] == style]
            e = np.array([sc["E"][k] > out["thresholds"]["E"] for k in keys])
            f = np.array([sc["F"][k] > out["thresholds"]["F"] for k in keys])
            ev = np.array([sc["E"][k] for k in keys]); fv = np.array([sc["F"][k] for k in keys])
            agree[kind] = dict(count=len(keys), both=int((e & f).sum()), E_only=int((e & ~f).sum()),
                               F_only=int((~e & f).sum()), neither=int((~e & ~f).sum()),
                               score_correlation=float(np.corrcoef(ev, fv)[0, 1]))
    out["E_vs_F_baseline"] = agree

    # D. E automask (v6) -> reviewed mask (v12 / comparison) for the six legacy references
    auto = {r["source"]: r["score"] for r in v6["evaluations"][E]["reference_results"]}
    rev = {r["source"]: (r["models"].get(E) or {}).get("score") for r in comp["rows"]}
    out["E_automask_to_reviewed"] = {s: dict(automask=a, reviewed=rev.get(s)) for s, a in auto.items()}
    out.update(input_files_sha256=inputs, training_started=False, new_inference_started=False,
               limitations=[
                   "Saved scores only; styles do not alter object scale inside the canvas",
                   "Validation37 and missed references3 are reused development data",
                   "Synthetic exchange labels are interventions, not clinical t(9;22) truth",
                   "Descriptive summaries; no model selection or threshold decision"])
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder = OUT/stamp
    folder.mkdir(parents=True, exist_ok=False)
    (folder/"report.json").write_text(json.dumps(out, indent=2), encoding="utf8")

    T = out["thresholds"]
    L = ["# 저장된 스타일 반응 분석 v30 (읽기 전용)", "",
         f"{stamp}. Claude 작성. style_training_v12 저장 점수만 요약. 추론·학습·기준 변경 없음. "
         f"기준 E {T['E']:.4f}, F {T['F']:.4f}.", "",
         "## A. 둘 다 놓친 검토 참고사례 3건의 스타일별 점수", "",
         "| 출처 | 헤드 | " + " | ".join(styles) + " | 최고 | 최고-기준 |",
         "|---|---|" + "---:|"*len(styles) + "---:|---:|"]
    for src, d in out["missed_references"].items():
        for m in ("E", "F"):
            x = d[m]
            L.append(f"| {src} | {m} | " + " | ".join(f"{x['scores'][s]:.2f}" for s in styles)
                     + f" | {x['max_score']:.2f} ({x['max_style']}) | {x['margin_to_threshold']:.2f} |")
    L += ["", "## B. TVG 검증37: 종류×스타일별 기준 초과 수 / 중앙 점수 변화(기준선 대비)", ""]
    for kind, d in cohorts.items():
        L += [f"### {kind}", "", "| 스타일 | E 초과 | E 중앙점수 | E 중앙 변화 | F 초과 | F 중앙점수 | F 중앙 변화 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
        for s in styles:
            e, f = d[s]["E"], d[s]["F"]
            L.append(f"| {s} | {e['flagged']}/{e['count']} | {e['median_score']:.2f} | {e['median_signed_delta']:+.2f} | "
                     f"{f['flagged']}/{f['count']} | {f['median_score']:.2f} | {f['median_signed_delta']:+.2f} |")
        L.append("")
    L += ["## C. 기준선 E/F 판정 일치 (검증37, 종류별)", "",
          "| 종류 | 둘 다 | E만 | F만 | 둘 다 아님 | 점수 상관 |", "|---|---:|---:|---:|---:|---:|"]
    for kind, a in agree.items():
        L.append(f"| {kind} | {a['both']} | {a['E_only']} | {a['F_only']} | {a['neither']} | {a['score_correlation']:.2f} |")
    L += ["", "## D. E 자동 마스크(v6) → 사용자 검토 마스크", "", "| 출처 | 자동 | 검토 |", "|---|---:|---:|"]
    for s, v in out["E_automask_to_reviewed"].items():
        reviewed = "보류" if v["reviewed"] is None else f"{v['reviewed']:.2f}"
        L.append(f"| {s} | {v['automask']:.2f} | {reviewed} |")
    L += ["", "제한: " + " / ".join(out["limitations"])]
    (folder/"report.md").write_text("\n".join(L)+"\n", encoding="utf8")
    print("saved:", folder)
    return out, folder


def show(folder):
    from IPython.display import Markdown, display
    display(Markdown((Path(folder)/"report.md").read_text(encoding="utf8")))


if __name__ == "__main__":
    run()
