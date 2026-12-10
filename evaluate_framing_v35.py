"""Evaluate G (v35) vs fixed E/F on TVG validation37 framing set V (Claude, 2026-11-24).

Spec: outputs/G_framing_training_plan_v35.md §4-§6. Inference only (no fitting). E/F heads/thresholds untouched.
Averaged-scorer thresholds (E-avg/F-avg/G2) are computed from the 236 calibration controls, each row's A-mean.
Real 13 panels are NOT evaluated here (separate locked-input script; report-only).

Jupyter (GPU, user-run):
    import sys; sys.path.insert(0, r'C:\\Users\\sdfg0\\Documents\\Codex\\2026-11-04\\rmw\\work')
    import evaluate_framing_v35 as ev
    report, folder = ev.run(r'C:\\...\\outputs\\framing_training_v35\\<stamp>')
    ev.show(folder)
"""
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from tqdm import tqdm

import framing_views_v35 as fv
import train_framing_controls_v35 as tr

ROOT = tr.ROOT
OUT = ROOT/"outputs/framing_evaluation_v35"
V12 = ROOT/"outputs/style_training_v12/20261122_155730_471528/report.json"
E, F, G = tr.E, "F_style_augmented_fit_same_calibration", tr.G
SINGLE = ("E", "F", "G1")
AVERAGE = ("E-avg", "F-avg", "G2")
HEAD_OF = {"E": E, "F": F, "G1": G, "E-avg": E, "F-avg": F, "G2": G}
KINDS = tr.KINDS
CAL_STOP = 12
SAVED_TOL = .02
NON_BASE = [v["id"] for v in fv.V_VIEWS[1:]]


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


class Scorer:
    """Encodes each distinct (side,dx,dy) of one piece set once; scores all heads."""
    def __init__(self, pieces, encoder, heads, score):
        self.pieces, self.encoder, self.heads, self.score, self.memo = pieces, encoder, heads, score, {}

    def __call__(self, geo):
        if geo not in self.memo:
            imgs, reason = fv.images(self.pieces, *geo)
            if imgs is None:
                self.memo[geo] = (None, reason)
            else:
                f = self.encoder(imgs)
                self.memo[geo] = ({n: self.score(f, h) for n, h in self.heads.items()}, None)
        return self.memo[geo]

    def feature_check(self, geo):
        imgs, _ = fv.images(self.pieces, *geo)
        return self.encoder(imgs)

    def averaged(self, v, side):
        """A-mean per head for a∘v, or (None, reason) if any of the 5 is invalid or duplicated."""
        geos = [fv.compose(a, v, side) for a in fv.A_VIEWS]
        if len(set(geos)) != len(geos):
            return None, "A_duplicate"
        parts = []
        for geo in geos:
            s, reason = self(geo)
            if s is None:
                return None, "A_incomplete:"+reason
            parts.append(s)
        return {n: float(np.mean([p[n] for p in parts])) for n in self.heads}, None


def _pieces_for(case, seed, predictor, with_variants):
    import compare_segmented_translocation_v3 as comparison
    from probe_length_band_v5 import variants
    operations, _ = comparison.prepare_case(case, predictor)
    generated, meta = {}, {}
    for arm in comparison.ARMS:
        generated[arm], meta[arm] = comparison.synth.make_triplet(case, seed, prepare_fn=operations[arm])
    if generated["learned"] is None:
        return None, None
    side = max(meta[a]["canvas_side"] for a in comparison.ARMS if generated[a] is not None)
    if with_variants:
        return variants(generated["learned"], meta["learned"]), side
    return {r["kind"]: r["pieces"] for r in generated["learned"]}, side


def _saved_v12():
    v12 = json.loads(V12.read_text(encoding="utf8"))
    return {(r["source"], r["kind"], n): r["score"] for n in (E, F) for r in v12["evaluations"][n]["results"]
            if r["cohort"] == "validation" and r["style"] == "baseline"}


def run(training_folder):
    import compare_segmented_translocation_v3 as comparison
    import review_reference_masks_v8 as review
    from evaluate_normal37_v3 import score
    training_folder = Path(training_folder)
    treport = json.loads((training_folder/"report.json").read_text(encoding="utf8"))
    if treport["limit_training_sources"] is not None:
        print("WARNING: pilot G head - software check only, do not interpret")
    gpath = training_folder/f"{G}_head.npz"
    if _sha(gpath) != treport["g_head_sha256"]:
        raise ValueError("G head changed since training")
    heads, head_sha = tr.fixed_heads()
    with np.load(gpath, allow_pickle=False) as f:
        heads[G] = {k: f[k].copy() for k in f.files}
    data = tr.inputs()
    seed = data["baseline"]["seed"]
    _, _, segmentation = review.context(review.DEFAULT_AUDIT)
    predictor, encoder = review.Predictor(segmentation), review.ImageFeatures()
    train_cases = {c["path"].name: c for c in comparison.synth.original.load_normal_cases("train")}

    # ---- calibration: A-mean thresholds for averaged scorers (236 control rows) ----
    cal_lookup = {(r["source"], r["kind"]): i for i, r in enumerate(data["control_rows"])}
    cal_g, cal_excluded = {n: [] for n in heads}, []
    for name in tqdm(data["cal_names"], desc="CAL A-views (inference only)"):
        pieces, side = _pieces_for(train_cases[name], seed, predictor, with_variants=False)
        if pieces is None:
            raise ValueError("Calibration preparation changed: "+name)
        for kind in [k for (s, k) in cal_lookup if s == name]:
            sc = Scorer(pieces[kind], encoder, heads, score)
            base = sc.feature_check(fv.geometry(fv.BASELINE, side))
            if not np.allclose(base, data["controls"][cal_lookup[(name, kind)]], atol=tr.BASELINE_ATOL, rtol=tr.BASELINE_RTOL):
                raise ValueError(f"Calibration baseline changed: {name}/{kind}")
            g, reason = sc.averaged(fv.BASELINE, side)
            if g is None:
                cal_excluded.append(dict(source=name, kind=kind, reason=reason))
                continue
            for n in heads:
                cal_g[n].append(g[n])
    avg_threshold = {m: float(np.quantile(cal_g[HEAD_OF[m]], .95, method="higher")) for m in AVERAGE}
    q_status = "do_not_interpret_calibration_exclusions" if len(cal_excluded) > CAL_STOP else "ok"
    threshold = {"E": float(heads[E]["threshold"]), "F": float(heads[F]["threshold"]),
                 "G1": float(heads[G]["threshold"]), **avg_threshold}

    # ---- validation37 x V ----
    saved = _saved_v12()
    rows, checks, exclusions = [], [], []
    for case in tqdm(comparison.synth.original.load_normal_cases("validation"), desc="VAL V-views"):
        name = case["path"].name
        pieces_by_kind, side = _pieces_for(case, seed, predictor, with_variants=True)
        if pieces_by_kind is None:
            exclusions.append(dict(source=name, reason="learned_preparation_failed"))
            continue
        for kind in KINDS:
            sc = Scorer(pieces_by_kind[kind], encoder, heads, score)
            for v in fv.V_VIEWS:
                s, reason = sc(fv.geometry(v, side))
                g, greason = sc.averaged(v, side)
                rec = dict(source=name, kind=kind, view=v["id"], base_side=side, canvas_side=fv.side_of(v, side),
                           single_valid=s is not None, single_reason=reason, avg_valid=g is not None, avg_reason=greason)
                for m in SINGLE:
                    rec[m] = None if s is None else s[HEAD_OF[m]]
                for m in AVERAGE:
                    rec[m] = None if g is None else g[HEAD_OF[m]]
                rows.append(rec)
                if v["id"] == "baseline" and s is not None:
                    for n, short in ((E, "E"), (F, "F")):
                        ref = saved.get((name, kind, n))
                        diff = None if ref is None else abs(s[n]-ref)
                        checks.append(dict(source=name, kind=kind, model=short, saved=ref, reproduced=s[n],
                                           abs_diff=diff, ok=diff is not None and diff <= SAVED_TOL))
    bad = [c for c in checks if not c["ok"]]
    metrics = summarize(rows, threshold)
    decision = decide(metrics)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder = OUT/stamp
    folder.mkdir(parents=True, exist_ok=False)
    report = dict(schema="framing_evaluation_v35", author="Claude", recorded_on=stamp,
                  status="baseline_mismatch_do_not_interpret" if bad else (
                      "pilot_head_do_not_interpret" if treport["limit_training_sources"] else "complete_development"),
                  spec="outputs/G_framing_training_plan_v35.md", training_folder=str(training_folder),
                  g_head_sha256=treport["g_head_sha256"], fixed_head_sha256=head_sha, thresholds=threshold,
                  threshold_policies={"E": "fixed", "F": "fixed", "G1": "cal236 baseline q95 higher",
                                      **{m: "cal236 per-row A-mean q95 higher" for m in AVERAGE}},
                  calibration_rows_used=len(cal_g[E]), calibration_excluded=cal_excluded, Q_status=q_status,
                  views=dict(A=fv.describe(fv.A_VIEWS), V=fv.describe(fv.V_VIEWS), rules=fv.RULES_VERSION),
                  baseline_mismatches=len(bad), baseline_checks=checks, metrics=metrics, G1_decision=decision,
                  exclusions=exclusions, results=rows,
                  code_sha256={n: _sha(ROOT/"work"/n) for n in ("evaluate_framing_v35.py",)+tr.CODE},
                  threshold_changed_for_E_F=False, deployed=False,
                  limitations=["Validation37 reused development data; V designed after v31/v32",
                               "Synthetic exchange labels are interventions, not clinical t(9;22) truth",
                               "Sources x kinds x views are not independent samples; no significance claims",
                               "Synthetic development separation index is not a clinical discrimination metric",
                               "Real 13 panels not evaluated here"])
    (folder/"report.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    _markdown(report, folder)
    print("baseline reproduction:", f"{len(bad)} mismatches - do not interpret" if bad else f"{len(checks)}/{len(checks)} OK")
    print("G1 decision:", decision["status"], "| Q:", q_status)
    print("saved:", folder)
    return report, folder


def summarize(rows, threshold):
    idx = {(r["source"], r["kind"], r["view"]): r for r in rows}
    sources = sorted({r["source"] for r in rows})
    out = {}
    for group, models, key in (("P", SINGLE, "single_valid"), ("Q", AVERAGE, "avg_valid")):
        g = out.setdefault(group, {})
        for kind in KINDS:
            base = {s: idx.get((s, kind, "baseline")) for s in sources}
            k = g.setdefault(kind, {"coverage": {}, "models": {m: {} for m in models}})
            k["coverage"]["baseline"] = sum(1 for b in base.values() if b and b[key])
            for m in models:
                t = threshold[m]
                k["models"][m]["baseline_flagged"] = sum(1 for b in base.values() if b and b[key] and b[m] > t)
            rates = {m: [] for m in models}
            flagged_by_view = {m: {} for m in models}
            for vid in [v["id"] for v in fv.V_VIEWS]:
                pairs = [(base[s], idx.get((s, kind, vid))) for s in sources]
                pairs = [(b, r) for b, r in pairs if b and r and b[key] and r[key]]
                if vid != "baseline":
                    k["coverage"][vid] = len(pairs)
                for m in models:
                    t = threshold[m]
                    flagged_by_view[m][vid] = sum(r[m] > t for _, r in pairs)
                    if vid == "baseline":
                        continue
                    flips = sum((r[m] > t) != (b[m] > t) for b, r in pairs)
                    d = [abs(r[m]-b[m]) for b, r in pairs]
                    k["models"][m].setdefault("views", {})[vid] = dict(
                        n=len(pairs), flips=flips, rate=None if not pairs else flips/len(pairs),
                        median_abs_delta=float(np.median(d)) if d else None,
                        p90_abs_delta=float(np.percentile(d, 90)) if d else None)
                    rates[m].append(None if not pairs else flips/len(pairs))
            for m in models:
                r = rates[m]
                k["models"][m]["flip_rate"] = None if any(x is None for x in r) else float(np.mean(r))
                vals = list(flagged_by_view[m].values())
                k["models"][m]["flagged_range_over_V"] = [min(vals), max(vals)] if vals else None
        # synthetic development separation index: paired original/cross per view
        sep = {m: {} for m in models}
        for vid in [v["id"] for v in fv.V_VIEWS]:
            for m in models:
                t = threshold[m]
                pairs = [(idx.get((s, "original", vid)), idx.get((s, "cross_exchange", vid))) for s in sources]
                pairs = [(o, c) for o, c in pairs if o and c and o[key] and c[key]]
                n = len(pairs)
                sep[m][vid] = dict(n=n, D=None if n == 0 else (sum(c[m] > t for _, c in pairs)-sum(o[m] > t for o, _ in pairs))/n)
        g["separation"] = {m: dict(per_view=sep[m],
                                   worst=None if any(x["D"] is None for x in sep[m].values()) else min(x["D"] for x in sep[m].values()))
                           for m in models}
    return out


def decide(metrics, n_total=37):
    P = metrics["P"]
    complete = all(P[k]["coverage"]["baseline"] == n_total and all(P[k]["coverage"][v] == n_total for v in NON_BASE)
                   for k in KINDS) and all(P["separation"]["G1"]["per_view"][v]["n"] == n_total
                                           for v in [x["id"] for x in fv.V_VIEWS])
    if not complete:
        return dict(status="incomplete_evaluation_no_pass", complete_coverage=False)
    m = lambda k, model: P[k]["models"][model]
    c1 = {k: m(k, "G1")["flip_rate"] < m(k, "E")["flip_rate"] and m(k, "G1")["flip_rate"] < m(k, "F")["flip_rate"] for k in KINDS}
    c2 = m("original", "G1")["baseline_flagged"] <= 2
    c3 = m("cross_exchange", "G1")["baseline_flagged"] >= 18
    sep = P["separation"]
    c4 = sep["G1"]["worst"] >= min(sep["E"]["worst"], sep["F"]["worst"])
    if all(c1.values()) and c2 and c3:
        status = "pass_development_stability" if c4 else "no_improvement_evidence"
        note = None if c4 else "stability improved but synthetic development separation index weakened"
    else:
        status, note = "no_improvement_evidence", None
    return dict(status=status, complete_coverage=True, c1_flip_rate_lower_each_kind=c1,
                c2_baseline_original_le2=c2, c3_baseline_cross_ge18=c3, c4_separation_not_worse=c4, note=note)


def _markdown(report, folder):
    met, th = report["metrics"], report["thresholds"]
    L = ["# G 배치 증강 평가 v35 (개발 자료, 탐색)", "",
         f"{report['recorded_on']}. Claude 작성. 상태: {report['status']}. G1 판정: **{report['G1_decision']['status']}**. "
         f"평균 모델(Q): {report['Q_status']} (보정 제외 {len(report['calibration_excluded'])}/236).", "",
         "기준: " + ", ".join(f"{m} {th[m]:.4f}" for m in SINGLE+AVERAGE), "",
         "## 주평가 P (E/F/G1): 종류별 flip_rate (V 8개 평균), baseline 초과, V 전체 초과 범위", "",
         "| 종류 | coverage(min) | E rate | F rate | G1 rate | E/F/G1 baseline 초과 |", "|---|---:|---:|---:|---:|---|"]
    fmt = lambda x: "—" if x is None else f"{x:.3f}"
    for k in KINDS:
        d = met["P"][k]
        cov = min(d["coverage"].values())
        L.append(f"| {k} | {cov}/37 | " + " | ".join(fmt(d["models"][m]["flip_rate"]) for m in SINGLE) + " | "
                 + "/".join(str(d["models"][m]["baseline_flagged"]) for m in SINGLE) + " |")
    L += ["", "합성 개발 구분 지표 최악값 (min_v D_v): " + ", ".join(
        f"{m} {fmt(met['P']['separation'][m]['worst'])}" for m in SINGLE), "",
          "## 탐색 Q (E-avg/F-avg/G2) — 판정 없음", "",
          "| 종류 | coverage(min) | E-avg | F-avg | G2 |", "|---|---:|---:|---:|---:|"]
    for k in KINDS:
        d = met["Q"][k]
        L.append(f"| {k} | {min(d['coverage'].values())}/37 | " + " | ".join(fmt(d["models"][m]["flip_rate"]) for m in AVERAGE) + " |")
    L += ["", f"판정 상세: `{json.dumps(report['G1_decision'], ensure_ascii=False)}`", "",
          "제한: " + " / ".join(report["limitations"])]
    (folder/"report.md").write_text("\n".join(L)+"\n", encoding="utf8")


def show(folder):
    from IPython.display import Markdown, display
    display(Markdown((Path(folder)/"report.md").read_text(encoding="utf8")))
