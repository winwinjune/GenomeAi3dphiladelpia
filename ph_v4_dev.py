"""Round-4 (v4) development on ALL used real cases (Claude, 2026-11-28). Development numbers only.

Pool (all already scored by some rule, so none is a fresh test):
  dev52   ph_v3_dev.dev_pool()                     (27 earlier real cases + 25 former holdout)
  fresh1  external_dataset_v3 normals (14) + external_dataset_v4 positives (12)
  fresh2  external_dataset_v5 manifest (27 normals + 6 positives)
Features per case: CNN v3 / CNN v2 (8-view mean), size v2 probability, scale-free size features (ph_v3_dev).

Candidates, fixed before any CV number was seen:
  A  frozen v3 rule (no fitting)                    logit(c3)+logit(s2) > -5.55
  B  logistic [logit c3, logit s2]                  (re-weights the two v3 parts on real data)
  C  logistic [logit c3, logit s2, logit c2]
  D  logistic [logit c3] + 6 size features (standardised)
All logistic: class_weight=balanced, C=1, threshold 0.5. Estimate = repeated stratified 5-fold CV (20 repeats);
the choice among B/C/D is made INSIDE each outer training fold (nested), so the reported v4 number includes the
selection step. The final v4 = the selected candidate refitted on all 111 cases.

    PH_PROFILE=v3 python ph_v4_dev.py
"""
import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

assert os.environ.get("PH_PROFILE") == "v3", "set PH_PROFILE=v3"
import ph_eval_v1 as E
import ph_holdout_masks as HM
import ph_v3_dev as D

ROOT = E.ROOT
V3 = ROOT/"outputs/ph_model_v3/20261127_213000"
OUT = ROOT/"outputs/ph_model_v4"
THR_V3 = -5.55


def fresh_rows():
    rows = []
    for man, base, img, label in (
            ("external_dataset_v3/fresh_normal_manifest.json", "external_dataset_v3", "external_dataset_v2", 0),
            ("external_dataset_v4/fresh_positive_manifest.json", "external_dataset_v4", "external_dataset_v4", 1)):
        for it in json.loads((ROOT/"outputs"/man).read_text(encoding="utf8"))["include"]:
            p = HM.pieces(Image.open(ROOT/"outputs"/img/it["file"]).convert("RGB"), it["boxes"])
            rows.append(dict(set="fresh1", id=it["id"], label=label, pieces=p))
    for it in json.loads((ROOT/"outputs/external_dataset_v5/fresh2_manifest.json").read_text(encoding="utf8"))["include"]:
        p = HM.pieces(Image.open(ROOT/"outputs"/it["file"]).convert("RGB"), it["boxes"])
        rows.append(dict(set="fresh2", id=Path(it["file"]).stem, label=int(it["label"] == "t922_positive"), pieces=p))
    return rows


def features(cache):
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf8"))
    rows = [r for r in D.dev_pool()+fresh_rows() if r["pieces"] is not None]
    for r in rows:
        r.setdefault("set", "dev52")
    c3 = D.cnn_scores(V3, rows)
    c2 = D.cnn_scores(D.V2, rows)
    s2m = E.fit_size_model()
    out = []
    for r, a, b in zip(rows, c3, c2):
        out.append(dict(set=r["set"], id=r["id"], label=int(r["label"]), c3=a, c2=b,
                        s2=float(s2m.predict_proba([E.size_features(r["pieces"])])[0, 1]),
                        size6=[float(v) for v in D.size_features_v3(r["pieces"])]))
    cache.write_text(json.dumps(out, indent=1), encoding="utf8")
    return out


def lg(p):
    return D.logit(np.asarray(p, float))


def design(cases, name):
    c3, c2, s2 = (lg([c[k] for c in cases]) for k in ("c3", "c2", "s2"))
    if name == "B":
        return np.c_[c3, s2]
    if name == "C":
        return np.c_[c3, s2, c2]
    if name == "D":
        return np.c_[c3, np.array([c["size6"] for c in cases])]
    raise KeyError(name)


def model():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", C=1.0, max_iter=2000))


def cv_pred(X, y, folds):
    p = np.zeros(len(y))
    for tr, te in folds:
        p[te] = model().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return p


def summary(y, call, score):
    y, call = np.asarray(y), np.asarray(call, bool)
    return dict(n=int(len(y)), correct=int((call == y).sum()), accuracy=float((call == y).mean()),
                sensitivity=float(call[y == 1].mean()), specificity=float((~call[y == 0]).mean()),
                auc=E.auc(y, score))


def main():
    from sklearn.model_selection import StratifiedKFold
    OUT.mkdir(parents=True, exist_ok=True)
    cases = features(OUT/"features_111.json")
    y = np.array([c["label"] for c in cases])
    sets = np.array([c["set"] for c in cases])
    Xs = {k: design(cases, k) for k in "BCD"}
    a_score = lg([c["c3"] for c in cases])+lg([c["s2"] for c in cases])
    res = dict(run_at=datetime.now().isoformat(timespec="seconds"), n=int(len(y)), pos=int(y.sum()),
               neg=int((y == 0).sum()), by_set={s: int((sets == s).sum()) for s in np.unique(sets)},
               A_frozen_v3=summary(y, a_score > THR_V3, a_score),
               A_by_set={s: summary(y[sets == s], (a_score > THR_V3)[sets == s], a_score[sets == s])
                         for s in np.unique(sets)})
    reps, acc = 20, {k: [] for k in ["B", "C", "D", "nested"]}
    chosen, nested_p = [], np.zeros((reps, len(y)))
    for rep in range(reps):
        outer = list(StratifiedKFold(5, shuffle=True, random_state=rep).split(y, y))
        for k in "BCD":
            p = cv_pred(Xs[k], y, outer)
            acc[k].append(float(((p > .5) == y).mean()))
        for tr, te in outer:
            inner = list(StratifiedKFold(5, shuffle=True, random_state=100+rep).split(y[tr], y[tr]))
            best = max("BCD", key=lambda k: ((cv_pred(Xs[k][tr], y[tr], inner) > .5) == y[tr]).mean())
            chosen.append(best)
            nested_p[rep, te] = model().fit(Xs[best][tr], y[tr]).predict_proba(Xs[best][te])[:, 1]
        acc["nested"].append(float(((nested_p[rep] > .5) == y).mean()))
    mean_p = nested_p.mean(0)
    res["cv_accuracy_mean_sd"] = {k: [float(np.mean(v)), float(np.std(v))] for k, v in acc.items()}
    res["nested_v4_mean_over_repeats"] = summary(y, mean_p > .5, mean_p)
    res["nested_v4_by_set"] = {s: summary(y[sets == s], (mean_p > .5)[sets == s], mean_p[sets == s])
                               for s in np.unique(sets)}
    res["inner_choice_counts"] = {k: chosen.count(k) for k in "BCD"}
    final = max("BCD", key=lambda k: np.mean(acc[k]))
    m = model().fit(Xs[final], y)
    res["final"] = dict(candidate=final, note="selected by mean 5-fold CV accuracy on all 111; refit on all 111",
                        scaler_mean=m[0].mean_.tolist(), scaler_scale=m[0].scale_.tolist(),
                        coef=m[1].coef_.tolist(), intercept=m[1].intercept_.tolist(), threshold=.5)
    res["cases"] = [dict(c, size6=None, v3_score=float(a), v4_cv_prob=float(p)) for c, a, p in zip(cases, a_score, mean_p)]
    path = OUT/f"v4_dev_{datetime.now():%Y%m%d_%H%M%S}.json"
    path.write_text(json.dumps(res, indent=1), encoding="utf8")
    for k in ("n", "pos", "neg", "by_set", "A_frozen_v3", "cv_accuracy_mean_sd", "nested_v4_mean_over_repeats",
              "inner_choice_counts"):
        print(k, json.dumps(res[k]))
    for s in res["A_by_set"]:
        print(s, "v3", json.dumps(res["A_by_set"][s]), "\n   v4", json.dumps(res["nested_v4_by_set"][s]))
    print("final", final, "saved", path)


if __name__ == "__main__":
    main()
