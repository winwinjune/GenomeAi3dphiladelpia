"""CNN v5 (figure-style synthetic training) vs CNN v3 on ALL 112 used real cases (Claude, 2026-11-28).
Development numbers only: every case was already scored by some earlier rule, none is a fresh test.

Same pool and pieces as ph_v4_dev (features cache outputs/ph_model_v4/features_111.json, 112 cases). CNN v5 scores are
added with the same 8-view inference (E.score_real). Comparisons, fixed before any v5 number was seen:
  AUC         c3 alone vs c5 alone; logit(c)+logit(s2) sum score for c3 vs c5 (no fitting)
  frozen      v3 rule (c3, threshold -5.55) as the reference
  same-rule   logit(c5)+logit(s2) > -5.55 (v3 threshold reused, no refit)
  cv-thr      sum score with the threshold chosen INSIDE each training fold (max accuracy, midpoint), for c3 and c5
  cv-logit    logistic [logit c, logit s2] (balanced, C=1, thr .5), for c3 and c5
CV = repeated stratified 5-fold, 20 repeats; mean accuracy over repeats and the call of the repeat-averaged score.

    PH_PROFILE=v3 python ph_v5_dev.py <v5_model_folder>
"""
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

assert os.environ.get("PH_PROFILE") == "v3", "set PH_PROFILE=v3 (inference masks/views are the v3 ones)"
import ph_eval_v1 as E
import ph_v3_dev as D
import ph_v4_dev as V4

ROOT = E.ROOT
OUT = ROOT/"outputs/ph_model_v5"
THR_V3 = -5.55


def scores_v5(folder, cases):
    cache = Path(folder)/"c5_scores_112.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf8"))
    rows = [r for r in D.dev_pool()+V4.fresh_rows() if r["pieces"] is not None]
    for r in rows:
        r.setdefault("set", "dev52")
    assert [(r["set"], r["id"]) for r in rows] == [(c["set"], c["id"]) for c in cases], "case order differs from cache"
    c5 = [float(p) for p in D.cnn_scores(folder, rows)]
    cache.write_text(json.dumps(c5), encoding="utf8")
    return c5


def best_thr(s, y):
    u = np.unique(s)
    cand = np.r_[u[0]-1, (u[1:]+u[:-1])/2, u[-1]+1]
    acc = [((s > t) == y).mean() for t in cand]
    return float(cand[int(np.argmax(acc))])


def cv(score_fn, y, reps=20):
    from sklearn.model_selection import StratifiedKFold
    accs, P = [], np.zeros((reps, len(y)))
    for rep in range(reps):
        calls = np.zeros(len(y), bool)
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=rep).split(y, y):
            calls[te], P[rep, te] = score_fn(tr, te)
        accs.append(float((calls == y).mean()))
    return accs, P.mean(0)


def summ(y, call, score):
    return V4.summary(y, call, score)


def main(folder):
    folder = Path(folder).resolve()
    cases = V4.features(ROOT/"outputs/ph_model_v4/features_111.json")
    c5 = scores_v5(folder, cases)
    y = np.array([c["label"] for c in cases])
    sets = np.array([c["set"] for c in cases])
    L3, L5, LS = V4.lg([c["c3"] for c in cases]), V4.lg(c5), V4.lg([c["s2"] for c in cases])
    sum3, sum5 = L3+LS, L5+LS
    res = dict(run_at=datetime.now().isoformat(timespec="seconds"), model=str(folder.relative_to(ROOT)), n=int(len(y)),
               pos=int(y.sum()), neg=int((y == 0).sum()),
               auc=dict(c3=E.auc(y, L3), c5=E.auc(y, L5), sum3=E.auc(y, sum3), sum5=E.auc(y, sum5)),
               frozen_v3=summ(y, sum3 > THR_V3, sum3), v5_same_threshold=summ(y, sum5 > THR_V3, sum5))
    for name, s in (("c3", sum3), ("c5", sum5)):
        def thr_fn(tr, te, s=s):
            t = best_thr(s[tr], y[tr])
            return s[te] > t, s[te]-t
        accs, m = cv(thr_fn, y)
        res[f"cvthr_{name}"] = dict(acc_mean_sd=[float(np.mean(accs)), float(np.std(accs))], avg=summ(y, m > 0, m))
        X = np.c_[L3 if name == "c3" else L5, LS]

        def lr_fn(tr, te, X=X):
            p = V4.model().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
            return p > .5, p
        accs, m = cv(lr_fn, y)
        res[f"cvlogit_{name}"] = dict(acc_mean_sd=[float(np.mean(accs)), float(np.std(accs))], avg=summ(y, m > .5, m))
    res["by_set_auc"] = {s: dict(sum3=E.auc(y[sets == s], sum3[sets == s]), sum5=E.auc(y[sets == s], sum5[sets == s]))
                         for s in np.unique(sets)}
    res["cases"] = [dict(set=c["set"], id=c["id"], label=c["label"], c3=c["c3"], c5=p, s2=c["s2"],
                         sum3=float(a), sum5=float(b)) for c, p, a, b in zip(cases, c5, sum3, sum5)]
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT/f"v5_dev_{datetime.now():%Y%m%d_%H%M%S}.json"
    path.write_text(json.dumps(res, indent=1), encoding="utf8")
    for k, v in res.items():
        if k != "cases":
            print(k, json.dumps(v))
    print("saved", path)


if __name__ == "__main__":
    main(sys.argv[1])
