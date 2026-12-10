"""Round-3 development evaluation on all USED real cases (Claude, 2026-11-27).

Development pool = 27 scorable cases of ph_eval_v1.real_cases() + the 25 former holdout karyograms (now used).
None of these is a fresh test; numbers here are development numbers. A fresh held-out set is needed for any claim.

Compares, on the same pool:
  v2 frozen     mean(CNN v2, size v2) > 0.21 (the rule that scored the holdout)
  v3 parts      CNN v3, size v3 (mask-error-augmented synthetic fit, richer size features)
  v3 stacked    logistic on [logit CNN v3, logit size v3], class-balanced, leave-one-out over the pool

    PH_PROFILE=v3 python ph_v3_dev.py <v3_model_folder>
"""
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from PIL import Image

assert os.environ.get("PH_PROFILE") == "v3", "set PH_PROFILE=v3"
import ph_eval_v1 as E
import ph_holdout_masks as HM
import ph_synth_v1 as S
from ph_train_v1 import Net

ROOT = E.ROOT
V2 = ROOT/"outputs/ph_model_v2/20261127_192523"
HOLD = ROOT/"outputs/external_dataset_v2"


def _len(m):
    return float(np.ptp(np.nonzero(m.any(1))[0])+1)


def size_features_v3(pieces):
    """Scale-free: area and length ratios within each pair, and the smaller chr22 relative to the chr9 pair."""
    a = [float(m.sum()) for _, m in pieces]
    l = [_len(m) for _, m in pieces]
    r = lambda x, y: min(x, y)/max(x, y)
    return [r(a[2], a[3]), r(a[0], a[1]), r(l[2], l[3]), r(l[0], l[1]),
            min(a[2], a[3])/np.mean(a[:2]), max(a[2], a[3])/np.mean(a[:2])]


def fit_size_v3(seed=5, per_case=6):
    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(seed)
    X, y = [], []
    for c in S.load_bank("train"):
        for k in range(per_case):
            label = k % 2
            pieces, _ = S.synth(c["pieces"], label, rng)
            if rng.random() < .6:
                pieces = S.mask_error(pieces, rng)
            X.append(size_features_v3(pieces))
            y.append(label)
    return LogisticRegression(max_iter=1000).fit(np.array(X), np.array(y))


def dev_pool():
    rows = [r for r in E.real_cases() if r["pieces"] is not None]
    man = json.loads((HOLD/"holdout_manifest.json").read_text(encoding="utf8"))
    for it in man["include"]:
        photo = Image.open(HOLD/it["file"]).convert("RGB")
        p = HM.pieces(photo, it["boxes"])
        if p is not None:
            rows.append(dict(set="holdout25_used", id=it["id"], label=1 if it["label"] == "t922_positive" else 0, pieces=p))
    return rows


def cnn_scores(folder, rows):
    dev = torch.device("cuda")
    net = Net(pretrained=False).to(dev)
    net.load_state_dict(torch.load(Path(folder)/"best.pt", map_location="cpu", weights_only=True)["model"])
    E.score_real(net, dev, rows)
    return [r["prob"] for r in rows]


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-4, 1-1e-4)
    return np.log(p/(1-p))


def loo_stack(X, y):
    from sklearn.linear_model import LogisticRegression
    out = np.zeros(len(y))
    for i in range(len(y)):
        tr = np.arange(len(y)) != i
        m = LogisticRegression(class_weight="balanced", C=1.0).fit(X[tr], y[tr])
        out[i] = m.predict_proba(X[i:i+1])[0, 1]
    return out


def main(v3_folder):
    rows = dev_pool()
    y = np.array([r["label"] for r in rows])
    c2 = np.array(cnn_scores(V2, rows))
    c3 = np.array(cnn_scores(v3_folder, rows))
    # v2 size model must be fitted with the v2 generator (no mask error): synth() itself is profile-independent.
    s2m = E.fit_size_model()
    s2 = np.array([s2m.predict_proba([E.size_features(r["pieces"])])[0, 1] for r in rows])
    s3m = fit_size_v3()
    s3 = np.array([s3m.predict_proba([size_features_v3(r["pieces"])])[0, 1] for r in rows])
    v2_rule = (c2+s2)/2
    st = loo_stack(np.c_[logit(c3), logit(s3)], y)
    st_c2 = loo_stack(np.c_[logit(c2), logit(s2)], y)
    res = dict(run_at=datetime.now().isoformat(timespec="seconds"), v3_model=str(v3_folder),
               n=len(y), pos=int(y.sum()), neg=int((y == 0).sum()),
               v2_frozen_rule_0_21=E.metrics(y, v2_rule, .21),
               v2_stacked_loo_0_5=E.metrics(y, st_c2, .5),
               cnn_v2_0_5=E.metrics(y, c2, .5), cnn_v3_0_5=E.metrics(y, c3, .5),
               size_v2_0_5=E.metrics(y, s2, .5), size_v3_0_5=E.metrics(y, s3, .5),
               v3_mean_0_5=E.metrics(y, (c3+s3)/2, .5),
               v3_stacked_loo_0_5=E.metrics(y, st, .5),
               size_v3_model=dict(coef=s3m.coef_.tolist(), intercept=s3m.intercept_.tolist()),
               cases=[dict(set=r["set"], id=r["id"], label=int(r["label"]), cnn_v2=float(a), size_v2=float(b),
                           cnn_v3=float(c), size_v3=float(d), stacked_v3_loo=float(e))
                      for r, a, b, c, d, e in zip(rows, c2, s2, c3, s3, st)])
    out = Path(v3_folder)/f"dev_pool_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps(res, indent=1), encoding="utf8")
    for k, v in res.items():
        if isinstance(v, dict) and "acc" in v:
            print(f"{k:22s} acc {v['acc']:.3f} sens {v['sensitivity']:.3f} spec {v['specificity']:.3f} auc {v['auc']:.3f}")
    for c in res["cases"]:
        flag = "" if (c["stacked_v3_loo"] > .5) == c["label"] else "  <-- wrong"
        print(f"{c['set'][:9]:9s} {c['label']} c2 {c['cnn_v2']:.2f} s2 {c['size_v2']:.2f} c3 {c['cnn_v3']:.2f} "
              f"s3 {c['size_v3']:.2f} st {c['stacked_v3_loo']:.2f} {c['id'][:40]}{flag}")
    print("saved", out)


if __name__ == "__main__":
    main(sys.argv[1])
