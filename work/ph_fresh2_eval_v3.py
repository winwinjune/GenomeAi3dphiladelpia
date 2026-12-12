"""ONE-TIME evaluation of the frozen round-3 rule on the SECOND fresh held-out set (Claude, 2026-11-28).

Positives and normals from collect_karyotype_figures_v4 (outputs/external_dataset_v5), none scored by any rule before
the lock. Same rule, masks and labelling rules as the first fresh round (ph_fresh_eval_v3 / ph_fresh_pos_eval_v3).
Also reports everything fresh so far (round 1: 14 normals + 12 positives) pooled with this round.

    PH_PROFILE=v3 python ph_fresh2_eval_v3.py
"""
import hashlib
import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from PIL import Image

assert os.environ.get("PH_PROFILE") == "v3", "set PH_PROFILE=v3"
import ph_eval_v1 as E
import ph_holdout_masks as HM
from ph_train_v1 import Net

ROOT = E.ROOT
MODEL = ROOT/"outputs/ph_model_v3/20261127_213000"
BASE = ROOT/"outputs/external_dataset_v5"
ROUND1 = [ROOT/"outputs/external_dataset_v3/fresh_normal_result_20261127_223849.json",
          ROOT/"outputs/external_dataset_v4/fresh_positive_result_20261127_232320.json"]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def logit(p):
    p = float(np.clip(p, 1e-4, 1-1e-4))
    return float(np.log(p/(1-p)))


def summary(y, s, thr):
    y, s = np.asarray(y), np.asarray(s)
    c = s > thr
    return dict(n=len(y), pos=int(y.sum()), neg=int((y == 0).sum()), correct=int((c == y).sum()),
                accuracy=float((c == y).mean()), sensitivity=float(c[y == 1].mean()) if (y == 1).any() else None,
                specificity=float((~c[y == 0]).mean()) if (y == 0).any() else None, auc=E.auc(y, s))


def main():
    lock = json.loads((BASE/"fresh2_lock.json").read_text(encoding="utf8"))
    for k, p in (("manifest", BASE/"fresh2_manifest.json"), ("model", MODEL/"best.pt"),
                 ("decision", MODEL/"frozen_decision.json"), ("mask_code", ROOT/"work/ph_holdout_masks.py")):
        if sha(p) != lock[k]:
            raise ValueError(f"{k} changed after lock")
    thr = float(json.loads((MODEL/"frozen_decision.json").read_text(encoding="utf8"))["threshold"])
    man = json.loads((BASE/"fresh2_manifest.json").read_text(encoding="utf8"))
    dev = torch.device("cuda")
    net = Net(pretrained=False).to(dev)
    net.load_state_dict(torch.load(MODEL/"best.pt", map_location="cpu", weights_only=True)["model"])
    size = E.fit_size_model()
    rows = []
    for it in man["include"]:
        path = ROOT/"outputs"/it["file"]          # normals in external_dataset_v5, positives in external_dataset_v6
        if sha(path) != it["sha256"]:
            raise ValueError("image changed: "+it["file"])
        label = {"t922_positive": 1, "normal": 0}[it["label"]]
        rows.append(dict(id=it["id"], label=label, pieces=HM.pieces(Image.open(path).convert("RGB"), it["boxes"])))
    E.score_real(net, dev, rows)
    out = []
    for r in rows:
        if r["prob"] is None:
            out.append(dict(id=r["id"], label=r["label"], scorable=False)); continue
        ps = float(size.predict_proba([E.size_features(r["pieces"])])[0, 1])
        s = logit(r["prob"])+logit(ps)
        out.append(dict(id=r["id"], label=r["label"], scorable=True, cnn=r["prob"], size=ps, score=s, call=int(s > thr)))
    sc = [o for o in out if o["scorable"]]
    this = summary([o["label"] for o in sc], [o["score"] for o in sc], thr)
    y_all, s_all = [o["label"] for o in sc], [o["score"] for o in sc]
    for f, lab in zip(ROUND1, (0, 1)):
        for o in json.loads(f.read_text(encoding="utf8"))["cases"]:
            if o["scorable"]:
                y_all.append(lab); s_all.append(o["score"])
    report = dict(run_at=datetime.now().isoformat(timespec="seconds"), threshold=thr, lock=lock, n=len(out),
                  scorable=len(sc), this_round=this, all_fresh=summary(y_all, s_all, thr),
                  wrong=[o["id"] for o in sc if o["call"] != o["label"]],
                  unscorable=[o["id"] for o in out if not o["scorable"]], cases=out)
    path = BASE/f"fresh2_result_{datetime.now():%Y%m%d_%H%M%S}.json"
    path.write_text(json.dumps(report, indent=1), encoding="utf8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("cases", "lock")}, indent=1))
    for o in sorted(sc, key=lambda o: abs(o["score"]-thr))[:8]:
        print("closest", o["label"], round(o["score"]-thr, 3), o["id"])


if __name__ == "__main__":
    main()
