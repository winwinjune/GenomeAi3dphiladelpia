"""ONE-TIME evaluation of the frozen v6 rule (and frozen v3 as reference) on the THIRD fresh held-out set (Claude, 2026-11-28).

Set: outputs/external_dataset_v8/fresh3_manifest.json (9 t(9;22) positives, 13 normals), none scored by any rule
before the lock. Masks: work/ph_holdout_masks.py from the manifest boxes. Rules exactly as frozen:
  v6  logit(CNN v6, 8-view mean) + logit(size v2) > threshold in outputs/ph_model_v6/<ts>/frozen_decision.json (-2.901)
  v3  logit(CNN v3, 8-view mean) + logit(size v2) > -5.55 (outputs/ph_model_v3/20261127_213000/frozen_decision.json)
Every hash in fresh3_lock.json (manifest, both models and decisions, mask/box/eval code) and in v6_lock.json is checked
first; any change aborts. Run once:

    PH_PROFILE=v3 python ph_fresh3_eval.py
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
import ph_synth_v1 as S
from ph_train_v1 import Net

ROOT = E.ROOT
BASE = ROOT/"outputs/external_dataset_v8"
V3 = ROOT/"outputs/ph_model_v3/20261127_213000"
V6_LOCK = ROOT/"outputs/ph_model_v6/v6_lock.json"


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


def net_of(path, dev):
    net = Net(pretrained=False).to(dev)
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model"])
    return net


def main():
    lock = json.loads((BASE/"fresh3_lock.json").read_text(encoding="utf8"))
    v6lock = json.loads(V6_LOCK.read_text(encoding="utf8"))
    V6 = ROOT/v6lock["folder"]
    checks = (("manifest", BASE/"fresh3_manifest.json"), ("v6_model", V6/"best.pt"), ("v6_decision", V6/"frozen_decision.json"),
              ("v3_model", V3/"best.pt"), ("v3_decision", V3/"frozen_decision.json"),
              ("mask_code", ROOT/"work/ph_holdout_masks.py"), ("box_code", ROOT/"work/ph_fresh2_boxes.py"),
              ("eval_code", ROOT/"work/ph_fresh3_eval.py"))
    for k, p in checks:
        if sha(p) != lock[k]:
            raise ValueError(f"{k} changed after lock")
    if lock["v6_model"] != v6lock["model"] or lock["v6_decision"] != v6lock["decision"]:
        raise ValueError("v6 differs from v6_lock.json")
    thr6 = float(json.loads((V6/"frozen_decision.json").read_text(encoding="utf8"))["threshold"])
    thr3 = float(json.loads((V3/"frozen_decision.json").read_text(encoding="utf8"))["threshold"])
    man = json.loads((BASE/"fresh3_manifest.json").read_text(encoding="utf8"))
    rows = []
    for it in man["include"]:
        path = ROOT/"outputs"/it["file"]
        if sha(path) != it["sha256"]:
            raise ValueError("image changed: "+it["file"])
        rows.append(dict(id=it["id"], label={"t922_positive": 1, "normal": 0}[it["label"]],
                         pieces=HM.pieces(Image.open(path).convert("RGB"), it["boxes"])))
    dev = torch.device("cuda")
    size = E.fit_size_model()
    probs = {}
    for name, path in (("v6", V6/"best.pt"), ("v3", V3/"best.pt")):
        rr = [dict(pieces=r["pieces"]) for r in rows]
        E.score_real(net_of(path, dev), dev, rr)
        probs[name] = [x["prob"] for x in rr]
    out = []
    for i, r in enumerate(rows):
        if r["pieces"] is None or probs["v6"][i] is None:
            out.append(dict(id=r["id"], label=r["label"], scorable=False)); continue
        ps = float(size.predict_proba([E.size_features(r["pieces"])])[0, 1])
        s6, s3 = logit(probs["v6"][i])+logit(ps), logit(probs["v3"][i])+logit(ps)
        l9 = float(np.mean([S._length(p) for p in r["pieces"][:2]]))
        out.append(dict(id=r["id"], label=r["label"], scorable=True, size=ps, l9=round(l9, 1),
                        cnn_v6=probs["v6"][i], score_v6=s6, call_v6=int(s6 > thr6),
                        cnn_v3=probs["v3"][i], score_v3=s3, call_v3=int(s3 > thr3)))
    sc = [o for o in out if o["scorable"]]
    y = [o["label"] for o in sc]
    report = dict(run_at=datetime.now().isoformat(timespec="seconds"), thresholds=dict(v6=thr6, v3=thr3), lock=lock,
                  n=len(out), scorable=len(sc),
                  v6=summary(y, [o["score_v6"] for o in sc], thr6), v3=summary(y, [o["score_v3"] for o in sc], thr3),
                  cnn_alone_auc=dict(v6=E.auc(y, [o["cnn_v6"] for o in sc]), v3=E.auc(y, [o["cnn_v3"] for o in sc])),
                  wrong_v6=[o["id"] for o in sc if o["call_v6"] != o["label"]],
                  wrong_v3=[o["id"] for o in sc if o["call_v3"] != o["label"]],
                  unscorable=[o["id"] for o in out if not o["scorable"]], cases=out)
    path = BASE/f"fresh3_result_{datetime.now():%Y%m%d_%H%M%S}.json"
    path.write_text(json.dumps(report, indent=1), encoding="utf8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("cases", "lock")}, indent=1))
    for o in sorted(sc, key=lambda o: abs(o["score_v6"]-thr6))[:8]:
        print("closest v6", o["label"], round(o["score_v6"]-thr6, 3), o["id"])
    print("saved", path)


if __name__ == "__main__":
    main()
