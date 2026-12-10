"""ONE-TIME evaluation of the frozen round-3 rule on the fresh normal-only held-out set (Claude, 2026-11-27).

Frozen before any score on this set (hashes in outputs/external_dataset_v3/fresh_normal_lock.json):
  rule   logit(CNN v3, 8 views) + logit(size v2) > -5.55   (outputs/ph_model_v3/20261127_213000/frozen_decision.json)
  data   outputs/external_dataset_v3/fresh_normal_manifest.json (14 normal karyograms)
  pieces ph_holdout_masks (unchanged)
Normal-only, so the result is specificity (and the score margin), not accuracy.

    PH_PROFILE=v3 python ph_fresh_eval_v3.py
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
BASE = ROOT/"outputs/external_dataset_v3"
IMG = ROOT/"outputs/external_dataset_v2"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def logit(p):
    p = float(np.clip(p, 1e-4, 1-1e-4))
    return float(np.log(p/(1-p)))


def main():
    lock = json.loads((BASE/"fresh_normal_lock.json").read_text(encoding="utf8"))
    for k, p in (("manifest", BASE/"fresh_normal_manifest.json"), ("model", MODEL/"best.pt"),
                 ("decision", MODEL/"frozen_decision.json"), ("mask_code", ROOT/"work/ph_holdout_masks.py")):
        if sha(p) != lock[k]:
            raise ValueError(f"{k} changed after lock")
    thr = float(json.loads((MODEL/"frozen_decision.json").read_text(encoding="utf8"))["threshold"])
    man = json.loads((BASE/"fresh_normal_manifest.json").read_text(encoding="utf8"))
    dev = torch.device("cuda")
    net = Net(pretrained=False).to(dev)
    net.load_state_dict(torch.load(MODEL/"best.pt", map_location="cpu", weights_only=True)["model"])
    size = E.fit_size_model()
    rows = []
    for it in man["include"]:
        if sha(IMG/it["file"]) != it["sha256"]:
            raise ValueError("image changed: "+it["file"])
        rows.append(dict(id=it["id"], label=0, pieces=HM.pieces(Image.open(IMG/it["file"]).convert("RGB"), it["boxes"])))
    E.score_real(net, dev, rows)
    out = []
    for r in rows:
        if r["prob"] is None:
            out.append(dict(id=r["id"], scorable=False)); continue
        ps = float(size.predict_proba([E.size_features(r["pieces"])])[0, 1])
        s = logit(r["prob"])+logit(ps)
        out.append(dict(id=r["id"], scorable=True, cnn=r["prob"], size=ps, score=s, call=int(s > thr)))
    sc = [o for o in out if o["scorable"]]
    fp = [o["id"] for o in sc if o["call"]]
    report = dict(run_at=datetime.now().isoformat(timespec="seconds"), threshold=thr, lock=lock, n=len(out),
                  scorable=len(sc), false_positives=fp, specificity=1-len(fp)/max(1, len(sc)),
                  unscorable=[o["id"] for o in out if not o["scorable"]], cases=out)
    path = BASE/f"fresh_normal_result_{datetime.now():%Y%m%d_%H%M%S}.json"
    path.write_text(json.dumps(report, indent=1), encoding="utf8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("cases", "lock")}, indent=1))
    for o in out:
        print(o)


if __name__ == "__main__":
    main()
