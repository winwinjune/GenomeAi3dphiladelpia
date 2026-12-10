"""ONE-TIME holdout evaluation of the frozen v2 decision rule (Claude, 2026-11-27).

Frozen before any holdout score:
  model     outputs/ph_model_v2/20261127_192523/best.pt (CNN, PH_PROFILE=v2)
  size      logistic on [r22, r9] fitted on synthetic TRAIN only (ph_eval_v1.fit_size_model, seed 5)
  score     combined = mean(CNN, size); threshold 0.21 (frozen_decision.json)
  pieces    hand-drawn homologue boxes -> karyogram_mask clipped to box (ph_holdout_masks)
  data      outputs/external_dataset_v2/holdout_manifest.json (sha256 recorded at freeze)
Running this twice is allowed only to reproduce the same numbers; nothing above may change after a run.

    PH_PROFILE=v2 python ph_holdout_eval_v1.py
"""
import hashlib
import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from PIL import Image

assert os.environ.get("PH_PROFILE") == "v2", "set PH_PROFILE=v2"
import ph_eval_v1 as E
import ph_holdout_masks as HM
from ph_train_v1 import Net

ROOT = E.ROOT
MODEL = ROOT/"outputs/ph_model_v2/20261127_192523"
BASE = ROOT/"outputs/external_dataset_v2"
MANIFEST = BASE/"holdout_manifest.json"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    frozen = json.loads((MODEL/"frozen_decision.json").read_text(encoding="utf8"))
    thr = float(frozen["threshold"])
    man = json.loads(MANIFEST.read_text(encoding="utf8"))
    lock = json.loads((BASE/"holdout_lock.json").read_text(encoding="utf8"))
    for k, p in (("manifest", MANIFEST), ("model", MODEL/"best.pt"), ("decision", MODEL/"frozen_decision.json")):
        if sha(p) != lock[k]:
            raise ValueError(f"{k} changed after freeze")
    dev = torch.device("cuda")
    net = Net(pretrained=False).to(dev)
    net.load_state_dict(torch.load(MODEL/"best.pt", map_location="cpu", weights_only=True)["model"])
    size = E.fit_size_model()
    rows = []
    for it in man["include"]:
        photo = Image.open(BASE/it["file"]).convert("RGB")
        if sha(BASE/it["file"]) != it["sha256"]:
            raise ValueError("image changed: "+it["file"])
        pieces = HM.pieces(photo, it["boxes"])
        rows.append(dict(set="holdout", id=it["id"], label=1 if it["label"] == "t922_positive" else 0, pieces=pieces))
    E.score_real(net, dev, rows)
    out = []
    for r in rows:
        if r["prob"] is None:
            out.append(dict(id=r["id"], label=r["label"], scorable=False))
            continue
        ps = float(size.predict_proba([E.size_features(r["pieces"])])[0, 1])
        comb = E.combine(r["prob"], ps)
        out.append(dict(id=r["id"], label=r["label"], scorable=True, cnn=r["prob"], size=ps, combined=comb,
                        call=int(comb > thr)))
    sc = [o for o in out if o["scorable"]]
    y = [o["label"] for o in sc]
    report = dict(run_at=datetime.now().isoformat(timespec="seconds"), threshold=thr, lock=lock,
                  primary_combined=E.metrics(y, [o["combined"] for o in sc], thr),
                  secondary_size_only_at_0_5=E.metrics(y, [o["size"] for o in sc], .5),
                  secondary_cnn_only_at_0_5=E.metrics(y, [o["cnn"] for o in sc], .5),
                  unscorable=[o["id"] for o in out if not o["scorable"]], cases=out)
    path = BASE/f"holdout_result_{datetime.now():%Y%m%d_%H%M%S}.json"
    path.write_text(json.dumps(report, indent=1), encoding="utf8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("cases", "lock")}, indent=1))
    for o in out:
        print(o)


if __name__ == "__main__":
    main()
