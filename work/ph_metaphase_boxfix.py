"""Make the metaphase t(9;22) score robust to detector box size (Claude, 2026-12-01).

Options, chosen on VALIDATION only (AUC of auto-box scores: t(9;22) vs normal+sham, ties broken by accuracy at the
frozen -2.901 threshold), then the winner is scored once on test:
  scale_f    every detector box scaled by f about its centre (f = 1.0 is the current site)
  median     median score over box scales (0.95, 1.05, 1.15, 1.25)

    python ph_metaphase_boxfix.py validation          # then: python ph_metaphase_boxfix.py test <option>
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

os.environ.setdefault("PH_PROFILE", "v3")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"work"))
import ph_metaphase_eval as M
import ph_metaphase_pieces as MP
import scope_ef_screening as S
import scope_ph_v6 as V6

OPTIONS = {"scale_1.00": [1.0], "scale_1.05": [1.05], "scale_1.10": [1.10], "scale_1.15": [1.15],
           "scale_1.20": [1.20], "scale_1.30": [1.30], "median": [.95, 1.05, 1.15, 1.25]}


scaled = MP.scaled


def score_at(eng, photo, boxes, scales):
    vals = []
    for f in scales:
        pcs, _ = MP.pieces(photo, scaled(boxes, f, photo.width, photo.height))
        if pcs is not None:
            vals.append(eng.score(pcs)[2])
    return float(np.median(vals)) if vals else None


def auc(pos, neg):
    p, n = np.asarray(pos)[:, None], np.asarray(neg)[None, :]
    return float(((p > n)+.5*(p == n)).mean())


def run(split, options):
    eng = V6.engine()
    rows = []
    for kind, coco in M.SETS[split].items():
        for name, path, _ in M.cases(coco):
            photo = Image.open(path).convert("RGB")
            auto = S.detect_boxes(photo, "metaphase")["boxes"]
            if auto is None:
                continue
            rows.append(dict(set=kind, id=name, label=int(kind == "t922"),
                             scores={o: score_at(eng, photo, auto, OPTIONS[o]) for o in options}))
    thr = eng.threshold
    res = {}
    for o in options:
        r = [x for x in rows if x["scores"][o] is not None]
        pos = [x["scores"][o] for x in r if x["label"] == 1]
        neg = [x["scores"][o] for x in r if x["label"] == 0]
        nrm = [x["scores"][o] for x in r if x["set"] == "normal"]
        sh = [x["scores"][o] for x in r if x["set"] == "sham"]
        res[o] = dict(auc=round(auc(pos, neg), 4), scored=len(r),
                      sensitivity=f"{sum(v > thr for v in pos)}/{len(pos)}",
                      spec_normal=f"{sum(v <= thr for v in nrm)}/{len(nrm)}", spec_sham=f"{sum(v <= thr for v in sh)}/{len(sh)}",
                      accuracy=round((sum(v > thr for v in pos)+sum(v <= thr for v in neg))/max(len(r), 1), 4))
    return rows, res


def main():
    split = sys.argv[1]
    options = list(OPTIONS) if split == "validation" else list(dict.fromkeys(["scale_1.00", "scale_1.20", sys.argv[2]]))
    rows, res = run(split, options)
    for o, v in res.items():
        print(f"{split:10s} {o:11s} {v}")
    out = ROOT/"outputs/ph_metaphase_eval"
    (out/f"boxfix_{split}.json").write_text(json.dumps(dict(results=res, rows=rows), indent=1), encoding="utf8")
    if split == "validation":
        best = max(res, key=lambda o: (res[o]["auc"], res[o]["accuracy"]))
        print("chosen on validation:", best)


if __name__ == "__main__":
    main()
