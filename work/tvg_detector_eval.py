"""Evaluate a chr9/chr22 detector checkpoint on the normal TVG test split and on its synthetic t(9;22) version
(Claude, 2026-12-01). Same matching and per-photo counts as train_tvg_detector.py; thresholds come from the
checkpoint (fixed on validation), so the test sets only measure.

    python tvg_detector_eval.py <checkpoint.pt> [name]
"""
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"work/tvg-detector-package"))
import train_tvg_detector as T

TVG = Path(r"C:\chromosome_ai\tvg_stage2")
SETS = {"normal_test": ROOT/"work/tvg_9_22_detector_data/test_chr9_chr22_coco.json",
        "t922_test": ROOT/"work/tvg_synth_data/test_t922_coco.json"}


def evaluate(ckpt_path):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    dev = torch.device("cuda")
    model = T.Detector()
    model.load_state_dict(ck["model"])
    model.to(dev)
    size = ck["size"]
    cut = [ck["score_thresholds"][n] for n in T.NAMES]
    out = {}
    for name, labels in SETS.items():
        ds = T.TvgDataset(TVG, labels, size, False)
        pred, tgt = T.evaluate_predictions(model, DataLoader(ds, batch_size=12), size, dev)
        per = {}
        for c, n in enumerate(T.NAMES):
            items, pos = T.matches(pred, tgt, c)
            per[n] = dict(ap50=round(T.average_precision(items, pos), 4), **T.report_at(items, pos, cut[c]))
        complete = exact = 0
        for p, t in zip(pred, tgt):
            r = [T.report_at(*T.matches([p], [t], c), cut[c]) for c in range(2)]
            complete += all(x["fn"] == 0 for x in r)
            exact += all(x["fn"] == 0 and x["fp"] == 0 for x in r)
        out[name] = dict(images=len(ds), all_four_found=complete, exactly_four=exact, per_class=per)
    return out


if __name__ == "__main__":
    res = evaluate(sys.argv[1])
    name = sys.argv[2] if len(sys.argv) > 2 else Path(sys.argv[1]).parent.name
    (ROOT/"outputs/tvg_detector_eval").mkdir(parents=True, exist_ok=True)
    (ROOT/f"outputs/tvg_detector_eval/{name}.json").write_text(json.dumps(res, indent=1), encoding="utf8")
    for k, v in res.items():
        pc = v["per_class"]
        print(f"{k:12s} n={v['images']} all4={v['all_four_found']} exact4={v['exactly_four']} "
              f"chr9 AP {pc['chr9']['ap50']:.3f} R {pc['chr9']['recall']:.2f} | chr22 AP {pc['chr22']['ap50']:.3f} R {pc['chr22']['recall']:.2f}")
