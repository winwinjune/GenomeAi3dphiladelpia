"""Detector v2 (Claude, 2026-12-01): fine-tune the current chr9/chr22 detector on the 652 normal TVG train images
plus the synthetic t(9;22) metaphases (tvg_synth_metaphase.py). Epoch and score thresholds are picked on the
union of the normal and synthetic VALIDATION sets; the test sets are only read by tvg_detector_eval.py afterwards.
Same model, loss and augmentation as train_tvg_detector.py.

    python train_tvg_detector_t922.py --epochs 24
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"work/tvg-detector-package"))
import train_tvg_detector as T

TVG = Path(r"C:\chromosome_ai\tvg_stage2")
NORMAL = ROOT/"work/tvg_9_22_detector_data"
SYN = ROOT/"work/tvg_synth_data"
START = ROOT/"work/tvg-detector-package/tvg_9_22_detector.pt"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--normal-repeat", type=int, default=1)
    ap.add_argument("--extra", action="store_true", help="also the second synthetic train set (seed 923)")
    ap.add_argument("--start", type=Path, default=START)
    ap.add_argument("--size", type=int, default=0, help="input size (default: the start checkpoint's)")
    ap.add_argument("--output", type=Path, default=ROOT/"outputs/tvg_detector_v2")
    a = ap.parse_args()
    random.seed(922); np.random.seed(922); torch.manual_seed(922)
    torch.set_float32_matmul_precision("high")
    dev = torch.device("cuda")
    a.output.mkdir(parents=True, exist_ok=True)
    start = torch.load(a.start, map_location="cpu", weights_only=True)
    size = a.size or start["size"]
    normal = T.TvgDataset(TVG, NORMAL/"train_chr9_chr22_coco.json", size, True)
    syn = [T.TvgDataset(TVG, SYN/"train_t922_coco.json", size, True)]
    if a.extra:
        syn.append(T.TvgDataset(TVG, SYN/"train_extra_t922_coco.json", size, True))
    train = ConcatDataset([normal]*a.normal_repeat+syn)
    val = ConcatDataset([T.TvgDataset(TVG, NORMAL/"validation_chr9_chr22_coco.json", size, False),
                         T.TvgDataset(TVG, SYN/"validation_t922_coco.json", size, False)])
    print("train", len(train), "validation", len(val), flush=True)
    tl = DataLoader(train, batch_size=a.batch_size, shuffle=True, pin_memory=True)
    vl = DataLoader(val, batch_size=a.batch_size)
    model = T.Detector()
    model.load_state_dict(start["model"])
    model.to(device=dev, memory_format=torch.channels_last)
    back = list(model.backbone.parameters()); ids = {id(p) for p in back}
    heads = [p for p in model.parameters() if id(p) not in ids]
    opt = torch.optim.AdamW([{"params": back, "lr": 1e-4}, {"params": heads, "lr": 4e-4}], weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs, eta_min=2e-5)
    best, best_ep, hist = -1., 0, []
    ckpt = a.output/"tvg_9_22_detector.pt"
    for ep in range(1, a.epochs+1):
        t0 = time.monotonic(); model.train(); ls = torch.zeros((), device=dev)
        for px, bx, cl in tl:
            bx, cl = bx.to(dev), cl.to(dev)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                hm, rg = model(T.inputs(px, dev, augment=True).contiguous(memory_format=torch.channels_last))
            loss = T.loss_for(hm, rg, bx, cl)
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.); opt.step(); ls += loss.detach()
        sch.step()
        pred, tgt = T.evaluate_predictions(model, vl, size, dev)
        apc = [T.average_precision(*T.matches(pred, tgt, c)) for c in range(2)]
        m = sum(apc)/2; avg = float(ls/len(tl))
        if not math.isfinite(avg):
            raise RuntimeError("nonfinite loss")
        hist.append(dict(epoch=ep, loss=avg, val_ap50=dict(zip(T.NAMES, apc)), val_map50=m))
        if m > best:
            best, best_ep = m, ep
            torch.save(dict(model=model.state_dict(), size=size, names=T.NAMES, epoch=ep), ckpt)
        print(f"epoch {ep:02d}/{a.epochs} loss {avg:.4f} val AP chr9 {apc[0]:.3f} chr22 {apc[1]:.3f} "
              f"({time.monotonic()-t0:.0f}s)", flush=True)
    ck = torch.load(ckpt, map_location="cpu", weights_only=True)
    model.load_state_dict(ck["model"])
    pred, tgt = T.evaluate_predictions(model, vl, size, dev)
    cuts = []
    for c in range(2):
        items, pos = T.matches(pred, tgt, c)
        cuts.append(float(max(np.linspace(.05, .95, 37), key=lambda v: (T.report_at(items, pos, v)["f1"], v))))
    ck["score_thresholds"] = dict(zip(T.NAMES, cuts))
    ck["recipe"] = "fine-tuned from tvg-detector-package/tvg_9_22_detector.pt on normal + synthetic t(9;22) metaphases"
    torch.save(ck, ckpt)
    split = {}
    for nm, ds in (("normal_val", val.datasets[0]), ("t922_val", val.datasets[1])):
        pr, tg = T.evaluate_predictions(model, DataLoader(ds, batch_size=a.batch_size), size, dev)
        split[nm] = {n: round(T.average_precision(*T.matches(pr, tg, c)), 4) for c, n in enumerate(T.NAMES)}
    print("validation by set", split, flush=True)
    (a.output/"training.json").write_text(json.dumps(dict(val_by_set=split, normal_repeat=a.normal_repeat, best_epoch=best_ep, val_map50=best, thresholds=ck["score_thresholds"],
                                                          train_images=len(train), val_images=len(val), history=hist), indent=1),
                                          encoding="utf8")
    print("best epoch", best_ep, "val mAP50", round(best, 4), "thresholds", ck["score_thresholds"], flush=True)


if __name__ == "__main__":
    main()
