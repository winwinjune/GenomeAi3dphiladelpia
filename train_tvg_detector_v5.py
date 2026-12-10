"""Detector v5 (Claude, 2026-12-01): fine-tune v4 (768) on the FULL TVG normal set (4,561 photos, validation/test photos
and their cases excluded) + one synthetic t(9;22) copy of each. Photos are loaded lazily (too many for RAM at 768).
Same model, loss, augmentation and validation sets as train_tvg_detector_t922.py; epoch and thresholds on validation.

    python train_tvg_detector_v5.py --epochs 12
"""
import argparse
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import ConcatDataset, DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"work/tvg-detector-package"))
import train_tvg_detector as T

TVG = Path(r"C:\chromosome_ai\tvg_stage2")
LAB = ROOT/"work/tvg_9_22_detector_data"
SYN = ROOT/"work/tvg_synth_data"
START = ROOT/"outputs/tvg_detector_v4_768/tvg_9_22_detector.pt"


class Lazy(Dataset):
    def __init__(self, coco, size, root=TVG):
        d = json.loads(Path(coco).read_text(encoding="utf8"))
        objs = defaultdict(list)
        for a in d["annotations"]:
            objs[a["image_id"]].append(a)
        self.size, self.items = size, []
        for r in d["images"]:
            p = Path(r["file_name"]); p = p if p.is_absolute() else root/p
            o = objs[r["id"]]
            if len(o) == 4:
                self.items.append((p, [a["bbox"] for a in o], [a["category_id"]-1 for a in o]))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, bb, cl = self.items[i]
        with Image.open(p) as im:
            canvas, (sx, sy, px, py) = T.letterbox(im, self.size)
        boxes = torch.tensor([[x*sx+px, y*sy+py, (x+w)*sx+px, (y+h)*sy+py] for x, y, w, h in bb], dtype=torch.float32)
        pixels = torch.from_numpy(np.array(canvas)).permute(2, 0, 1)
        turns = random.randrange(4)
        pixels = pixels.rot90(turns, (1, 2))
        for _ in range(turns):
            x1, y1, x2, y2 = boxes.unbind(1)
            boxes = torch.stack((y1, self.size-x2, y2, self.size-x1), 1)
        if random.random() < .5:
            pixels = pixels.flip(2)
            x1, y1, x2, y2 = boxes.unbind(1)
            boxes = torch.stack((self.size-x2, y1, self.size-x1, y2), 1)
        return pixels.contiguous(), boxes, torch.tensor(cl, dtype=torch.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--output", type=Path, default=ROOT/"outputs/tvg_detector_v5_full")
    a = ap.parse_args()
    random.seed(922); np.random.seed(922); torch.manual_seed(922)
    torch.set_float32_matmul_precision("high")
    dev = torch.device("cuda")
    a.output.mkdir(parents=True, exist_ok=True)
    start = torch.load(START, map_location="cpu", weights_only=True)
    size = start["size"]
    train = ConcatDataset([Lazy(LAB/"train_full_chr9_chr22_coco.json", size), Lazy(SYN/"train_full_t922_coco.json", size)])
    val = ConcatDataset([T.TvgDataset(TVG, LAB/"validation_chr9_chr22_coco.json", size, False),
                         T.TvgDataset(TVG, SYN/"validation_t922_coco.json", size, False)])
    print("train", len(train), "validation", len(val), flush=True)
    tl = DataLoader(train, batch_size=a.batch_size, shuffle=True, num_workers=6, pin_memory=True, persistent_workers=True)
    vl = DataLoader(val, batch_size=a.batch_size)
    model = T.Detector(); model.load_state_dict(start["model"])
    model.to(device=dev, memory_format=torch.channels_last)
    back = list(model.backbone.parameters()); ids = {id(p) for p in back}
    heads = [p for p in model.parameters() if id(p) not in ids]
    opt = torch.optim.AdamW([{"params": back, "lr": 6e-5}, {"params": heads, "lr": 2.5e-4}], weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs, eta_min=1e-5)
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
        print(f"epoch {ep:02d}/{a.epochs} loss {avg:.4f} val AP chr9 {apc[0]:.3f} chr22 {apc[1]:.3f} ({time.monotonic()-t0:.0f}s)", flush=True)
    ck = torch.load(ckpt, map_location="cpu", weights_only=True)
    model.load_state_dict(ck["model"])
    pred, tgt = T.evaluate_predictions(model, vl, size, dev)
    cuts = []
    for c in range(2):
        items, pos = T.matches(pred, tgt, c)
        cuts.append(float(max(np.linspace(.05, .95, 37), key=lambda v: (T.report_at(items, pos, v)["f1"], v))))
    ck["score_thresholds"] = dict(zip(T.NAMES, cuts))
    ck["recipe"] = "fine-tuned from v4 (768) on full TVG normal (val/test cases excluded) + 1 synthetic t(9;22) copy each"
    torch.save(ck, ckpt)
    (a.output/"training.json").write_text(json.dumps(dict(best_epoch=best_ep, val_map50=best, thresholds=ck["score_thresholds"],
                                                          train_images=len(train), history=hist), indent=1), encoding="utf8")
    print("best epoch", best_ep, "val mAP50", round(best, 4), "thresholds", ck["score_thresholds"], flush=True)


if __name__ == "__main__":
    main()
