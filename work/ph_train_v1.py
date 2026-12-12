"""Train a t(9;22) case classifier on synthetic exchanges of normal TVG chr9/chr22 (Claude, 2026-11-27).

Input: the 4-slot canvas from ph_synth_v1.render (9, 9, 22, 22). Output: P(reciprocal exchange).
Model: ResNet-18 (ImageNet weights from the local torch cache), grayscale replicated to 3 channels, input x2.
Selection: best synthetic-val AUC. Threshold fixed at 0.5 before any real image is scored.
No real published karyogram is used for training, selection or threshold.

    python ph_train_v1.py [--epochs 20]
"""
import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

import ph_synth_v1 as S

OUT = S.ROOT/("outputs/ph_model_v1" if S.PROFILE == "v1" else f"outputs/ph_model_{S.PROFILE}")


class SynthSet(torch.utils.data.Dataset):
    def __init__(self, split, per_case, seed, fixed=False, style=True):
        self.cases = S.load_bank(split)
        self.per_case, self.seed, self.fixed, self.style = per_case, seed, fixed, style
        self.epoch = 0

    def __len__(self):
        return len(self.cases)*self.per_case

    def __getitem__(self, i):
        key = (self.seed, i) if self.fixed else (self.seed, self.epoch, i)
        rng = np.random.default_rng(abs(hash(key)) % (2**63) if not self.fixed else self.seed*1_000_003+i)
        case = self.cases[i % len(self.cases)]
        label = (i // len(self.cases)) % 2
        pieces, _ = S.synth(case["pieces"], label, rng)
        img = S.render(pieces, rng, train=self.style)
        return torch.from_numpy(img.astype(np.float32)/255.)[None], torch.tensor(float(label))


class Net(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        m = torchvision.models.resnet18()
        if pretrained:
            m.load_state_dict(torch.load(Path(torch.hub.get_dir())/"checkpoints/resnet18-f37072fd.pth",
                                         map_location="cpu", weights_only=True))
        m.fc = nn.Linear(512, 1)
        self.m = m

    def forward(self, x):
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = (x-.45)/.25
        return self.m(x.repeat(1, 3, 1, 1))[:, 0]


def auc(y, p):
    y, p = np.asarray(y), np.asarray(p)
    pos, neg = p[y == 1], p[y == 0]
    if not len(pos) or not len(neg):
        return float("nan")
    return float((pos[:, None] > neg[None]).mean()+.5*(pos[:, None] == neg[None]).mean())


@torch.no_grad()
def predict(net, loader, dev):
    net.eval()
    ys, ps = [], []
    for x, y in loader:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ps.append(torch.sigmoid(net(x.to(dev)).float()).cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(ps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--per_case", type=int, default=8)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    torch.manual_seed(0)
    dev = torch.device("cuda")
    train = SynthSet("train", a.per_case, seed=1)
    val = SynthSet("val", 8, seed=2, fixed=True)
    tl = torch.utils.data.DataLoader(train, 64, shuffle=True, num_workers=a.workers, persistent_workers=False,
                                     drop_last=True)
    vl = torch.utils.data.DataLoader(val, 128, num_workers=a.workers)
    net = Net().to(dev)
    opt = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=a.epochs*len(tl), pct_start=.15)
    folder = OUT/datetime.now().strftime("%Y%m%d_%H%M%S")
    folder.mkdir(parents=True)
    history, best = [], -1
    for ep in range(a.epochs):
        train.epoch = ep
        net.train()
        t0, losses = time.time(), []
        for x, y in tl:
            x, y = x.to(dev, non_blocking=True), y.to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = F.binary_cross_entropy_with_logits(net(x).float(), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())
        y, p = predict(net, vl, dev)
        row = dict(epoch=ep, loss=float(np.mean(losses)), val_auc=auc(y, p), val_acc=float(((p > .5) == y).mean()),
                   seconds=round(time.time()-t0, 1))
        history.append(row)
        print(json.dumps(row), flush=True)
        if row["val_auc"] > best:
            best = row["val_auc"]
            torch.save(dict(model=net.state_dict(), epoch=ep, val=row), folder/"best.pt")
    torch.save(dict(model=net.state_dict(), epoch=ep), folder/"last.pt")
    meta = dict(script="ph_train_v1.py", profile=S.PROFILE, straight=S.STRAIGHT, data="data_external/tvg_full/pieces (straight cases)",
                n_train_cases=len(train.cases), n_val_cases=len(val.cases), args=vars(a),
                cut9_tip=S.CUT9_TIP, cut22_keep=S.CUT22_KEEP, threshold=0.5, history=history)
    (folder/"meta.json").write_text(json.dumps(meta, indent=1), encoding="utf8")
    print("saved", folder)


if __name__ == "__main__":
    main()
