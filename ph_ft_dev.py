"""Real-photo fine-tuning of CNN v3 + image-quality hold rule, cross-validated on the 112 used cases (Claude, 2026-11-28).
Development numbers only: every case was already scored by an earlier rule.

Fine-tune (all settings fixed before any score was seen):
  start   CNN v3 (outputs/ph_model_v3/20261127_213000/best.pt)
  data    each step = 32 real training-fold cases (v3 train-time render: random order/rotation/scale/style/mask error,
          random vertical/horizontal flips) + 32 synthetic TVG cases (SynthSet, keeps the synthetic skill)
  optim   AdamW lr 1e-4, wd 1e-4, 300 steps, bf16, seed per fold
  test    held-out fold scored with the same 8 fixed views as the frozen engine (E.score_real)
  CV      stratified 5-fold x 3 repeats; a case's score = mean over repeats
Reported: fine-tuned CNN alone (thr 0.5) and logit(ft)+logit(size v2) (AUC; call at thr 0, i.e. both parts agree on
average); v3 frozen rule as reference.

Quality hold (fixed before scoring): mean native chr9 length (S._length) < 25 px -> "held" (not scored). 25 px is the
minimum already used for the figure bank (ph_figbank_v1). Reported both with and without the hold.

    PH_PROFILE=v3 python ph_ft_dev.py
"""
import json
import os
from datetime import datetime

import numpy as np
import torch
import torch.nn.functional as Fn

assert os.environ.get("PH_PROFILE") == "v3", "set PH_PROFILE=v3"
import ph_eval_v1 as E
import ph_synth_v1 as S
import ph_v3_dev as D
import ph_v4_dev as V4
from ph_train_v1 import Net, SynthSet

ROOT = E.ROOT
V3 = ROOT/"outputs/ph_model_v3/20261127_213000"
OUT = ROOT/"outputs/ph_model_ft"
THR_V3 = -5.55
MIN_L9 = 25
STEPS, LR, BATCH = 300, 1e-4, 32


class RealSet(torch.utils.data.Dataset):
    def __init__(self, rows, n, seed):
        self.rows, self.n, self.seed = rows, n, seed

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        rng = np.random.default_rng(self.seed*1_000_003+i)
        r = self.rows[i % len(self.rows)]
        ps = list(r["pieces"])
        if rng.random() < .5:
            ps = [(g[::-1], m[::-1]) for g, m in ps]
        if rng.random() < .5:
            ps = [(g[:, ::-1], m[:, ::-1]) for g, m in ps]
        img = S.render(ps, rng, train=True)
        return torch.from_numpy(img.astype(np.float32)/255.)[None], torch.tensor(float(r["label"]))


def finetune(train_rows, seed, dev):
    torch.manual_seed(seed)
    net = Net(pretrained=False).to(dev)
    net.load_state_dict(torch.load(V3/"best.pt", map_location="cpu", weights_only=True)["model"])
    real = torch.utils.data.DataLoader(RealSet(train_rows, STEPS*BATCH, seed), BATCH, shuffle=False, num_workers=3,
                                       drop_last=True)
    syn_set = SynthSet("train", 8, seed=1000+seed)
    syn = torch.utils.data.DataLoader(syn_set, BATCH, shuffle=True, num_workers=3, drop_last=True)
    opt = torch.optim.AdamW(net.parameters(), LR, weight_decay=1e-4)
    net.train()
    syn_it = iter(syn)
    for step, (xr, yr) in enumerate(real):
        try:
            xs, ys = next(syn_it)
        except StopIteration:
            syn_it = iter(syn); xs, ys = next(syn_it)
        x, y = torch.cat([xr, xs]).to(dev), torch.cat([yr, ys]).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = Fn.binary_cross_entropy_with_logits(net(x).float(), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return net


def main():
    from sklearn.model_selection import StratifiedKFold
    OUT.mkdir(parents=True, exist_ok=True)
    cases = V4.features(ROOT/"outputs/ph_model_v4/features_111.json")
    rows = [r for r in D.dev_pool()+V4.fresh_rows() if r["pieces"] is not None]
    for r in rows:
        r.setdefault("set", "dev52")
    assert [(r["set"], r["id"]) for r in rows] == [(c["set"], c["id"]) for c in cases]
    y = np.array([c["label"] for c in cases])
    l9 = np.array([float(np.mean([S._length(p) for p in r["pieces"][:2]])) for r in rows])
    held = l9 < MIN_L9
    dev = torch.device("cuda")
    reps = 3
    P = np.zeros((reps, len(y)))
    for rep in range(reps):
        for k, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=rep).split(y, y)):
            net = finetune([rows[i] for i in tr], seed=rep*10+k, dev=dev)
            test = [dict(pieces=rows[i]["pieces"]) for i in te]
            E.score_real(net, dev, test)
            P[rep, te] = [t["prob"] for t in test]
            print(f"rep {rep} fold {k} acc {((P[rep, te] > .5) == y[te]).mean():.3f}", flush=True)
    pft = P.mean(0)
    Lft, L3, LS = V4.lg(pft), V4.lg([c["c3"] for c in cases]), V4.lg([c["s2"] for c in cases])
    sum3, sumft = L3+LS, Lft+LS
    rep_acc = [float(((P[r] > .5) == y).mean()) for r in range(reps)]

    def block(mask):
        yy = y[mask]
        return dict(n=int(mask.sum()),
                    v3_frozen=V4.summary(yy, sum3[mask] > THR_V3, sum3[mask]),
                    ft_cnn_thr05=V4.summary(yy, pft[mask] > .5, pft[mask]),
                    ft_plus_size_thr0=V4.summary(yy, sumft[mask] > 0, sumft[mask]),
                    auc_cnn=dict(v3=E.auc(yy, L3[mask]), ft=E.auc(yy, Lft[mask])))
    res = dict(run_at=datetime.now().isoformat(timespec="seconds"), settings=dict(steps=STEPS, lr=LR, batch=BATCH,
               reps=reps, folds=5, min_l9=MIN_L9), ft_cnn_acc_per_repeat=rep_acc,
               all_cases=block(np.ones(len(y), bool)),
               quality_hold=dict(held=[dict(id=rows[i]["id"], label=int(y[i]), l9=round(float(l9[i]), 1))
                                       for i in np.where(held)[0]], scored=block(~held)),
               cases=[dict(set=c["set"], id=c["id"], label=c["label"], l9=float(a), c3=c["c3"], ft=float(p),
                           s2=c["s2"], ft_repeats=P[:, i].tolist())
                      for i, (c, a, p) in enumerate(zip(cases, l9, pft))])
    path = OUT/f"ft_dev_{datetime.now():%Y%m%d_%H%M%S}.json"
    path.write_text(json.dumps(res, indent=1), encoding="utf8")
    print(json.dumps({k: v for k, v in res.items() if k != "cases"}, indent=1))
    for i in np.argsort(-np.abs(pft-.5))[::-1][:10]:
        print("closest", y[i], round(float(pft[i]), 3), round(float(l9[i]), 1), rows[i]["id"])
    print("saved", path)


if __name__ == "__main__":
    main()
