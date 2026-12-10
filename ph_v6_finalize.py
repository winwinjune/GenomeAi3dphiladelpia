"""Freeze v6 = CNN v3 fine-tuned on ALL 112 used real cases + size v2 (Claude, 2026-11-28).

Model: exactly the ph_ft_dev recipe (start CNN v3; each step 32 real cases with v3 train-time render + flips and 32
synthetic TVG cases; AdamW lr 1e-4, wd 1e-4, 300 steps), now on all 112 cases, seed 0.
Threshold: score = logit(CNN v6, 8-view mean) + logit(size v2). The final model has seen every case, so its own
scores are in-sample and NOT used for the threshold. The threshold comes from the out-of-fold scores of
ph_ft_dev (outputs/ph_model_ft/ft_dev_20261128_132700.json, repeat-averaged): midpoint of the widest best-accuracy
interval (the v3 convention). In-sample scores of the final model are reported only as a sanity check.
Writes outputs/ph_model_v6/<ts>/{best.pt, frozen_decision.json, meta.json, in_sample.json} and v6_lock.json (SHAs)
for a later fresh held-out test.

    PH_PROFILE=v3 python ph_v6_finalize.py
"""
import hashlib
import json
import os
from datetime import datetime

import numpy as np
import torch

assert os.environ.get("PH_PROFILE") == "v3", "set PH_PROFILE=v3"
import ph_eval_v1 as E
import ph_ft_dev as FT
import ph_v3_dev as D
import ph_v4_dev as V4

ROOT = E.ROOT
OOF = ROOT/"outputs/ph_model_ft/ft_dev_20261128_132700.json"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def widest_best_interval(s, y):
    order = np.argsort(s)
    s, y = s[order], y[order]
    cand = (s[1:]+s[:-1])/2
    acc = np.array([((s > t) == y).mean() for t in cand])
    best = acc.max()
    runs, i = [], 0
    while i < len(cand):
        if acc[i] == best:
            j = i
            while j+1 < len(cand) and acc[j+1] == best:
                j += 1
            runs.append((s[i], s[j+1]))          # scores bounding the run of equally-best thresholds
            i = j+1
        else:
            i += 1
    lo, hi = max(runs, key=lambda r: r[1]-r[0])
    return float((lo+hi)/2), float(lo), float(hi), float(best)


def main():
    oof = json.loads(OOF.read_text(encoding="utf8"))["cases"]
    y = np.array([c["label"] for c in oof])
    s_oof = V4.lg([c["ft"] for c in oof])+V4.lg([c["s2"] for c in oof])
    thr, lo, hi, best = widest_best_interval(s_oof, y)
    print(f"threshold {thr:.3f} interval ({lo:.3f}, {hi:.3f}) oof accuracy {best:.4f}")

    cases = V4.features(ROOT/"outputs/ph_model_v4/features_111.json")
    rows = [r for r in D.dev_pool()+V4.fresh_rows() if r["pieces"] is not None]
    for r in rows:
        r.setdefault("set", "dev52")
    assert [(r["set"], r["id"]) for r in rows] == [(c["set"], c["id"]) for c in cases] == [(c["set"], c["id"]) for c in oof]
    dev = torch.device("cuda")
    net = FT.finetune(rows, seed=0, dev=dev)
    folder = ROOT/"outputs/ph_model_v6"/datetime.now().strftime("%Y%m%d_%H%M%S")
    folder.mkdir(parents=True)
    torch.save(dict(model=net.state_dict(), recipe="ph_ft_dev.finetune on all 112, seed 0"), folder/"best.pt")

    test = [dict(pieces=r["pieces"]) for r in rows]
    E.score_real(net, dev, test)
    s_in = V4.lg([t["prob"] for t in test])+V4.lg([c["s2"] for c in cases])
    (folder/"in_sample.json").write_text(json.dumps(dict(
        note="final model scored on its own training cases: sanity check only, not an accuracy estimate",
        summary=V4.summary(y, s_in > thr, s_in),
        cases=[dict(id=c["id"], label=c["label"], cnn=t["prob"], score=float(v)) for c, t, v in zip(cases, test, s_in)]),
        indent=1), encoding="utf8")
    decision = dict(
        frozen_at=datetime.now().isoformat(timespec="minutes"), model_id="ph_v6_ft_size",
        rule="score = logit(CNN v6 mean over 8 views) + logit(size v2 probability); call t(9;22) if score > threshold",
        cnn=f"{folder.relative_to(ROOT).as_posix()}/best.pt (CNN v3 fine-tuned on 112 real + synthetic, ph_ft_dev recipe)",
        size="ph_eval_v1.fit_size_model() (same as v3); probabilities clipped to [1e-4, 1-1e-4] before logit",
        threshold=round(thr, 3),
        threshold_source=(f"midpoint of the widest best-accuracy interval ({lo:.3f}, {hi:.3f}) of the OUT-OF-FOLD "
                          f"fine-tune+size scores on the 112 used cases ({OOF.relative_to(ROOT).as_posix()}); "
                          f"out-of-fold accuracy there {best:.4f}. The decision to choose the threshold this way was "
                          "made AFTER seeing the pre-set-threshold result (92.0%), so it is optimistic."),
        caveat=("final model is trained on 112 cases (fold models on ~90), so its score scale may differ slightly from "
                "the out-of-fold scores the threshold came from"),
        pieces="same as v3 (ph_holdout_masks / karyogram masks); inference views ph_eval_v1.views (PH_PROFILE=v3)",
        status="candidate: development only; a fresh held-out test never seen by any rule is required before any claim")
    (folder/"frozen_decision.json").write_text(json.dumps(decision, indent=1), encoding="utf8")
    (folder/"meta.json").write_text(json.dumps(dict(script="ph_v6_finalize.py", steps=FT.STEPS, lr=FT.LR,
                                                    batch=FT.BATCH, seed=0, n_real=len(rows),
                                                    start=str(FT.V3.relative_to(ROOT))), indent=1), encoding="utf8")
    lock = dict(locked_at=datetime.now().isoformat(timespec="seconds"), folder=folder.relative_to(ROOT).as_posix(),
                model=sha(folder/"best.pt"), decision=sha(folder/"frozen_decision.json"),
                mask_code=sha(ROOT/"work/ph_holdout_masks.py"), eval_code=sha(ROOT/"work/ph_eval_v1.py"))
    (ROOT/"outputs/ph_model_v6/v6_lock.json").write_text(json.dumps(lock, indent=1), encoding="utf8")
    print(json.dumps(decision, indent=1))
    print("in-sample (sanity)", json.dumps(V4.summary(y, s_in > thr, s_in)))
    print("saved", folder)


if __name__ == "__main__":
    main()
