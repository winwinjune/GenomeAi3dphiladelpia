"""Evaluate a ph_train_v1 model: synthetic TVG test split + real published karyograms (Claude, 2026-11-27).

Real sets (none used for training, model selection or the 0.5 threshold):
  panels13   13 development panels, reviewed masks (9 positive, 4 normal)
  afip       AFIP_t9_22 (Wikimedia), boxes from reference_crops_v1.csv, karyogram masks
  external   PMC v2 items (8 positive, 7 normal), pair regions -> split_pair, karyogram masks
Real-case score = mean probability over a fixed set of 8 test-time views (homologue order x flips).

    python ph_eval_v1.py <model_folder>
"""
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import ph_synth_v1 as S
from ph_train_v1 import Net, SynthSet, auc, predict

ROOT = S.ROOT


def views(pieces):
    """8 fixed views: both pair orders x vertical flips of all pieces; eval render (native scale, no style)."""
    out = []
    for order in ([0, 1, 2, 3], [1, 0, 3, 2]):
        for flip in (False, True):
            for jitter in (False, True):
                ps = [pieces[k] for k in order]
                if flip:
                    ps = [(g[::-1], m[::-1]) for g, m in ps]
                if jitter:
                    ps = [(g[:, ::-1], m[:, ::-1]) for g, m in ps]
                out.append(S.render(ps, np.random.default_rng(0), train=False))
    return out


def piece_from(p):
    return (np.asarray(p["gray"], np.float32), np.asarray(p["mask"], bool))


def real_cases():
    sys.path.insert(0, str(ROOT/"work"))
    import json as _j
    import canvas_scale_probe_v31 as cs
    import input_quality_v29 as iq
    import scope_ef_screening as s
    import karyogram_detect_v1 as kd
    rows = []
    comp = {r["source"]: r for r in _j.loads(iq.COMPARISON.read_text(encoding="utf8"))["rows"]}
    for src, e in cs._pieces().items():
        rows.append(dict(set="panels13", id=src, label=int(comp[src]["expected_panel_label"]),
                         pieces=[piece_from(p) for p in e["pieces"]]))
    dummy = object()
    # AFIP
    import pandas as pd
    ref = pd.read_csv(r"C:/chromosome_ai/philadelphia_data/manifests/reference_crops_v1.csv", encoding="utf-8-sig")
    afip = ref[ref["source_id"] == "AFIP_t9_22"]
    if len(afip):
        photo = Image.open(r"C:/chromosome_ai/philadelphia_data/reference_images/AFIP_t9_22.jpg").convert("RGB")
        boxes = {"9": [], "22": []}
        for _, r in afip.iterrows():
            boxes[str(r["chromosome"]).replace("chr", "")].append([float(v) for v in json.loads(r["box_xyxy"])])
        pieces, _ = s.auto_pieces(photo, boxes, dummy, arm="karyogram")
        rows.append(dict(set="afip", id="AFIP_t9_22", label=1, pieces=[piece_from(p) for p in pieces] if pieces else None))
    # external PMC v2
    base = ROOT/"outputs/external_validation_v1"
    man = json.loads((base/"manifest.json").read_text(encoding="utf8"))
    for item in man["items"]:
        if item.get("exclude"):
            continue
        photo = Image.open(base/item["file"]).convert("RGB")
        if item.get("crop"):
            photo = photo.crop(tuple(item["crop"]))
        det = kd.detect(photo)          # same box order as external_validation_v1 (SPLIT v2)
        boxes = det["boxes"] or None
        if not boxes and item.get("pair_regions"):
            boxes = {}
            for n in ("9", "22"):
                res, _ = s.split_pair(photo, item["pair_regions"][n])
                if res is None:
                    boxes = None
                    break
                boxes[n] = res["boxes"]
        pieces = None
        if boxes:
            pieces, _ = s.auto_pieces(photo, boxes, dummy, arm="karyogram")
        rows.append(dict(set="external", id=item["id"], label=1 if item["label"] == "t922_positive" else 0,
                         pieces=[piece_from(p) for p in pieces] if pieces else None))
    return rows


def size_features(pieces):
    """Area ratio smaller/larger for the chr22 pair and the chr9 pair (scale-free)."""
    a = [float(m.sum()) for _, m in pieces]
    return [min(a[2], a[3])/max(a[2], a[3]), min(a[0], a[1])/max(a[0], a[1])]


def fit_size_model(seed=5, per_case=6):
    """Logistic model on [r22, r9] fitted on synthetic TRAIN exchanges only (no real image)."""
    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(seed)
    X, y = [], []
    for c in S.load_bank("train"):
        for k in range(per_case):
            label = k % 2
            pieces, _ = S.synth(c["pieces"], label, rng)
            X.append(size_features(pieces))
            y.append(label)
    return LogisticRegression().fit(np.array(X), np.array(y))


# Combination fixed before scoring real images (2026-11-27): plain mean of CNN and size-model probabilities.
def combine(p_cnn, p_size):
    return (p_cnn+p_size)/2


@torch.no_grad()
def score_real(net, dev, rows):
    net.eval()
    for r in rows:
        if r["pieces"] is None:
            r["prob"] = None
            continue
        x = torch.from_numpy(np.stack(views(r["pieces"])).astype(np.float32)/255.)[:, None].to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = torch.sigmoid(net(x).float()).cpu().numpy()
        r["prob"], r["view_probs"] = float(p.mean()), [round(float(v), 4) for v in p]
    return rows


def metrics(y, p, thr=.5):
    y, p = np.asarray(y), np.asarray(p)
    tp, tn = int(((p > thr) & (y == 1)).sum()), int(((p <= thr) & (y == 0)).sum())
    return dict(n=len(y), pos=int(y.sum()), neg=int((y == 0).sum()), acc=float(((p > thr) == y).mean()),
                sensitivity=tp/max(1, int(y.sum())), specificity=tn/max(1, int((y == 0).sum())), auc=auc(y, p))


def main(folder):
    folder = Path(folder)
    dev = torch.device("cuda")
    net = Net(pretrained=False).to(dev)
    net.load_state_dict(torch.load(folder/"best.pt", map_location="cpu", weights_only=True)["model"])
    test = SynthSet("test", 4, seed=3, fixed=True)
    y, p = predict(net, torch.utils.data.DataLoader(test, 128, num_workers=4), dev)
    clean = SynthSet("test", 2, seed=4, fixed=True, style=False)
    yc, pc = predict(net, torch.utils.data.DataLoader(clean, 128, num_workers=4), dev)
    rows = score_real(net, dev, real_cases())
    size = fit_size_model()
    for r in rows:
        if r["prob"] is not None:
            r["cnn_prob"] = r["prob"]
            r["size_prob"] = float(size.predict_proba([size_features(r["pieces"])])[0, 1])
            r["combined_prob"] = combine(r["cnn_prob"], r["size_prob"])
    scored = [r for r in rows if r["prob"] is not None]
    extra = {k: metrics([r["label"] for r in scored], [r[k] for r in scored]) for k in ("size_prob", "combined_prob")}
    report = dict(model=str(folder), threshold=.5,
                  synthetic_test_styled=metrics(y, p), synthetic_test_clean=metrics(yc, pc),
                  real_all=metrics([r["label"] for r in scored], [r["prob"] for r in scored]),
                  real_by_set={k: metrics([r["label"] for r in scored if r["set"] == k],
                                          [r["prob"] for r in scored if r["set"] == k])
                               for k in sorted({r["set"] for r in scored})},
                  real_size_only=extra["size_prob"], real_combined=extra["combined_prob"],
                  size_model=dict(coef=size.coef_.tolist(), intercept=size.intercept_.tolist()),
                  unscorable=[r["id"] for r in rows if r["prob"] is None],
                  cases=[dict(set=r["set"], id=r["id"], label=r["label"], prob=r["prob"],
                              size_prob=r.get("size_prob"), combined_prob=r.get("combined_prob"),
                              view_probs=r.get("view_probs")) for r in rows])
    out = folder/f"eval_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps(report, indent=1), encoding="utf8")
    print(json.dumps({k: v for k, v in report.items() if k != "cases"}, indent=1))
    for r in report["cases"]:
        f = lambda v: "  -  " if v is None else f"{v:.3f}"
        print(f"{r['set']:9s} {r['label']} cnn {f(r['prob'])} size {f(r['size_prob'])} comb {f(r['combined_prob'])}  {r['id']}")
    return report


if __name__ == "__main__":
    main(sys.argv[1])
