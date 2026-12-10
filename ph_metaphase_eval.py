"""Does the frozen v6 t(9;22) rule work on METAPHASE photos? (Claude, 2026-12-01). Exploratory: every positive is
synthetic. Sets (TVG detector validation/test images, none used to train the CNN or fit its threshold):
  normal  - real TVG normal metaphases
  sham    - same images, one chr9 and one chr22 cut and rejoined to THEMSELVES (seam/paste artefacts, no exchange)
  t922    - same images, one chr9 and one chr22 replaced by der(9)/der(22)
Boxes: 'hand' = the TVG labels (judgment alone) and 'auto' = detector v4 via scope_ef_screening.detect_boxes
(end to end; photos the site would not auto-fill count as not scored).
Threshold: the frozen karyogram v6 threshold is reported as is; a metaphase threshold is chosen on VALIDATION only
(midpoint of the widest best-accuracy interval, positives = t922, negatives = normal + sham) and applied to test once.

    python ph_metaphase_eval.py validation      # then:  python ph_metaphase_eval.py test <threshold>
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
import karyo_detect_eval as K
import ph_metaphase_pieces as MP
import scope_ph_v6 as V6

TVG = Path(r"C:\chromosome_ai\tvg_stage2")
D, SY = ROOT/"work/tvg_9_22_detector_data", ROOT/"work/tvg_synth_data"
SETS = {"validation": {"normal": D/"validation_chr9_chr22_coco.json", "sham": SY/"validation_sham_t922_coco.json",
                       "t922": SY/"validation_t922_coco.json"},
        "test": {"normal": D/"test_chr9_chr22_coco.json", "sham": SY/"test_sham_t922_coco.json",
                 "t922": SY/"test_t922_coco.json"}}
OUT = ROOT/"outputs/ph_metaphase_eval"


def cases(coco):
    d = json.loads(Path(coco).read_text(encoding="utf8"))
    by = {}
    for a in d["annotations"]:
        by.setdefault(a["image_id"], []).append(a)
    for r in d["images"]:
        t = {"9": [], "22": []}
        for a in by[r["id"]]:
            x, y, w, h = a["bbox"]
            t["9" if a["category_id"] == 1 else "22"].append([x, y, x+w, y+h])
        p = Path(r["file_name"])
        yield Path(r["file_name"]).name, (p if p.is_absolute() else TVG/p), t


def run(split):
    import scope_ef_screening as S
    eng = V6.engine()
    rows = []
    for kind, coco in SETS[split].items():
        for name, path, truth in cases(coco):
            photo = Image.open(path).convert("RGB")
            auto = S.detect_boxes(photo, "metaphase")["boxes"]
            row = dict(set=kind, id=name, label=int(kind == "t922"), auto_found=auto is not None,
                       auto_correct=K.judge(truth, auto) == "correct" if auto else False)
            for tag, boxes in (("hand", truth), ("auto", auto)):
                if boxes is None:
                    continue
                pcs, st = MP.pieces(photo, boxes)
                if pcs is None:
                    row[tag] = dict(scored=False, status=st)
                    continue
                cnn, size, s = eng.score(pcs)
                row[tag] = dict(scored=True, cnn=cnn, size=size, score=s)
            rows.append(row)
            print(kind, name, {k: round(row[k]["score"], 2) for k in ("hand", "auto") if row.get(k, {}).get("scored")}, flush=True)
    return rows, eng.threshold


def widest(scores, labels):
    s, y = np.asarray(scores), np.asarray(labels)
    o = np.argsort(s); s, y = s[o], y[o]
    cand = (s[1:]+s[:-1])/2
    acc = np.array([((s > t) == y).mean() for t in cand])
    best = acc.max(); runs, i = [], 0
    while i < len(cand):
        if acc[i] == best:
            j = i
            while j+1 < len(cand) and acc[j+1] == best:
                j += 1
            runs.append((s[i], s[j+1])); i = j+1
        else:
            i += 1
    lo, hi = max(runs, key=lambda r: r[1]-r[0])
    return float((lo+hi)/2), float(best)


def summary(rows, tag, thr):
    out = {}
    for kind in ("normal", "sham", "t922"):
        r = [x for x in rows if x["set"] == kind]
        sc = [x[tag]["score"] for x in r if x.get(tag, {}).get("scored")]
        out[kind] = dict(n=len(r), scored=len(sc), called_suspected=int(sum(v > thr for v in sc)),
                         median_score=round(float(np.median(sc)), 2) if sc else None)
    pos = out["t922"]; neg = [out["normal"], out["sham"]]
    out["sensitivity"] = round(pos["called_suspected"]/max(pos["scored"], 1), 3)
    out["specificity_normal"] = round(1-out["normal"]["called_suspected"]/max(out["normal"]["scored"], 1), 3)
    out["specificity_sham"] = round(1-out["sham"]["called_suspected"]/max(out["sham"]["scored"], 1), 3)
    sc = [(x[tag]["score"], x["label"]) for x in rows if x.get(tag, {}).get("scored")]
    out["auc_vs_normal"] = auc([v for v, l in sc if l == 1], [x[tag]["score"] for x in rows if x["set"] == "normal" and x.get(tag, {}).get("scored")])
    out["auc_vs_sham"] = auc([v for v, l in sc if l == 1], [x[tag]["score"] for x in rows if x["set"] == "sham" and x.get(tag, {}).get("scored")])
    return out


def auc(pos, neg):
    if not pos or not neg:
        return None
    p, n = np.asarray(pos)[:, None], np.asarray(neg)[None, :]
    return round(float(((p > n)+.5*(p == n)).mean()), 4)


def main():
    split = sys.argv[1]
    OUT.mkdir(parents=True, exist_ok=True)
    rows, thr6 = run(split)
    res = dict(split=split, v6_threshold=thr6)
    if split == "validation":
        sc = [(x["hand"]["score"], x["label"]) for x in rows if x.get("hand", {}).get("scored")]
        mthr, acc = widest([v for v, _ in sc], [l for _, l in sc])
        res["metaphase_threshold"] = round(mthr, 3)
        res["metaphase_threshold_val_accuracy"] = acc
    else:
        mthr = float(sys.argv[2])
        res["metaphase_threshold"] = mthr
    for tag in ("hand", "auto"):
        res[tag] = dict(frozen_v6=summary(rows, tag, thr6), metaphase=summary(rows, tag, mthr))
    res["auto_fill"] = {k: dict(found=sum(x["auto_found"] for x in rows if x["set"] == k),
                                correct=sum(x["auto_correct"] for x in rows if x["set"] == k),
                                n=sum(1 for x in rows if x["set"] == k)) for k in ("normal", "sham", "t922")}
    res["rows"] = rows
    (OUT/f"{split}.json").write_text(json.dumps(res, indent=1), encoding="utf8")
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    main()
