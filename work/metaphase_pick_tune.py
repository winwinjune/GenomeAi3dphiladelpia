"""Choose which detector candidates the site auto-fills on a metaphase photo (Claude, 2026-12-01).

Current rule: exactly two candidates above the checkpoint threshold for each number (+ chr22 second-score floor).
New rule: walk all candidates by score, keep at most two per number, skip any box overlapping one already kept
(IoU > 0.3, either number); auto-fill when both numbers got two and each kept box scores >= f x threshold, and
(optionally) the chr9 boxes are larger than the chr22 boxes. f and the size check are tuned on the VALIDATION sets
(normal + synthetic t(9;22)); the test sets are scored once with the chosen setting.

    python metaphase_pick_tune.py <weights.pt> [--test f size]
"""
import json
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"work"))
sys.path.insert(0, str(ROOT/"work/tvg-detector-package"))   # the package detect(), not work/detect_tvg_9_22.py
import torch
from detect_tvg_9_22 import detect
import karyo_detect_eval as K

TVG = Path(r"C:\chromosome_ai\tvg_stage2")
D = ROOT/"work/tvg_9_22_detector_data"
SY = ROOT/"work/tvg_synth_data"
VAL = {"normal": D/"validation_chr9_chr22_coco.json", "t922": SY/"validation_t922_coco.json"}
TEST = {"normal": D/"test_chr9_chr22_coco.json", "t922": SY/"test_t922_coco.json"}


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
        yield (p if p.is_absolute() else TVG/p), t


def cache(weights, sets):
    out = {}
    for name, coco in sets.items():
        rows = []
        for p, t in cases(coco):
            c = detect(Image.open(p).convert("RGB"), weights, include_below_threshold=True)
            rows.append(dict(truth=t, cands=c))
        out[name] = rows
    return out


def iou(p, q):
    return K.iou(p, q)


def area(b):
    return (b[2]-b[0])*(b[3]-b[1])


def pick(cands, thr, f, size_check, second_floor=None):
    kept = {"chr9": [], "chr22": []}
    for c in sorted(cands, key=lambda c: -c["score"]):
        n = c["chromosome"]
        if len(kept[n]) == 2 or c["score"] < f*thr[n]:
            continue
        if any(iou(c["box_xyxy"], k["box_xyxy"]) > .3 for v in kept.values() for k in v):
            continue
        kept[n].append(c)
    if any(len(v) != 2 for v in kept.values()):
        return None
    if second_floor is not None and kept["chr22"][1]["score"] < second_floor:
        return None
    if size_check and min(area(k["box_xyxy"]) for k in kept["chr9"]) < 1.1*max(area(k["box_xyxy"]) for k in kept["chr22"]) \
            and sum(area(k["box_xyxy"]) for k in kept["chr9"]) < 1.6*sum(area(k["box_xyxy"]) for k in kept["chr22"]):
        return None
    return {"9": [k["box_xyxy"] for k in kept["chr9"]], "22": [k["box_xyxy"] for k in kept["chr22"]]}


def current(cands, thr):
    import scope_ef_screening as S
    passing = {n: [c for c in cands if c["chromosome"] == n and c["score"] >= thr[n]] for n in ("chr9", "chr22")}
    if any(len(v) != 2 for v in passing.values()):
        return None
    rows22 = sorted((c for c in cands if c["chromosome"] == "chr22"), key=lambda c: -c["score"])
    if len(rows22) >= 2 and rows22[1]["score"] < S.CHR22_SECOND_MIN:
        return None
    return {"9": [c["box_xyxy"] for c in passing["chr9"]], "22": [c["box_xyxy"] for c in passing["chr22"]]}


def score(data, rule):
    res = {}
    for name, rows in data.items():
        cnt = {"correct": 0, "wrong": 0, "none": 0}
        for r in rows:
            cnt[K.judge(r["truth"], rule(r["cands"]))] += 1
        res[name] = cnt
    return res


def main():
    w = Path(sys.argv[1])
    thr = torch.load(w, map_location="cpu", weights_only=True)["score_thresholds"]
    if "--test" in sys.argv:
        i = sys.argv.index("--test")
        f, size = float(sys.argv[i+1]), sys.argv[i+2] == "1"
        data = cache(w, TEST)
        print("TEST current", score(data, lambda c: current(c, thr)))
        print(f"TEST new f={f} size={size}", score(data, lambda c: pick(c, thr, f, size)))
        return
    data = cache(w, VAL)
    base = score(data, lambda c: current(c, thr))
    print("VAL current", base)
    best = None
    for size in (False, True):
        for f in (.3, .4, .5, .6, .7, .8, .9, 1.0):
            s = score(data, lambda c: pick(c, thr, f, size))
            obj = sum(v["correct"]-2*v["wrong"] for v in s.values())
            print(f"VAL f={f:.1f} size={int(size)} {s} objective {obj}")
            if best is None or obj > best[0]:
                best = (obj, f, size)
    print("best on validation", best)


if __name__ == "__main__":
    main()
