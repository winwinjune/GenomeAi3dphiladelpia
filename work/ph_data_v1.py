"""Full-TVG chr9/chr22 piece bank for synthetic t(9;22) training (Claude, 2026-11-27).

Source: Tseng et al. 2023 Sci Data (doi 10.1038/s41597-023-02003-7), Kaggle mirror archive (CC BY-SA 4.0),
downloaded to data_external/tvg_full. 5,000 metaphase images with 24-class boxes.

Split rules (fixed before any training):
- only images listed in normal.csv with exactly 2 chr9 (C9) and 2 chr22 (G22) boxes;
- official test.txt -> "test"; official train.txt -> "train"/"val" by sha256(filename) (10 % val);
- images in the old philadelphia validation/test manifests are excluded from everything
  (the old TVG test split is not used without user approval).

    python ph_data_v1.py            # writes data_external/tvg_full/pieces/<split>/<name>.npz + index.json
"""
import hashlib
import json
import sys
import xml.etree.ElementTree as ET
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/"data_external/tvg_full/Data"
OUT = ROOT/"data_external/tvg_full/pieces"
OLD = Path(r"C:/chromosome_ai/philadelphia_data/manifests")


def boxes(xml_path):
    out = {"9": [], "22": []}
    for o in ET.parse(xml_path).iter("object"):
        n = {"C9": "9", "G22": "22"}.get(o.find("name").text)
        if n:
            b = o.find("bndbox")
            out[n].append([float(b.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax")])
    return out


def plan():
    import pandas as pd
    normal = set(pd.read_csv(DATA/"normal.csv")["filename"])
    test = {l.strip().split("/")[-1].split("\\")[-1] for l in (DATA/"test.txt").read_text().split() if l.strip()}
    old = set()
    for s in ("validation", "test"):
        old |= set(pd.read_csv(OLD/f"normal_chr9_chr22_{s}_v1.csv", encoding="utf-8-sig")["source_image"])
    rows, skipped = [], {"not_normal": 0, "box_count": 0, "old_holdout": 0}
    for img in sorted((DATA/"24_chromosomes_object/JEPG").glob("*.jpg")):
        name = img.name
        if name not in normal:
            skipped["not_normal"] += 1
            continue
        if name in old:
            skipped["old_holdout"] += 1
            continue
        b = boxes(DATA/"24_chromosomes_object/annotations"/(img.stem+".xml"))
        if len(b["9"]) != 2 or len(b["22"]) != 2:
            skipped["box_count"] += 1
            continue
        if name in test or img.stem in test:
            split = "test"
        else:
            split = "val" if hashlib.sha256(name.encode()).digest()[0] < 26 else "train"
        rows.append(dict(name=name, path=str(img), split=split, boxes=b))
    return rows, skipped


_PRED = None


def extract(row):
    """Per chromosome: clean threshold isolation first (synthetic_pair_v2.prepare); if a neighbour touches,
    the box-conditioned TVG U-Net mask (same model as the site) with relaxed geometry rules.
    Bent chromosomes are kept (flag recorded). Returns (name, {key: method|reason})."""
    global _PRED
    from PIL import Image
    sys.path.insert(0, str(ROOT/"work"))
    import review_reference_masks_v8 as review
    from compare_segmented_translocation_v3 import upright_mask
    from synthetic_pair_v2 import prepare
    if _PRED is None:
        _, _, segmentation = review.context(review.DEFAULT_AUDIT)
        _PRED = review.Predictor(segmentation)
    target = OUT/row["split"]/(Path(row["name"]).stem+".npz")
    if target.exists():
        with np.load(target) as f:
            return row["name"], json.loads(str(f["status"]))
    with Image.open(row["path"]) as s:
        photo = s.convert("RGB")
    arrays, status = {}, {}
    for n in ("9", "22"):
        for i, box in enumerate(row["boxes"][n]):
            key = f"{n}_{i}"
            piece, reason = prepare(photo, box)
            method = "threshold"
            if piece is None:
                method = "unet"
                try:
                    res = _PRED.predict(photo, box)
                except (IndexError, ValueError):
                    status[key] = "trace_failed"
                    continue
                r = res["record"]
                bad = ("small_mask" in r["flags"] or "crop_edge" in r["flags"] or r["inside_fraction"] < .65
                       or min(r["span_x"], r["span_y"]) < .5)
                if bad:
                    status[key] = "unet_rejected"
                    continue
                piece = upright_mask(res["old"]["gray"], res["selected"])
                if "branch_review" in r["flags"]:
                    method = "unet_bent"
            if piece is None:
                status[key] = "upright_failed"
                continue
            arrays["g"+key] = np.asarray(piece["gray"]).clip(0, 255).astype(np.uint8)
            arrays["m"+key] = piece["mask"]
            status[key] = method
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, status=json.dumps(status), **arrays)
    return row["name"], status


def ok(status, n):
    return all(status.get(f"{n}_{i}") in ("threshold", "unet", "unet_bent") for i in (0, 1))


def main():
    rows, skipped = plan()
    results = {}
    for k, r in enumerate(rows):
        results.update([extract(r)])
        if k % 500 == 0:
            print(k, len(rows), flush=True)
    index = [dict(name=r["name"], split=r["split"], file=f"{r['split']}/{Path(r['name']).stem}.npz",
                  pair9=ok(results[r["name"]], "9"), pair22=ok(results[r["name"]], "22"), status=results[r["name"]])
             for r in rows]
    reasons = {}
    for st in results.values():
        for v in st.values():
            reasons[v] = reasons.get(v, 0)+1
    summary = dict(skipped_before_extraction=skipped, extraction=reasons,
                   per_split={s: dict(both=sum(r["split"] == s and r["pair9"] and r["pair22"] for r in index),
                                     pair9=sum(r["split"] == s and r["pair9"] for r in index),
                                     pair22=sum(r["split"] == s and r["pair22"] for r in index)) for s in ("train", "val", "test")})
    (OUT/"index.json").write_text(json.dumps(dict(summary=summary, items=index), indent=1), encoding="utf8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
