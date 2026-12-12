"""Full-TVG training set for detector v5 (Claude, 2026-12-01): every normal TVG metaphase with exactly two C9 and two
G22 boxes, minus the detector validation/test photos AND every photo sharing their case prefix (file stem without the
last digit = same case, several cells), so v5 is scored on the same untouched validation/test as v1-v4.
Writes work/tvg_9_22_detector_data/train_full_chr9_chr22_coco.json (absolute image paths).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"work"))
import pandas as pd
from PIL import Image
from ph_data_v1 import boxes

DATA = ROOT/"data_external/tvg_full/Data"
LAB = ROOT/"work/tvg_9_22_detector_data"


def main():
    held = set()
    for s in ("validation", "test"):
        d = json.loads((LAB/f"{s}_chr9_chr22_coco.json").read_text(encoding="utf8"))
        held |= {Path(r["file_name"]).stem for r in d["images"]}
    held_case = {h[:-1] for h in held}
    normal = set(pd.read_csv(DATA/"normal.csv")["filename"])
    images, anns, skip = [], [], {"held": 0, "held_case": 0, "box_count": 0, "not_normal": 0}
    for img in sorted((DATA/"24_chromosomes_object/JEPG").glob("*.jpg")):
        if img.name not in normal:
            skip["not_normal"] += 1; continue
        if img.stem in held:
            skip["held"] += 1; continue
        if img.stem[:-1] in held_case:
            skip["held_case"] += 1; continue
        b = boxes(DATA/"24_chromosomes_object/annotations"/(img.stem+".xml"))
        if len(b["9"]) != 2 or len(b["22"]) != 2:
            skip["box_count"] += 1; continue
        with Image.open(img) as im:
            w, h = im.size
        iid = len(images)+1
        images.append(dict(id=iid, file_name=str(img), width=w, height=h))
        for n, cat in (("9", 1), ("22", 2)):
            for x1, y1, x2, y2 in b[n]:
                x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
                anns.append(dict(id=len(anns)+1, image_id=iid, category_id=cat, bbox=[x1, y1, x2-x1, y2-y1],
                                 area=(x2-x1)*(y2-y1), iscrowd=0))
    cats = json.loads((LAB/"train_chr9_chr22_coco.json").read_text(encoding="utf8"))["categories"]
    (LAB/"train_full_chr9_chr22_coco.json").write_text(json.dumps(dict(images=images, annotations=anns, categories=cats)),
                                                       encoding="utf8")
    print(len(images), "train images", skip)


if __name__ == "__main__":
    main()
