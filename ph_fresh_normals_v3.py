"""Fresh normal held-out candidates for round 3 (Claude, 2026-11-27). No scoring here.

Takes normal-karyotype figures from collect_karyotype_normals_v2 (candidates_normal.json) that were never reviewed
or used (not in external_dataset_v2/review_decisions.json, not in its holdout manifest, sha256 not seen before),
runs the automatic layout finder (karyogram_detect_v1.detect, unchanged) and writes crops of every candidate
chr9/chr22 box set for visual confirmation. Confirmation is by eye only (right chromosomes, not overlapping);
no model score is looked at before the round-3 rule is frozen.

    python ph_fresh_normals_v3.py
"""
import hashlib
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"work"))
import karyogram_detect_v1 as kd

SRC = ROOT/"outputs/external_dataset_v2"
OUT = ROOT/"outputs/external_dataset_v3"


def main():
    OUT.mkdir(exist_ok=True)
    cands = json.loads((SRC/"candidates_normal.json").read_text(encoding="utf8"))
    dec = json.loads((SRC/"review_decisions.json").read_text(encoding="utf8"))
    used_files = {Path(x["file"]).stem for x in dec["include"]} | {Path(k).stem for k in dec["exclude"]}
    used_sha = set()
    for x in json.loads((SRC/"candidates.json").read_text(encoding="utf8")):
        if x.get("sha256"):
            used_sha.add(x["sha256"])
    rows, tiles = [], []
    for c in cands:
        if c["status"] != "downloaded":
            continue
        stem = Path(c["file"]).stem
        if any(stem == u or u.startswith(stem+"_") for u in used_files) or c.get("sha256") in used_sha:
            rows.append(dict(file=c["file"], status="skip_used"))
            continue
        photo = Image.open(SRC/c["file"]).convert("RGB")
        try:
            det = kd.detect(photo)
        except Exception as e:                      # noqa: BLE001 - record and continue
            rows.append(dict(file=c["file"], status="detect_error", reason=repr(e)))
            continue
        rows.append(dict(file=c["file"], pmcid=c["pmcid"], status=det["status"], reason=det["reason"],
                         layout=det["layout"], candidates=det["candidates"]))
        for k, b in enumerate(det["candidates"]):
            crops = []
            for n, col in (("9", (255, 0, 0)), ("22", (0, 0, 255))):
                for bx in b[n]:
                    pad = 6
                    cr = photo.crop((bx[0]-pad, bx[1]-pad, bx[2]+pad, bx[3]+pad))
                    f = max(1, round(90/max(1, cr.height)))
                    crops.append(cr.resize((cr.width*f, cr.height*f), Image.Resampling.NEAREST))
            w = sum(x.width for x in crops)+8*len(crops)+260
            h = max(x.height for x in crops)+4
            t = Image.new("RGB", (w, h), "white")
            ImageDraw.Draw(t).text((2, 2), f"{stem[:34]} #{k}", fill=(0, 0, 0))
            x = 260
            for cr in crops:
                t.paste(cr, (x, 2)); x += cr.width+8
            tiles.append(t)
    (OUT/"fresh_normal_detect.json").write_text(json.dumps(rows, indent=1), encoding="utf8")
    if tiles:
        W = max(t.width for t in tiles); H = sum(t.height for t in tiles)
        sheet = Image.new("RGB", (W, H), (200, 200, 200)); y = 0
        for t in tiles:
            sheet.paste(t, (0, y)); y += t.height
        sheet.save(OUT/"fresh_normal_detect_sheet.png")
    from collections import Counter
    print(Counter(r["status"] for r in rows), "tiles", len(tiles))


if __name__ == "__main__":
    main()
