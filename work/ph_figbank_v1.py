"""Figure-style normal piece bank for v5 synthetic training (Claude, 2026-11-28).

Normal karyogram figures downloaded by collect_karyotype_normals_v2 (external_dataset_v2/candidates_normal.json) and
collect_karyotype_figures_v4 (external_dataset_v5/candidates.json, kind=normal) and v6 (external_dataset_v7).
Captions must pass the v6 normal rule. Every article (pmcid) that appears in
ANY evaluation set (dev pool, fresh round 1, fresh round 2) is excluded, so the 112 real evaluation cases never share an
article with this bank. figure_layout_v1.parse finds chr9/chr22 pairs; pieces use ph_holdout_masks (the inference
mask method). Output: data_external/pmc_fig_normals/pieces/{train/*.npz, index.json} in the TVG bank format, plus
QC sheets. Visual QC decisions go to qc_reject.json (by name) before training.

    python ph_figbank_v1.py
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"work"))
import figure_layout_v1 as F
import ph_holdout_masks as HM

OUT = ROOT/"data_external/pmc_fig_normals/pieces"
O = ROOT/"outputs"


def eval_pmcids():
    ids = set()
    texts = [O/"external_dataset_v2/holdout_manifest.json", O/"external_dataset_v3/fresh_normal_manifest.json",
             O/"external_dataset_v4/fresh_positive_manifest.json", O/"external_dataset_v5/fresh2_manifest.json",
             O/"external_validation_v1/manifest.json"]
    for t in texts:
        if t.exists():
            ids |= set(re.findall(r"PMC\d+", t.read_text(encoding="utf8")))
    return ids


def candidates():
    out = []
    from collect_karyotype_figures_v6 import classify   # strict caption rule ("abnormalities" no longer counts as normal)
    for base, f, kind in ((O/"external_dataset_v2", "candidates_normal.json", None),
                          (O/"external_dataset_v5", "candidates.json", "normal"),
                          (O/"external_dataset_v7", "candidates.json", "normal")):
        if not (base/f).exists():
            continue
        for c in json.loads((base/f).read_text(encoding="utf8")):
            if c["status"] == "downloaded" and (kind is None or c["kind"] == kind) and classify(c["caption"])["normal"]:
                out.append(dict(pmcid=c["pmcid"], path=base/c["file"], name=Path(c["file"]).stem))
    return out


def main():
    (OUT/"train").mkdir(parents=True, exist_ok=True)
    banned = eval_pmcids()
    items, tiles, why = [], [], {}
    for c in candidates():
        if c["pmcid"] in banned:
            why["eval_article"] = why.get("eval_article", 0)+1; continue
        try:
            photo = Image.open(c["path"]).convert("RGB")
        except OSError:
            continue
        if photo.width < 400:
            why["small_image"] = why.get("small_image", 0)+1; continue
        res, reason = F.parse(photo)
        if res is None:
            key = reason.split("_")[0]; why[key] = why.get(key, 0)+1; continue
        pieces = HM.pieces(photo, res["boxes"])
        if pieces is None:
            why["mask"] = why.get("mask", 0)+1; continue
        if max(m.shape[0] for _, m in pieces[:2]) < 25:
            why["chr9_lt25"] = why.get("chr9_lt25", 0)+1; continue
        arrays = {}
        for k, (g, m) in zip(("9_0", "9_1", "22_0", "22_1"), pieces):
            arrays["g"+k], arrays["m"+k] = g.astype(np.uint8), m
        np.savez_compressed(OUT/"train"/f"{c['name']}.npz", **arrays)
        items.append(dict(name=c["name"], pmcid=c["pmcid"], split="train", file=f"train/{c['name']}.npz", pair9=True,
                          pair22=True, boxes=res["boxes"], source=str(c["path"].relative_to(ROOT))))
        crops = []
        h9 = max(m.shape[0] for _, m in pieces[:2]); f = max(1, round(70/h9))
        for g, m in pieces:
            rgb = np.stack([g]*3, -1).astype(np.uint8)
            rgb[m] = (rgb[m]*.5+np.array([255, 0, 0])*.5).astype(np.uint8)
            im = Image.fromarray(rgb); crops.append(im.resize((im.width*f, im.height*f), Image.NEAREST))
        t = Image.new("RGB", (sum(x.width+4 for x in crops)+150, max(x.height for x in crops)+14), "white")
        ImageDraw.Draw(t).text((2, 2), f"{len(items)-1} {c['name'][:22]}", fill=(0, 0, 0)); x = 150
        for cr in crops:
            t.paste(cr, (x, 12)); x += cr.width+4
        tiles.append(t)
    (OUT/"index.json").write_text(json.dumps(dict(summary=dict(n=len(items), rejected=why), items=items), indent=1),
                                  encoding="utf8")
    for p in range(0, len(tiles), 24):
        T = tiles[p:p+24]; cols = 3; W = max(t.width for t in T); Hh = max(t.height for t in T)
        sh = Image.new("RGB", (cols*W, ((len(T)+cols-1)//cols)*Hh), (210, 210, 210))
        for i, t in enumerate(T):
            sh.paste(t, ((i % cols)*W, (i//cols)*Hh))
        sh.save(OUT.parent/f"qc_{p//24:02d}.png")
    print(len(items), why)


if __name__ == "__main__":
    main()
