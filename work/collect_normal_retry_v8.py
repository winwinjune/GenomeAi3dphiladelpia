"""Retry NORMAL karyogram figures for the v6 fresh test (Claude, 2026-11-28). Output: outputs/external_dataset_v8/raw_normal
(+ candidates_normal_retry.json).

Sources: rows from external_dataset_v2/v5/v7 whose caption states a normal human karyotype (46,XX / 46,XY / "normal
karyotype"), with no abnormality, cell-line, mosaic or other-method word, whose article is not in any used, evaluation,
training-bank or v8 positive set, and whose image was either 'image_not_available' (WebP / bot-check failures) or
downloaded only as a thumbnail (< 400 px wide). Images are re-fetched from the PMC article HTML (caption match);
WebP is converted to PNG. Visual review decides inclusion. Research evaluation only; images are not redistributed.
"""
import hashlib
import io
import json
import re
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"work"))
import collect_karyotype_figures_v3 as v3

O = ROOT/"outputs"
OUT = O/"external_dataset_v8"
GOOD = re.compile(r"(46\s*,\s*X[XY]\b|normal (female |male )?karyotype|normal karyogram)", re.I)
BAD = re.compile(r"FISH|array|CNV|pedigree|flow cytom|iPSC|stem cell|SNP|sequenc|mosaic|ESC|marker|t\(|del\(|inv\(|dup\(|"
                 r"trisomy|monosomy|\+\s*\d|abnormal|derivative|der\(|translocation|cell line|ider|i\(|Klinefelter|Turner|"
                 r"47|45|mar\b|add\(|metaphase spread|SKY|M-FISH|cancer|tumou?r|leukemi|lymphoma|MDS|AML|CML|ALL\b|MSC|"
                 r"organoid|passage", re.I)


def strip(s):
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", s)).strip()


def norm(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


def banned():
    ids = set()
    for p in list(O.glob("external_dataset_v*/*manifest*.json"))+list(O.glob("external_dataset_v*/*result*.json"))+[
            O/"ph_model_v4/features_111.json", O/"external_validation_v1/manifest.json",
            O/"external_dataset_v8/positive_review.json", ROOT/"data_external/pmc_fig_normals/pieces/index.json"]:
        if p.exists():
            ids |= set(re.findall(r"PMC\d+", p.read_text(encoding="utf8")))
    return ids


def main():
    (OUT/"raw_normal").mkdir(parents=True, exist_ok=True)
    skip = banned()
    want = {}
    for d in ("v2", "v5", "v7"):
        for f in ("candidates.json", "candidates_normal.json"):
            p = O/f"external_dataset_{d}"/f
            if not p.exists():
                continue
            for x in json.loads(p.read_text(encoding="utf8")):
                c = x.get("caption", "")
                if x["pmcid"] in skip or not GOOD.search(c) or BAD.search(c) or not re.search(r"karyo|band|chromosom", c, re.I):
                    continue
                retry = x["status"] == "image_not_available"
                if x["status"] == "downloaded":
                    try:
                        retry = Image.open(p.parent/x["file"]).width < 400
                    except OSError:
                        retry = True
                if retry:
                    want.setdefault(x["pmcid"], []).append(c)
    rows = []
    for pmcid, caps in want.items():
        page = v3.get(f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/")
        if not page or "<figure" not in page:
            rows.append(dict(pmcid=pmcid, status="page_failed", captions=caps)); print("page_failed", pmcid, flush=True)
            continue
        for m in re.finditer(r'<figure[^>]*id="([^"]+)"(.*?)</figure>', page, re.S):
            fid, body = m.group(1), m.group(2)
            cap = strip((re.search(r"<figcaption>(.*?)</figcaption>", body, re.S) or [None, ""])[1])
            img = re.search(r'<img[^>]+src="([^"]+)"', body)
            if not img or not any(norm(c)[:35] and norm(c)[:35] in norm(cap) for c in caps):
                continue
            row = dict(pmcid=pmcid, fig_id=fid, caption=cap[:1500], graphic=img.group(1), status="image_not_available")
            data = v3.get(img.group(1), binary=True)
            if data:
                try:
                    im = Image.open(io.BytesIO(data)).convert("RGB")
                    path = OUT/"raw_normal"/f"{re.sub(r'[^A-Za-z0-9_.-]', '_', pmcid+'_'+fid)}.png"
                    im.save(path)
                    row.update(file=str(path.relative_to(OUT)).replace("\\", "/"), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                               size=list(im.size), status="downloaded")
                except OSError:
                    pass
            rows.append(row); print(row["status"], pmcid, fid, row.get("size"), cap[:80], flush=True)
    (OUT/"candidates_normal_retry.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf8")
    print(len(want), "articles;", sum(r["status"] == "downloaded" for r in rows), "images;",
          sum(r["status"] == "page_failed" for r in rows), "pages failed")


if __name__ == "__main__":
    main()
