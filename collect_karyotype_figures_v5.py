"""v5 (Claude, 2026-11-28): t(9;22) karyogram figures from free-to-read PMC articles OUTSIDE the open-access subset.

Same figure query as v3 (Philadelphia / der(22) / t(9;22) + karyotype words) with IN_EPMC:Y AND NOT OPEN_ACCESS:Y.
Captions and image links come from the public PMC article page (efetch gives no body for these articles).
Caption labels use the v3 classifier unchanged. Every (pmcid, fig) and image hash seen in v2/v4/v5 is skipped.
Local research evaluation only; images are not redistributed. Output: outputs/external_dataset_v6.

    python collect_karyotype_figures_v5.py
"""
import hashlib
import html
import json
import re
from pathlib import Path

import collect_karyotype_figures_v3 as v3

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"outputs/external_dataset_v6"
SEEN_DIRS = [ROOT/"outputs/external_dataset_v2", ROOT/"outputs/external_dataset_v4", ROOT/"outputs/external_dataset_v5"]
SHA_DIRS = [ROOT/"outputs/external_validation_v1/raw"]+[d/"raw" for d in SEEN_DIRS]
QUERY = ('(FIG:"Philadelphia chromosome" OR FIG:"Philadelphia" OR FIG:"der(22)" OR FIG:"t(9;22)" OR FIG:"t(9; 22)" '
         'OR FIG:"t (9;22)" OR FIG:"Ph chromosome" OR FIG:"BCR-ABL1" OR FIG:"BCR-ABL") '
         'AND (FIG:karyotyp* OR FIG:karyogram OR FIG:"G-banding" OR FIG:"G banding" OR FIG:"metaphase" OR FIG:"partial") '
         'AND IN_EPMC:Y AND NOT OPEN_ACCESS:Y')


def strip(s):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", s))).strip()


def main():
    (OUT/"raw").mkdir(parents=True, exist_ok=True)
    known = {hashlib.sha256(p.read_bytes()).hexdigest() for d in SHA_DIRS if d.exists() for p in d.iterdir()}
    done = set()
    for seen in SEEN_DIRS:
        for f in ("candidates.json", "candidates_normal.json"):
            if (seen/f).exists():
                done |= {(r["pmcid"], r["fig_id"]) for r in json.loads((seen/f).read_text(encoding="utf8"))}
    rows = []
    ids = v3.search(QUERY)
    print("articles", len(ids))
    for n, pmcid in enumerate(ids, 1):
        page = v3.get(f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/")
        if not page:
            continue
        title = strip((re.search(r"<title>(.*?)</title>", page, re.S) or [None, ""])[1])
        for m in re.finditer(r'<figure[^>]*id="([^"]+)"(.*?)</figure>', page, re.S):
            fid, body = m.group(1), m.group(2)
            if (pmcid, fid) in done:
                continue
            cap = strip((re.search(r"<figcaption>(.*?)</figcaption>", body, re.S) or [None, ""])[1])
            img = re.search(r'<img[^>]+src="([^"]+)"', body)
            tags = v3.classify(cap)
            row = dict(kind="positive", pmcid=pmcid, fig_id=fid, title=title[:200], license="PMC free-to-read (not OA)",
                       caption=cap[:1500], tags=tags, graphic=img.group(1) if img else None, file=None, sha256=None,
                       status="not_wanted")
            if tags["karyotype"] and tags["t922"] and img:
                data = v3.get(img.group(1), binary=True)
                if data and (data[:3] == b"\xff\xd8\xff" or data[:4] in (b"\x89PNG", b"GIF8")):
                    sha = hashlib.sha256(data).hexdigest()
                    if sha in known:
                        row["status"] = "already_used_in_development"
                    else:
                        ext = "jpg" if data[:3] == b"\xff\xd8\xff" else ("png" if data[:4] == b"\x89PNG" else "gif")
                        path = OUT/"raw"/f"{re.sub(r'[^A-Za-z0-9_.-]', '_', pmcid+'_'+fid)}.{ext}"
                        path.write_bytes(data)
                        row.update(file=str(path.relative_to(OUT)), sha256=sha, status="downloaded")
                else:
                    row["status"] = "image_not_available"
            rows.append(row)
        if n % 10 == 0:
            print(f"  {n}/{len(ids)} articles, {sum(r['status'] == 'downloaded' for r in rows)} images", flush=True)
    (OUT/"candidates.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf8")
    print({s: sum(r["status"] == s for r in rows) for s in {r["status"] for r in rows}})


if __name__ == "__main__":
    main()
