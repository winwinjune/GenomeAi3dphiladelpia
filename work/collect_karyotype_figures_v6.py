"""v6 (Claude, 2026-11-28): NORMAL karyogram figures for the v5 TRAINING bank (not a test set). Copy of v4 with a
broader normal query (figure caption "karyotype"+"normal", or full text 46,XX/46,XY + G-banding), a caption rule
that also accepts "normal karyotype/male/female" wording, and every article processed by v4 skipped.
Output: outputs/external_dataset_v7.

v4 docstring: second fresh held-out round, positives AND normals. Copy of v3 with:
full-text positive query + looser figure query, a wider normal query (any 46,XX/46,XY karyogram caption without an
abnormality token), and every figure / image hash seen in external_dataset_v2 and v4 skipped.
Output: outputs/external_dataset_v5. Original v3 docstring follows.

v3 (Claude, 2026-11-27): broader POSITIVE search for a fresh t(9;22) held-out set. Copy of v2 with wider queries
(Philadelphia / der(22) / spacing variants), wider caption labels, and every figure seen in external_dataset_v2 skipped.
Output: outputs/external_dataset_v4. Original v2 docstring follows.

Collect open-access karyotype figures with an explicit t(9;22) or normal label (Claude, 2026-11-27).

Official Europe PMC REST API only (search + fullTextXML), ~1 request/s. Labels come from the figure caption text.
Writes outputs/external_dataset_v2/{raw/<pmcid>_<fig>.<ext>, candidates.json}. Already-downloaded files are skipped.
Research evaluation only; images are not redistributed. Nothing here is used to tune models.

    python collect_karyotype_figures_v2.py
"""
import hashlib
import json
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"outputs/external_dataset_v7"
SEEN_DIRS = [ROOT/"outputs/external_dataset_v2", ROOT/"outputs/external_dataset_v4", ROOT/"outputs/external_dataset_v5"]
API = "https://www.ebi.ac.uk/europepmc/webservices/rest/"
UA = {"User-Agent": "research-client"}
QUERIES = {
    "normal": '((FIG:karyotyp* OR FIG:karyogram) AND FIG:normal AND OPEN_ACCESS:Y) OR (("46,XX" OR "46,XY" OR "46, XX" '
              'OR "46, XY") AND ("G-banding" OR "GTG" OR "G banding" OR karyogram) AND OPEN_ACCESS:Y)',
}
DEV_SHA_DIRS = [ROOT/"outputs/external_validation_v1/raw", ROOT/"outputs/external_dataset_v2/raw",
                ROOT/"outputs/external_dataset_v4/raw", ROOT/"outputs/external_dataset_v5/raw"]


def get(url, binary=False, tries=3):
    for k in range(tries):
        try:
            time.sleep(1.0)
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                data = r.read()
            return data if binary else data.decode("utf-8", "ignore")
        except Exception as error:   # transient network errors: retry, then give up on this item
            if getattr(error, "code", None) in (403, 404, 410) or k == tries-1:
                print("  failed:", url, repr(error)[:80])
                return None
            time.sleep(3*(k+1))


def search(query):
    ids, cursor = [], "*"
    while True:
        d = json.loads(get(API+"search?format=json&pageSize=100&resultType=lite&cursorMark="+urllib.parse.quote(cursor)
                           +"&query="+urllib.parse.quote(query)))
        ids += [r["pmcid"] for r in d["resultList"]["result"] if r.get("pmcid")]
        if d.get("nextCursorMark") in (None, cursor) or not d["resultList"]["result"]:
            return list(dict.fromkeys(ids))
        cursor = d["nextCursorMark"]


def text(e):
    return re.sub(r"\s+", " ", "".join(e.itertext())).strip() if e is not None else ""


def classify(caption):
    c = caption.lower()
    karyo = ("karyotyp" in c or "karyogram" in c or "band" in c or "metaphase" in c)
    banded = bool(re.search(r"\bg[- ]?band|gtg|giemsa|banding", c))
    t922 = bool(re.search(r"t\s*\(\s*9\s*q?\d*\s*;\s*22\s*q?\d*\s*\)|philadelphia|der\s*\(\s*22\s*\)|\bph\+|\bph\b(?!\s*\d)|bcr[-:/ ]?abl", c))
    clean46 = bool(re.search(r"46\s*,\s*x[xy]\b(?!\s*,)", c))
    abnormal = bool(re.search(r"\b(t|del|dup|inv|der|add|ins|i|r|idic|mar)\s*\(|\b4[57]\s*,|\+\s*\d|\bmosaic", c))
    normal_words = bool(re.search(r"normal (male |female )?(human )?karyo|normal (male|female)\b|normal chromosom", c))
    normal = not t922 and not abnormal and (clean46 or normal_words)
    excluded = [w for w in ("fish", "sky", "m-fish", "r-band", "q-band", "ideogram", "schematic") if w in c]
    return dict(karyotype=karyo, banded=banded, t922=t922, normal=normal, other_methods=excluded)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/"raw").mkdir(exist_ok=True)
    known = {hashlib.sha256(p.read_bytes()).hexdigest() for d in DEV_SHA_DIRS if d.exists() for p in d.iterdir()}
    out_file = OUT/"candidates.json"
    rows = json.loads(out_file.read_text(encoding="utf8")) if out_file.exists() else []
    rows = [r for r in rows if r["status"] != "image_not_available"]   # retry failed downloads
    done = {(r["pmcid"], r["fig_id"]) for r in rows}
    for seen in SEEN_DIRS:
        for f in ("candidates.json", "candidates_normal.json"):
            if (seen/f).exists():
                done |= {(r["pmcid"], r["fig_id"]) for r in json.loads((seen/f).read_text(encoding="utf8"))}
    for kind, query in QUERIES.items():
        ids = search(query)
        print(kind, len(ids), "articles")
        seen_articles = {p for p, _ in done}
        ids = [i for i in ids if i not in seen_articles]
        print("after skipping processed articles", len(ids))
        for n, pmcid in enumerate(ids, 1):
            # NCBI E-utilities efetch: same JATS XML, ~10x faster than Europe PMC fullTextXML
            xml = get(f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id={pmcid[3:]}")
            if not xml:
                continue
            try:
                tree = ET.fromstring(xml)
            except ET.ParseError:
                continue
            lic = text(tree.find(".//license")) or (tree.find(".//license").get("{http://www.w3.org/1999/xlink}href")
                                                     if tree.find(".//license") is not None else "")
            title = text(tree.find(".//article-title"))
            for fig in tree.iter("fig"):
                fid = fig.get("id") or "fig"
                if (pmcid, fid) in done:
                    continue
                cap = text(fig.find("caption"))
                tags = classify(cap)
                want = tags["karyotype"] and (tags["t922"] if kind == "positive" else tags["normal"])
                g = fig.find(".//graphic")
                href = g.get("{http://www.w3.org/1999/xlink}href") if g is not None else None
                row = dict(kind=kind, pmcid=pmcid, fig_id=fid, title=title[:200], license=lic[:300],
                           caption=cap[:1500], tags=tags, graphic=href, file=None, sha256=None, status="not_wanted")
                if want and href:
                    name = re.sub(r"[^A-Za-z0-9_.-]", "_", f"{pmcid}_{fid}")
                    stem = re.sub(r"\.(jpe?g|png|gif|tiff?)$", "", href, flags=re.I)
                    m = re.search(r"\.(jpe?g|png|gif)$", href, flags=re.I)
                    exts = list(dict.fromkeys(([m.group(1).lower().replace("jpeg", "jpg")] if m else []) + ["jpg", "png", "gif"]))
                    for ext in exts:
                        data = get(f"https://pmc.ncbi.nlm.nih.gov/articles/instance/{pmcid[3:]}/bin/{stem}.{ext}", binary=True)
                        if data and data[:4] in (b"\xff\xd8\xff\xe0", b"\xff\xd8\xff\xe1", b"\x89PNG", b"GIF8") or (data and data[:3] == b"\xff\xd8\xff"):
                            sha = hashlib.sha256(data).hexdigest()
                            if sha in known:
                                row["status"] = "already_used_in_development"
                                break
                            path = OUT/"raw"/f"{name}.{ext}"
                            path.write_bytes(data)
                            row.update(file=str(path.relative_to(OUT)), sha256=sha, status="downloaded")
                            break
                    else:
                        row["status"] = "image_not_available"
                rows.append(row)
            if n % 10 == 0:
                out_file.write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf8")
                print(f"  {kind} {n}/{len(ids)} articles, {sum(r['status'] == 'downloaded' for r in rows)} images")
    out_file.write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf8")
    for kind in QUERIES:
        sub = [r for r in rows if r["kind"] == kind]
        print(kind, {s: sum(r["status"] == s for r in sub) for s in {r["status"] for r in sub}})


if __name__ == "__main__":
    main()
