"""Wikimedia Commons karyotype images via the official API (Claude, 2026-12-01) -> external_dataset_v9/wikimedia.
Searches file names/descriptions and walks karyotype categories; keeps G-banded karyogram-like files by name/description.
"""
import json
import re

import collect_v9_common as C

API = "https://commons.wikimedia.org/w/api.php?format=json&"
SEARCHES = ["karyotype t(9;22)", "Philadelphia chromosome karyotype", "karyogram leukemia", "karyotype CML",
            "chronic myeloid leukemia karyotype", "BCR-ABL karyotype", "G-banding karyotype", "human karyotype G-banded",
            "karyogram human", "karyotype 46,XY", "karyotype 46,XX", "normal human karyotype", "karyotype leukemia",
            "translocation 9 22", "der(22)", "karyotype bone marrow"]
CATEGORIES = ["Category:Philadelphia chromosome", "Category:Karyotypes", "Category:Human karyotypes",
              "Category:Karyograms", "Category:Chromosomal translocations", "Category:Chronic myelogenous leukemia",
              "Category:Normal human karyotypes"]
KEEP = re.compile(r"karyo|philadelphia|t\(9;22\)|t9;22|translocation|chromosom|46,? ?X[XY]|cml|leuk", re.I)
DROP = re.compile(r"ideogram|diagram|schem|svg|drawing|mouse|plant|fish\b|spectral|sky\b|m-fish|animation|\.svg", re.I)


def files_from_search(term):
    out, cont = [], ""
    for _ in range(5):
        d = json.loads(C.get(tries=5, pause=4.0, url=API+"action=query&list=search&srnamespace=6&srlimit=50&srsearch="+C.q(term)+cont) or "{}")
        out += [r["title"] for r in d.get("query", {}).get("search", [])]
        if "continue" not in d:
            break
        cont = "&sroffset="+str(d["continue"]["sroffset"])
    return out


def files_from_category(cat, depth=1):
    out, cont = [], ""
    for _ in range(10):
        d = json.loads(C.get(tries=5, pause=4.0, url=API+"action=query&list=categorymembers&cmlimit=200&cmtitle="+C.q(cat)+cont) or "{}")
        for m in d.get("query", {}).get("categorymembers", []):
            if m["ns"] == 6:
                out.append(m["title"])
            elif m["ns"] == 14 and depth > 0:
                out += files_from_category(m["title"], depth-1)
        if "continue" not in d:
            break
        cont = "&cmcontinue="+C.q(d["continue"]["cmcontinue"])
    return out


def info(titles):
    d = json.loads(C.get(tries=5, pause=4.0, url=API+"action=query&prop=imageinfo&iiprop=url|size|extmetadata&titles="+C.q("|".join(titles))) or "{}")
    for p in d.get("query", {}).get("pages", {}).values():
        ii = (p.get("imageinfo") or [{}])[0]
        md = ii.get("extmetadata", {})
        yield p.get("title"), ii.get("url"), re.sub("<[^>]+>", " ", md.get("ImageDescription", {}).get("value", ""))[:600], \
            md.get("LicenseShortName", {}).get("value", "")


def main():
    seen = C.load_seen()
    titles = []
    for t in SEARCHES:
        titles += files_from_search(t)
    for c in CATEGORIES:
        titles += files_from_category(c)
    titles = [t for t in dict.fromkeys(titles) if not DROP.search(t)]
    print(len(titles), "candidate files", flush=True)
    rows = []
    for i in range(0, len(titles), 40):
        for title, url, desc, lic in info(titles[i:i+40]):
            text = f"{title} {desc}"
            if not url or not KEEP.search(text) or DROP.search(text) or not re.search(r"\.(jpe?g|png|tiff?|gif)$", url.split("?")[0], re.I):
                continue
            data = C.get(url, binary=True, pause=3.0, tries=5)
            row = C.save_image(data, C.OUT/"wikimedia", title.replace("File:", ""), seen, "wikimedia",
                               dict(title=title, url=url, description=desc, license=lic)) if data else dict(title=title, status="failed")
            rows.append(row)
            print(row["status"], title[:90], flush=True)
    (C.OUT/"candidates_wikimedia.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf8")
    print("downloaded", sum(r["status"] == "downloaded" for r in rows), "of", len(rows))


if __name__ == "__main__":
    main()
