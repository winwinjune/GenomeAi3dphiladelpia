"""J-STAGE (Japanese journals, many not in PMC) karyotype figures via the official J-STAGE search API (Claude, 2026-12-01)
-> external_dataset_v9/jstage. For each hit the article PDF is fetched once; embedded JPEG images are cut out of the
PDF bytes (no PDF library); an image is kept only if it looks like a karyogram (>= 30 chromosome-like blobs or >= 6
printed pair numbers read by karyo_label_ocr, or a 4-blob partial t(9;22) layout). Visual review decides inclusion.
Research evaluation only; images are not redistributed.
"""
import io
import json
import re
import sys
from pathlib import Path

from PIL import Image

import collect_v9_common as C

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"work"))
# hematology journals only (the free-text search splits "t(9;22)" into unrelated tokens):
# Rinsho Ketsueki 0485-1439 and J Clin Exp Hematopathol 1346-4280
TERMS = [
         ("1346-4280", "BCR-ABL"), ("1346-4280", "Philadelphia")]
API = "https://api.jstage.jst.go.jp/searchapi/do?service=3&count=100&text="


def entries(issn_term):
    issn, term = issn_term
    out, start = [], 1
    for _ in range(25):
        x = C.get(API+C.q(term)+f"&issn={issn}&start={start}", pause=1.5)
        if not x:
            break
        es = re.findall(r"<entry>(.*?)</entry>", x, re.S)
        for e in es:
            title = re.sub(r"<!\[CDATA\[|\]\]>|<[^>]+>|\s+", " ", (re.search(r"<article_title>(.*?)</article_title>", e, re.S) or [None, ""])[1]).strip()
            link = (re.search(r'<article_link>\s*<en>(.*?)</en>', e, re.S) or re.search(r"<link[^>]*href=\"([^\"]+)\"", e) or [None, ""])[1].strip()
            doi = (re.search(r"<prism:doi>(.*?)</prism:doi>", e) or [None, ""])[1]
            if link:
                out.append(dict(title=title, link=link, doi=doi, term=term))
        if len(es) < 100:
            break
        start += 100
    return out


def jpegs(pdf):
    for m in re.finditer(rb"\xff\xd8\xff", pdf):
        end = pdf.find(b"\xff\xd9", m.start())
        while end != -1:
            chunk = pdf[m.start():end+2]
            try:
                im = Image.open(io.BytesIO(chunk)); im.load()
                yield chunk, im
                break
            except Exception:   # noqa: BLE001 - EOI inside data; try the next one
                end = pdf.find(b"\xff\xd9", end+2)
                if end - m.start() > 30_000_000:
                    break


def karyogram_like(im):
    import karyogram_detect_v1 as kd
    import karyo_label_ocr as ocr
    items = kd.blobs(im)
    if len(items) >= 30:
        return f"blobs{len(items)}"
    big = [b for b in items if b["area"] >= .12*max((b["area"] for b in items), default=1)]
    if 4 <= len(big) <= 6:
        return f"partial{len(big)}"
    words = ocr.tokens(im)
    labs = {l for l, p in ocr.classify(im, words) if l != "other" and p > .9}
    return f"labels{len(labs)}" if len(labs) >= 6 else None


def main():
    seen = C.load_seen()
    arts = {}
    for t in TERMS:
        for e in entries(t):
            arts.setdefault(e["link"], e)
    print(len(arts), "articles", flush=True)
    rows = []
    for i, (link, a) in enumerate(arts.items()):
        page = C.get(link, pause=1.5)
        pdf_url = None
        if page:
            m = re.search(r'href="([^"]+/_pdf[^"]*)"', page)
            pdf_url = m.group(1) if m else None
            if pdf_url and pdf_url.startswith("/"):
                pdf_url = "https://www.jstage.jst.go.jp"+pdf_url
        if not pdf_url:
            rows.append(dict(a, status="no_pdf")); continue
        pdf = C.get(pdf_url, binary=True, pause=1.5)
        if not pdf or not pdf.startswith(b"%PDF"):
            rows.append(dict(a, status="pdf_failed")); continue
        kept = 0
        for k, (chunk, im) in enumerate(jpegs(pdf)):
            if min(im.size) < 250:
                continue
            why = karyogram_like(im.convert("RGB"))
            if not why:
                continue
            r = C.save_image(chunk, C.OUT/"jstage", f"{Path(link.rstrip('/')).name}_{a['doi'].replace('/', '_')}_{k}",
                             seen, "jstage", dict(a, pdf=pdf_url, why=why))
            rows.append(r); kept += r["status"] == "downloaded"
        print(i, kept, a["title"][:70], flush=True)
    (C.OUT/"candidates_jstage.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf8")
    print("downloaded", sum(r.get("status") == "downloaded" for r in rows))


if __name__ == "__main__":
    main()
