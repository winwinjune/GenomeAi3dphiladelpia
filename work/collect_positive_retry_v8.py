"""Retry positives for a future fresh test (Claude, 2026-11-28). Output: outputs/external_dataset_v8/raw (+ candidates.json).

Sources: rows from earlier collectors (external_dataset_v2/v4/v5/v6/v7) whose caption mentions t(9;22), whose article is
not in any used/evaluation set, and that were either 'image_not_available' or caption-filtered ('not_wanted') but name a
karyotype/cytogenetic figure. Images re-fetched from the PMC article HTML (figure caption match). Visual review decides.
"""
import hashlib, json, re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"work"))
import collect_karyotype_figures_v3 as v3
O = ROOT/"outputs"; OUT = O/"external_dataset_v8"

def strip(s): return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", s)).strip()

def main():
    (OUT/"raw").mkdir(parents=True, exist_ok=True)
    used = set()
    for t in [O/"ph_model_v4/features_111.json", O/"external_dataset_v2/holdout_manifest.json", O/"external_dataset_v3/fresh_normal_manifest.json",
              O/"external_dataset_v4/fresh_positive_manifest.json", O/"external_dataset_v5/fresh2_manifest.json", O/"external_validation_v1/manifest.json"]:
        if t.exists(): used |= set(re.findall(r"PMC\d+", t.read_text(encoding="utf8")))
    want = {}
    for d in ["v2", "v4", "v5", "v6", "v7"]:
        f = O/f"external_dataset_{d}/candidates.json"
        for x in json.loads(f.read_text(encoding="utf8")):
            c = x.get("caption", "")
            if x["pmcid"] in used or not re.search(r"t\(9;22\)", c, re.I): continue
            fig = re.search(r"karyo|cytogenetic|chromosom|G-?band|GTG|metaphase", c, re.I) and not re.search(r"FISH|in situ|schematic|OGM|circos|plot|nomogram|diagram", c, re.I)
            if x["status"] == "image_not_available" or (x["status"] == "not_wanted" and fig):
                want.setdefault(x["pmcid"], []).append(c)
    for p in ["PMC13310001"]:                      # found by web search
        if p not in used: want.setdefault(p, []).append("")
    rows = []
    for pmcid, caps in want.items():
        page = v3.get(f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/")
        if not page:
            rows.append(dict(pmcid=pmcid, status="page_failed")); print("page_failed", pmcid); continue
        nfig = 0
        for m in re.finditer(r'<figure[^>]*id="([^"]+)"(.*?)</figure>', page, re.S):
            fid, body = m.group(1), m.group(2)
            cap = strip((re.search(r"<figcaption>(.*?)</figcaption>", body, re.S) or [None, ""])[1])
            img = re.search(r'<img[^>]+src="([^"]+)"', body)
            norm = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())
            hit = any(c and norm(strip(c))[:35] in norm(cap) for c in caps) or (caps == [""] and re.search(r"karyo|cytogenetic", cap, re.I))
            if not hit or not img: continue
            data = v3.get(img.group(1), binary=True)
            row = dict(pmcid=pmcid, fig_id=fid, caption=cap[:1500], graphic=img.group(1), status="image_not_available")
            if data and (data[:3] == b"\xff\xd8\xff" or data[:4] in (b"\x89PNG", b"GIF8")):
                ext = "jpg" if data[:3] == b"\xff\xd8\xff" else ("png" if data[:4] == b"\x89PNG" else "gif")
                path = OUT/"raw"/f"{re.sub(r'[^A-Za-z0-9_.-]', '_', pmcid+'_'+fid)}.{ext}"
                path.write_bytes(data)
                row.update(file=str(path.relative_to(OUT)), sha256=hashlib.sha256(data).hexdigest(), status="downloaded")
            nfig += 1; rows.append(row); print(row["status"], pmcid, fid, cap[:90], flush=True)
    (OUT/"candidates_pmc_retry.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf8")
    print(len(want), "articles;", sum(r["status"] == "downloaded" for r in rows), "images")

if __name__ == "__main__":
    main()
