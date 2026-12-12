"""Shared helpers for the v9 web collection (Claude, 2026-12-01): polite download, perceptual hash, and the
"already seen" index (every image in earlier datasets + reference images) so a figure re-posted on another site is
not counted as new. Research evaluation only; images are not redistributed.
"""
import hashlib
import io
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"outputs/external_dataset_v9"
UA = {"User-Agent": "SCOPE-karyotype-research/0.1 (non-commercial academic prototype; python-urllib)"}
SEEN_INDEX = OUT/"seen_dhash.json"


def get(url, binary=False, tries=3, pause=1.0):
    for k in range(tries):
        try:
            time.sleep(pause)
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                data = r.read()
            return data if binary else data.decode("utf-8", "ignore")
        except Exception as error:   # noqa: BLE001
            if getattr(error, "code", None) == 429 and k < tries-1:     # rate limited: back off and retry
                time.sleep(20*(k+1)); continue
            if getattr(error, "code", None) in (403, 404, 410) or k == tries-1:
                print("  failed:", url[:120], repr(error)[:80], flush=True)
                return None
            time.sleep(3*(k+1))


def dhash(im, n=16):
    g = np.asarray(im.convert("L").resize((n+1, n), Image.BILINEAR), np.float32)
    return "".join("1" if b else "0" for b in (g[:, 1:] > g[:, :-1]).ravel())


def ham(a, b):
    return sum(x != y for x, y in zip(a, b))


def build_seen():
    """dHash of every image already collected or used."""
    roots = [ROOT/"outputs"/f"external_dataset_v{k}" for k in range(2, 9)] + \
            [Path(r"C:\chromosome_ai\philadelphia_data\reference_images"), ROOT/"data_external/pmc_fig_normals"]
    seen = {}
    for r in roots:
        if not r.exists():
            continue
        for p in r.rglob("*"):
            if p.suffix.lower() not in (".jpg", ".jpeg", ".png", ".gif", ".webp", ".tif", ".tiff"):
                continue
            try:
                with Image.open(p) as im:
                    seen[str(p)] = dhash(im)
            except Exception:   # noqa: BLE001
                pass
    OUT.mkdir(parents=True, exist_ok=True)
    SEEN_INDEX.write_text(json.dumps(seen), encoding="utf8")
    return seen


def load_seen():
    return json.loads(SEEN_INDEX.read_text(encoding="utf8")) if SEEN_INDEX.exists() else build_seen()


def save_image(data, folder, stem, seen, source, meta=None, min_side=250, near=18):
    """Decode, skip small or already-seen images, save PNG. Returns a row dict (status explains skips)."""
    row = dict(source=source, **(meta or {}))
    try:
        im = Image.open(io.BytesIO(data)).convert("RGB")
    except Exception:   # noqa: BLE001
        row["status"] = "not_image"; return row
    if min(im.size) < min_side:
        row.update(status="too_small", size=list(im.size)); return row
    h = dhash(im)
    dup = next((k for k, v in seen.items() if ham(h, v) <= near), None)
    if dup:
        row.update(status="duplicate", duplicate_of=dup); return row
    folder.mkdir(parents=True, exist_ok=True)
    safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in stem)[:120]
    path = folder/f"{safe}.png"
    im.save(path)
    seen[str(path)] = h
    row.update(status="downloaded", file=str(path.relative_to(OUT)).replace("\\", "/"), size=list(im.size),
               sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    return row


def q(s):
    return urllib.parse.quote(s)
