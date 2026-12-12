"""Regression checks for the SCOPE AI module (Claude, 2026-11-25). GPU + local data; read-only, writes nothing.

    conda activate chromosome
    cd C:\\Users\\sdfg0\\Documents\\Codex\\2026-11-04\\rmw\\work
    python test_scope_ef_screening.py            # quick: views/contract/detection/score reproduction
    python test_scope_ef_screening.py --full     # + reviewed-mask 26/26 reproduction and timing

Expected numbers come from the 2026-11-25 runs recorded in handoffs/claude-ai.md. A failure means a code or data
change moved results - investigate before shipping, never loosen the tolerance to make it pass.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

import framing_views_v35 as fv
import karyogram_detect_v1 as kd
import scope_ef_screening as s

ROOT = Path(__file__).resolve().parents[1]
T922 = Path(r"C:\chromosome_ai\philadelphia_data\reference_images\T922_CML.jpg")
CELL_CML = ROOT/"work/cell_atlas_cml_partial.jpg"
MRO = ROOT/"work/mroczkowska2022_figure1.png"
STATUSES = {"suspect", "review", "not_met", "held"}


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ")+name+(f"  ({detail})" if detail else ""))
    return bool(ok)


def contract(result):
    """Every response must be JSON-serialisable and follow the v35 §8 field rules."""
    json.dumps(result, allow_nan=False)
    assert result["overall"]["status"] in STATUSES
    for m in result["models"]:
        assert m["status"] in STATUSES
        assert m["score"] is None or np.isfinite(m["score"])
        fr = m["framing"]
        assert fr["n_valid"] <= fr["n_expected"]
        if fr["stable"] is not None:
            assert fr["n_valid"] == fr["n_expected"]
        if m["status"] == "held":
            assert m["score"] is None or m["reason"]
    return True


def main(full=False):
    ok = True
    ok &= check("framing views self-check", fv.self_check().endswith("OK"))
    eng = s.engine()
    # karyogram detection on two partial figures and one multi-panel figure (development examples)
    for path, layout in ((T922, "partial"), (CELL_CML, "partial"), (MRO, "full")):
        r = kd.detect(Image.open(path).convert("RGB"))
        ok &= check(f"karyogram detect {path.name}", r["status"] == "found" and r["layout"] == layout, r["reason"])
    # end-to-end analyze_photo returns a valid, preliminary contract
    t = time.time()
    res = s.analyze_photo(Image.open(T922).convert("RGB"), eng=eng)
    ok &= check("analyze_photo T922 contract", contract(res) and res["preliminary"] and res["mask_method"] == "karyogram",
                f"{time.time()-t:.1f}s, overall={res['overall']}")
    ev = res.get("evidence", {})
    ok &= check("evidence present", ev.get("reference") is not None and set(ev.get("pairs", {})) == {"9", "22"},
                ev.get("summary"))
    b = ev.get("basis", {})
    ok &= check("evidence basis cites sources", len(b.get("citations", [])) >= 5 and 0.6 < b["expected_chr22_ratio"][0] < 0.62,
                b.get("expected_chr22_ratio"))
    ok &= check("chr22 size-difference flag (T922 positive)", ev.get("chr22_size_difference", {}).get("below_cut") is True,
                ev.get("chr22_size_difference", {}).get("area_ratio"))
    # user-mask round trip reproduces the automatic scores exactly
    masks = [dict(id=r["id"], bounds=r["bounds"], mask_png_base64=r["mask_png_base64"]) for r in res["chromosomes"]]
    again = s.screen(Image.open(T922).convert("RGB"), res["boxes"], masks=masks, eng=eng)
    same = all(abs(a["score"]-b["score"]) < 1e-6 for a, b in zip(res["models"], again["models"]))
    ok &= check("mask round trip", same and not again["preliminary"])
    # bad inputs are rejected
    try:
        s.screen(Image.open(T922).convert("RGB"), res["boxes"], masks=masks[:3], eng=eng)
        ok &= check("rejects 3 masks", False)
    except ValueError:
        ok &= check("rejects 3 masks", True)
    if full:
        rows = s.selftest()
        good = sum(r["ok"] for r in rows)
        ok &= check("reviewed-mask E/F reproduction", good == len(rows) == 26, f"{good}/{len(rows)}")
    print("ALL PASS" if ok else "SOME CHECKS FAILED")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main("--full" in sys.argv) else 1)
