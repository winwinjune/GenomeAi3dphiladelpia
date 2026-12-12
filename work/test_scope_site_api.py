"""Site API checks (Claude, 2026-11-25). Read-only; GPU for the scoring cases.   python test_scope_site_api.py"""
import base64
import json
from io import BytesIO
from pathlib import Path

from PIL import Image

import scope_site_api as api

T922 = Path(r"C:\chromosome_ai\philadelphia_data\reference_images\T922_CML.jpg").read_bytes()
BOXES = {"9": [[45, 40, 125, 190], [130, 35, 185, 215]], "22": [[350, 90, 415, 180], [420, 95, 465, 165]]}


def call(path, body=None, origin="http://127.0.0.1:8765", host="127.0.0.1:8765", ctype="application/json", **extra):
    data = json.dumps(dict(dict(image_base64=base64.b64encode(T922).decode(), request_id="r", input_id="i"),
                           **(body or {}), **extra)).encode()
    headers = {"Host": host, "Origin": origin, "Content-Type": ctype, "Content-Length": str(len(data))}
    status, out = api.handle(path, headers, lambda n: data[:n])
    return status, json.loads(out)


def main():
    ok = True

    def check(name, passed, detail=""):
        nonlocal ok
        ok &= bool(passed)
        print("PASS" if passed else "FAIL", name, detail)
    check("foreign origin refused", call("/scope/detect", layout="auto", origin="http://evil.test")[0] == 403)
    check("foreign host refused", call("/scope/detect", layout="auto", host="evil.test", origin="http://evil.test")[0] == 403)
    pub = "https://node.example.ts.net"
    check("public origin refused when not configured",
          not api.allowed_origin({"Host": "node.example.ts.net", "Origin": pub}))
    api.os.environ["SCOPE_PUBLIC_ORIGIN"] = pub
    try:
        check("configured public origin accepted", api.allowed_origin({"Host": "node.example.ts.net", "Origin": pub}))
        check("public host with other origin refused",
              not api.allowed_origin({"Host": "node.example.ts.net", "Origin": "https://evil.test"}))
        check("plain http public origin refused",
              not api.allowed_origin({"Host": "node.example.ts.net", "Origin": "http://node.example.ts.net"}))
        check("local page still accepted", api.allowed_origin({"Host": "127.0.0.1:8765", "Origin": "http://127.0.0.1:8765"}))
    finally:
        del api.os.environ["SCOPE_PUBLIC_ORIGIN"]
    check("non-JSON refused", call("/scope/detect", layout="auto", ctype="text/plain")[0] == 400)
    check("bad image refused", call("/scope/detect", image_base64_x=1, body={"image_base64": "AAAA"}, layout="auto")[0] == 400)
    check("bad layout refused", call("/scope/detect", layout="x")[0] == 400)
    check("overlapping boxes refused", call("/scope/score", boxes={"9": [BOXES["9"][0]]*2, "22": BOXES["22"]}, photo_type="karyogram")[0] == 400)
    check("outside box refused", call("/scope/score", boxes={"9": [[0, 0, 9999, 50], BOXES["9"][1]], "22": BOXES["22"]}, photo_type="karyogram")[0] == 400)
    s, d = call("/scope/detect", layout="auto")
    check("detect returns boxes and no score", s == 200 and d["boxes"] and "models" not in d and d["request_id"] == "r")
    s, a = call("/scope/score", boxes=d["boxes"], photo_type="karyogram")
    check("automatic result is preliminary", s == 200 and a["preliminary"] and len(a["models"]) == 2)
    v = a.get("ph_v3", {})
    check("ph_v3 block on karyogram route", v.get("status") in ("suspected", "not_exceeded") and v.get("route_validated")
          and abs(v["score"]-v["threshold"]-v["margin"]) < 1e-9, {k: v.get(k) for k in ("status", "score", "reason")})
    w = a.get("ph_v6", {})
    check("ph_v6 active block on karyogram route", a.get("ph_active") == "ph_v6" and w.get("model_id") == "ph_v6_ft_size"
          and w.get("status") in ("suspected", "not_exceeded") and w.get("route_validated")
          and abs(w["score"]-w["threshold"]-w["margin"]) < 1e-9 and w["validation"]["n"] == 22,
          {k: w.get(k) for k in ("status", "score", "reason")})
    s, mph = call("/scope/score", boxes=d["boxes"], photo_type="metaphase")
    check("ph_v3 held on metaphase route", s == 200 and mph["ph_v3"]["status"] == "held"
          and mph["ph_v3"]["reason"] == "metaphase_not_validated")
    check("ph_v6 metaphase route is exploratory", mph["ph_v6"].get("route") == "metaphase"
          and mph["ph_v6"]["route_validated"] is False and mph["ph_v6"]["validation"].get("synthetic_positives") is True
          and mph["ph_v6"]["status"] in ("suspected", "not_exceeded", "held"), mph["ph_v6"]["status"])
    check("no local path in response", "Users" not in json.dumps(a) and "chromosome_ai" not in json.dumps(a))
    masks = [{k: c[k] for k in ("id", "bounds", "mask_png_base64")} for c in a["chromosomes"]]
    s, u = call("/scope/score", boxes=d["boxes"], photo_type="karyogram", masks=masks)
    check("confirmed masks give the same baseline", s == 200 and not u["preliminary"] and all(
        abs(p["score"]-q["score"]) < 1e-6 for p, q in zip(a["models"], u["models"])))
    check("ph_v3 user-mask route scored, marked unvalidated", u["ph_v3"]["status"] in ("suspected", "not_exceeded")
          and u["ph_v3"]["mask_source"] == "user_reviewed" and not u["ph_v3"]["route_validated"], u["ph_v3"].get("reason"))
    check("ph_v6 user-mask route scored, marked unvalidated", u["ph_v6"]["status"] in ("suspected", "not_exceeded")
          and u["ph_v6"]["mask_source"] == "user_reviewed" and not u["ph_v6"]["route_validated"], u["ph_v6"].get("reason"))
    big = BytesIO()
    Image.new("L", (3000, 3000)).save(big, "PNG")
    bad = [dict(masks[0], mask_png_base64=base64.b64encode(big.getvalue()).decode())]+masks[1:]
    check("mask size mismatch refused", call("/scope/score", boxes=d["boxes"], photo_type="karyogram", masks=bad)[0] == 400)
    empty = []
    for m in masks:
        l, t, r, b = m["bounds"]
        buf = BytesIO()
        Image.new("L", (r-l, b-t)).save(buf, "PNG")
        empty.append(dict(m, mask_png_base64=base64.b64encode(buf.getvalue()).decode()))
    s, e = call("/scope/score", boxes=d["boxes"], photo_type="karyogram", masks=empty)
    check("empty masks are held, not not_met", s == 200 and e["overall"]["status"] == "held", e.get("overall"))
    check("ph_v3 held on empty masks", e["ph_v3"]["status"] == "held" and e["ph_v3"]["reason"] == "mask_unscorable")
    check("ph_v6 held on empty masks", e["ph_v6"]["status"] == "held" and e["ph_v6"]["reason"] == "mask_unscorable")
    print("ALL PASS" if ok else "SOME CHECKS FAILED")
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
