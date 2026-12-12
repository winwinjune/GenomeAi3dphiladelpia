"""External validation of the SCOPE AI module on open-access figures (Claude, 2026-11-25). Evaluation only.

Rules fixed BEFORE any result was seen (handoffs/claude-ai.md, 2026-11-25):
  - E/F heads and thresholds, mask methods, framing/uncertainty policies, evidence reference and its 2.5% rule are
    used exactly as they are; nothing here is tuned. This set is never used to change code or thresholds.
  - Labels come only from the published figure caption (karyotype string), recorded in the manifest.
  - Figures already used in development (13 panels, AFIP) are excluded.
  - Boxes: automatic karyogram detection first; if it fails, manual boxes recorded in the manifest by Claude
    (marked box_source='manual'). Manual boxes are set by looking at the image only, before scoring.
Metrics: per label group - overall status counts (suspect/review/not_met/held), E and F baseline exceedance,
'stable suspect' and 'stable not_met' counts, chr22 area-ratio percentile distribution, detection success.
Scores are research scores, not diagnostic probabilities; figures are a selected, heterogeneous convenience sample.

    python external_validation_v1.py            # reads outputs/external_validation_v1/manifest.json
"""
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/"outputs/external_validation_v1"
SPLIT = "v1"   # v2 (2026-11-25): pair splitting changed after v1 because 5/12 items had no boxes; scores unseen for those


def run(manifest_path=BASE/"manifest.json"):
    import scope_ef_screening as s
    import karyogram_detect_v1 as kd
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf8"))
    eng = s.engine()
    rows = []
    for item in manifest["items"]:
        if item.get("exclude"):
            continue
        photo = Image.open(BASE/item["file"]).convert("RGB")
        if item.get("crop"):
            photo = photo.crop(tuple(item["crop"]))
        det = kd.detect(photo)
        if det["boxes"]:
            boxes, box_source = det["boxes"], "auto"
        elif item.get("pair_regions"):
            if SPLIT == "v2":   # scope_ef_screening.split_pair: also cuts touching homologues at the thinnest column
                boxes = {}
                for n in ("9", "22"):
                    res, _ = s.split_pair(photo, item["pair_regions"][n])
                    if res is None:
                        boxes = None
                        break
                    boxes[n] = res["boxes"]
            else:
                boxes = boxes_from_regions(photo, item["pair_regions"])
            box_source = "manual_pair_region"
        else:
            boxes, box_source = None, None
        row = dict(id=item["id"], label=item["label"], detection=det["status"], detection_reason=det["reason"],
                   box_source=box_source if boxes else None)
        if boxes:
            r = s.screen(photo, boxes, eng=eng, mask_arm="karyogram")
            row.update(overall=r["overall"], models={m["model_id"][0]: dict(
                score=m["score"], exceeds=m["exceeds"], status=m["status"], reason=m["reason"],
                framing_stable=m["framing"]["stable"],
                uncertainty_stable=m.get("uncertainty", {}).get("stable")) for m in r["models"]})
            ev = r.get("evidence", {}).get("pairs", {})
            row["evidence"] = {n: dict(area_ratio=p.get("area_ratio"), area_pct=p.get("area_ratio_percentile"),
                                       length_ratio=p.get("length_ratio"), length_pct=p.get("length_ratio_percentile"),
                                       asymmetric=p.get("asymmetric")) for n, p in ev.items()}
        else:
            row["overall"] = dict(status="held", reason="no_boxes")
        rows.append(row)
        print(row["id"], row["label"], row["detection"], row.get("box_source"), row["overall"])
    summary = summarize(rows)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder = BASE/"results"/stamp
    folder.mkdir(parents=True, exist_ok=False)
    report = dict(schema="external_validation_v1", author="Claude", recorded_on=stamp, manifest=str(manifest_path), split=SPLIT,
                  rules="fixed before results; see module docstring", summary=summary, rows=rows)
    (folder/"report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf8")
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    print("saved:", folder)
    return report, folder


def boxes_from_regions(photo, regions):
    """Two largest light-background threshold components inside each manually set pair region -> homolog boxes
    (sorted left to right, padded 2 px). Returns None if a region does not contain two plausible components."""
    from scipy import ndimage as ndi
    out = {}
    for number in ("9", "22"):
        l, t, r, b = regions[number]
        rgb = np.asarray(photo.crop((l, t, r, b)).convert("RGB"), np.float32)
        g = np.where(rgb.max(2)-rgb.min(2) > 60, 255., rgb.mean(2))
        bg, dark = float(np.percentile(g, 90)), float(np.percentile(g, 2))
        m = ndi.binary_fill_holes(ndi.gaussian_filter(g, .8) < bg-max(20., (bg-dark)*.22))
        lab, n = ndi.label(m, np.ones((3, 3)))
        if n < 2:
            return None
        areas = np.bincount(lab.ravel())[1:]
        top = np.argsort(areas)[::-1][:2]
        if areas[top[1]] < .25*areas[top[0]]:
            return None
        bxs = []
        for k in top:
            ys, xs = np.nonzero(lab == k+1)
            bxs.append([max(0, l+xs.min()-2), max(0, t+ys.min()-2),
                        min(photo.width, l+xs.max()+3), min(photo.height, t+ys.max()+3)])
        out[number] = sorted(bxs, key=lambda q: q[0])
    return out


def summarize(rows):
    out = {}
    for label in sorted({r["label"] for r in rows}):
        sub = [r for r in rows if r["label"] == label]
        scored = [r for r in sub if "models" in r]
        status = {}
        for r in sub:
            status[r["overall"]["status"]] = status.get(r["overall"]["status"], 0)+1
        g = dict(n=len(sub), scored=len(scored), auto_detected=sum(r["box_source"] == "auto" for r in sub),
                 overall_status=status)
        for m in ("E", "F"):
            g[m] = dict(exceeds=sum(bool(r["models"][m]["exceeds"]) for r in scored),
                        stable_suspect=sum(r["models"][m]["status"] == "suspect" for r in scored),
                        stable_not_met=sum(r["models"][m]["status"] == "not_met" for r in scored))
        pct = [r["evidence"]["22"]["area_pct"] for r in scored if r.get("evidence", {}).get("22")]
        g["chr22_area_pct"] = dict(values=sorted(round(p, 1) for p in pct),
                                   median=None if not pct else float(np.median(pct)),
                                   asymmetric_2_5=sum(bool(r["evidence"]["22"]["asymmetric"]) for r in scored
                                                      if r.get("evidence", {}).get("22")))
        out[label] = g
    return out


if __name__ == "__main__":
    if "--split-v2" in sys.argv:
        SPLIT = "v2"
    run()
