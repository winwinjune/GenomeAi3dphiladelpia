"""Step-2 input-quality comparison (Claude, 2026-11-24). Read-only.

Reads the saved, user-reviewed masks of the 13 real-evidence panels and measures
technical input properties only: scale, length, band-profile contrast, sharpness,
foreground/background contrast. No model, no inference, no training, no thresholds.
Writes a NEW timestamped folder under outputs/input_quality_v29; never overwrites.

Upright rotation and canvas construction copy compare_segmented_translocation_v3.upright_mask
and synthetic_pair_v2.images (their SHA256 is recorded) so the canvases match what the
fixed E/F pipeline received, without importing the model stack.

Jupyter:
    import sys; sys.path.insert(0, r'C:\\Users\\sdfg0\\Documents\\Codex\\2026-11-04\\rmw\\work')
    import input_quality_v29 as q; report, folder = q.run(); q.show(folder)
"""
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.signal import find_peaks

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/input_quality_v29"
COMPARISON = ROOT / "outputs/real_evidence_v26/comparison.json"
REVIEWS = [
    "outputs/reference_miss_audit_v7/20261122_001952_641349/manual_review_v8",
    "outputs/remaining_reference_review_v27",
    "outputs/paper_evidence_v17/mask_review_v19",
    "outputs/paper_evidence_v20/mask_review_v22",
    "outputs/paper_evidence_v23/mask_review_v25",
    "outputs/source_matched_controls_v13/grayscale_candidate/mask_review_v15",
]
COPIED_FROM = ["work/compare_segmented_translocation_v3.py", "work/synthetic_pair_v2.py"]
E = "E_length_negative_shape_positive"
F = "F_style_augmented_fit_same_calibration"
GROUPS = {  # descriptive grouping from saved results only
    "CELL_Atlas_CML": "missed_both", "CELL_Atlas_ALL": "missed_both",
    "Mroczkowska_2022_patient": "missed_both", "Vinhas_2018_patient": "missed_both",
    "T922_CML": "hit_both", "Massimino_2019_diagnosis": "hit_both",
    "Liu_2016_Fig1": "hit_E_only", "Ai_2015_Fig1": "hit_E_only",
    "Wellcome": "held_frame_overflow",
    "Liu_2016_Fig4A": "negative_panel", "Massimino_2019_February_2017": "negative_panel",
    "Massimino_2019_January_2019": "negative_panel", "Wellcome_zd7rdetc_via_NHS": "negative_panel",
}
MODEL_INPUT = 224
BAND_PROMINENCE = 8.0  # gray levels; fixed before looking at results


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def upright_mask(gray, mask):  # copy of compare_segmented_translocation_v3.upright_mask
    y, x = np.nonzero(mask)
    if len(x) < 20:
        return None
    vx, vy = np.linalg.eigh(np.cov(np.vstack((x-x.mean(), y-y.mean()))))[1][:, -1]
    base = np.degrees(np.arctan2(vy, vx))
    pad = max(gray.shape)
    g = np.pad(np.where(mask, gray, 255), pad, constant_values=255)
    m = np.pad(mask.astype(float), pad)
    best = None
    for angle in (base-90, 90-base, base+90, -base-90):
        rotated = ndi.rotate(m, angle, reshape=False, order=1) > .5
        yy, xx = np.nonzero(rotated)
        if not len(yy):
            continue
        ratio = (np.ptp(yy)+1)/(np.ptp(xx)+1)
        if best is None or ratio > best[0]:
            best = ratio, angle, rotated, yy, xx
    if best is None:
        return None
    _, angle, rotated, yy, xx = best
    region = slice(yy.min(), yy.max()+1), slice(xx.min(), xx.max()+1)
    gray = ndi.rotate(g, angle, reshape=False, order=1, cval=255)[region]
    return {"gray": gray, "mask": rotated[region]}


def canvas(piece, side):  # copy of synthetic_pair_v2.images for one piece
    pixels = np.where(piece["mask"], piece["gray"], 255).clip(0, 255).astype(np.uint8)
    crop = Image.fromarray(pixels).convert("RGB")
    out = Image.new("RGB", (side, side), "white")
    out.paste(crop, ((side-crop.width)//2, (side-crop.height)//2))
    return out


def latest(record_dir):  # same rule as mask_annotation_store._latest
    files = sorted(record_dir.glob("*.json"))
    return json.loads(files[-1].read_text(encoding="utf8")) if files else None


def measure(gray_crop, mask, piece, side):
    g, m = piece["gray"].astype(np.float32), piece["mask"]
    length = int(m.shape[0])
    widths = m.sum(1)
    rows = widths >= 2
    profile = np.array([g[i][m[i]].mean() for i in range(len(m)) if rows[i]])
    scale = MODEL_INPUT / side
    # Dark G-bands = local minima of mean intensity along the upright axis.
    smooth = ndi.gaussian_filter1d(profile, 1.0) if len(profile) > 3 else profile
    minima, _ = find_peaks(-smooth, prominence=BAND_PROMINENCE) if len(smooth) > 3 else ([], None)
    inner = ndi.binary_erosion(mask, iterations=1)
    lap = ndi.laplace(gray_crop)[inner] if inner.sum() >= 10 else np.array([np.nan])
    ring = ndi.binary_dilation(mask, iterations=6) & ~ndi.binary_dilation(mask, iterations=2)
    fg = float(np.median(gray_crop[mask]))
    bg = float(np.median(gray_crop[ring])) if ring.any() else float("nan")
    return dict(
        native_length_px=length, native_median_width_px=float(np.median(widths[widths > 0])),
        area_px=int(m.sum()), canvas_side=side, scale_to_224=scale,
        length_at_224_px=length*scale, width_at_224_px=float(np.median(widths[widths > 0]))*scale,
        canvas_fill_length=length/side,
        profile_range_p5_p95=float(np.percentile(profile, 95)-np.percentile(profile, 5)),
        profile_std=float(profile.std()), fg_median=fg, ring_bg_median=bg, fg_bg_contrast=bg-fg,
        dark_bands=int(len(minima)), dark_bands_per_100px_224=len(minima)/max(length*scale, 1)*100,
        native_px_per_band=(length/len(minima)) if len(minima) else None,
        laplacian_var_inside=float(np.var(lap)),
    )


def run():
    comp = json.loads(COMPARISON.read_text(encoding="utf8"))
    rows = {r["source"]: r for r in comp["rows"]}
    v27_masks = {v["id"]: v for r in comp["rows"] for model in ("models", "sensitivity_models")
                 for p in (r.get(model) or {}).values() if p and p.get("mask_versions")
                 for v in p["mask_versions"]}
    inputs = {str(COMPARISON.relative_to(ROOT)): sha256(COMPARISON)}
    for rel in COPIED_FROM:
        inputs[rel] = sha256(ROOT/rel)
    sources, sheets = {}, {}
    for rel in REVIEWS:
        folder = ROOT/rel
        manifest = json.loads((folder/"manifest.json").read_text(encoding="utf8"))
        inputs[rel+"/manifest.json"] = sha256(folder/"manifest.json")
        for task in manifest["tasks"]:
            src = task["source"]
            side = manifest["canvas_sides"][src]
            rec = latest(folder/"records"/task["id"])
            if rec is None or rec["status"] != "reviewed":
                raise ValueError("Not a reviewed mask: "+task["id"])
            mpath = folder/"records"/task["id"]/rec["mask_file"]
            msha = sha256(mpath)
            if task["id"] in v27_masks and v27_masks[task["id"]]["sha256"] != msha:
                raise ValueError("Mask differs from the scored version: "+task["id"])
            image = Image.open(task["path"])
            info = sources.setdefault(src, dict(
                source=src, group=GROUPS[src], panel_label=rows[src]["expected_panel_label"],
                group_id=rows[src]["group_id"], image_path=task["path"], image_size=list(image.size),
                image_mode=image.mode, source_sha256=sha256(task["path"]), canvas_side=side,
                review_folder=rel, chromosomes=[]))
            if info["source_sha256"] != task["source_sha256"]:
                raise ValueError("Source image changed: "+src)
            rgb = np.asarray(image.crop(task["bounds"]).convert("RGB"), dtype=np.float32)
            gray = np.asarray(image.crop(task["bounds"]).convert("L"), dtype=np.float32)
            mask = np.asarray(Image.open(mpath)) > 0
            if mask.shape != gray.shape:
                raise ValueError("Mask coordinates changed: "+task["id"])
            piece = upright_mask(gray, mask)
            if piece is None:
                raise ValueError("Mask cannot be rotated: "+task["id"])
            entry = dict(id=task["id"], number=task["number"], index=task["index"],
                         mask_file=rec["mask_file"], mask_sha256=msha,
                         touches_crop_edge=rec.get("touches_crop_edge"),
                         overflows_canvas=max(piece["gray"].shape) > side,
                         color_channel_spread=float(np.abs(rgb - rgb.mean(2, keepdims=True))[mask].mean()))
            entry.update(measure(gray, mask, piece, side))
            info["chromosomes"].append(entry)
            sheets.setdefault(src, []).append((task["number"], task["index"], canvas(piece, side)))
    for src, info in sources.items():
        ch = sorted(info["chromosomes"], key=lambda c: (int(c["number"]), c["index"]))
        info["chromosomes"] = ch
        L = {n: [c["native_length_px"] for c in ch if c["number"] == n] for n in ("9", "22")}
        pair = lambda v: abs(v[0]-v[1])/max(v) if len(v) == 2 else None
        info["summary"] = dict(
            chr9_pair_length_diff=pair(L["9"]), chr22_pair_length_diff=pair(L["22"]),
            chr22_to_chr9_mean_length=float(np.mean(L["22"])/np.mean(L["9"])),
            scale_to_224=MODEL_INPUT/info["canvas_side"],
            min_length_at_224=min(c["length_at_224_px"] for c in ch),
            median_profile_range=float(np.median([c["profile_range_p5_p95"] for c in ch])),
            median_dark_bands_chr9=float(np.median([c["dark_bands"] for c in ch if c["number"] == "9"])),
            median_dark_bands_chr22=float(np.median([c["dark_bands"] for c in ch if c["number"] == "22"])),
            median_fg_bg_contrast=float(np.median([c["fg_bg_contrast"] for c in ch])),
            median_laplacian_var=float(np.median([c["laplacian_var_inside"] for c in ch])),
            color_source=bool(max(c["color_channel_spread"] for c in ch) > 3.0),
            any_overflow=any(c["overflows_canvas"] for c in ch))
        info["scores"] = {k: (rows[src].get(m) or {}).get(k) for m in ("models",) for k in (E, F)}
        info["scores"] = {k: (v or {}).get("score") for k, v in info["scores"].items()}
        if src == "Wellcome":
            info["scores_note"] = "primary frame held; sensitivity 479px E/F in comparison.json"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder = OUT/stamp
    folder.mkdir(parents=True, exist_ok=False)
    order = [s for g in ("missed_both", "hit_both", "hit_E_only", "held_frame_overflow", "negative_panel")
             for s in sorted(sources) if sources[s]["group"] == g]
    report = dict(schema="input_quality_v29", recorded_on=stamp, author="Claude",
                  purpose="read-only technical input comparison; not a model evaluation",
                  model_input_side=MODEL_INPUT, band_prominence_gray=BAND_PROMINENCE,
                  sources=[sources[s] for s in order], input_files_sha256=inputs,
                  training_started=False, new_inference_started=False,
                  limitations=[
                      "Technical image metrics only; they do not measure translocation evidence",
                      "Band count uses a fixed prominence on a mean-intensity profile; ISCN band level not assessed",
                      "Masks are user-reviewed drafts, not pixel ground truth",
                      "13 panels, not 13 patients; Liu and Massimino timepoints share patients",
                      "Associations here are descriptive (n tiny); no causal claim about model misses"])
    (folder/"report.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    # Contact sheet: exactly the canvas each chromosome occupies, resized to model input.
    tile, pad, label_h = 112, 4, 0
    sheet = Image.new("RGB", (pad + 4*(tile+pad), pad + len(order)*(tile+pad)), "lightgray")
    for r, src in enumerate(order):
        for c, (_, _, im) in enumerate(sorted(sheets[src], key=lambda t: (int(t[0]), t[1]))):
            sheet.paste(im.resize((MODEL_INPUT, MODEL_INPUT), Image.BILINEAR).resize((tile, tile)),
                        (pad + c*(tile+pad), pad + r*(tile+pad)))
    sheet.save(folder/"model_view_contact_sheet.png")
    fmt = lambda v, d=2: "-" if v is None else (f"{v:.{d}f}" if isinstance(v, float) else str(v))
    lines = ["# 입력 품질 비교 v29 (읽기 전용)", "",
             f"{stamp}. Claude 작성. 저장된 사용자 검토 마스크만 사용. 모델 추론·학습·기준 변경 없음.", "",
             "| 출처 | 그룹 | 라벨 | canvas | 224 배율 | 최소 길이@224 | 9쌍 길이차 | 22쌍 길이차 | 22/9 길이비 | 밴드 프로파일 범위 | 어두운 밴드 9/22 | 전경-배경 대비 | 라플라시안 분산 | 컬러 | E | F |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|---:|---:|"]
    for src in order:
        s, m = sources[src], sources[src]["summary"]
        lines.append(f"| {src} | {s['group']} | {s['panel_label']} | {s['canvas_side']} | {m['scale_to_224']:.2f} | "
                     f"{m['min_length_at_224']:.0f} | {fmt(m['chr9_pair_length_diff'])} | {fmt(m['chr22_pair_length_diff'])} | "
                     f"{m['chr22_to_chr9_mean_length']:.2f} | {m['median_profile_range']:.1f} | "
                     f"{m['median_dark_bands_chr9']:.1f}/{m['median_dark_bands_chr22']:.1f} | {m['median_fg_bg_contrast']:.1f} | "
                     f"{m['median_laplacian_var']:.0f} | {'예' if m['color_source'] else '아니오'} | "
                     f"{fmt(s['scores'][E], 3)} | {fmt(s['scores'][F], 3)} |")
    lines += ["", "열 순서: 모델 화면은 chr9_0, chr9_1, chr22_0, chr22_1 (`model_view_contact_sheet.png`, 행 순서는 위 표와 같음).",
              "", "제한: " + " / ".join(report["limitations"])]
    (folder/"report.md").write_text("\n".join(lines)+"\n", encoding="utf8")
    print("저장:", folder)
    return report, folder


def show(folder):
    from IPython.display import Markdown, Image as IPImage, display
    display(Markdown((Path(folder)/"report.md").read_text(encoding="utf8")))
    display(IPImage(filename=str(Path(folder)/"model_view_contact_sheet.png")))


if __name__ == "__main__":
    run()
