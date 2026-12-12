"""Interpretable pair-asymmetry evidence for chr9/chr22 (Claude, 2026-11-25). Not a diagnosis, not a probability.

Cytogenetic rationale: in t(9;22) the Ph chromosome der(22) is clearly shorter than the normal 22 and der(9) is longer
than the normal 9, so the two homologues of a pair differ in size. For each pair we measure
    area_ratio   = smaller mask area / larger mask area       (robust to bending)
    length_ratio = shorter upright length / longer upright length
and place each ratio in a reference distribution of NORMAL TVG train-split pairs (learned masks, same pipeline as the
E/F training inputs). A pair is flagged 'asymmetric' when its ratio is below the reference 2.5th percentile.
The reference is computed once with build_reference() into a new outputs/evidence_reference_v1/<stamp> folder.
Real reference panels are never used to build or tune it.
"""
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"outputs/evidence_reference_v1"
LOW_PERCENTILE = 2.5
# Pinned inputs: a newly built reference/cut must not silently change results.
REFERENCE_FILE, REFERENCE_SHA = "20261125_114714_741342/reference.json", "c49322c2e47d7c4dd6bf32acb4b2911bd51a72f77a62d16f4abe768bc2fada70"
CUT_FILE, CUT_SHA = "synthetic_cut_20261125_121953_849819.json", "6cb9172dfdca35bb6adbc85e5fcb8cf8de0736b5166d2a7e8e1cc7f650a6954b"
NOTICE = ("쌍 크기 비대칭은 참고 근거입니다. 촬영 각도, 염색체 굽음, 응축 차이, 마스크 오차로도 생길 수 있으며 "
          "t(9;22) 진단이 아닙니다.")


# --- literature / reference-database basis (documented in outputs/SCOPE_AI_근거_출처_v1.md) ---------------------------
# NCBI Gene / RefSeq GRCh38.p14, retrieved 2026-11-25 via E-utilities:
GRCH38 = dict(chr9_length=138_394_717, chr22_length=50_818_468,            # NC_000009.12, NC_000022.11
              ABL1=(130_713_042, 130_887_674), BCR=(23_180_508, 23_318_036))  # Gene IDs 25 (9q34.12), 613 (22q11.23)
BASIS = [
    dict(claim="Ph is a visibly shortened chromosome 22 in CML",
         source="Nowell PC, Hungerford DA. A minute chromosome in human chronic granulocytic leukemia. Science 1960;132:1497."),
    dict(claim="Ph contained 61+/-1 % as much DNA as a normal 21/22 (DNA amount, not G-band area)",
         source="Rudkin CT, Hungerford DA, Nowell PC. DNA contents of chromosome Ph1 and chromosome 21 in human chronic "
                "granulocytic leukemia. Science 1964;144:1229-1231. PMID 14150328."),
    dict(claim="Ph arises from a reciprocal translocation t(9;22); 9q gains material (9q+)",
         source="Rowley JD. A new consistent chromosomal abnormality in chronic myelogenous leukaemia identified by "
                "quinacrine fluorescence and Giemsa staining. Nature 1973;243:290-293."),
    dict(claim="ABL (9q34) moves to the Ph chromosome",
         source="de Klein A, et al. A cellular oncogene is translocated to the Philadelphia chromosome in chronic "
                "myelocytic leukaemia. Nature 1982;300:765-767."),
    dict(claim="Ph breakpoints cluster in BCR (22q11)",
         source="Groffen J, et al. Philadelphia chromosomal breakpoints are clustered within a limited region, bcr, on "
                "chromosome 22. Cell 1984;36:93-99."),
    dict(claim="Gene positions and chromosome lengths used for the expected size ratios",
         source="NCBI Gene ABL1 (ID 25), BCR (ID 613); RefSeq NC_000009.12, NC_000022.11 (GRCh38.p14)."),
    dict(claim="Karyotype nomenclature t(9;22)(q34;q11.2)",
         source="McGowan-Jordan J, Hastings RJ, Moore S (eds). ISCN 2020. Basel: Karger; 2020."),
    dict(claim="Cut chosen by Youden's J on synthetic TVG data",
         source="Youden WJ. Index for rating diagnostic tests. Cancer 1950;3:32-35."),
]


def expected_ratios():
    """Expected size ratios from DNA length (GRCh38), breakpoints anywhere within BCR and within ABL1.
    der(22) = 22pter->BCR + ABL1->9qter ; der(9) = 9pter->ABL1 + BCR->22qter.
    DNA length is only a proxy for G-banded area (condensation, acrocentric 22p with unassembled rDNA)."""
    g = GRCH38
    out = []
    for b22 in g["BCR"]:
        for b9 in g["ABL1"]:
            der22 = b22+(g["chr9_length"]-b9)
            der9 = b9+(g["chr22_length"]-b22)
            out.append((der22/g["chr22_length"], der9/g["chr9_length"]))
    r22, r9 = [o[0] for o in out], [o[1] for o in out]
    return dict(der22_over_22=(min(r22), max(r22)), der9_over_9=(min(r9), max(r9)),
                smaller_over_larger_chr22=(min(r22), max(r22)),
                smaller_over_larger_chr9=(1/max(r9), 1/min(r9)))


def measure(piece):
    m = piece["mask"]
    rows = np.nonzero(m.any(1))[0]
    return dict(area=int(m.sum()), length=int(np.ptp(rows)+1) if len(rows) else 0)


def pair_ratios(pieces):
    """pieces in order chr9_0, chr9_1, chr22_0, chr22_1 (upright pieces)."""
    ms = [measure(p) for p in pieces]
    out = {}
    for name, (a, b) in (("9", (ms[0], ms[1])), ("22", (ms[2], ms[3]))):
        out[name] = dict(area_ratio=min(a["area"], b["area"])/max(1, max(a["area"], b["area"])),
                         length_ratio=min(a["length"], b["length"])/max(1, max(a["length"], b["length"])),
                         measurements=[a, b])
    return out


def _pinned(name, digest):
    path = OUT/name
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("Pinned evidence file changed: "+name)
    return json.loads(path.read_text(encoding="utf8")) | {"file": "evidence_reference_v1/"+name}


def latest_reference():
    return _pinned(REFERENCE_FILE, REFERENCE_SHA)


def latest_synthetic_cut():
    return _pinned(CUT_FILE, CUT_SHA)


def evidence(pieces, reference=None, synthetic_cut=None):
    reference = reference or latest_reference()
    synthetic_cut = synthetic_cut or latest_synthetic_cut()
    ratios = pair_ratios(pieces)
    exp = expected_ratios()
    result = dict(notice=NOTICE, pairs={},
                  basis=dict(document="outputs/SCOPE_AI_근거_출처_v1.md", citations=BASIS,
                             expected_chr22_ratio=exp["smaller_over_larger_chr22"],
                             expected_chr9_ratio=exp["smaller_over_larger_chr9"],
                             chr9_used=False, chr9_reason="expected der(9) ratio (~0.87) equals normal homologue "
                                                          "variation (TVG median ~0.87); not informative"),
                  reference=None if reference is None else dict(
        file=reference["file"], n_pairs=reference["n_cases"], source=reference["source"]))
    for name, r in ratios.items():
        entry = dict(r)
        if reference is not None:
            for key in ("area_ratio", "length_ratio"):
                ref = np.asarray(reference["values"][name][key])
                entry[key+"_percentile"] = float((ref <= r[key]).mean()*100)
                entry[key+"_low_cut"] = float(np.percentile(ref, LOW_PERCENTILE))
            entry["asymmetric"] = bool(r["area_ratio"] < entry["area_ratio_low_cut"]
                                       and r["length_ratio"] < entry["length_ratio_low_cut"])
        result["pairs"][name] = entry
    if synthetic_cut is not None:
        # EXPLORATORY. Cut value from TVG synthetic data, but the feature and method were chosen after seeing real
        # panels and external figures, where the pre-set 2.5 % rule had flagged few positives. Synthetic sensitivity
        # 0.49 / specificity 0.78. Do not quote 18/18 and 2/10 as performance.
        cut = synthetic_cut["chr22_area_ratio_cut"]
        result["chr22_size_difference"] = dict(
            area_ratio=ratios["22"]["area_ratio"], cut=cut, below_cut=bool(ratios["22"]["area_ratio"] < cut),
            source=synthetic_cut["file"], synthetic_specificity=synthetic_cut["synthetic_specificity"],
            status="exploratory",
            meaning="탐색 기준보다 22번 쌍 크기 차이가 큼 (전좌 판정 아님)" if ratios["22"]["area_ratio"] < cut else
                    "탐색 기준보다 22번 쌍 크기 차이가 작음 (전좌가 없다는 뜻 아님)")
    if reference is not None:
        a9, a22 = result["pairs"]["9"]["asymmetric"], result["pairs"]["22"]["asymmetric"]
        result["summary"] = ("both_pairs_asymmetric" if a9 and a22 else "chr22_pair_asymmetric" if a22 else
                             "chr9_pair_asymmetric" if a9 else "no_pair_asymmetry")
    return result


def evidence_figure(pieces, result=None, height=160):
    """Side-by-side upright chr9 pair and chr22 pair at ONE common scale (so size differences are visible), with the
    measured ratios underneath. Returns base64 PNG for the site's evidence panel. Labels are ASCII to avoid font issues."""
    import base64
    from io import BytesIO
    from PIL import Image, ImageDraw
    result = result or evidence(pieces)
    tallest = max(p["mask"].shape[0] for p in pieces)
    scale = (height-40)/max(1, tallest)
    tiles = []
    for p in pieces:
        g = np.where(p["mask"], p["gray"], 255).clip(0, 255).astype(np.uint8)
        im = Image.fromarray(g).convert("RGB")
        tiles.append(im.resize((max(1, round(im.width*scale)), max(1, round(im.height*scale)))))
    gap, pad = 10, 24
    width = max(360, sum(t.width for t in tiles)+gap*3+pad*3)
    canvas = Image.new("RGB", (width, height+44), "white")
    d = ImageDraw.Draw(canvas)
    x = pad
    for i, t in enumerate(tiles):
        if i == 2:
            x += pad
        canvas.paste(t, (x, height-t.height))
        d.text((x, height+2), ["9a", "9b", "22a", "22b"][i], fill=(0, 0, 0))
        x += t.width+gap
    p9, p22 = result["pairs"]["9"], result["pairs"]["22"]
    line = f"chr9 area {p9['area_ratio']:.2f}   chr22 area {p22['area_ratio']:.2f}"
    flag = result.get("chr22_size_difference")
    if flag:
        line += f"  (cut {flag['cut']:.2f}: {'BELOW' if flag['below_cut'] else 'above'})"
    d.text((pad, height+20), line, fill=(180, 0, 0) if flag and flag["below_cut"] else (0, 0, 0))
    buf = BytesIO()
    canvas.save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def build_synthetic_cut(limit=None, seed=None):
    """Derive a chr22 area-ratio cut from TVG TRAIN data only: synthetic cross_exchange (the E/F training intervention:
    9 cut at 70-90 %, 22 at 30-60 %, tips exchanged) vs the same cases' originals, learned masks.
    Cut = Youden-optimal threshold on area_ratio (flag when ratio < cut). Real panels are not used.
    Writes a new outputs/evidence_reference_v1/synthetic_cut_<stamp>.json. GPU (segmentation)."""
    import compare_segmented_translocation_v3 as comparison
    import review_reference_masks_v8 as review
    from tqdm import tqdm
    _, _, segmentation = review.context(review.DEFAULT_AUDIT)
    predictor = review.Predictor(segmentation)
    baseline_seed = 42 if seed is None else seed
    cases = comparison.synth.original.load_normal_cases("train")[:limit]
    vals = {"original": [], "cross_exchange": []}
    skipped = 0
    for case in tqdm(cases, desc="synthetic exchange pairs"):
        operations, _ = comparison.prepare_case(case, predictor)
        rows, meta = comparison.synth.make_triplet(case, baseline_seed, prepare_fn=operations["learned"])
        if rows is None:
            skipped += 1
            continue
        for row in rows:
            if row["kind"] in vals:
                vals[row["kind"]].append(pair_ratios(row["pieces"])["22"]["area_ratio"])
    neg, pos = np.asarray(vals["original"]), np.asarray(vals["cross_exchange"])
    grid = np.unique(np.concatenate((neg, pos)))
    youden = [((pos < c).mean()+(neg >= c).mean()-1, c) for c in grid]
    j, cut = max(youden)
    out = dict(schema="evidence_synthetic_cut_v1", author="Claude",
               recorded_on=datetime.now().strftime("%Y%m%d_%H%M%S_%f"),
               source="TVG train split, learned masks, make_triplet seed %d (E/F training intervention)" % baseline_seed,
               n_original=int(len(neg)), n_cross=int(len(pos)), skipped=skipped, chr22_area_ratio_cut=float(cut),
               youden_j=float(j), synthetic_sensitivity=float((pos < cut).mean()),
               synthetic_specificity=float((neg >= cut).mean()),
               note="Rule chosen after seeing that chr22 asymmetry separated real panels; the cut VALUE uses TVG only.")
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT/f"synthetic_cut_{out['recorded_on']}.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf8")
    print(json.dumps(out, indent=1))
    return out, path


def build_reference(limit=None):
    """Normal TVG train-split cases (fit + calibration sources), learned masks, upright pieces. GPU (segmentation)."""
    import compare_segmented_translocation_v3 as comparison
    import review_reference_masks_v8 as review
    from tqdm import tqdm
    _, _, segmentation = review.context(review.DEFAULT_AUDIT)
    predictor = review.Predictor(segmentation)
    cases = comparison.synth.original.load_normal_cases("train")[:limit]
    values = {n: {"area_ratio": [], "length_ratio": []} for n in ("9", "22")}
    used, skipped = [], []
    for case in tqdm(cases, desc="normal reference pairs"):
        operations, records = comparison.prepare_case(case, predictor)
        pieces, bad = [], None
        for number in ("9", "22"):
            for box in case["boxes"][number]:
                piece, reason = operations["learned"](None, box)
                if piece is None:
                    bad = reason
                pieces.append(piece)
        if bad:
            skipped.append(dict(source=case["path"].name, reason=bad))
            continue
        for n, r in pair_ratios(pieces).items():
            values[n]["area_ratio"].append(r["area_ratio"])
            values[n]["length_ratio"].append(r["length_ratio"])
        used.append(case["path"].name)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder = OUT/stamp
    folder.mkdir(parents=True, exist_ok=False)
    ref = dict(schema="evidence_reference_v1", author="Claude", recorded_on=stamp,
               source="TVG train split normal cases, learned masks (segmentation c8f7b51a...), upright pieces",
               n_cases=len(used), skipped=skipped, used_sources=used, values=values,
               low_percentile=LOW_PERCENTILE,
               summary={n: {k: dict(p2_5=float(np.percentile(v, 2.5)), median=float(np.median(v)))
                            for k, v in d.items()} for n, d in values.items()},
               limitations=["TVG metaphase photos with learned masks; printed karyograms and other mask methods differ",
                            "Normal reference only; no t(9;22) positives used", "Not a diagnostic cut-off"])
    (folder/"reference.json").write_text(json.dumps(ref, indent=1), encoding="utf8")
    print("used", len(used), "skipped", len(skipped), "->", folder)
    print(json.dumps(ref["summary"], indent=1))
    return ref, folder
