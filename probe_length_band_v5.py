"""Fixed-model diagnostic interventions; synthetic variants are not disease labels."""
import importlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

import compare_segmented_translocation_v3 as comparison
from evaluate_box_mask_v1 import Predictor
from evaluate_normal37_v3 import score
from train_synthetic_pair_v2 import ImageFeatures, sha256

ROOT = Path(__file__).resolve().parents[1]
KINDS = ("original", "sham_rejoin", "cross_exchange", "length_only",
         "shape_preserved_self", "shape_preserved_exchange")


def map_bands(donor, recipient):
    """Map donor transverse intensity profiles into the recipient's fixed mask."""
    gray = recipient["gray"].copy()
    valid = np.flatnonzero(donor["mask"].any(1))
    if not len(valid):
        raise ValueError("Donor fragment has no visible pixels")
    for y in range(gray.shape[0]):
        target_x = np.flatnonzero(recipient["mask"][y])
        if not len(target_x):
            continue
        sy = round(y*(donor["gray"].shape[0]-1)/max(1, gray.shape[0]-1))
        sy = int(valid[np.argmin(np.abs(valid-sy))])
        source_x = np.flatnonzero(donor["mask"][sy])
        values = donor["gray"][sy, source_x]
        gray[y, target_x] = np.interp(np.linspace(0, 1, len(target_x)), np.linspace(0, 1, len(values)), values)
    return {"gray": gray, "mask": recipient["mask"].copy()}


def resize_length(piece, height):
    width = piece["gray"].shape[1]
    return {"gray": np.asarray(Image.fromarray(piece["gray"].astype(np.float32)).resize((width, height), Image.Resampling.BILINEAR)),
            "mask": np.asarray(Image.fromarray(piece["mask"].astype(np.uint8)*255).resize((width, height), Image.Resampling.NEAREST)) > 127}


def variants(rows, meta):
    result = {r["kind"]: r["pieces"] for r in rows}
    original = result["original"]
    first, second = meta["changed_indices"]
    top9, tip9 = comparison.synth.original.split_at(original[first], meta["fractions"][0])
    top22, tip22 = comparison.synth.original.split_at(original[second], meta["fractions"][1])
    length_only, self_join, fixed_exchange = list(original), list(original), list(original)
    for index in (first, second):
        length_only[index] = resize_length(original[index], result["cross_exchange"][index]["gray"].shape[0])
    self_join[first] = comparison.synth.reconnect(top9, map_bands(tip9, tip9))
    self_join[second] = comparison.synth.reconnect(top22, map_bands(tip22, tip22))
    fixed_exchange[first] = comparison.synth.reconnect(top9, map_bands(tip22, tip9))
    fixed_exchange[second] = comparison.synth.reconnect(top22, map_bands(tip9, tip22))
    for index in range(4):
        if not np.array_equal(fixed_exchange[index]["mask"], original[index]["mask"]):
            raise ValueError("Shape-preserved intervention changed silhouette")
        if not np.allclose(self_join[index]["gray"], result["sham_rejoin"][index]["gray"], atol=1e-5):
            raise ValueError("Self-map control does not reproduce sham")
    result.update(length_only=length_only, shape_preserved_self=self_join, shape_preserved_exchange=fixed_exchange)
    return result


def run(expansion_folder, limit=None):
    importlib.reload(comparison.synth)
    expansion_folder = Path(expansion_folder)
    expansion = json.loads((expansion_folder/"report.json").read_text())
    if expansion["limit_additional_per_partition"] is not None:
        raise ValueError("Use the full v4 expansion run")
    baseline = json.loads((Path(expansion["input_comparison"])/"report.json").read_text())
    if sha256(Path(baseline["segmentation_folder"])/"best.pt") != baseline["segmentation_checkpoint_sha256"]:
        raise ValueError("Segmentation weights changed")
    if sha256(Path(r"C:\chromosome_ai\tvg_stage2\models\number_652_dual_finetune_v1\best.pth")) != baseline["encoder_checkpoint_sha256"]:
        raise ValueError("Image encoder changed")
    heads = {}
    for name in expansion["variants"]:
        with np.load(expansion_folder/f"{name}_head.npz", allow_pickle=False) as f:
            heads[name] = {k: f[k].copy() for k in f.files}
    predictor, encoder = Predictor(baseline["segmentation_folder"]), ImageFeatures()
    cases = comparison.synth.original.load_normal_cases("validation")
    if limit is not None: cases = cases[:limit]
    rows, excluded, preview, stored_features = [], [], [], []
    for case in tqdm(cases, desc="Length / band diagnostic probes"):
        digest = sha256(case["path"])
        if baseline["source_hashes"].get(digest) != {"split": "validation", "source": case["path"].name}:
            raise ValueError("Source identity changed")
        operations, records = comparison.prepare_case(case, predictor)
        generated, metadata = {}, {}
        for arm in comparison.ARMS:
            generated[arm], metadata[arm] = comparison.synth.make_triplet(case, baseline["seed"], prepare_fn=operations[arm])
        if generated["learned"] is None:
            excluded.append({"source": case["path"].name, "reason": metadata["learned"]})
            continue
        v = variants(generated["learned"], metadata["learned"])
        side = max(metadata[a]["canvas_side"] for a in comparison.ARMS if generated[a] is not None)
        if any(max(p["gray"].shape)>side for ps in v.values() for p in ps):
            raise ValueError("Variant does not fit the fixed input frame")
        for kind in KINDS:
            feature = encoder(comparison.synth.images(v[kind], side))
            row = {"source": case["path"].name, "kind": kind,
                   "scores": {name: score(feature, head) for name, head in heads.items()},
                   "heights": [int(p["gray"].shape[0]) for p in v[kind]],
                   "mask_review_needed": any(r["review_flags"] for r in records["learned"])}
            rows.append(row)
            stored_features.append(feature)
        if len(preview)<2: preview.append({"source": case["path"].name, "variants": v, "side": side})
    summary = {}
    for name, head in heads.items():
        controls = {r["source"]: r["scores"][name] for r in rows if r["kind"] == "original"}
        summary[name] = {}
        threshold = float(head["threshold"])
        for kind in KINDS:
            subset = [r for r in rows if r["kind"] == kind]
            scores = [r["scores"][name] for r in subset]
            summary[name][kind] = {"count": len(scores), "threshold_exceeded": sum(s>threshold for s in scores),
                "median_score": float(np.median(scores)) if scores else None,
                "median_paired_delta_vs_original": float(np.median([r["scores"][name]-controls[r["source"]] for r in subset])) if subset else None,
                "new_flags_vs_original": sum(r["scores"][name]>threshold and controls[r["source"]]<=threshold for r in subset),
                "removed_flags_vs_original": sum(r["scores"][name]<=threshold and controls[r["source"]]>threshold for r in subset)}
    folder = ROOT/"outputs/length_band_probes_v5"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True, exist_ok=False)
    report = {"purpose": "fixed_model_response_diagnostics_not_disease_accuracy", "input_expansion": str(expansion_folder.resolve()),
              "head_sha256": {name: sha256(expansion_folder/f"{name}_head.npz") for name in heads},
              "segmentation_checkpoint_sha256": baseline["segmentation_checkpoint_sha256"],
              "encoder_checkpoint_sha256": baseline["encoder_checkpoint_sha256"],
              "limit": limit, "attempted_photos": len(cases), "scored_photos": len({r["source"] for r in rows}),
              "excluded": excluded, "summary": summary, "results": rows,
              "thresholds": {name: float(head["threshold"]) for name,head in heads.items()},
              "limitations": ["No fitting or threshold changes; repeated development validation only",
                              "Length-only resampling also changes band spacing and interpolation",
                              "Shape-preserved exchange remaps donor intensity profiles, not genomic material",
                              "Self-map sham controls mapping identity but cannot remove every donor-specific artifact",
                              "These tests do not establish exclusive reliance on length or diagnose translocation",
                              "Mask-review flags remain; no website update or clinical confidence estimate"]}
    (folder/"report.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    np.savez_compressed(folder/"features.npz", features=np.asarray(stored_features),
                        sources=np.asarray([r["source"] for r in rows]), kinds=np.asarray([r["kind"] for r in rows]))
    _preview(preview, folder)
    print("Scored source photos:",report["scored_photos"],"excluded:",len(excluded))
    for name, values in summary.items():
        print(name,{kind: f"{v['threshold_exceeded']}/{v['count']}" for kind,v in values.items()})
    print("Saved:", folder)
    return report, folder


def _preview(examples, folder):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(KINDS),len(examples),figsize=(13,12),squeeze=False)
    for col, example in enumerate(examples):
        side=example["side"]
        for row, kind in enumerate(KINDS):
            pictures=comparison.synth.images(example["variants"][kind],side)
            strip=Image.new("RGB",(side*4,side),"white")
            for i,picture in enumerate(pictures):strip.paste(picture,(side*i,0))
            axes[row,col].imshow(strip);axes[row,col].axis("off")
            axes[row,col].set_title(example["source"]+" / "+kind,fontsize=9)
    fig.tight_layout();fig.savefig(folder/"probe_preview.png",dpi=140);plt.close(fig)


def show_preview(folder):
    from IPython.display import display, Image as DisplayImage
    display(DisplayImage(filename=str(Path(folder)/"probe_preview.png")))
