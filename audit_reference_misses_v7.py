"""Audit missed reference positives; score decomposition is arithmetic, not causality."""
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

import compare_segmented_translocation_v3 as comparison
from evaluate_box_mask_v1 import Predictor
from evaluate_normal37_v3 import score
from train_synthetic_pair_v2 import ImageFeatures, reference_cases, sha256

ROOT = Path(__file__).resolve().parents[1]
MODEL = "E_length_negative_shape_positive"


def roles():
    result = {}
    for name in ("cell_atlas_v2_comparison.json", "published_gband_v2_comparison.json"):
        for row in json.loads((ROOT/"outputs"/name).read_text())["results"]:
            result[(row["source_id"], row["chromosome"].removeprefix("chr"))] = row["boxes_xyxy"]
    return result


def contributions(feature, head):
    z = feature.astype(np.float32).copy()
    z -= head["mean"]
    z /= head["scale"]
    first = float(z[:1024] @ head["weights"][:1024])
    second = float(z[1024:] @ head["weights"][1024:])
    bias = float(head["bias"])
    return {"chr9_standardized_feature_term": first, "chr22_standardized_feature_term": second,
            "bias": bias, "sum": first+second+bias,
            "warning": "Linear standardized feature terms; not biological importance or lesion location"}


def run(training_folder):
    training_folder = Path(training_folder)
    training = json.loads((training_folder/"report.json").read_text())
    if training["limit_training_sources"] is not None:
        raise ValueError("Use the full v6 run")
    expansion_folder = Path(training["input_expansion"])
    expansion = json.loads((expansion_folder/"report.json").read_text())
    baseline = json.loads((Path(expansion["input_comparison"])/"report.json").read_text())
    segmentation = Path(baseline["segmentation_folder"])
    if sha256(segmentation/"best.pt") != training["segmentation_checkpoint_sha256"]:
        raise ValueError("Segmentation model changed")
    encoder_path = Path(r"C:\chromosome_ai\tvg_stage2\models\number_652_dual_finetune_v1\best.pth")
    if sha256(encoder_path) != training["encoder_checkpoint_sha256"]:
        raise ValueError("Image encoder changed")
    with np.load(training_folder/f"{MODEL}_head.npz", allow_pickle=False) as f:
        head = {k: f[k].copy() for k in f.files}
    expected = {r["source"]: r for r in training["evaluations"][MODEL]["reference_results"]}
    missed = [name for name,row in expected.items() if not row["flagged"]]
    predictor, encoder = Predictor(segmentation), ImageFeatures()
    cases, role_map = reference_cases(), roles()
    folder = ROOT/"outputs/reference_miss_audit_v7"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True, exist_ok=False)
    report = {"input_training": str(training_folder.resolve()), "model": MODEL,
              "head_sha256": sha256(training_folder/f"{MODEL}_head.npz"),
              "threshold": float(head["threshold"]), "missed_sources": missed, "cases": [],
              "limitations": ["Only three reused reference positives, no pixel ground truth",
                              "Heuristic input scoring is a preprocessing sensitivity check, not an approved repair",
                              "Linear contribution signs are not causal or biological explanations",
                              "No retraining, threshold tuning, diagnosis, or deployment"]}
    stored_features, feature_names, methods = [], [], []
    for name in missed:
        case = cases[name]
        operations, records = comparison.prepare_case(case, predictor)
        pieces = {arm: [] for arm in comparison.ARMS}
        for arm in comparison.ARMS:
            for number in ("9", "22"):
                for box in case["boxes"][number]:
                    piece, reason = operations[arm](None, box)
                    if reason:
                        raise ValueError(f"Reference preprocessing changed: {name}/{arm}/{reason}")
                    pieces[arm].append(piece)
        side = max(max(p["gray"].shape) for ps in pieces.values() for p in ps)+12
        row = {"source": name, "input_sha256": sha256(case["path"]), "crop_details": [],
               "saved_score": expected[name]["score"], "scores": {}, "linear_terms": {}}
        for arm in comparison.ARMS:
            feature = encoder(comparison.synth.images(pieces[arm], side))
            value = score(feature, head)
            row["scores"][arm] = {"score": value, "exceeds_threshold": value>float(head["threshold"])}
            row["linear_terms"][arm] = contributions(feature, head)
            if not np.isclose(row["linear_terms"][arm]["sum"],value,atol=1e-4):
                raise ValueError("Linear decomposition does not sum to score")
            stored_features.append(feature);feature_names.append(name);methods.append(arm)
        if not np.isclose(row["scores"]["learned"]["score"], expected[name]["score"], atol=.02):
            raise ValueError("Learned input score does not reproduce saved result")
        with Image.open(case["path"]) as source:
            photo = source.convert("RGB")
        visuals=[]
        k=0
        for number in ("9", "22"):
            for index,box in enumerate(case["boxes"][number]):
                predicted = predictor.predict(photo, box)
                known = role_map.get((name,number),{})
                role = next((r for r,b in known.items() if list(b)==list(box)), "unconfirmed")
                detail={"number":number,"index":index,"source_role":role,"box":box,
                        "original_box_size":[box[2]-box[0],box[3]-box[1]],
                        "mask":predicted["record"],
                        "upright_size":[int(pieces["learned"][k]["gray"].shape[1]),int(pieces["learned"][k]["gray"].shape[0])]}
                row["crop_details"].append(detail)
                visuals.append((box,detail,predicted,comparison.synth.images([pieces["learned"][k]],side)[0]))
                k+=1
        row["review_flag_counts"] = dict(__import__('collections').Counter(f for d in row["crop_details"] for f in d["mask"]["flags"]))
        report["cases"].append(row)
        _figure(name,visuals,row,head,folder)
    (folder/"report.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    np.savez_compressed(folder/"reference_features.npz",features=np.asarray(stored_features),
                        sources=np.asarray(feature_names),methods=np.asarray(methods))
    print("E threshold:",float(head["threshold"]))
    for row in report["cases"]:
        print(row["source"],"learned",round(row["scores"]["learned"]["score"],3),
              "heuristic",round(row["scores"]["heuristic"]["score"],3),"mask flags",row["review_flag_counts"])
    print("Saved:",folder)
    return report,folder


def _figure(name,visuals,row,head,folder):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    fig,axes=plt.subplots(4,4,figsize=(12,11))
    for i,(box,detail,predicted,model_input) in enumerate(visuals):
        gray=predicted["old"]["gray"]
        for j in range(3):axes[i,j].imshow(gray,cmap="gray",vmin=0,vmax=255)
        left,top=predicted["old"]["bounds"][:2]
        axes[i,0].add_patch(Rectangle((box[0]-left,box[1]-top),box[2]-box[0],box[3]-box[1],fill=False,edgecolor="red"))
        if predicted["raw"].any():axes[i,1].contour(predicted["raw"],[.5],colors=["limegreen"],linewidths=1)
        axes[i,2].imshow(np.where(predicted["selected"],gray,255),cmap="gray",vmin=0,vmax=255)
        axes[i,3].imshow(model_input)
        titles=[f"chr{detail['number']} / {detail['source_role']}","Raw model mask","Selected pixels","Upright model input"]
        for j in range(4):axes[i,j].set_title(titles[j],fontsize=9);axes[i,j].axis("off")
    fig.suptitle(f"{name} / E score {row['scores']['learned']['score']:.3f} / threshold {float(head['threshold']):.3f}")
    fig.tight_layout();fig.savefig(folder/f"{name}_review.png",dpi=135);plt.close(fig)


def show_case(folder,source):
    from IPython.display import display,Image as DisplayImage
    report=json.loads((Path(folder)/"report.json").read_text())
    if source not in report["missed_sources"]:raise ValueError("Choose a missed source from report")
    display(DisplayImage(filename=str(Path(folder)/f"{source}_review.png")))
