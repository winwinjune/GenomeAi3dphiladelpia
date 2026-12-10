import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import timm
import torch
from PIL import Image
from sklearn.neighbors import NearestNeighbors
from torchvision import transforms


workspace = Path(__file__).resolve().parents[1]
project = Path(r"C:\chromosome_ai")
checkpoint_path = project / "tvg_stage2/models/number_652_dual_finetune_v1/best.pth"
baseline_path = project / (
    "philadelphia_data/features/finetuned652_single_preserved_v2/"
    "normal_knn5_cosine_v2.pt"
)

sources = {
    "CELL_Atlas_CML": {
        "image": "cell_atlas_cml_partial.jpg",
        "source_url": (
            "https://www.leukemia-cell.org/atlas/index.php?pg=images--"
            "myeloproliferative-neoplasms--chronic-myeloid-leukaemia-bcr-abl1-positive--chronic-phase"
        ),
        "image_url": "https://www.leukemia-cell.org/atlas/res/photogallery/fig-2.jpg",
        "boxes": {
            "chr9": {"normal_homolog": (269, 250, 389, 535), "derivative": (390, 228, 518, 590)},
            "chr22": {"normal_homolog": (760, 425, 871, 590), "derivative": (661, 429, 758, 568)},
        },
    },
    "CELL_Atlas_ALL": {
        "image": "cell_atlas_all_partial.jpg",
        "source_url": (
            "https://www.leukemia-cell.org/atlas/index.php?pg=images--"
            "precursor-lymphoid-neoplasms--b-lymphoblastic-leukaemia-lymphoma-"
            "recurrent-genetic-abnormalities--t-9-22-q34-1-q11-2-bcr-abl1"
        ),
        "image_url": "https://www.leukemia-cell.org/atlas/res/photogallery/t-9-22-c910-fig2.jpg",
        "boxes": {
            "chr9": {"normal_homolog": (309, 290, 432, 513), "derivative": (432, 300, 560, 529)},
            "chr22": {"normal_homolog": (750, 406, 856, 525), "derivative": (663, 405, 749, 500)},
        },
    },
}


parser = argparse.ArgumentParser()
parser.add_argument("--sources", type=Path)
parser.add_argument("--output", type=Path, default=workspace / "outputs" / "cell_atlas_v2_comparison.json")
args = parser.parse_args()
if args.sources:
    sources = json.loads(args.sources.read_text(encoding="utf-8"))


def prepare_crop(crop):
    margin = max(2, int(np.ceil(max(crop.size) * 0.08)))
    side = max(crop.size) + 2 * margin
    canvas = Image.new("RGB", (side, side), "white")
    canvas.paste(crop, ((side - crop.width) // 2, (side - crop.height) // 2))
    return canvas


preprocess = transforms.Compose([
    transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BILINEAR, antialias=True),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

baseline = torch.load(baseline_path, map_location="cpu", weights_only=True)
metadata = baseline["feature_metadata"]
assert metadata["input_method"] == "raw_bbox_no_mask_square_pad_8percent_min2"
assert metadata["feature_method"] == "finetuned_encoder_single_view"
assert str(preprocess) == metadata["preprocessing"]
with checkpoint_path.open("rb") as checkpoint_file:
    checkpoint_hash = hashlib.file_digest(checkpoint_file, "sha256").hexdigest()
assert checkpoint_hash == metadata["checkpoint_sha256"]

checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True, mmap=True)
encoder = timm.create_model("vit_large_patch16_224", pretrained=False, num_classes=0, global_pool="avg")
encoder.load_state_dict({
    name.removeprefix("encoder."): tensor
    for name, tensor in checkpoint["model"].items()
    if name.startswith("encoder.")
}, strict=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
encoder.requires_grad_(False).eval().to(device)

neighbors = {
    chromosome: NearestNeighbors(n_neighbors=baseline["k"], metric="cosine", algorithm="brute").fit(
        reference["features"].float().numpy()
    )
    for chromosome, reference in baseline["references"].items()
}

results = []
for source_id, source in sources.items():
    with Image.open(workspace / "work" / source["image"]) as original:
        if "image_size" in source:
            assert tuple(source["image_size"]) == original.size, (source_id, original.size)
        for chromosome, boxes in source["boxes"].items():
            inputs = []
            for box in boxes.values():
                left, top, right, bottom = box
                assert 0 <= left < right <= original.width and 0 <= top < bottom <= original.height
                crop = original.crop(box).convert("RGB")
                # The only colored annotations in these panels are the red arrows.
                rgb = np.asarray(crop).astype(np.int16)
                assert not ((rgb[..., 0] - rgb[..., 1] > 40) & (rgb[..., 0] - rgb[..., 2] > 40)).any()
                inputs.append(preprocess(prepare_crop(crop)))
            with torch.inference_mode():
                features = encoder(torch.stack(inputs).to(device)).cpu().float()
            assert features.shape == (2, 1024) and torch.isfinite(features).all().item()
            distance, _ = neighbors[chromosome].kneighbors(features.numpy())
            scores = dict(zip(boxes, np.clip(distance, 0, 2).mean(axis=1).tolist()))
            result = {
                "source_id": source_id,
                "source_url": source["source_url"],
                "image_url": source["image_url"],
                "panel": source.get("panel"),
                "label_basis": source.get("label_basis"),
                "image_size": list(original.size),
                "chromosome": chromosome,
                "boxes_xyxy": boxes,
                "scores": scores,
                "derivative_minus_normal_homolog": scores["derivative"] - scores["normal_homolog"],
            }
            results.append(result)
            print(source_id, chromosome, scores, result["derivative_minus_normal_homolog"], flush=True)

report = {
    "usage": "exploratory_only",
    "checkpoint_sha256": checkpoint_hash,
    "baseline": baseline_path.name,
    "neighbors": baseline["k"],
    "device": str(device),
    "results": results,
}
output = args.output
output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(output)
