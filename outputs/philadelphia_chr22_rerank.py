"""Compare chr22 localization before and after scoring crops with the 24-class model."""

import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage
import timm
import torch
from torch import nn
from torchvision import transforms
from torchvision.ops import box_iou


class NumberClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = timm.create_model("vit_large_patch16_224", pretrained=False,
                                         num_classes=0, global_pool="avg")
        self.head = nn.Linear(2048, 24)

    def forward(self, global_view, local_view):
        features = self.encoder(torch.cat((global_view, local_view)))
        return self.head(torch.cat(features.chunk(2), dim=1))


def centered(image, side):
    canvas = Image.new("RGB", (side, side), "white")
    canvas.paste(image, ((side - image.width) // 2, (side - image.height) // 2))
    return canvas


def make_views(crop, side):
    canvas = centered(crop, side)
    gray = np.asarray(canvas.convert("L"), dtype=np.float32)
    values = ndimage.gaussian_filter(gray, sigma=0.6).astype(np.uint8)
    histogram = np.bincount(values.ravel(), minlength=256)
    weight = histogram.cumsum()
    total = values.size
    cumulative = (histogram * np.arange(256)).cumsum()
    valid = (weight > 0) & (weight < total)
    if not valid.any():
        return canvas, canvas
    separation = np.full(256, -1.0)
    separation[valid] = (
        (cumulative[-1] * weight[valid] / total - cumulative[valid]) ** 2
        / (weight[valid].astype(float) * (total - weight[valid]))
    )
    labels, count = ndimage.label(values <= separation.argmax(), np.ones((3, 3)))
    if not count:
        return canvas, canvas
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    mask = labels == sizes.argmax()
    cleaned = Image.fromarray(np.where(mask[..., None], np.asarray(canvas), 255).astype(np.uint8))
    y, x = np.where(mask)
    margin = max(2, int(np.ceil(0.08 * max(x.max() - x.min() + 1, y.max() - y.min() + 1))))
    local = cleaned.crop((max(0, x.min() - margin), max(0, y.min() - margin),
                          min(side, x.max() + margin + 1), min(side, y.max() + margin + 1)))
    return cleaned, centered(local, max(local.size))


def load_classifier(tvg):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    path = tvg / "models/number_652_dual_finetune_v1/best.pth"
    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    names = checkpoint["chromosome_names"]
    classifier = NumberClassifier()
    classifier.load_state_dict(checkpoint["model"], assign=True)
    classifier.to(device).eval()
    del checkpoint
    return classifier, names, device


def classify_views(classifier, device, views):
    transform = transforms.Compose([
        transforms.Resize((224, 224), antialias=True),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    with torch.inference_mode(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        first, second = [torch.stack([transform(pair[i]) for pair in views]).to(device) for i in (0, 1)]
        return classifier(first, second).float().softmax(dim=1).cpu()


def fit_canvas_scale(workspace, tvg):
    labels = json.loads((workspace / "work/tvg_9_22_detector_data/train_chr9_chr22_coco.json").read_text())
    dimensions = {Path(row["file_name"]).name: max(row["width"], row["height"]) for row in labels["images"]}
    ratios = {}
    manifest_dir = tvg / "splits/number_local_view_v1"
    for name in ("train_views.csv", "train_additional481_v1_views.csv"):
        with (manifest_dir / name).open(encoding="utf-8-sig", newline="") as source:
            for row in csv.DictReader(source):
                filename = row["source_image"]
                if filename in dimensions and filename not in ratios:
                    with Image.open(row["global_crop_path"]) as crop:
                        ratios[filename] = crop.width / dimensions[filename]
    return float(np.median(list(ratios.values()))), len(ratios)


def evaluate(workspace, project, *, canvas_scale=None, scale_factors=(1.0,), full_test=False):
    import sys
    detector_dir = workspace / "work/tvg-detector-package"
    sys.path.insert(0, str(detector_dir))
    from detect_tvg_9_22 import detect

    tvg = project / "tvg_stage2"
    classifier, names, device = load_classifier(tvg)
    with (tvg / "splits/tvg_number_652_v1/validation_cases.csv").open(encoding="utf-8-sig", newline="") as source:
        normal = {row["filename"] for row in csv.DictReader(source) if row["source_category"] == "normal"}

    results = []
    for split in (("test",) if full_test else ("validation", "test")):
        data = json.loads((workspace / f"work/tvg_9_22_detector_data/{split}_chr9_chr22_coco.json").read_text())
        for image in data["images"]:
            filename = Path(image["file_name"]).name
            if not full_test and ((split == "validation" and filename not in normal)
                                  or (split == "test" and filename != "1071831.jpg")):
                continue
            with Image.open(tvg / image["file_name"]) as source:
                photo = source.convert("RGB")
            detections = detect(photo, detector_dir / "tvg_9_22_detector.pt", include_below_threshold=True)
            candidates = sorted((d for d in detections if d["chromosome"] == "chr22"), key=lambda d: -d["score"])[:10]
            crops = [photo.crop(tuple(round(v) for v in d["box_xyxy"])) for d in candidates]
            side = max(max(crop.size) for crop in crops) + 12
            if canvas_scale is None:
                # The earlier experiment estimated the size from proposals alone.
                for d in sorted(detections, key=lambda row: -row["score"])[:10]:
                    x1, y1, x2, y2 = d["box_xyxy"]
                    side = max(side, round(max(x2 - x1, y2 - y1)) + 12)
                sides = [side]
            else:
                sides = sorted({max(side, round(max(photo.size) * canvas_scale * factor))
                                for factor in scale_factors})
            probabilities_by_size = torch.stack([
                classify_views(classifier, device, [make_views(crop, size) for crop in crops])
                for size in sides
            ])
            probabilities = probabilities_by_size.quantile(0.5, dim=0)
            chr22 = names.index("chr22")
            truth = []
            for ann in data["annotations"]:
                if ann["image_id"] == image["id"] and ann["category_id"] == 2:
                    x, y, w, h = ann["bbox"]
                    truth.append([x, y, x + w, y + h])
            overlaps = box_iou(torch.tensor([d["box_xyxy"] for d in candidates]), torch.tensor(truth)).tolist()
            for index, (candidate, probs, ious) in enumerate(zip(candidates, probabilities, overlaps)):
                candidate.update(rank=index + 1, chr22_score=float(probs[chr22]),
                                 predicted_number=names[int(probs.argmax())], ious=ious)
                if len(sides) > 1:
                    candidate["chr22_scores_by_size"] = probabilities_by_size[:, index, chr22].tolist()
            result = {"filename": filename, "split": split, "candidates": candidates}
            if len(sides) == 1:
                result["canvas_side"] = sides[0]
            else:
                result["canvas_sides"] = sides
            results.append(result)
    return results


def summarize(results, *, split="validation"):
    policies = {
        "detector": lambda row: row["score"],
        "classifier": lambda row: row["chr22_score"],
        "product": lambda row: row["score"] * row["chr22_score"],
    }
    for row in results:
        row["top_two"] = {}
        for name, score in policies.items():
            best = sorted(row["candidates"], key=score, reverse=True)[:2]
            matched = len(best) == 2 and any(
                best[0]["ious"][a] >= 0.50 and best[1]["ious"][1 - a] >= 0.50 for a in (0, 1)
            )
            row["top_two"][name] = {"ranks": [d["rank"] for d in best], "both_match": matched}
    return {name: sum(row["top_two"][name]["both_match"] for row in results if row["split"] == split)
            for name in policies}
