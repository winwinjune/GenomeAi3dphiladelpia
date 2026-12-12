"""Train and evaluate a two-class detector on the existing TVG image split."""

import argparse
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.models import resnet18
from torchvision.ops import batched_nms, box_iou


NAMES = ("chr9", "chr22")
STRIDE = 4


def letterbox(image, size):
    image = image.convert("RGB")
    factor = size / max(image.size)
    width, height = [max(1, round(value * factor)) for value in image.size]
    x, y = (size - width) // 2, (size - height) // 2
    canvas = Image.new("RGB", (size, size), "white")
    canvas.paste(image.resize((width, height), Image.Resampling.BILINEAR), (x, y))
    return canvas, (width / image.width, height / image.height, x, y)


class TvgDataset(Dataset):
    def __init__(self, root, labels, size, augment):
        self.size = size
        self.augment = augment
        data = json.loads(labels.read_text(encoding="utf-8"))
        objects = defaultdict(list)
        for row in data["annotations"]:
            objects[row["image_id"]].append(row)
        self.samples = []
        for row in data["images"]:
            with Image.open(root / row["file_name"]) as image:
                canvas, (sx, sy, px, py) = letterbox(image, size)
            boxes, classes = [], []
            for obj in objects[row["id"]]:
                x, y, w, h = obj["bbox"]
                boxes.append([x * sx + px, y * sy + py, (x + w) * sx + px, (y + h) * sy + py])
                classes.append(obj["category_id"] - 1)
            assert len(boxes) == 4
            self.samples.append((
                torch.from_numpy(np.array(canvas)).permute(2, 0, 1),
                torch.tensor(boxes, dtype=torch.float32), torch.tensor(classes, dtype=torch.int64),
                row["file_name"], (sx, sy, px, py),
            ))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        pixels, boxes, classes, _, _ = self.samples[index]
        if self.augment:
            turns = random.randrange(4)
            pixels = pixels.rot90(turns, (1, 2))
            for _ in range(turns):
                x1, y1, x2, y2 = boxes.unbind(1)
                boxes = torch.stack((y1, self.size - x2, y2, self.size - x1), 1)
            if random.random() < 0.5:
                pixels = pixels.flip(2)
                x1, y1, x2, y2 = boxes.unbind(1)
                boxes = torch.stack((self.size - x2, y1, self.size - x1, y2), 1)
        return pixels, boxes, classes


class Detector(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = resnet18(weights=None)
        self.backbone.fc = nn.Identity()
        self.projections = nn.ModuleList(nn.Conv2d(channels, 64, 1) for channels in (64, 128, 256, 512))
        self.fuse = nn.Sequential(nn.Conv2d(64, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU())
        self.heatmap = nn.Sequential(nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.Conv2d(64, 2, 1))
        self.boxes = nn.Sequential(nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.Conv2d(64, 8, 1))
        nn.init.constant_(self.heatmap[-1].bias, -2.19)
        with torch.no_grad():
            self.boxes[-1].bias.copy_(torch.tensor([math.log(10), math.log(10), 0.5, 0.5] * 2))

    def forward(self, pixels):
        base = self.backbone
        level1 = base.layer1(base.maxpool(base.relu(base.bn1(base.conv1(pixels)))))
        level2 = base.layer2(level1)
        level3 = base.layer3(level2)
        level4 = base.layer4(level3)
        output = self.projections[3](level4)
        for index, level in ((2, level3), (1, level2), (0, level1)):
            output = self.projections[index](level) + F.interpolate(output, size=level.shape[-2:], mode="nearest")
        output = self.fuse(output)
        return self.heatmap(output), self.boxes(output)


def inputs(pixels, device, augment=False):
    pixels = pixels.to(device, non_blocking=True).float() / 255
    if augment:
        batch_shape = (len(pixels), 1, 1, 1)
        gain = torch.rand(batch_shape, device=device) * 0.22 + 0.89
        bias = torch.rand(batch_shape, device=device) * 0.10 - 0.05
        pixels = (pixels * gain + bias).clamp(0, 1)
    mean = pixels.new_tensor((0.485, 0.456, 0.406))[None, :, None, None]
    std = pixels.new_tensor((0.229, 0.224, 0.225))[None, :, None, None]
    return (pixels - mean) / std


def loss_for(heatmap, regression, boxes, classes):
    heatmap = heatmap.float()
    regression = regression.float().reshape(len(boxes), 2, 4, *heatmap.shape[-2:])
    centers = (boxes[:, :, :2] + boxes[:, :, 2:]) / (2 * STRIDE)
    size = (boxes[:, :, 2:] - boxes[:, :, :2]) / STRIDE
    anchors = centers.long()
    x, y = anchors.unbind(-1)
    rows, cols = heatmap.shape[-2:]
    gx = torch.arange(cols, device=boxes.device)[None, None, None, :]
    gy = torch.arange(rows, device=boxes.device)[None, None, :, None]
    radius = (size.min(dim=2).values * 0.20).clamp(1, 6)[..., None, None]
    distance = (gx - x[..., None, None]) ** 2 + (gy - y[..., None, None]) ** 2
    gaussian = torch.exp(-0.5 * distance / radius.square())
    channel = torch.arange(2, device=boxes.device)[None, None, :, None, None]
    target = (gaussian[:, :, None] * (classes[..., None, None, None] == channel)).amax(dim=1)
    probabilities = heatmap.sigmoid()
    positive = target.eq(1)
    pos_loss = -F.logsigmoid(heatmap) * (1 - probabilities).square() * positive
    neg_loss = -F.logsigmoid(-heatmap) * probabilities.square() * (1 - target).pow(4) * (~positive)
    heatmap_loss = (pos_loss.sum() + neg_loss.sum()) / positive.sum().clamp_min(1)
    index = torch.arange(len(boxes), device=boxes.device)[:, None]
    predicted = regression[index, classes, :, y, x]
    target_regression = torch.cat((size.clamp_min(0.25).log(), centers - anchors), -1)
    return heatmap_loss + 2.0 * F.smooth_l1_loss(predicted, target_regression, beta=0.2)


def decode(heatmap, regression, size):
    probabilities = heatmap.float().sigmoid()
    probabilities *= probabilities.eq(F.max_pool2d(probabilities, 3, stride=1, padding=1))
    rows, cols = probabilities.shape[-2:]
    scores, indices = probabilities.flatten(2).topk(18, dim=-1)
    ys, xs = indices // cols, indices % cols
    offsets = regression.float().reshape(len(scores), 2, 4, -1).gather(
        3, indices[:, :, None].expand(-1, -1, 4, -1)
    ).transpose(-1, -2)
    wh = offsets[..., :2].clamp(-2, math.log(size / STRIDE)).exp() * STRIDE
    centers = (torch.stack((xs, ys), -1) + offsets[..., 2:].clamp(0, 1)) * STRIDE
    boxes = torch.cat((centers - wh / 2, centers + wh / 2), dim=-1).clamp(0, size)
    classes = torch.arange(2, device=scores.device)[:, None].expand(2, scores.shape[-1]).flatten()
    result = []
    for image_boxes, image_scores in zip(boxes, scores):
        image_boxes, image_scores = image_boxes.reshape(-1, 4), image_scores.flatten()
        keep = batched_nms(image_boxes, image_scores, classes, 0.40)
        result.append((image_boxes[keep].cpu(), image_scores[keep].cpu(), classes[keep].cpu()))
    return result


@torch.inference_mode()
def evaluate_predictions(model, loader, size, device):
    model.eval()
    predictions, targets = [], []
    for pixels, boxes, classes in loader:
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            heatmap, regression = model(inputs(pixels, device))
        predictions.extend(decode(heatmap, regression, size))
        targets.extend(zip(boxes, classes))
    return predictions, targets


def matches(predictions, targets, category, iou=0.50):
    items = []
    positives = 0
    for index, ((boxes, scores, labels), (truth, truth_labels)) in enumerate(zip(predictions, targets)):
        selected = labels.eq(category)
        boxes, scores = boxes[selected], scores[selected]
        truth = truth[truth_labels.eq(category)]
        positives += len(truth)
        overlaps = box_iou(boxes, truth)
        used = set()
        for row in scores.argsort(descending=True):
            ordering = overlaps[row].argsort(descending=True).tolist()
            hit = next((column for column in ordering if column not in used and overlaps[row, column] >= iou), None)
            if hit is not None:
                used.add(hit)
            items.append((float(scores[row]), hit is not None, index))
    items.sort(key=lambda item: item[0], reverse=True)
    return items, positives


def average_precision(items, positives):
    if not items or positives == 0:
        return 0.0
    hits = np.cumsum([item[1] for item in items])
    recall = hits / positives
    precision = hits / np.arange(1, len(items) + 1)
    return float(np.mean([
        precision[recall >= level].max(initial=0) for level in np.linspace(0, 1, 101)
    ]))


def report_at(items, positives, cutoff):
    selected = [item for item in items if item[0] >= cutoff]
    tp = sum(item[1] for item in selected)
    fp, fn = len(selected) - tp, positives - tp
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": tp / max(1, tp + fp), "recall": tp / max(1, positives),
        "f1": 2 * tp / max(1, 2 * tp + fp + fn),
    }


def plot_example(dataset, prediction, cutoffs, root, output):
    _, _, _, name, (sx, sy, px, py) = dataset.samples[0]
    with Image.open(root / name) as original:
        image = original.convert("RGB")
    draw = ImageDraw.Draw(image)
    boxes, scores, classes = prediction
    for (x1, y1, x2, y2), score, category in zip(boxes.tolist(), scores.tolist(), classes.tolist()):
        if score < cutoffs[category]:
            continue
        box = (max(0, (x1 - px) / sx), max(0, (y1 - py) / sy),
               min(image.width - 1, (x2 - px) / sx), min(image.height - 1, (y2 - py) / sy))
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        color = "#0a72f1" if category == 0 else "#d13d00"
        draw.rectangle(box, outline=color, width=2)
        draw.text((box[0], max(0, box[1] - 12)), f"{NAMES[category]} {score:.2f}", fill=color, stroke_width=1, stroke_fill="white")
    image.save(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--pretrained", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--size", type=int, default=448)
    parser.add_argument("--batch-size", type=int, default=12)
    args = parser.parse_args()
    if args.size % 32 or args.epochs < 1:
        parser.error("Size must be divisible by 32 and epochs must be positive")
    random.seed(922)
    np.random.seed(922)
    torch.manual_seed(922)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output.mkdir(parents=True, exist_ok=True)
    print(f"Device {device}, loading existing image splits", flush=True)

    def dataset(split):
        return TvgDataset(args.root, args.labels / f"{split}_chr9_chr22_coco.json", args.size, split == "train")

    train, validation = dataset("train"), dataset("validation")
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, pin_memory=device.type == "cuda")
    validation_loader = DataLoader(validation, batch_size=args.batch_size)
    model = Detector()
    pretrained = torch.load(args.pretrained, map_location="cpu", weights_only=True)
    model.backbone.load_state_dict({key: value for key, value in pretrained.items() if not key.startswith("fc.")}, strict=True)
    model.to(device=device, memory_format=torch.channels_last)
    backbone = list(model.backbone.parameters())
    backbone_ids = {id(parameter) for parameter in backbone}
    heads = [parameter for parameter in model.parameters() if id(parameter) not in backbone_ids]
    optimizer = torch.optim.AdamW([{"params": backbone, "lr": 0.00020}, {"params": heads, "lr": 0.001}], weight_decay=0.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=0.00003)
    best_ap, best_epoch = -1.0, 0
    checkpoint_path = args.output / "tvg_9_22_detector.pt"
    history = []
    for epoch in range(1, args.epochs + 1):
        started = time.monotonic()
        model.train()
        loss_sum = torch.zeros((), device=device)
        for pixels, boxes, classes in train_loader:
            boxes, classes = boxes.to(device), classes.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                heatmap, regression = model(inputs(pixels, device, augment=True).contiguous(memory_format=torch.channels_last))
            loss = loss_for(heatmap, regression, boxes, classes)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            loss_sum += loss.detach()
        scheduler.step()
        predictions, targets = evaluate_predictions(model, validation_loader, args.size, device)
        ap = [average_precision(*matches(predictions, targets, category)) for category in range(2)]
        mean = sum(ap) / 2
        average_loss = float(loss_sum / len(train_loader))
        if not math.isfinite(average_loss):
            raise RuntimeError("Training loss became nonfinite")
        history.append({"epoch": epoch, "loss": average_loss, "validation_ap50": dict(zip(NAMES, ap)), "validation_map50": mean})
        if mean > best_ap:
            best_ap, best_epoch = mean, epoch
            torch.save({"model": model.state_dict(), "size": args.size, "names": NAMES, "epoch": epoch}, checkpoint_path)
        print(f"Epoch {epoch:02d}/{args.epochs} loss={average_loss:.4f} val_AP50 chr9={ap[0]:.3f} chr22={ap[1]:.3f} ({time.monotonic()-started:.1f}s)", flush=True)

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"])
    predictions, targets = evaluate_predictions(model, validation_loader, args.size, device)
    cutoffs = []
    for category in range(2):
        items, positives = matches(predictions, targets, category)
        cutoff = max(np.linspace(0.05, 0.95, 37), key=lambda value: (report_at(items, positives, value)["f1"], value))
        cutoffs.append(float(cutoff))
    checkpoint["score_thresholds"] = dict(zip(NAMES, cutoffs))
    torch.save(checkpoint, checkpoint_path)

    # The test split is opened only after the epoch and score thresholds are fixed.
    test = dataset("test")
    predictions, targets = evaluate_predictions(model, DataLoader(test, batch_size=args.batch_size), args.size, device)
    per_class = {}
    for category, name in enumerate(NAMES):
        items, positives = matches(predictions, targets, category)
        per_class[name] = {"ap50": average_precision(items, positives), "threshold": cutoffs[category], **report_at(items, positives, cutoffs[category])}
    complete = []
    exact = []
    for (boxes, scores, labels), (truth, truth_labels) in zip(predictions, targets):
        results = [
            report_at(*matches([(boxes, scores, labels)], [(truth, truth_labels)], category), cutoffs[category])
            for category in range(2)
        ]
        complete.append(all(result["fn"] == 0 for result in results))
        exact.append(all(result["fn"] == 0 and result["fp"] == 0 for result in results))
    report = {"architecture": "ResNet18 with a stride-4 center heatmap detector", "device": str(device), "size": args.size,
              "best_epoch": best_epoch, "train_images": len(train), "validation_images": len(validation), "test_images": len(test),
              "validation_map50": best_ap, "test": per_class, "test_images_all_four_localized": sum(complete),
              "test_images_exactly_four_correct": sum(exact), "history": history}
    (args.output / "detector_evaluation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    plot_example(test, predictions[0], cutoffs, args.root, args.output / "detector_example.png")
    print(json.dumps({key: value for key, value in report.items() if key != "history"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
