"""Find chromosome 9 and 22 candidates in an image and draw their boxes."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from train_tvg_detector import Detector, decode, inputs, letterbox


def detect(image, weights, *, include_below_threshold=False):
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    size = checkpoint["size"]
    canvas, (sx, sy, pad_x, pad_y) = letterbox(image, size)
    pixels = torch.from_numpy(np.array(canvas)).permute(2, 0, 1).unsqueeze(0)
    model = Detector().to(device=device, memory_format=torch.channels_last)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()
    with torch.inference_mode(), torch.autocast(
        device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
    ):
        heatmap, regression = model(inputs(pixels, device))
    boxes, scores, classes = decode(heatmap, regression, size)[0]
    results = []
    for (x1, y1, x2, y2), score, index in zip(boxes.tolist(), scores.tolist(), classes.tolist()):
        name = checkpoint["names"][index]
        if not include_below_threshold and score < checkpoint["score_thresholds"][name]:
            continue
        box = [max(0, (x1 - pad_x) / sx), max(0, (y1 - pad_y) / sy),
               min(image.width, (x2 - pad_x) / sx), min(image.height, (y2 - pad_y) / sy)]
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        results.append({"chromosome": name, "score": score, "box_xyxy": [round(value, 2) for value in box]})
        if include_below_threshold:
            results[-1]["passes_threshold"] = bool(score >= checkpoint["score_thresholds"][name])
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--weights", type=Path, default=Path(__file__).with_name("tvg_9_22_detector.pt"))
    parser.add_argument("--annotated", type=Path)
    parser.add_argument("--pairs-json", type=Path, help="Export boxes for pair comparison when exactly two detections per number are present")
    args = parser.parse_args()
    paths = [path.resolve() for path in (args.image, args.weights, args.annotated, args.pairs_json) if path]
    if len(paths) != len(set(paths)):
        parser.error("Choose separate paths for the input image, weights, and outputs")
    with Image.open(args.image) as source:
        image = source.convert("RGB")
    detections = detect(image, args.weights)
    if args.annotated:
        draw = ImageDraw.Draw(image)
        for row in detections:
            box = row["box_xyxy"]
            color = "#0a72f1" if row["chromosome"] == "chr9" else "#d13d00"
            draw.rectangle(box, outline=color, width=2)
            draw.text((box[0], max(0, box[1] - 12)), f"{row['chromosome']} {row['score']:.2f}",
                      fill=color, stroke_width=1, stroke_fill="white")
        image.save(args.annotated)
    pairs = {number: [] for number in ("9", "22")}
    for detection in detections:
        pairs[detection["chromosome"].removeprefix("chr")].append(
            [round(value) for value in detection["box_xyxy"]]
        )
    ready = all(len(boxes) == 2 for boxes in pairs.values()) and not (pairs["9"] == pairs["22"])
    if args.pairs_json and ready:
        args.pairs_json.write_text(json.dumps(pairs, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"detections": detections, "pair_input_ready": ready}, indent=2))


if __name__ == "__main__":
    main()
