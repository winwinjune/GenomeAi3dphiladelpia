"""Screen paired 9/22 crops for review using a calibrated normal reference."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from philadelphia_pair_picker import measure_axis


NUMBERS = ("9", "22")
MASK_THRESHOLDS = (0.12, 0.18, 0.24)
METHOD = "paired_axis_length_band_rank_v1"


def band_distance(first, second):
    first = first - first.mean()
    second = second - second.mean()
    norm = np.linalg.norm(first) * np.linalg.norm(second)
    if norm <= 1e-6:
        return None
    # Image orientation is arbitrary, so compare both directions of the axis.
    correlation = max(float(first @ second), float(first @ second[::-1])) / norm
    return float(np.clip(1.0 - correlation, 0.0, 2.0))


def measure_pair(image, boxes, number):
    if len(boxes) != 2:
        raise ValueError(f"Chromosome {number} must have two boxes")
    for x1, y1, x2, y2 in boxes:
        if not (0 <= x1 < x2 <= image.width and 0 <= y1 < y2 <= image.height):
            raise ValueError("A crop box lies outside the image")
    crops = [image.crop(box) for box in boxes]
    ratios, bands, votes = [], [], []
    for fraction in MASK_THRESHOLDS:
        first, second = [measure_axis(crop, fraction, include_profile=True) for crop in crops]
        if first is None or second is None:
            continue
        difference = band_distance(first[1], second[1])
        if difference is None:
            continue
        ratios.append(float(np.log(second[0] / first[0])))
        bands.append(difference)
        if not np.isclose(ratios[-1], 0):
            votes.append(int(ratios[-1] > 0) if number == "9" else int(ratios[-1] < 0))

    if len(ratios) != len(MASK_THRESHOLDS):
        return None
    stable_rank = len(votes) == len(MASK_THRESHOLDS) and len(set(votes)) == 1
    return {
        "length_difference": float(np.median(np.abs(ratios))),
        "band_difference": float(np.median(bands)),
        "ranked_index": votes[0] if stable_rank else None,
    }


def measure_case(image, boxes):
    return {number: measure_pair(image, boxes[number], number) for number in NUMBERS}


def score_case(measurements, reference):
    scores = {}
    for number in NUMBERS:
        measurement = measurements[number]
        if measurement is None:
            return None
        ranks = []
        for feature in ("length_difference", "band_difference"):
            distribution = reference[number][feature]
            rank = np.searchsorted(distribution, measurement[feature], side="right")
            ranks.append(float(rank / len(distribution)))
        scores[number] = float(np.mean(ranks))
    return scores


def screen_case(image, boxes, calibration):
    if calibration["method"] != METHOD:
        raise ValueError("Calibration method differs from the candidate gate")
    measurements = measure_case(image, boxes)
    scores = score_case(measurements, calibration["reference"])
    threshold = calibration["joint_threshold"]
    if scores is None:
        return {"status": "review_required", "reason": "profile_extraction_failed", "candidates": {}, "threshold": threshold}

    joint = min(scores.values())
    result = {"pair_scores": scores, "joint_score": joint, "threshold": threshold, "measurements": measurements, "candidates": {}}
    if joint <= threshold:
        return dict(result, status="no_candidate", reason="joint_score_below_threshold")
    if any(measurements[number]["ranked_index"] is None for number in NUMBERS):
        return dict(result, status="review_required", reason="ranking_changes_with_segmentation")
    result["candidates"] = {
        number: boxes[number][measurements[number]["ranked_index"]] for number in NUMBERS
    }
    return dict(result, status="candidate", reason="joint_score_above_threshold_and_stable_ranking")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("boxes", type=Path, help='JSON with two boxes under each of the keys "9" and "22"')
    parser.add_argument("calibration", type=Path)
    parser.add_argument("--annotated", type=Path)
    args = parser.parse_args()
    if args.annotated and args.annotated.resolve() == args.image.resolve():
        parser.error("Choose a separate path for the annotated copy")
    boxes = json.loads(args.boxes.read_text(encoding="utf-8-sig"))
    calibration = json.loads(args.calibration.read_text(encoding="utf-8-sig"))
    with Image.open(args.image) as source:
        image = source.convert("RGB")
    result = screen_case(image, boxes, calibration)
    if args.annotated:
        draw = ImageDraw.Draw(image)
        for number, box in result["candidates"].items():
            draw.rectangle(box, outline="#148dff", width=max(2, image.width // 300))
            draw.text((box[0], max(0, box[1] - 14)), f"{number} candidate", fill="#0051a8")
        image.save(args.annotated)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
