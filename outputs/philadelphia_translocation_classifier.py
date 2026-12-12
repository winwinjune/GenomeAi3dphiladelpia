"""Exploratory photo-level t(9;22) screening from measured chromosome pairs."""

from itertools import combinations

import numpy as np

from philadelphia_candidate_gate import METHOD, NUMBERS, measure_case, score_case


def pair_features(scores):
    return [scores[number] for number in NUMBERS]


def screen_pairs(photo, boxes, calibration, model):
    """Score two located pairs with the same measurements used in training."""
    if calibration["method"] != METHOD or model["feature_method"] != METHOD:
        raise ValueError("Unexpected chromosome feature method")
    if any(len(boxes.get(number, [])) != 2 for number in NUMBERS):
        return {"status": "review", "reason": "pair_count"}

    all_boxes = [box for number in NUMBERS for box in boxes[number]]
    if any(x1 >= x2 or y1 >= y2 for x1, y1, x2, y2 in all_boxes):
        return {"status": "review", "reason": "unmeasurable_pairs"}
    for a, b in combinations(all_boxes, 2):
        overlap = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
        smaller_area = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
        if overlap >= 0.5 * smaller_area:
            return {"status": "review", "reason": "overlapping_boxes"}

    measurements = measure_case(photo, boxes)
    scores = score_case(measurements, calibration["reference"])
    if scores is None:
        return {"status": "review", "reason": "unmeasurable_pairs"}

    score = model_score(pair_features(scores), model)
    cutoff = model["threshold"]
    suspect = score > cutoff
    candidates = {}
    if suspect:
        for number in NUMBERS:
            index = measurements[number]["ranked_index"]
            if index is not None:
                candidates[number] = boxes[number][index]
    return {
        "status": "suspect" if suspect else "below_threshold",
        "score": score, "threshold": cutoff, "pair_scores": scores,
        "candidates": candidates,
    }


def model_score(features, model):
    scaled = (np.asarray(features) - model["mean"]) / model["scale"]
    return float(scaled @ model["weights"] + model["bias"])
