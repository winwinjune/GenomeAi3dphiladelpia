"""Fit a pilot model using existing annotated-pair scores."""

import json
from pathlib import Path
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

OUTPUTS = Path(__file__).resolve().parents[1] / "outputs"
sys.path.insert(0, str(OUTPUTS))
from philadelphia_translocation_classifier import METHOD, model_score, pair_features


def fit(normal, positive):
    x = np.vstack((normal, positive))
    labels = [0] * len(normal) + [1] * len(positive)
    scaler = StandardScaler().fit(x)
    classifier = LogisticRegression(class_weight="balanced").fit(scaler.transform(x), labels)
    return {
        "feature_method": METHOD,
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "weights": classifier.coef_[0].tolist(),
        "bias": float(classifier.intercept_[0]),
    }


def main():
    report = json.loads((OUTPUTS / "philadelphia_pair_rule_comparison.json").read_text(encoding="utf-8"))
    positives = json.loads((OUTPUTS / "philadelphia_candidate_gate_evaluation.json").read_text(encoding="utf-8"))
    names = [row["case"] for row in positives["positive_exploratory"]] + ["Wellcome"]
    positive = np.asarray([pair_features(row) for row in report["positive_pair_scores"]])
    normal = np.asarray([pair_features(row) for row in report["normal_pair_scores"]["validation"]])
    test = [pair_features(row) for row in report["normal_pair_scores"]["test"]]
    if len(names) != len(positive) or any(
        row["pair_scores"] != scores
        for row, scores in zip(positives["positive_exploratory"], report["positive_pair_scores"])
    ):
        raise ValueError("Positive cases are not aligned")
    groups = np.asarray(["CELL Atlas" if name.startswith("CELL_Atlas_") else name for name in names])

    def calibrate(model):
        # The small normal development set is also used to fit the coefficients.
        scores = [model_score(row, model) for row in normal]
        return dict(model, threshold=float(np.quantile(scores, 0.90, method="higher")))

    held_out = []
    for i, (name, row) in enumerate(zip(names, positive)):
        fold = calibrate(fit(normal, positive[groups != groups[i]]))
        score = model_score(row, fold)
        held_out.append({"case": name, "score": score, "threshold": fold["threshold"],
                         "suspect": score > fold["threshold"]})
    model = calibrate(fit(normal, positive))
    false_flags = sum(model_score(row, model) > model["threshold"] for row in test)
    evaluation = {"held_out_positive": held_out, "normal_test_flags": false_flags, "normal_test_count": len(test)}
    payload = {"model": model, "evaluation": evaluation}
    (OUTPUTS / "philadelphia_translocation_model.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(evaluation, indent=2))


if __name__ == "__main__":
    main()
