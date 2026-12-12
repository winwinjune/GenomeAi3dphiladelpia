import csv
import json
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image


workspace = Path(__file__).resolve().parent.parent
outputs = workspace / "outputs"
sys.path.insert(0, str(outputs))
from philadelphia_candidate_gate import METHOD, NUMBERS, measure_case, score_case, screen_case

root = Path(r"C:\chromosome_ai")
tvg = root / "tvg_stage2"
project_data = root / "philadelphia_data"


def tvg_cases(split):
    manifest = tvg / "splits/tvg_number_652_v1" / f"{split}_cases.csv"
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        return [case for case in csv.DictReader(stream) if case["source_category"] == "normal"]


def tvg_boxes(case, size):
    labels = {"C9": "9", "G22": "22"}
    boxes = {number: [] for number in NUMBERS}
    annotation = ET.parse(tvg / case["annotation_path"]).getroot()
    for obj in annotation.findall("object"):
        number = labels.get((obj.findtext("name") or "").strip())
        if number is None:
            continue
        x1, y1, x2, y2 = [int(obj.findtext(f"bndbox/{field}")) for field in ("xmin", "ymin", "xmax", "ymax")]
        boxes[number].append([max(0, x1), max(0, y1), min(size[0], x2), min(size[1], y2)])
    if any(len(boxes[number]) != 2 for number in NUMBERS):
        raise ValueError(f"Expected exactly two annotated copies of 9 and 22 in {case['filename']}")
    return boxes


def measure_tvg(cases, split):
    measurements = []
    for index, case in enumerate(cases, start=1):
        with Image.open(tvg / case["image_path"]) as image:
            measurements.append(measure_case(image, tvg_boxes(case, image.size)))
        if index % 100 == 0 or index == len(cases):
            print(f"{split}: {index}/{len(cases)}", flush=True)
    return measurements


train_cases = tvg_cases("train")
validation_cases = tvg_cases("validation")
test_cases = tvg_cases("test")
groups = [set(case["filename"] for case in cases) for cases in (train_cases, validation_cases, test_cases)]
assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])

train = measure_tvg(train_cases, "train")
reference = {}
for number in NUMBERS:
    usable = [case[number] for case in train if case[number] is not None]
    reference[number] = {
        feature: sorted(case[feature] for case in usable)
        for feature in ("length_difference", "band_difference")
    }

validation = measure_tvg(validation_cases, "validation")
scores = [score_case(case, reference) for case in validation]
joint = [min(score.values()) for score in scores if score is not None]
assert joint
calibration = {
    "method": METHOD,
    "normal_source": "TVG source category normal",
    "split": "tvg_number_652_v1",
    "train_photo_count": len(train),
    "validation_photo_count": len(validation),
    "validation_scored_count": len(joint),
    "validation_quantile": 0.95,
    "joint_threshold": float(np.quantile(joint, 0.95, method="higher")),
    "reference": reference,
}

counts = Counter()
for case in test_cases:
    with Image.open(tvg / case["image_path"]) as image:
        result = screen_case(image, tvg_boxes(case, image.size), calibration)
    counts[result["status"]] += 1
print("Normal test", dict(counts), flush=True)

positive_cases = {}
originals = {
    "T922_CML": project_data / "reference_images/T922_CML.jpg",
    "CELL_Atlas_CML": workspace / "work/cell_atlas_cml_partial.jpg",
    "CELL_Atlas_ALL": workspace / "work/cell_atlas_all_partial.jpg",
    "Mroczkowska_2022_patient": workspace / "work/mroczkowska2022_figure1.png",
    "Vinhas_2018_patient": workspace / "work/vinhas2018_figure1.jpg",
}
pilot = json.loads((outputs / "philadelphia_pair_picker_pilot.json").read_text(encoding="utf-8"))
for row in pilot["results"]:
    positive_cases.setdefault(row["case"], {"url": row["source_url"], "boxes": {}, "truth": {}})
    case = positive_cases[row["case"]]
    number = row["chromosome"]
    case["boxes"][number] = row["input_boxes_xyxy"]

for report in ["cell_atlas_v2_comparison.json", "published_gband_v2_comparison.json"]:
    for row in json.loads((outputs / report).read_text(encoding="utf-8"))["results"]:
        positive_cases[row["source_id"]]["truth"][row["chromosome"].removeprefix("chr")] = row["boxes_xyxy"]["derivative"]
t922 = json.loads((project_data / "crops/T922_CML/crop_metadata.json").read_text(encoding="utf-8"))
positive_cases["T922_CML"]["truth"] = {
    row["chromosome"]: row["box_xyxy"] for row in t922["crops"] if row["status"] == "파생"
}

positive_results = []
for name, case in positive_cases.items():
    with Image.open(originals[name]) as image:
        result = screen_case(image, case["boxes"], calibration)
    result["case"] = name
    result["source_url"] = case["url"]
    result["selected_boxes_correct"] = {
        number: box == case["truth"][number] for number, box in result["candidates"].items()
    }
    positive_results.append(result)
    print(name, result["status"], result.get("joint_score"), result["selected_boxes_correct"], flush=True)

report = {
    "method": METHOD,
    "input": "one unscaled image with manually supplied two chr9 boxes and two chr22 boxes",
    "joint_threshold": calibration["joint_threshold"],
    "training_normal_photos": len(train_cases),
    "calibration_normal_photos": len(validation_cases),
    "calibration_normal_photos_scored": len(joint),
    "normal_test": {"photos": len(test_cases), **{key: counts[key] for key in ("no_candidate", "candidate", "review_required")}},
    "positive_exploratory": positive_results,
}
for filename, content in [("philadelphia_candidate_calibration.json", calibration), ("philadelphia_candidate_gate_evaluation.json", report)]:
    (outputs / filename).write_text(json.dumps(content, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
