"""Export the existing TVG split as COCO-format chr9/chr22 detection labels."""

import argparse
import csv
import hashlib
import json
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image


labels = {"C9": (1, "chr9"), "G22": (2, "chr22")}
partitions = ("train", "validation", "test")


def export(root, destination):
    report = {
        "annotation_source": "TVG XML object labels C9 and G22",
        "purpose": "9/22 box detection",
        "source_split": "tvg_number_652_v1",
        "source_image_paths": "relative to the supplied TVG root",
        "splits": {},
    }
    source_filenames = {}
    hashes = defaultdict(list)
    datasets = {}
    for split in partitions:
        with (root / "splits" / "tvg_number_652_v1" / f"{split}_cases.csv").open(
            encoding="utf-8-sig", newline=""
        ) as stream:
            cases = list(csv.DictReader(stream))
        images = []
        annotations = []
        counts = Counter()
        clipped_count = 0
        for case in cases:
            path = root / case["image_path"]
            relative = path.resolve().relative_to(root.resolve()).as_posix()
            filename = case["filename"]
            if filename in source_filenames:
                raise ValueError(f"Duplicate original filename: {filename}")
            source_filenames[filename] = split
            with path.open("rb") as binary:
                hashes[hashlib.file_digest(binary, "sha256").hexdigest()].append((split, relative))
            with Image.open(path) as original:
                width, height = original.size
            xml_path = (root / case["annotation_path"]).resolve()
            xml_path.relative_to(root.resolve())
            root_node = ET.parse(xml_path).getroot()
            image_id = len(images) + 1
            images.append({"id": image_id, "file_name": relative, "width": width, "height": height})
            for obj in root_node.findall("object"):
                tag = (obj.findtext("name") or "").strip()
                if tag not in labels:
                    continue
                category_id, name = labels[tag]
                source_box = tuple(int(obj.findtext(f"bndbox/{field}")) for field in ("xmin", "ymin", "xmax", "ymax"))
                x1, y1, x2, y2 = source_box
                box = (max(0, x1), max(0, y1), min(width, x2), min(height, y2))
                if box[2] <= box[0] or box[3] <= box[1]:
                    raise ValueError(f"Invalid target box in {filename}: {source_box}")
                clipped_count += box != source_box
                w, h = box[2] - box[0], box[3] - box[1]
                annotations.append({
                    "id": len(annotations) + 1,
                    "image_id": image_id,
                    "category_id": category_id,
                    "bbox": [box[0], box[1], w, h],
                    "area": w * h,
                    "iscrowd": 0,
                })
                counts[name] += 1
        datasets[split] = {
            "images": images,
            "annotations": annotations,
            "categories": [{"id": category, "name": name, "supercategory": "chromosome"} for category, name in labels.values()],
        }
        report["splits"][split] = {"images": len(images), "chr9": counts["chr9"], "chr22": counts["chr22"], "clipped_boxes": clipped_count}

    duplicate_groups = [matches for matches in hashes.values() if len({split for split, _ in matches}) > 1]
    report["exact_image_duplicates_across_splits"] = len(duplicate_groups)
    if duplicate_groups:
        report["duplicate_groups"] = duplicate_groups
        print("Exact duplicate images cross split boundaries. Review before training.")
    destination.mkdir(parents=True, exist_ok=True)
    for split, dataset in datasets.items():
        (destination / f"{split}_chr9_chr22_coco.json").write_text(json.dumps(dataset, ensure_ascii=False) + "\n", encoding="utf-8")
    (destination / "export_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    export(arguments.root, arguments.output)
