"""Training-only pixel-mask annotation catalog and versioned local storage."""
import base64
import hashlib
import json
from datetime import datetime, timezone
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from uuid import uuid4

import numpy as np
from PIL import Image

import synthetic_pair_v2 as synth
from audit_synthetic_masks_v2 import trace

ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT / "outputs/mask_annotations_v1"


@lru_cache(maxsize=1)
def catalog():
    cases = synth.original.load_normal_cases("train")
    rng = np.random.default_rng(42)
    chosen, seen = [], set()
    difficult, clean = 0, 0
    for i in rng.permutation(len(cases)):
        case = cases[i]
        digest = hashlib.sha256(case["path"].read_bytes()).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        with Image.open(case["path"]) as image:
            reasons = [synth.prepare(image, box)[1] for n in ("9", "22") for box in case["boxes"][n]]
        is_difficult = any(reason is not None for reason in reasons)
        if (is_difficult and difficult >= 12) or (not is_difficult and clean >= 8):
            continue
        difficult += int(is_difficult)
        clean += int(not is_difficult)
        for n in ("9", "22"):
            for index, box in enumerate(case["boxes"][n]):
                task_id = hashlib.sha256(f"{digest}:{n}:{index}:{box}".encode()).hexdigest()[:24]
                chosen.append({"id": task_id, "source": case["path"].name,
                               "path": str(case["path"]), "source_sha256": digest,
                               "split": "train", "number": n, "index": index, "box": box,
                               "cohort": "difficult" if is_difficult else "clean"})
        if difficult == 12 and clean == 8:
            break
    return {row["id"]: row for row in chosen}


def _task(task_id):
    if not isinstance(task_id, str) or task_id not in catalog():
        raise ValueError("Unknown annotation task")
    return catalog()[task_id]


def _latest(task_id):
    files = sorted((STORE / "records" / task_id).glob("*.json"))
    return json.loads(files[-1].read_text(encoding="utf8")) if files else None


def tasks():
    result = []
    for task in catalog().values():
        latest = _latest(task["id"])
        result.append({k: task[k] for k in ("id", "source", "split", "number", "index", "cohort")}
                      | {"status": latest["status"] if latest else "pending"})
    return {"tasks": result, "source_photos": len({r["source"] for r in result}),
            "note": "Only normal TVG TRAIN sources. Drafts are not ground truth."}


def _png(image):
    stream = BytesIO()
    image.save(stream, format="PNG")
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode()


def item(task_id):
    task = _task(task_id)
    if hashlib.sha256(Path(task["path"]).read_bytes()).hexdigest() != task["source_sha256"]:
        raise ValueError("Source image changed; rebuild annotation catalog")
    with Image.open(task["path"]) as image:
        traced = trace(image.convert("RGB"), task["box"], .40)
        crop = image.crop(traced["bounds"]).convert("RGB")
    mask = traced["mask"]
    latest = _latest(task_id)
    if latest and latest["status"] == "reviewed":
        with Image.open(STORE / "records" / task_id / latest["mask_file"]) as saved:
            mask = np.asarray(saved) > 0
        if mask.shape != traced["mask"].shape or latest["crop_bounds"] != traced["bounds"]:
            raise ValueError("Saved mask coordinates do not match source crop")
    x1, y1, x2, y2 = task["box"]
    left, top = traced["bounds"][:2]
    return {k: task[k] for k in ("id", "source", "split", "number", "index", "cohort")} | {
        "image": _png(crop), "mask": _png(Image.fromarray(mask.astype(np.uint8)*255)),
        "width": crop.width, "height": crop.height, "crop_bounds": traced["bounds"],
        "target_box": [x1-left, y1-top, x2-left, y2-top],
        "status": latest["status"] if latest else "draft",
        "mask_confidence": {"value": None, "status": "not_estimated",
                            "draft_method": "heuristic_otsu_connected_component",
                            "note": "Human review status is not a measured accuracy probability"},
        "note": latest.get("note", "") if latest else "",
    }


def save(payload):
    if not isinstance(payload, dict):
        raise ValueError("Annotation payload must be an object")
    task = _task(payload.get("id"))
    expected = item(task["id"])
    status = payload.get("status")
    if status not in ("reviewed", "uncertain"):
        raise ValueError("Choose reviewed or uncertain")
    note = payload.get("note", "")
    if not isinstance(note, str) or len(note) > 1000:
        raise ValueError("Annotation note must be at most 1000 characters")
    width, height = expected["width"], expected["height"]
    if payload.get("width") != width or payload.get("height") != height:
        raise ValueError("Mask dimensions do not match image")
    mask = None
    if status == "reviewed":
        runs = payload.get("runs")
        if (not isinstance(runs, list) or not runs or len(runs) > width*height+1
                or any(type(n) is not int or n < 0 for n in runs) or sum(runs) != width*height):
            raise ValueError("Invalid binary mask runs")
        flat = np.zeros(width*height, dtype=np.uint8)
        offset = 0
        for i, count in enumerate(runs):
            if i % 2:
                flat[offset:offset+count] = 255
            offset += count
        mask = flat.reshape(height, width)
        if np.count_nonzero(mask) < 5 or np.count_nonzero(mask) >= mask.size*.95:
            raise ValueError("Mask is empty or covers almost the whole crop")
    folder = STORE / "records" / task["id"]
    folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ") + "_" + uuid4().hex[:8]
    record = {k: task[k] for k in ("id", "source", "source_sha256", "split", "number", "index", "box", "cohort")}
    record |= {"schema": "scope_pixel_mask_v1", "status": status, "note": note,
               "crop_bounds": expected["crop_bounds"], "width": width, "height": height,
               "saved_at_utc": datetime.now(timezone.utc).isoformat(),
               "provenance": "user_reviewed" if status == "reviewed" else "user_uncertain"}
    if mask is not None:
        record["mask_file"] = stamp + ".png"
        record["foreground_pixels"] = int(np.count_nonzero(mask))
        record["touches_crop_edge"] = bool(mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any())
        Image.fromarray(mask).save(folder / record["mask_file"])
    temp = folder / (stamp + ".tmp")
    temp.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf8")
    temp.replace(folder / (stamp + ".json"))
    return {"saved": True, "status": status, "id": task["id"], "version": stamp}
