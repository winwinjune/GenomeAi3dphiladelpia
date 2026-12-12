"""Serve local photo screening and the Wellcome demonstration."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import math
import os
from pathlib import Path
import sys
from urllib.parse import urlparse, parse_qs

from PIL import Image, ImageOps, UnidentifiedImageError

WORK = Path(__file__).resolve().parent
OUTPUTS = WORK.parent / "outputs"
DETECTOR = WORK / "tvg-detector-package"
sys.path[:0] = [str(OUTPUTS), str(DETECTOR)]

from detect_tvg_9_22 import detect
from philadelphia_karyogram_layout import locate_layout_pairs
from philadelphia_translocation_classifier import screen_pairs

MODEL = json.loads((OUTPUTS / "philadelphia_translocation_model.json").read_text(encoding="utf-8"))["model"]
CALIBRATION = json.loads((OUTPUTS / "philadelphia_candidate_calibration.json").read_text(encoding="utf-8"))
MAX_BYTES = 20 * 1024 * 1024
CHR22_REVIEW_SCORE = 0.50
CHR22_REVIEW_LIMIT = 10


def validate_boxes(photo, boxes):
    if not isinstance(boxes, dict) or set(boxes) != {"9", "22"}:
        raise ValueError("Select two boxes for each chromosome")
    for pair in boxes.values():
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError("Select two boxes for each chromosome")
        for box in pair:
            if not isinstance(box, list) or len(box) != 4:
                raise ValueError("Invalid chromosome box")
            if any(type(value) not in (int, float) or not math.isfinite(value) for value in box):
                raise ValueError("Invalid chromosome coordinates")
            x1, y1, x2, y2 = box
            if not (0 <= x1 < x2 <= photo.width and 0 <= y1 < y2 <= photo.height):
                raise ValueError("Chromosome box is outside the image")
    return boxes


def analyze_corrected(photo, boxes):
    validate_boxes(photo, boxes)
    result = screen_pairs(photo, boxes, CALIBRATION, MODEL)
    return {**result, "boxes": boxes, "size": photo.size, "selection_source": "user"}


def build_uploaded_models(photo, boxes):
    """Build surface relief from the selected pixels, without storing the photo."""
    from build_chromosome_meshes import sample_fields, make_mesh
    validate_boxes(photo, boxes)
    fields = []
    for number, pair in boxes.items():
        for index, box in enumerate(pair):
            crop = photo.crop(tuple(map(round, box)))
            if min(crop.size) < 5:
                raise ValueError("The selected crop is too small for a surface model")
            fields.append((number, index, sample_fields(crop)))
    height = max(field[3] for _, _, field in fields)
    try:
        return {"specimens": [
            {"number": number, "index": index, "mesh": make_mesh(field, height)}
            for number, index, field in fields
        ]}
    except (AssertionError, IndexError) as error:
        raise ValueError("The selected foreground is too small for a surface model") from error


def analyze(photo, layout):
    review_candidates = []
    if layout == "wellcome":
        boxes = {number: pair["boxes"] for number, pair in locate_layout_pairs(photo).items()}
    elif layout == "metaphase":
        ranked = detect(photo, DETECTOR / "tvg_9_22_detector.pt", include_below_threshold=True)
        detections = [row for row in ranked if row["passes_threshold"]]
        boxes = {
            number: [[round(v) for v in row["box_xyxy"]] for row in detections
                     if row["chromosome"] == f"chr{number}"]
            for number in ("9", "22")
        }
        chr22 = sorted((row for row in ranked if row["chromosome"] == "chr22"),
                       key=lambda row: row["score"], reverse=True)
        review_candidates = [
            {"rank": rank, "score": row["score"], "box_xyxy": row["box_xyxy"]}
            for rank, row in enumerate(chr22[:CHR22_REVIEW_LIMIT], start=1)
        ]
    else:
        raise ValueError("Choose a supported layout")
    if (layout == "metaphase" and all(len(pair) == 2 for pair in boxes.values())
            and chr22[1]["score"] < CHR22_REVIEW_SCORE):
        result = {"status": "review", "reason": "chr22_low_score"}
    else:
        result = screen_pairs(photo, boxes, CALIBRATION, MODEL)
    if result["status"] == "review" and review_candidates:
        result["review_candidates"] = review_candidates
    return {**result, "boxes": boxes, "size": photo.size}


class Handler(BaseHTTPRequestHandler):
    def send(self, status, content, media_type):
        self.send_response(status)
        self.send_header("Content-Type", media_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self):
        route = urlparse(self.path)
        if route.path == "/annotate":
            page = (WORK / "mask_annotation.html").read_bytes()
            self.send(200, page, "text/html; charset=utf-8")
            return
        if route.path in ("/annotation/tasks", "/annotation/item"):
            import mask_annotation_store as annotations
            try:
                result = (annotations.tasks() if route.path.endswith("tasks") else
                          annotations.item(parse_qs(route.query).get("id", [""])[0]))
            except (ValueError, OSError) as error:
                self.send(400, json.dumps({"error": str(error)}).encode(), "application/json")
                return
            self.send(200, json.dumps(result).encode(), "application/json")
            return
        if self.path not in ("/", "/example"):
            self.send_error(404)
            return
        if self.path == "/example":
            page = (OUTPUTS / "wellcome-candidate-review.html").read_text(encoding="utf-8")
            page = page.replace('<main class="shell">', '<main class="shell"><p style="padding-top:16px"><a href="/">← 사진 분석으로</a></p>', 1)
            self.send(200, page.encode("utf-8"), "text/html; charset=utf-8")
            return
        page = (WORK / "screening_page.template.html").read_text(encoding="utf-8")
        page = page.replace('@@FOCUS_STYLE@@', (WORK / "screening_3d_focus.css").read_text(encoding="utf-8"))
        page = page.replace('@@THEME_STYLE@@', (WORK / "scope_theme_future.css").read_text(encoding="utf-8"))
        form = ((WORK / "scope_karyogram_3d.html").read_text(encoding="utf-8")
                + (WORK / "scope_upload_panel.html").read_text(encoding="utf-8"))
        new_exchange = (WORK / "philadelphia_uploaded_exchange.html").read_text(encoding="utf-8")
        page = page.replace('@@UPLOAD_PANEL@@', form).replace('@@MODEL_PANEL@@', new_exchange)
        self.send(200, page.encode("utf-8"), "text/html; charset=utf-8")

    def do_POST(self):
        if self.path in ("/scope/detect", "/scope/split", "/scope/score"):
            import scope_site_api
            status, body = scope_site_api.handle(self.path, self.headers, self.rfile.read)
            self.send(status, body, "application/json; charset=utf-8")
            return
        if self.path == "/annotation/save":
            import mask_annotation_store as annotations
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 1_000_000:
                    raise ValueError("Annotation payload is too large")
                if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
                    raise ValueError("Use JSON for mask annotations")
                origin = self.headers.get("Origin")
                if origin is not None and origin != "http://" + self.headers.get("Host", ""):
                    raise ValueError("Annotation requests must come from this local application")
                result = annotations.save(json.loads(self.rfile.read(length)))
            except (ValueError, OSError) as error:
                self.send(400, json.dumps({"error": str(error)}).encode(), "application/json")
                return
            self.send(200, json.dumps(result).encode(), "application/json")
            return
        modes = {"/analyze/metaphase": "metaphase", "/analyze/wellcome": "wellcome"}
        if self.path not in modes and self.path not in ("/analyze/corrected", "/model/selected"):
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_BYTES:
                raise ValueError("Choose an image up to 20 MB")
            if self.headers.get("Content-Type") not in ("image/jpeg", "image/png", "image/webp"):
                raise ValueError("Choose a JPEG, PNG or WebP image")
            with Image.open(BytesIO(self.rfile.read(length))) as source:
                if source.width * source.height > 30_000_000:
                    raise ValueError("Choose an image up to 30 megapixels")
                photo = ImageOps.exif_transpose(source).convert("RGB")
                if self.path in ("/analyze/corrected", "/model/selected"):
                    encoded = self.headers.get("X-Chromosome-Boxes", "")
                    if len(encoded) > 4096:
                        raise ValueError("Too many chromosome coordinates")
                    operation = build_uploaded_models if self.path == "/model/selected" else analyze_corrected
                    result = operation(photo, json.loads(encoded))
                else:
                    result = analyze(photo, modes[self.path])
        except (ValueError, OSError, UnidentifiedImageError, Image.DecompressionBombError) as error:
            self.send(400, json.dumps({"error": str(error)}).encode(), "application/json")
            return
        self.send(200, json.dumps(result).encode(), "application/json")


def warm_up():
    """Load every model once at start so the first real analysis is not ~20 s slower (Claude, 2026-12-02)."""
    import time
    t0 = time.monotonic()
    try:
        base = WORK.parent / "outputs/external_dataset_v8"
        item = json.loads((base / "fresh3_manifest.json").read_text(encoding="utf8"))["include"][0]
        with Image.open(WORK.parent / "outputs" / item["file"]) as im:
            photo = im.convert("RGB")
        import scope_site_api as api
        api.detect(photo, "metaphase")
        r = api.score(photo, dict(boxes=item["boxes"], photo_type="karyogram", request_id="warmup", input_id="warmup"))
        print("warm-up score", round(r["ph_v6"].get("score", float("nan")), 3), flush=True)
        print(f"warm-up done in {time.monotonic()-t0:.1f}s", flush=True)
    except Exception as error:  # noqa: BLE001 - warm-up must never stop the server
        print("warm-up skipped:", error, flush=True)


if __name__ == "__main__":
    import threading
    threading.Thread(target=warm_up, daemon=True).start()
    with ThreadingHTTPServer(("127.0.0.1", 8765), Handler) as server:
        print("Open http://127.0.0.1:8765", flush=True)
        if os.environ.get("SCOPE_PUBLIC_ORIGIN"):
            print("Public address allowed:", os.environ["SCOPE_PUBLIC_ORIGIN"], flush=True)
        server.serve_forever()
