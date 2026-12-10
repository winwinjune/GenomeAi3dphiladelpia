"""Site-facing wrapper around scope_ef_screening (Claude, 2026-11-25). Local demo only; nothing is stored.

    detect(photo, layout)  -> candidate boxes, NO score (the user confirms positions first)
    split(photo, regions)  -> one box per pair -> two boxes per pair
    score(photo, payload)  -> E/F screening for confirmed boxes, optionally with user-confirmed masks
GPU work runs one request at a time.
"""
import base64
import json
import math
import os
import threading
from io import BytesIO

from PIL import Image, ImageOps

MAX_IMAGE_BYTES = 20*1024*1024
MAX_PIXELS = 30_000_000
MAX_JSON_BYTES = 30*1024*1024
MASK_ARMS = {"karyogram": "karyogram", "metaphase": "learned"}
CHROMOSOMES = ["chr9_0", "chr9_1", "chr22_0", "chr22_1"]
LOCK = threading.Lock()


class UserError(ValueError):
    """Message is safe to show to the user."""


def decode(text):
    if not isinstance(text, str):
        raise UserError("요청 자료가 올바르지 않습니다.")
    try:
        return base64.b64decode(text, validate=True)
    except ValueError as error:
        raise UserError("요청 자료가 올바르지 않습니다.") from error


def open_photo(data):
    if not 0 < len(data) <= MAX_IMAGE_BYTES:
        raise UserError("사진은 20MB 이하여야 합니다.")
    with Image.open(BytesIO(data)) as source:
        if source.format not in ("JPEG", "PNG", "WEBP"):
            raise UserError("JPEG, PNG, WebP 사진을 선택하세요.")
        if source.width*source.height > MAX_PIXELS:
            raise UserError("사진이 너무 큽니다(3천만 화소 이하).")
        return ImageOps.exif_transpose(source).convert("RGB")


def check_box(photo, box):
    if not isinstance(box, list) or len(box) != 4 or any(
            type(v) not in (int, float) or not math.isfinite(v) for v in box):
        raise UserError("상자 좌표가 올바르지 않습니다.")
    x1, y1, x2, y2 = box
    if not (0 <= x1 < x2 <= photo.width and 0 <= y1 < y2 <= photo.height) or min(x2-x1, y2-y1) < 5:
        raise UserError("상자가 너무 작거나 사진 밖에 있습니다.")
    return [float(v) for v in box]


def check_boxes(photo, boxes):
    if not isinstance(boxes, dict) or set(boxes) != {"9", "22"} or any(
            not isinstance(p, list) or len(p) != 2 for p in boxes.values()):
        raise UserError("9번과 22번 상자를 각각 두 개 지정하세요.")
    result = {n: [check_box(photo, b) for b in boxes[n]] for n in ("9", "22")}
    flat = result["9"]+result["22"]
    for i, p in enumerate(flat):
        for q in flat[i+1:]:
            x = max(0, min(p[2], q[2])-max(p[0], q[0]))
            y = max(0, min(p[3], q[3])-max(p[1], q[1]))
            if x*y > .5*min((p[2]-p[0])*(p[3]-p[1]), (q[2]-q[0])*(q[3]-q[1])):
                raise UserError("상자가 크게 겹칩니다. 같은 염색체를 두 번 지정했는지 확인하세요.")
    return result


def check_masks(photo, masks):
    if masks is None:
        return None
    if not isinstance(masks, list) or len(masks) != 4 or any(
            not isinstance(m, dict) or set(m) != {"id", "bounds", "mask_png_base64"} for m in masks):
        raise UserError("윤곽 네 개가 필요합니다.")
    if [m["id"] for m in masks] != CHROMOSOMES:
        raise UserError("윤곽 순서가 올바르지 않습니다.")
    out = []
    for m in masks:
        l, t, r, b = map(int, check_box(photo, m["bounds"]))
        data = decode(m["mask_png_base64"])
        with Image.open(BytesIO(data)) as im:      # header only, before any pixel is decoded
            if im.format != "PNG" or im.size != (r-l, b-t):
                raise UserError("윤곽 크기가 사진과 맞지 않습니다.")
        out.append(dict(id=m["id"], bounds=[l, t, r, b], mask_png_base64=m["mask_png_base64"]))
    return out


def detect(photo, layout):
    import scope_ef_screening as scope
    if layout not in ("auto", "karyogram", "metaphase", "wellcome"):
        raise UserError("사진 종류를 다시 선택하세요.")
    with LOCK:
        found = scope.detect_boxes(photo, layout)
    # an undetected photo defaults to the choice the user made, or karyogram for 'auto' (the user can change it)
    kind = "metaphase" if layout == "metaphase" or (found["method"] == "detector" and found["boxes"]) else "karyogram"
    return dict(size=list(photo.size), boxes=found["boxes"], status=found["status"], reason=found["reason"],
                candidates=found["candidates"], photo_type=kind)


def split(photo, regions):
    import scope_ef_screening as scope
    if not isinstance(regions, dict) or not regions or set(regions)-{"9", "22"}:
        raise UserError("쌍 상자가 올바르지 않습니다.")
    out, failed = {}, {}
    for number, region in regions.items():
        found, reason = scope.split_pair(photo, check_box(photo, region))
        if found is None:
            failed[number] = reason
        else:
            out[number] = found["boxes"]
    return dict(boxes=out, failed=failed)


def ph_v3_block(photo, boxes, kind, masks):
    """Frozen round-3 t(9;22) rule (scope_ph_v3), informational; a failure here never hides the E/F result."""
    try:
        import scope_ph_v3
        return scope_ph_v3.assess(photo, boxes, kind, masks=masks)
    except Exception as error:   # noqa: BLE001 - report as held
        print("SCOPE ph_v3 error:", repr(error), flush=True)
        return dict(model_id="ph_v3_cnn_size", status="held", reason="ph_v3_error")


def ph_v6_block(photo, boxes, kind, masks):
    """Frozen v6 t(9;22) rule (scope_ph_v6), the ACTIVE rule since 2026-11-28; a failure here never hides E/F."""
    try:
        import scope_ph_v6
        return scope_ph_v6.assess(photo, boxes, kind, masks=masks)
    except Exception as error:   # noqa: BLE001 - report as held
        print("SCOPE ph_v6 error:", repr(error), flush=True)
        return dict(model_id="ph_v6_ft_size", status="held", reason="ph_v6_error")


PH_ACTIVE = "ph_v6"   # which t(9;22) block the site should show; ph_v3 stays in the response as a reference


def score(photo, payload):
    import scope_ef_screening as scope
    boxes = check_boxes(photo, payload.get("boxes"))
    kind = payload.get("photo_type")
    if kind not in MASK_ARMS:
        raise UserError("분석 방식을 선택하세요.")
    masks = check_masks(photo, payload.get("masks"))
    with LOCK:
        result = scope.screen(photo, boxes, masks=masks, mask_arm=MASK_ARMS[kind],
                              request_id=payload["request_id"], input_id=payload["input_id"])
        result["ph_v6"] = ph_v6_block(photo, boxes, kind, masks)
        result["ph_v3"] = ph_v3_block(photo, boxes, kind, masks)
        result["ph_active"] = PH_ACTIVE
    result["boxes"], result["size"] = boxes, list(photo.size)
    return result


def allowed_origin(headers):
    """Same-origin page on this PC, or the one public https address named in SCOPE_PUBLIC_ORIGIN
    (e.g. a Tailscale Funnel URL; Claude, 2026-12-03). The server itself still listens on 127.0.0.1 only."""
    host, origin = headers.get("Host", ""), headers.get("Origin")
    if host.split(":")[0] in ("127.0.0.1", "localhost") and origin == "http://" + host:
        return True
    public = os.environ.get("SCOPE_PUBLIC_ORIGIN", "").rstrip("/")
    return bool(public) and origin == public and "https://" + host == public


def handle(path, headers, read):
    """Returns (http_status, body_bytes). Same-origin JSON only (this PC, or the configured public address)."""
    def reply(status, data):
        return status, json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8")
    if not allowed_origin(headers):
        return reply(403, {"error": "이 컴퓨터의 SCOPE 화면에서만 사용할 수 있습니다."})
    try:
        if headers.get("Content-Type", "").split(";")[0] != "application/json":
            raise UserError("JSON 요청이 필요합니다.")
        length = int(headers.get("Content-Length", "0"))
        if not 0 < length <= MAX_JSON_BYTES:
            raise UserError("요청이 너무 큽니다.")
        payload = json.loads(read(length))
        if not isinstance(payload, dict):
            raise UserError("요청 자료가 올바르지 않습니다.")
        for key in ("request_id", "input_id"):
            if not isinstance(payload.get(key), str) or not 0 < len(payload[key]) <= 80:
                raise UserError("요청 번호가 올바르지 않습니다.")
        photo = open_photo(decode(payload.get("image_base64")))
        result = (detect(photo, payload.get("layout")) if path == "/scope/detect" else
                  split(photo, payload.get("regions")) if path == "/scope/split" else score(photo, payload))
        result.update(request_id=payload["request_id"], input_id=payload["input_id"])
        return reply(200, result)
    except UserError as error:
        return reply(400, {"error": str(error)})
    except (ValueError, OSError, Image.DecompressionBombError) as error:
        print("SCOPE request error:", repr(error), flush=True)
        return reply(400, {"error": "사진이나 입력을 처리하지 못했습니다."})
    except Exception as error:   # never show a partial result
        print("SCOPE analysis error:", repr(error), flush=True)
        return reply(500, {"error": "분석 중 문제가 생겼습니다."})
