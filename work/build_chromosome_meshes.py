import base64
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra


project = Path(r"C:\chromosome_ai")
data_root = project / "philadelphia_data"
output = Path(__file__).parent / "chromosome_3d_data.json"


def image_url(path):
    media_type = "image/jpeg" if path.suffix.lower() == ".jpg" else "image/png"
    return f"data:{media_type};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"


def foreground(image):
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    border = np.concatenate((gray[0], gray[-1], gray[:, 0], gray[:, -1]))
    background = float(np.median(border))
    contrast = background - float(np.percentile(gray, 3))
    if contrast < 18:
        raise ValueError("The foreground cannot be separated from this crop")
    mask = ndi.gaussian_filter(gray, 0.6) < background - max(9, contrast * 0.12)
    labels, _ = ndi.label(mask, np.ones((3, 3)))
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    main = labels == sizes.argmax()
    if not main.any():
        raise ValueError("Empty foreground")

    # Retain nearby dark components such as a detached small arm.
    distance = ndi.distance_transform_edt(~main)
    keep = main.copy()
    for index in np.flatnonzero(sizes >= max(4, main.sum() * 0.025)):
        piece = labels == index
        if distance[piece].min() <= min(gray.shape) * 0.26:
            keep |= piece
    return gray, ndi.binary_fill_holes(keep)


def sample_fields(image):
    gray, mask = foreground(image)
    y, x = np.where(mask)
    box = (max(0, x.min() - 2), max(0, y.min() - 2), min(image.width, x.max() + 3), min(image.height, y.max() + 3))
    x0, y0, x1, y1 = box
    gray = gray[y0:y1, x0:x1]
    mask = mask[y0:y1, x0:x1]
    factor = min(1.65, 94 / max(gray.shape))
    size = tuple(max(3, round(length * factor)) for length in (gray.shape[1], gray.shape[0]))
    sampled_gray = np.asarray(Image.fromarray(gray).resize(size, Image.Resampling.BILINEAR))
    sampled_mask = np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).resize(size, Image.Resampling.BILINEAR)) > 127
    sampled_gray = np.pad(sampled_gray, 2, mode="edge")
    sampled_mask = np.pad(sampled_mask, 2)
    signed = ndi.distance_transform_edt(sampled_mask) - ndi.distance_transform_edt(~sampled_mask)
    signed = ndi.gaussian_filter(signed, 0.65)
    low, high = np.percentile(sampled_gray[sampled_mask], [4, 98])
    bands = np.clip((sampled_gray - low) / max(16, high - low), 0, 1)
    return signed, bands, factor, int(y.max() - y.min() + 1)


def clip_triangle(triangle):
    polygon = []
    for start, end in zip(triangle, triangle[1:] + triangle[:1]):
        if start[2] > 0:
            polygon.append(start)
        if (start[2] > 0) != (end[2] > 0):
            t = start[2] / (start[2] - end[2])
            polygon.append((
                start[0] + t * (end[0] - start[0]),
                start[1] + t * (end[1] - start[1]),
                0.0,
                start[3] + t * (end[3] - start[3]),
            ))
    return polygon


def make_mesh(fields, pair_height):
    signed, bands, factor, _ = fields
    height, width = signed.shape
    scale = factor * pair_height
    positions, shades, faces = [], [], []
    indices = {}

    def index(point, direction):
        x, y, distance, tone = point
        z = direction * 1.85 * max(distance, 0) ** 0.65
        key = (round(x, 6), round(y, 6), round(z, 6))
        if key not in indices:
            indices[key] = len(positions)
            positions.append(((x - (width - 1) / 2) / scale, ((height - 1) / 2 - y) / scale, z / scale))
            shades.append(tone)
        return indices[key]

    for y in range(height - 1):
        for x in range(width - 1):
            square = [(xx, yy, signed[yy, xx], bands[yy, xx]) for xx, yy in (
                (x, y), (x, y + 1), (x + 1, y + 1), (x + 1, y)
            )]
            if max(point[2] for point in square) <= 0:
                continue
            for a, b, c in ((0, 1, 2), (0, 2, 3)):
                polygon = clip_triangle([square[a], square[b], square[c]])
                for j in range(1, len(polygon) - 1):
                    triangle = [polygon[0], polygon[j], polygon[j + 1]]
                    for direction in (1, -1):
                        face = [index(point, direction) for point in triangle]
                        if len(set(face)) == 3:
                            faces.append(face if direction == 1 else face[::-1])

    p = np.asarray(positions, dtype=np.float32)
    f = np.asarray(faces)
    normals = np.zeros_like(p)
    face_normals = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
    for i in range(3):
        np.add.at(normals, f[:, i], face_normals)
    normals /= np.maximum(1e-8, np.linalg.norm(normals, axis=1, keepdims=True))
    packed = np.column_stack((p, normals, shades)).astype("<f4")
    assert len(packed) < 65536 and len(faces) > 100 and np.isfinite(packed).all()
    return {
        "vertices": base64.b64encode(packed.tobytes()).decode("ascii"),
        "triangles": base64.b64encode(f.astype("<u2").tobytes()).decode("ascii"),
    }


def thin(mask):
    """Zhang–Suen thinning of the measured foreground silhouette."""
    mask = mask.copy()
    while True:
        changed = False
        for phase in (0, 1):
            center = mask[1:-1, 1:-1]
            p = [mask[:-2, 1:-1], mask[:-2, 2:], mask[1:-1, 2:], mask[2:, 2:],
                 mask[2:, 1:-1], mask[2:, :-2], mask[1:-1, :-2], mask[:-2, :-2]]
            neighbors = np.sum(p, axis=0)
            transitions = np.sum([~a & b for a, b in zip(p, p[1:] + p[:1])], axis=0)
            triplets = [(0, 2, 4), (2, 4, 6)] if phase == 0 else [(0, 2, 6), (0, 4, 6)]
            remove = center & (neighbors >= 2) & (neighbors <= 6) & (transitions == 1)
            for a, b, c in triplets:
                remove &= ~(p[a] & p[b] & p[c])
            if remove.any():
                center[remove] = False
                changed = True
        if not changed:
            return mask


def centerlines(signed):
    skeleton = thin(signed > 0)
    components, count = ndi.label(skeleton, np.ones((3, 3)))
    for component in range(1, count + 1):
        points = np.argwhere(components == component)
        if len(points) < 9:
            continue
        lookup = {tuple(point): i for i, point in enumerate(points)}
        edges, sources, targets = [], [], []
        for i, (y, x) in enumerate(points):
            for dy, dx in ((1, 0), (1, 1), (0, 1), (-1, 1)):
                j = lookup.get((y + dy, x + dx))
                if j is not None:
                    edges.extend([np.hypot(dy, dx)] * 2)
                    sources.extend([i, j])
                    targets.extend([j, i])
        graph = csr_matrix((edges, (sources, targets)), shape=(len(points), len(points)))
        end = int(np.argmax(dijkstra(graph, indices=0)))
        distances, parents = dijkstra(graph, indices=end, return_predecessors=True)
        current = int(np.argmax(distances))
        route = [current]
        while current != end:
            current = parents[current]
            route.append(current)
        if len(route) >= 9:
            yield ndi.gaussian_filter1d(points[route].astype(float), 1.2, axis=0, mode="nearest")


def make_dna(fields, pair_height):
    signed, _, factor, _ = fields
    height, width = signed.shape
    scale = factor * pair_height
    vertices, faces = [], []

    def tube(points, radius, pigment):
        base = len(vertices)
        radial_count = 6
        for point, tangent in zip(points, np.gradient(points, axis=0)):
            tangent /= max(1e-8, np.linalg.norm(tangent))
            axis = np.array([0.0, 0.0, 1.0]) if abs(tangent[2]) < 0.85 else np.array([0.0, 1.0, 0.0])
            u = np.cross(tangent, axis)
            u /= max(1e-8, np.linalg.norm(u))
            v = np.cross(tangent, u)
            for theta in np.linspace(0, 2 * np.pi, radial_count, endpoint=False):
                normal = np.cos(theta) * u + np.sin(theta) * v
                vertices.append([*(point + radius * normal), *normal, pigment])
        for i in range(len(points) - 1):
            for j in range(radial_count):
                a = base + i * radial_count + j
                b = base + i * radial_count + (j + 1) % radial_count
                faces.extend([(a, a + radial_count, b), (b, a + radial_count, b + radial_count)])

    for route in centerlines(signed):
        distance = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(route, axis=0), axis=1))))
        length = distance[-1]
        turns = max(1.2, length / 12)
        samples = np.linspace(0, length, max(24, int(turns * 20)))
        y, x = [np.interp(samples, distance, route[:, axis]) for axis in (0, 1)]
        dx, dy = np.gradient(x), -np.gradient(y)
        magnitude = np.maximum(np.hypot(dx, dy), 1e-6)
        radius = np.clip(0.40 * ndi.map_coordinates(signed, [y, x], order=1), 0.22, 3.3)
        phase = 2 * np.pi * turns * samples / length
        center = np.column_stack((x - (width - 1) / 2, (height - 1) / 2 - y, np.zeros_like(x))) / scale
        sideways = np.column_stack((-dy / magnitude, dx / magnitude, np.zeros_like(x)))
        offset = (sideways * np.cos(phase)[:, None] + np.column_stack((np.zeros_like(x), np.zeros_like(x), np.sin(phase))))
        offset *= (radius / scale)[:, None]
        strand_width = min(0.0045, 0.36 / scale)
        for sign in (-1, 1):
            tube(center + sign * offset, strand_width, 0.0 if sign < 0 else 0.18)
        for i in range(2, len(samples) - 2, 4):
            tube(np.stack((center[i] - offset[i], center[i] + offset[i])), strand_width * 0.6, [0.38, 0.60, 0.82][(i // 4) % 3])

    packed = np.asarray(vertices, dtype="<f4").reshape(-1, 7)
    assert len(packed) < 65536 and np.isfinite(packed).all()
    return {
        "vertices": base64.b64encode(packed.tobytes()).decode("ascii"),
        "triangles": base64.b64encode(np.asarray(faces, dtype="<u2").tobytes()).decode("ascii"),
    }


def pair_assets(entries):
    fields = []
    for path, _ in entries:
        with Image.open(path) as image:
            fields.append(sample_fields(image))
    height = max(item[3] for item in fields)
    return [
        {"image": image_url(path), "label": label, "mesh": make_mesh(sampled, height), "dna": make_dna(sampled, height)}
        for (path, label), sampled in zip(entries, fields)
    ]


def main():
    with (data_root / "manifests" / "normal_chr9_chr22_train_v1.csv").open(encoding="utf-8-sig", newline="") as stream:
        manifest = list(csv.DictReader(stream))

    references = {
        "9": ["1091451.jpg", "1056971.jpg"],
        "22": ["1057124.jpg", "1054193.jpg"],
    }
    crop_root = data_root / "crops" / "T922_CML"
    with (data_root / "experiments" / "t922_paired_exploratory_scores_v2.csv").open(encoding="utf-8-sig", newline="") as stream:
        scores = {row["crop_file"]: float(row["reference_distance"]) for row in csv.DictReader(stream)}
    payload = {"original": image_url(data_root / "reference_images" / "T922_CML.jpg"), "t922": {}, "tvg": {}, "scores": {}}

    for number, sources in references.items():
        payload["t922"][number] = pair_assets([
            (crop_root / f"T922_{number}.png", f"{number}번 정상 상동"),
            (crop_root / f"T922_der{number}.png", f"파생 {number}번"),
        ])
        payload["scores"][number] = {"normal": scores[f"T922_{number}.png"], "derivative": scores[f"T922_der{number}.png"]}
        payload["tvg"][number] = []
        for source in sources:
            matches = sorted(
                (row for row in manifest if row["chromosome"] == f"chr{number}" and row["source_image"] == source),
                key=lambda row: int(row["object_index"]),
            )
            assert len(matches) == 2 and all(row["reference_label"] == "TVG_source_normal" for row in matches)
            payload["tvg"][number].append({
                "source": source,
                "pair": pair_assets([
                    (Path(row["local_crop_path"]), f"{number}번 정상 상동 {i + 1}")
                    for i, row in enumerate(matches)
                ]),
            })

    output.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"Built 12 meshes from T922 and TVG crops, {output.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
