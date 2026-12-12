"""Layout-based chr9/chr22 box finder for printed karyograms (Claude, 2026-11-25). No learned weights.

Two layouts:
  partial - only the chr9 pair and the chr22 pair are shown (common t(9;22) figure): 4 chromosome blobs,
            split into two x-groups; the group with larger chromosomes is chr9.
  full    - standard ISCN arrangement: 4 rows with 5 / 7 / 6 / 5-6 pair groups (1-5, 6-12, 13-18, 19-22+X,Y).
            chr9 = row 2, group 4; chr22 = row 4, group 4.
Returns status 'found' only when the layout checks pass; otherwise 'review' with a reason (the user selects boxes).
Automatic boxes must always be confirmed by the user.
"""
import json

import numpy as np
from scipy import ndimage as ndi

ROW_GROUPS = ((5,), (7,), (6,), (5, 6))
CROP_LIMIT = 80


def foreground(photo):
    rgb = np.asarray(photo.convert("RGB"), dtype=np.float32)
    gray = rgb.mean(2)
    sat = rgb.max(2)-rgb.min(2)
    gray = np.where(sat > 60, 255., gray)           # coloured labels, arrows, FISH -> background
    bg = float(np.percentile(gray, 90))
    dark = float(np.percentile(gray, 2))
    level = bg-max(20., (bg-dark)*.22)
    sigma = max(.8, min(gray.shape)/800)
    return ndi.gaussian_filter(gray, sigma) < level, gray


def blobs(photo):
    """Chromosome-like components: [dict(box, area, cx, cy, h, w)]."""
    fg, gray = foreground(photo)
    H, W = fg.shape
    r = max(1, round(min(H, W)/500))
    # remove thin horizontal rules (karyogram underlines) so small chromosomes resting on them stay separate
    run = max(15, round(.05*W)) | 1                   # odd: 1-D min/max filters == binary_opening exactly
    lines = ndi.maximum_filter1d(ndi.minimum_filter1d(fg.astype(np.uint8), run, axis=1, mode="constant", cval=0),
                                 run, axis=1, mode="constant", cval=0).astype(bool)
    ll, ln = ndi.label(lines)
    thin = max(3, round(.01*H))
    for i, sl in enumerate(ndi.find_objects(ll), 1):
        if sl is not None and sl[0].stop-sl[0].start <= thin:
            fg[sl][ll[sl] == i] = False
    fg = ndi.binary_closing(fg, np.ones((2*r+1, 2*r+1)))
    labels, n = ndi.label(fg, np.ones((3, 3)))
    edge = set(np.unique(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1]))))-{0}
    first_areas = np.bincount(labels.ravel())
    for i, sl in enumerate(ndi.find_objects(labels), 1):
        if sl is None:
            continue
        sh, sw = sl[0].stop-sl[0].start, sl[1].stop-sl[1].start
        sparse = first_areas[i] < .15*sh*sw
        if sh > .9*H or sw > .9*W or ((sh > .2*H or sw > .2*W) and sparse):
            edge.add(i)                               # frame lines / panel borders spanning the figure
    if edge:                                          # frames / panels touching the border
        fg[np.isin(labels, list(edge))] = False
    fg = ndi.binary_fill_holes(fg)
    labels, n = ndi.label(fg, np.ones((3, 3)))
    if n == 0:
        return []
    areas = np.bincount(labels.ravel())
    dist = ndi.distance_transform_edt(fg)
    index = np.arange(1, n+1)
    thick_all = ndi.maximum(dist, labels, index)          # per-component values in one pass each
    gray_all = ndi.mean(gray, labels, index)
    out = []
    for i, sl in enumerate(ndi.find_objects(labels), 1):
        if sl is None:
            continue
        y, x = sl
        h, w = y.stop-y.start, x.stop-x.start
        area = int(areas[i])
        if area < max(40, H*W*2e-5) or area > H*W*.05:
            continue                                  # specks / FISH panels / big boxes
        if w > 2.2*h or h > 12*w:
            continue                                  # arrows, underlines, frame lines
        fill = area/(h*w)
        thick = float(thick_all[i-1])
        if fill < .4 or thick < .14*min(h, w):
            continue                                  # thin-stroke text and arrow outlines
        mean_gray = float(gray_all[i-1])
        out.append(dict(box=[x.start, y.start, x.stop, y.stop], area=area, h=h, w=w,
                        cx=(x.start+x.stop)/2, cy=(y.start+y.stop)/2, fill=fill, mean_gray=mean_gray))
    return out


def _split_gaps(values, sizes, factor):
    """Split sorted 1-D positions into groups at gaps larger than factor * typical size."""
    order = np.argsort(values)
    groups, cur = [], [order[0]]
    for a, b in zip(order[:-1], order[1:]):
        if values[b]-values[a] > factor*np.median(sizes):
            groups.append(cur)
            cur = []
        cur.append(b)
    groups.append(cur)
    return groups


def _pad(box, photo, frac=.08):
    x1, y1, x2, y2 = box
    p = max(2, round(frac*max(x2-x1, y2-y1)))
    return [max(0, x1-p), max(0, y1-p), min(photo.width, x2+p), min(photo.height, y2+p)]


def partial(photo, items):
    if items:
        biggest = max(b["area"] for b in items)
        items = [b for b in items if b["area"] >= .12*biggest]   # drop text and specks
    if len(items) < 4:
        return None, "partial_too_few_blobs"
    items = sorted(items, key=lambda b: -b["area"])
    top = items[:4]
    if len(items) > 4 and items[4]["area"] > .5*top[3]["area"]:
        return None, "partial_extra_blob"
    top = sorted(top, key=lambda b: b["cx"])
    xs = np.array([b["cx"] for b in top])
    gaps = np.diff(xs)
    k = int(np.argmax(gaps))
    if k != 1 or gaps[1] < 1.3*max(gaps[0], gaps[2]):
        return None, "partial_pairs_unclear"
    left, right = top[:2], top[2:]
    la, ra = sum(b["area"] for b in left), sum(b["area"] for b in right)
    nine, twentytwo = (left, right) if la >= ra else (right, left)
    if min(b["h"] for b in nine) <= 1.1*max(b["h"] for b in twentytwo) and \
            sum(b["area"] for b in nine) < 1.4*sum(b["area"] for b in twentytwo):
        return None, "partial_sizes_unclear"
    return {"9": [_pad(b["box"], photo) for b in nine], "22": [_pad(b["box"], photo) for b in twentytwo]}, None


def _merge(group, items):
    xs1 = min(items[i]["box"][0] for i in group); ys1 = min(items[i]["box"][1] for i in group)
    xs2 = max(items[i]["box"][2] for i in group); ys2 = max(items[i]["box"][3] for i in group)
    return [xs1, ys1, xs2, ys2]


def _pair_gap_limit(rows, items):
    """One gap threshold for the whole karyogram: gaps inside a pair are small, gaps between pairs large.
    Otsu split of the log edge gaps of all rows; None when the two kinds are not clearly separated."""
    gaps = []
    for r in rows:
        o = sorted(r, key=lambda i: items[i]["box"][0])
        right = items[o[0]]["box"][2]
        for i in o[1:]:
            gaps.append(max(1., items[i]["box"][0]-right))
            right = max(right, items[i]["box"][2])
    if len(gaps) < 20:
        return None
    g = np.sort(np.log(gaps))
    best, cut = -1, None
    for k in range(3, len(g)-3):
        a, b = g[:k], g[k:]
        score = len(a)*len(b)*(a.mean()-b.mean())**2
        if score > best:
            best, cut = score, k
    a, b = g[:cut], g[cut:]
    if b.mean()-a.mean() < np.log(2.5):                  # less than 2.5x apart: no clear pair/between split
        return None
    return float(np.exp((a.max()+b.min())/2))


def _x_groups(row, items, limit=None):
    """Split a row into pair groups at horizontal edge gaps wider than limit (default 0.8 x median blob width)."""
    order = sorted(row, key=lambda i: items[i]["box"][0])
    if limit is None:
        limit = .8*np.median([items[i]["w"] for i in row])
    groups, cur, right = [], [order[0]], items[order[0]]["box"][2]
    for i in order[1:]:
        if items[i]["box"][0]-right > limit:
            groups.append(cur)
            cur = []
        cur.append(i)
        right = max(right, items[i]["box"][2])
    groups.append(cur)
    return groups


def _is_label_row(row, items, previous_median):
    """Printed number rows: uniform small heights directly under a chromosome row."""
    h = np.array([items[i]["h"] for i in row], dtype=float)
    return previous_median is not None and np.median(h) < .66*previous_median and h.std()/h.mean() < .12


def full(photo, items):
    if len(items) < 40:
        return None, "full_too_few_blobs"
    hs = np.array([b["h"] for b in items], dtype=float)
    cy = np.array([b["cy"] for b in items])
    rows = _split_gaps(cy, hs, .6)
    rows = sorted([r for r in rows if len(r) >= 6], key=lambda r: np.mean(cy[r]))
    kept, prev = [], None
    for r in rows:
        if _is_label_row(r, items, prev):
            continue
        kept.append(r)
        prev = float(np.median([items[i]["h"] for i in r]))
    rows = kept
    if len(rows) != 4:
        return None, f"full_rows_{len(rows)}"
    found = {}
    for ri, (row, allowed) in enumerate(zip(rows, ROW_GROUPS)):
        groups = _x_groups(row, items)
        if len(groups) not in allowed:
            return None, f"full_row{ri+1}_groups_{len(groups)}"
        target = {1: "9", 3: "22"}.get(ri)
        if target:
            g = sorted(groups[3], key=lambda i: items[i]["cx"])
            if len(g) != 2:
                return None, f"full_chr{target}_members_{len(g)}"
            found[target] = [_pad(items[i]["box"], photo) for i in g]
    return found, None


def drop_labels(items):
    """Remove printed pair numbers / small marks sitting just under a chromosome (Claude, 2026-12-01).
    A label is small next to the chromosomes, starts right below a taller blob it overlaps in x, and is not taller
    than wide by much. Small chromosomes (19-22, Y) stand on their own row line, far below the previous row."""
    if len(items) < 10:
        return items
    big = np.median(sorted(b["h"] for b in items)[len(items)//2:])
    keep = []
    for b in items:
        small = b["h"] < .42*big and b["h"] < 2.2*b["w"]
        def under(o, ratio, gap):
            return (o is not b and o["h"] > ratio*b["h"] and min(o["box"][2], b["box"][2])-max(o["box"][0], b["box"][0]) > 0
                    and -.2*b["h"] <= b["box"][1]-o["box"][3] <= gap*b["h"])
        # far smaller than the blob above it, or (bold numbers under small chromosomes) a little smaller and almost touching
        above = small and any(under(o, 1.6, 1.2) or under(o, 1.15, .5) for o in items)
        if not above:
            keep.append(b)
    return keep


def _rows_by_overlap(items):
    """Group blobs into rows: same row when their vertical extents overlap by > 40% of the shorter one."""
    order = sorted(range(len(items)), key=lambda i: items[i]["cy"])
    rows = []
    for i in order:
        y1, y2 = items[i]["box"][1], items[i]["box"][3]
        for r in rows:
            ry1, ry2 = r["y"]
            ov = min(y2, ry2)-max(y1, ry1)
            if ov > .4*min(y2-y1, r["h"]):
                r["m"].append(i); r["y"] = (min(ry1, y1), max(ry2, y2)); r["h"] = np.median([items[k]["h"] for k in r["m"]])
                break
        else:
            rows.append(dict(m=[i], y=(y1, y2), h=y2-y1))
    return [r["m"] for r in sorted(rows, key=lambda r: r["y"][0])]


def full_order(photo, items):
    """Layout-agnostic fallback: pair groups read row by row; the 9th group is chr9 and the 22nd is chr22.
    Accepts any number of rows as long as there are 23-25 groups and sizes fall the way an ISCN karyogram does.
    A group with one blob (touching homologues) is split with split_pair."""
    items = drop_labels(items)
    if len(items) < 30:
        return None, "order_too_few_blobs"
    rows = [r for r in _rows_by_overlap(items) if len(r) >= 2]
    limit = _pair_gap_limit(rows, items)
    groups = []
    for r in rows:
        groups += _x_groups(r, items, limit)
    if not 23 <= len(groups) <= 25:
        return None, f"order_groups_{len(groups)}"
    area = [sum(items[i]["area"] for i in g)/len(g) for g in groups]   # mean blob area per group
    h = [np.mean([items[i]["h"] for i in g]) for g in groups]
    if not (np.mean(h[0:5]) > np.mean(h[12:18]) > np.mean(h[18:22]) and h[8] > 1.4*h[21] and area[8] > 1.8*area[21]):
        return None, "order_sizes_unclear"
    if sum(len(g) == 2 for g in groups[:22]) < 16:                      # most autosome groups must be clean pairs
        return None, "order_pairs_unclear"
    found = {}
    for n, k in (("9", 8), ("22", 21)):
        g = sorted(groups[k], key=lambda i: items[i]["cx"])
        if len(g) == 2:
            found[n] = [_pad(items[i]["box"], photo) for i in g]
        elif len(g) == 1:
            # one blob is a touching pair only if it is clearly wider than a single chromosome; otherwise the
            # other homologue went missing (faint, broken) and cutting this blob would make two wrong boxes
            singles = [items[i]["w"] for gg in groups for i in gg if len(gg) == 2]
            if items[g[0]]["w"] < 1.6*np.median(singles):
                return None, f"order_chr{n}_members_1"
            import scope_ef_screening as scope
            s, why = scope.split_pair(photo, _pad(items[g[0]]["box"], photo))
            if s is None:
                return None, f"order_chr{n}_split_{why}"
            found[n] = s["boxes"]
        else:
            return None, f"order_chr{n}_members_{len(g)}"
    return found, None


def _intervals(idx, items, axis):
    """Merge blob extents of idx along axis (0=x, 1=y) -> list of (start, stop, members)."""
    lo, hi = (0, 2) if axis == 0 else (1, 3)
    order = sorted(idx, key=lambda i: items[i]["box"][lo])
    out = []
    for i in order:
        a, b = items[i]["box"][lo], items[i]["box"][hi]
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
            out[-1][2].append(i)
        else:
            out.append([a, b, [i]])
    return out


def regions(items, size, limit=3000):
    """Recursive XY-cut over blob extents. Yields index lists for every node and every contiguous run of
    sibling nodes (a karyogram is split into rows by the same white gaps that separate figure panels)."""
    min_gap = .012*max(size)
    seen, out = set(), []

    def visit(idx, depth):
        key = tuple(sorted(idx))
        if key in seen or len(out) > limit or depth > 6:
            return
        seen.add(key)
        out.append((list(idx), True))
        best = None
        for axis in (0, 1):
            iv = _intervals(idx, items, axis)
            gaps = [iv[k+1][0]-iv[k][1] for k in range(len(iv)-1)]
            if gaps and max(gaps) >= min_gap and (best is None or max(gaps) > best[0]):
                best = (max(gaps), axis, iv, gaps)
        if best is None:
            return
        _, axis, iv, gaps = best
        children, cur = [], list(iv[0][2])
        for k, g in enumerate(gaps):
            if g >= min_gap:
                children.append(cur)
                cur = []
            cur += iv[k+1][2]
        children.append(cur)
        for a in range(len(children)):
            for b in range(a+1, len(children)+1):
                run = [i for c in children[a:b] for i in c]
                if 1 < b-a < len(children) and len(run) >= 40:
                    k2 = tuple(sorted(run))
                    if k2 not in seen:
                        seen.add(k2)
                        out.append((run, False))
        for c in children:
            if len(c) >= 4:
                visit(c, depth+1)

    visit(list(range(len(items))), 0)
    return out


def detect(photo):
    """Returns dict(status, reason, boxes|None, layout, candidates).
    partial layout is tried on the whole image only (on sub-regions any 4 blobs would match);
    the full ISCN layout is searched in every XY-cut region, so multi-panel figures work.
    Several distinct karyograms -> 'review' with all candidates (the user picks)."""
    items = blobs(photo)
    boxes, p_reason = partial(photo, items)
    if boxes is not None:
        return dict(status="found", reason=None, boxes=boxes, layout="partial", blobs=len(items), candidates=[boxes])
    try:                                                   # printed pair numbers (strongest cue when present)
        import karyo_label_ocr as ocr
        lab, lab_reason = ocr.locate(photo, items)
    except Exception as e:                                 # noqa: BLE001 - model missing etc.: layout rules only
        lab, lab_reason = [], "labels_error:"+type(e).__name__
    if len(lab) == 1:
        return dict(status="found", reason=None, boxes=lab[0], layout="labels", blobs=len(items), candidates=lab)
    if len(lab) > 1:
        return dict(status="review", reason="multiple_karyograms", boxes=None, layout="labels", blobs=len(items),
                    candidates=lab)
    found, reasons = {}, set()
    crops, done = 0, []
    for idx, node in sorted(regions(items, photo.size), key=lambda r: len(r[0]), reverse=True):
        if len(idx) < 40:
            continue
        sub = [items[i] for i in idx]
        b, reason = full(photo, sub)
        if b is None and node:
            b, r2 = full_order(photo, sub)
            reason = reason if b is None else None
            if b is None:
                reasons.add(r2)
        if b is None and crops < CROP_LIMIT:
            # thresholds depend on the whole figure (dark FISH panels etc.): re-segment the region alone
            x1 = min(t["box"][0] for t in sub); y1 = min(t["box"][1] for t in sub)
            x2 = max(t["box"][2] for t in sub); y2 = max(t["box"][3] for t in sub)
            m = round(.03*max(x2-x1, y2-y1))
            box = (max(0, x1-m), max(0, y1-m), min(photo.width, x2+m), min(photo.height, y2+m))
            if box in done:
                reasons.add(reason)
                continue
            done.append(box)
            crops += 1
            crop = photo.crop(box)
            citems = blobs(crop)
            b, reason = full(crop, citems)
            if b is None and node:
                b, r2 = full_order(crop, citems)
                if b is None:
                    reasons.add(r2)
            if b is not None:
                b = {n: [[v+box[k % 2] for k, v in enumerate(bx)] for bx in b[n]] for n in b}
        if b is None:
            reasons.add(reason)
            continue
        found[json.dumps(b)] = b
    cands = list(found.values())
    # identical karyogram found through nested regions may give overlapping duplicates; keep distinct chr9 boxes
    distinct = []
    for c in cands:
        if not any(_same(c, d) for d in distinct):
            distinct.append(c)
    if len(distinct) == 1:
        return dict(status="found", reason=None, boxes=distinct[0], layout="full", blobs=len(items), candidates=distinct)
    if len(distinct) > 1:
        return dict(status="review", reason="multiple_karyograms", boxes=None, layout="full", blobs=len(items),
                    candidates=distinct)
    return dict(status="review", reason=p_reason+",full_not_found", boxes=None, layout=None, blobs=len(items),
                candidates=[])


def _box_iou(p, q):
    x1, y1 = max(p[0], q[0]), max(p[1], q[1]); x2, y2 = min(p[2], q[2]), min(p[3], q[3])
    i = max(0, x2-x1)*max(0, y2-y1)
    return i/((p[2]-p[0])*(p[3]-p[1])+(q[2]-q[0])*(q[3]-q[1])-i)


def _same(a, b, tol=.5):
    def iou(p, q):
        x1, y1 = max(p[0], q[0]), max(p[1], q[1]); x2, y2 = min(p[2], q[2]), min(p[3], q[3])
        i = max(0, x2-x1)*max(0, y2-y1)
        return i/((p[2]-p[0])*(p[3]-p[1])+(q[2]-q[0])*(q[3]-q[1])-i)
    return all(max(iou(x, y) for y in b[n]) > tol for n in ("9", "22") for x in a[n])
