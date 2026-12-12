"""Standard karyogram layout parser for printed figures (Claude, 2026-11-28). Training-data extraction only.

Standard ISCN layout: row 1 = 1-5 (5 groups), row 2 = 6-12 (7), row 3 = 13-18 (6), row 4 = 19-22, X, Y (5-6).
chr9 = 4th group of row 2, chr22 = 4th group of row 4. Steps: dark foreground, long horizontal rules removed,
components; rows = clusters of component vertical centres; groups = x clusters split at large gaps; the layout is
accepted only when the group counts match (5, 7, 6, 5-7). The chosen pair regions go to scope_ef_screening.split_pair.
Returns dict(regions={"9": box, "22": box}, boxes={"9": [b, b], "22": [b, b]}) or (None, reason).
"""
import numpy as np
from scipy import ndimage as ndi


def foreground(photo):
    rgb = np.asarray(photo.convert("RGB"), np.float32)
    g = np.where(rgb.max(2)-rgb.min(2) > 60, 255., rgb.mean(2))       # coloured marks (arrows, labels) ignored
    bg = float(np.percentile(g, 75))
    fg = g < bg-max(25., .2*(bg-float(np.percentile(g, 1))))
    # long horizontal rules (underlines): runs much wider than tall
    lines = ndi.binary_opening(fg, np.ones((1, max(25, photo.width//25)), bool))
    fg = fg & ~ndi.binary_dilation(lines, np.ones((3, 1), bool))
    # bridge pale bands inside a chromosome (banded chromosomes fragment under the threshold)
    k = max(3, photo.height//120)
    return g, ndi.binary_fill_holes(ndi.binary_closing(fg, np.ones((k, 3), bool)))


def components(fg):
    lab, n = ndi.label(fg, np.ones((3, 3)))
    objs = ndi.find_objects(lab)
    out = []
    for i, sl in enumerate(objs, 1):
        h, w = sl[0].stop-sl[0].start, sl[1].stop-sl[1].start
        area = int((lab[sl] == i).sum())
        out.append(dict(y0=sl[0].start, y1=sl[0].stop, x0=sl[1].start, x1=sl[1].stop, h=h, w=w, area=area))
    return out


def rows_of(comps, height):
    """Cluster large components into rows by vertical overlap of their centres."""
    if not comps:
        return []
    big = sorted(comps, key=lambda c: (c["y0"]+c["y1"])/2)
    rows, cur = [], [big[0]]
    for c in big[1:]:
        top = min(x["y0"] for x in cur); bot = max(x["y1"] for x in cur)
        cy = (c["y0"]+c["y1"])/2
        if top-.1*(bot-top) <= cy <= bot+.1*(bot-top):
            cur.append(c)
        else:
            rows.append(cur); cur = [c]
    rows.append(cur)
    return rows


def groups_of(row, gap):
    row = sorted(row, key=lambda c: c["x0"])
    gs, cur = [], [row[0]]
    for c in row[1:]:
        if c["x0"]-max(x["x1"] for x in cur) > gap:
            gs.append(cur); cur = [c]
        else:
            cur.append(c)
    gs.append(cur)
    return gs


def box(cs):
    return [min(c["x0"] for c in cs), min(c["y0"] for c in cs), max(c["x1"] for c in cs), max(c["y1"] for c in cs)]


def parse(photo):
    import scope_ef_screening as scope
    g, fg = foreground(photo)
    comps = components(fg)
    if len(comps) < 20:
        return None, "few_components"
    hs = np.array([c["h"] for c in comps]); areas = np.array([c["area"] for c in comps])
    ref = np.percentile(hs[areas >= np.percentile(areas, 50)], 90)          # tall chromosomes
    keep = [c for c in comps if c["h"] >= .12*ref and c["area"] >= .004*ref*ref*3 and c["w"] < 4*ref]
    tall = [c for c in keep if c["h"] >= .22*ref]                          # row anchors: no label digits
    rows = [r for r in rows_of(tall, photo.height) if len(r) >= 4]
    if len(rows) < 3:
        return None, f"rows_{len(rows)}"
    rows = sorted(rows, key=lambda r: min(c["y0"] for c in r))
    # attach shorter components (small chromosomes) to the row whose band contains their centre
    for c in keep:
        if c["h"] >= .22*ref:
            continue
        cy = (c["y0"]+c["y1"])/2
        for r in rows:
            if min(x["y0"] for x in r)-2 <= cy <= max(x["y1"] for x in r)+2:
                r.append(c); break
    med_w = float(np.median([c["w"] for r in rows for c in r]))
    gs = [groups_of(r, 1.3*med_w) for r in rows]
    counts = [len(x) for x in gs]
    # row 2 (7 groups: 6-12) directly followed by row 3 (6 groups: 13-18); row 4 = next row with 4-7 groups
    for i in range(len(rows)-2):
        if counts[i] == 7 and counts[i+1] == 6 and 4 <= counts[i+2] <= 7:
            r9, r22 = box(gs[i][3]), box(gs[i+2][3])
            pad = lambda b: [max(0, b[0]-2), max(0, b[1]-2), min(photo.width, b[2]+2), min(photo.height, b[3]+2)]
            from ph_fresh2_boxes import trim                     # same underline rule as the fresh round-2 boxes
            out = dict(regions={"9": trim(photo, pad(r9)), "22": trim(photo, pad(r22))}, counts=counts, boxes={})
            for n in ("9", "22"):
                res, why = scope.split_pair(photo, out["regions"][n])
                if res is None:
                    return None, f"split_{n}_{why}"
                out["boxes"][n] = [[int(round(v)) for v in b] for b in res["boxes"]]
            return out, None
    return None, "layout_" + "_".join(map(str, counts))
