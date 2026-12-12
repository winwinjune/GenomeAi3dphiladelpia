"""Per-chromosome inspection for the site's detail view (Claude, 2026-11-26). EXPLORATORY, not validated.

For each of chr9_0, chr9_1, chr22_0, chr22_1 (upright pieces):
  - band profile: mean darkness per row inside the mask, resampled to N points (top -> bottom of the upright piece)
  - length, area, an upright image (PNG) for side-by-side display
Structure comparison, following the Ph structure der(22) = 22pter->22q11 :: 9q34->9qter (Rowley 1973; Groffen 1984):
  the SHORTER 22 is compared with
    H0  'normal homologue'  : the other 22 resampled to the same length
    H1  'derivative model'  : top part of the other 22 (fraction a) + bottom part of the SHORTER 9 (fraction b),
        lengths constrained so a*L22 + b*L9 = L_short. Both orientations of every piece are tried
        (p/q orientation is unknown after upright rotation).
  H1 has more freedom than H0, so 'H1 fits better' is expected by chance; the gap is shown, never used as a verdict.
"""
import base64
from io import BytesIO

import numpy as np
from PIL import Image

N = 64
IDS = ("chr9_0", "chr9_1", "chr22_0", "chr22_1")


def profile(piece, n=N):
    m, g = piece["mask"], piece["gray"]
    rows = np.nonzero(m.any(1))[0]
    if len(rows) < 4:
        return None
    vals = np.array([(255-g[r][m[r]]).mean() for r in range(rows[0], rows[-1]+1) if m[r].any()], dtype=float)
    x = np.linspace(0, 1, len(vals))
    out = np.interp(np.linspace(0, 1, n), x, vals)
    s = out.std()
    return (out-out.mean())/s if s > 1e-6 else out*0


def resample(p, n):
    return np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(p)), p)


def corr(a, b):
    a, b = a-a.mean(), b-b.mean()
    d = np.sqrt((a*a).sum()*(b*b).sum())
    return float((a*b).sum()/d) if d > 1e-9 else 0.0


def piece_png(piece, height=180):
    g = np.where(piece["mask"], piece["gray"], 255).clip(0, 255).astype(np.uint8)
    im = Image.fromarray(g)
    scale = height/max(1, im.height)
    im = im.resize((max(1, round(im.width*scale)), height), Image.Resampling.LANCZOS)
    buf = BytesIO()
    im.save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def derivative_fit(short, normal_same, normal_other, l_short, l_same, l_other, top_range, n=N):
    """Best H0 and H1 correlations for 'short' (all profiles at full resolution of N points)."""
    best0 = max(corr(short, p) for p in (normal_same, normal_same[::-1]))
    best1, arg = -2.0, None
    for s in (short, short[::-1]):
        for same in (normal_same, normal_same[::-1]):
            for other in (normal_other, normal_other[::-1]):
                for a in np.linspace(*top_range, 21):
                    b = (l_short-a*l_same)/max(1, l_other)
                    if not .03 <= b <= .5:
                        continue
                    top = same[:max(2, int(round(a*n)))]
                    tail = other[n-max(2, int(round(b*n))):]
                    k = len(top)/(len(top)+len(tail))
                    model = np.concatenate((resample(top, max(2, round(k*n))), resample(tail, max(2, n-round(k*n)))))
                    r = corr(s, resample(model, n))
                    if r > best1:
                        best1, arg = r, dict(top_fraction=float(a), tail_fraction=float(b))
    return dict(normal_homologue_r=best0, derivative_model_r=best1, gap=best1-best0, fit=arg)


def inspect(pieces, structure=False):
    profs = [profile(p) for p in pieces]
    lens = [int(np.ptp(np.nonzero(p["mask"].any(1))[0])+1) for p in pieces]
    areas = [int(p["mask"].sum()) for p in pieces]
    chromosomes = [dict(id=i, length_px=lens[k], area_px=areas[k], image_png_base64=piece_png(pieces[k]),
                        profile=None if profs[k] is None else [round(float(v), 3) for v in profs[k]])
                   for k, i in enumerate(IDS)]
    out = dict(status="exploratory", chromosomes=chromosomes,
               note=("밴드 무늬 비교는 검증되지 않은 탐색 도구입니다. 사진 해상도, 굽음, 윤곽 오차에 크게 영향을 받고 "
                     "구조 모형은 자유도가 커서 우연히 더 잘 맞을 수 있습니다. 전좌 판정이 아닙니다."),
               basis="der(22) = 22pter→22q11::9q34→9qter, der(9) = 9pter→9q34::22q11→22qter (Rowley 1973; Groffen 1984)")
    if not structure or any(p is None for p in profs):
        return out
    s22, n22 = (2, 3) if areas[2] <= areas[3] else (3, 2)
    s9, l9 = (0, 1) if areas[0] <= areas[1] else (1, 0)
    # der(22): top of 22 (22q11 lies roughly in the upper third to half of 22) + 9q34->qter tail from the normal 9
    d22 = derivative_fit(profs[s22], profs[n22], profs[s9], lens[s22], lens[n22], lens[s9], (.2, .6))
    out["structure"] = dict(shorter_22=IDS[s22], other_22=IDS[n22], shorter_9=IDS[s9], longer_9=IDS[l9],
                            der22=d22, note="gap > 0 means the derivative model fits better than a normal homologue; "
                                            "expected by chance because the model has more freedom")
    return out
