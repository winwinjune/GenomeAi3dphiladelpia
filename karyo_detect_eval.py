"""Score the automatic chr9/chr22 finder (scope_ef_screening.detect_boxes, layout 'karyogram') against the
hand-checked boxes of every manifest that has them (Claude, 2026-12-01). Detector development only: no AI rule,
threshold or label is involved.

Sets: dev = holdout25 (v2), fresh1 normal (v3), fresh1 positive (v4), fresh2 (v5). report = fresh3 (v8), kept apart:
look at it only after a detector change is final, so its number is not tuned.
Per photo:
  correct  - boxes returned and every hand box is matched one-to-one by a returned box of the same number
  wrong    - boxes returned but at least one does not match (dangerous: the user may not notice)
  none     - no boxes returned (the user draws them)
Match = IoU >= 0.3 and the hand box centre lies inside the returned box (returned boxes are padded ~8%).

    python karyo_detect_eval.py [dev|report|all] [--tag NAME]
"""
import json
import sys
import time
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
O = ROOT/"outputs"
SETS = {
    "holdout25": ("dev", O/"external_dataset_v2/holdout_manifest.json", O/"external_dataset_v2"),
    "fresh1_normal": ("dev", O/"external_dataset_v3/fresh_normal_manifest.json", O/"external_dataset_v2"),
    "fresh1_positive": ("dev", O/"external_dataset_v4/fresh_positive_manifest.json", O/"external_dataset_v4"),
    "fresh2": ("dev", O/"external_dataset_v5/fresh2_manifest.json", O),
    "fresh3": ("report", O/"external_dataset_v8/fresh3_manifest.json", O),
}


def iou(p, q):
    x1, y1, x2, y2 = max(p[0], q[0]), max(p[1], q[1]), min(p[2], q[2]), min(p[3], q[3])
    i = max(0, x2-x1)*max(0, y2-y1)
    return i/((p[2]-p[0])*(p[3]-p[1])+(q[2]-q[0])*(q[3]-q[1])-i)


def hit(truth, box):
    cx, cy = (truth[0]+truth[2])/2, (truth[1]+truth[3])/2
    return iou(truth, box) >= .3 and box[0] <= cx <= box[2] and box[1] <= cy <= box[3]


def judge(truth, found):
    if not found:
        return "none"
    for n in ("9", "22"):
        t, f = truth[n], found.get(n) or []
        if len(f) != 2 or not ((hit(t[0], f[0]) and hit(t[1], f[1])) or (hit(t[0], f[1]) and hit(t[1], f[0]))):
            return "wrong"
    return "correct"


def cases(which):
    for name, (group, man, base) in SETS.items():
        if which != "all" and group != which:
            continue
        m = json.loads(man.read_text(encoding="utf8"))
        for it in m.get("include", m):
            yield name, it["id"], base/it["file"].replace("\\", "/"), it["boxes"]


def main():
    sys.path.insert(0, str(ROOT/"work"))
    import scope_ef_screening as scope
    which = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else "dev"
    tag = sys.argv[sys.argv.index("--tag")+1] if "--tag" in sys.argv else "run"
    rows, t0 = [], time.time()
    for name, cid, path, truth in cases(which):
        photo = Image.open(path).convert("RGB")
        try:
            d = scope.detect_boxes(photo, "karyogram")
            found, reason, nc = d["boxes"], d["reason"], len((d.get("candidates") or {}).get("karyograms") or [])
            if found is None and nc:                       # several karyograms: right one among the offered sets?
                reason = (reason or "")+f",cands{nc}"
                if any(judge(truth, c) == "correct" for c in d["candidates"]["karyograms"]):
                    reason += ",right_in_cands"
        except Exception as e:                             # noqa: BLE001
            found, reason = None, "error:"+repr(e)[:80]
        rows.append(dict(set=name, id=cid, result=judge(truth, found), reason=reason, size=list(photo.size)))
    out = {}
    for r in rows:
        out.setdefault(r["set"], {"correct": 0, "wrong": 0, "none": 0})[r["result"]] += 1
    tot = {k: sum(v[k] for v in out.values()) for k in ("correct", "wrong", "none")}
    n = sum(tot.values())
    print(json.dumps(out), "\nTOTAL", tot, f"correct {tot['correct']}/{n} = {tot['correct']/max(n,1):.1%}",
          f"({time.time()-t0:.0f}s)")
    reasons = {}
    for r in rows:
        if r["result"] != "correct":
            key = (r["result"], (r["reason"] or "-").split(",")[0] if r["result"] == "none" else "boxes_wrong")
            reasons[key] = reasons.get(key, 0)+1
    for k, v in sorted(reasons.items(), key=lambda kv: -kv[1]):
        print(f"  {v:3d}  {k[0]:6s} {k[1]}")
    res = ROOT/"outputs/karyo_detect_eval"
    res.mkdir(exist_ok=True)
    (res/f"{which}_{tag}.json").write_text(json.dumps(dict(which=which, tag=tag, total=tot, by_set=out, rows=rows),
                                                       indent=1), encoding="utf8")


if __name__ == "__main__":
    main()
