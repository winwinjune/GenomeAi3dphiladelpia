"""Site wrapper for the frozen v6 t(9;22) rule (Claude, 2026-11-28). ACTIVE rule since 2026-11-28 (user: "Switch to v6").

Rule (outputs/ph_model_v6/20261128_135740/frozen_decision.json, unchanged):
    score = logit(CNN v6, mean of 8 views) + logit(size v2),  probabilities clipped to [1e-4, 1-1e-4]
    suspected if score > -2.901
CNN v6 = CNN v3 fine-tuned on the 112 used real cases + synthetic (ph_v6_finalize.py).
Validated route = printed karyogram + confirmed homologue boxes + ph_holdout_masks (fresh round 3: 22/22, 2026-11-28).
Other routes are reported with route_validated=False (user-corrected masks) or held (metaphase photos).
The E/F screening, its thresholds and its overall status are not changed by this block. Same response contract as
scope_ph_v3.assess (only model_id, rule, threshold and validation differ).

    PH_PROFILE is forced to v3 (inference views and size model are the v3-profile ones, as in the fresh runs).
    python scope_ph_v6.py selftest     # reproduces the 22 saved round-3 scores (GPU)
"""
import hashlib
import json
import os
import sys
import threading
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
V6_LOCK = ROOT/"outputs/ph_model_v6/v6_lock.json"
LOCK_FILE = ROOT/"outputs/external_dataset_v8/fresh3_lock.json"
MODEL = ROOT/json.loads(V6_LOCK.read_text(encoding="utf8"))["folder"]
MODEL_ID = "ph_v6_ft_size"
VALIDATION = dict(set="fresh round 3 karyograms, hand-confirmed boxes (2026-11-28)", correct=22, n=22,
                  positives="9/9", normals="13/13", ci95_lower=.846,
                  smallest_margin=dict(positive=4.57, normal=1.65))
# Metaphase route (opened 2026-12-01, EXPLORATORY): pieces made like the TVG bank (ph_metaphase_pieces), same frozen
# threshold. Tested only on TVG test metaphases with synthetic positives (outputs/ph_metaphase_eval/test.json).
VALIDATION_METAPHASE = dict(set="TVG test metaphases: real normal + sham-cut + SYNTHETIC t(9;22) (2026-12-01)",
                            synthetic_positives=True,
                            box_scales=[.95, 1.05, 1.15, 1.25], detector="v5 (full TVG, 768)",
                            auto_boxes=dict(sensitivity="40/44", specificity_normal="37/42", specificity_sham="38/41"),
                            hand_boxes=dict(sensitivity="49/54", specificity_normal="55/57", specificity_sham="53/54"))
_ENGINE = None
_INIT = threading.Lock()


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def logit(p):
    p = float(np.clip(p, 1e-4, 1-1e-4))
    return float(np.log(p/(1-p)))


class Engine:
    def __init__(self):
        if os.environ.get("PH_PROFILE", "v3") != "v3":
            raise RuntimeError("PH_PROFILE must be v3 for the v6 rule")
        os.environ["PH_PROFILE"] = "v3"
        import ph_synth_v1 as S
        if S.PROFILE != "v3":
            raise RuntimeError("ph_synth_v1 was imported with profile "+S.PROFILE)
        import torch
        import ph_eval_v1 as E
        from ph_train_v1 import Net
        lock = json.loads(LOCK_FILE.read_text(encoding="utf8"))
        for k, p in (("v6_model", MODEL/"best.pt"), ("v6_decision", MODEL/"frozen_decision.json"),
                     ("mask_code", ROOT/"work/ph_holdout_masks.py")):
            if _sha(p) != lock[k]:
                raise RuntimeError(f"{k} differs from the fresh round-3 lock")
        self.E = E
        self.threshold = float(json.loads((MODEL/"frozen_decision.json").read_text(encoding="utf8"))["threshold"])
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.net = Net(pretrained=False).to(self.dev)
        self.net.load_state_dict(torch.load(MODEL/"best.pt", map_location="cpu", weights_only=True)["model"])
        self.net.eval()
        import scope_size_cache
        self.size = scope_size_cache.size_model(E)  # same coefficients as E.fit_size_model()

    def score(self, pieces):
        row = dict(id="site", pieces=pieces)
        self.E.score_real(self.net, self.dev, [row])
        ps = float(self.size.predict_proba([self.E.size_features(pieces)])[0, 1])
        return row["prob"], ps, logit(row["prob"])+logit(ps)


def engine():
    global _ENGINE
    with _INIT:
        if _ENGINE is None:
            _ENGINE = Engine()
    return _ENGINE


def _tuple_pieces(pieces):
    return [(np.asarray(p["gray"], np.float32), np.asarray(p["mask"], bool)) for p in pieces]


def assess(photo, boxes, photo_type, masks=None, eng=None):
    """photo: RGB PIL; boxes {"9": [b, b], "22": [b, b]}; photo_type 'karyogram' | 'metaphase';
    masks: None or the site's 4 user-confirmed masks (scope_ef_screening.mask_pieces format)."""
    out = dict(model_id=MODEL_ID, rule="logit(CNN v6) + logit(size v2) > threshold", threshold=None,
               status="held", reason=None, cnn=None, size=None, score=None, margin=None,
               mask_source="auto" if masks is None else "user_reviewed", route_validated=False,
               validation=VALIDATION)
    if photo_type not in ("karyogram", "metaphase"):
        out["reason"] = "unknown_photo_type"
        return out
    eng = eng or engine()
    out["threshold"] = eng.threshold
    out["route"] = photo_type
    if photo_type == "metaphase":
        out["validation"] = VALIDATION_METAPHASE              # exploratory: route_validated stays False
        if masks is None:
            # median score over several box sizes: a tight box clips chr22 ends (chosen on validation, 2026-12-01)
            import ph_metaphase_pieces as MP
            got = []
            for f in VALIDATION_METAPHASE["box_scales"]:
                pcs, _ = MP.pieces(photo, MP.scaled(boxes, f, photo.width, photo.height))
                if pcs is not None:
                    got.append(eng.score(pcs))
            if not got:
                out["reason"] = "mask_unscorable"
                return out
            got.sort(key=lambda r: r[2])
            cnn, size, s = got[(len(got)-1)//2] if len(got) % 2 else got[len(got)//2-1]
            s = float(np.median([r[2] for r in got]))
            out.update(cnn=cnn, size=size, score=s, margin=s-eng.threshold, n_box_scales=len(got),
                       status="suspected" if s > eng.threshold else "not_exceeded")
            return out
        else:
            import scope_ef_screening as scope
            raw, _ = scope.mask_pieces(photo, masks)
            pieces = None if raw is None else _tuple_pieces(raw)
    elif masks is None:
        import ph_holdout_masks as HM
        pieces = HM.pieces(photo, boxes)
        out["route_validated"] = True
    else:
        import scope_ef_screening as scope
        raw, _ = scope.mask_pieces(photo, masks)
        pieces = None if raw is None else _tuple_pieces(raw)
    if pieces is None:
        out["reason"] = "mask_unscorable"
        return out
    cnn, size, s = eng.score(pieces)
    out.update(cnn=cnn, size=size, score=s, margin=s-eng.threshold,
               status="suspected" if s > eng.threshold else "not_exceeded")
    return out


def selftest():
    """Re-scores the 22 round-3 karyograms through assess() and compares with the saved one-time results."""
    from PIL import Image
    base = ROOT/"outputs/external_dataset_v8"
    man = json.loads((base/"fresh3_manifest.json").read_text(encoding="utf8"))
    saved = {c["id"]: c for c in json.loads((base/"fresh3_result_20261128_155916.json").read_text(encoding="utf8"))["cases"]}
    eng = engine()
    worst, ok = 0., True
    for it in man["include"]:
        photo = Image.open(ROOT/"outputs"/it["file"]).convert("RGB")
        o = assess(photo, it["boxes"], "karyogram", eng=eng)
        d = abs(o["score"]-saved[it["id"]]["score_v6"])
        worst = max(worst, d)
        same = (o["status"] == "suspected") == bool(saved[it["id"]]["call_v6"])
        ok &= same
        print(f"{'ok ' if same and d < 1e-3 else 'BAD'} {o['status']:12s} {o['score']:7.3f} d={d:.1e} {it['id'][:50]}")
    print("max score difference", worst)
    return ok and worst < 1e-3


if __name__ == "__main__" and sys.argv[1:] == ["selftest"]:
    sys.exit(0 if selftest() else 1)
