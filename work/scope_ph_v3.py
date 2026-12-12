"""Site wrapper for the frozen round-3 t(9;22) rule (Claude, 2026-11-28). Informational block next to E/F.

Rule (outputs/ph_model_v3/20261127_213000/frozen_decision.json, unchanged):
    score = logit(CNN v3, mean of 8 views) + logit(size v2),  probabilities clipped to [1e-4, 1-1e-4]
    suspected if score > -5.55
Validated route = printed karyogram + confirmed homologue boxes + ph_holdout_masks (fresh 26/26, 2026-11-27).
Other routes are reported with route_validated=False (user-corrected masks) or held (metaphase photos).
The E/F screening, its thresholds and its overall status are not changed by this block.

    PH_PROFILE is forced to v3 here (the size model is fitted from the v3-profile generator, as in the fresh runs).
    python scope_ph_v3.py selftest     # reproduces the 26 saved fresh scores (GPU)
"""
import hashlib
import json
import os
import sys
import threading
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT/"outputs/ph_model_v3/20261127_213000"
LOCK_FILE = ROOT/"outputs/external_dataset_v4/fresh_positive_lock.json"
MODEL_ID = "ph_v3_cnn_size"
VALIDATION = dict(set="fresh karyograms, hand-confirmed boxes (2026-11-27)", correct=26, n=26,
                  positives="12/12", normals="14/14", ci95_lower=.87,
                  smallest_margin=dict(positive=.38, normal=.49))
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
            raise RuntimeError("PH_PROFILE must be v3 for the round-3 rule")
        os.environ["PH_PROFILE"] = "v3"
        import ph_synth_v1 as S
        if S.PROFILE != "v3":
            raise RuntimeError("ph_synth_v1 was imported with profile "+S.PROFILE)
        import torch
        import ph_eval_v1 as E
        from ph_train_v1 import Net
        lock = json.loads(LOCK_FILE.read_text(encoding="utf8"))
        for k, p in (("model", MODEL/"best.pt"), ("decision", MODEL/"frozen_decision.json"),
                     ("mask_code", ROOT/"work/ph_holdout_masks.py")):
            if _sha(p) != lock[k]:
                raise RuntimeError(f"{k} differs from the frozen round-3 lock")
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
    out = dict(model_id=MODEL_ID, rule="logit(CNN v3) + logit(size v2) > threshold", threshold=None,
               status="held", reason=None, cnn=None, size=None, score=None, margin=None,
               mask_source="auto" if masks is None else "user_reviewed", route_validated=False,
               validation=VALIDATION)
    if photo_type != "karyogram":
        out["reason"] = "metaphase_not_validated"
        return out
    eng = eng or engine()
    out["threshold"] = eng.threshold
    if masks is None:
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
    """Re-scores the 26 fresh karyograms through assess() and compares with the saved one-time results."""
    from PIL import Image
    eng = engine()
    worst = 0.
    for base, img, res in (("external_dataset_v3", "external_dataset_v2", "fresh_normal_result_20261127_223849.json"),
                           ("external_dataset_v4", "external_dataset_v4", "fresh_positive_result_20261127_232320.json")):
        man = json.loads((ROOT/"outputs"/base/res.replace("result_20261127_223849", "manifest")
                          .replace("result_20261127_232320", "manifest")).read_text(encoding="utf8"))
        saved = {c["id"]: c for c in json.loads((ROOT/"outputs"/base/res).read_text(encoding="utf8"))["cases"]}
        for it in man["include"]:
            photo = Image.open(ROOT/"outputs"/img/it["file"]).convert("RGB")
            o = assess(photo, it["boxes"], "karyogram", eng=eng)
            d = abs(o["score"]-saved[it["id"]]["score"])
            worst = max(worst, d)
            same = (o["status"] == "suspected") == bool(saved[it["id"]]["call"])
            print(f"{'ok ' if same and d < 1e-3 else 'BAD'} {o['status']:12s} {o['score']:7.3f} d={d:.1e} {it['id'][:50]}")
    print("max score difference", worst)
    return worst < 1e-3


if __name__ == "__main__" and sys.argv[1:] == ["selftest"]:
    sys.exit(0 if selftest() else 1)
