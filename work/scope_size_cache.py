"""Saved copy of the size model v2 (ph_eval_v1.fit_size_model, seed 5, 6 per case) (Claude, 2026-12-12).

The site used to refit this logistic model at every start from 3,112 TVG piece files. The fit is deterministic, so its
three numbers are saved once and loaded instead; a repository copy then does not need the TVG piece bank.
ph_eval_v1.py itself is unchanged (it is part of the v6 lock).
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "outputs" / "ph_size_model_v2.json"
KEY = dict(source="ph_eval_v1.fit_size_model", seed=5, per_case=6)


def save(model):
    CACHE.write_text(json.dumps(dict(**KEY, coef=model.coef_.tolist(), intercept=model.intercept_.tolist(),
                                     classes=model.classes_.tolist()), indent=1), encoding="utf8")


def load():
    """LogisticRegression with the saved coefficients, or None if no matching cache."""
    if not CACHE.exists():
        return None
    d = json.loads(CACHE.read_text(encoding="utf8"))
    if any(d.get(k) != v for k, v in KEY.items()):
        return None
    from sklearn.linear_model import LogisticRegression
    m = LogisticRegression()
    m.coef_, m.intercept_, m.classes_ = np.array(d["coef"]), np.array(d["intercept"]), np.array(d["classes"])
    m.n_features_in_ = m.coef_.shape[1]
    return m


def size_model(E):
    """Saved model if present, otherwise fit (and save) it the original way."""
    m = load()
    if m is None:
        m = E.fit_size_model()
        try:
            save(m)
        except OSError:
            pass
    return m
