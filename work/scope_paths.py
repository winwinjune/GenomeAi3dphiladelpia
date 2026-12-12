"""Where SCOPE finds files that live outside this repository (Claude, 2026-12-12).

On the development PC the TVG base classifier lives in C:\\chromosome_ai (read-only). A copy of the repository can put
it under <repo>/external/chromosome_ai instead, or point SCOPE_CHROMOSOME_AI at another folder. When the file is not
installed at all, the E/F auxiliary scores are shown as "not installed"; the t(9;22) v6 verdict does not use it.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENCODER_REL = Path("tvg_stage2/models/number_652_dual_finetune_v1/best.pth")


def chromosome_ai():
    env = os.environ.get("SCOPE_CHROMOSOME_AI")
    if env:
        return Path(env)
    dev = Path(r"C:\chromosome_ai")
    if (dev / ENCODER_REL).exists():
        return dev
    return ROOT / "external" / "chromosome_ai"


def encoder_path():
    return chromosome_ai() / ENCODER_REL
