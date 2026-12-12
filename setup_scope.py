"""SCOPE 설치 점검 · 경로 맞추기. 저장소를 받은 뒤 한 번 실행한다(옮긴 뒤에는 다시 실행).

    python setup_scope.py

1. outputs/ 안의 기록 파일(JSON)에 적힌 개발 PC 경로를 이 폴더 경로로 바꾼다(글자만 바꾸고 형식은 그대로).
2. 사이트에 필요한 모델 파일이 모두 있는지 확인한다.
3. 그래픽카드(CUDA)와 E/F 보조 지표용 기반 모델 설치 여부를 알려 준다.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MARK = ROOT / "outputs" / ".scope_root.json"
DEV_ROOT = r"C:\Users\sdfg0\Documents\Codex\2026-11-04\rmw"

REQUIRED = [
    "outputs/ph_model_v6/20261128_135740/best.pt",
    "outputs/ph_model_v6/20261128_135740/frozen_decision.json",
    "outputs/ph_model_v6/v6_lock.json",
    "outputs/ph_model_v3/20261127_213000/best.pt",
    "outputs/ph_size_model_v2.json",
    "outputs/box_mask_v1/20261121_202118_857812/best.pt",
    "outputs/karyo_label_ocr/model.pt",
    "outputs/paper_evidence_v23/fixed_model_plan.json",
    "work/tvg-detector-package/tvg_9_22_detector.pt",
    "work/serve_philadelphia_screening.py",
]


def esc(path):
    return json.dumps(str(path))[1:-1]  # the path as it appears inside JSON text


def rewrite_paths():
    old = json.loads(MARK.read_text(encoding="utf8"))["root"] if MARK.exists() else DEV_ROOT
    new = str(ROOT)
    if old == new:
        print("경로: 이미 이 폴더 기준입니다.")
        return
    changed = 0
    for p in (ROOT / "outputs").rglob("*.json"):
        t = p.read_text(encoding="utf8")
        if esc(old) in t:
            p.write_text(t.replace(esc(old), esc(new)), encoding="utf8")
            changed += 1
    MARK.write_text(json.dumps({"root": new}, ensure_ascii=False), encoding="utf8")
    print(f"경로: 기록 파일 {changed}개를 이 폴더({new}) 기준으로 바꿨습니다.")


def check():
    missing = [r for r in REQUIRED if not (ROOT / r).exists()]
    if missing:
        print("필요한 파일이 없습니다:\n  " + "\n  ".join(missing))
        return False
    print(f"모델 파일: 필요한 {len(REQUIRED)}개 모두 있음")
    try:
        import torch
        print("그래픽카드:", "CUDA 사용" if torch.cuda.is_available() else "없음 → CPU로 실행(느림)")
    except ImportError:
        print("PyTorch가 설치되지 않았습니다. README의 설치 순서를 따르세요.")
        return False
    sys.path.insert(0, str(ROOT / "work"))
    from scope_paths import encoder_path
    if encoder_path().exists():
        print("E/F 보조 지표: 기반 모델 있음")
    else:
        print("E/F 보조 지표: 기반 모델 없음 → '설치 안 됨'으로 표시 (t(9;22) v6 판정과 3D는 정상 동작)")
    return True


if __name__ == "__main__":
    rewrite_paths()
    ok = check()
    print("준비 완료. 실행: python work/serve_philadelphia_screening.py → http://127.0.0.1:8765" if ok else "준비 안 됨")
    sys.exit(0 if ok else 1)
