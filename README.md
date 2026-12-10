# SCOPE 소스 코드

> 팀 프로젝트 [KYU-SW/SCOPE](https://github.com/KYU-SW/SCOPE)(2026-2학기 융합설계및프로젝트Ⅱ, 웹 애플리케이션 PHILASCOPE)의 코드를 ENG 김승준 개인 저장소에 함께 올린 사본입니다. 설계 문서와 회의록은 팀 저장소에 있습니다.
>
> 맨 위의 노트북(`01_check_tvg_data.ipynb`, `02_philadelphia_analysis.ipynb`, `Untitled.ipynb`)과 `chromosome_disease_reference_v1.py`, `chromosome_stage1_data/`, `tvg_stage2/`는 프로젝트 초기(2026-11) 데이터 확인·분석 코드입니다.

염색체 사진(핵형도·중기세포)에서 AI가 9번·22번 염색체를 찾고, t(9;22) 전좌 의심 여부를 규칙 점수로 보여 주며, 사진 속 염색체를 3D로 비교하는 웹 애플리케이션 SCOPE의 코드입니다.

> 연구·교육용 시제품입니다. 의료기기가 아니며, 결과는 질환이나 전좌의 확정 진단이 아닙니다. 점수는 확률이 아닙니다.

## 실행

1. Windows PC와 NVIDIA 그래픽카드(CUDA)가 필요합니다. 판정 모델은 그래픽카드에서 실행됩니다.
2. Python 환경에 PyTorch, torchvision, NumPy, SciPy, Pillow, scikit-learn을 설치합니다.
3. 모델 가중치를 팀에서 따로 받아 프로젝트의 `outputs/` 아래 원래 경로에 둡니다. 가중치는 이 저장소에 없습니다(아래 참고).
4. 프로젝트 루트에서 `python work/serve_philadelphia_screening.py`를 실행하고, 브라우저로 http://127.0.0.1:8765 에 접속합니다.

코드 일부는 개발 PC의 폴더 구조(`rmw/work`, `rmw/outputs`)를 기준으로 경로를 씁니다.

## 주요 파일

| 구분 | 파일 | 역할 |
| --- | --- | --- |
| 서버 | `serve_philadelphia_screening.py` | 로컬 서버(127.0.0.1:8765), 화면 조립, 요청 분기 |
| 서버 | `scope_site_api.py` | 요청 출처·크기 검사, 상자 검사, 분석 실행 |
| 판정 | `scope_ph_v6.py` | t(9;22) 판정 규칙 v6(모양 CNN 점수 + 22번 크기 비율 점수, 기준 -2.90) |
| 분석 | `scope_ef_screening.py` | 사진 종류별 9번·22번 위치 찾기, 쌍 상자 나누기, 윤곽 분리 |
| 분석 | `karyogram_detect_v1.py`, `karyo_label_ocr.py` | 핵형도 배열 읽기, 인쇄 번호 인식 |
| 분석 | `detect_tvg_9_22.py` | 중기세포 사진의 9번·22번 위치 찾기 |
| 3D | `build_chromosome_meshes.py`, `scope_karyogram_3d.html` | 사진 윤곽·밝기로 3D 표면 만들기와 표시 |
| 화면 | `scope_upload_panel.html`, `screening_page.template.html`, `scope_theme_future.css`, `screening_3d_focus.css` | 사진 분석 화면 |
| 화면 | `mask_annotation.html`, `mask_annotation_store.py` | 연구용 윤곽 정답 만들기 |
| 시험 | `test_scope_site_api.py`, `test_scope_ef_screening.py` | 서버·분석 단위 시험 |

그 밖의 파일은 학습(`train_*`, `ph_train_v1.py`, `ph_v*_dev.py`), 평가(`evaluate_*`, `ph_*eval*`), 가상 전좌 데이터 생성(`ph_synth_v1.py`, `synthetic_*`, `tvg_synth_metaphase.py`), 공개 자료 수집·검토(`collect_*`, `review_*`, `preview_*`) 스크립트입니다. `sites/chromosome-compare/`는 초기 3D 비교 미리보기 코드입니다.

`figures/`는 발표·판넬용 그림과 판넬 편집 스크립트입니다(결과 그래프, 아키텍처 그림, 화면 캡처, 판넬 이미지 교체). 입력 사진과 결과 이미지는 포함하지 않습니다.

`locks/`는 판정 모델 v6를 잠근 기록입니다.
- `v6_frozen_decision.json`: 판정 규칙과 기준값 -2.901, 기준을 정한 방식과 한계
- `v6_lock.json`: 모델·기준·코드 파일의 SHA-256 지문(2026-11-28 13:57)
- `fresh3_lock.json`: 처음 보는 사진 시험(3차) 전에 잠근 시험 목록·모델·코드 지문

## 저장소에 넣지 않은 것

- 모델 가중치(`*.pt`)
- 사진, 데이터셋, 논문 그림, 주석 데이터, 사진에서 만든 3D 데이터(공개 자료라도 재배포하지 않는다는 팀 원칙)
- 실행 결과, 캐시

학습에 쓴 공개 데이터: TVG 중기세포 데이터셋(CC BY-SA 4.0)과, 이 데이터의 정상 사진을 잘라 붙여 만든 가상 t(9;22) 사진.
