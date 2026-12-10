# 필라델피아 전좌 후보 선별 실험

같은 배율의 이미지에서 9번 두 개와 22번 두 개의 경계 상자를 입력하면, 중심축 길이와 밴드 밝기 배열의 차이를 TVG 정상 자료와 비교합니다. 두 번호의 차이가 함께 기준을 넘고 후보 순서가 마스크 설정에 따라 바뀌지 않으면 후보 상자를 출력합니다.

Anaconda의 `chromosome` 환경에서 압축을 푼 폴더로 이동한 뒤 실행합니다.

```powershell
python .\philadelphia_candidate_gate.py "C:\chromosome_ai\philadelphia_data\reference_images\T922_CML.jpg" .\t922_boxes.json .\philadelphia_candidate_calibration.json --annotated .\candidate_preview.png
```

필요한 패키지는 NumPy, Pillow, SciPy입니다. 상자 좌표는 `[왼쪽 x, 위쪽 y, 오른쪽 x, 아래쪽 y]` 순서입니다. 명령은 원본과 별도로 후보 표시 이미지를 저장합니다.

`no_candidate`는 저장한 형태 비교 기준을 넘지 않았다는 뜻입니다. TVG 정상 테스트 37장 중 1장에 후보가 표시됐고, 알려진 전좌 사진 5장에서는 후보가 표시되지 않았습니다. 이 버전의 결과는 탐색 실험으로 기록합니다.
