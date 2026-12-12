# TVG 염색체 9번·22번 위치 검출기

전체 중기 세포 사진을 입력받아 9번·22번의 후보 상자와 모델 점수를 출력합니다. TVG의 기존 652장 학습, 57장 검증, 58장 테스트 분할을 사용했습니다. 검증 자료로 모델과 점수 기준을 고르고, 고정한 설정을 테스트 자료에 적용했습니다.

Anaconda의 `chromosome` 환경에서 이 압축을 푼 폴더로 이동해 실행합니다.

```powershell
python .\detect_tvg_9_22.py 'C:\chromosome_ai\tvg_stage2\images\1101135.jpg' --annotated .\detected.png
```

입력 경로를 바꾸면 다른 사진을 처리할 수 있습니다. 명령은 원본 좌표 `[x1, y1, x2, y2]`를 JSON으로 출력하고 파란색 9번 상자와 주황색 22번 상자를 `detected.png`에 저장합니다. PyTorch, torchvision, NumPy, Pillow를 사용하며, 테스트 환경은 PyTorch 2.11.0과 torchvision 0.26.0의 CUDA 빌드입니다.

`--pairs-json .\detected_pairs.json`을 추가하면 9번과 22번이 각각 두 개씩 검출된 경우에 쌍 비교 입력 파일을 저장합니다. 두 개씩 검출됐다는 조건은 출력 개수 검사입니다. 위치와 번호는 원본에 그린 상자로 확인할 수 있습니다.

`detector_evaluation.json`의 AP50은 예측 상자와 정답 상자의 IoU가 0.50 이상이고 번호가 일치하는 경우를 기준으로 계산했습니다. `test_images_all_four_localized`는 네 정답 상자를 모두 찾은 사진의 수이며 추가 검출을 허용합니다. `test_images_exactly_four_correct`는 정답 네 곳을 찾고 추가 오검출이 없었던 사진의 수입니다. 같은 내부 테스트 분할을 두 학습 실행에서 사용했습니다. 환자 ID가 없어 테스트의 환자 단위 독립성은 확인하지 못했습니다.

출력 라벨은 염색체 번호와 위치입니다. t(9;22) 여부와 파생 염색체를 평가하는 모델은 별도 라벨이 필요합니다.

[TVG 이미지와 주석 출처](https://www.cellimagelibrary.org/pages/auto_chromosome_detector)
