# 세포 활성도 분석 AI (Cell Viability Analysis)

렌즈프리(Lensless) 현미경 이미지에서 세포의 생존(Live)/사멸(Dead) 여부를 분류하고, 세포 활성도(Viability)를 자동 측정하는 딥러닝 시스템입니다.

---

## 전체 구조

```
ml/
├── train.py              # 모델 학습
├── inference.py          # 이미지 추론 및 리포트 생성
├── data/
│   └── Dataset_Final_Classified/   # 학습 데이터 (ImageFolder 구조)
│       ├── Dead/                   # 사멸 세포 이미지
│       └── Live/                   # 생존 세포 이미지
├── inference_sources/    # 분석할 원본 이미지 (자동 생성)
├── inference_results/    # 결과 이미지 저장 (자동 생성)
└── cell_dh_resnet18_final.pth      # 학습 완료된 모델 가중치
```

---

## 시스템 요구사항

| 항목 | 권장 사양 |
|------|-----------|
| GPU | NVIDIA RTX A6000 (48GB VRAM) — BATCH_SIZE=512 기준 |
| CPU | 40 Core 이상 (NUM_WORKERS=16 활용) |
| CUDA | PyTorch와 호환되는 버전 |

**Python 패키지**:
```bash
pip install torch torchvision
pip install opencv-python pillow
pip install scikit-learn numpy matplotlib tqdm
```

---

## 데이터셋 구조

`torchvision.datasets.ImageFolder` 형식을 따릅니다.

```
data/Dataset_Final_Classified/
├── Dead/   # 약 28,857장 (클래스 불균형 존재)
└── Live/   # 약 80,529장
```

- 클래스 비율: Dead : Live ≈ 1 : 2.8
- 불균형은 `WeightedRandomSampler`로 자동 보정됩니다.

---

## 1. 학습 — `train.py`

### 실행

```bash
python train.py
```

### 주요 설정 (파일 상단 상수)

| 상수 | 기본값 | 설명 |
|------|--------|------|
| `DATA_ROOT` | `./data/Dataset_Final_Classified` | 학습 데이터 경로 |
| `BATCH_SIZE` | `512` | VRAM 48GB 기준 (메모리 부족 시 256으로 낮춤) |
| `NUM_WORKERS` | `16` | CPU 병렬 데이터 로딩 |
| `EPOCHS` | `30` | 총 학습 에포크 수 |
| `LEARNING_RATE` | `0.0001` | Fine-tuning 최적화 학습률 |

### 학습 파이프라인

```
ImageFolder 로드
    ↓
Stratified Split (Train 80% / Val 20%, random_state=42)
    ↓
WeightedRandomSampler (Dead/Live 클래스 불균형 보정)
    ↓
Data Augmentation (train 전용)
  - Resize(128×128)
  - RandomHorizontalFlip / RandomVerticalFlip
  - RandomRotation(90)  ← 회절 패턴 물리 특성 보존
  - RandomAffine(translate=0.05)  ← 중심 이동 내성
    ↓
ResNet18 (ImageNet pretrained) + FC → 2 classes
    ↓
CrossEntropyLoss + Adam optimizer
    ↓
cell_dh_resnet18_final.pth 저장
```

### 출력 예시

```
📍 실행 장치: cuda:0 (RTX A6000 확인됨)
🚀 학습 시작: 총 87,509개 샘플 학습 중...
Epoch [1/30] Loss: 0.3821: 100%|████████| 171/171 [00:12<00:00]
📊 Epoch 1 완료 | 평균 Loss: 0.4102 | 검증 정확도: 0.8754
...
✅ 모델 저장 완료: /home/user/ml/cell_dh_resnet18_final.pth
```

---

## 2. 추론 — `inference.py`

### 실행

```bash
# 1) inference_sources/ 폴더에 이미지(.jpg/.png/.tif) 복사
cp your_images/*.tif inference_sources/

# 2) 추론 실행
python inference.py
```

### 추론 파이프라인

```
inference_sources/*.jpg|png|tif
    ↓
OpenCV Thresholding (THRESH_BINARY_INV, thresh=100)
    ↓
Contour Detection → 세포 중심 좌표 추출
  (면적 필터: 5 < area < 500 px²)
    ↓
각 중심점 기준 128×128 크롭
    ↓
ResNet18 분류 (Dead / Live + Softmax 확률)
    ↓
결과 이미지 생성
  - Live 세포: 녹색 사각형 (■)
  - Dead 세포: 빨간색 사각형 (■)
    ↓
inference_results/result_*.jpg 저장 + 터미널 리포트
```

### 리포트 출력 예시

```
🔎 sample.tif에서 342개의 세포 후보 탐지됨.

========================================
📊 [세포 분석 리포트: sample.tif]
- 탐지된 총 세포 수: 342 ea
- Live Cell 수: 287 ea
- Dead Cell 수: 55 ea
- 세포 활성도(Viability): 83.92%
----------------------------------------
💡 공식: Viability = Live / (Live + Dead) * 100
========================================
```

### 세포 활성도 공식

$$\text{Viability} = \frac{\text{Live Cell Count}}{\text{Live Cell Count} + \text{Dead Cell Count}} \times 100$$

---

## 모델 상세

| 항목 | 내용 |
|------|------|
| 아키텍처 | ResNet18 (ImageNet pretrained → Fine-tuning) |
| 입력 크기 | 128 × 128 px (RGB) |
| 출력 클래스 | 2 — `Dead` (index 0), `Live` (index 1) |
| 손실 함수 | CrossEntropyLoss |
| 옵티마이저 | Adam (lr=0.0001) |
| 정규화 | mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225] |
| 저장 파일 | `cell_dh_resnet18_final.pth` |

---

## 데이터 증강 설계 의도

렌즈프리 홀로그래피 이미지의 물리적 특성을 고려한 증강 전략입니다.

| 증강 기법 | 이유 |
|-----------|------|
| `RandomRotation(90)` | 회절 패턴은 90도 회전에도 물리적 특성이 보존됨 |
| `RandomAffine(translate=0.05)` | 타겟 세포가 중심에서 벗어나도 분류 가능하도록 내성 부여 |
| `RandomHorizontalFlip/VerticalFlip` | 세포는 방향성이 없으므로 유효한 증강 |

---

## 참고 사항

- 추론 시 `cell_dh_resnet18_final.pth` 파일이 없으면 오류가 발생합니다. 학습을 먼저 완료하세요.
- VRAM이 부족한 경우 `train.py`의 `BATCH_SIZE`를 `256` 또는 `128`로 낮추세요.
- OpenCV Blob Detection 파라미터(면적 임계값 5~500)는 사용 현미경의 해상도에 따라 조정이 필요할 수 있습니다.
