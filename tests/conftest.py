"""
공통 Fixture 및 헬퍼
- 샘플 데이터 경로 (tests/01_MRC-5/)
- CSV Ground Truth 로더
- 더미 모델 (랜덤 가중치 ResNet18) 생성
- 실제 이미지에서 GT 크롭 추출
"""
import os
import csv
import sys
import pytest
import tempfile

import torch
import torch.nn as nn
from torchvision import models
from PIL import Image

# ml 루트 경로를 sys.path 에 추가 (train.py, inference.py import 용)
ML_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ML_ROOT not in sys.path:
    sys.path.insert(0, ML_ROOT)

# ─── 경로 상수 ───────────────────────────────────────────────────────────────
SAMPLE_DIR   = os.path.join(os.path.dirname(__file__), "01_MRC-5")
ORIGIN_IMAGES = sorted([
    os.path.join(SAMPLE_DIR, f)
    for f in os.listdir(SAMPLE_DIR)
    if f.endswith("_origin.jpg")
])
CSV_FILES = sorted([
    os.path.join(SAMPLE_DIR, f)
    for f in os.listdir(SAMPLE_DIR)
    if f.endswith(".csv")
])


# ─── Fixture: 첫 번째 샘플 이미지 경로 ───────────────────────────────────────
@pytest.fixture(scope="session")
def first_image_path():
    return ORIGIN_IMAGES[0]   # m1-1_origin.jpg


# ─── Fixture: CSV Ground Truth 로드 ─────────────────────────────────────────
def load_csv(csv_path: str) -> list[dict]:
    """CSV를 읽어 {n, label, cx, cy, left, top, right, bottom} dict 리스트 반환."""
    rows = []
    with open(csv_path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            rows.append({
                "n":      int(r["n"]),
                "label":  int(r["LiveOrDead"]),   # 1=Live, 0=Dead
                "left":   int(r["left"]),
                "top":    int(r["top"]),
                "right":  int(r["right"]),
                "bottom": int(r["bottom"]),
                "cx":     (int(r["left"]) + int(r["right"])) // 2,
                "cy":     (int(r["top"])  + int(r["bottom"])) // 2,
            })
    return rows


@pytest.fixture(scope="session")
def first_csv_rows():
    """m1-1 GT 데이터 (180개 세포)."""
    return load_csv(CSV_FILES[0])


@pytest.fixture(scope="session")
def all_gt_rows():
    """전체 6개 CSV 합산 GT 데이터."""
    rows = []
    for p in CSV_FILES:
        rows.extend(load_csv(p))
    return rows


# ─── Fixture: 랜덤 가중치 더미 모델 (.pth 파일) ─────────────────────────────
def _make_dummy_model_path(tmp_path: str) -> str:
    """랜덤 초기화 ResNet18(2-class) 가중치를 임시 파일로 저장 후 경로 반환."""
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    path = os.path.join(tmp_path, "dummy_resnet18.pth")
    torch.save(model.state_dict(), path)
    return path


@pytest.fixture(scope="session")
def dummy_model_path(tmp_path_factory):
    tmp = str(tmp_path_factory.mktemp("models"))
    return _make_dummy_model_path(tmp)


@pytest.fixture(scope="session")
def dummy_model():
    """더미 ResNet18 모델 인스턴스 (eval 모드)."""
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.eval()
    return model


# ─── 헬퍼: GT 크롭 추출 ──────────────────────────────────────────────────────
def extract_gt_crops(image_path: str, gt_rows: list[dict],
                     n: int = 10, crop_size: int = 64) -> list[tuple]:
    """
    GT 바운딩박스 중심에서 crop_size×2 영역을 크롭.
    반환: [(PIL.Image, label), ...]  label: 0=Dead, 1=Live
    """
    img = Image.open(image_path).convert("RGB")
    W, H = img.size
    crops = []
    for row in gt_rows[:n]:
        x, y = row["cx"], row["cy"]
        left   = max(0, x - crop_size)
        top    = max(0, y - crop_size)
        right  = min(W, x + crop_size)
        bottom = min(H, y + crop_size)
        crop = img.crop((left, top, right, bottom))
        crops.append((crop, row["label"]))
    return crops
