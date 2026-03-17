"""
train.py 테스트

전체 학습 실행 없이 각 구성 요소를 독립적으로 검증합니다:
  - 모델 아키텍처 (ResNet18 2-class head)
  - 데이터 증강 transform (shape / dtype / 정규화)
  - WeightedRandomSampler (클래스 가중치 계산)
  - 미니 학습 루프 (GT 크롭 기반 합성 데이터셋)
  - 손실 계산 및 역전파
"""
import os
import sys
import tempfile
import pytest
import shutil

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler, Dataset
from torchvision import models, transforms
from PIL import Image
import numpy as np
from sklearn.model_selection import train_test_split

from conftest import (
    ORIGIN_IMAGES, CSV_FILES, first_csv_rows,
    load_csv, extract_gt_crops
)


# ─── train.py 와 동일한 transform 정의 ───────────────────────────────────────
TRAIN_TRANSFORM = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(90),
    transforms.RandomAffine(degrees=0, translate=(0.05, 0.05)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])
VAL_TRANSFORM = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])


# ─── 미니 Dataset: GT 크롭 기반 ───────────────────────────────────────────────
class GTCropDataset(Dataset):
    """
    CSV Ground Truth 바운딩박스에서 추출한 128×128 크롭 데이터셋.
    학습/테스트 환경에서 전체 Dataset_Final_Classified 없이 사용.
    """
    def __init__(self, crops: list[tuple], transform=None):
        """
        crops: [(PIL.Image, label), ...] — extract_gt_crops() 결과
        """
        self.crops     = [c for c, _ in crops]
        self.targets   = [l for _, l in crops]
        self.transform = transform

    def __len__(self):
        return len(self.crops)

    def __getitem__(self, idx):
        img = self.crops[idx]
        label = self.targets[idx]
        if self.transform:
            img = self.transform(img)
        return img, label


@pytest.fixture(scope="module")
def mini_crops(first_csv_rows):
    """m1-1 이미지에서 GT 기반 크롭 40개 (Dead 균형 포함)."""
    live_rows = [r for r in first_csv_rows if r["label"] == 1][:20]
    dead_rows = [r for r in first_csv_rows if r["label"] == 0][:20]
    rows = live_rows + dead_rows
    return extract_gt_crops(ORIGIN_IMAGES[0], rows, n=40)


@pytest.fixture(scope="module")
def mini_dataset(mini_crops):
    return GTCropDataset(mini_crops, transform=VAL_TRANSFORM)


@pytest.fixture(scope="module")
def mini_model():
    m = models.resnet18(weights=None)
    m.fc = nn.Linear(m.fc.in_features, 2)
    return m


# ─────────────────────────────────────────────────────────────────────────────
# 1. 모델 아키텍처
# ─────────────────────────────────────────────────────────────────────────────

class TestModelArchitecture:

    def test_fc_2_output_classes(self, mini_model):
        """FC 출력이 2 (Dead / Live) 여야 한다."""
        assert mini_model.fc.out_features == 2

    def test_fc_512_input_features(self, mini_model):
        """ResNet18 FC 입력 차원은 512 이다."""
        assert mini_model.fc.in_features == 512

    def test_output_shape_batch_8(self, mini_model):
        """배치 8 → 출력 (8, 2)."""
        mini_model.eval()
        with torch.no_grad():
            out = mini_model(torch.randn(8, 3, 128, 128))
        assert out.shape == (8, 2)

    def test_pretrained_fc_replaced(self):
        """pretrained ResNet18 의 FC를 교체하면 out_features=2 여야 한다."""
        base = models.resnet18(weights="IMAGENET1K_V1")
        assert base.fc.out_features == 1000          # 원본
        base.fc = nn.Linear(base.fc.in_features, 2)
        assert base.fc.out_features == 2              # 교체 후

    def test_parameters_require_grad(self, mini_model):
        """모든 파라미터가 grad 계산을 필요로 해야 한다."""
        mini_model.train()
        for name, p in mini_model.named_parameters():
            assert p.requires_grad, f"{name}: requires_grad=False"


# ─────────────────────────────────────────────────────────────────────────────
# 2. 데이터 증강 Transform
# ─────────────────────────────────────────────────────────────────────────────

class TestDataTransforms:

    def test_train_transform_output_shape(self, mini_crops):
        """train transform 결과가 (3, 128, 128) 이어야 한다."""
        img, _ = mini_crops[0]
        tensor = TRAIN_TRANSFORM(img)
        assert tensor.shape == (3, 128, 128)

    def test_val_transform_output_shape(self, mini_crops):
        """val transform 결과가 (3, 128, 128) 이어야 한다."""
        img, _ = mini_crops[0]
        tensor = VAL_TRANSFORM(img)
        assert tensor.shape == (3, 128, 128)

    def test_train_transform_dtype(self, mini_crops):
        """train transform 결과가 float32 여야 한다."""
        img, _ = mini_crops[0]
        tensor = TRAIN_TRANSFORM(img)
        assert tensor.dtype == torch.float32

    def test_normalization_shifts_range(self, mini_crops):
        """정규화 후 픽셀값이 [0, 1] 범위를 벗어나야 한다 (음수 포함)."""
        img, _ = mini_crops[0]
        tensor = VAL_TRANSFORM(img)
        has_negative = tensor.min().item() < 0
        has_above_one = tensor.max().item() > 1
        assert has_negative or has_above_one, "정규화 미적용으로 보임"

    def test_train_val_transforms_differ(self, mini_crops):
        """동일 입력에 train/val transform 결과가 달라야 한다 (랜덤 증강)."""
        img, _ = mini_crops[0]
        # train에는 random flip/rotation이 있어 충분히 돌리면 달라짐
        diffs = 0
        for _ in range(10):
            t1 = TRAIN_TRANSFORM(img)
            t2 = VAL_TRANSFORM(img)
            if not torch.allclose(t1, t2, atol=1e-3):
                diffs += 1
        assert diffs > 0, "train/val transform 이 동일한 결과를 반환함"

    def test_resize_to_128(self):
        """임의 크기 이미지를 128×128 로 resize 해야 한다."""
        img = Image.new("RGB", (64, 48), color=(128, 64, 32))
        tensor = VAL_TRANSFORM(img)
        assert tensor.shape[-2:] == (128, 128)


# ─────────────────────────────────────────────────────────────────────────────
# 3. WeightedRandomSampler (클래스 불균형 보정)
# ─────────────────────────────────────────────────────────────────────────────

class TestWeightedSampler:

    def _make_sampler(self, targets):
        targets = np.array(targets)
        classes = np.unique(targets)
        class_count = np.array([len(np.where(targets == t)[0]) for t in classes])
        weight = 1.0 / class_count
        sample_weights = torch.tensor([weight[t] for t in targets], dtype=torch.double)
        return WeightedRandomSampler(sample_weights, len(sample_weights))

    def test_sampler_length_matches_dataset(self, mini_crops):
        """샘플러 길이가 데이터셋 크기와 같아야 한다."""
        targets = [l for _, l in mini_crops]
        sampler = self._make_sampler(targets)
        assert len(sampler) == len(targets)

    def test_dead_weight_higher_than_live(self):
        """Dead 샘플이 적을 때 Dead 가중치가 Live 보다 커야 한다."""
        # Dead: 10, Live: 30 (3:1 불균형)
        targets = [0] * 10 + [1] * 30
        targets = np.array(targets)
        class_count = np.array([10, 30])
        weight = 1.0 / class_count
        assert weight[0] > weight[1], "Dead 가중치가 Live 보다 작음"

    def test_balanced_sampling_approximation(self, mini_crops):
        """
        Weighted Sampling 으로 충분히 많이 샘플링하면
        Dead / Live 비율이 40~60% 에 수렴해야 한다.
        (mini_crops: Dead 20 / Live 20 → 이미 균형)
        """
        targets = [l for _, l in mini_crops]
        sampler = self._make_sampler(targets)
        dataset = GTCropDataset(mini_crops, transform=VAL_TRANSFORM)
        loader = DataLoader(dataset, batch_size=10, sampler=sampler)

        dead_count, live_count = 0, 0
        for _, labels in loader:
            dead_count += (labels == 0).sum().item()
            live_count += (labels == 1).sum().item()

        total = dead_count + live_count
        dead_ratio = dead_count / total
        assert 0.35 <= dead_ratio <= 0.65, \
            f"Dead 비율 {dead_ratio:.2f} 이 0.35~0.65 범위 밖"

    def test_sampler_with_imbalanced_data(self):
        """불균형 데이터(Dead:Live = 1:3) 에서 샘플러가 정상 생성되어야 한다."""
        targets = [0] * 25 + [1] * 75     # 100개
        sampler = self._make_sampler(targets)
        assert len(sampler) == 100


# ─────────────────────────────────────────────────────────────────────────────
# 4. 손실 함수 및 역전파
# ─────────────────────────────────────────────────────────────────────────────

class TestLossAndBackprop:

    def test_cross_entropy_loss_positive(self, mini_model, mini_dataset):
        """CrossEntropyLoss 값이 0 이상이어야 한다."""
        mini_model.train()
        criterion = nn.CrossEntropyLoss()
        loader = DataLoader(mini_dataset, batch_size=8, shuffle=True)
        inputs, labels = next(iter(loader))
        outputs = mini_model(inputs)
        loss = criterion(outputs, labels)
        assert loss.item() >= 0

    def test_loss_is_scalar(self, mini_model, mini_dataset):
        """Loss 는 스칼라 텐서여야 한다."""
        mini_model.train()
        criterion = nn.CrossEntropyLoss()
        loader = DataLoader(mini_dataset, batch_size=8, shuffle=True)
        inputs, labels = next(iter(loader))
        outputs = mini_model(inputs)
        loss = criterion(outputs, labels)
        assert loss.shape == torch.Size([])

    def test_backward_pass_no_error(self, mini_dataset):
        """backward() 가 오류 없이 실행되어야 한다."""
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, 2)
        model.train()
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=0.0001)

        loader = DataLoader(mini_dataset, batch_size=8, shuffle=True)
        inputs, labels = next(iter(loader))

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()   # 오류가 발생하면 테스트 실패
        optimizer.step()

    def test_gradients_computed_after_backward(self, mini_dataset):
        """backward() 후 FC 레이어에 gradient 가 채워져야 한다."""
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, 2)
        model.train()
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=0.0001)

        loader = DataLoader(mini_dataset, batch_size=8, shuffle=True)
        inputs, labels = next(iter(loader))

        optimizer.zero_grad()
        loss = criterion(model(inputs), labels)
        loss.backward()

        assert model.fc.weight.grad is not None, "FC weight gradient 없음"
        assert model.fc.bias.grad is not None,   "FC bias gradient 없음"


# ─────────────────────────────────────────────────────────────────────────────
# 5. 미니 학습 루프 (GT 크롭 기반)
# ─────────────────────────────────────────────────────────────────────────────

class TestMiniTrainLoop:

    def test_loss_decreases_over_steps(self, mini_dataset):
        """
        동일 배치에 대해 여러 step 반복 시 loss 가 감소해야 한다.
        과적합 여부 확인용 (동일 배치 반복).
        """
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, 2)
        model.train()
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=0.001)

        loader = DataLoader(mini_dataset, batch_size=16, shuffle=False)
        inputs, labels = next(iter(loader))

        losses = []
        for _ in range(5):
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        assert losses[-1] < losses[0], \
            f"Loss 가 감소하지 않음: {losses[0]:.4f} → {losses[-1]:.4f}"

    def test_stratified_split(self, mini_crops):
        """Stratified split 후 train/val 모두 두 클래스가 포함되어야 한다."""
        targets = [l for _, l in mini_crops]
        indices = np.arange(len(targets))
        train_idx, val_idx = train_test_split(
            indices, test_size=0.2, random_state=42, stratify=targets
        )
        train_labels = [targets[i] for i in train_idx]
        val_labels   = [targets[i] for i in val_idx]

        assert 0 in train_labels and 1 in train_labels, "train 에 두 클래스가 없음"
        assert 0 in val_labels   and 1 in val_labels,   "val 에 두 클래스가 없음"

    def test_train_val_split_ratio(self, mini_crops):
        """test_size=0.2 시 val 비율이 18~22% 여야 한다."""
        targets = [l for _, l in mini_crops]
        indices = np.arange(len(targets))
        train_idx, val_idx = train_test_split(
            indices, test_size=0.2, random_state=42, stratify=targets
        )
        ratio = len(val_idx) / len(targets)
        assert 0.18 <= ratio <= 0.22, f"val 비율 {ratio:.2f} 이 0.18~0.22 밖"

    def test_model_save_load_consistency(self, tmp_path, mini_dataset):
        """학습 후 저장 → 재로드 → 동일 입력에 동일 출력이어야 한다."""
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, 2)
        model.train()
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=0.001)

        loader = DataLoader(mini_dataset, batch_size=8, shuffle=False)
        inputs, labels = next(iter(loader))

        # 1 step 학습
        optimizer.zero_grad()
        loss = criterion(model(inputs), labels)
        loss.backward()
        optimizer.step()

        # 저장
        save_path = str(tmp_path / "test_model.pth")
        torch.save(model.state_dict(), save_path)

        # 재로드
        model2 = models.resnet18(weights=None)
        model2.fc = nn.Linear(model2.fc.in_features, 2)
        model2.load_state_dict(torch.load(save_path, map_location="cpu"))

        model.eval()
        model2.eval()
        with torch.no_grad():
            out1 = model(inputs)
            out2 = model2(inputs)

        assert torch.allclose(out1, out2, atol=1e-5), "저장/로드 후 출력 불일치"
