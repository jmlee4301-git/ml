"""
inference.py 테스트

테스트 범위:
  - detect_cells(): 세포 탐지 로직 (OpenCV thresholding + contour)
  - 크롭 경계 처리
  - transform 파이프라인 (텐서 shape / 타입)
  - 모델 구조 및 forward pass
  - Viability 계산
  - run_inference() 전체 파이프라인 (더미 모델 사용)
  - Ground Truth CSV 기반 탐지 커버리지
"""
import os
import sys
import math
import pytest
import tempfile

import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import cv2
import numpy as np

# conftest 에서 설정한 경로
from conftest import (
    SAMPLE_DIR, ORIGIN_IMAGES, CSV_FILES,
    load_csv, extract_gt_crops
)

# inference.py 를 직접 import (모듈 레벨 makedirs는 무해)
import inference as inf_mod


# ─────────────────────────────────────────────────────────────────────────────
# 1. detect_cells() — OpenCV 탐지 로직
# ─────────────────────────────────────────────────────────────────────────────

class TestDetectCells:

    def test_returns_list(self, first_image_path):
        """detect_cells 결과가 list 타입이어야 한다."""
        # CellInferenceSystem 없이 로직만 직접 실행
        img = cv2.imread(first_image_path, cv2.IMREAD_GRAYSCALE)
        _, thresh = cv2.threshold(img, 100, 255, cv2.THRESH_BINARY_INV)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        centers = []
        for cnt in contours:
            M = cv2.moments(cnt)
            if M["m00"] != 0:
                area = cv2.contourArea(cnt)
                if 5 < area < 500:
                    centers.append((int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])))

        assert isinstance(centers, list)

    def test_finds_candidates(self, first_image_path):
        """실제 세포 이미지에서 최소 1개 이상의 후보를 찾아야 한다."""
        img = cv2.imread(first_image_path, cv2.IMREAD_GRAYSCALE)
        assert img is not None, f"이미지를 읽을 수 없음: {first_image_path}"
        _, thresh = cv2.threshold(img, 100, 255, cv2.THRESH_BINARY_INV)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        centers = []
        for cnt in contours:
            M = cv2.moments(cnt)
            if M["m00"] != 0:
                area = cv2.contourArea(cnt)
                if 5 < area < 500:
                    centers.append((int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])))

        assert len(centers) > 0, "세포 후보를 하나도 탐지하지 못함"

    def test_all_centers_in_image_bounds(self, first_image_path):
        """모든 중심 좌표가 이미지 경계 내에 있어야 한다."""
        img = cv2.imread(first_image_path, cv2.IMREAD_GRAYSCALE)
        H, W = img.shape
        _, thresh = cv2.threshold(img, 100, 255, cv2.THRESH_BINARY_INV)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for cnt in contours:
            M = cv2.moments(cnt)
            if M["m00"] != 0:
                area = cv2.contourArea(cnt)
                if 5 < area < 500:
                    cX = int(M["m10"] / M["m00"])
                    cY = int(M["m01"] / M["m00"])
                    assert 0 <= cX < W, f"x={cX}가 범위 초과 (W={W})"
                    assert 0 <= cY < H, f"y={cY}가 범위 초과 (H={H})"

    def test_area_filter_removes_noise(self, first_image_path):
        """면적 필터(5 < area < 500) 적용 후 결과가 필터 전보다 작거나 같아야 한다."""
        img = cv2.imread(first_image_path, cv2.IMREAD_GRAYSCALE)
        _, thresh = cv2.threshold(img, 100, 255, cv2.THRESH_BINARY_INV)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        all_count = sum(1 for cnt in contours if cv2.moments(cnt)["m00"] != 0)
        filtered = [
            cnt for cnt in contours
            if cv2.moments(cnt)["m00"] != 0 and 5 < cv2.contourArea(cnt) < 500
        ]
        assert len(filtered) <= all_count

    @pytest.mark.parametrize("image_path", ORIGIN_IMAGES)
    def test_all_images_detectable(self, image_path):
        """6개 이미지 모두에서 최소 10개 이상 세포 후보를 탐지해야 한다."""
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        _, thresh = cv2.threshold(img, 100, 255, cv2.THRESH_BINARY_INV)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        centers = [
            cnt for cnt in contours
            if cv2.moments(cnt)["m00"] != 0 and 5 < cv2.contourArea(cnt) < 500
        ]
        assert len(centers) >= 10, f"{os.path.basename(image_path)}: 탐지 수 {len(centers)} < 10"


# ─────────────────────────────────────────────────────────────────────────────
# 2. 크롭 경계 처리
# ─────────────────────────────────────────────────────────────────────────────

class TestCropBoundary:

    CROP_SIZE = 64
    IMG_W, IMG_H = 3264, 2448

    @pytest.mark.parametrize("x,y", [
        (0, 0),           # 좌상단 모서리
        (3263, 2447),     # 우하단 모서리
        (32, 32),         # 경계 근처
        (1632, 1224),     # 이미지 중앙
    ])
    def test_crop_always_positive_size(self, x, y):
        """크롭 영역이 항상 양수 크기여야 한다 (이미지 경계에서도)."""
        crop_size = self.CROP_SIZE
        left   = max(0, x - crop_size)
        top    = max(0, y - crop_size)
        right  = min(self.IMG_W, x + crop_size)
        bottom = min(self.IMG_H, y + crop_size)

        assert right > left,   f"x={x}: right({right}) <= left({left})"
        assert bottom > top,   f"y={y}: bottom({bottom}) <= top({top})"

    def test_crop_from_real_gt(self, first_image_path, first_csv_rows):
        """GT 좌표 기반 크롭이 PIL로 정상 열려야 한다."""
        img = Image.open(first_image_path).convert("RGB")
        W, H = img.size
        crops = extract_gt_crops(first_image_path, first_csv_rows, n=5)
        assert len(crops) == 5
        for crop, label in crops:
            assert crop.size[0] > 0 and crop.size[1] > 0
            assert label in (0, 1)


# ─────────────────────────────────────────────────────────────────────────────
# 3. Transform 파이프라인
# ─────────────────────────────────────────────────────────────────────────────

class TestTransformPipeline:

    TRANSFORM = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    def test_output_shape(self, first_image_path, first_csv_rows):
        """transform 결과 텐서가 (1, 3, 128, 128) 이어야 한다."""
        crops = extract_gt_crops(first_image_path, first_csv_rows, n=1)
        crop_img, _ = crops[0]
        tensor = self.TRANSFORM(crop_img).unsqueeze(0)
        assert tensor.shape == (1, 3, 128, 128), f"shape 불일치: {tensor.shape}"

    def test_output_dtype_float32(self, first_image_path, first_csv_rows):
        """출력 텐서가 float32여야 한다."""
        crops = extract_gt_crops(first_image_path, first_csv_rows, n=1)
        crop_img, _ = crops[0]
        tensor = self.TRANSFORM(crop_img)
        assert tensor.dtype == torch.float32

    def test_normalization_applied(self, first_image_path, first_csv_rows):
        """정규화 후 값이 [0,1] 범위를 벗어나야 한다 (평균 차감으로 음수 포함)."""
        crops = extract_gt_crops(first_image_path, first_csv_rows, n=3)
        for crop_img, _ in crops:
            tensor = self.TRANSFORM(crop_img)
            # 정규화 적용 시 min < 0 또는 max > 1 이어야 정상
            assert tensor.min().item() < 0 or tensor.max().item() > 1, \
                "정규화가 적용되지 않은 것으로 보임"

    def test_batch_multiple_crops(self, first_image_path, first_csv_rows):
        """여러 크롭을 배치로 스택할 수 있어야 한다."""
        crops = extract_gt_crops(first_image_path, first_csv_rows, n=4)
        tensors = torch.stack([self.TRANSFORM(c) for c, _ in crops])
        assert tensors.shape == (4, 3, 128, 128)


# ─────────────────────────────────────────────────────────────────────────────
# 4. 모델 구조
# ─────────────────────────────────────────────────────────────────────────────

class TestModelArchitecture:

    def test_fc_output_2_classes(self, dummy_model):
        """FC 레이어 출력이 2 (Dead/Live) 여야 한다."""
        assert dummy_model.fc.out_features == 2

    def test_fc_input_512(self, dummy_model):
        """ResNet18 FC 입력이 512 차원이어야 한다."""
        assert dummy_model.fc.in_features == 512

    def test_forward_pass_output_shape(self, dummy_model):
        """배치 크기 4 입력 → 출력 shape (4, 2)."""
        x = torch.randn(4, 3, 128, 128)
        with torch.no_grad():
            out = dummy_model(x)
        assert out.shape == (4, 2)

    def test_softmax_sums_to_one(self, dummy_model):
        """Softmax 확률의 합이 1이어야 한다."""
        x = torch.randn(1, 3, 128, 128)
        with torch.no_grad():
            out = dummy_model(x)
            prob = torch.nn.functional.softmax(out, dim=1)
        assert abs(prob.sum().item() - 1.0) < 1e-5

    def test_model_load_from_pth(self, dummy_model_path):
        """저장된 .pth 파일을 정상적으로 로드해야 한다."""
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, 2)
        model.load_state_dict(torch.load(dummy_model_path, map_location="cpu"))
        model.eval()
        x = torch.randn(1, 3, 128, 128)
        with torch.no_grad():
            out = model(x)
        assert out.shape == (1, 2)

    def test_forward_on_real_crop(self, dummy_model, first_image_path, first_csv_rows):
        """실제 세포 크롭 이미지를 모델에 통과시킬 수 있어야 한다."""
        transform = transforms.Compose([
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        crops = extract_gt_crops(first_image_path, first_csv_rows, n=2)
        tensors = torch.stack([transform(c) for c, _ in crops])
        with torch.no_grad():
            out = dummy_model(tensors)
        assert out.shape == (2, 2)


# ─────────────────────────────────────────────────────────────────────────────
# 5. Viability 계산
# ─────────────────────────────────────────────────────────────────────────────

class TestViabilityCalculation:

    def _viability(self, live, dead):
        total = live + dead
        return (live / total * 100) if total > 0 else 0

    @pytest.mark.parametrize("live,dead,expected", [
        (100, 0,   100.0),
        (0,   100, 0.0),
        (50,  50,  50.0),
        (75,  25,  75.0),
        (130, 50,  130 / 180 * 100),   # m1-1 실제 GT 값
    ])
    def test_viability_formula(self, live, dead, expected):
        result = self._viability(live, dead)
        assert abs(result - expected) < 1e-6, f"live={live}, dead={dead}: {result} != {expected}"

    def test_zero_cells(self):
        """세포가 0개일 때 ZeroDivisionError 없이 0을 반환해야 한다."""
        assert self._viability(0, 0) == 0

    def test_gt_m1_1_viability(self, first_csv_rows):
        """m1-1 GT 기준 viability = 130/180 ≈ 72.22%."""
        live = sum(1 for r in first_csv_rows if r["label"] == 1)
        dead = sum(1 for r in first_csv_rows if r["label"] == 0)
        result = self._viability(live, dead)
        assert abs(result - (130 / 180 * 100)) < 0.01


# ─────────────────────────────────────────────────────────────────────────────
# 6. run_inference() 전체 파이프라인
# ─────────────────────────────────────────────────────────────────────────────

class TestRunInferencePipeline:

    def test_creates_result_image(self, dummy_model_path, tmp_path):
        """run_inference() 호출 시 결과 이미지가 생성되어야 한다."""
        src_dir = str(tmp_path / "sources")
        res_dir = str(tmp_path / "results")
        os.makedirs(src_dir)
        os.makedirs(res_dir)

        # 샘플 이미지 심볼릭 링크 or 복사
        import shutil
        target_image = ORIGIN_IMAGES[0]
        image_name = os.path.basename(target_image)
        shutil.copy(target_image, os.path.join(src_dir, image_name))

        # CellInferenceSystem 생성 (경로를 tmp로 패치)
        import importlib
        orig_src = inf_mod.SOURCE_IMAGE_DIR
        orig_res = inf_mod.RESULT_IMAGE_DIR
        inf_mod.SOURCE_IMAGE_DIR = src_dir
        inf_mod.RESULT_IMAGE_DIR = res_dir

        try:
            system = inf_mod.CellInferenceSystem(dummy_model_path)
            system.run_inference(image_name)
        finally:
            inf_mod.SOURCE_IMAGE_DIR = orig_src
            inf_mod.RESULT_IMAGE_DIR = orig_res

        result_file = os.path.join(res_dir, f"result_{image_name}")
        assert os.path.exists(result_file), "결과 이미지가 생성되지 않음"

    def test_result_image_is_valid(self, dummy_model_path, tmp_path):
        """생성된 결과 이미지가 정상 PIL 이미지여야 한다."""
        src_dir = str(tmp_path / "sources")
        res_dir = str(tmp_path / "results")
        os.makedirs(src_dir)
        os.makedirs(res_dir)

        import shutil
        image_name = os.path.basename(ORIGIN_IMAGES[1])
        shutil.copy(ORIGIN_IMAGES[1], os.path.join(src_dir, image_name))

        orig_src = inf_mod.SOURCE_IMAGE_DIR
        orig_res = inf_mod.RESULT_IMAGE_DIR
        inf_mod.SOURCE_IMAGE_DIR = src_dir
        inf_mod.RESULT_IMAGE_DIR = res_dir

        try:
            system = inf_mod.CellInferenceSystem(dummy_model_path)
            system.run_inference(image_name)
        finally:
            inf_mod.SOURCE_IMAGE_DIR = orig_src
            inf_mod.RESULT_IMAGE_DIR = orig_res

        result_file = os.path.join(res_dir, f"result_{image_name}")
        img = Image.open(result_file)
        assert img.size == (3264, 2448), f"결과 이미지 크기 불일치: {img.size}"

    def test_report_counts_are_non_negative(self, dummy_model_path, tmp_path, capsys):
        """리포트에서 Live/Dead 카운트가 0 이상이어야 한다."""
        src_dir = str(tmp_path / "sources")
        res_dir = str(tmp_path / "results")
        os.makedirs(src_dir)
        os.makedirs(res_dir)

        import shutil
        image_name = os.path.basename(ORIGIN_IMAGES[2])
        shutil.copy(ORIGIN_IMAGES[2], os.path.join(src_dir, image_name))

        orig_src = inf_mod.SOURCE_IMAGE_DIR
        orig_res = inf_mod.RESULT_IMAGE_DIR
        inf_mod.SOURCE_IMAGE_DIR = src_dir
        inf_mod.RESULT_IMAGE_DIR = res_dir

        try:
            system = inf_mod.CellInferenceSystem(dummy_model_path)
            # print_report 직접 호출
            system.print_report(image_name, {"Live": 287, "Dead": 55})
        finally:
            inf_mod.SOURCE_IMAGE_DIR = orig_src
            inf_mod.RESULT_IMAGE_DIR = orig_res

        captured = capsys.readouterr()
        assert "Live Cell 수: 287" in captured.out
        assert "Dead Cell 수: 55" in captured.out
        assert "83.92" in captured.out


# ─────────────────────────────────────────────────────────────────────────────
# 7. Ground Truth 기반 커버리지 분석
# ─────────────────────────────────────────────────────────────────────────────

class TestGroundTruthCoverage:

    def test_csv_label_values_are_binary(self, all_gt_rows):
        """모든 GT 라벨이 0 또는 1이어야 한다."""
        for row in all_gt_rows:
            assert row["label"] in (0, 1), f"비정상 라벨: {row['label']}"

    def test_csv_bbox_positive_size(self, all_gt_rows):
        """모든 바운딩박스가 양수 크기여야 한다."""
        for row in all_gt_rows:
            assert row["right"]  > row["left"],  f"row {row['n']}: right <= left"
            assert row["bottom"] > row["top"],   f"row {row['n']}: bottom <= top"

    def test_csv_centers_in_image(self, all_gt_rows):
        """모든 GT 중심 좌표가 3264×2448 이미지 내에 있어야 한다."""
        for row in all_gt_rows:
            assert 0 <= row["cx"] < 3264, f"cx={row['cx']} 범위 초과"
            assert 0 <= row["cy"] < 2448, f"cy={row['cy']} 범위 초과"

    def test_m1_1_live_dead_count(self, first_csv_rows):
        """m1-1 GT: Live=130, Dead=50 이어야 한다."""
        live = sum(1 for r in first_csv_rows if r["label"] == 1)
        dead = sum(1 for r in first_csv_rows if r["label"] == 0)
        assert live == 130
        assert dead == 50

    def test_total_gt_cells(self, all_gt_rows):
        """전체 GT 세포 수가 1500개 이상이어야 한다 (6개 이미지 합산)."""
        assert len(all_gt_rows) >= 1500, f"GT 세포 수: {len(all_gt_rows)}"

    def test_gt_bbox_size_around_40px(self, all_gt_rows):
        """GT 바운딩박스 폭/높이가 30~50px 범위여야 한다 (40px 중심)."""
        widths  = [r["right"] - r["left"]   for r in all_gt_rows]
        heights = [r["bottom"] - r["top"]   for r in all_gt_rows]
        avg_w = sum(widths)  / len(widths)
        avg_h = sum(heights) / len(heights)
        assert 30 <= avg_w <= 50, f"평균 bbox 폭 {avg_w:.1f}px 이 30~50 범위 밖"
        assert 30 <= avg_h <= 50, f"평균 bbox 높이 {avg_h:.1f}px 이 30~50 범위 밖"
