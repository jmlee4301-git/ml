# 코드 주요 분석 및 특징
#1.미지 해상도 대응: 보내주신 원본 이미지는 고해상도이므로, 전체를 한 번에 넣지 않고 detect_cells 함수를 통해 세포의 위치(Center)를 먼저 찾습니다. 
#이후 각 중심점에서 $128 \times 128$ 영역을 크롭하여 학습된 모델에 전달합니다.
#2.Viability 공식 적용: * 공식: $\text{Viability} = \frac{\text{Live Cell Count}} {\text{Live Cell Count} + \text{Dead Cell Count}} \times 100.
#코드 내 리포트 출력 섹션에 해당 공식과 계산 로직을 주석과 함께 구현했습니다.
#3.시각화: * Green (Live): 살아있는 세포는 녹색 사각형으로 표시. #Red (Dead): 죽은 세포는 빨간색 사각형으로 표시합니다.
#4. 자동화 환경: inference_sources 폴더에 여러 장의 이미지를 넣어두면 순차적으로 분석하여 inference_results에 결과 이미지를 저장하고 터미널에 리포트를 뿌려줍니다.

import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image, ImageDraw, ImageFont
import os
import cv2
import numpy as np

# [설정 1] 경로 및 모델 설정
MODEL_PATH = "cell_dh_resnet18_final.pth"
SOURCE_IMAGE_DIR = "./inference_sources"  # 분석할 원본 이미지를 넣는 디렉토리
RESULT_IMAGE_DIR = "./inference_results"  # 결과 이미지가 저장될 디렉토리

# 디렉토리 자동 생성
os.makedirs(SOURCE_IMAGE_DIR, exist_ok=True)
os.makedirs(RESULT_IMAGE_DIR, exist_ok=True)

class CellInferenceSystem:
    def __init__(self, model_path):
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.model = self._load_model(model_path)
        self.transform = transforms.Compose([
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        self.classes = ['Dead', 'Live']

    def _load_model(self, path):
        model = models.resnet18()
        model.fc = nn.Linear(model.fc.in_features, 2)
        model.load_state_dict(torch.load(path, map_location=self.device))
        model.to(self.device)
        model.eval()
        return model

    def detect_cells(self, image_path):
        """
        OpenCV의 Blob Detection 또는 Thresholding을 활용하여 
        전체 이미지에서 세포로 추정되는 좌표들을 추출합니다.
        """
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        # 렌즈프리 이미지 특성에 맞는 이진화 (세포의 어두운 중심부 탐지)
        _, thresh = cv2.threshold(img, 100, 255, cv2.THRESH_BINARY_INV)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        centers = []
        for cnt in contours:
            M = cv2.moments(cnt)
            if M["m00"] != 0:
                cX = int(M["m10"] / M["m00"])
                cY = int(M["m01"] / M["m00"])
                # 너무 작거나 큰 노이즈 제거 (면적 기준 필터링)
                area = cv2.contourArea(cnt)
                if 5 < area < 500: 
                    centers.append((cX, cY))
        return centers

    def run_inference(self, image_name):
        source_path = os.path.join(SOURCE_IMAGE_DIR, image_name)
        full_img = Image.open(source_path).convert('RGB')
        draw = ImageDraw.Draw(full_img)
        
        # 세포 좌표 탐지
        cell_coords = self.detect_cells(source_path)
        
        results = {'Live': 0, 'Dead': 0}
        crop_size = 64  # 중심점 기준 상하좌우 64px (총 128x128)

        print(f"🔎 {image_name}에서 {len(cell_coords)}개의 세포 후보 탐지됨.")

        for x, y in cell_coords:
            # 이미지 경계 처리하며 크롭
            left = max(0, x - crop_size)
            top = max(0, y - crop_size)
            right = min(full_img.width, x + crop_size)
            bottom = min(full_img.height, y + crop_size)
            
            crop = full_img.crop((left, top, right, bottom))
            input_tensor = self.transform(crop).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                output = self.model(input_tensor)
                prob = torch.nn.functional.softmax(output, dim=1)
                conf, pred = torch.max(prob, 1)
                
                label = self.classes[pred.item()]
                confidence = conf.item() * 100
                results[label] += 1
                
                # 결과 그리기 (Live: Green, Dead: Red)
                color = (0, 255, 0) if label == 'Live' else (255, 0, 0)
                draw.rectangle([x-5, y-5, x+5, y+5], outline=color, width=2)
                # 확률 표시 (선택 사항)
                # draw.text((x+7, y-7), f"{confidence:.1f}%", fill=color)

        # 리포트 계산 및 출력
        self.print_report(image_name, results)
        
        # 결과 이미지 저장
        save_path = os.path.join(RESULT_IMAGE_DIR, f"result_{image_name}")
        full_img.save(save_path)
        print(f"✅ 결과 이미지 저장 완료: {save_path}")

    def print_report(self, name, res):
        live = res['Live']
        dead = res['Dead']
        total = live + dead
        
        # 활성도 공식: Viability = Live / (Live + Dead)
        viability = (live / total * 100) if total > 0 else 0
        
        print("\n" + "="*40)
        print(f"📊 [세포 분석 리포트: {name}]")
        print(f"- 탐지된 총 세포 수: {total} ea")
        print(f"- Live Cell 수: {live} ea")
        print(f"- Dead Cell 수: {dead} ea")
        print(f"- 세포 활성도(Viability): {viability:.2f}%")
        print("-" * 40)
        print("💡 공식: Viability = Live / (Live + Dead) * 100")
        print("="*40 + "\n")

if __name__ == "__main__":
    if not os.path.exists(MODEL_PATH):
        print(f"❌ 모델 파일({MODEL_PATH})이 없습니다. 학습을 먼저 완료하세요.")
    else:
        inference = CellInferenceSystem(MODEL_PATH)
        
        # 소스 디렉토리 내 모든 이미지 처리
        source_files = [f for f in os.listdir(SOURCE_IMAGE_DIR) if f.endswith(('.jpg', '.png', '.tif'))]
        
        if not source_files:
            print(f"ℹ️ {SOURCE_IMAGE_DIR} 폴더에 분석할 이미지를 넣어주세요.")
        else:
            for file in source_files:
                inference.run_inference(file)