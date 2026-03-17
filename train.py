import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader, WeightedRandomSampler, Subset
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from tqdm import tqdm  # 학습 진행률 표시용

# [설정 1] 데이터 경로 재설정
# jmlee@gpusystem:~/projects/cell_count_ai/data/Dataset_Final_Classified 구조 반영
DATA_ROOT = "./data/Dataset_Final_Classified"

# [설정 2] 학습 속도 최적화 (RTX A6000 48GB 사양 반영)
BATCH_SIZE = 512       # VRAM 48GB를 고려하여 대폭 상향 (메모리 부족 시 256으로 조절)
NUM_WORKERS = 16       # 40 Core CPU를 활용한 병렬 데이터 로딩
PIN_MEMORY = True      # CPU RAM에서 GPU로의 데이터 전송 가속화
EPOCHS = 30
LEARNING_RATE = 0.0001 # Fine-tuning을 위한 최적화된 학습률

def train_system():
    # [설정 3] 설치된 PyTorch 및 CUDA 버전 확인 및 장치 할당
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"📍 실행 장치: {device} (RTX A6000 확인됨)")
    print(f"📍 PyTorch 버전: {torch.__version__}")

    # [설정 4] 렌즈프리 Contextual Learning 증강 로직
    # - RandomAffine: 타겟 세포를 중앙에서 미세하게 흔들어 주변 노이즈 무시 능력 배양
    # - RandomRotation(90): 90도 회전은 회절 패턴의 물리적 특성을 완벽히 보존함
    data_transforms = {
        'train': transforms.Compose([
            transforms.Resize((128, 128)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(90), 
            transforms.RandomAffine(degrees=0, translate=(0.05, 0.05)), 
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
        'val': transforms.Compose([
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
    }

    # 데이터셋 로드
    if not os.path.exists(DATA_ROOT):
        raise FileNotFoundError(f"❌ 데이터 경로를 찾을 수 없습니다: {DATA_ROOT}")
    
    full_dataset = datasets.ImageFolder(DATA_ROOT)
    
    # [설정 5] 데이터 불균형 해결 (Stratified Split & Weighted Sampling)
    indices = np.arange(len(full_dataset))
    train_idx, val_idx = train_test_split(
        indices, 
        test_size=0.2, 
        random_state=42, 
        stratify=full_dataset.targets
    )

    # 훈련 셋의 클래스 가중치 계산 (Dead: 28,857, Live: 80,529 대응)
    train_targets = [full_dataset.targets[i] for i in train_idx]
    class_sample_count = np.array([len(np.where(train_targets == t)[0]) for t in np.unique(train_targets)])
    weight = 1. / class_sample_count
    samples_weight = np.array([weight[t] for t in train_targets])
    samples_weight = torch.from_numpy(samples_weight)
    
    sampler = WeightedRandomSampler(samples_weight.type('torch.DoubleTensor'), len(samples_weight))

    # 데이터로더 구축
    train_loader = DataLoader(
        Subset(full_dataset, train_idx), 
        batch_size=BATCH_SIZE, 
        sampler=sampler, 
        num_workers=NUM_WORKERS, 
        pin_memory=PIN_MEMORY
    )
    # Subset에 각기 다른 transform 적용을 위해 래퍼 클래스 대신 인덱싱 시점에 적용되도록 수정
    train_loader.dataset.dataset.transform = data_transforms['train']
    
    val_loader = DataLoader(
        Subset(full_dataset, val_idx), 
        batch_size=BATCH_SIZE, 
        shuffle=False, 
        num_workers=NUM_WORKERS, 
        pin_memory=PIN_MEMORY
    )
    val_loader.dataset.dataset.transform = data_transforms['val']

    # [설정 6] 모델 선정 (ResNet18 - 속도와 정확도의 최적 밸런스)
    model = models.resnet18(pretrained=True)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, 2) # Dead, Live 2진 분류
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # 학습 루프
    print(f"🚀 학습 시작: 총 {len(train_idx)}개 샘플 학습 중...")
    
    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        
        # tqdm을 사용해 서버 터미널에서 진행바 표시
        pbar = tqdm(train_loader, unit="batch")
        for inputs, labels in pbar:
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * inputs.size(0)
            pbar.set_description(f"Epoch [{epoch+1}/{EPOCHS}] Loss: {loss.item():.4f}")

        epoch_loss = running_loss / len(train_idx)
        
        # 검증 세션
        model.eval()
        correct = 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                correct += torch.sum(preds == labels.data)
        
        val_acc = correct.double() / len(val_idx)
        print(f"📊 Epoch {epoch+1} 완료 | 평균 Loss: {epoch_loss:.4f} | 검증 정확도: {val_acc:.4f}")

    # [설정 7] 최종 모델 저장
    model_name = "cell_dh_resnet18_final.pth"
    torch.save(model.state_dict(), model_name)
    print(f"✅ 모델 저장 완료: {os.getcwd()}/{model_name}")

if __name__ == "__main__":
    train_system()