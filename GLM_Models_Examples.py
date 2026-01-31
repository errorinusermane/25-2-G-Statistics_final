"""
GLM (Generalized Linear Models) 예시 코드 모음
==============================================

이 파일은 PyTorch를 사용한 다양한 GLM 모델의 예시를 포함합니다.
각 모델은 특정 상황에 맞게 사용할 수 있습니다.

작성일: 2025년 11월 26일
참고: chapter4_linear_regression, chapter6_glm, chapter7_glm_poisson_logistic
"""

import torch
from torch.utils.data import Dataset, DataLoader, TensorDataset
import matplotlib.pyplot as plt

# =============================================================================
# *** 중요: 데이터 정규화(Standardization)가 필요한 경우 ***
# =============================================================================
"""
정규화(표준화)가 필요한 경우:
---------------------------
1. **연속형 변수(Continuous Variables)**들이 서로 다른 단위나 스케일을 가질 때
   - 예: 주택 가격($1000 단위), 나이(%), 소득($10,000 단위)
   - 예: balance(카드잔고), income(연봉) - 단위가 크게 다름
   
2. **경사 하강법(Gradient Descent) 최적화 시 수렴 속도 개선**
   - 변수들의 스케일이 다르면 최적화가 느려지거나 불안정해질 수 있음
   
3. **회귀 계수 비교**를 원할 때
   - 표준화된 계수는 각 변수의 상대적 중요도를 비교 가능하게 함

정규화가 필요 없는 경우:
-----------------------
1. **범주형 변수(Categorical Variables)**: 이미 더미 인코딩(Dummy Encoding)된 경우
   - 예: student (0 또는 1), wool type (A=0, B=1)
   - 예: tension (L=(0,0), M=(1,0), H=(0,1))
   - 이미 0과 1 사이의 값이므로 표준화할 필요 없음
   
2. **모든 변수가 비슷한 스케일**을 가지는 경우

정규화(표준화) 방법:
------------------
# 1. Training 데이터의 평균과 표준편차 계산
X_train_mean = torch.mean(X_train[:, [연속형_변수_인덱스]], axis=0)
X_train_sd = torch.std(X_train[:, [연속형_변수_인덱스]], axis=0)

# 2. Training 데이터 표준화
XX_train = (X_train[:, [연속형_변수_인덱스]] - X_train_mean) / X_train_sd

# 3. Test 데이터 표준화 (주의: Training 데이터의 평균/표준편차 사용!)
XX_test = (X_test[:, [연속형_변수_인덱스]] - X_train_mean) / X_train_sd

# 4. intercept와 범주형 변수 결합
ones = torch.ones([X_train.shape[0], 1])
XXX_train = torch.concat([ones, XX_train, X_train[:, [범주형_변수_인덱스]]], axis=1)

예시 (HW7_PI 참고):
------------------
# Boston 데이터: age, lstat 표준화 (연속형)
X_train_mean = torch.mean(X_train[:,[6,11]], axis = 0)
X_train_sd = torch.std(X_train[:, [6,11]], axis = 0)
XX = (X_train[:, [6,11]] - X_train_mean) / X_train_sd
XXX_train = torch.concat([ones, XX], axis = 1)

# Default 데이터: balance, income 표준화 / student는 표준화 안 함 (범주형)
X_train_mean = torch.mean(X_train[:,[0,1]], axis = 0)  # balance, income만
X_train_sd = torch.std(X_train[:,[0,1]], axis = 0)
XX = (X_train[:, [0,1]] - X_train_mean) / X_train_sd
XXX_train = torch.concat([ones, XX, X_train[:, [2]]], axis = 1)  # student는 그대로

# Warpbreaks 데이터: 모두 범주형(dummy encoded)이므로 표준화 불필요
# tension (L/M/H), wool (A/B) 모두 이미 0/1로 인코딩됨
"""

# =============================================================================
# 데이터 생성 (공통)
# =============================================================================
print("=" * 70)
print("데이터 생성")
print("=" * 70)

torch.manual_seed(452)
n = 2000  # 총 2000개 샘플 (1000개 train, 1000개 test)

# 설명변수 생성
x1 = torch.randn(n)                                    # 표준정규분포
x2 = torch.normal(mean=0.0, std=2.0, size=(n,))       # 평균 0, 표준편차 2
x3 = torch.bernoulli(torch.full((n,), 0.5))           # 이진 변수 (0 또는 1)

ones = torch.ones([n])
X = torch.stack((ones, x1, x2, x3), dim=1)  # 디자인 행렬 [n, 4]

print(f"설명변수 X shape: {X.shape}")
print(f"첫 5개 행:\n{X[:5]}\n")


# =============================================================================
# 모델 1: 선형 회귀 (Linear Regression)
# =============================================================================
# 사용 상황: 
# - 연속형 응답변수 (예: 주택 가격, 온도, 키, 몸무게)
# - 정규분포를 따르는 오차를 가정
# - 예측값이 실수 범위 (-∞, +∞)
#
# 모델: y_i ~ N(μ_i, σ²), μ_i = β₀ + β₁x₁ + β₂x₂ + β₃x₃
# =============================================================================

print("=" * 70)
print("모델 1: 선형 회귀 (Linear Regression)")
print("=" * 70)

# 데이터 생성
# y = 2.0 + 0.8*x1 - 1.2*x2 + 3.0*x3 + 노이즈
y_linear = 2.0 + 0.8*x1 - 1.2*x2 + 3.0*x3 + torch.normal(mean=0.0, std=2.0, size=(n,))

# Train/Test split
train_linear = TensorDataset(X[:1000, :], y_linear[:1000].reshape([-1,1]))
train_loader_linear = DataLoader(train_linear, shuffle=True, batch_size=20)

test_linear = TensorDataset(X[1000:, :], y_linear[1000:].reshape([-1,1]))
test_loader_linear = DataLoader(test_linear, shuffle=False, batch_size=20)


class GaussianRegModel(torch.nn.Module):
    """
    정규분포 기반 선형 회귀 모델
    
    Parameters:
    -----------
    p : int
        파라미터 개수 (절편 포함)
    """
    def __init__(self, p):
        super().__init__()
        self.betas = torch.nn.Parameter(torch.randn(p, 1))
        self.sigma = torch.nn.Parameter(torch.randn(1))
    
    def forward(self, X):
        """평균 μ = X^T β 계산"""
        mu = X @ self.betas
        return mu
    
    def loss(self, mu, y):
        """
        정규분포의 negative log-likelihood
        -log L = n/2 log(2π) + n/2 log(σ²) + 1/(2σ²) Σ(y - μ)²
        """
        ll = -0.5*torch.log(torch.tensor(2.0)*torch.pi) - 0.5*torch.log(self.sigma**2) - (y-mu)**2/(2*self.sigma**2)
        return -torch.sum(ll)


# 모델 훈련
print("\n[선형 회귀 모델 훈련 중...]")
model_linear = GaussianRegModel(4)
optimizer_linear = torch.optim.SGD(model_linear.parameters(), lr=0.01)

history_linear = []
for i in range(500):
    LOSS = 0
    for xx, yy in train_loader_linear:
        mu = model_linear(xx)
        loss = model_linear.loss(mu, yy)
        
        loss.backward()
        optimizer_linear.step()
        optimizer_linear.zero_grad()
        
        LOSS += loss.item()
    history_linear.append(LOSS)

print(f"학습된 파라미터 β: {model_linear.betas.squeeze().detach()}")
print(f"학습된 표준편차 σ: {model_linear.sigma.item():.4f}")
print(f"실제 파라미터: [2.0, 0.8, -1.2, 3.0], σ ≈ 2.0")

# Test MSE 계산
sum_square = 0
for xx, yy in test_loader_linear:
    yy_hat = model_linear(xx)
    sum_square = sum_square + torch.sum((yy - yy_hat)**2)

test_mse_linear = sum_square / len(test_loader_linear.dataset)
print(f"Test MSE: {test_mse_linear:.4f}")

# No model과 비교
y_train_mean = torch.mean(train_loader_linear.dataset[:][1])

sum_square = 0
for xx, yy in test_loader_linear:
    sum_square = sum_square + torch.sum((yy - y_train_mean)**2)

test_mse_no_model = sum_square / len(test_loader_linear.dataset)
print(f"Test MSE (No model): {test_mse_no_model:.4f}")
print()


# =============================================================================
# 모델 2: Poisson 회귀 (Poisson Regression)
# =============================================================================
# 사용 상황:
# - 카운트 데이터 (예: 사고 건수, 고객 방문 수, 웹사이트 클릭 수)
# - 응답변수가 음이 아닌 정수 (0, 1, 2, 3, ...)
# - 사건 발생률을 모델링할 때
#
# 모델: y_i ~ Poisson(λ_i), λ_i = exp(β₀ + β₁x₁ + β₂x₂ + β₃x₃)
# =============================================================================

print("=" * 70)
print("모델 2: Poisson 회귀 (Poisson Regression)")
print("=" * 70)

# 데이터 생성
# μ = exp(-2.0 + 0.4*x1 - 1.2*x2 + 1.0*x3)
mu_poisson = torch.exp(-2.0 + 0.4*x1 - 1.2*x2 + 1.0*x3)
poisson_dist = torch.distributions.Poisson(mu_poisson)
y_poisson = poisson_dist.sample()

# Train/Test split
train_poisson = TensorDataset(X[:1000, :], y_poisson[:1000].reshape([-1,1]))
train_loader_poisson = DataLoader(train_poisson, shuffle=True, batch_size=20)

test_poisson = TensorDataset(X[1000:, :], y_poisson[1000:].reshape([-1,1]))
test_loader_poisson = DataLoader(test_poisson, shuffle=False, batch_size=20)


class PoissonRegModel(torch.nn.Module):
    """
    Poisson 회귀 모델
    
    Parameters:
    -----------
    p : int
        파라미터 개수 (절편 포함)
    """
    def __init__(self, p):
        super().__init__()
        self.betas = torch.nn.Parameter(torch.randn(p, 1))
    
    def forward(self, X):
        """
        λ = exp(X^T β) 계산
        exp를 사용하여 λ > 0 보장
        """
        lam = torch.exp(X @ self.betas)
        return lam
    
    def loss(self, lam, y):
        """
        Poisson 분포의 negative log-likelihood
        -log L = Σ[λ - y log(λ) + log(y!)]
        log(y!)는 상수이므로 생략 가능
        """
        ll = -lam + y * torch.log(lam)
        return -torch.sum(ll)


# 모델 훈련
print("\n[Poisson 회귀 모델 훈련 중...]")
model_poisson = PoissonRegModel(4)
optimizer_poisson = torch.optim.SGD(model_poisson.parameters(), lr=0.01)

history_poisson = []
for i in range(500):
    LOSS = 0
    for xx, yy in train_loader_poisson:
        lam = model_poisson(xx)
        loss = model_poisson.loss(lam, yy)
        
        loss.backward()
        optimizer_poisson.step()
        optimizer_poisson.zero_grad()
        
        LOSS += loss.item()
    history_poisson.append(LOSS)

print(f"학습된 파라미터 β: {model_poisson.betas.squeeze().detach()}")
print(f"실제 파라미터: [-2.0, 0.4, -1.2, 1.0]")

# Test MSE 계산
sum_square = 0
for xx, yy in test_loader_poisson:
    yy_hat = model_poisson(xx)
    sum_square = sum_square + torch.sum((yy - yy_hat)**2)

test_mse_poisson = sum_square / len(test_loader_poisson.dataset)
print(f"Test MSE: {test_mse_poisson:.4f}")

# No model과 비교
y_train_mean = torch.mean(train_loader_poisson.dataset[:][1])
n = len(train_loader_poisson.dataset)
mysum = 0
for xx, yy in test_loader_poisson:
    mysum = mysum + torch.sum((yy - y_train_mean)**2)

test_mse_no_model = mysum / n
print(f"Test MSE (No model): {test_mse_no_model:.4f}")
print()


# =============================================================================
# 모델 3: Logistic 회귀 (Logistic Regression)
# =============================================================================
# 사용 상황:
# - 이진 분류 문제 (예: 합격/불합격, 스팸/정상, 질병 유무)
# - 응답변수가 0 또는 1
# - 확률을 예측하고 싶을 때 (0과 1 사이의 값)
#
# 모델: y_i ~ Bernoulli(p_i), p_i = σ(β₀ + β₁x₁ + β₂x₂ + β₃x₃)
#       σ(z) = 1 / (1 + exp(-z)) (sigmoid 함수)
# =============================================================================

print("=" * 70)
print("모델 3: Logistic 회귀 (Logistic Regression)")
print("=" * 70)

# 데이터 생성
# Linear predictor (logit scale)
eta = -2.0 + 0.4*x1 - 1.2*x2 + 1.0*x3
# Bernoulli probability using sigmoid
p = torch.sigmoid(eta)
# Generate Bernoulli response
bernoulli_dist = torch.distributions.Bernoulli(probs=p)
y_logistic = bernoulli_dist.sample()

# Train/Test split
train_logistic = TensorDataset(X[:1000, :], y_logistic[:1000].reshape([-1,1]))
train_loader_logistic = DataLoader(train_logistic, shuffle=True, batch_size=20)

test_logistic = TensorDataset(X[1000:, :], y_logistic[1000:].reshape([-1,1]))
test_loader_logistic = DataLoader(test_logistic, shuffle=False, batch_size=20)


class LogisticRegModel(torch.nn.Module):
    """
    Logistic 회귀 모델 (이진 분류)
    
    Parameters:
    -----------
    p : int
        파라미터 개수 (절편 포함)
    """
    def __init__(self, p):
        super().__init__()
        self.betas = torch.nn.Parameter(torch.randn(p, 1))
    
    def forward(self, X):
        """
        p = σ(X^T β) 계산
        sigmoid 함수를 사용하여 0 < p < 1 보장
        """
        logit = X @ self.betas
        pp = torch.sigmoid(logit)
        return pp
    
    def loss(self, pp, y):
        """
        Bernoulli 분포의 negative log-likelihood (Binary Cross-Entropy)
        -log L = -Σ[y log(p) + (1-y) log(1-p)]
        """
        ll = y * torch.log(pp) + (1 - y) * torch.log(1 - pp)
        return -torch.sum(ll)


# 모델 훈련
print("\n[Logistic 회귀 모델 훈련 중...]")
model_logistic = LogisticRegModel(4)
optimizer_logistic = torch.optim.SGD(model_logistic.parameters(), lr=0.01)

history_logistic = []
for i in range(500):
    LOSS = 0
    for xx, yy in train_loader_logistic:
        pp = model_logistic(xx)
        loss = model_logistic.loss(pp, yy)
        
        loss.backward()
        optimizer_logistic.step()
        optimizer_logistic.zero_grad()
        
        LOSS += loss.item()
    history_logistic.append(LOSS)

print(f"학습된 파라미터 β: {model_logistic.betas.squeeze().detach()}")
print(f"실제 파라미터: [-2.0, 0.4, -1.2, 1.0]")

# Test MSE 계산
sum_square = 0
for xx, yy in test_loader_logistic:
    yy_hat = model_logistic(xx)
    sum_square = sum_square + torch.sum((yy - yy_hat)**2)

test_mse_logistic = sum_square / len(test_loader_logistic.dataset)
print(f"Test MSE: {test_mse_logistic:.4f}")

# Test Accuracy 계산
sum_correct = 0
for xx, yy in test_loader_logistic:
    # predicted probability
    pp_hat = model_logistic(xx)
    # convert to 0/1 prediction
    yy_hat = (pp_hat >= 0.5).float()
    # count correct predictions
    sum_correct += torch.sum(yy_hat == yy).item()

# compute accuracy
test_accuracy = sum_correct / len(test_loader_logistic.dataset)
print(f"Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")

# No model과 비교 (항상 0으로 예측)
print(f"\nTrain 데이터의 평균 y 값: {torch.mean(train_loader_logistic.dataset[:][1]).item():.4f}")

sum_correct = 0
for xx, yy in test_loader_logistic:
    # count correct predictions (항상 0으로 예측)
    sum_correct += (yy == 0).sum().item()

# compute accuracy
test_accuracy_no_model = sum_correct / len(test_loader_logistic.dataset)
print(f"Test Accuracy (No model, 항상 0 예측): {test_accuracy_no_model:.4f} ({test_accuracy_no_model*100:.2f}%)")
print()


# =============================================================================
# 시각화: Loss History 비교
# =============================================================================
print("=" * 70)
print("모델 학습 곡선 시각화")
print("=" * 70)

plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.plot(history_linear)
plt.title('Linear Regression Loss')
plt.xlabel('Iteration')
plt.ylabel('Loss')
plt.grid(True)

plt.subplot(1, 3, 2)
plt.plot(history_poisson)
plt.title('Poisson Regression Loss')
plt.xlabel('Iteration')
plt.ylabel('Loss')
plt.grid(True)

plt.subplot(1, 3, 3)
plt.plot(history_logistic)
plt.title('Logistic Regression Loss')
plt.xlabel('Iteration')
plt.ylabel('Loss')
plt.grid(True)

plt.tight_layout()
plt.savefig('glm_models_comparison.png', dpi=100)
print("그래프가 'glm_models_comparison.png'로 저장되었습니다.\n")
plt.show()


# =============================================================================
# 모델 성능 요약
# =============================================================================
print("=" * 70)
print("모델 성능 요약")
print("=" * 70)
print(f"{'모델':<20} {'Test MSE':<15} {'추가 지표':<20}")
print("-" * 70)
print(f"{'Linear Regression':<20} {test_mse_linear:<15.4f}")
print(f"{'Poisson Regression':<20} {test_mse_poisson:<15.4f}")
print(f"{'Logistic Regression':<20} {test_mse_logistic:<15.4f} {'Accuracy: ' + f'{test_accuracy:.4f}':<20}")
print("=" * 70)
print()


# =============================================================================
# 모델 선택 가이드
# =============================================================================
print("\n" + "=" * 70)
print("모델 선택 가이드")
print("=" * 70)

guide = """
1. 선형 회귀 (Linear Regression)
   - 응답변수: 연속형 (실수)
   - 예시: 주택 가격, 온도, 키, 몸무게, 점수
   - 분포: 정규분포 (Normal)
   - 범위: -∞ ~ +∞

2. Poisson 회귀 (Poisson Regression)
   - 응답변수: 카운트 데이터 (음이 아닌 정수)
   - 예시: 사고 건수, 방문자 수, 클릭 수, 결함 개수
   - 분포: Poisson 분포
   - 범위: 0, 1, 2, 3, ...
   - 특징: 평균과 분산이 같다고 가정

3. Logistic 회귀 (Logistic Regression)
   - 응답변수: 이진 분류 (0 또는 1)
   - 예시: 합격/불합격, 스팸/정상, 생존/사망, 구매/비구매
   - 분포: Bernoulli 분포
   - 범위: 0 또는 1
   - 출력: 확률 (0 ~ 1 사이의 값)

선택 기준:
- 데이터의 특성 (연속형 vs 카운트 vs 이진)을 먼저 파악
- 응답변수의 분포를 고려
- 예측하고자 하는 값의 범위 확인
"""

print(guide)

print("\n" + "=" * 70)
print("예시 코드 실행 완료!")
print("=" * 70)
