"""
Final Exam - 시험 스타일 코드
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import matplotlib.pyplot as plt

# 데이터 로딩
X_train_df = pd.read_csv('X_train.csv')
Y_train_df = pd.read_csv('Y_train.csv')
X_test_df = pd.read_csv('X_test.csv')  
Y_test_df = pd.read_csv('Y_test.csv')

X_train = torch.tensor(X_train_df.values, dtype=torch.float32)
Y_train = torch.tensor(Y_train_df.values.squeeze(), dtype=torch.float32)
X_test = torch.tensor(X_test_df.values, dtype=torch.float32)
Y_test = torch.tensor(Y_test_df.values.squeeze(), dtype=torch.float32)

# 절편 추가
ones_train = torch.ones([X_train.shape[0], 1])
ones_test = torch.ones([X_test.shape[0], 1])
X_train_with_intercept = torch.cat([ones_train, X_train], axis=1)
X_test_with_intercept = torch.cat([ones_test, X_test], axis=1)

# =============================================================================
# Problem 1: Poisson regression
# =============================================================================
print(X_train_with_intercept.shape, Y_train.shape)
train = TensorDataset(X_train_with_intercept, Y_train.reshape([-1, 1]))
train_loader = DataLoader(train, shuffle=True, batch_size=50)

test = TensorDataset(X_test_with_intercept, Y_test.reshape([-1, 1]))
test_loader = DataLoader(test, shuffle=False, batch_size=50)

forward = torch.nn.Linear(6, 1, bias=True)

def loss_ftn(yhat, y):
    lambda_pred = torch.exp(yhat)
    return torch.mean(lambda_pred - y * torch.log(lambda_pred + 1e-8))

optimizer = torch.optim.SGD(forward.parameters(), lr=0.01)

history_poisson = []
for i in range(1000):
    LOSS = 0
    for xx, yy in train_loader:
        yhat = forward(xx)
        loss = loss_ftn(yhat, yy)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        LOSS += loss.item()
    history_poisson.append(LOSS)

# 파라미터 출력
print("Problem 1 - Poisson regression results:")
print("\niv. 학습된 파라미터 (betas and bias):")
print(f"Bias (β₀): {forward.bias.data.item():.4f}")
print(f"Weights (β₁-β₅): {forward.weight.data.squeeze()}")

# MSE 계산
forward.eval()
with torch.no_grad():
    train_pred = torch.exp(forward(X_train_with_intercept))
    train_mse_poisson = torch.mean((Y_train.reshape([-1, 1]) - train_pred)**2).item()
    test_pred = torch.exp(forward(X_test_with_intercept))
    test_mse_poisson = torch.mean((Y_test.reshape([-1, 1]) - test_pred)**2).item()

print("\nv. Train MSE and Test MSE:")
print(f"Train MSE: {train_mse_poisson:.4f}")
print(f"Test MSE: {test_mse_poisson:.4f}")

# AIC 계산
with torch.no_grad():
    lambda_train = torch.exp(forward(X_train_with_intercept))
    train_log_likelihood = torch.sum(Y_train.reshape([-1, 1]) * torch.log(lambda_train + 1e-8) - lambda_train).item()
    aic_poisson = -2 * train_log_likelihood + 2 * 7

print(f"Train AIC: {aic_poisson:.4f}")

# Problem 1 학습 곡선
plt.figure(figsize=(8, 4))
plt.plot(history_poisson)
plt.title('Problem 1: Poisson Regression Learning Curve')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.show()

# =============================================================================
# Problem 2: Hurdle Poisson regression
# =============================================================================
train = TensorDataset(X_train_with_intercept, Y_train.reshape([-1, 1]))
train_loader = DataLoader(train, batch_size=50, shuffle=True)

test = TensorDataset(X_test_with_intercept, Y_test.reshape([-1, 1]))
test_loader = DataLoader(test, batch_size=50, shuffle=False)

forward1 = torch.nn.Linear(6, 1)
forward2 = torch.nn.Linear(6, 1)

def loss_ftn(uhat1, uhat2, y):
    phat = torch.sigmoid(uhat1)
    lambdahat = torch.exp(uhat2)
    y = y.reshape([-1, 1])
    return -torch.mean(
        torch.log(1 - phat + 1e-8) * (y < 0.5) +
        (y > 0.5) * (
            torch.log(phat + 1e-8)
            - lambdahat
            + (y - 1) * uhat2
            - torch.lgamma(torch.maximum(y, torch.tensor(1.0)))
        )
    )

optimizer = torch.optim.SGD(list(forward1.parameters()) + list(forward2.parameters()), lr=0.01)

history_hurdle = []
for i in range(1000):
    Loss = 0
    for xx, yy in train_loader:
        uhat1 = forward1(xx)
        uhat2 = forward2(xx)
        loss = loss_ftn(uhat1, uhat2, yy)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        Loss += loss.item()
    history_hurdle.append(Loss)

# 파라미터 출력
print("Problem 2 - Hurdle Poisson regression results:")
print("\niv. 학습된 파라미터 (alphas, betas and bias):")
print(f"Alpha bias (α₀): {forward1.bias.data.item():.4f}")
print(f"Alpha weights (α₁-α₅): {forward1.weight.data.squeeze()}")
print(f"Beta bias (β₀): {forward2.bias.data.item():.4f}")
print(f"Beta weights (β₁-β₅): {forward2.weight.data.squeeze()}")

# MSE 계산
forward1.eval()
forward2.eval()
with torch.no_grad():
    # Train MSE
    p_train = torch.sigmoid(forward1(X_train_with_intercept))
    lambda_train = torch.exp(forward2(X_train_with_intercept))
    y_pred_train = p_train * (1.0 + lambda_train)
    train_mse_hurdle = torch.mean((Y_train.reshape([-1, 1]) - y_pred_train)**2).item()
    
    # Test MSE
    p_test = torch.sigmoid(forward1(X_test_with_intercept))
    lambda_test = torch.exp(forward2(X_test_with_intercept))
    y_pred_test = p_test * (1.0 + lambda_test)
    test_mse_hurdle = torch.mean((Y_test.reshape([-1, 1]) - y_pred_test)**2).item()

print("\nv. Train MSE and Test MSE:")
print(f"Train MSE: {train_mse_hurdle:.4f}")
print(f"Test MSE: {test_mse_hurdle:.4f}")

# AIC 계산
with torch.no_grad():
    uhat1_train = forward1(X_train_with_intercept)
    uhat2_train = forward2(X_train_with_intercept)
    phat = torch.sigmoid(uhat1_train)
    lambdahat = torch.exp(uhat2_train)
    y_train_reshaped = Y_train.reshape([-1, 1])
    
    log_likelihood = torch.sum(
        torch.log(1 - phat + 1e-8) * (y_train_reshaped < 0.5) +
        (y_train_reshaped > 0.5) * (
            torch.log(phat + 1e-8)
            - lambdahat
            + (y_train_reshaped - 1) * uhat2_train
            - torch.lgamma(torch.maximum(y_train_reshaped, torch.tensor(1.0)))
        )
    ).item()
    
    aic_hurdle = -2 * log_likelihood + 2 * 14

print(f"Train AIC: {aic_hurdle:.4f}")

# Problem 2 학습 곡선
plt.figure(figsize=(8, 4))
plt.plot(history_hurdle)
plt.title('Problem 2: Hurdle Poisson Regression Learning Curve')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.show()

# =============================================================================
# 모델 비교 결과
# =============================================================================
print("\n=== Model Comparison Results ===")
print(f"Poisson - Train MSE: {train_mse_poisson:.4f}, Test MSE: {test_mse_poisson:.4f}, AIC: {aic_poisson:.4f}")
print(f"Hurdle - Train MSE: {train_mse_hurdle:.4f}, Test MSE: {test_mse_hurdle:.4f}, AIC: {aic_hurdle:.4f}")

print("\nvi. Test MSE 비교:")
print(f"Test MSE comparison: {'Hurdle Poisson model is better' if test_mse_hurdle < test_mse_poisson else 'Poisson model is better'}")
print(f"Poisson Test MSE: {test_mse_poisson:.4f}")
print(f"Hurdle Test MSE: {test_mse_hurdle:.4f}")

print("\nvii. Train AIC 비교:")
print(f"AIC comparison: {'Hurdle Poisson model is better (lower AIC)' if aic_hurdle < aic_poisson else 'Poisson model is better (lower AIC)'}")
print(f"Poisson AIC: {aic_poisson:.4f}")
print(f"Hurdle AIC: {aic_hurdle:.4f}")
