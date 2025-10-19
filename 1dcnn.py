# 1dcnn_timeseries.py
# CNN (1D) прогноз Close по окнам из 7 дней (вход: OHLCV), PyTorch

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
from math import sqrt
import os

# --- Параметры ---
WINDOW = 7
EPOCHS = 80
BATCH_SIZE = 32
MODEL_PATH = "cnn_ts_model.pth"
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

# --- Загрузка и подготовка данных ---
df = pd.read_csv("T_candles.csv")
df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date").reset_index(drop=True)

feature_cols = ["Open", "High", "Low", "Close", "Volume"]
data = df[feature_cols].values.astype("float32")

# Масштабирование MinMax по train
n = len(data)
train_size = int(0.8 * n)
train_data = data[:train_size]
test_data  = data[train_size:]

scaler = MinMaxScaler()
train_scaled = scaler.fit_transform(train_data)
test_scaled  = scaler.transform(test_data)

# Сформируем скользящие окна по всей последовательности (на масштабированных данных)
full_scaled = np.vstack([train_scaled, test_scaled])
X, y = [], []
for i in range(len(full_scaled) - WINDOW):
    X.append(full_scaled[i:i+WINDOW])         # (7,5)
    y.append(full_scaled[i+WINDOW, 3])        # следующая 'Close' (scaled)
X = np.array(X, dtype=np.float32)             # (N-7, 7, 5)
y = np.array(y, dtype=np.float32)             # (N-7, )

# Разделение по сэмплам (а не по исходным дням!)
split = int(0.8 * len(X))
X_train, X_test = X[:split], X[split:]
y_train, y_test_scaled = y[:split], y[split:]

# Для дат целей: цель y[i] соответствует df['Date'][i+WINDOW]
date_y = df["Date"].iloc[WINDOW:].reset_index(drop=True)
date_test = date_y.iloc[split:].reset_index(drop=True)

# Тензоры PyTorch (формат для Conv1d: (batch, channels, length))
X_train_t = torch.tensor(X_train).permute(0, 2, 1).contiguous()  # (batch, 5, 7)
X_test_t  = torch.tensor(X_test ).permute(0, 2, 1).contiguous()
y_train_t = torch.tensor(y_train).unsqueeze(1).contiguous()      # (batch, 1)
y_test_scaled_t = torch.tensor(y_test_scaled).unsqueeze(1).contiguous()

train_loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=BATCH_SIZE, shuffle=True)

# --- Модель CNN1D ---
class CNNModel(nn.Module):
    def __init__(self, in_ch=5):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels=in_ch, out_channels=32, kernel_size=3)
        self.conv2 = nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3)
        self.dropout = nn.Dropout(0.1)
        self.pool = nn.AdaptiveAvgPool1d(output_size=1)
        self.fc = nn.Linear(64, 1)
    def forward(self, x):
        x = F.relu(self.conv1(x))        # -> (B,32,L-2=5)
        x = F.relu(self.conv2(x))        # -> (B,64,3)
        x = self.dropout(x)
        x = self.pool(x)                 # -> (B,64,1)
        x = x.view(x.size(0), -1)        # -> (B,64)
        out = self.fc(x)                 # -> (B,1) (scaled Close)
        return out

model = CNNModel(in_ch=5)

criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# --- Обучение (с сохранением весов) ---
train_losses = []

if not os.path.exists(MODEL_PATH):
    model.train()
    for epoch in range(1, EPOCHS + 1):
        epoch_loss = 0.0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * xb.size(0)
        epoch_loss /= len(train_loader.dataset)
        train_losses.append(epoch_loss)
        if epoch % 10 == 0 or epoch == 1 or epoch == EPOCHS:
            print(f"Epoch {epoch:3d}/{EPOCHS} | Loss: {epoch_loss:.6f}")
    torch.save(model.state_dict(), MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")
else:
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()
    print(f"Loaded model weights from {MODEL_PATH}")

# --- Оценка на тесте: предсказания и метрики в ИСХОДНОМ масштабе ---
model.eval()
with torch.no_grad():
    y_pred_scaled = model(X_test_t).squeeze(1).cpu().numpy()   # scaled close
y_test_scaled_np = y_test_scaled_t.squeeze(1).cpu().numpy()

# Инверсия масштаба для 'Close'
# Сконструируем матрицы с 5 колонками, где 4 колонки — 0, а 5-я — наши значения (scaled Close),
# затем обратная трансформация и возьмём столбец Close (индекс 3).
def inverse_close_from_scaled_close(scaled_close_vec):
    temp = np.zeros((len(scaled_close_vec), 5), dtype=np.float32)
    temp[:, 3] = scaled_close_vec
    unscaled = scaler.inverse_transform(temp)[:, 3]
    return unscaled

y_pred = inverse_close_from_scaled_close(y_pred_scaled)
y_true = inverse_close_from_scaled_close(y_test_scaled_np)

rmse = sqrt(np.mean((y_pred - y_true) ** 2))
mae  = np.mean(np.abs(y_pred - y_true))
mape = np.mean(np.abs((y_pred - y_true) / y_true)) * 100

print("\nМетрики на тестовой выборке (в исходном масштабе):")
print(f"RMSE: {rmse:.2f}")
print(f"MAE : {mae:.2f}")
print(f"MAPE: {mape:.2f}%")

# --- 7-дневный итеративный прогноз от последней даты CSV ---
# Возьмём последнее тестовое окно (в формате (5,7), т.к. модель ждёт channels-first)
last_window = X_test_t[-1].cpu().numpy()    # (5,7) scaled
current_window = last_window.copy()
forecast_scaled = []

with torch.no_grad():
    for step in range(7):
        input_tensor = torch.tensor(current_window, dtype=torch.float32).unsqueeze(0)  # (1,5,7) float32 (ВАЖНО!)
        next_close_scaled = model(input_tensor).item()
        forecast_scaled.append(next_close_scaled)
        # Формируем новые признаки: O=H=L=pred_close, V = предыдущий последний объём
        new_feat = np.array([next_close_scaled, next_close_scaled, next_close_scaled,
                             next_close_scaled, current_window[4, -1]], dtype=np.float32).reshape(5,1)
        # Сдвиг окна
        current_window = np.hstack([current_window[:, 1:], new_feat])

# Денормализация прогноза (в исходный масштаб Close)
forecast_close = inverse_close_from_scaled_close(np.array(forecast_scaled, dtype=np.float32))

# Даты для прогноза: 7 календарных дней после последней известной даты
last_date = df["Date"].iloc[-1]
future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=7, freq="D")

print("\nПрогноз на следующие 7 дней (Close):")
print(", ".join([f"{v:.1f}" for v in forecast_close]))

# --- Визуализация ---
plt.figure(figsize=(12, 8))

# (1) Loss по эпохам
plt.subplot(2, 3, 1)
if len(train_losses) > 0:
    plt.plot(range(1, len(train_losses) + 1), train_losses, label="Train Loss")
else:
    plt.plot([], [])
plt.title("MSE Loss по эпохам")
plt.xlabel("Эпоха")
plt.ylabel("Loss")
plt.grid(True)
plt.legend()

# (2) Факт vs Прогноз на тесте (в исходном масштабе)
plt.subplot(2, 3, 2)
plt.plot(date_test, y_true, label="Факт (Close)")
plt.plot(date_test, y_pred, label="Прогноз CNN (Close)", linestyle="--")
plt.title("Тест: Факт vs Прогноз")
plt.xlabel("Дата")
plt.ylabel("Close")
plt.grid(True)
plt.legend()
plt.xticks(rotation=45)

# (3) Ошибки во времени
residuals = y_pred - y_true
plt.subplot(2, 3, 3)
plt.plot(date_test, residuals, marker="o", linestyle="-", label="Ошибка")
plt.axhline(0, color="black", linestyle="--", linewidth=1)
plt.title("Ошибка прогноза во времени (тест)")
plt.xlabel("Дата")
plt.ylabel("Прогноз - Факт")
plt.grid(True)
plt.legend()
plt.xticks(rotation=45)

# (4) Гистограмма ошибок
plt.subplot(2, 3, 4)
plt.hist(residuals, bins=20, edgecolor="black")
plt.title("Распределение ошибок (тест)")
plt.xlabel("Ошибка")
plt.ylabel("Частота")
plt.axvline(0, color="red", linestyle="--", linewidth=1)

# (5) Общий график: история + тест + прогноз на 7 дней
plt.subplot(2, 1, 2)
plt.plot(df["Date"], df["Close"], label="История (Close)", color="C0")
plt.plot(date_test, y_pred, label="Прогноз (тест)", color="C1", linestyle="--")
plt.plot(future_dates, forecast_close, label="Прогноз 7 дней", color="C3", linestyle="--", marker="o")
plt.title("История, тест и 7-дневный прогноз (CNN)")
plt.xlabel("Дата")
plt.ylabel("Close")
plt.legend()
plt.grid(True)
plt.xticks(rotation=45)

plt.tight_layout()
plt.show()
