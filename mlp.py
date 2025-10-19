import numpy as np
import pandas as pd

# Чтение данных
df = pd.read_csv('T_candles.csv')
close_values = df['Close'].astype('float32').values  # массив значений Close

# Разделение на обучающую и тестовую выборки (например, 80/20)
N = len(close_values)
train_size = int(N * 0.8)
train_vals = close_values[:train_size]
test_vals = close_values[train_size:]

# Нормализация (Min-Max) на основе обучающей выборки
min_val = train_vals.min()
max_val = train_vals.max()
range_val = max_val - min_val
train_scaled = (train_vals - min_val) / range_val
# Для тестовых значений применяем те же min_val и max_val
# (При этом тестовые значения могут выйти за диапазон [0,1], если есть экстремумы вне обучающей выборки)
test_scaled = (test_vals - min_val) / range_val

# Параметры окон
window = 7  # длина окна (7 дней)

# Формирование обучающих примеров
X_train, y_train = [], []
for i in range(window, train_size):
    # вход - предыдущие 7 дней (нормированные)
    X_train.append(train_scaled[i-window:i])
    # целевой выход - значение на следующий день (нормированное)
    y_train.append(train_scaled[i])
X_train = np.array(X_train, dtype=np.float32)
y_train = np.array(y_train, dtype=np.float32).reshape(-1, 1)

# Формирование тестовых примеров
# Включаем примеры, где целевой день находится в тестовом сегменте
X_test, y_test_actual = [], []
for j in range(train_size, N):
    # вход - предыдущие 7 дней (нормированные по параметрам train)
    X_window = close_values[j-window:j]  # исходные значения за окно
    X_test.append((X_window - min_val) / range_val)
    # целевое значение (в оригинальном масштабе) для оценки качества
    y_test_actual.append(close_values[j])
X_test = np.array(X_test, dtype=np.float32)
y_test_actual = np.array(y_test_actual, dtype=np.float32).reshape(-1, 1)

print("Размер обучающей выборки:", X_train.shape, y_train.shape)
print("Размер тестовой выборки:", X_test.shape, y_test_actual.shape)

import torch
import torch.nn as nn

class MLP(nn.Module):
    def __init__(self, input_size=7):
        super(MLP, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(input_size, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1)  # выходной слой
        )
    def forward(self, x):
        return self.model(x)

# Подготовка тензоров данных для PyTorch
X_train_tensor = torch.from_numpy(X_train)
y_train_tensor = torch.from_numpy(y_train)
X_test_tensor = torch.from_numpy(X_test)

# Инициализация модели, критерия и оптимизатора
model = MLP(input_size=window)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# Обучение модели
epochs = 100
batch_size = 32
loss_history = []  # история значения функции потерь
for epoch in range(1, epochs+1):
    model.train()
    # Перемешиваем обучающие данные в начале каждой эпохи
    permutation = torch.randperm(X_train_tensor.size(0))
    X_train_shuffled = X_train_tensor[permutation]
    y_train_shuffled = y_train_tensor[permutation]
    epoch_loss = 0.0
    # Итерации по мини-батчам
    for i in range(0, X_train_shuffled.size(0), batch_size):
        X_batch = X_train_shuffled[i:i+batch_size]
        y_batch = y_train_shuffled[i:i+batch_size]
        optimizer.zero_grad()           # обнуляем градиенты
        output = model(X_batch)         # прямой проход
        loss = criterion(output, y_batch)  # вычисляем MSE_loss
        loss.backward()                # обратный проход (градиенты)
        optimizer.step()               # обновление весов
        epoch_loss += loss.item() * X_batch.size(0)
    # Средний loss за эпоху
    epoch_loss /= X_train_tensor.size(0)
    loss_history.append(epoch_loss)
    # Выводим прогресс каждые 10 эпох
    if epoch % 10 == 0 or epoch == epochs:
        print(f"Эпоха {epoch}/{epochs}, Loss: {epoch_loss:.6f}")

# Сохранение обученной модели на диск
torch.save(model.state_dict(), 'mlp_model.pth')
print("Весы модели сохранены в файл mlp_model.pth")

# Загрузка модели (например, в новом экземпляре модели)
loaded_model = MLP(input_size=window)
loaded_model.load_state_dict(torch.load('mlp_model.pth'))
loaded_model.eval()  # перевести в режим оценки
print("Модель успешно загружена из файла.")

# Предсказание на тестовой выборке
model.eval()
with torch.no_grad():
    pred_scaled = loaded_model(X_test_tensor)  # тензор предсказаний в масштабе [0,1]
pred_scaled = pred_scaled.numpy()
# Перевод предсказаний в оригинальный масштаб
pred_actual = pred_scaled * range_val + min_val
# Фактические значения на тесте (уже подготовлены в y_test_actual)
actual = y_test_actual  # (shape [n_test, 1])

# Вычисление метрик
pred_flat = pred_actual.flatten()
actual_flat = actual.flatten()
rmse = np.sqrt(np.mean((pred_flat - actual_flat)**2))
mae = np.mean(np.abs(pred_flat - actual_flat))
mape = np.mean(np.abs((pred_flat - actual_flat) / actual_flat)) * 100

print(f"Метрики на тестовой выборке:")
print(f"RMSE: {rmse:.2f}")
print(f"MAE:  {mae:.2f}")
print(f"MAPE: {mape:.2f}%")

# Итеративный прогноз на 7 дней вперёд
forecast_scaled = []  # список предсказаний в нормированном масштабе
# Последнее окно исходных данных (последние 7 фактических дней)
last_window = close_values[-window:]
# Нормируем это окно так же, как обучающиеся данные
window_vals = (last_window - min_val) / range_val

for step in range(7):
    # Подготовка тензора входных данных формы (1, window)
    input_tensor = torch.tensor(window_vals, dtype=torch.float32).unsqueeze(0)
    # Прогноз следующего значения
    model.eval()
    with torch.no_grad():
        pred_scaled_value = model(input_tensor).item()
    # Добавляем прогноз (нормированный) в список и обновляем окно
    forecast_scaled.append(pred_scaled_value)
    # Обновляем окно: убираем самое старое значение и добавляем новый прогноз
    window_vals = np.roll(window_vals, -1)
    window_vals[-1] = pred_scaled_value

# Переводим прогнозы в оригинальный масштаб
forecast_scaled = np.array(forecast_scaled)
forecast_actual = forecast_scaled * range_val + min_val

print("Прогноз на следующие 7 дней (цена Close):")
print(", ".join([f"{val:.1f}" for val in forecast_actual]))

import matplotlib.pyplot as plt

# 1. График функции потерь по эпохам
plt.figure(figsize=(6,4))
plt.plot(loss_history, label='Train Loss')
plt.title("MSE Loss по эпохам")
plt.xlabel("Эпоха")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.show()

# 2. Сравнение фактических и предсказанных значений (тестовая выборка)
plt.figure(figsize=(6,4))
plt.plot(actual_flat, label='Фактические (тест)')
plt.plot(pred_flat, label='Прогноз MLP')
plt.title("Прогноз vs Фактические значения (Тест)")
plt.xlabel("Наблюдение (день)")
plt.ylabel("Цена Close")
plt.legend()
plt.grid(True)
plt.show()

# 3. Ошибка прогноза на тесте во времени
errors = pred_flat - actual_flat  # разница прогноз - факт
plt.figure(figsize=(6,4))
plt.plot(errors, label='Ошибка прогноза')
plt.title("Ошибка прогноза во времени (Тест)")
plt.xlabel("Наблюдение (день)")
plt.ylabel("Ошибка (предсказание - факт)")
plt.axhline(0, color='black', linewidth=1)
plt.legend()
plt.grid(True)
plt.show()

# 4. Гистограмма ошибок
plt.figure(figsize=(6,4))
plt.hist(errors, bins=20, edgecolor='black')
plt.title("Распределение ошибок (Тест)")
plt.xlabel("Ошибка прогноза")
plt.ylabel("Частота")
plt.axvline(0, color='red', linestyle='--', linewidth=1)  # линия нулевой ошибки
plt.show()

# 5. Общий график: история + тест + прогноз 7 дней
plt.figure(figsize=(8,4))
# Последовательность индексов для оси X
train_idx = np.arange(train_size)                   # индексы обучающей выборки
test_idx = np.arange(train_size, N)                 # индексы тестовой выборки
forecast_idx = np.arange(N, N+7)                    # индексы прогнозных дней
# Построение линий
plt.plot(train_idx, close_values[:train_size], label='История (Train)', color='blue')
plt.plot(test_idx, close_values[train_size:], label='Фактические (Test)', color='orange')
plt.plot(forecast_idx, forecast_actual, label='Прогноз (7 дней)', color='red', linestyle='--')
plt.title("Полный ряд и прогноз на 7 дней вперед")
plt.xlabel("Индекс дня")
plt.ylabel("Цена Close")
plt.legend()
plt.grid(True)
plt.show()
