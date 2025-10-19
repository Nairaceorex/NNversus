import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

# Load the CSV data
df = pd.read_csv("T_candles.csv")
df['Date'] = pd.to_datetime(df['Date'])  # parse date column
features = ['Open', 'High', 'Low', 'Close', 'Volume']

# Split into train and test sets (e.g., 80% train)
train_size = int(len(df) * 0.8)
train_df = df.iloc[:train_size]
test_df = df.iloc[train_size:]
print(f"Total records: {len(df)}, Train: {len(train_df)}, Test: {len(test_df)}")

# Scale features using Min-Max scaling (fit on training data only)
scaler = MinMaxScaler()
train_data = scaler.fit_transform(train_df[features].values)
test_data = scaler.transform(test_df[features].values)

# Create sequences of length 7 for training
window_size = 7
X_train, y_train = [], []
for i in range(len(train_data) - window_size):
    X_train.append(train_data[i:i + window_size])
    # target: close price at next time step (index i+7)
    y_train.append(train_data[i + window_size][3])  # index 3 = 'Close'
X_train = np.array(X_train, dtype=np.float32)
y_train = np.array(y_train, dtype=np.float32)

# Prepare test sequences similarly (using actual data for context up to each test point)
# We combine the end of train with test to ensure initial test windows have correct history
full_data = np.concatenate((train_data, test_data), axis=0)
X_test, y_test = [], []
for i in range(train_size - window_size, len(full_data) - window_size):
    X_test.append(full_data[i:i + window_size])
    y_test.append(full_data[i + window_size][3])  # actual close at that point
X_test = np.array(X_test, dtype=np.float32)
y_test = np.array(y_test, dtype=np.float32)

print("Shape of X_train:", X_train.shape, "y_train:", y_train.shape)
print("Shape of X_test:", X_test.shape, "y_test:", y_test.shape)

import torch
import torch.nn as nn
import math


# Positional Encoding module (sinusoidal, non-learnable):contentReference[oaicite:3]{index=3}
class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000, batch_first: bool = True):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        # Create matrix of [max_len x d_model] for positional values
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)  # column vector [max_len x 1]
        # Compute the sinusoidal frequencies for each dim (pair of sin/cos per pair of dimensions)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)  # even index dimensions
        pe[:, 1::2] = torch.cos(position * div_term)  # odd index dimensions
        # Reshape to (1, max_len, d_model) for batch_first, so that pe[:, :seq_len] can be added to input
        pe = pe.unsqueeze(0) if batch_first else pe.unsqueeze(1)
        self.register_buffer('pe', pe)  # buffer, not a parameter (no grad)
        self.batch_first = batch_first

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.batch_first:
            seq_len = x.size(1)
            # Add positional encoding to each sequence element
            x = x + self.pe[:, :seq_len, :]
        else:
            seq_len = x.size(0)
            x = x + self.pe[:seq_len, :, :]
        return self.dropout(x)


# Transformer-based time series model
class TimeSeriesTransformer(nn.Module):
    def __init__(self, input_dim=5, d_model=64, nhead=4, num_layers=5, dim_feedforward=128, dropout=0.1):
        super().__init__()
        self.input_dim = input_dim
        self.d_model = d_model
        # Linear embedding of input features
        self.feature_proj = nn.Linear(input_dim, d_model)
        # Positional encoding for sequences
        self.pos_encoder = PositionalEncoding(d_model, dropout=dropout, batch_first=True)
        # Transformer Encoder: stack of self-attention layers
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
                                                   dropout=dropout, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        # Final prediction layer
        self.fc_out = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (batch_size, seq_len, input_dim)
        x = self.feature_proj(x)  # -> (batch_size, seq_len, d_model)
        x = self.pos_encoder(x)  # add positional encodings
        x = self.transformer_encoder(x)  # -> (batch_size, seq_len, d_model)
        # Take the output corresponding to the last time step
        last_step = x[:, -1, :]  # shape (batch_size, d_model) for the last timestep
        out = self.fc_out(last_step)  # -> (batch_size, 1)
        return out


# Initialize model, loss function, and optimizer
model = TimeSeriesTransformer(input_dim=5, d_model=64, nhead=4, num_layers=2, dim_feedforward=128, dropout=0.1)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# Training loop
epochs = 100
batch_size = 32
train_losses = []
for epoch in range(1, epochs + 1):
    # Shuffle training data for each epoch
    permutation = np.random.permutation(len(X_train))
    epoch_loss = 0.0
    model.train()
    for i in range(0, len(X_train), batch_size):
        batch_idx = permutation[i:i + batch_size]
        X_batch = torch.from_numpy(X_train[batch_idx])
        y_batch = torch.from_numpy(y_train[batch_idx]).unsqueeze(1)
        optimizer.zero_grad()
        output = model(X_batch)
        loss = criterion(output, y_batch)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item() * len(X_batch)
    epoch_loss /= len(X_train)
    train_losses.append(epoch_loss)
    if epoch % 10 == 0 or epoch == 1:
        print(f"Epoch {epoch}/{epochs}, Training Loss: {epoch_loss:.6f}")

# Plot training loss vs epochs
import matplotlib.pyplot as plt

plt.figure(figsize=(6, 4))
plt.plot(range(1, epochs + 1), train_losses, marker='o')
plt.title("Training Loss vs Epochs")
plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.grid(True)
plt.tight_layout()
plt.show()
# (The loss curve typically shows the loss decreasing over epochs)
# Save the trained model weights
torch.save(model.state_dict(), "model_weights.pth")
print("Model weights saved.")

# Example: load the weights into a new model (with same architecture)
model2 = TimeSeriesTransformer(input_dim=5, d_model=64, nhead=4, num_layers=2, dim_feedforward=128, dropout=0.1)
model2.load_state_dict(torch.load("model_weights.pth"))
model2.eval()
print("Model weights loaded into new model instance.")
# Prepare model for evaluation
model.eval()
X_test_tensor = torch.from_numpy(X_test)
with torch.no_grad():
    pred_test_scaled = model(X_test_tensor).numpy().squeeze()  # predicted closes in scaled form

# Inverse transform the scaled predictions and actual values back to original scale
# scaler.data_min_ and data_max_ store the min and max for each feature from training data
close_index = 3  # index of 'Close' in our features
close_min, close_max = scaler.data_min_[close_index], scaler.data_max_[close_index]
pred_test = pred_test_scaled * (close_max - close_min) + close_min  # invert scaling for close
actual_test = y_test * (close_max - close_min) + close_min

# Calculate evaluation metrics on test set
mse = np.mean((pred_test - actual_test) ** 2)
rmse = np.sqrt(mse)
mae = np.mean(np.abs(pred_test - actual_test))
mape = np.mean(np.abs((pred_test - actual_test) / actual_test)) * 100  # percentage
print(f"Test RMSE: {rmse:.3f}")
print(f"Test MAE: {mae:.3f}")
print(f"Test MAPE: {mape:.2f}%")
# Plot actual vs predicted close price on the test set
plt.figure(figsize=(6, 4))
plt.plot(test_df['Date'], actual_test, label='Actual Close')
plt.plot(test_df['Date'], pred_test, label='Predicted Close', linestyle='--')
plt.title("Actual vs Predicted Close Price (Test Set)")
plt.xlabel("Date")
plt.ylabel("Close Price")
plt.legend()
plt.tight_layout()
plt.show()

# Calculate residual errors for test set
errors = actual_test - pred_test
# Plot residual errors over time
plt.figure(figsize=(6, 3))
plt.plot(test_df['Date'], errors, label='Error (Actual - Predicted)')
plt.axhline(0, color='red', linestyle='--')
plt.title("Prediction Error over Time (Test Set)")
plt.xlabel("Date")
plt.ylabel("Error")
plt.legend()
plt.tight_layout()
plt.show()

# Plot distribution of errors (histogram)
plt.figure(figsize=(5, 3))
plt.hist(errors, bins=30, color='purple', edgecolor='black')
plt.title("Distribution of Prediction Errors")
plt.xlabel("Error (Actual - Predicted)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()
# Prepare to forecast 7 days beyond the last date in the dataset
model.eval()
last_date = df['Date'].iloc[-1]
last_close_actual = df['Close'].iloc[-1]
const_volume_actual = df['Volume'].iloc[-1]

# Start with the last 7 actual days as the initial window (actual values)
window_actual = pd.concat(
    [train_df[features].iloc[-window_size:], test_df[features]],
    ignore_index=True
)
window_actual = window_actual.values[-window_size:]  # shape (7,5) actual values for last 7 days


future_dates = []
future_preds = []
current_window_actual = window_actual.copy()

for step in range(7):
    # Scale the current window to feed into model
    current_window_scaled = scaler.transform(current_window_actual)
    X_window = torch.tensor(current_window_scaled, dtype=torch.float32).unsqueeze(0)  # shape (1,7,5)
    with torch.no_grad():
        pred_close_scaled = model(X_window).item()
    # Invert scaling to get predicted close in original scale
    pred_close_actual = pred_close_scaled * (close_max - close_min) + close_min
    # Determine the date for the predicted day (skip weekends if any)
    next_date = last_date + pd.Timedelta(days=1)
    while next_date.weekday() >= 5:  # if Saturday(5) or Sunday(6), skip to Monday
        next_date += pd.Timedelta(days=1)
    future_dates.append(next_date)
    future_preds.append(pred_close_actual)
    # Prepare the feature set for the new predicted day (actual values):
    new_open = last_close_actual  # assume open=previous close
    new_high = last_close_actual  # assume high=previous close
    new_low = last_close_actual  # assume low=previous close
    new_vol = const_volume_actual  # assume volume constant
    new_close = pred_close_actual  # predicted close
    new_day = [new_open, new_high, new_low, new_close, new_vol]
    # Update window: drop oldest day, add new day
    current_window_actual = np.vstack([current_window_actual[1:], new_day])
    # Update references for next iteration
    last_date = next_date
    last_close_actual = new_close

# Convert future_dates and future_preds into arrays for plotting
future_dates = pd.to_datetime(future_dates)
future_preds = np.array(future_preds)
print("Future 7 dates:", future_dates.strftime("%Y-%m-%d").tolist())
print("Predicted Close for next 7 days:", np.round(future_preds, 2))
# Combine actual and predicted data for plotting
plt.figure(figsize=(8, 4))
# Plot actual close price history (train+test)
plt.plot(df['Date'], df['Close'], label='Actual Close', color='blue')
# Plot model predictions on the test period
plt.plot(test_df['Date'], pred_test, label='Predicted (Test)', color='orange', linestyle='--')
# Plot forecasted future close prices
plt.plot(future_dates, future_preds, label='Forecast (Next 7 days)', color='green', linestyle='--')
# Mark the last actual date for reference
plt.axvline(df['Date'].iloc[-1], color='gray', linestyle=':')
plt.title("Actual vs Predicted and 7-Day Forecast")
plt.xlabel("Date")
plt.ylabel("Close Price")
plt.legend()
plt.tight_layout()
plt.show()
