#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LSTM Experiments + Baselines for Time-Series Forecasting (CUDA-ready)
====================================================================
- Гиперпараметры: Optuna (если доступна) или Random Search
  seq_len∈{20,30,45,60}, hidden_size∈{64,128}, num_layers∈{1,2,3}, dropout∈{0.1,0.2,0.3},
  lr∈{1e-3,5e-4,2e-3}, batch_size∈{32,64}
- Стратегии multi-step: recursive | direct7 (голова выдаёт вектор из 7 шагов)
- Walk-forward backtesting: --cv-folds N
- Бейзлайны: Naive, SeasonalNaive(7), Drift, ARIMA(1,1,1) (если доступен statsmodels)
- Функции потерь: mse | mae | huber (SmoothL1)
- Масштаб цели: price | delta | logret (с обратной трансформацией)
- Признаки: календарные (dow/dom/eom), EMA/RSI/ATR/BBands + ваши add-cols/lags/ma
- Скейлеры: standard | robust
- Оптимизация: ReduceLROnPlateau (кросс-версийная обёртка), gradient clipping
- Надёжность: MC-dropout (—mc-samples>0) — процентильные интервалы на прогноз

Выходные файлы в --out-dir:
  compare.csv, cv_scores.csv, best_config.json,
  best_test_predictions.csv, best_forecast_7day.csv,
  (если mc-samples>0) best_forecast_7day_pi.csv с p05/p50/p95

Пример:
python main.py \
  --csv T_candles.csv --date-col Date --value-col Close \
  --add-cols Open,High,Low,Volume --lags 1,3,5,10 --ma 7,14 \
  --strategy direct7 --search optuna --n-trials 25 --cv-folds 3 \
  --loss huber --target-scale logret --scaler robust \
  --mc-samples 50 --out-dir runs/exp1
"""

import os, math, json, time, argparse, warnings, random
from dataclasses import dataclass, asdict
from typing import List, Tuple, Dict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

warnings.filterwarnings("ignore", category=UserWarning)

# ------------------------------- Utils -------------------------------------

def set_seed(seed: int = 42):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def ensure_out_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True); return path


def parse_int_list(s: str | None) -> List[int]:
    if not s: return []
    return sorted(list({int(x) for x in s.replace(' ','').split(',') if x}))


def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def make_plateau_scheduler(opt):
    """Кросс-версийная обёртка ReduceLROnPlateau (безопасно для старых PyTorch)."""
    try:
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode='min', factor=0.5, patience=5, verbose=False
        )
    except TypeError:
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode='min', factor=0.5, patience=5
        )

# ------------------------------ Features -----------------------------------

def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()

def rsi(series: pd.Series, window: int = 14) -> pd.Series:
    diff = series.diff()
    up, down = diff.clip(lower=0), -diff.clip(upper=0)
    roll_up = up.rolling(window).mean()
    roll_down = down.rolling(window).mean()
    rs = roll_up / (roll_down + 1e-12)
    return 100 - (100 / (1 + rs))

def true_range(df: pd.DataFrame) -> pd.Series:
    prev_close = df['Close'].shift(1)
    tr = pd.concat([
        df['High'] - df['Low'],
        (df['High'] - prev_close).abs(),
        (df['Low'] - prev_close).abs()
    ], axis=1).max(axis=1)
    return tr

def atr(df: pd.DataFrame, window: int = 14) -> pd.Series:
    return true_range(df).rolling(window).mean()

def bbands(series: pd.Series, window: int = 20, k: float = 2.0) -> Tuple[pd.Series, pd.Series]:
    ma = series.rolling(window).mean()
    std = series.rolling(window).std()
    upper = ma + k * std
    lower = ma - k * std
    return upper, lower

# ------------------------------ Data ---------------------------------------
@dataclass
class Config:
    csv: str
    date_col: str = 'Date'
    value_col: str = 'Close'
    add_cols: List[str] = None
    lags: List[int] = None
    ma: List[int] = None
    seq_len: int = 30
    horizon: int = 7
    train_split: float = 0.7
    val_split: float = 0.15
    epochs: int = 40
    batch_size: int = 32
    lr: float = 1e-3
    num_layers: int = 2
    hidden_size: int = 64
    dropout: float = 0.1
    resample: str | None = 'D'
    clip_grad_norm: float = 1.0
    loss: str = 'mse'     # mse|mae|huber
    target_scale: str = 'price'  # price|delta|logret
    scaler: str = 'standard'     # standard|robust
    search: str = 'none'         # none|optuna|random
    n_trials: int = 15
    strategy: str = 'recursive'  # recursive|direct7
    cv_folds: int = 0            # 0 -> обычный сплит; >0 -> walk-forward
    mc_samples: int = 0          # MC-dropout passes for intervals (0 -> off)
    out_dir: str = 'runs/exp_' + time.strftime('%Y%m%d_%H%M%S')
    seed: int = 42


def load_df(cfg: Config) -> pd.DataFrame:
    df = pd.read_csv(cfg.csv)
    if cfg.date_col not in df.columns or cfg.value_col not in df.columns:
        raise ValueError('date/value columns not found')
    df[cfg.date_col] = pd.to_datetime(df[cfg.date_col], errors='coerce')
    df = df.sort_values(cfg.date_col).dropna(subset=[cfg.date_col, cfg.value_col])
    if cfg.resample:
        df = df.set_index(cfg.date_col).resample(cfg.resample).ffill().reset_index()
    return df


def build_feature_table(df: pd.DataFrame, cfg: Config) -> tuple[pd.DataFrame, pd.Series, dict, pd.Series]:
    keep = ['Date', cfg.value_col]
    if cfg.add_cols:
        for c in cfg.add_cols:
            if c in df.columns and c not in keep:
                keep.append(c)
    base = df[keep].copy().rename(columns={cfg.value_col: 'Value'})

    # Календарные
    base['dow'] = base['Date'].dt.weekday
    base['dom'] = base['Date'].dt.day
    base['eom'] = (base['Date'] + pd.offsets.MonthEnd(0)).dt.day == base['Date'].dt.day
    base['eom'] = base['eom'].astype(int)

    # Технические (если есть OHLC)
    if {'Open','High','Low','Close'}.issubset(df.columns):
        base['ema_7']  = ema(df['Close'], 7)
        base['ema_21'] = ema(df['Close'], 21)
        base['rsi_14'] = rsi(df['Close'], 14)
        base['atr_14'] = atr(df[['High','Low','Close']], 14)
        up, low = bbands(df['Close'], 20, 2.0)
        base['bb_up'] = up
        base['bb_lo'] = low

    # Лаги/МА по Value
    if cfg.lags:
        for k in cfg.lags:
            base[f'lag_{k}'] = base['Value'].shift(k)
    if cfg.ma:
        for w in cfg.ma:
            base[f'ma_{w}'] = base['Value'].rolling(w, min_periods=w).mean()

    # Target transform
    if cfg.target_scale == 'delta':
        y_series = base['Value'].diff()
    elif cfg.target_scale == 'logret':
        y_series = np.log(base['Value']).diff()
    else:
        y_series = base['Value']

    # Сборка X+Y и ОДНО общее dropna -> единый валидный индекс
    Z = base.drop(columns=['Date']).copy()
    Z['__y__'] = y_series
    Z = Z.dropna().reset_index(drop=False)  # сохраняем оригинальные индексы
    valid_idx = Z['index'].values

    X_df = Z.drop(columns=['index', '__y__'])
    y = Z['__y__'].reset_index(drop=True)
    dates_aligned = base.loc[valid_idx, 'Date'].reset_index(drop=True)

    meta = {'feat_cols': list(X_df.columns), 'target_scale': cfg.target_scale}
    return X_df, y, meta, dates_aligned


# ---------------------------- Datasets/Model --------------------------------
class SeqDS(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray, T: int, starts: np.ndarray):
        self.X = X.astype(np.float32)
        # пусть y будет 2D (N,1) — ок; важно правильно доставать скаляр
        self.y = y.astype(np.float32)
        self.T = int(T)
        self.starts = starts.astype(int)

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, i):
        s = int(self.starts[i])
        x = self.X[s:s+self.T]                     # (T, F)
        # корректно достаём скаляр из (N,1)
        y_scalar = self.y[s+self.T, 0].item()      # float
        y = np.array([y_scalar], dtype=np.float32) # (1,)
        return torch.from_numpy(x), torch.from_numpy(y)


class LSTMRec(nn.Module):
    def __init__(self, F: int, H: int, L: int, drop: float):
        super().__init__()
        self.lstm = nn.LSTM(F, H, L, batch_first=True, dropout=(drop if L>1 else 0.0))
        self.fc = nn.Linear(H, 1)
    def forward(self, x):
        out,_ = self.lstm(x)
        return self.fc(out[:,-1,:])

class LSTMDirect7(nn.Module):
    def __init__(self, F: int, H: int, L: int, drop: float):
        super().__init__()
        self.lstm = nn.LSTM(F, H, L, batch_first=True, dropout=(drop if L>1 else 0.0))
        self.fc = nn.Linear(H, 7)
    def forward(self, x):
        out,_ = self.lstm(x)
        return self.fc(out[:,-1,:])   # (B,7)


def make_loss(name: str):
    name = name.lower()
    if name == 'mae': return nn.L1Loss()
    if name == 'huber': return nn.SmoothL1Loss(beta=1.0)
    return nn.MSELoss()


def split_indices(N: int, T: int, train_frac: float, val_frac: float):
    if T >= N:
        raise ValueError(f"seq_len T={T} must be < N={N}")
    train_end = int(N*train_frac); val_end = train_end + int(N*val_frac)
    starts = np.arange(0, N-T)
    t = starts + T
    return {
        'train': starts[t<train_end],
        'val':   starts[(t>=train_end)&(t<val_end)],
        'test':  starts[t>=val_end],
        'train_end': train_end, 'val_end': val_end
    }


def get_scalers(X: np.ndarray, y: np.ndarray, train_end: int, kind: str):
    if kind=='robust':
        sx, sy = RobustScaler().fit(X[:train_end]), RobustScaler().fit(y[:train_end])
    else:
        sx, sy = StandardScaler().fit(X[:train_end]), StandardScaler().fit(y[:train_end])
    return sx, sy


def data_loaders(Xn, yn, idx, T, bs, pin):
    ds_tr = SeqDS(Xn, yn, T, idx['train']); ds_va = SeqDS(Xn, yn, T, idx['val']); ds_te = SeqDS(Xn, yn, T, idx['test'])
    def col(batch):
        xs, ys = zip(*batch); return torch.stack(xs,0), torch.stack(ys,0)
    dl_tr = DataLoader(ds_tr, batch_size=bs, shuffle=True, pin_memory=pin, collate_fn=col)
    dl_va = DataLoader(ds_va, batch_size=bs, shuffle=False, pin_memory=pin, collate_fn=col)
    dl_te = DataLoader(ds_te, batch_size=bs, shuffle=False, pin_memory=pin, collate_fn=col)
    return dl_tr, dl_va, dl_te


def train_one(model, dl_tr, dl_va, device, loss_name, lr, epochs, clip, use_plateau=True):
    crit = make_loss(loss_name)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sch = make_plateau_scheduler(opt) if use_plateau else None
    best, best_state = float('inf'), None

    def _match_target(pred, yb):
        # yb: (B,1)  -> (B,1)  или (B,7) под прямую голову
        yb = yb.view(yb.size(0), -1)           # (B,1)
        if pred.dim() == 2 and pred.size(1) > 1:
            yb = yb.expand(-1, pred.size(1))   # (B,7)
        return yb

    for _ in range(epochs):
        model.train()
        for xb, yb in dl_tr:
            xb, yb = xb.to(device).float(), yb.to(device).float()
            opt.zero_grad(set_to_none=True)
            pred = model(xb)                   # (B,1) или (B,7)
            target = _match_target(pred, yb)
            loss = crit(pred, target)
            loss.backward()
            if clip:
                nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()

        # ---- val ----
        model.eval(); vtot=0; vn=0
        with torch.no_grad():
            for xb, yb in dl_va:
                xb, yb = xb.to(device).float(), yb.to(device).float()
                pr = model(xb)
                target = _match_target(pr, yb)
                vloss = crit(pr, target)
                vtot += vloss.item()*xb.size(0); vn += xb.size(0)
        vmean = vtot/max(vn,1)
        if sch:
            prev_lr = opt.param_groups[0]['lr']
            sch.step(vmean)
            if opt.param_groups[0]['lr'] < prev_lr:
                print(f"ReduceLROnPlateau: lr {prev_lr:.2e} -> {opt.param_groups[0]['lr']:.2e}")
        if vmean < best:
            best, best_state = vmean, {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    if best_state:
        model.load_state_dict(best_state)
    return model



def predict_recursive(model, Xn, yn, sx, sy, T, starts, device):
    preds=[]; trues=[]
    if len(starts)>0:
        assert (starts.max()+T) < len(yn), "starts+T out of bounds (recursive)"
    model.eval();
    with torch.no_grad():
        for s in starts:
            win = torch.from_numpy(Xn[s:s+T]).unsqueeze(0).to(device).float()
            yhat_n = model(win)  # (1,1)
            preds.append(float(sy.inverse_transform(yhat_n.cpu().numpy())[0,0]))
            trues.append(float(sy.inverse_transform(yn[s+T:s+T+1].reshape(-1,1))[0,0]))
    return np.array(trues), np.array(preds)


def predict_direct7(model, Xn, yn, sx, sy, T, starts, device):
    preds=[]; trues=[]
    if len(starts)>0:
        assert (starts.max()+T) < len(yn), "starts+T out of bounds (direct7)"
    model.eval();
    with torch.no_grad():
        for s in starts:
            win = torch.from_numpy(Xn[s:s+T]).unsqueeze(0).to(device).float()
            yhat = model(win)  # (1,7)
            yhat = sy.inverse_transform(yhat.cpu().numpy())
            preds.append(float(yhat[0,0]))
            trues.append(float(sy.inverse_transform(yn[s+T:s+T+1].reshape(-1,1))[0,0]))
    return np.array(trues), np.array(preds)

# ------------------------------ Baselines ----------------------------------

def baseline_naive(y):
    return y[:-1], y[1:]

def baseline_seasonal_naive(y, season=7):
    return y[season:], y[:-season]

def baseline_drift(y):
    n = len(y)-1
    t = np.arange(1, n+1)
    yhat = y[0] + t*(y[-1]-y[0])/max(n,1)
    return y[1:], yhat

def try_arima(y):
    try:
        from statsmodels.tsa.arima.model import ARIMA
        model = ARIMA(y, order=(1,1,1))
        res = model.fit()
        pred = res.predict(start=1, end=len(y)-1)
        return y[1:], np.array(pred)
    except Exception:
        return None

# ------------------------------ Search -------------------------------------

def sample_params(trial=None):
    def choose(name, options):
        if trial is not None:
            import optuna
            return trial.suggest_categorical(name, options)
        return random.choice(options)
    p = {
        'seq_len': choose('seq_len', [20,30,45,60]),
        'hidden_size': choose('hidden_size', [64,128]),
        'num_layers': choose('num_layers', [1,2,3]),
        'dropout': choose('dropout', [0.1,0.2,0.3]),
        'lr': choose('lr', [1e-3, 5e-4, 2e-3]),
        'batch_size': choose('batch_size', [32,64])
    }
    return p

# ------------------------------ Main ---------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', required=True)
    ap.add_argument('--date-col', default='Date')
    ap.add_argument('--value-col', default='Close')
    ap.add_argument('--add-cols', default='')
    ap.add_argument('--lags', default='1,3,5')
    ap.add_argument('--ma', default='7,14')
    ap.add_argument('--strategy', default='recursive', choices=['recursive','direct7'])
    ap.add_argument('--search', default='none', choices=['none','optuna','random'])
    ap.add_argument('--n-trials', type=int, default=15)
    ap.add_argument('--cv-folds', type=int, default=0)
    ap.add_argument('--loss', default='mse', choices=['mse','mae','huber'])
    ap.add_argument('--target-scale', default='price', choices=['price','delta','logret'])
    ap.add_argument('--scaler', default='standard', choices=['standard','robust'])
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--seq-len', type=int, default=30)
    ap.add_argument('--hidden-size', type=int, default=64)
    ap.add_argument('--num-layers', type=int, default=2)
    ap.add_argument('--dropout', type=float, default=0.1)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--horizon', type=int, default=7)
    ap.add_argument('--train-split', type=float, default=0.7)
    ap.add_argument('--val-split', type=float, default=0.15)
    ap.add_argument('--mc-samples', type=int, default=0)
    ap.add_argument('--out-dir', default='runs/exp_' + time.strftime('%Y%m%d_%H%M%S'))
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    cfg = Config(
        csv=args.csv, date_col=args.date_col, value_col=args.value_col,
        add_cols=[c for c in args.add_cols.replace(' ','').split(',') if c],
        lags=parse_int_list(args.lags), ma=parse_int_list(args.ma),
        strategy=args.strategy, search=args.search, n_trials=args.n_trials,
        loss=args.loss, target_scale=args.target_scale, scaler=args.scaler,
        epochs=args.epochs, seq_len=args.seq_len, hidden_size=args.hidden_size,
        num_layers=args.num_layers, dropout=args.dropout, lr=args.lr,
        batch_size=args.batch_size, horizon=args.horizon,
        train_split=args.train_split, val_split=args.val_split,
        mc_samples=args.mc_samples, out_dir=args.out_dir, seed=args.seed
    )

    set_seed(cfg.seed); out_dir = ensure_out_dir(cfg.out_dir)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('DEVICE:', device)

    df = load_df(cfg)
    X_df, y_series, meta, dates_aligned = build_feature_table(df, cfg)

    # numpy arrays
    X = X_df.values.astype(np.float64)
    y = y_series.values.reshape(-1,1).astype(np.float64)
    N = len(X)

    # первичный индекс и скейлеры (для случая search=='none')
    idx = split_indices(N, cfg.seq_len, cfg.train_split, cfg.val_split)
    sx, sy = get_scalers(X, y, idx['train_end'], cfg.scaler)
    Xn, yn = sx.transform(X).astype(np.float32), sy.transform(y).astype(np.float32)

    # -------- Hyperparam search --------
    def evaluate_params(p):
        # локальные индексы/скейлеры под КАЖДЫЙ набор гиперпараметров (важно для разных seq_len)
        local_idx = split_indices(N, p['seq_len'], cfg.train_split, cfg.val_split)
        local_sx, local_sy = get_scalers(X, y, local_idx['train_end'], cfg.scaler)
        Xn_loc = local_sx.transform(X).astype(np.float32)
        yn_loc = local_sy.transform(y).astype(np.float32)

        dl_tr, dl_va, _ = data_loaders(Xn_loc, yn_loc, local_idx, p['seq_len'], p['batch_size'], torch.cuda.is_available())
        F = Xn_loc.shape[1]
        model = (LSTMDirect7 if cfg.strategy=='direct7' else LSTMRec)(F, p['hidden_size'], p['num_layers'], p['dropout']).to(device)
        model = train_one(model, dl_tr, dl_va, device, cfg.loss, p['lr'], cfg.epochs, clip=1.0)
        y_true, y_pred = (predict_direct7 if cfg.strategy=='direct7' else predict_recursive)(
            model, Xn_loc, yn_loc, local_sx, local_sy, p['seq_len'], local_idx['val'], device
        )
        return rmse(y_true, y_pred), model

    best_p = {
        'seq_len': cfg.seq_len, 'hidden_size': cfg.hidden_size, 'num_layers': cfg.num_layers,
        'dropout': cfg.dropout, 'lr': cfg.lr, 'batch_size': cfg.batch_size
    }
    best_score, _ = float('inf'), None

    if cfg.search in ('optuna','random'):
        n_trials = max(1, cfg.n_trials)
        if cfg.search=='optuna':
            try:
                import optuna
                def objective(trial):
                    p = sample_params(trial)
                    score, _ = evaluate_params(p)
                    print('Trial params:', p, 'RMSE:', score)
                    return score
                study = optuna.create_study(direction='minimize')
                study.optimize(objective, n_trials=n_trials)
                print('Optuna best:', study.best_params, 'value:', study.best_value)
                best_p.update(study.best_params)
            except Exception as e:
                print('[WARN] Optuna недоступна, переключаюсь на Random Search:', e)
                cfg.search = 'random'
        if cfg.search=='random':
            for i in range(n_trials):
                p = sample_params()
                score, _ = evaluate_params(p)
                print(f'[RS] trial {i+1}/{n_trials}:', p, 'RMSE:', score)
                if score < best_score:
                    best_score, best_p = score, p

    print('Best params:', best_p)

    # 🔧 ПЕРЕСЧЁТ индексов и скейлеров ПОД ЛУЧШЕЕ ОКНО
    idx = split_indices(N, best_p['seq_len'], cfg.train_split, cfg.val_split)
    sx, sy = get_scalers(X, y, idx['train_end'], cfg.scaler)
    Xn = sx.transform(X).astype(np.float32)
    yn = sy.transform(y).astype(np.float32)

    # -------- Train final --------
    dl_tr, dl_va, dl_te = data_loaders(Xn, yn, idx, best_p['seq_len'], best_p['batch_size'], torch.cuda.is_available())
    F = Xn.shape[1]
    model = (LSTMDirect7 if cfg.strategy=='direct7' else LSTMRec)(F, best_p['hidden_size'], best_p['num_layers'], best_p['dropout']).to(device)
    model = train_one(model, dl_tr, dl_va, device, cfg.loss, best_p['lr'], cfg.epochs, clip=1.0)

    # -------- Test predictions (one-step) --------
    y_true, y_pred = (predict_direct7 if cfg.strategy=='direct7' else predict_recursive)(model, Xn, yn, sx, sy, best_p['seq_len'], idx['test'], device)
    test_mse = mean_squared_error(y_true, y_pred); test_mae = mean_absolute_error(y_true, y_pred); test_rmse = rmse(y_true, y_pred)

    # Save predictions
    targets = idx['test'] + best_p['seq_len']
    dates = pd.to_datetime(dates_aligned)  # длина = N = len(X)
    test_dates = dates.iloc[targets]
    pd.DataFrame({'Date': test_dates.values, 'Actual': y_true, 'Predicted': y_pred}).to_csv(os.path.join(out_dir,'best_test_predictions.csv'), index=False)

    # -------- 7-day forecast --------
    last_T = Xn[-best_p['seq_len']:, :].astype(np.float32)
    seq = torch.from_numpy(last_T).unsqueeze(0).to(device)
    model.eval(); fut=[]
    with torch.no_grad():
        if cfg.strategy=='direct7':
            if cfg.mc_samples>0:
                preds = []
                for _ in range(cfg.mc_samples):
                    model.train()  # включает dropout
                    yhat = model(seq)  # (1,7)
                    preds.append(sy.inverse_transform(yhat.cpu().numpy()).flatten())
                preds = np.vstack(preds)
                p05, p50, p95 = np.percentile(preds, [5,50,95], axis=0)
                fut = p50.tolist()
                future_dates = pd.date_range(pd.to_datetime(df['Date'].iloc[-1]) + pd.Timedelta(days=1), periods=cfg.horizon, freq=cfg.resample or 'D')
                pd.DataFrame({'Date': future_dates, 'p05':p05, 'p50':p50, 'p95':p95}).to_csv(os.path.join(out_dir,'best_forecast_7day_pi.csv'), index=False)
            else:
                model.eval()
                yhat = model(seq)
                fut = sy.inverse_transform(yhat.cpu().numpy()).flatten().tolist()
        else:
            for _ in range(cfg.horizon):
                yhat = model(seq)  # (1,1)
                y_next = float(sy.inverse_transform(yhat.cpu().numpy()).item())
                fut.append(y_next)
                # обновим первый признак (Value) нормализованным предсказанием
                row = last_T[-1,:].copy()
                row[0] = sy.transform(np.array([[y_next]])).item()
                last_T = np.vstack([last_T[1:], row]).astype(np.float32)
                seq = torch.from_numpy(last_T).unsqueeze(0).to(device)

    future_dates = pd.date_range(pd.to_datetime(df['Date'].iloc[-1]) + pd.Timedelta(days=1), periods=cfg.horizon, freq=cfg.resample or 'D')
    pd.DataFrame({'Date': future_dates, 'Predicted': fut}).to_csv(os.path.join(out_dir,'best_forecast_7day.csv'), index=False)

    # -------- Backtesting --------
    cv_rows=[]
    if cfg.cv_folds>0:
        fold_size = (idx['val_end']-idx['train_end']) or max(10, int(0.1*N))
        start = idx['train_end']
        for k in range(cfg.cv_folds):
            tr_end = start + k*fold_size
            if tr_end + fold_size >= N: break
            sub_idx = split_indices(N, best_p['seq_len'], tr_end/N, (fold_size)/N)
            dl_tr, dl_va, dl_te = data_loaders(Xn, yn, sub_idx, best_p['seq_len'], best_p['batch_size'], torch.cuda.is_available())
            mdl = (LSTMDirect7 if cfg.strategy=='direct7' else LSTMRec)(F, best_p['hidden_size'], best_p['num_layers'], best_p['dropout']).to(device)
            mdl = train_one(mdl, dl_tr, dl_va, device, cfg.loss, best_p['lr'], max(10, cfg.epochs//2), clip=1.0)
            yt, yp = (predict_direct7 if cfg.strategy=='direct7' else predict_recursive)(mdl, Xn, yn, sx, sy, best_p['seq_len'], sub_idx['test'], device)
            cv_rows.append({'fold':k+1,'rmse':rmse(yt,yp),'mae':mean_absolute_error(yt,yp),'mse':mean_squared_error(yt,yp)})
        if cv_rows:
            pd.DataFrame(cv_rows).to_csv(os.path.join(out_dir,'cv_scores.csv'), index=False)

    # -------- Baselines --------
    comp_rows=[{'model':'LSTM_'+cfg.strategy,'rmse':test_rmse,'mae':test_mae,'mse':test_mse}]
    y_full = y.flatten()
    t,a = baseline_naive(y_full); comp_rows.append({'model':'Naive','rmse':rmse(t,a),'mae':mean_absolute_error(t,a),'mse':mean_squared_error(t,a)})
    if len(y_full)>14:
        t,a = baseline_seasonal_naive(y_full,7); comp_rows.append({'model':'SeasonalNaive(7)','rmse':rmse(t,a),'mae':mean_absolute_error(t,a),'mse':mean_squared_error(t,a)})
    t,a = baseline_drift(y_full); comp_rows.append({'model':'Drift','rmse':rmse(t,a),'mae':mean_absolute_error(t,a),'mse':mean_squared_error(t,a)})
    ar = try_arima(y_full)
    if ar:
        t,a = ar; comp_rows.append({'model':'ARIMA(1,1,1)','rmse':rmse(t,a),'mae':mean_absolute_error(t,a),'mse':mean_squared_error(t,a)})

    pd.DataFrame(comp_rows).to_csv(os.path.join(out_dir,'compare.csv'), index=False)

    with open(os.path.join(out_dir,'best_config.json'),'w',encoding='utf-8') as f:
        json.dump({'best_params':best_p,'cfg':asdict(cfg),'test_metrics':comp_rows[0]}, f, ensure_ascii=False, indent=2)

    print('Done. Files saved in', out_dir)

if __name__ == '__main__':
    main()
