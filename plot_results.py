#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Plot training curves, test Actual vs Predicted, and 7-day forecast.
Reads CSVs produced by lstm_forecast.py and saves PNGs into the same out-dir.

Usage:
    python plot_results.py --out-dir runs/lstm_run
"""
import os
import argparse
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams.update({
    'figure.figsize': (10, 5),
    'axes.grid': True,
    'axes.titlesize': 12,
    'axes.labelsize': 10,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
})


def savefig(path):
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved -> {path}")


def plot_loss(out_dir):
    path = os.path.join(out_dir, 'training_log.csv')
    if not os.path.exists(path):
        print(f"[WARN] Not found: {path}")
        return
    df = pd.read_csv(path)
    plt.figure()
    plt.plot(df['epoch'], df['train_mse'], label='Train MSE')
    plt.plot(df['epoch'], df['val_mse'], label='Val MSE')
    plt.xlabel('Epoch')
    plt.ylabel('MSE')
    plt.title('Training vs Validation MSE')
    plt.legend()
    savefig(os.path.join(out_dir, 'loss_curve.png'))


def plot_test(out_dir):
    path = os.path.join(out_dir, 'test_predictions.csv')
    if not os.path.exists(path):
        print(f"[WARN] Not found: {path}")
        return
    df = pd.read_csv(path, parse_dates=['Date'])
    df = df.sort_values('Date')
    plt.figure()
    plt.plot(df['Date'], df['Actual'], label='Actual')
    plt.plot(df['Date'], df['Predicted'], label='Predicted')
    plt.xlabel('Date')
    plt.ylabel('Price')
    plt.title('Test: Actual vs Predicted')
    plt.legend()
    plt.xticks(rotation=20)
    savefig(os.path.join(out_dir, 'test_actual_vs_pred.png'))


def plot_forecast(out_dir):
    fpath = os.path.join(out_dir, 'forecast_7day.csv')
    tpath = os.path.join(out_dir, 'test_predictions.csv')
    if not os.path.exists(fpath):
        print(f"[WARN] Not found: {fpath}")
        return
    fdf = pd.read_csv(fpath, parse_dates=['Date'])
    plt.figure()
    # If we have test tail for context, plot last N points
    tail_n = 50
    if os.path.exists(tpath):
        tdf = pd.read_csv(tpath, parse_dates=['Date']).sort_values('Date')
        ttail = tdf.tail(tail_n)
        plt.plot(ttail['Date'], ttail['Actual'], label='Actual (tail)')
        plt.plot(ttail['Date'], ttail['Predicted'], label='Predicted (tail)')
    plt.plot(fdf['Date'], fdf['Predicted'], marker='o', label='Forecast (7d)')
    plt.xlabel('Date')
    plt.ylabel('Price')
    plt.title('7-Day Forecast (with recent context)')
    plt.legend()
    plt.xticks(rotation=20)
    savefig(os.path.join(out_dir, 'forecast_7day.png'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', type=str, required=True)
    args = ap.parse_args()

    out_dir = args.out_dir
    plot_loss(out_dir)
    plot_test(out_dir)
    plot_forecast(out_dir)

if __name__ == '__main__':
    main()
