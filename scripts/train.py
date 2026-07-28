"""Training pipeline using Prophet + ARIMA (auto-tuned) with real stock data."""
import sys
import logging
import warnings

sys.path.insert(0, ".")
logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
logging.getLogger("prophet").setLevel(logging.WARNING)
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import yfinance as yf
from pathlib import Path
from prophet import Prophet
from prophet.serialize import model_to_json
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    mean_absolute_percentage_error,
    r2_score,
)

TICKER = "PETR4.SA"
PERIOD = "2y"

print("=" * 60)
print(f"  MLOps {TICKER} — Training Pipeline (Prophet + ARIMA)")
print("=" * 60)

# === Step 1: Collect real data ===
print(f"\n[1/7] Downloading {TICKER} ({PERIOD})...")
df = yf.download(TICKER, period=PERIOD, progress=False)

if df.empty:
    print("  ERROR: No data returned. Try again later.")
    sys.exit(1)

if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)

Path("data").mkdir(exist_ok=True)
df.to_csv(f"data/{TICKER.replace('.', '_')}_raw.csv")
print(f"  {len(df)} rows | {df.index[0].date()} -> {df.index[-1].date()}")
print(f"  Price: R${df['Close'].min():.4f} — R${df['Close'].max():.4f}")

# === Step 2: Train/Test Split ===
print("\n[2/7] Splitting data (80/20)...")
split_idx = int(len(df) * 0.8)
train_df = df.iloc[:split_idx]
test_df = df.iloc[split_idx:]
print(f"  Train: {len(train_df)} | Test: {len(test_df)}")

# === Step 3: Grid Search ARIMA ===
print("\n[3/7] Grid Search ARIMA (best order by AIC)...")
best_aic = float("inf")
best_order = (1, 1, 1)
train_close = train_df["Close"].values

for p in range(0, 7):
    for d in range(0, 3):
        for q in range(0, 4):
            try:
                m = ARIMA(train_close, order=(p, d, q))
                r = m.fit()
                if r.aic < best_aic:
                    best_aic = r.aic
                    best_order = (p, d, q)
            except Exception:
                continue

print(f"  Best order: ARIMA{best_order} (AIC: {best_aic:.2f})")

# === Step 4: Train & Evaluate ARIMA ===
print(f"\n[4/7] Training ARIMA{best_order}...")
arima_model = ARIMA(train_close, order=best_order)
arima_fit = arima_model.fit()
arima_pred = arima_fit.forecast(steps=len(test_df))

y_true = test_df["Close"].values
min_len = min(len(y_true), len(arima_pred))
y_true_aligned = y_true[:min_len]
arima_pred_aligned = arima_pred[:min_len]

arima_rmse = float(np.sqrt(mean_squared_error(y_true_aligned, arima_pred_aligned)))
arima_mae = float(mean_absolute_error(y_true_aligned, arima_pred_aligned))
arima_mape = float(mean_absolute_percentage_error(y_true_aligned, arima_pred_aligned))
arima_r2 = float(r2_score(y_true_aligned, arima_pred_aligned))

print(f"  RMSE: {arima_rmse:.4f} | MAE: {arima_mae:.4f} | MAPE: {arima_mape:.2%} | R²: {arima_r2:.4f}")

# === Step 5: Train & Evaluate Prophet ===
print("\n[5/7] Training Prophet...")
prophet_df = pd.DataFrame({"ds": train_df.index, "y": train_df["Close"].values})

prophet_model = Prophet(
    weekly_seasonality=True,
    yearly_seasonality=False,
    daily_seasonality=False,
    changepoint_prior_scale=0.5,
    seasonality_mode="multiplicative",
)
prophet_model.fit(prophet_df)

future = prophet_model.make_future_dataframe(periods=len(test_df), freq="B")
forecast = prophet_model.predict(future)
prophet_pred = forecast["yhat"].values[-len(test_df):]
prophet_pred_aligned = prophet_pred[:min_len]

prophet_rmse = float(np.sqrt(mean_squared_error(y_true_aligned, prophet_pred_aligned)))
prophet_mae = float(mean_absolute_error(y_true_aligned, prophet_pred_aligned))
prophet_mape = float(mean_absolute_percentage_error(y_true_aligned, prophet_pred_aligned))
prophet_r2 = float(r2_score(y_true_aligned, prophet_pred_aligned))

print(f"  RMSE: {prophet_rmse:.4f} | MAE: {prophet_mae:.4f} | MAPE: {prophet_mape:.2%} | R²: {prophet_r2:.4f}")

# === Step 6: Model Comparison ===
print("\n[6/7] Model Comparison:")
print(f"\n  {'Model':<15} {'RMSE':<10} {'MAE':<10} {'MAPE':<10} {'R²':<10}")
print(f"  {'-'*55}")
print(f"  {'Prophet':<15} {prophet_rmse:<10.4f} {prophet_mae:<10.4f} {prophet_mape:<10.2%} {prophet_r2:<10.4f}")
print(f"  {f'ARIMA{best_order}':<15} {arima_rmse:<10.4f} {arima_mae:<10.4f} {arima_mape:<10.2%} {arima_r2:<10.4f}")

winner = "Prophet" if prophet_rmse < arima_rmse else f"ARIMA{best_order}"
print(f"\n  >>> Winner: {winner}")

# === Step 7: Save Artifacts ===
print("\n[7/7] Saving artifacts...")
MODELS_DIR = Path("models")
MODELS_DIR.mkdir(exist_ok=True)

# Save Prophet model
with open(MODELS_DIR / "prophet_petr4.json", "w") as f:
    f.write(model_to_json(prophet_model))

# Save metrics (use best model)
best_metrics = {
    "rmse": min(prophet_rmse, arima_rmse),
    "mae": min(prophet_mae, arima_mae),
    "mape": min(prophet_mape, arima_mape),
    "r2": max(prophet_r2, arima_r2),
}
np.savez(MODELS_DIR / "metrics.npz", **best_metrics)

# Save comparison
np.savez(
    MODELS_DIR / "comparison.npz",
    prophet_rmse=prophet_rmse,
    prophet_mae=prophet_mae,
    prophet_mape=prophet_mape,
    prophet_r2=prophet_r2,
    arima_rmse=arima_rmse,
    arima_mae=arima_mae,
    arima_mape=arima_mape,
    arima_r2=arima_r2,
    arima_order=np.array(best_order),
)

print(f"  Model:      {MODELS_DIR}/prophet_petr4.json")
print(f"  Metrics:    {MODELS_DIR}/metrics.npz")
print(f"  Comparison: {MODELS_DIR}/comparison.npz")

# === Forecast ===
print(f"\n  5-day forecast ({TICKER}):")

# Prophet forecast
future_5d = prophet_model.make_future_dataframe(periods=5, freq="B")
forecast_5d = prophet_model.predict(future_5d)
print(f"\n  Prophet:")
for _, row in forecast_5d.tail(5).iterrows():
    print(f"    {row['ds'].strftime('%Y-%m-%d')}: R${row['yhat']:.4f} [{row['yhat_lower']:.4f} — {row['yhat_upper']:.4f}]")

# ARIMA forecast (retrained on all data)
arima_full = ARIMA(df["Close"].values, order=best_order)
arima_full_fit = arima_full.fit()
arima_fc = arima_full_fit.forecast(steps=5)
dates_fc = pd.bdate_range(start=df.index[-1] + pd.Timedelta(days=1), periods=5)
print(f"\n  ARIMA{best_order}:")
for d, p in zip(dates_fc, arima_fc):
    print(f"    {d.strftime('%Y-%m-%d')}: R${p:.4f}")

print("\n" + "=" * 60)
print("  TRAINING COMPLETE!")
print("=" * 60)
