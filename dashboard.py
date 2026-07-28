"""Streamlit Dashboard for PETR4 Stock Price Prediction."""
import logging
import warnings

logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
logging.getLogger("prophet").setLevel(logging.WARNING)
warnings.filterwarnings("ignore")

import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
from pathlib import Path
from prophet import Prophet
from prophet.serialize import model_from_json, model_to_json

st.set_page_config(page_title="MLOps PETR4 — Prediction Dashboard", layout="wide")

MODELS_DIR = Path("models")
TICKER = "PETR4.SA"


@st.cache_resource
def load_prophet_model():
    """Load trained Prophet model."""
    model_path = MODELS_DIR / "prophet_petr4.json"
    if not model_path.exists():
        return None
    with open(model_path, "r") as f:
        return model_from_json(f.read())


@st.cache_data(ttl=3600)
def fetch_stock_data(ticker: str, period: str):
    """Fetch stock data from Yahoo Finance."""
    df = yf.download(ticker, period=period, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df


# === HEADER ===
st.title("📈 MLOps PETR4 — Stock Price Prediction")
st.markdown("**Modelo:** Prophet | **Baseline:** ARIMA | **Deploy:** AWS ECS Fargate")
st.divider()

# === SIDEBAR ===
st.sidebar.header("Configurações")
period = st.sidebar.selectbox("Período histórico", ["3mo", "6mo", "1y", "2y"], index=1)
days_ahead = st.sidebar.slider("Dias para prever", 1, 30, 7)

# === DADOS ===
with st.spinner("Carregando dados..."):
    df = fetch_stock_data(TICKER, period)

if df.empty:
    st.error("Não foi possível carregar dados. Yahoo Finance pode estar indisponível.")
    st.stop()

# === MÉTRICAS ATUAIS ===
col1, col2, col3, col4 = st.columns(4)
last_close = df["Close"].iloc[-1]
prev_close = df["Close"].iloc[-2]
change = last_close - prev_close
change_pct = (change / prev_close) * 100

col1.metric("Último Preço", f"R$ {last_close:.2f}", f"{change:+.2f} ({change_pct:+.2f}%)")
col2.metric("Máxima (período)", f"R$ {df['High'].max():.2f}")
col3.metric("Mínima (período)", f"R$ {df['Low'].min():.2f}")
col4.metric("Volume Médio", f"{df['Volume'].mean():,.0f}")

# === GRÁFICO HISTÓRICO ===
st.subheader("Histórico de Preços")
st.line_chart(df["Close"], use_container_width=True)

# === PREVISÃO ===
st.subheader(f"Previsão — Próximos {days_ahead} dias")

model = load_prophet_model()

if model is None:
    st.warning("Modelo não encontrado. Execute `python scripts/train.py` primeiro.")
else:
    # Generate forecast
    future = model.make_future_dataframe(periods=days_ahead, freq="B")
    forecast = model.predict(future)
    future_forecast = forecast.tail(days_ahead)

    # Plot forecast
    fig_data = pd.DataFrame({
        "Previsão": future_forecast["yhat"].values,
        "Limite Inferior": future_forecast["yhat_lower"].values,
        "Limite Superior": future_forecast["yhat_upper"].values,
    }, index=future_forecast["ds"])

    st.line_chart(fig_data, use_container_width=True)

    # Table
    st.dataframe(
        future_forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].rename(columns={
            "ds": "Data",
            "yhat": "Previsão (R$)",
            "yhat_lower": "Mínimo (R$)",
            "yhat_upper": "Máximo (R$)",
        }).set_index("Data").round(2),
        use_container_width=True,
    )

    # Métricas do modelo
    metrics_path = MODELS_DIR / "metrics.npz"
    if metrics_path.exists():
        m = np.load(metrics_path)
        st.subheader("Métricas do Modelo")
        mc1, mc2, mc3, mc4 = st.columns(4)
        mc1.metric("RMSE", f"{float(m['rmse']):.2f}")
        mc2.metric("MAE", f"{float(m['mae']):.2f}")
        mc3.metric("MAPE", f"{float(m['mape']):.2%}")
        mc4.metric("R²", f"{float(m['r2']):.4f}")

# === INFO ===
st.divider()
st.subheader("Sobre o Projeto")
st.markdown("""
- **Empresa:** Petrobras (PETR4.SA)
- **Algoritmo:** Prophet (Meta) — séries temporais com sazonalidade
- **Baseline:** ARIMA com grid search automático
- **API:** FastAPI em `http://localhost:8000/docs`
- **Deploy:** Docker + AWS ECS Fargate + Terraform
- **Monitoramento:** Drift detection (KS-test) + CloudWatch
""")

st.caption("MBA FIAP — Machine Learning Engineering | Prova Substitutiva Fase 5")
