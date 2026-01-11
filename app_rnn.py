import streamlit as st
import pandas as pd
import numpy as np
import torch
import joblib
import matplotlib.pyplot as plt
from RNN_Model import SimpleRNNModel

st.set_page_config(page_title="Tesla Stock Predictor", layout="centered")

st.title("🚗 Tesla Stock Price Prediction (Next Day)")
st.markdown("**Deep Learning | RNN | PyTorch**")

# -----------------------------
# Load Data
# -----------------------------
df = pd.read_csv("TSLA.csv")
df['Date'] = pd.to_datetime(df['Date'])
df.set_index('Date', inplace=True)

prices = df['Adj Close']

# -----------------------------
# Load Scaler & Model
# -----------------------------
scaler = joblib.load("scaler_rnn.pkl")

model = SimpleRNNModel()
model.load_state_dict(torch.load("rnnmodel_model.pth", map_location="cpu"))
model.eval()

# -----------------------------
# Plot Historical Prices
# -----------------------------
st.subheader("📊 Tesla Stock Price Trend")
fig, ax = plt.subplots()
ax.plot(prices, label="Adj Close Price")
ax.legend()
st.pyplot(fig)

# -----------------------------
# Prepare Log Returns (MUST match training)
# -----------------------------
df['log_return'] = np.log(df['Adj Close'] / df['Adj Close'].shift(1))
df.dropna(inplace=True)

returns = df[['log_return']].values
returns_scaled = scaler.transform(returns)

# -----------------------------
# Rolling Window (60 days)
# -----------------------------
WINDOW = 60
last_returns = returns_scaled[-WINDOW:]        # shape: (60, 1)
last_price = df['Adj Close'].iloc[-1]

# -----------------------------
# Prediction
# -----------------------------
future_days = 10
predicted_prices = []

if st.button("🔮 Predict Next 10 Days"):
    for day in range(future_days):

        # Convert to tensor ONLY here
        input_tensor = torch.tensor(
            last_returns,
            dtype=torch.float32
        ).unsqueeze(0)  # (1, 60, 1)

        with torch.no_grad():
            pred_scaled_return = model(input_tensor).item()

        # Inverse scale
        pred_return = scaler.inverse_transform(
            np.array([[pred_scaled_return]])
        )[0][0]

        # Convert return → price
        next_price = last_price * np.exp(pred_return)
        predicted_prices.append(next_price)

        # Update rolling window (KEEP 2D)
        last_returns = np.vstack([
            last_returns[1:],               # (59,1)
            [[pred_scaled_return]]          # (1,1)
        ])

        last_price = next_price

    # -----------------------------
    # Display Results
    # -----------------------------
    st.subheader("📈 10-Day Price Prediction")
    for i, price in enumerate(predicted_prices, 1):
        st.success(f"Day {i}: {price:.2f}")

    # -----------------------------
    # Plot Forecast
    # -----------------------------
    fig2, ax2 = plt.subplots()
    ax2.plot(prices[-60:], label="Last 60 Days", linewidth=2)
    ax2.plot(
        range(len(prices[-60:]), len(prices[-60:]) + future_days),
        predicted_prices,
        marker='o',
        label="Next 10 Days"
    )
    ax2.legend()
    st.pyplot(fig2)

# -----------------------------
# Show Dataset
# -----------------------------
with st.expander("📄 View Last 60 Records"):
    st.dataframe(df.tail(60))