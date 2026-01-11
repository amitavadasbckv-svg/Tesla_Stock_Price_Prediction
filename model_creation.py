import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.preprocessing import StandardScaler

# Load dataset
df = pd.read_csv("TSLA.csv")
print(df.head())

df['Date'] = pd.to_datetime(df['Date'])
df.set_index('Date', inplace=True)


prices = df[['Adj Close']]

plt.figure(figsize=(12,5))
plt.plot(prices, label='Adj Close Price')
plt.title('Tesla Adjusted Closing Price')
plt.xlabel('Date')
plt.ylabel('Price (USD)')
plt.legend()
plt.show()

# Use Adj Close
prices = df['Adj Close']

df['log_return'] = np.log(df['Adj Close'] / df['Adj Close'].shift(1))
df.dropna(inplace=True)

scaler = StandardScaler()
returns_scaled = scaler.fit_transform(df[['log_return']])


def create_sequences(data, window_size=60):
    X, y = [], []
    for i in range(window_size, len(data)):
        X.append(data[i-window_size:i, 0])
        y.append(data[i, 0])
    return np.array(X), np.array(y)


X, y = create_sequences(returns_scaled)

split = int(0.8 * len(X))


X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

import torch


X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32)
y_test = torch.tensor(y_test, dtype=torch.float32)


# Add feature dimension
X_train = X_train.unsqueeze(-1)
X_test = X_test.unsqueeze(-1)

import torch.nn as nn


class SimpleRNNModel(nn.Module):
    def __init__(self, input_size=1, hidden_size=50, num_layers=1):
        super(SimpleRNNModel, self).__init__()
        self.rnn = nn.RNN(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)


    def forward(self, x):
        out, _ = self.rnn(x)
        out = out[:, -1, :]
        out = self.fc(out)
        return out

class LSTMModel(nn.Module):
    def __init__(self, input_size=1, hidden_size=50, num_layers=1):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)


    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        out = self.fc(out)
        return out
    
criterion = nn.HuberLoss()

from torch.optim import Adam


def train_model(model, X_train, y_train, epochs=30, lr=0.001):
    optimizer = Adam(model.parameters(), lr=lr)
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        output = model(X_train).squeeze()
        loss = criterion(output, y_train)
        loss.backward()
        optimizer.step()
        if (epoch+1) % 5 == 0:
            print(f"Epoch {epoch+1}/{epochs}, Loss: {loss.item():.6f}")

rnn_model = SimpleRNNModel()
lstm_model = LSTMModel()


train_model(rnn_model, X_train, y_train)
train_model(lstm_model, X_train, y_train)

def evaluate_model(model, X_test, y_test, scaler, last_train_price):
    model.eval()

    predicted_returns = []

    with torch.no_grad():
        for i in range(len(X_test)):
            input_seq = X_test[i].unsqueeze(0)  # (1, 60, 1)
            pred_scaled = model(input_seq).item()
            predicted_returns.append(pred_scaled)

    # Inverse scale returns
    predicted_returns = scaler.inverse_transform(
        np.array(predicted_returns).reshape(-1, 1)
    ).flatten()

    actual_returns = scaler.inverse_transform(
        y_test.numpy().reshape(-1, 1)
    ).flatten()

    # Convert returns → prices
    predicted_prices = []
    actual_prices = []

    price_pred = last_train_price
    price_actual = last_train_price

    for pr, ar in zip(predicted_returns, actual_returns):
        price_pred = price_pred * np.exp(pr)
        price_actual = price_actual * np.exp(ar)

        predicted_prices.append(price_pred)
        actual_prices.append(price_actual)

    return np.array(predicted_prices), np.array(actual_prices)

last_train_price = df['Adj Close'].iloc[split + 59]

rnn_preds, actual = evaluate_model(
    rnn_model, X_test, y_test, scaler, last_train_price
)

lstm_preds, _ = evaluate_model(
    lstm_model, X_test, y_test, scaler, last_train_price
)


plt.figure(figsize=(12,5))
plt.plot(actual, label="Actual Price")
plt.plot(rnn_preds, label="SimpleRNN Prediction")
plt.plot(lstm_preds, label="LSTM Prediction")
plt.legend()
plt.title("Tesla Stock Price Prediction Comparison")
plt.show()

from sklearn.metrics import mean_squared_error

rnn_mse = mean_squared_error(actual, rnn_preds)
lstm_mse = mean_squared_error(actual, lstm_preds)

print("SimpleRNN MSE:", rnn_mse)
print("LSTM MSE:", lstm_mse)
