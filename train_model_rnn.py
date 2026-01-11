import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import joblib
from RNN_Model import SimpleRNNModel

from sklearn.preprocessing import StandardScaler

df = pd.read_csv("TSLA.csv")

df['Date'] = pd.to_datetime(df['Date'])
df.set_index('Date', inplace=True)

# Use Adj Close
prices = df['Adj Close']

df['log_return'] = np.log(df['Adj Close'] / df['Adj Close'].shift(1))
df.dropna(inplace=True)

scaler = StandardScaler()
returns_scaled = scaler.fit_transform(df[['log_return']])

joblib.dump(scaler, "scaler_rnn.pkl")

WINDOW_SIZE = 60

def create_sequences(data, window):
    X, y = [], []
    for i in range(window, len(data)):
        X.append(data[i-window:i])
        y.append(data[i])
    return np.array(X), np.array(y)

X, y = create_sequences(returns_scaled, WINDOW_SIZE)

split = int(0.8 * len(X))

X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

X_train = torch.tensor(X_train, dtype=torch.float32)
X_test  = torch.tensor(X_test, dtype=torch.float32)

y_train = torch.tensor(y_train, dtype=torch.float32).squeeze()
y_test  = torch.tensor(y_test, dtype=torch.float32).squeeze()

# Model
model = SimpleRNNModel()
criterion = nn.HuberLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

EPOCHS = 30

for epoch in range(EPOCHS):
    model.train()
    optimizer.zero_grad()

    output = model(X_train)
    loss = criterion(output, y_train)

    loss.backward()
    optimizer.step()

    if (epoch+1) % 5 == 0:
        print(f"Epoch {epoch+1}/{EPOCHS}, Loss: {loss.item():.6f}")


# Save model
torch.save(model.state_dict(), "rnnmodel_model.pth")
