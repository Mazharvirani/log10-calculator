# train.py
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

x_train = np.linspace(1, 10, 10).reshape(-1, 1)
y_train = np.log10(x_train)
x_train_ln = np.log(x_train)

x_train_t = torch.tensor(x_train_ln, dtype=torch.float32)
y_train_t = torch.tensor(y_train, dtype=torch.float32)

class Log10Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(1, 1)

    def forward(self, x):
        return self.linear(x)

model = Log10Model()

criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

for epoch in range(3000):
    optimizer.zero_grad()
    loss = criterion(model(x_train_t), y_train_t)
    loss.backward()
    optimizer.step()

torch.save(model.state_dict(), "log_model_minimal.pth")
print("Model saved successfully")
