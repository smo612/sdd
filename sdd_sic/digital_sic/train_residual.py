# train_residual.py
import torch
import torch.nn as nn
import torch.optim as optim
from digital_sic.dataset import generate_multi_seed_dataset, create_dataloader
import matplotlib.pyplot as plt
import os

# === 模型定義：Residual MLP ===
class ResidualSIC(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 2)  # 輸出 real + imag
        )

    def forward(self, x):
        return self.net(x)

# === 參數設定 ===
IMAGE_PATH = "data/0.jpg"
MODEL_PATH = "digital_sic/saved_model_residual.pth"
WIN_SIZE = 5
BATCH_SIZE = 128
EPOCHS = 50
LR = 1e-3
SEEDS = list(range(42, 52))

def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using device: {device}")
    print(f"[INFO] Training with seeds: {SEEDS}")

    dataset = generate_multi_seed_dataset(IMAGE_PATH, win_size=WIN_SIZE, seeds=SEEDS)
    dataloader = create_dataloader(dataset, batch_size=BATCH_SIZE)

    input_size = (2 * WIN_SIZE + 1) * 2
    model = ResidualSIC(input_size).to(device)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    criterion = nn.MSELoss()

    model.train()
    losses = []
    for epoch in range(EPOCHS):
        total_loss = 0.0
        for x, y in dataloader:
            x, y = x.to(device), y.to(device)

            pred = model(x)
            loss = criterion(pred, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * x.size(0)

        avg_loss = total_loss / len(dataset)
        losses.append(avg_loss)
        print(f"Epoch {epoch+1}/{EPOCHS} - Loss: {avg_loss:.6f}")

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    torch.save(model.state_dict(), MODEL_PATH)
    print(f"[INFO] Residual model saved to: {MODEL_PATH}")

    plt.plot(losses)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Residual SIC Training Loss")
    plt.grid()
    plt.show()

if __name__ == "__main__":
    train()
