# dataset.py（Residual Learning 用版）
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from PIL import Image

from utils import image_to_qpsk
from sdd_channel_model import simulate_rsi, iq_mixer_distortion, rapp_amplifier

class RSIDataset(Dataset):
    def __init__(self, inputs, targets):
        self.inputs = torch.tensor(inputs, dtype=torch.float32)
        self.targets = torch.tensor(targets, dtype=torch.float32)

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        return self.inputs[idx], self.targets[idx]

def build_sliding_window(y_rx, x_target, L):
    inputs = []
    targets = []
    for i in range(L, len(y_rx) - L):
        win = y_rx[i - L : i + L + 1]
        x_real_imag = np.concatenate([win.real, win.imag])
        inputs.append(x_real_imag)
        targets.append([x_target[i].real, x_target[i].imag])
    return np.array(inputs), np.array(targets)

def generate_multi_seed_dataset(image_path, win_size=5, seeds=range(42, 52)):
    all_inputs, all_targets = [], []

    for seed in seeds:
        np.random.seed(seed)
        img = Image.open(image_path).convert("L").resize((128, 128))
        img_np = np.array(img) / 255.0
        x_d = image_to_qpsk(img_np)

        # 真實 RSI 干擾
        y_rsi_raw = simulate_rsi(x_d)
        y_rsi = rapp_amplifier(iq_mixer_distortion(y_rsi_raw))

        # 接收端訊號
        y_rx = x_d + y_rsi

        # Sliding window 配對（以 x_d 為目標）
        inputs, targets = build_sliding_window(y_rx, x_d, win_size)
        all_inputs.append(inputs)
        all_targets.append(targets)

    all_inputs = np.concatenate(all_inputs, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)
    return RSIDataset(all_inputs, all_targets)

def create_dataloader(dataset, batch_size=128):
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)
