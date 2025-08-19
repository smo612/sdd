# sweep.py - Sweep over SIC_ATTEN_DB at fixed SNR = 20 dB

import numpy as np
import matplotlib.pyplot as plt
import torch

import config
from sdd_channel_model import simulate_full_receive_signal
from digital_sic.train_residual import ResidualSIC
from digital_sic.dataset import RSIDataset, build_sliding_window
from utils import evaluate_ser

# Sweep 設定
SNR_DB = 20
SIC_ATTEN_LIST = [10, 20, 30, 40, 50]
SEEDS = range(42, 62)  # 共 20 組種子
WINDOW_SIZE = 5
INPUT_SIZE = 2 * (2 * WINDOW_SIZE + 1)  # QPSK 複數轉為 real+imag input

ser_before_all = []
ser_analog_all = []
ser_residual_all = []

# 載入訓練好的 Residual SIC 模型
model = ResidualSIC(input_size=INPUT_SIZE)
model.load_state_dict(torch.load("digital_sic/saved_model_residual.pth", map_location='cpu'))
model.eval()

# 執行每組 SIC_ATTEN_DB sweep
for sic_db in SIC_ATTEN_LIST:
    config.SIC_ATTEN_DB = sic_db

    ser_before_runs = []
    ser_analog_runs = []
    ser_residual_runs = []

    for seed in SEEDS:
        np.random.seed(seed)
        torch.manual_seed(seed)

        # 主訊號 (QPSK)
        x_d = np.random.choice([1+1j, 1-1j, -1+1j, -1-1j], size=5000)

        # 模擬接收訊號
        y_rx, y_main, y_rsi, y_rsi_removed = simulate_full_receive_signal(
            x_remote=x_d,
            x_self=x_d,
            snr_db=SNR_DB
        )

        # 計算三種 SER
        ser_before = evaluate_ser(x_d, y_main + y_rsi)
        ser_analog = evaluate_ser(x_d, y_main + y_rsi_removed)

        # 數位 SIC：轉為 dataset → tensor
        inputs, targets = build_sliding_window(y_main + y_rsi_removed, x_d, L=WINDOW_SIZE)
        dataset = RSIDataset(inputs, targets)
        inputs_tensor = torch.tensor(dataset.inputs, dtype=torch.float32)

        # 預測 + 還原複數
        with torch.no_grad():
            y_hat = model(inputs_tensor).numpy().view(np.complex64).flatten()
        ser_residual = evaluate_ser(x_d, y_hat)

        # 收集 SER 結果
        ser_before_runs.append(ser_before * 100)
        ser_analog_runs.append(ser_analog * 100)
        ser_residual_runs.append(ser_residual * 100)

    # 平均每組結果
    ser_before_all.append(np.mean(ser_before_runs))
    ser_analog_all.append(np.mean(ser_analog_runs))
    ser_residual_all.append(np.mean(ser_residual_runs))

# 畫圖
plt.figure(figsize=(8, 5))
plt.plot(SIC_ATTEN_LIST, ser_before_all, 'o--', label="Before SIC")
plt.plot(SIC_ATTEN_LIST, ser_analog_all, 's--', label="After Analog SIC")
plt.plot(SIC_ATTEN_LIST, ser_residual_all, 'd-', label="After Residual SIC")
plt.xlabel("Analog SIC Suppression (dB)")
plt.ylabel("Symbol Error Rate (%)")
plt.title("SER vs Analog SIC Suppression\n(SNR = 20 dB)")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("ser_vs_sic_attenuation.png")
plt.show()
