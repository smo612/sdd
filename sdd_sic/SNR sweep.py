# main_sweep_snr.py

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import torch

from utils import image_to_qpsk, qpsk_ser
from sdd_channel_model import simulate_full_receive_signal
from digital_sic.train_residual import ResidualSIC


# === 路徑與參數 ===
IMAGE_PATH = "data/0.jpg"
MODEL_PATH = "digital_sic/saved_model_residual.pth"
WIN_SIZE = 5
SEEDS = range(42, 62)  # 多個種子平均以避免偶然

# === Residual SIC 函數 ===
def apply_residual_sic(y_rx, model_path, win_size=5):
    L = win_size
    y_rx_crop = y_rx[L:-L]

    def complex_to_real(x_complex):
        return np.concatenate([x_complex.real, x_complex.imag], axis=-1)

    inputs = []
    for i in range(L, len(y_rx) - L):
        win = y_rx[i - L : i + L + 1]
        inputs.append(complex_to_real(win))
    inputs = np.array(inputs, dtype=np.float32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    input_size = inputs.shape[1]
    model = ResidualSIC(input_size).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    with torch.no_grad():
        x_hat = model(torch.tensor(inputs).to(device)).cpu().numpy()

    return x_hat[:, 0] + 1j * x_hat[:, 1]

# === SNR Sweep 實驗 ===
def sweep_snr(snr_list=[5, 10, 15, 20, 25, 30]):
    ser_before_list = []
    ser_main_list = []
    ser_clean_list = []

    for snr_db in snr_list:
        ser_b, ser_m, ser_c = [], [], []

        for seed in SEEDS:
            np.random.seed(seed)

            # 圖片轉 QPSK
            img = Image.open(IMAGE_PATH).convert("L").resize((128, 128))
            img_np = np.array(img) / 255.0
            x_d = image_to_qpsk(img_np)
            x_ref = x_d[WIN_SIZE:-WIN_SIZE]

            # 模擬 RSI + 類比 SIC + 加噪
            y_rx, y_main, y_rsi, _ = simulate_full_receive_signal(
                x_remote=x_d, x_self=x_d, snr_db=snr_db
            )
            y_rx_crop = y_rx[WIN_SIZE:-WIN_SIZE]
            y_main_crop = y_main[WIN_SIZE:-WIN_SIZE]
            x_hat = apply_residual_sic(y_rx, MODEL_PATH, WIN_SIZE)

            # SER 計算
            ser_b.append(qpsk_ser(x_ref, y_rx_crop))
            ser_m.append(qpsk_ser(x_ref, y_main_crop))
            ser_c.append(qpsk_ser(x_ref, x_hat))

        ser_before_list.append(np.mean(ser_b))
        ser_main_list.append(np.mean(ser_m))
        ser_clean_list.append(np.mean(ser_c))

    # 繪圖
    plt.figure(figsize=(8,5))
    plt.plot(snr_list, np.array(ser_before_list)*100, 'o--', label="Before SIC")
    plt.plot(snr_list, np.array(ser_main_list)*100, 's--', label="After Analog SIC")
    plt.plot(snr_list, np.array(ser_clean_list)*100, 'd-',  label="After Residual SIC")
    plt.xlabel("SNR (dB)")
    plt.ylabel("Symbol Error Rate (%)")
    plt.title("SER vs SNR (Residual SIC)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

# === 主程式入口 ===
if __name__ == "__main__":
    sweep_snr(snr_list=[5, 10, 15, 20, 25, 30])
