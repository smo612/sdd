# main_residual_sdd.py

import numpy as np
from PIL import Image
import torch

from utils import image_to_qpsk, qpsk_ser
from sdd_channel_model import simulate_full_receive_signal, power
from digital_sic.train_residual import ResidualSIC

# === 模型與圖片設定 ===
IMAGE_PATH = "data/0.jpg"
MODEL_PATH = "digital_sic/saved_model_residual.pth"
WIN_SIZE = 5

# === Residual SIC 推論函數 ===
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

# === 單次測試流程（含三層）===
def run_once(seed=42):
    np.random.seed(seed)

    img = Image.open(IMAGE_PATH).convert("L").resize((128, 128))
    img_np = np.array(img) / 255.0
    x_d = image_to_qpsk(img_np)
    x_ref = x_d[WIN_SIZE:-WIN_SIZE]

    y_rx, y_main, y_rsi, y_rsi_removed = simulate_full_receive_signal(
        x_remote=x_d, x_self=x_d, snr_db=25
    )

    y_rx_crop = y_rx[WIN_SIZE:-WIN_SIZE]
    y_main_crop = y_main[WIN_SIZE:-WIN_SIZE]

    x_hat = apply_residual_sic(y_rx, MODEL_PATH, WIN_SIZE)

    ser_rx = qpsk_ser(x_ref, y_rx_crop)
    ser_main = qpsk_ser(x_ref, y_main_crop)
    ser_clean = qpsk_ser(x_ref, x_hat)

    rsi_power_before = power(y_rsi)
    rsi_power_after = power(y_rsi_removed)
    rsi_suppression_db = 10 * np.log10(rsi_power_before / rsi_power_after + 1e-12)

    print("\n================= [SDD Simulation Summary] =================")
    print(f"→ Simulation Parameters:")
    print(f"   - SNR                  : 20 dB")
    print(f"   - RSI Power (Before)   : {rsi_power_before:.4f}")
    print(f"   - RSI Power (After SIC): {rsi_power_after:.4f} (↓ {rsi_suppression_db:.2f} dB)")
    print()
    print(f"→ Symbol Error Rate (SER):")
    print(f"   - Before SIC           : {ser_rx * 100:.2f}%")
    print(f"   - After Analog SIC     : {ser_main * 100:.2f}%")
    print(f"   - After Residual SIC   : {ser_clean * 100:.2f}%")
    print("============================================================\n")

    return {
        "rsi_before": rsi_power_before,
        "rsi_after": rsi_power_after,
        "rsi_db": rsi_suppression_db,
        "ser_rx": ser_rx,
        "ser_main": ser_main,
        "ser_clean": ser_clean
    }

# === 多次平均測試結果輸出 ===
def run_multiple(n=20):
    results = [run_once(seed=42 + i) for i in range(n)]

    keys = results[0].keys()
    print("\n================= [Average over {} runs] =================".format(n))
    for key in keys:
        vals = [r[key] for r in results]
        mean = np.mean(vals)
        std = np.std(vals)

        if "ser" in key:
            label = {
                "ser_rx": "SER Before SIC",
                "ser_main": "SER After Analog SIC",
                "ser_clean": "SER After Residual SIC"
            }[key]
            print(f"→ {label:25s}: {mean * 100:.2f}% ± {std * 100:.2f}%\n")
        elif key == "rsi_db":
            print(f"→ RSI Suppression (dB)   : {mean:.2f} ± {std:.2f} dB\n")
        elif key == "rsi_before":
            print(f"→ RSI Power (Before SIC) : {mean:.4f} ± {std:.4f}\n")
        elif key == "rsi_after":
            print(f"→ RSI Power (After SIC)  : {mean:.4f} ± {std:.4f}\n")
    print("============================================================\n")

# === 執行主程式 ===
if __name__ == "__main__":
    run_multiple(n=20)