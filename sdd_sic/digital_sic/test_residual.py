# test_residual.py
import numpy as np
import torch
from PIL import Image
from utils import image_to_qpsk, qpsk_ser
from sdd_channel_model import simulate_rsi, iq_mixer_distortion, rapp_amplifier

# === Residual MLP 架構 ===
class ResidualSIC(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(input_size, 128),
            torch.nn.ReLU(),
            torch.nn.Linear(128, 128),
            torch.nn.ReLU(),
            torch.nn.Linear(128, 2)
        )

    def forward(self, x):
        return self.net(x)

# === 數位 SIC 應用函數 ===
def apply_residual_sic(y_rx, model_path, win_size=5):
    L = win_size
    y_rx_crop = y_rx[L:-L]

    # Sliding window 輸入
    def complex_to_real(x_complex):
        return np.concatenate([x_complex.real, x_complex.imag], axis=-1)

    inputs = []
    for i in range(L, len(y_rx) - L):
        win = y_rx[i - L : i + L + 1]
        inputs.append(complex_to_real(win))
    inputs = np.array(inputs, dtype=np.float32)

    # 模型載入
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    input_size = inputs.shape[1]
    model = ResidualSIC(input_size).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    with torch.no_grad():
        x_hat = model(torch.tensor(inputs).to(device)).cpu().numpy()

    # 輸出為 real + imag，組成複數向量
    x_hat_complex = x_hat[:, 0] + 1j * x_hat[:, 1]
    return x_hat_complex

# === 單次測試流程 ===
def run_once(image_path="data/0.jpg", model_path="digital_sic/saved_model_residual.pth", win_size=5, seed=42):
    np.random.seed(seed)
    img = Image.open(image_path).convert("L").resize((128, 128))
    img_np = np.array(img) / 255.0
    x_d = image_to_qpsk(img_np)

    # 真實 RSI 干擾
    y_rsi = rapp_amplifier(iq_mixer_distortion(simulate_rsi(x_d)))
    y_rx = x_d + y_rsi
    x_ref = x_d[win_size:-win_size]  # ground truth

    # 還原主訊號
    x_hat = apply_residual_sic(y_rx, model_path, win_size)

    # SER 評估
    ser_before = qpsk_ser(x_ref, y_rx[win_size:-win_size])
    ser_after = qpsk_ser(x_ref, x_hat)

    print("\n=== [Residual SIC Evaluation] ===")
    print(f"SER before SIC: {ser_before:.4f}")
    print(f"SER after  SIC: {ser_after:.4f}")

    return ser_before, ser_after

# === 多次平均 ===
def run_multiple(n=10):
    ser_b_list, ser_a_list = [], []
    for i in range(n):
        b, a = run_once(seed=42 + i)
        ser_b_list.append(b)
        ser_a_list.append(a)

    print("\n=== [Averaged over {} runs] ===".format(n))
    print(f"SER before SIC : {np.mean(ser_b_list)*100:.2f}% ± {np.std(ser_b_list)*100:.2f}%")
    print(f"SER after  SIC : {np.mean(ser_a_list)*100:.2f}% ± {np.std(ser_a_list)*100:.2f}%")

if __name__ == "__main__":
    run_multiple(n=10)
