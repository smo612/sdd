# utils.py

import numpy as np

def image_to_qpsk(img_2d):
    flat = (img_2d * 255).astype(np.uint8).flatten()
    bits = np.unpackbits(flat).reshape(-1, 2)
    mapping = {(0,0): 1+1j, (0,1): -1+1j, (1,0): 1-1j, (1,1): -1-1j}
    
    # 移除功率正規化，讓功率由通訊系統自然決定
    qpsk_symbols = np.array([mapping[tuple(b)] for b in bits])
    return qpsk_symbols

def power(x):
    return np.mean(np.abs(x) ** 2)

def qpsk_ser(original, received):
    ref_symbols = original / np.abs(original)   
    rx_symbols = received / np.abs(received)
    errors = np.sum(np.sign(np.real(ref_symbols)) != np.sign(np.real(rx_symbols))) \
           + np.sum(np.sign(np.imag(ref_symbols)) != np.sign(np.imag(rx_symbols)))
    total = 2 * len(ref_symbols)
    return errors / total

def simulate_rsi_channel(x_d, seed=42):
    np.random.seed(seed)
    n = len(x_d)

    # RSI channel: 隨機生成複數通道響應
    h_rsi = np.random.normal(0, 1, size=n) + 1j * np.random.normal(0, 1, size=n)
    # 這裡的程式碼在 sdd_channel_model.py 中已被取代，此函數已不再被使用
    out = np.convolve(x_d, h_rsi, mode='same')
    return out