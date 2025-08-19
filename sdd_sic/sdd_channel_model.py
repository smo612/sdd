# sdd_channel_model.py

import numpy as np
from config import *

# 這個函數可以保留，但程式中不應再被呼叫
def normalize_power(x, target_power=1.0):
    return x / np.sqrt(np.mean(np.abs(x) ** 2)) * np.sqrt(target_power)

def power(x):
    return np.mean(np.abs(x) ** 2)

def simulate_rician_channel(x, K=K_FACTOR, delays=DELAYS, gains_dB=GAINS_DB):
    h = np.zeros(max(delays) + 1, dtype=complex)
    h[0] = np.sqrt(K / (K + 1)) + 0.02 * (np.random.randn() + 1j * np.random.randn())
    for d, g in zip(delays[1:], gains_dB[1:] if len(gains_dB) > 1 else [0]*(len(delays)-1)):
        a = np.sqrt(1 / (K + 1)) * 10**(g / 20)
        h[d] += a * (np.random.randn() + 1j * np.random.randn()) / np.sqrt(2)
    out = np.convolve(x, h, mode='same')
    return out

def iq_mixer_distortion(x, alpha=IQ_ALPHA, phi=IQ_PHI):
    alpha_p = 1 + alpha * np.exp(1j * phi)
    alpha_m = 1 - alpha * np.exp(1j * phi)
    return 0.5 * (alpha_p * x + alpha_m * np.conj(x))

def rapp_amplifier(x, a_sat=PA_A_SAT, v=PA_V):
    mag = np.abs(x)
    gain = mag / ((1 + (mag / a_sat) ** (2 * v)) ** (1 / (2 * v)))
    out = gain * np.exp(1j * np.angle(x))
    return out

def analog_sic(full_signal, rsi_only, attenuation_dB=SIC_ATTEN_DB, phase_error_std=0.1):
    attenuation = 10 ** (-attenuation_dB / 20)
    phase_noise = np.exp(1j * np.deg2rad(np.random.randn(len(rsi_only)) * phase_error_std))
    suppression = attenuation * rsi_only * phase_noise
    return full_signal - suppression

# def simulate_rsi(x_self, K=5, delays=[0,2,4], gains_dB=[0,-6,-12]):
# def simulate_rsi(x_self, K=3, delays=[0,1,2], gains_dB=[0,-1,-2]):
def simulate_rsi(x_self, K=10, delays=[0,2,4], gains_dB=[0, -10, -20]):

    h_rsi = np.zeros(max(delays) + 1, dtype=complex)
    h_rsi[0] = np.sqrt(K / (K + 1)) + 0.01 * (np.random.randn() + 1j * np.random.randn())
    for d, g in zip(delays[1:], gains_dB[1:] if len(gains_dB) > 1 else [0]*(len(delays)-1)):
        a = np.sqrt(1 / (K + 1)) * 10**(g / 20)
        h_rsi[d] += a * (np.random.randn() + 1j * np.random.randn()) / np.sqrt(2)
    out = np.convolve(x_self, h_rsi, mode='same')
    return out

def simulate_full_receive_signal(x_remote, x_self, snr_db=None):
    y_main_raw = simulate_rician_channel(x_remote)
    y_rsi_raw = simulate_rsi(x_self)

    y_main = rapp_amplifier(iq_mixer_distortion(y_main_raw))
    y_rsi_distorted = iq_mixer_distortion(y_rsi_raw)
    y_rsi = rapp_amplifier(y_rsi_distorted)

    y_combined = y_main + y_rsi
    y_suppressed = analog_sic(full_signal=y_combined, rsi_only=y_rsi)

    if snr_db is not None:
        signal_power = power(y_suppressed)
        noise_power = signal_power / (10 ** (snr_db / 10))
        noise = np.sqrt(noise_power / 2) * (
            np.random.randn(*y_suppressed.shape) + 1j * np.random.randn(*y_suppressed.shape)
        )
        y_suppressed += noise
        y_main += noise

    return y_suppressed, y_main, y_rsi, y_combined - y_suppressed