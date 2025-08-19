# config.py

# 傳播參數（文獻 [14] 設定）
K_FACTOR = 10
DELAYS = [0, 1, 2, 3, 4]
GAINS_DB = [0, -3, -6, -10, -13]

# IQ mixer 不平衡（文獻 [14] 實驗值）
IQ_ALPHA = 0.8935
IQ_PHI = 0.0

# 放大器非線性（文獻 [14] 的 Rapp 模型參數）
# 修正：將 PA_A_SAT 提高以避免訊號飽和，讓功率能隨通道自然變動
PA_A_SAT = 5.0
PA_V = 1.0

# 類比 SIC 抑制量（文獻 [14] 設定）
SIC_ATTEN_DB = 50