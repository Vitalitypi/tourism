import numpy as np
import matplotlib.pyplot as plt
import os
path = "../exps/logs/tourism01/20261118101022/"

# 加载数据
pred = np.load(path+"/tourism01_pred.npy").squeeze()  # (783, 12, 283)
true = np.load(path+"/tourism01_true.npy").squeeze()  # (783, 12, 283)

# 随机选择一个景区
np.random.seed(42)
spot_idx = np.random.randint(0, pred.shape[2])
print(f"随机选择景区索引: {spot_idx}")

# 提取该景区数据并重构时间序列
def reconstruct_sequence(pred_data, true_data, spot_idx):
    """将滑动窗口预测重构为连续时间序列"""
    pred_spot = pred_data[:, :, spot_idx]  # (783, 12)
    true_spot = true_data[:, :, spot_idx]
    
    n_samples, n_horizon = pred_spot.shape
    n_timesteps = n_samples + n_horizon - 1
    
    pred_seq = np.full(n_timesteps, np.nan)
    true_seq = np.full(n_timesteps, np.nan)
    count = np.zeros(n_timesteps)
    
    for i in range(n_samples):
        for h in range(n_horizon):
            t = i + h
            if np.isnan(pred_seq[t]):
                pred_seq[t] = pred_spot[i, h]
                true_seq[t] = true_spot[i, h]
            else:
                # 重叠区域加权平均
                pred_seq[t] = (pred_seq[t] * count[t] + pred_spot[i, h]) / (count[t] + 1)
                true_seq[t] = (true_seq[t] * count[t] + true_spot[i, h]) / (count[t] + 1)
            count[t] += 1
    
    return pred_seq, true_seq

pred_seq, true_seq = reconstruct_sequence(pred, true, spot_idx)

# 创建输出目录
os.makedirs("./out", exist_ok=True)

# 绘图
plt.figure(figsize=(16, 6))
plt.plot(true_seq, label="True", color="blue", linewidth=2, alpha=0.8)
plt.plot(pred_seq, label="Pred", color="red", linewidth=1.5, linestyle="--", alpha=0.8)
plt.xlabel("Time Step (794 total)")
plt.ylabel("Tourist Flow")
plt.title(f"Prediction vs Truth - Spot #{spot_idx}")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("./out/single_spot_comparison.png", dpi=150)
plt.close()

# ===== 改进的指标计算 =====
mask = ~np.isnan(true_seq)
y_true = true_seq[mask]
y_pred = pred_seq[mask]

# 基础指标
mae = np.mean(np.abs(y_pred - y_true))
rmse = np.sqrt(np.mean((y_pred - y_true) ** 2))

# 改进1: 加 epsilon 的 MAPE（防止除零）
EPSILON = 1.0  # 根据业务量级调整，景区客流可设 10 或 50
mape_eps = np.mean(np.abs((y_pred - y_true) / (y_true + EPSILON))) * 100

# 改进2: 只在真实值显著时段计算（推荐业务使用）
# 只统计真实流量 > 阈值（如 50 人）的时段，避免夜间/关闭时段干扰
THRESHOLD = 50
mask_active = y_true > THRESHOLD
if mask_active.sum() > 0:
    mape_active = np.mean(np.abs((y_pred[mask_active] - y_true[mask_active]) / y_true[mask_active])) * 100
else:
    mape_active = float('nan')

# 改进3: sMAPE（对称 MAPE，分母加预测值，更稳定）
smape = np.mean(2 * np.abs(y_pred - y_true) / (np.abs(y_pred) + np.abs(y_true) + 1e-5)) * 100

# 改进4: MASE（平均绝对缩放误差，与历史均值比较）
# 使用昨天同时刻作为 naive 预测
naive_pred = np.roll(y_true, 288)  # 假设 288 步=1天
mase_denominator = np.mean(np.abs(y_true[288:] - naive_pred[288:]))
mase = mae / mase_denominator if mase_denominator > 0 else float('nan')

print(f"\n景区 #{spot_idx} 预测指标:")
print(f"MAE:        {mae:.2f}")
print(f"RMSE:       {rmse:.2f}")
print(f"MAPE(ε=1):  {mape_eps:.2f}%")
print(f"MAPE(>50):  {mape_active:.2f}%  (仅统计流量>{THRESHOLD}的时段)")
print(f"sMAPE:      {smape:.2f}%")
print(f"MASE:       {mase:.3f}  (<1 表示优于历史均值预测)")
print(f"\n已保存: ./out/single_spot_comparison.png")