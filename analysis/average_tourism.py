import numpy as np
import matplotlib.pyplot as plt
import os
path = "/home/qwh/zlp/tourism/stifgnn/exps/logs/tourism01/20261118101022/"
# 加载数据
pred = np.load(path+"/tourism01_pred.npy").squeeze()  # (783, 12, 283)
true = np.load(path+"/tourism01_true.npy").squeeze()  # (783, 12, 283)

# 计算283景区平均
pred_avg = pred.mean(axis=2)  # (783, 12)
true_avg = true.mean(axis=2)  # (783, 12)

# 重构为连续时间序列 (783 + 12 - 1 = 794)
n_samples, n_horizon = pred_avg.shape
n_timesteps = n_samples + n_horizon - 1  # 794

pred_seq = np.full(n_timesteps, np.nan)
true_seq = np.full(n_timesteps, np.nan)
count = np.zeros(n_timesteps)

# 累加每个样本的贡献
for i in range(2):
    for h in range(n_horizon):
        t = i + h
        if np.isnan(pred_seq[t]):
            pred_seq[t] = pred_avg[i, h]
            true_seq[t] = true_avg[i, h]
        else:
            # 重叠区域取平均（或取第一个，取决于你的需求）
            pred_seq[t] = (pred_seq[t] * count[t] + pred_avg[i, h]) / (count[t] + 1)
            true_seq[t] = (true_seq[t] * count[t] + true_avg[i, h]) / (count[t] + 1)
        count[t] += 1

# 创建输出目录
os.makedirs("./out", exist_ok=True)

# 绘图
plt.figure(figsize=(16, 6))
plt.plot(true_seq, label="True", color="blue", linewidth=2, alpha=0.8)
plt.plot(pred_seq, label="Pred", color="red", linewidth=1.5, linestyle="--", alpha=0.8)
plt.xlabel("Time Step (794 total)")
plt.ylabel("Average Tourist Flow (283 spots)")
plt.title("Reconstructed Continuous Prediction vs Truth")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("./out/continuous_comparison.png", dpi=150)
plt.close()

# 计算指标（只在有数据的时间步）
mask = ~np.isnan(true_seq)
mae = np.mean(np.abs(pred_seq[mask] - true_seq[mask]))
rmse = np.sqrt(np.mean((pred_seq[mask] - true_seq[mask])**2))
mape = np.mean(np.abs((pred_seq[mask] - true_seq[mask]) / (true_seq[mask] + 1e-5))) * 100

print(f"重构时间步: {n_timesteps}")
print(f"有效时间点: {mask.sum()}")
print(f"\n指标:")
print(f"MAE:  {mae:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"MAPE: {mape:.2f}%")
print(f"\n已保存: ./out/continuous_comparison.png")