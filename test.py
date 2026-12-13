import torch
print(torch.__version__)          # 看版本号后缀是否有 +cpu
print(torch.cuda.is_available())  # 大概率返回 False