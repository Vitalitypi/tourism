import numpy as np

data = np.load("./dataset/tourism01/tourism01.npz")


print(data['load'][:1000,100,0])
