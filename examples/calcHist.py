import cv2
import torch
import fastcv
import numpy as np
import matplotlib.pyplot as plt

img = cv2.imread("artifacts/test.jpg")

img_tensor = torch.from_numpy(img).cuda()
mask = torch.empty(0, dtype=torch.uint8, device="cuda")
channels, histSize, ranges = [0], [256], [0.0, 256.0]
hist_buf = torch.zeros((256,), dtype=torch.int32, device="cuda")

h_cv = cv2.calcHist([img], channels, None, histSize, ranges).flatten()
h_kernel  = fastcv.calcHist(img_tensor, mask, channels, histSize, ranges, hist_buf.zero_()).cpu().numpy().flatten()

plt.figure(figsize=(15, 6))
plt.plot(h_cv, 'k-', label='OpenCV')
plt.plot(h_kernel, 'r--', label='Kernel')
plt.title('Comparison of Histograms')
plt.legend()
plt.show()

print(f"Kernel Error: {np.abs(h_kernel - h_cv).max()}")