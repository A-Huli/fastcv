import cv2
import torch
import fastcv

img = cv2.imread("artifacts/test_noised_10percent.jpg", cv2.IMREAD_GRAYSCALE)
img_tensor = torch.from_numpy(img).cuda()
out_tensor = fastcv.median(img_tensor)
out_np = out_tensor.cpu().numpy()
cv2.imwrite("output_median.jpg", out_np)

print("saved median image")