import cv2
import torch
import fastcv

img = cv2.imread("artifacts/salt_and_pepper.png")
img_tensor = torch.from_numpy(img).cuda()
output_tensor = fastcv.medianBlur(img_tensor, 3, False)
output_np = output_tensor.cpu().numpy()
cv2.imwrite("output_median.jpg", output_np)

print("saved median image.")