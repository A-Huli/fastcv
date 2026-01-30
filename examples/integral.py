import cv2
import torch
import fastcv

img = cv2.imread("artifacts/grayscale.jpg", cv2.IMREAD_GRAYSCALE)
img_tensor = torch.from_numpy(img).cuda()
integral_tensor = fastcv.integral(img_tensor)
integral_np = integral_tensor.cpu().numpy()

integral_normalized = cv2.normalize(integral_np, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
cv2.imwrite("output_integral.jpg", integral_normalized)

print("saved integral image.")