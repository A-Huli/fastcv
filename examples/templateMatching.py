import torch
import cv2
import fastcv
import numpy as np

img = cv2.imread("artifacts/soccer_practice.jpg", cv2.IMREAD_GRAYSCALE)
img_tensor = torch.from_numpy(img).cuda().float().div(255.0)
template = cv2.imread("artifacts/ball.PNG", cv2.IMREAD_GRAYSCALE)
template_tensor = torch.from_numpy(template).cuda().float().div(255.0)

matching_tensor = fastcv.templateMatching(img_tensor, template_tensor, 1)

matching_image = matching_tensor.cpu().numpy()
result_uint8 = cv2.normalize(matching_image, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U)
cv2.imwrite("output_match.jpg", result_uint8)

print("saved matched image.")