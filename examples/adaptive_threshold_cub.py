import cv2
import torch
import fastcv

img = cv2.imread("artifacts/corossword.jpg")
img_tensor = torch.from_numpy(img).cuda()
thresh_tensor = fastcv.adaptive_threshold_cub(img_tensor, 8)

thresh_image = thresh_tensor.cpu().numpy()
cv2.imwrite("output_AT_CUB.jpg", thresh_image)

print("saved thresholded image.")