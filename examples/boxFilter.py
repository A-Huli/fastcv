import cv2
import torch
import fastcv


normalized = True
filter_height = 31
filrer_width = 31

img = cv2.imread("artifacts/room_img.jpg")
img_tensor = torch.from_numpy(img).cuda()
boxFilter_tensor = fastcv.boxFilter(img_tensor, normalized, filter_height, filrer_width)

filtered_img = boxFilter_tensor.cpu().numpy()
cv2.imwrite("output_img.jpg", filtered_img)

print("Box Filter DONE")