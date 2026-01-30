import cv2
import torch
import fastcv

img = cv2.imread("/teamspace/studios/this_studio/fastcv/artifacts/grayscale.jpg", cv2.IMREAD_GRAYSCALE)
img_tensor = torch.from_numpy(img).cuda()
gray_tensor = fastcv.scharra(img_tensor)
gray_np = gray_tensor.cpu().numpy()
cv2.imwrite("output_scharra.jpg", gray_np)

print("saved scharra image.")
