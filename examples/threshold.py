import cv2
import torch
import fastcv
img_np = cv2.imread("artifacts/test.jpg", cv2.IMREAD_GRAYSCALE)

img = torch.from_numpy(img_np).cuda()
dest = torch.empty_like(img)
fastcv.threshold(img, dest, 0, 255, fastcv.thresholds.OTSU)


cv2.imwrite("artifacts/threshold.jpg", dest.cpu().numpy().astype("uint8"))
