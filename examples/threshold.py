import cv2
import torch
import fastcv
import numpy as np

img_np = cv2.imread("artifacts/test.jpg", cv2.IMREAD_GRAYSCALE)

img = torch.from_numpy(img_np).cuda()
threshold, result= fastcv.threshold(img, 0, 255, fastcv.thresholds.OTSU | fastcv.thresholds.BINARY)
print(f"threshold: {threshold}")

cv2.imwrite("artifacts/threshold.jpg", result.cpu().numpy().astype("uint8"))
print("saved threshold image.")


thresh_cv, result_cv = cv2.threshold(img_np, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
cv2.imwrite("artifacts/threshold_cv2.jpg", result_cv)
print(f"threshold opencv2: {threshold}")

if not np.array_equal(result_cv, result.cpu().numpy()):
    print("results the not same as opencv")
else:
    print("results match")
