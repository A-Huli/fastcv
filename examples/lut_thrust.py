import cv2
import torch
import fastcv

img = cv2.imread("artifacts/Stonehenge.jpg", cv2.IMREAD_COLOR)
if img is None:
    raise RuntimeError("Failed to load artifacts/Stonehenge.jpg")

img_tensor = torch.from_numpy(img).cuda()
lut = torch.arange(256, dtype=torch.uint8, device="cuda")
lut = 255 - lut

out_tensor = fastcv.lut_thrust(img_tensor, lut)
out_img = out_tensor.cpu().numpy()

cv2.imwrite("output_lut_thrust.png", out_img)

print("saved LUT thrust image to output_lut_thrust.png")
