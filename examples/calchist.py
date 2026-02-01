import cv2
import torch
import fastcv
import numpy as np


img = cv2.imread("fastcv/artifacts/test.jpg")
img_tensor = torch.from_numpy(img).cuda()


# 1D 
# input_tensor = img_tensor[..., [0]]   #channels 0, 1, or 2 default is 0
# bins = [256]
# ranges = [256]

# 2D
input_tensor = img_tensor[..., [0, 2]] #must be 2 channels, channels 0 and 1 by default 
bins = [256, 256]
ranges = [256, 256]

# 3D
# input_tensor = img_tensor            # all 3 channels
# bins = [32, 32, 32]                  #Recomended maximum is 32,value over 32 were not tested
# ranges = [256, 256, 256]


hist_tensor = fastcv.calchist(input_tensor, bins, ranges)

hist_np = hist_tensor.cpu().numpy()

#visualisation for 2D example
if hist_np.ndim == 2:
    hist_log = np.log1p(hist_np) 
    hist_norm = cv2.normalize(hist_log, None, 0, 255, cv2.NORM_MINMAX)
    
    cv2.imwrite("output_hist.jpg", cv2.flip(hist_norm, 0).astype(np.uint8))
    print("saved histogram to output_hist.jpg")
