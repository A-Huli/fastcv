import cv2
import torch
import fastcv

img = cv2.imread("C:/Users/Tomek/PycharmProjects/fastcv/artifacts/image.jpg")
hight, width, channels = img.shape

data = torch.from_numpy(img).cuda().float() / 255.0

k = 8
iterations = 10000

labels, centroids, retval = fastcv.kmeans(data, k, iterations)

output = centroids[labels.long()]
output = 255.0 * output
output = output.reshape(hight, width, channels).clamp(0, 255).byte()

result = output.cpu().numpy()
cv2.imwrite("outKmeans.jpg", result)