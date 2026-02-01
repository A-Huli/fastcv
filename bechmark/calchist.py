import time
import cv2
from numpy.random import f
import torch
import fastcv
import numpy as np

def benchmark_hist(sizes=[1024, 2048, 4096], runs=50):
    results = []

    #1D test
    #channels = [0]  # 0 , 1 0r 2
    #hist_size = [256] 
    #cv_ranges = [0, 256]       # min, max for opencv 
    #fcv_ranges = [256]         # max for fastcv

    #2D TEST
    channels = [0, 1] #must be 2 channels, channels 0 and 1 by default 
    hist_size = [256, 256] # declared for each channel
    cv_ranges = [0, 256, 0, 256] 
    fcv_ranges = [256, 256] 

    #3D TEST
    #channels = [0, 1, 2]
    #hist_size = [32, 32, 32]   #Recomended maximum is 32,value over 32 were not tested
    #cv_ranges = [0, 256, 0, 256, 0, 256]
    #fcv_ranges = [256, 256, 256]

    for size in sizes:
        print(f"\n=== Benchmarking {size}x{size} image ===")
        
        img_np = np.random.randint(0, 256, (size, size, 3), dtype=np.uint8)
        img_torch = torch.from_numpy(img_np).cuda()

        start = time.perf_counter()
        for _ in range(runs):
            _ = cv2.calcHist([img_np], channels, None, hist_size, cv_ranges)
        end = time.perf_counter()
        cv_time = (end - start) / runs * 1000 

        input_tensor = img_torch[..., channels]

        # Warmup 
        fastcv.calchist(input_tensor, hist_size, fcv_ranges)
        torch.cuda.synchronize()

        start = time.perf_counter()
        for _ in range(runs):
            _ = fastcv.calchist(input_tensor, hist_size, fcv_ranges)
        
        torch.cuda.synchronize()
        end = time.perf_counter()
        fc_time = (end - start) / runs * 1000 

        results.append((size, cv_time, fc_time))
        print(f"OpenCV (CPU): {cv_time:.4f} ms | fastcv (CUDA): {fc_time:.4f} ms")
    
    return results

if __name__ == "__main__":
    results = benchmark_hist()
    print("\n=== Final Results ===")
    print("Size\t\tOpenCV (CPU)\tfastcv (CUDA)")
    for size, cv_time, fc_time in results:
        print(f"{size}x{size}\t{cv_time:.4f} ms\t{fc_time:.4f} ms")