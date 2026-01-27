import time

import cv2
import torch
import fastcv
import numpy as np

def benchmark_gaussian(sizes=[1024, 2048, 4096], runs=50, radius=10):
    results = []
    kernel_diam = (2*radius)+1
    sigma = max(radius/2.0,1.0)
    print(f"test configuration: Radius={radius} (Kernel {kernel_diam}x{kernel_diam}), Sigma={sigma}")
    
    torch.cuda.nvtx.range_push("Benchmark Session")
    
    for size in sizes:
        print(f"\n=== Benchmarking {size}x{size} image ===")
        
        torch.cuda.nvtx.range_push(f"Size {size}x{size}")
        
        img_np = np.random.randint(0, 256, (size, size, 3), dtype=np.uint8)
        img_torch = torch.from_numpy(img_np).cuda()

        torch.cuda.nvtx.range_push("OpenCV (CPU)")
        start = time.perf_counter()
        for _ in range(runs):
            _ = cv2.GaussianBlur(img_np, (kernel_diam, kernel_diam), sigma)
        end = time.perf_counter()
        torch.cuda.nvtx.range_pop() 
        cv_time = (end - start) / runs * 1000  

        torch.cuda.synchronize()
        torch.cuda.nvtx.range_push("fastcv (CUDA)")
        start = time.perf_counter()
        for _ in range(runs):
            _ = fastcv.gaussian_blur(img_torch, radius)
        torch.cuda.synchronize()
        end = time.perf_counter()
        torch.cuda.nvtx.range_pop() 
        
        fc_time = (end - start) / runs * 1000 

        results.append((size, cv_time, fc_time))
        print(f"OpenCV (CPU): {cv_time:.4f} ms | fastcv (CUDA): {fc_time:.4f} ms")
        torch.cuda.nvtx.range_pop()
    torch.cuda.nvtx.range_pop()
    
    return results


if __name__ == "__main__":
    results = benchmark_gaussian()
    print("\n=== Final Results ===")
    print("Size\t\tOpenCV (CPU)\tfastcv (CUDA)")
    for size, cv_time, fc_time in results:
        print(f"{size}x{size}\t{cv_time:.4f} ms\t{fc_time:.4f} ms")