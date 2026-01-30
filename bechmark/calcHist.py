import time

import cv2
import torch
import fastcv
import numpy as np

def benchmark_calcHist(sizes=[1024, 2048, 4096], runs=50):
    results = []
    channels, histSize, ranges = [0], [256], [0.0, 256.0]
    for size in sizes:
        print(f"\n=== Benchmarking {size}x{size} image ===")
        
        img_np = np.random.randint(0, 256, (size, size, 3), dtype=np.uint8)
        img_torch = torch.from_numpy(img_np).cuda()
        hist_buf = torch.zeros((256,), dtype=torch.int32, device="cuda")
        start = time.perf_counter()
        for _ in range(runs):
            _ = cv2.calcHist([img_np], channels, None, histSize, ranges)
        end = time.perf_counter()
        cv_time = (end - start) / runs * 1000  # ms per run

        mask = torch.empty(0, dtype=torch.uint8, device="cuda")
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(runs):
            _ = fastcv.calcHist(img_torch, mask, channels, histSize, ranges, hist_buf)
        torch.cuda.synchronize()
        end = time.perf_counter()
        fc_time = (end - start) / runs * 1000  # ms per run

        results.append((size, cv_time, fc_time))
        print(f"OpenCV (CPU): {cv_time:.4f} ms | fastcv (CUDA): {fc_time:.4f} ms")
    
    return results


if __name__ == "__main__":
    results = benchmark_calcHist()
    print("\n=== Final Results ===")
    print("Size\t\tOpenCV (CPU)\tfastcv (CUDA)")
    for size, cv_time, fc_time in results:
        print(f"{size}x{size}\t{cv_time:.4f} ms\t{fc_time:.4f} ms")
