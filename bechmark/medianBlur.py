import time
import cv2
import torch
import fastcv
import numpy as np

def benchmark_median_blur(sizes=[1024, 2048, 4096], runs=50):
    results = []
    kernel_sizes = [3, 5, 7]
    
    for size in sizes:
        img_np = np.random.randint(0, 256, (size, size, 3), dtype=np.uint8)
        img_torch = torch.from_numpy(img_np).cuda()

        for k in kernel_sizes:
            print(f"\n=== Benchmarking {size}x{size} image (Kernel: {k}) ===")
            
            start = time.perf_counter()
            for _ in range(runs):
                _ = cv2.medianBlur(img_np, k)
            end = time.perf_counter()
            cv_time = (end - start) / runs * 1000
            
            _ = fastcv.medianBlur(img_torch, k, True)
             
            torch.cuda.synchronize()
            start = time.perf_counter()
            torch.cuda.nvtx.range_push(f"FastCV MedianBlur {size}x{size} k={k}")
            for _ in range(runs):
                _ = fastcv.medianBlur(img_torch, k, False)
            torch.cuda.nvtx.range_pop()
            torch.cuda.synchronize()
            end = time.perf_counter()
            fc_time = (end - start) / runs * 1000

            speedup = cv_time / fc_time if fc_time > 0 else 0
            results.append((size, k, cv_time, fc_time, speedup))
            print(f"OpenCV (CPU): {cv_time:.4f} ms | fastcv (CUDA): {fc_time:.4f} ms | Speedup: {speedup:.2f}x")
    
    return results

if __name__ == "__main__":
    results = benchmark_median_blur()
    print("\n=== Final Results ===")
    print("Size\t\tKernel\tOpenCV (CPU)\tfastcv (CUDA)\tSpeedup")
    for size, k, cv_time, fc_time, speedup in results:
        print(f"{size}x{size}\t{k}\t{cv_time:.4f} ms\t{fc_time:.4f} ms\t{speedup:.2f}x")