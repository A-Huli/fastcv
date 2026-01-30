import time
import cv2
import torch
import fastcv
import numpy as np

def benchmark_integral(sizes=[1024, 2048, 4096], runs=50):
    results = []

    for size in sizes:
        print(f"\n=== Benchmarking {size}x{size} image ===")

        img_np = np.random.randint(0, 256, (size, size), dtype=np.uint8)
        #img_torch = torch.from_numpy(img_np).cuda()
        img_cpu = torch.from_numpy(img_np)
        img_pinned = img_cpu.pin_memory()
        img_torch = img_pinned.to('cuda', non_blocking=True)

        start = time.perf_counter()
        for _ in range(runs):
            _ = cv2.integral(img_np)

        end = time.perf_counter()
        cv_time = (end - start) / runs * 1000

        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(runs):
            _ = fastcv.integral(img_torch)
        torch.cuda.synchronize()
        end = time.perf_counter()
        fc_time = (end - start) / runs * 1000
        results.append((size, cv_time, fc_time))
        print(f"OpenCV (CPU): {cv_time:.4f} ms | fastcv (CUDA): {fc_time:.4f} ms")

    return results
if __name__ == "__main__":
    results = benchmark_integral()
    print("\n=== Final Results ===")
    print("Size\t\tOpenCV (CPU)\tfastcv (CUDA)")
    for size, cv_time, fc_time in results:
        print(f"{size}x{size}\t{cv_time:.4f} ms\t{fc_time:.4f} ms")