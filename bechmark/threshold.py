import time
import cv2
import numpy as np
import torch
import fastcv


def benchmark_threshold(sizes=np.geomspace(1024, 28526, 6, dtype=np.int32), runs=20):
    results = []

    for size in sizes:
        print(f"\n=== Benchmarking {size}x{size} image ===")

        img_np = np.random.randint(0, 256, (size, size), dtype=np.uint8)

        start = time.perf_counter()
        for _ in range(runs):
            _ = cv2.threshold(
                img_np, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        end = time.perf_counter()
        cv_time = (end - start) / runs * 1000  # ms per run

        img_torch = torch.from_numpy(img_np).cuda()
        dst_torch = torch.empty_like(img_torch)

        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(runs):
            _ = fastcv.threshold(img_torch, dst_torch, 0,
                                 255, fastcv.thresholds.OTSU)
        torch.cuda.synchronize()
        end = time.perf_counter()
        fc_time = (end - start) / runs * 1000  # ms per run

        results.append((size, cv_time, fc_time))
        print(f"OpenCV (CPU): {
              cv_time:.4f} ms | fastcv (CUDA): {fc_time:.4f} ms")
        print(f"Speedup: x{cv_time/fc_time:.5f}")

    return results


if __name__ == "__main__":
    results = benchmark_threshold()
    print("\n=== Final Results ===")
    print("Size\t\tOpenCV (CPU)\tfastcv (CUDA)")
    for size, cv_time, fc_time in results:
        print(f"{size}x{size}\t{cv_time:.4f} ms\t{fc_time:.4f} ms")
