import time
import cv2
import numpy as np
import torch
import fastcv


def benchmark_template_matching(sizes= [1024, 2048, 4096, 8192], runs=10):
    results = []

    for size in sizes:
        print(f"\n=== Benchmarking {size}x{size} image ===")

        img_np = np.random.randint(0, 1, (size, size), dtype=np.uint8).astype(np.float32)
        temp_np = np.random.randint(0, 1, (64, 64), dtype=np.uint8).astype(np.float32)

        start = time.perf_counter()
        for _ in range(runs):
            _ = cv2.matchTemplate(
                img_np, temp_np, cv2.TM_CCORR)
        end = time.perf_counter()
        cv_time = (end - start) / runs * 1000  # ms per run

        img_torch = torch.from_numpy(img_np).cuda()
        temp_torch = torch.from_numpy(temp_np).cuda()

        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(runs):
            _ = fastcv.templateMatching(
                img_torch, temp_torch, 1)
        torch.cuda.synchronize()
        end = time.perf_counter()
        fc_time = (end - start) / runs * 1000  # ms per run

        results.append((size, cv_time, fc_time))
        print(f"OpenCV (CPU): {
              cv_time:.4f} ms | fastcv (CUDA): {fc_time:.4f} ms")
        print(f"Speedup: x{cv_time/fc_time:.5f}")

    return results


if __name__ == "__main__":
    results = benchmark_template_matching()
    print("\n=== Final Results ===")
    print("Size\t\tOpenCV (CPU)\tfastcv (CUDA)")
    for size, cv_time, fc_time in results:
        print(f"{size}x{size}\t{cv_time:.4f} ms\t{fc_time:.4f} ms")