import time
import cv2
import torch
import fastcv
import numpy as np


def benchmark_kmeans(sizes=[1024, 2048, 4096], k=8, iterations=1000, runs=10):
    results = []
    criteria = (cv2.TERM_CRITERIA_MAX_ITER, iterations, 0.0)

    for size in sizes:
        print(f"Benchmarking {size}x{size} image...")

        img_np = np.random.randint(0, 256, (size, size, 3), dtype=np.uint8)

        data_cv = img_np.reshape((-1, 3)).astype(np.float32)
        img_torch = torch.from_numpy(img_np).cuda().float()

        start = time.perf_counter()
        for _ in range(runs):
            cv2.kmeans(data_cv, k, None, criteria, 1, cv2.KMEANS_RANDOM_CENTERS)
        end = time.perf_counter()
        cv_time = (end - start) / runs * 1000

        fastcv.kmeans(img_torch, k, iterations)
        torch.cuda.synchronize()

        start = time.perf_counter()
        for _ in range(runs):
            fastcv.kmeans(img_torch, k, iterations)

        torch.cuda.synchronize()
        end = time.perf_counter()
        fastcv_time = (end - start) / runs * 1000

        results.append((size, cv_time, fastcv_time))
        print(f"OpenCV: {cv_time:.2f} ms | FastCV: {fastcv_time:.2f} ms")

    return results


if __name__ == "__main__":
    results = benchmark_kmeans()

    print("\n=== Final Results ===")
    print("Size\t\tOpenCV (CPU)\tfastcv (CUDA)")
    for size, cv_t, fc_t in results:
        print(f"{size}x{size:<9} {cv_t:.2f} ms{'':<8} {fc_t:.2f} ms")