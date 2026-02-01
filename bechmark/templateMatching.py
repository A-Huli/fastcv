import time
import cv2
import numpy as np
import torch
import fastcv


def benchmark_template_matching(sizes= [1024, 2048, 4096, 8192], runs=10):
    results = []
    temp_size = [10, 30, 60]

    for method in [0, 1, 2, 3]:
        for size in sizes:
            for temp_in_size in temp_size:
                print(f"\n=== Benchmarking {size}x{size} image with {temp_in_size}x{temp_in_size} Template with {method} ===")

                img_np = np.random.randint(0, 1, (size, size), dtype=np.uint8).astype(np.float32)
                temp_np = np.random.randint(0, 1, (temp_in_size, temp_in_size), dtype=np.uint8).astype(np.float32)
                meth = cv2.TM_SQDIFF

                if method == 1:
                    meth = cv2.TM_CCORR
                elif method == 2:
                    meth = cv2.TM_SQDIFF_NORMED
                else:
                    meth = cv2.TM_CCORR_NORMED

                start = time.perf_counter()
                for _ in range(runs):
                    _ = cv2.matchTemplate(
                        img_np, temp_np, meth)
                end = time.perf_counter()
                cv_time = (end - start) / runs * 1000  # ms per run

                img_torch = torch.from_numpy(img_np).cuda()
                temp_torch = torch.from_numpy(temp_np).cuda()

                torch.cuda.synchronize()
                start = time.perf_counter()
                for _ in range(runs):
                    _ = fastcv.templateMatching(
                        img_torch, temp_torch, 0)
                torch.cuda.synchronize()
                end = time.perf_counter()
                fc_time = (end - start) / runs * 1000  # ms per run

                results.append((size, cv_time, fc_time, temp_in_size, method))
                print(f"OpenCV (CPU): {
                    cv_time:.4f} ms | fastcv (CUDA): {fc_time:.4f} ms")
                print(f"Speedup: x{cv_time/fc_time:.5f}")

    return results


if __name__ == "__main__":
    results = benchmark_template_matching()
    last_method = -1
    for size, cv_time, fc_time, temp_size, method in results:
        if last_method != method:
            last_method =method
            print("\n=== Final Results ===")
            print("Size\t\tOpenCV (CPU)\tfastcv (CUDA)\tTemp size\tMethod")
            
        print(f"{size}x{size}\t{cv_time:.4f} ms\t{fc_time:.4f} ms\t{temp_size}x{temp_size}\t\t\t{method}")