import time

import cv2
import torch
import fastcv
import numpy as np

def benchmark_scharra(sizes=[1024, 2048, 4096], runs=50):
    results = []
    
    for size in sizes:
        print(f"\n=== Benchmarking {size}x{size} image ===")
        
        img_np = np.random.randint(0, 256, (size, size), dtype=np.uint8)
        img_test = cv2.imread("/teamspace/studios/this_studio/fastcv/artifacts/grayscale.jpg", cv2.IMREAD_GRAYSCALE)
        img_torch = torch.from_numpy(img_np).cuda()

        gx = cv2.Scharr(img_test, cv2.CV_32F, 1, 0)
        gy = cv2.Scharr(img_test, cv2.CV_32F, 0, 1)

        mag_cpu = np.abs(gx) + np.abs(gy)
        mag_cpu_u8 = cv2.convertScaleAbs(mag_cpu)

        cv2.imwrite("output_scharr_cv.jpg", mag_cpu_u8)
        print("Saved CPU Scharr image -> output_scharr_cv.jpg")

        start = time.perf_counter()
        for _ in range(runs):
            scharrax = cv2.Scharr(img_np, cv2.CV_32F, 1, 0) 
            scharray = cv2.Scharr(img_np, cv2.CV_32F, 0, 1)
            gradient_magnitude = cv2.magnitude(scharrax, scharray)
            _ = cv2.convertScaleAbs(gradient_magnitude)
            
        end = time.perf_counter()
        cv_time = (end - start) / runs * 1000  # ms per run

        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(runs):
            _ = fastcv.scharra(img_torch)
        torch.cuda.synchronize()
        end = time.perf_counter()
        fc_time = (end - start) / runs * 1000  # ms per run

        results.append((size, cv_time, fc_time))
        # print(f"OpenCV (CPU): {cv_time:.4f} ms | fastcv (CUDA): {fc_time:.4f} ms")
        # cv2.imwrite("output_scharra_cv.jpg", gradient_magnitude )

    return results


if __name__ == "__main__":
    results = benchmark_scharra()
    print("\n=== Final Results ===")
    print("Size\t\tOpenCV (CPU)\tfastcv (CUDA)")
    for size, cv_time, fc_time in results:
        print(f"{size}x{size}\t{cv_time:.4f} ms\t{fc_time:.4f} ms")
