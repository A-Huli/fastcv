import time
import cv2
import torch
import fastcv
import numpy as np


def benchmark_lut(sizes=[1024, 2048, 4096], runs=50):
    results = []

    for size in sizes:
        print(f"\n=== Benchmarking {size}x{size} image ===")

        img_np = np.random.randint(0, 256, (size, size, 3), dtype=np.uint8)

        lut_np = 255 - np.arange(256, dtype=np.uint8)

        img_torch = torch.from_numpy(img_np).cuda()
        lut_torch = torch.from_numpy(lut_np).cuda()

        start = time.perf_counter()
        for _ in range(runs):
            _ = cv2.LUT(img_np, lut_np)
        end = time.perf_counter()
        cpu_time = (end - start) / runs * 1000

        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(runs):
            _ = fastcv.lut_kernel(img_torch, lut_torch)
        torch.cuda.synchronize()
        end = time.perf_counter()
        kernel_time = (end - start) / runs * 1000

        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(runs):
            _ = fastcv.lut_thrust(img_torch, lut_torch)
        torch.cuda.synchronize()
        end = time.perf_counter()
        thrust_time = (end - start) / runs * 1000

        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(runs):
            _ = fastcv.lut_cub(img_torch, lut_torch)
        torch.cuda.synchronize()
        end = time.perf_counter()
        cub_time = (end - start) / runs * 1000

        results.append((size, cpu_time, kernel_time, thrust_time, cub_time))

        print(
            f"CPU (OpenCV): {cpu_time:.4f} ms | "
            f"Kernel: {kernel_time:.4f} ms | "
            f"Thrust: {thrust_time:.4f} ms | "
            f"CUB: {cub_time:.4f} ms"
        )

    return results

if __name__ == "__main__":
    results = benchmark_lut()

    print("\n=== Final Results ===")
    print("Size\t\tCPU(OpenCV)\tKernel(CUDA)\tThrust(CUDA)\tCUB(CUDA)")
    for size, cpu, kernel, thrust, cub in results:
        print(
            f"{size}x{size}\t"
            f"{cpu:.4f} ms\t"
            f"{kernel:.4f} ms\t"
            f"{thrust:.4f} ms\t"
            f"{cub:.4f} ms"
        )
