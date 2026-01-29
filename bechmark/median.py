import time
import cv2
import torch
import fastcv
import numpy as np

def benchmark_median(sizes=[1024, 2048, 4096], runs=50):
    results = []
    saved_difference_image = False
    
    for size in sizes:
        print(f"\n=== Benchmarking {size}x{size} image ===")
        
        img_np = np.random.randint(0, 256, (size, size), dtype=np.uint8)
        img_torch = torch.from_numpy(img_np).cuda()


        cpu_result = 0 
        start = time.perf_counter()
        for _ in range(runs):
            cpu_result = cv2.medianBlur(img_np, 3) 
        end = time.perf_counter()
        cv_time = (end - start) / runs * 1000


        fastcv.median(img_torch)
        torch.cuda.synchronize()
        
        
        gpu_result = 0
        start = time.perf_counter()
        for _ in range(runs):
            gpu_result = fastcv.median(img_torch)
        torch.cuda.synchronize()
        end = time.perf_counter()
        fc_time = (end - start) / runs * 1000

        results.append((size, cv_time, fc_time))
        print(f"OpenCV (CPU): {cv_time:.4f} ms | fastcv (CUDA): {fc_time:.4f} ms")

        if not saved_difference_image:
            gpu_result_np = gpu_result.cpu().numpy()
            diff_img = cv2.absdiff(cpu_result, gpu_result_np)
            cv2.imwrite("difference_map.jpg", diff_img)
            saved_difference_image = True

        print(f"--- Running Diagnostics for {size}x{size} ---")
        
        cpu_ref_cuda = torch.from_numpy(cpu_result).cuda()
        
        # gpu result vs cpu result image
        fastcv.median_diagnostics(gpu_result, cpu_ref_cuda)
    
    return results


if __name__ == "__main__":
    results = benchmark_median(sizes=[1024, 2048, 4096])
    
    print("\n=== Final Results ===")
    print("Size\t\tOpenCV (CPU)\tfastcv (CUDA)\tSpeedup")
    for size, cv_time, fc_time in results:
        speedup = cv_time / fc_time if fc_time > 0 else 0
        print(f"{size}x{size}\t{cv_time:.4f} ms\t{fc_time:.4f} ms\t{speedup:.2f}x")