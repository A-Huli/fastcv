import os
import torch.utils.cpp_extension
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

# Force paths
cuda_path = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8"
os.environ["CUDA_HOME"] = cuda_path
os.environ["CUDA_PATH"] = cuda_path
torch.utils.cpp_extension.CUDA_HOME = cuda_path

setup(
    name="fastcv",
    ext_modules=[
        CUDAExtension(
            name="fastcv",
            sources=[
                "kernels/grayscale.cu",
                "kernels/box_blur.cu",
                "kernels/sobel.cu",
                "kernels/dilation.cu",
                "kernels/erosion.cu",
                "kernels/gaussian_blur.cu",
                "kernels/module.cpp",
            ],
            extra_compile_args={
                "cxx": [
                    "/O2",
                    "/std:c++17",
                    "/D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH",
                    "/permissive-", 
                ],
                "nvcc": [
                    "-O2",
                    "-allow-unsupported-compiler",
                    "-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH",
                    "-D__CUDA_NO_HALF_OPERATORS__",
                    "-D__CUDA_NO_HALF_CONVERSIONS__",
                    "-DNOMINMAX",
                    "--extended-lambda",
                    "-Xcompiler", "/std:c++17",
                    "-Xcompiler", "/permissive-",
                    "-Xcompiler", "/Zc:__cplusplus",
                ]
            },
        ),
    ],
    cmdclass={"build_ext": BuildExtension.with_options(use_ninja=False)},
)