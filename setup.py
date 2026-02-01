import os
import subprocess
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

def get_opencv_flags():
    try:
        includes = subprocess.check_output(['pkg-config', '--cflags-only-I', 'opencv4']).decode('utf-8').replace('-I', '').split()
        libs = subprocess.check_output(['pkg-config', '--libs', 'opencv4']).decode('utf-8').split()
        return includes, libs
    except:
        return [], []

opencv_includes, opencv_libs = get_opencv_flags()

nvcc_args = [
   "-O2",
   "-std=c++17",
   "-D__CUDA_NO_HALF_OPERATORS__",
   "-D__CUDA_NO_HALF_CONVERSIONS__",
   "-D__CUDA_NO_HALF2_OPERATORS__",
   "--extended-lambda",
]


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
                "kernels/module.cpp",
                "kernels/templateMatching.cu",
            ],
            include_dirs=opencv_includes,
            extra_compile_args={"cxx": ["-O2"], "nvcc" : nvcc_args},
            libraries=['opencv_core', 'opencv_imgproc']
        ),
    ],
    cmdclass={"build_ext": BuildExtension},
)
