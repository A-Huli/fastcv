import os
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

#Settings set to work on lightning.ai, version for windows can differ 
cxx_args = ['-O3', '-std=c++17']

# Ustawienia dla NVCC
nvcc_args = [
    '-O3',
    '-std=c++17',
    '-DCUDA_HAS_FP16=1',
    '-D__CUDA_NO_HALF_OPERATORS__',
    '-D__CUDA_NO_HALF_CONVERSIONS__',
    '-D__CUDA_NO_HALF2_OPERATORS__',
]

# W sekcji setup(...)
extra_compile_args={
    'cxx': cxx_args,
    'nvcc': nvcc_args,
}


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
		       "kernels/calchist.cu", #- tutaj dodaj twój plik
           ],
           extra_compile_args={
               "cxx": cxx_args,
               "nvcc": nvcc_args,
           },
       ),
   ],
   cmdclass={"build_ext": BuildExtension},
)
