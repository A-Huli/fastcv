from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name='fastcv',
    version='0.1',
    packages=[],
    ext_modules=[
        CUDAExtension(
            name='fastcv', 
            sources=['histo_2d.cu'],
            extra_compile_args={
                'cxx': ['-O3'],
                'nvcc': ['-O3', '--extended-lambda'] # DODANO: --extended-lambda
            }
        ),
    ],
    cmdclass={
        'build_ext': BuildExtension
    }
)
