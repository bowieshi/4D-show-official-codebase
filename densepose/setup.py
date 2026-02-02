from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name="tile_render",
    ext_modules=[
        CUDAExtension(
            name="tile_render",
            sources=["tile_cpp.cpp", "tile_cuda.cu"],
            define_macros=[("TORCH_USE_CUDA_DSA", "1")],
            extra_compile_args={
                "cxx": ["-O3", "-std=c++17"],
                "nvcc": ["-O3", "--use_fast_math", "-G", "-lineinfo"],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
