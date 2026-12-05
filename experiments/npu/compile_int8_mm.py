"""Compile a batched XDNA 2 (NPU2) INT8 -> INT32 64x64x64 matmul kernel via IRON."""

from pathlib import Path
import shutil
import numpy as np

import aie.iron as iron
from aie.iron.device import NPU2
from aie.iron.kernels.linalg import mm
from aie.iron.algorithms.kernel_design import KernelDesign


def main():
    out_dir = Path(__file__).parent / "build"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Bind XDNA 2 (Strix Point / HX 370) target device
    iron.set_current_device(NPU2())

    # 30 batched 64x64x64 int8->int32 matmuls per dispatch
    # (15 primes p == 1 mod 4 x 2M complex Ozaki-II = 30 modular GEMMs)
    calls = 30
    dim_m = dim_k = dim_n = 64

    kernel = mm(
        dim_m=dim_m,
        dim_k=dim_k,
        dim_n=dim_n,
        input_dtype=np.int8,
        output_dtype=np.int32,
        vectorized=True,
    )
    kd = KernelDesign(kernel, calls=calls)
    design = kd.design()

    # Compile to .xclbin + instruction binary using bundled Peano (llvm-aie)
    xclbin_src, insts_src = design.compile()
    shutil.copy2(xclbin_src, out_dir / "mm_i8_i32_64_x30.xclbin")
    shutil.copy2(insts_src, out_dir / "mm_i8_i32_64_x30.insts.bin")
    print("Saved:", out_dir / "mm_i8_i32_64_x30.xclbin")
    print("Saved:", out_dir / "mm_i8_i32_64_x30.insts.bin")


if __name__ == "__main__":
    main()
