"""Compile an 8-column parallel XDNA 2 (NPU2) BF16->FP32 K=256 accumulating GEMM kernel.

Executes a full 256x256x256 complex128 2M Ozaki-II ZGEMM (30 moduli x 16 output tiles = 480
output 64x64 tiles, each accumulating 4 K-tiles of 64x64x64 in L1 FP32 = 1,920 GEMMs = 1.007 GFLOPs)
in a SINGLE XDNA 2 NPU dispatch across all 8 Shim DMA columns in parallel.
"""

from pathlib import Path
import shutil
import numpy as np
from ml_dtypes import bfloat16

import aie.iron as iron
from aie.iron.controlflow import range_
from aie.iron.dataflow import ObjectFifo
from aie.iron.device import NPU2, Tile
from aie.iron.kernels.linalg import mm
from aie.iron.program import Program
from aie.iron.runtime import Runtime
from aie.iron.worker import Worker
from aie.helpers.taplib import TensorAccessPattern
from aie.utils.compile.jit import In, Out

NUM_COLS = 8
OUT_TILES_PER_COL = 60  # 8 * 60 = 480 = 30 Ozaki-II moduli * 16 (4x4) output tiles
K_TILES = 4             # 4 * 64 = K = 256 accumulated inside AIE2P tile L1 SRAM
TILE_ELEMS = 64 * 64    # 4096

IN_ELEMS_PER_COL = OUT_TILES_PER_COL * K_TILES * 2 * TILE_ELEMS
OUT_ELEMS_PER_COL = OUT_TILES_PER_COL * TILE_ELEMS
TOTAL_IN_ELEMS = NUM_COLS * IN_ELEMS_PER_COL
TOTAL_OUT_ELEMS = NUM_COLS * OUT_ELEMS_PER_COL


@iron.jit
def bf16_gemm_8col_k256(in_buf: In, out_buf: Out):
    device = NPU2()
    iron.set_current_device(device)

    mm_kernel = mm(
        dim_m=64,
        dim_k=64,
        dim_n=64,
        input_dtype=bfloat16,
        output_dtype=np.float32,
        vectorized=True,
    )
    zero_kernel = mm_kernel.zero

    tile_in_ty = np.ndarray[(TILE_ELEMS,), np.dtype[bfloat16]]
    tile_out_ty = np.ndarray[(TILE_ELEMS,), np.dtype[np.float32]]

    in_fifos = []
    out_fifos = []
    workers = []

    def core_body(of_in, of_out, zero_fn, mm_fn):
        for _ in range_(OUT_TILES_PER_COL):
            elem_c = of_out.acquire(1)
            zero_fn(elem_c)
            for _ in range_(K_TILES):
                elem_a, elem_b = of_in.acquire(2)
                mm_fn(elem_a, elem_b, elem_c)
                of_in.release(2)
            of_out.release(1)

    for col in range(NUM_COLS):
        # Depth 4 on input (double-buffered pairs of A,B), depth 2 on output (double-buffered C)
        of_in = ObjectFifo(tile_in_ty, depth=4, name=f"in_col{col}")
        of_out = ObjectFifo(tile_out_ty, depth=2, name=f"out_col{col}")
        in_fifos.append(of_in)
        out_fifos.append(of_out)
        workers.append(
            Worker(
                core_body,
                [of_in.cons(), of_out.prod(), zero_kernel, mm_kernel],
                tile=Tile(col, 2),
            )
        )

    host_in_ty = np.ndarray[(TOTAL_IN_ELEMS,), np.dtype[bfloat16]]
    host_out_ty = np.ndarray[(TOTAL_OUT_ELEMS,), np.dtype[np.float32]]

    def sequence(h_in, h_out, *handles):
        in_handles = handles[:NUM_COLS]
        out_handles = handles[NUM_COLS:]
        # Issue all 8 column fills in parallel across Shim columns 0..7
        for col, h in enumerate(in_handles):
            tap_in = TensorAccessPattern(
                tensor_dims=[TOTAL_IN_ELEMS],
                offset=col * IN_ELEMS_PER_COL,
                sizes=[1, 1, 1, IN_ELEMS_PER_COL],
                strides=[0, 0, 0, 1],
            )
            h.fill(h_in, tap=tap_in)
        # Drain all 8 columns in parallel, waiting on completion
        for col, h in enumerate(out_handles):
            tap_out = TensorAccessPattern(
                tensor_dims=[TOTAL_OUT_ELEMS],
                offset=col * OUT_ELEMS_PER_COL,
                sizes=[1, 1, 1, OUT_ELEMS_PER_COL],
                strides=[0, 0, 0, 1],
            )
            h.drain(h_out, tap=tap_out, wait=True)

    rt = Runtime(
        sequence,
        [host_in_ty, host_out_ty]
        + [f.prod() for f in in_fifos]
        + [f.cons() for f in out_fifos],
    )
    prog = Program(device, rt, workers=workers)
    return prog.resolve_program()


def main():
    out_dir = Path(__file__).parent / "build"
    out_dir.mkdir(parents=True, exist_ok=True)

    iron.set_current_device(NPU2())
    xclbin_src, insts_src = bf16_gemm_8col_k256.compile()
    shutil.copy2(xclbin_src, out_dir / "mm_bf16_f32_8col_k256.xclbin")
    shutil.copy2(insts_src, out_dir / "mm_bf16_f32_8col_k256.insts.bin")
    print("Saved:", out_dir / "mm_bf16_f32_8col_k256.xclbin")
    print("Saved:", out_dir / "mm_bf16_f32_8col_k256.insts.bin")


if __name__ == "__main__":
    main()
