"""Compile a 32-tile (4x8) full-array XDNA 2 (NPU2) BF16->FP32 K=256 GEMM kernel.

Uses 100% of the HX 370 XDNA 2 NPU (all 8 columns x 4 compute tiles = 32 AIE2P tiles):
  - Each column processes 15 (modulus, n_tile) groups (8 * 15 = 120 = 30 moduli * 4 n_tiles).
  - Within each column, the 4 compute tiles (rows 2..5) compute all 4 m-tiles in parallel:
      * A slab (4 * 4096 bf16) -> MemTile split -> 1 tile per row
      * B tile (4096 bf16)     -> hardware stream-switch broadcast to all 4 rows (4x less B DMA!)
      * C tiles (4 * 4096 f32) -> MemTile join -> 1 S2MM channel per column
  - Each tile accumulates K_TILES = 4 (K = 256) in L1 FP32 SRAM.
  - Total work per dispatch: 1,920 64x64x64 BF16 GEMMs = 1.007 GFLOPs (full 256x256x256 ZGEMM).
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
NUM_ROWS = 4            # 8 * 4 = 32 AIE2P compute tiles (100% of XDNA 2 array)
GROUPS_PER_COL = 15     # 8 * 15 = 120 = 30 Ozaki-II moduli * 4 n_tiles
K_TILES = 4             # K = 256 accumulated in L1 FP32
TILE_ELEMS = 64 * 64    # 4096

A_SLAB_ELEMS = NUM_ROWS * TILE_ELEMS               # 16384 bf16 (32 KB)
C_SLAB_ELEMS = NUM_ROWS * TILE_ELEMS               # 16384 f32  (64 KB)

A_ELEMS_PER_COL = GROUPS_PER_COL * K_TILES * A_SLAB_ELEMS
B_ELEMS_PER_COL = GROUPS_PER_COL * K_TILES * TILE_ELEMS
C_ELEMS_PER_COL = GROUPS_PER_COL * C_SLAB_ELEMS

TOTAL_A_ELEMS = NUM_COLS * A_ELEMS_PER_COL
TOTAL_B_ELEMS = NUM_COLS * B_ELEMS_PER_COL
TOTAL_C_ELEMS = NUM_COLS * C_ELEMS_PER_COL


@iron.jit
def bf16_gemm_32tile_k256(a_buf: In, b_buf: In, c_buf: Out):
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
    a_slab_ty = np.ndarray[(A_SLAB_ELEMS,), np.dtype[bfloat16]]
    tile_out_ty = np.ndarray[(TILE_ELEMS,), np.dtype[np.float32]]
    c_slab_ty = np.ndarray[(C_SLAB_ELEMS,), np.dtype[np.float32]]

    a_in_fifos = []
    b_in_fifos = []
    c_out_fifos = []
    workers = []

    def core_body(of_a, of_b, of_c, zero_fn, mm_fn):
        for _ in range_(GROUPS_PER_COL):
            elem_c = of_c.acquire(1)
            zero_fn(elem_c)
            for _ in range_(K_TILES):
                elem_a = of_a.acquire(1)
                elem_b = of_b.acquire(1)
                mm_fn(elem_a, elem_b, elem_c)
                of_a.release(1)
                of_b.release(1)
            of_c.release(1)

    for col in range(NUM_COLS):
        mem_tile = Tile(col, 1)

        # A: Shim -> MemTile split into 4 compute tiles
        of_a_l3 = ObjectFifo(a_slab_ty, depth=2, name=f"a_l3_c{col}")
        of_a_rows = of_a_l3.cons().split(
            offsets=[r * TILE_ELEMS for r in range(NUM_ROWS)],
            tile=mem_tile,
            obj_types=[tile_in_ty] * NUM_ROWS,
            depths=[2] * NUM_ROWS,
            names=[f"a_c{col}_r{r}" for r in range(NUM_ROWS)],
        )

        # B: Shim -> MemTile forward -> broadcast to all 4 compute tiles in column
        of_b_l3 = ObjectFifo(tile_in_ty, depth=2, name=f"b_l3_c{col}")
        of_b_l2 = of_b_l3.cons().forward(tile=mem_tile, depth=2, name=f"b_l2_c{col}")

        # C: 4 compute tiles -> MemTile join -> Shim
        # depth=1 on compute tile L1 (16 KB) so A(2x8KB) + B(2x8KB) + C(16KB) + stack(1KB) = 49KB <= 64KB
        of_c_l3 = ObjectFifo(c_slab_ty, depth=2, name=f"c_l3_c{col}")
        of_c_rows = of_c_l3.prod().join(
            offsets=[r * TILE_ELEMS for r in range(NUM_ROWS)],
            tile=mem_tile,
            obj_types=[tile_out_ty] * NUM_ROWS,
            depths=[1] * NUM_ROWS,
            names=[f"c_c{col}_r{r}" for r in range(NUM_ROWS)],
        )

        a_in_fifos.append(of_a_l3)
        b_in_fifos.append(of_b_l3)
        c_out_fifos.append(of_c_l3)

        for r in range(NUM_ROWS):
            workers.append(
                Worker(
                    core_body,
                    [
                        of_a_rows[r].cons(),
                        of_b_l2.cons(),
                        of_c_rows[r].prod(),
                        zero_kernel,
                        mm_kernel,
                    ],
                    tile=Tile(col, 2 + r),
                )
            )

    host_a_ty = np.ndarray[(TOTAL_A_ELEMS,), np.dtype[bfloat16]]
    host_b_ty = np.ndarray[(TOTAL_B_ELEMS,), np.dtype[bfloat16]]
    host_c_ty = np.ndarray[(TOTAL_C_ELEMS,), np.dtype[np.float32]]

    def sequence(h_a, h_b, h_c, *handles):
        a_h = handles[0:NUM_COLS]
        b_h = handles[NUM_COLS : 2 * NUM_COLS]
        c_h = handles[2 * NUM_COLS : 3 * NUM_COLS]

        for col in range(NUM_COLS):
            a_h[col].fill(
                h_a,
                tap=TensorAccessPattern(
                    tensor_dims=[TOTAL_A_ELEMS],
                    offset=col * A_ELEMS_PER_COL,
                    sizes=[1, 1, 1, A_ELEMS_PER_COL],
                    strides=[0, 0, 0, 1],
                ),
            )
            b_h[col].fill(
                h_b,
                tap=TensorAccessPattern(
                    tensor_dims=[TOTAL_B_ELEMS],
                    offset=col * B_ELEMS_PER_COL,
                    sizes=[1, 1, 1, B_ELEMS_PER_COL],
                    strides=[0, 0, 0, 1],
                ),
            )

        for col in range(NUM_COLS):
            c_h[col].drain(
                h_c,
                tap=TensorAccessPattern(
                    tensor_dims=[TOTAL_C_ELEMS],
                    offset=col * C_ELEMS_PER_COL,
                    sizes=[1, 1, 1, C_ELEMS_PER_COL],
                    strides=[0, 0, 0, 1],
                ),
                wait=True,
            )

    rt = Runtime(
        sequence,
        [host_a_ty, host_b_ty, host_c_ty]
        + [f.prod() for f in a_in_fifos]
        + [f.prod() for f in b_in_fifos]
        + [f.cons() for f in c_out_fifos],
    )
    prog = Program(device, rt, workers=workers)
    return prog.resolve_program()


def main():
    out_dir = Path(__file__).parent / "build"
    out_dir.mkdir(parents=True, exist_ok=True)

    iron.set_current_device(NPU2())
    xclbin_src, insts_src = bf16_gemm_32tile_k256.compile()
    shutil.copy2(xclbin_src, out_dir / "mm_bf16_f32_32tile_k256.xclbin")
    shutil.copy2(insts_src, out_dir / "mm_bf16_f32_32tile_k256.insts.bin")
    print("Saved:", out_dir / "mm_bf16_f32_32tile_k256.xclbin")
    print("Saved:", out_dir / "mm_bf16_f32_32tile_k256.insts.bin")


if __name__ == "__main__":
    main()
