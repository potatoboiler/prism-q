"""8-column XDNA 2 (NPU2) Trainium-parity BF16->FP32 2M Ozaki-II 256x256x256 ZGEMM.

Computes a full 256x256x256 complex128 matrix multiply (e.g., MPS chi=256 contraction
or 8-qubit dense unitary x state matrix) in a SINGLE XDNA 2 NPU dispatch across all
8 Shim DMA columns (480 output 64x64 tiles x 4 in-tile K-accum steps = 1,920 BF16 GEMMs
= 1.007 GFLOPs per dispatch).

Exact FP32 accumulation check for K = 256 with primes p <= 509 (|r| <= 254):
  256 * 254^2 = 16,515,072 < 2^24 = 16,777,216  -> 100% EXACT in FP32!
  2*53 + log2(256) + 1 = 115 bits < 129.7 bits  -> FULL 53-bit complex128!

Run on Fedora 45 system Python 3.15 (numpy + pyxrt):
  source /opt/xilinx/xrt/setup.sh
  sudo prlimit --pid $$ --memlock=4294967296:4294967296
  python3 experiments/npu/ozaki2m_bf16_256_npu.py
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
import numpy as np

from ozaki2m_bf16_npu import (
    PRIMES,
    NUM_MOD,
    CALLS,
    SQRT_NEG1,
    INV2,
    INV2S,
    f32_to_bf16_u16,
    bf16_u16_to_f32,
    pack_a_4x8,
    pack_b_8x8,
    unpack_c_4x8,
    _center_mod_f32,
    _scale_complex_matrix,
    garner_crt_reconstruct,
)

DIM = 256
TILE = 64
GRID = DIM // TILE  # 4x4 tiles
NUM_COLS = 8
OUT_TILES_PER_COL = 60  # 8 * 60 = 480 = 30 moduli * 16 output tiles
K_TILES = 4
TILE_ELEMS = TILE * TILE  # 4096


def encode_2m_bf16_256(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, float]:
    """Encode 256x256 complex128 A, B into (8, 60, 4, 2, 4096) uint16 BF16 NPU stream."""
    ar, ai, sa = _scale_complex_matrix(a)
    br, bi, sb = _scale_complex_matrix(b)

    # First build packed 64x64 tiles for each of the 30 modular branches:
    # A_tiles: (30, 4_m, 4_k, 4096), B_tiles: (30, 4_k, 4_n, 4096)
    a_tiles = np.empty((CALLS, GRID, GRID, TILE_ELEMS), dtype=np.uint16)
    b_tiles = np.empty((CALLS, GRID, GRID, TILE_ELEMS), dtype=np.uint16)

    for idx, (p, s) in enumerate(zip(PRIMES, SQRT_NEG1)):
        ar_p = np.mod(ar, p)
        ai_p = np.mod(ai, p)
        br_p = np.mod(br, p)
        bi_p = np.mod(bi, p)

        for branch, sign in ((2 * idx, 1), (2 * idx + 1, -1)):
            am = f32_to_bf16_u16(_center_mod_f32(ar_p + sign * s * ai_p, p))
            bm = f32_to_bf16_u16(_center_mod_f32(br_p + sign * s * bi_p, p))
            # Split 256x256 into (4, 4, 64, 64) tiles and pack micro-tiles
            a_grid = am.reshape(GRID, TILE, GRID, TILE).transpose(0, 2, 1, 3).reshape(GRID * GRID, TILE, TILE)
            b_grid = bm.reshape(GRID, TILE, GRID, TILE).transpose(0, 2, 1, 3).reshape(GRID * GRID, TILE, TILE)
            a_tiles[branch] = pack_a_4x8(a_grid).reshape(GRID, GRID, TILE_ELEMS)
            b_tiles[branch] = pack_b_8x8(b_grid).reshape(GRID, GRID, TILE_ELEMS)

    # Assemble 480 output-tile jobs = (30 moduli, 4 m-tiles, 4 n-tiles), each with 4 (A_k, B_k) pairs
    # Layout: (30, 4, 4, 4_k, 2, 4096) -> reshape (8, 60, 4, 2, 4096)
    jobs = np.empty((CALLS, GRID, GRID, K_TILES, 2, TILE_ELEMS), dtype=np.uint16)
    # Broadcast A along n (axis 2) and B along m (axis 1)
    jobs[:, :, :, :, 0, :] = a_tiles[:, :, None, :, :]
    jobs[:, :, :, :, 1, :] = b_tiles[:, None, :, :, :].transpose(0, 1, 3, 2, 4)

    return jobs.reshape(NUM_COLS, OUT_TILES_PER_COL, K_TILES, 2, TILE_ELEMS), sa * sb


def decode_2m_f32_256(out_packed: np.ndarray, combined_scale: float) -> np.ndarray:
    """Decode (8, 60, 4096) float32 NPU output -> complex128 (256, 256)."""
    c_tiles = unpack_c_4x8(out_packed.reshape(CALLS * GRID * GRID, TILE_ELEMS))
    c_full = (
        c_tiles.reshape(CALLS, GRID, GRID, TILE, TILE)
        .transpose(0, 1, 3, 2, 4)
        .reshape(CALLS, DIM, DIM)
    )
    c_int = np.rint(c_full).astype(np.int64)

    res_r = np.empty((NUM_MOD, DIM, DIM), dtype=np.int64)
    res_i = np.empty((NUM_MOD, DIM, DIM), dtype=np.int64)
    for idx, (p, inv2, inv2s) in enumerate(zip(PRIMES, INV2, INV2S)):
        cp = np.mod(c_int[2 * idx], p)
        cm = np.mod(c_int[2 * idx + 1], p)
        res_r[idx] = np.mod((cp + cm) * inv2, p)
        res_i[idx] = np.mod((cp - cm) * inv2s, p)

    inv_scale = 1.0 / combined_scale
    cr = garner_crt_reconstruct(res_r, inv_scale)
    ci = garner_crt_reconstruct(res_i, inv_scale)
    return cr + 1j * ci


def run_cpu_emulated_8col(in_stream: np.ndarray) -> np.ndarray:
    """CPU reference mimicking the exact 8-col K=256 accumulating BF16->FP32 kernel."""
    flat = in_stream.reshape(CALLS * GRID * GRID, K_TILES, 2, TILE_ELEMS)
    out = np.zeros((CALLS * GRID * GRID, TILE, TILE), dtype=np.float32)
    for k in range(K_TILES):
        a_f32 = unpack_c_4x8(bf16_u16_to_f32(flat[:, k, 0, :]))
        b_f32 = (
            bf16_u16_to_f32(flat[:, k, 1, :])
            .reshape(-1, 8, 8, 8, 8)
            .transpose(0, 1, 3, 2, 4)
            .reshape(-1, TILE, TILE)
        )
        out += np.matmul(a_f32, b_f32).astype(np.float32)
    return pack_a_4x8(out).reshape(NUM_COLS, OUT_TILES_PER_COL, TILE_ELEMS)


class Npu8ColRunner:
    """XRT runner for mm_bf16_f32_8col_k256.xclbin on AMD XDNA 2."""

    def __init__(self, xclbin_path: Path, insts_path: Path):
        import pyxrt

        self.pyxrt = pyxrt
        self.device = pyxrt.device(0)
        self.xclbin = pyxrt.xclbin(str(xclbin_path))
        self.uuid = self.device.register_xclbin(self.xclbin)
        self.hw_ctx = pyxrt.hw_context(self.device, self.uuid)
        knames = [k.get_name() for k in self.xclbin.get_kernels()]
        self.kernel = pyxrt.kernel(self.hw_ctx, knames[0])

        insts_bytes = insts_path.read_bytes()
        self.insts_len = len(insts_bytes) // 4
        self.bo_insts = pyxrt.bo(
            self.device, len(insts_bytes), pyxrt.bo.flags.cacheable, self.kernel.group_id(1)
        )
        self.bo_insts.write(insts_bytes, 0)
        self.bo_insts.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)

        self.in_bytes = NUM_COLS * OUT_TILES_PER_COL * K_TILES * 2 * TILE_ELEMS * 2
        self.out_bytes = NUM_COLS * OUT_TILES_PER_COL * TILE_ELEMS * 4
        self.bo_in = pyxrt.bo(
            self.device, self.in_bytes, pyxrt.bo.flags.host_only, self.kernel.group_id(3)
        )
        self.bo_out = pyxrt.bo(
            self.device, self.out_bytes, pyxrt.bo.flags.host_only, self.kernel.group_id(4)
        )
        self.opcode = 3

    def run(self, in_stream: np.ndarray, *, sync_in: bool = True) -> np.ndarray:
        pyxrt = self.pyxrt
        if sync_in:
            raw_in = np.ascontiguousarray(in_stream, dtype=np.uint16).view(np.uint8).ravel()
            self.bo_in.write(raw_in, 0)
            self.bo_in.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)

        run_handle = self.kernel(
            self.opcode, self.bo_insts, self.insts_len, self.bo_in, self.bo_out
        )
        state = run_handle.wait()
        if state != pyxrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED:
            raise RuntimeError(f"NPU execution failed with state: {state}")

        self.bo_out.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE)
        raw_out = self.bo_out.read(self.out_bytes, 0)
        return np.frombuffer(raw_out, dtype=np.float32).reshape(
            NUM_COLS, OUT_TILES_PER_COL, TILE_ELEMS
        ).copy()


def main():
    parser = argparse.ArgumentParser(description="8-col XDNA 2 BF16 2M Ozaki-II 256x256 ZGEMM")
    parser.add_argument("--cpu-only", action="store_true", help="Emulate NPU on CPU")
    parser.add_argument("--iters", type=int, default=15, help="Benchmark iterations")
    args = parser.parse_args()

    build_dir = Path(__file__).parent / "build"
    xclbin_path = build_dir / "mm_bf16_f32_8col_k256.xclbin"
    insts_path = build_dir / "mm_bf16_f32_8col_k256.insts.bin"

    rng = np.random.default_rng(7)
    z = rng.standard_normal((DIM, DIM)) + 1j * rng.standard_normal((DIM, DIM))
    u, _ = np.linalg.qr(z)  # 8-qubit Haar-random unitary (256x256)
    psi = rng.standard_normal((DIM, DIM)) + 1j * rng.standard_normal((DIM, DIM))
    psi /= np.linalg.norm(psi, axis=0, keepdims=True)

    # Benchmark CPU complex128 ZGEMM (NumPy/OpenBLAS on HX 370)
    _ = u @ psi
    cpu_times = []
    for _ in range(args.iters):
        ts = time.perf_counter()
        ref = u @ psi
        cpu_times.append((time.perf_counter() - ts) * 1e3)
    t_cpu_zgemm = float(np.median(cpu_times))
    cpu_zgemm_gflops = (8 * DIM**3) / (t_cpu_zgemm * 1e-3) / 1e9

    t0 = time.perf_counter()
    in_stream, combined_scale = encode_2m_bf16_256(u, psi)
    t_enc = (time.perf_counter() - t0) * 1e3

    bf16_flops = CALLS * 2 * DIM**3  # 1.0066 GFLOPs

    if args.cpu_only:
        t1 = time.perf_counter()
        out_packed = run_cpu_emulated_8col(in_stream)
        t_exec_full = t_exec_kernel = (time.perf_counter() - t1) * 1e3
        mode = "CPU-emulated 8-col BF16->FP32"
    else:
        runner = Npu8ColRunner(xclbin_path, insts_path)
        out_packed = runner.run(in_stream, sync_in=True)
        cpu_f32 = run_cpu_emulated_8col(in_stream)
        max_f32_diff = float(np.max(np.abs(out_packed - cpu_f32)))
        print(f"Raw NPU vs CPU fp32 max diff (1,920x 64^3): {max_f32_diff:.3e}")
        assert max_f32_diff == 0.0, f"NPU mismatch: {max_f32_diff}"

        # Benchmark with full host->device BO write+sync
        full_times = []
        for _ in range(args.iters):
            ts = time.perf_counter()
            out_packed = runner.run(in_stream, sync_in=True)
            full_times.append((time.perf_counter() - ts) * 1e3)
        t_exec_full = float(np.median(full_times))

        # Benchmark steady-state kernel+drain (BO already resident)
        kern_times = []
        for _ in range(args.iters):
            ts = time.perf_counter()
            _ = runner.run(in_stream, sync_in=False)
            kern_times.append((time.perf_counter() - ts) * 1e3)
        t_exec_kernel = float(np.median(kern_times))
        mode = "XDNA 2 NPU 8-col BF16->FP32 (live, Trainium-parity)"

    t2 = time.perf_counter()
    got = decode_2m_f32_256(out_packed, combined_scale)
    t_dec = (time.perf_counter() - t2) * 1e3

    rel_err = float(np.linalg.norm(got - ref) / np.linalg.norm(ref))
    max_err = float(np.max(np.abs(got - ref)))

    print(f"Mode:                     {mode}")
    print(f"Matrix shape:             256x256x256 complex128 (8-qubit unitary x state)")
    print(f"Relative L2 error:        {rel_err:.3e}  (complex128 eps = 2.22e-16)")
    print(f"Max abs error:            {max_err:.3e}")
    print(f"CPU OpenBLAS ZGEMM:       {t_cpu_zgemm:.3f} ms  ({cpu_zgemm_gflops:.1f} GFLOPS fp64)")
    print(f"NPU 8-col (w/ BO write):  {t_exec_full:.3f} ms  ({bf16_flops / (t_exec_full*1e-3) / 1e9:.1f} GFLOPS bf16)")
    print(f"NPU 8-col (resident BO):  {t_exec_kernel:.3f} ms  ({bf16_flops / (t_exec_kernel*1e-3) / 1e9:.1f} GFLOPS bf16)")
    print(f"Host encode / CRT decode: {t_enc:.1f} ms / {t_dec:.1f} ms (Python/NumPy)")


if __name__ == "__main__":
    main()
