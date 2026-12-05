"""2M Ozaki-II complex128 64x64x64 GEMM on AMD XDNA 2 (HX 370) via XRT + IRON.

Uses 15 primes p == 1 (mod 4) <= 256 (s^2 == -1 mod p) so each complex128
matmul reduces to 30 real int8->int32 64x64x64 GEMMs executed in a SINGLE
XDNA 2 NPU dispatch (mm_i8_i32_64_x30.xclbin).

Run on Fedora 45 system Python 3.15 (which has both numpy and pyxrt):
  source /opt/xilinx/xrt/setup.sh
  sudo prlimit --pid $$ --memlock=4294967296:4294967296
  python3 experiments/npu/ozaki2m_npu.py
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
import numpy as np

# 15 largest primes p == 1 (mod 4) with p <= 256.
# Centered residues lie in [-(p-1)/2, +(p-1)/2] <= [-120, +120] -> exact int8.
# Product M = prod(PRIMES) has ~108.7 bits, supporting 50-bit integer mantissas
# for K = 64 (2*50 + log2(64) + 1 = 107 < 108.7 bits).
PRIMES = [241, 233, 229, 197, 193, 181, 173, 157, 149, 137, 113, 109, 101, 97, 89]
NUM_MOD = len(PRIMES)
CALLS = 2 * NUM_MOD  # 30 modular int8 GEMMs per 2M complex128 GEMM
TILE = 64
SCALE_BITS = 50  # 2^50 scaling -> ~1e-15 relative precision


def _find_sqrt_neg1(p: int) -> int:
    for s in range(2, p):
        if (s * s) % p == p - 1:
            return s
    raise ValueError(f"No sqrt(-1) mod {p}")


SQRT_NEG1 = [_find_sqrt_neg1(p) for p in PRIMES]
INV2 = [pow(2, -1, p) for p in PRIMES]
INV2S = [pow((2 * s) % p, -1, p) for p, s in zip(PRIMES, SQRT_NEG1)]

# Precompute Garner CRT constants in exact Python int
_PROD_M = 1
for _p in PRIMES:
    _PROD_M *= _p
_HALF_M = _PROD_M // 2

_GARNER_INV: list[list[int]] = []
for _i in range(NUM_MOD):
    _row = []
    for _j in range(_i):
        _row.append(pow(PRIMES[_j], -1, PRIMES[_i]))
    _GARNER_INV.append(_row)

_GARNER_PREFIX = [1]
for _p in PRIMES[:-1]:
    _GARNER_PREFIX.append(_GARNER_PREFIX[-1] * _p)


def pack_8x8(mat_batch: np.ndarray) -> np.ndarray:
    """Pack (B, 64, 64) row-major -> (B, 4096) in 8x8 AIE2P micro-tile order."""
    b = mat_batch.shape[0]
    return mat_batch.reshape(b, 8, 8, 8, 8).transpose(0, 1, 3, 2, 4).reshape(b, 4096)


def unpack_8x8(flat_batch: np.ndarray) -> np.ndarray:
    """Unpack (B, 4096) 8x8 AIE2P micro-tiles -> (B, 64, 64) row-major."""
    b = flat_batch.shape[0]
    return flat_batch.reshape(b, 8, 8, 8, 8).transpose(0, 1, 3, 2, 4).reshape(b, 64, 64)


def _center_mod(x: np.ndarray, p: int) -> np.ndarray:
    """Map integers x to centered residues in [-(p-1)//2, +(p-1)//2] as int8."""
    r = np.mod(x, p)
    half = p // 2
    r = np.where(r > half, r - p, r)
    return r.astype(np.int8)


def _scale_complex_matrix(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Scale complex128 matrix to exact int64 real/imag arrays with max ~2^SCALE_BITS."""
    max_abs = float(max(np.max(np.abs(mat.real)), np.max(np.abs(mat.imag)), 1e-300))
    # Use a power-of-2 exponent so scaling is exact in IEEE-754 float64
    exp = int(np.ceil(np.log2(max_abs)))
    scale = float(2.0 ** (SCALE_BITS - exp))
    r_int = np.rint(mat.real * scale).astype(np.int64)
    i_int = np.rint(mat.imag * scale).astype(np.int64)
    return r_int, i_int, scale


def encode_2m_batch(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, float]:
    """Encode complex128 A, B (64x64) into interleaved (30, 2, 4096) int8 buffer."""
    ar, ai, sa = _scale_complex_matrix(a)
    br, bi, sb = _scale_complex_matrix(b)

    a_batch = np.empty((CALLS, TILE, TILE), dtype=np.int8)
    b_batch = np.empty((CALLS, TILE, TILE), dtype=np.int8)

    for idx, (p, s) in enumerate(zip(PRIMES, SQRT_NEG1)):
        # Reduce to [0, p-1] first so s * imag never overflows int64
        ar_p = np.mod(ar, p)
        ai_p = np.mod(ai, p)
        br_p = np.mod(br, p)
        bi_p = np.mod(bi, p)

        # + branch (slot 2*idx): A_+ = A_r + s*A_i, B_+ = B_r + s*B_i
        a_batch[2 * idx] = _center_mod(ar_p + s * ai_p, p)
        b_batch[2 * idx] = _center_mod(br_p + s * bi_p, p)

        # - branch (slot 2*idx + 1): A_- = A_r - s*A_i, B_- = B_r - s*B_i
        a_batch[2 * idx + 1] = _center_mod(ar_p - s * ai_p, p)
        b_batch[2 * idx + 1] = _center_mod(br_p - s * bi_p, p)

    # Interleave (A_c, B_c) in 8x8 AIE2P micro-tile layout -> (30, 2, 4096) int8
    packed = np.empty((CALLS, 2, 4096), dtype=np.int8)
    packed[:, 0, :] = pack_8x8(a_batch)
    packed[:, 1, :] = pack_8x8(b_batch)
    return packed, sa * sb


def garner_crt_reconstruct(residues: np.ndarray, inv_scale: float) -> np.ndarray:
    """Sign-aware exact Garner CRT reconstruction from (NUM_MOD, 64, 64) mod p_i."""
    # Garner mixed-radix coefficients v[i] in [0, p_i - 1], vectorized in int64
    v = np.empty((NUM_MOD, TILE, TILE), dtype=np.int64)
    v[0] = residues[0]
    for i in range(1, NUM_MOD):
        p = PRIMES[i]
        t = residues[i].copy()
        for j in range(i):
            t = np.mod((t - v[j]) * _GARNER_INV[i][j], p)
        v[i] = t

    # Accumulate exact big-int value in object array (4096 elements) and sign-center
    out = np.empty((TILE, TILE), dtype=np.float64)
    v_flat = v.reshape(NUM_MOD, -1)
    out_flat = out.ravel()
    half_m = _HALF_M
    prod_m = _PROD_M
    prefixes = _GARNER_PREFIX

    for k in range(TILE * TILE):
        acc = int(v_flat[0, k])
        for i in range(1, NUM_MOD):
            acc += int(v_flat[i, k]) * prefixes[i]
        if acc > half_m:
            acc -= prod_m
        out_flat[k] = acc * inv_scale
    return out


def decode_2m_batch(out_packed: np.ndarray, combined_scale: float) -> np.ndarray:
    """Decode (30, 4096) int32 NPU output back to complex128 (64, 64)."""
    c_batch = unpack_8x8(out_packed)  # (30, 64, 64) int32
    res_r = np.empty((NUM_MOD, TILE, TILE), dtype=np.int64)
    res_i = np.empty((NUM_MOD, TILE, TILE), dtype=np.int64)

    for idx, (p, inv2, inv2s) in enumerate(zip(PRIMES, INV2, INV2S)):
        cp = np.mod(c_batch[2 * idx].astype(np.int64), p)
        cm = np.mod(c_batch[2 * idx + 1].astype(np.int64), p)
        res_r[idx] = np.mod((cp + cm) * inv2, p)
        res_i[idx] = np.mod((cp - cm) * inv2s, p)

    inv_scale = 1.0 / combined_scale
    cr = garner_crt_reconstruct(res_r, inv_scale)
    ci = garner_crt_reconstruct(res_i, inv_scale)
    return cr + 1j * ci


def run_cpu_emulated_npu(in_packed: np.ndarray) -> np.ndarray:
    """CPU reference mimicking the exact 30x 64x64x64 int8->int32 NPU kernel."""
    a_batch = unpack_8x8(in_packed[:, 0, :]).astype(np.int32)
    b_batch = unpack_8x8(in_packed[:, 1, :]).astype(np.int32)
    c_batch = np.matmul(a_batch, b_batch)  # exact int32
    return pack_8x8(c_batch)


class NpuInt8MatmulRunner:
    """Thin XRT runner for mm_i8_i32_64_x30.xclbin on AMD XDNA 2."""

    def __init__(self, xclbin_path: Path, insts_path: Path):
        import pyxrt

        self.pyxrt = pyxrt
        self.device = pyxrt.device(0)
        self.xclbin = pyxrt.xclbin(str(xclbin_path))
        self.uuid = self.device.register_xclbin(self.xclbin)
        self.hw_ctx = pyxrt.hw_context(self.device, self.uuid)

        # Kernel name in IRON-generated xclbins is typically "MLIR_AIE"
        knames = [k.get_name() for k in self.xclbin.get_kernels()]
        kname = knames[0]
        self.kernel = pyxrt.kernel(self.hw_ctx, kname)

        insts_bytes = insts_path.read_bytes()
        self.insts_len = len(insts_bytes) // 4
        self.bo_insts = pyxrt.bo(
            self.device,
            len(insts_bytes),
            pyxrt.bo.flags.cacheable,
            self.kernel.group_id(1),
        )
        self.bo_insts.write(insts_bytes, 0)
        self.bo_insts.sync(pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)

        self.in_bytes = CALLS * 2 * 4096
        self.out_bytes = CALLS * 4096 * 4
        self.bo_in = pyxrt.bo(
            self.device,
            self.in_bytes,
            pyxrt.bo.flags.host_only,
            self.kernel.group_id(3),
        )
        self.bo_out = pyxrt.bo(
            self.device,
            self.out_bytes,
            pyxrt.bo.flags.host_only,
            self.kernel.group_id(4),
        )
        self.opcode = 3

    def run(self, in_packed: np.ndarray) -> np.ndarray:
        pyxrt = self.pyxrt
        raw_in = np.ascontiguousarray(in_packed, dtype=np.int8).view(np.uint8).ravel()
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
        return np.frombuffer(raw_out, dtype=np.int32).reshape(CALLS, 4096).copy()


def main():
    parser = argparse.ArgumentParser(description="2M Ozaki-II complex128 64x64 GEMM on XDNA 2 NPU")
    parser.add_argument("--cpu-only", action="store_true", help="Emulate NPU INT8 matmul on CPU")
    parser.add_argument("--iters", type=int, default=20, help="Benchmark iterations")
    args = parser.parse_args()

    build_dir = Path(__file__).parent / "build"
    xclbin_path = build_dir / "mm_i8_i32_64_x30.xclbin"
    insts_path = build_dir / "mm_i8_i32_64_x30.insts.bin"

    # Generate a Haar-random 6-qubit unitary (64x64) x random complex128 matrix (64x64)
    rng = np.random.default_rng(42)
    z = rng.standard_normal((TILE, TILE)) + 1j * rng.standard_normal((TILE, TILE))
    u, _ = np.linalg.qr(z)  # exact 6-qubit unitary
    psi = rng.standard_normal((TILE, TILE)) + 1j * rng.standard_normal((TILE, TILE))
    psi /= np.linalg.norm(psi, axis=0, keepdims=True)

    ref = u @ psi

    t0 = time.perf_counter()
    in_packed, combined_scale = encode_2m_batch(u, psi)
    t_enc = (time.perf_counter() - t0) * 1e3

    if args.cpu_only:
        t1 = time.perf_counter()
        out_packed = run_cpu_emulated_npu(in_packed)
        t_exec = (time.perf_counter() - t1) * 1e3
        mode = "CPU-emulated INT8"
    else:
        runner = NpuInt8MatmulRunner(xclbin_path, insts_path)
        # Warmup + raw NPU INT8 correctness check
        out_packed = runner.run(in_packed)
        cpu_int32 = run_cpu_emulated_npu(in_packed)
        max_int_diff = int(np.max(np.abs(out_packed - cpu_int32)))
        print(f"Raw NPU vs CPU int32 max diff (30x 64x64x64): {max_int_diff}")
        assert max_int_diff == 0, f"NPU INT8 matmul mismatch: max diff {max_int_diff}"

        # Benchmark raw NPU dispatch
        times = []
        for _ in range(args.iters):
            ts = time.perf_counter()
            out_packed = runner.run(in_packed)
            times.append((time.perf_counter() - ts) * 1e3)
        t_exec = float(np.median(times))
        mode = "XDNA 2 NPU (live)"

    t2 = time.perf_counter()
    got = decode_2m_batch(out_packed, combined_scale)
    t_dec = (time.perf_counter() - t2) * 1e3

    rel_err = float(np.linalg.norm(got - ref) / np.linalg.norm(ref))
    max_err = float(np.max(np.abs(got - ref)))

    # 30 * 2 * 64^3 = 15.73M int8 ops per dispatch
    int8_gops = (CALLS * 2 * TILE**3) / (t_exec * 1e-3) / 1e9
    print(f"Mode:                 {mode}")
    print(f"Relative L2 error:    {rel_err:.3e}  (complex128 eps = 2.22e-16)")
    print(f"Max abs error:        {max_err:.3e}")
    print(f"Encode (host):        {t_enc:.3f} ms")
    print(f"30x INT8 GEMM exec:   {t_exec:.3f} ms  ({int8_gops:.2f} GOPS effective on 1 tile)")
    print(f"Decode CRT (host):    {t_dec:.3f} ms")


if __name__ == "__main__":
    main()
