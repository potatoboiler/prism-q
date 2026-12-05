"""Trainium-parity BF16 -> FP32 2M Ozaki-II complex128 64x64x64 GEMM on AMD XDNA 2.

Why BF16 instead of INT8:
  1. 100% numerical parity with AWS Trainium2 & Trainium3 (which have no INT8 TensorE,
     but run BF16 -> FP32 at 667-671 TFLOPS/chip).
  2. BF16 represents every integer in [-256, +256] EXACTLY (wider than INT8 [-128, 127]),
     allowing 15 primes p == 1 (mod 4) <= 509 (product ~129.7 bits -> full 53-bit
     IEEE-754 complex128 precision, exact FP32 accumulation for K=64 since
     64 * 254^2 = 4,129,024 < 2^24 = 16,777,216).

Run on Fedora 45 system Python 3.15 (numpy + pyxrt, no ml_dtypes needed):
  source /opt/xilinx/xrt/setup.sh
  sudo prlimit --pid $$ --memlock=4294967296:4294967296
  python3 experiments/npu/ozaki2m_bf16_npu.py
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
import numpy as np

# 15 largest primes p == 1 (mod 4) with p <= 509.
# Centered residues lie in [-254, +254] -> 100% exact in BF16!
# Product M has ~129.7 bits -> full 53-bit FP64 mantissas (2*53 + 6 + 1 = 113 << 129.7).
PRIMES = [509, 461, 457, 449, 433, 421, 409, 401, 397, 389, 373, 353, 349, 337, 317]
NUM_MOD = len(PRIMES)
CALLS = 2 * NUM_MOD  # 30 modular BF16 GEMMs per 2M complex128 GEMM
TILE = 64
SCALE_BITS = 53  # Full IEEE-754 FP64 precision!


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
    _GARNER_INV.append([pow(PRIMES[_j], -1, PRIMES[_i]) for _j in range(_i)])

_GARNER_PREFIX = [1]
for _p in PRIMES[:-1]:
    _GARNER_PREFIX.append(_GARNER_PREFIX[-1] * _p)
_GARNER_PREFIX_F64 = np.array([float(x) for x in _GARNER_PREFIX], dtype=np.float64)
_HALF_P = np.array([p // 2 for p in PRIMES], dtype=np.int64)


def f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    """Exact conversion of integer-valued float32 in [-256, 256] to raw uint16 BF16."""
    return (np.ascontiguousarray(x, dtype=np.float32).view(np.uint32) >> 16).astype(np.uint16)


def bf16_u16_to_f32(u: np.ndarray) -> np.ndarray:
    """Convert raw uint16 BF16 back to float32."""
    return (u.astype(np.uint32) << 16).view(np.float32)


def pack_a_4x8(mat_batch: np.ndarray) -> np.ndarray:
    """Pack A (B, 64, 64) row-major -> (B, 4096) in 4x8 AIE2P BF16 micro-tile order."""
    b = mat_batch.shape[0]
    return mat_batch.reshape(b, 16, 4, 8, 8).transpose(0, 1, 3, 2, 4).reshape(b, 4096)


def pack_b_8x8(mat_batch: np.ndarray) -> np.ndarray:
    """Pack B (B, 64, 64) row-major -> (B, 4096) in 8x8 AIE2P BF16 micro-tile order."""
    b = mat_batch.shape[0]
    return mat_batch.reshape(b, 8, 8, 8, 8).transpose(0, 1, 3, 2, 4).reshape(b, 4096)


def unpack_c_4x8(flat_batch: np.ndarray) -> np.ndarray:
    """Unpack C (B, 4096) 4x8 AIE2P FP32 micro-tiles -> (B, 64, 64) row-major."""
    b = flat_batch.shape[0]
    return flat_batch.reshape(b, 16, 8, 4, 8).transpose(0, 1, 3, 2, 4).reshape(b, 64, 64)


def _center_mod_f32(x: np.ndarray, p: int) -> np.ndarray:
    """Map integers x to centered residues in [-(p-1)//2, +(p-1)//2] as exact float32."""
    r = np.mod(x, p)
    half = p // 2
    r = np.where(r > half, r - p, r)
    return r.astype(np.float32)


def _scale_complex_matrix(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Scale complex128 matrix to exact int64 real/imag arrays with max ~2^SCALE_BITS."""
    max_abs = float(max(np.max(np.abs(mat.real)), np.max(np.abs(mat.imag)), 1e-300))
    exp = int(np.ceil(np.log2(max_abs)))
    scale = float(2.0 ** (SCALE_BITS - exp))
    r_int = np.rint(mat.real * scale).astype(np.int64)
    i_int = np.rint(mat.imag * scale).astype(np.int64)
    return r_int, i_int, scale


def encode_2m_bf16_batch(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, float]:
    """Encode complex128 A, B (64x64) into interleaved (30, 2, 4096) uint16 BF16 buffer."""
    ar, ai, sa = _scale_complex_matrix(a)
    br, bi, sb = _scale_complex_matrix(b)

    a_batch = np.empty((CALLS, TILE, TILE), dtype=np.uint16)
    b_batch = np.empty((CALLS, TILE, TILE), dtype=np.uint16)

    for idx, (p, s) in enumerate(zip(PRIMES, SQRT_NEG1)):
        ar_p = np.mod(ar, p)
        ai_p = np.mod(ai, p)
        br_p = np.mod(br, p)
        bi_p = np.mod(bi, p)

        a_batch[2 * idx] = f32_to_bf16_u16(_center_mod_f32(ar_p + s * ai_p, p))
        b_batch[2 * idx] = f32_to_bf16_u16(_center_mod_f32(br_p + s * bi_p, p))

        a_batch[2 * idx + 1] = f32_to_bf16_u16(_center_mod_f32(ar_p - s * ai_p, p))
        b_batch[2 * idx + 1] = f32_to_bf16_u16(_center_mod_f32(br_p - s * bi_p, p))

    packed = np.empty((CALLS, 2, 4096), dtype=np.uint16)
    packed[:, 0, :] = pack_a_4x8(a_batch)
    packed[:, 1, :] = pack_b_8x8(b_batch)
    return packed, sa * sb


def _garner_digits(residues: np.ndarray) -> np.ndarray:
    """Compute Garner mixed-radix digits v[i] in [0, p_i - 1], vectorized in int64."""
    v = np.empty_like(residues, dtype=np.int64)
    v[0] = residues[0]
    for i in range(1, NUM_MOD):
        p = PRIMES[i]
        t = residues[i].copy()
        for j in range(i):
            t = np.mod((t - v[j]) * _GARNER_INV[i][j], p)
        v[i] = t
    return v


def garner_crt_reconstruct(residues: np.ndarray, inv_scale: float) -> np.ndarray:
    """Vectorized sign-aware Garner CRT (zero cancellation, full 53-bit FP64)."""
    v = _garner_digits(residues)

    # Exact sign test: since every p_i is odd, M/2 has mixed-radix digits [p_0//2, ..., p_{k-1}//2].
    # Thus x > M/2 iff v > _HALF_P lexicographically from most-significant digit down.
    is_neg = np.zeros(residues.shape[1:], dtype=bool)
    tied = np.ones(residues.shape[1:], dtype=bool)
    for i in range(NUM_MOD - 1, -1, -1):
        hp = int(_HALF_P[i])
        is_neg |= tied & (v[i] > hp)
        tied &= v[i] == hp

    # For negative values, negate residues mod p_i so |x| = (-x mod M) is positive,
    # then sum non-negative terms v_mag[i] * float64(P_i) with ZERO cancellation.
    if np.any(is_neg):
        neg_res = np.empty_like(residues)
        for i, p in enumerate(PRIMES):
            neg_res[i] = np.where(is_neg, np.mod(p - residues[i], p), residues[i])
        v_mag = _garner_digits(neg_res)
    else:
        v_mag = v

    # Accumulate from lowest-order limb up in float64 (all terms >= 0 -> zero cancellation)
    mag = np.zeros(residues.shape[1:], dtype=np.float64)
    for i in range(NUM_MOD):
        mag += v_mag[i].astype(np.float64) * _GARNER_PREFIX_F64[i]

    out = np.where(is_neg, -mag, mag)
    return out * inv_scale


def decode_2m_f32_batch(out_packed: np.ndarray, combined_scale: float) -> np.ndarray:
    """Decode (30, 4096) float32 NPU output back to complex128 (64, 64)."""
    c_batch = np.rint(unpack_c_4x8(out_packed)).astype(np.int64)
    res_r = np.empty((NUM_MOD, TILE, TILE), dtype=np.int64)
    res_i = np.empty((NUM_MOD, TILE, TILE), dtype=np.int64)

    for idx, (p, inv2, inv2s) in enumerate(zip(PRIMES, INV2, INV2S)):
        cp = np.mod(c_batch[2 * idx], p)
        cm = np.mod(c_batch[2 * idx + 1], p)
        res_r[idx] = np.mod((cp + cm) * inv2, p)
        res_i[idx] = np.mod((cp - cm) * inv2s, p)

    inv_scale = 1.0 / combined_scale
    cr = garner_crt_reconstruct(res_r, inv_scale)
    ci = garner_crt_reconstruct(res_i, inv_scale)
    return cr + 1j * ci


def run_cpu_emulated_bf16_npu(in_packed_u16: np.ndarray) -> np.ndarray:
    """CPU reference mimicking the exact 30x 64x64x64 bf16->fp32 NPU kernel."""
    a_f32 = unpack_c_4x8(bf16_u16_to_f32(in_packed_u16[:, 0, :]))
    b_f32 = bf16_u16_to_f32(in_packed_u16[:, 1, :]).reshape(CALLS, 8, 8, 8, 8).transpose(0, 1, 3, 2, 4).reshape(CALLS, 64, 64)
    c_f32 = np.matmul(a_f32, b_f32).astype(np.float32)
    return pack_a_4x8(c_f32)


class NpuBf16MatmulRunner:
    """Thin XRT runner for mm_bf16_f32_64_x30.xclbin on AMD XDNA 2."""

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

        self.in_bytes = CALLS * 2 * 4096 * 2  # uint16 (bf16) = 2 bytes
        self.out_bytes = CALLS * 4096 * 4     # float32 = 4 bytes
        self.bo_in = pyxrt.bo(
            self.device, self.in_bytes, pyxrt.bo.flags.host_only, self.kernel.group_id(3)
        )
        self.bo_out = pyxrt.bo(
            self.device, self.out_bytes, pyxrt.bo.flags.host_only, self.kernel.group_id(4)
        )
        self.opcode = 3

    def run(self, in_packed_u16: np.ndarray) -> np.ndarray:
        pyxrt = self.pyxrt
        raw_in = np.ascontiguousarray(in_packed_u16, dtype=np.uint16).view(np.uint8).ravel()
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
        return np.frombuffer(raw_out, dtype=np.float32).reshape(CALLS, 4096).copy()


def main():
    parser = argparse.ArgumentParser(description="Trainium-parity BF16->FP32 2M Ozaki-II on XDNA 2")
    parser.add_argument("--cpu-only", action="store_true", help="Emulate NPU BF16 matmul on CPU")
    parser.add_argument("--iters", type=int, default=20, help="Benchmark iterations")
    args = parser.parse_args()

    build_dir = Path(__file__).parent / "build"
    xclbin_path = build_dir / "mm_bf16_f32_64_x30.xclbin"
    insts_path = build_dir / "mm_bf16_f32_64_x30.insts.bin"

    rng = np.random.default_rng(42)
    z = rng.standard_normal((TILE, TILE)) + 1j * rng.standard_normal((TILE, TILE))
    u, _ = np.linalg.qr(z)
    psi = rng.standard_normal((TILE, TILE)) + 1j * rng.standard_normal((TILE, TILE))
    psi /= np.linalg.norm(psi, axis=0, keepdims=True)
    ref = u @ psi

    t0 = time.perf_counter()
    in_packed, combined_scale = encode_2m_bf16_batch(u, psi)
    t_enc = (time.perf_counter() - t0) * 1e3

    if args.cpu_only:
        t1 = time.perf_counter()
        out_packed = run_cpu_emulated_bf16_npu(in_packed)
        t_exec = (time.perf_counter() - t1) * 1e3
        mode = "CPU-emulated BF16->FP32"
    else:
        runner = NpuBf16MatmulRunner(xclbin_path, insts_path)
        out_packed = runner.run(in_packed)
        cpu_f32 = run_cpu_emulated_bf16_npu(in_packed)
        max_f32_diff = float(np.max(np.abs(out_packed - cpu_f32)))
        print(f"Raw NPU vs CPU fp32 max diff (30x 64x64x64): {max_f32_diff:.3e}")
        assert max_f32_diff == 0.0, f"NPU BF16 matmul mismatch: max diff {max_f32_diff}"

        times = []
        for _ in range(args.iters):
            ts = time.perf_counter()
            out_packed = runner.run(in_packed)
            times.append((time.perf_counter() - ts) * 1e3)
        t_exec = float(np.median(times))
        mode = "XDNA 2 NPU BF16->FP32 (live, Trainium-parity)"

    t2 = time.perf_counter()
    got = decode_2m_f32_batch(out_packed, combined_scale)
    t_dec = (time.perf_counter() - t2) * 1e3

    rel_err = float(np.linalg.norm(got - ref) / np.linalg.norm(ref))
    max_err = float(np.max(np.abs(got - ref)))

    gflops = (CALLS * 2 * TILE**3) / (t_exec * 1e-3) / 1e9
    print(f"Mode:                  {mode}")
    print(f"Relative L2 error:     {rel_err:.3e}  (complex128 eps = 2.22e-16)")
    print(f"Max abs error:         {max_err:.3e}")
    print(f"Encode (host):         {t_enc:.3f} ms")
    print(f"30x BF16 GEMM exec:    {t_exec:.3f} ms  ({gflops:.2f} GFLOPS effective on 1 tile)")
    print(f"Decode CRT (host):     {t_dec:.3f} ms")


if __name__ == "__main__":
    main()
