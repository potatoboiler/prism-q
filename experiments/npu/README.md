# AMD XDNA 2 (Ryzen AI 9 HX 370) NPU + Trainium-Parity Experiment

Experimental `--features npu` backend and standalone benchmarks exploring **FP64 / `complex128` emulation (BF16 2M Ozaki-II)** and **mixed-precision Randomized SVD** on an **AMD Ryzen AI 9 HX 370 (XDNA 2 / `aie2p`, 32 tiles)** under Fedora 45 (upstream in-tree `amdxdna` + XRT 2.27 + `mlir-aie 1.4.5` / IRON).

> **Important Performance Caveat (vs. Mainline `prism-q` CPU `faer`):**
> This branch is a **research & Trainium2/3 NKI parity prototype**, **not** a net speedup over mainline `prism-q` on the HX 370 laptop CPU for typical MPS sizes (`chi <= 256` / `N <= 1024`).
>
> - The HX 370's 12-core Zen 5/5c AVX-512 CPU already sustains **~215 GFLOPS** native FP64 `ZGEMM` (`0.625 ms` at `256³`).
> - Paying a 30× Ozaki-II GEMM multiplier plus `O(N²)` host encode/CRT on a 25 TFLOPS BF16 laptop NPU beats the CPU in **raw resident kernel time** (`0.557 ms` vs `0.625 ms`), but loses end-to-end at `N = 256` (`17.5 ms` vs `0.625 ms`) and on `14q` MPS `chi=128` (`136 ms` vs `35 ms`).
> - On **Randomized SVD (`1024×1024 → rank 128`)**, replacing Householder QR with `sCholQR3` + `192×192` QR-reduced SVD beat full CPU SVD (`465 ms`) by **1.62×–1.79×**, with NPU 2-slice BF16 RSVD (`287 ms`) within 10% of CPU FP64 RSVD (`259 ms`) — showing the speedup at `N=1024` comes primarily from the RSVD algorithm rather than NPU offload.
> - Where this approach *does* cross over and win end-to-end: **large `N >= 1024–2048` INT8 (`50 TOPS`) + L2 MemTile stationary reuse + AVX-512 CRT**, **persistent RNS chains (`OzII-RescaleBE`)**, or **high-ratio AI accelerators like AWS Trainium2/3 (`671–2,517 TFLOPS`)**, where BF16 2M Ozaki-II runs with bit-identical numerics.

---

## Key Achievements Verified on Live XDNA 2 Silicon

1. **Zero-Python Direct Rust → XRT (`libxrt_coreutil.so.2`) Runtime:**
   - `mlir-aie` / IRON + Peano (`llvm-aie`) is compile-time only (producing `.xclbin` + `.insts.bin`); runtime execution in `src/npu/` and `experiments/npu/rust_xrt/` uses a ~110-line C++17 `extern "C"` XRT shim (`xrt::hw_context` + zero-copy `bo.map()`).
2. **Trainium2/3-Parity BF16 → FP32 2M Ozaki-II (`0` INT8, Full 53-bit `complex128`):**
   - Uses 15 primes $p \equiv 1 \pmod 4 \le 509$ ($s^2 \equiv -1 \pmod p$, centered residues in $[-254, +254]$ exact in BF16, exact FP32 accumulation for $K=256$ since $256 \times 254^2 < 2^{24}$).
   - **Bit-exact `0.000e+00`** raw NPU vs CPU FP32 diff across 1,920 `64×64×64` GEMMs per dispatch.
   - **Full 32-tile (`4×8`) MemTile-split + hardware stream-switch broadcast kernel** (`mm_bf16_f32_32tile_k256.xclbin`):
     - Resident NPU: **`0.557 ms`** (**`1,807 GFLOPS` BF16** / `~241 GFLOPS` effective `ZGEMM`)
     - With BO sync: **`0.752 ms`** (**`1,339 GFLOPS` BF16**)
     - Accuracy (`256³` `complex128`): **`5.91e-16` rel L2**, **`1.80e-16` max abs**
     - Barrett + 15-step borrow-negated Garner CRT cut end-to-end Rust time from `324 ms` (Python) → `32.2 ms` (Rust `rem_euclid`) → **`17.5 ms`**.
3. **Live `prism-q` MPS Simulation on NPU (`examples/npu_mps_demo.rs`):**
   - `14q` brickwork (`depth=10`, `chi=128`, 10 `256³` NPU tiles): **`TVD = 4.857e-15`** vs exact Statevector (matching/slightly beating CPU `faer`'s `4.938e-15` TVD), `136.0 ms` vs `35.1 ms` CPU.
4. **Native BF16 1-Slice & 2-Slice (~FP32) Randomized SVD (`examples/npu_rsvd_demo.rs`):**
   - `1024×1024 → rank 128` decaying MPS tensor (`decay=0.12`, 24-thread `faer` + `sCholQR3`):
     - Full CPU FP64 SVD: `464.9 ms` (`1.00×`)
     - CPU FP64 RSVD (`q=1`): `259.1 ms` (`1.79×`), max `|Δσ| = 1.28e-15`, `||A - A_k||_F = 2.134e-7` (exact optimal)
     - NPU 1-slice BF16 RSVD: `288.4 ms` (`1.61×`), max `|Δσ| = 3.49e-5`, `||A - A_k||_F = 6.113e-4`
     - NPU 2-slice BF16 (~FP32, zero CRT) RSVD: `287.1 ms` (`1.62×`), max `|Δσ| = 9.32e-8`, `||A - A_k||_F = 1.743e-6`, `||U^H U - I||_F = 8.35e-14`

---

## Reproducing Locally (HX 370 / Fedora 45)

```bash
source /opt/xilinx/xrt/setup.sh
sudo prlimit --pid $$ --memlock=4294967296:4294967296

# Standalone 32-tile Barrett Rust ZGEMM benchmark
cargo build --release --manifest-path experiments/npu/rust_xrt/Cargo.toml
experiments/npu/rust_xrt/target/release/prism-npu-ozaki

# Live prism-q MPS simulation on NPU vs exact Statevector
cargo build --release --features npu --example npu_mps_demo
PRISM_NPU_MIN_WORK=65536 target/release/examples/npu_mps_demo

# 4-way NPU vs CPU Randomized SVD benchmark
cargo build --release --features npu --example npu_rsvd_demo
target/release/examples/npu_rsvd_demo
```
