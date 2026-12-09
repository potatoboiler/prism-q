//! AMD XDNA 2 NPU backend for `Complex64` BLAS-3 GEMM via 2M BF16 Ozaki-II.
//!
//! Uses a 32-tile (4x8) MemTile-broadcast BF16->FP32 XDNA 2 kernel (`mm_bf16_f32_32tile_k256.xclbin`)
//! accessed directly through XRT (`libxrt_coreutil.so.2`) with zero Python at runtime.
//!
//! Arbitrary `(m, k, n)` matrix products are blocked into `256x256x256` tiles with zero-padding
//! on boundary tiles. Each `256x256x256` tile computes 30 modular BF16->FP32 GEMMs (15 primes
//! `p == 1 (mod 4) <= 509`) in a single NPU dispatch and reconstructs full 53-bit IEEE-754
//! `Complex64` via Barrett-reduced sign-aware Garner CRT.

use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use num_complex::Complex64;

const DIM: usize = 256;
const TILE: usize = 64;
const GRID: usize = DIM / TILE; // 4
const NUM_COLS: usize = 8;
const NUM_ROWS: usize = 4; // 32 AIE2P compute tiles
const GROUPS_PER_COL: usize = 15; // 8 * 15 = 120 = 30 moduli * 4 n_tiles
const K_TILES: usize = 4;
const TILE_ELEMS: usize = TILE * TILE; // 4096

const A_SLAB_ELEMS: usize = NUM_ROWS * TILE_ELEMS; // 16384
const C_SLAB_ELEMS: usize = NUM_ROWS * TILE_ELEMS; // 16384
const TOTAL_A_ELEMS: usize = NUM_COLS * GROUPS_PER_COL * K_TILES * A_SLAB_ELEMS;
const TOTAL_B_ELEMS: usize = NUM_COLS * GROUPS_PER_COL * K_TILES * TILE_ELEMS;
const TOTAL_C_ELEMS: usize = NUM_COLS * GROUPS_PER_COL * C_SLAB_ELEMS;

const NUM_MOD: usize = 15;
const SCALE_BITS: i32 = 53;

const PRIMES: [i32; NUM_MOD] = [
    509, 461, 457, 449, 433, 421, 409, 401, 397, 389, 373, 353, 349, 337, 317,
];

/// Default `m * k * n` threshold for routing `Complex64` GEMMs to the XDNA 2 NPU.
/// Override at runtime with `PRISM_NPU_MIN_WORK` (e.g. `PRISM_NPU_MIN_WORK=262144` for 64^3).
pub const DEFAULT_MIN_NPU_GEMM_WORK: usize = 1 << 20; // 1,048,576 (~102^3)

static NPU_DISPATCH_COUNT: AtomicU64 = AtomicU64::new(0);
static NPU_TILE_COUNT: AtomicU64 = AtomicU64::new(0);

#[repr(C)]
struct PrismNpuCtx {
    _private: [u8; 0],
}

unsafe extern "C" {
    fn prism_npu_last_error() -> *const c_char;
    fn prism_npu_init(
        xclbin_path: *const c_char,
        insts_path: *const c_char,
        a_bytes: usize,
        b_bytes: usize,
        c_bytes: usize,
    ) -> *mut PrismNpuCtx;
    fn prism_npu_a_ptr(ctx: *mut PrismNpuCtx) -> *mut u16;
    fn prism_npu_b_ptr(ctx: *mut PrismNpuCtx) -> *mut u16;
    fn prism_npu_c_ptr(ctx: *mut PrismNpuCtx) -> *const f32;
    fn prism_npu_run(ctx: *mut PrismNpuCtx, sync_inputs: c_int) -> c_int;
    fn prism_npu_free(ctx: *mut PrismNpuCtx);
}

struct NpuDevice {
    ctx: *mut PrismNpuCtx,
    a_map: *mut u16,
    b_map: *mut u16,
    c_map: *const f32,
    tbl: OzakiTables,
    // Reusable scratchpad for padded 256x256 tile blocks (avoids heap churn per GEMM)
    ar_tile: Vec<i64>,
    ai_tile: Vec<i64>,
    br_tile: Vec<i64>,
    bi_tile: Vec<i64>,
    cr_tile: Vec<f64>,
    ci_tile: Vec<f64>,
}

// SAFETY: Access to `NpuDevice` is serialized behind a global `Mutex`.
unsafe impl Send for NpuDevice {}

impl Drop for NpuDevice {
    fn drop(&mut self) {
        unsafe { prism_npu_free(self.ctx) };
    }
}

impl NpuDevice {
    fn try_open() -> Option<Self> {
        let dir = std::env::var("PRISM_NPU_XCLBIN_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|_| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("experiments/npu/build"));
        let xclbin = dir.join("mm_bf16_f32_32tile_k256.xclbin");
        let insts = dir.join("mm_bf16_f32_32tile_k256.insts.bin");
        if !xclbin.exists() || !insts.exists() {
            return None;
        }
        let xclbin_c = CString::new(xclbin.to_str()?).ok()?;
        let insts_c = CString::new(insts.to_str()?).ok()?;

        let ctx = unsafe {
            prism_npu_init(
                xclbin_c.as_ptr(),
                insts_c.as_ptr(),
                TOTAL_A_ELEMS * 2,
                TOTAL_B_ELEMS * 2,
                TOTAL_C_ELEMS * 4,
            )
        };
        if ctx.is_null() {
            let err = unsafe { CStr::from_ptr(prism_npu_last_error()).to_string_lossy() };
            eprintln!("[prism-q::npu] NPU unavailable, falling back to CPU faer: {err}");
            return None;
        }
        let a_map = unsafe { prism_npu_a_ptr(ctx) };
        let b_map = unsafe { prism_npu_b_ptr(ctx) };
        let c_map = unsafe { prism_npu_c_ptr(ctx) };

        Some(Self {
            ctx,
            a_map,
            b_map,
            c_map,
            tbl: OzakiTables::new(),
            ar_tile: vec![0i64; DIM * DIM],
            ai_tile: vec![0i64; DIM * DIM],
            br_tile: vec![0i64; DIM * DIM],
            bi_tile: vec![0i64; DIM * DIM],
            cr_tile: vec![0.0f64; DIM * DIM],
            ci_tile: vec![0.0f64; DIM * DIM],
        })
    }

    /// Execute one padded 256x256x256 tile multiplication on the 32-tile XDNA 2 NPU.
    /// Inputs `ar_tile/ai_tile` and `br_tile/bi_tile` must already be scaled to `i64`.
    fn run_tile(&mut self, combined_scale: f64) -> bool {
        let a_slice = unsafe { std::slice::from_raw_parts_mut(self.a_map, TOTAL_A_ELEMS) };
        let b_slice = unsafe { std::slice::from_raw_parts_mut(self.b_map, TOTAL_B_ELEMS) };
        encode_32tile_zero_copy(
            &self.tbl,
            &self.ar_tile,
            &self.ai_tile,
            &self.br_tile,
            &self.bi_tile,
            a_slice,
            b_slice,
        );

        let rc = unsafe { prism_npu_run(self.ctx, 1) };
        if rc != 0 {
            return false;
        }
        NPU_TILE_COUNT.fetch_add(1, Ordering::Relaxed);

        let c_slice = unsafe { std::slice::from_raw_parts(self.c_map, TOTAL_C_ELEMS) };
        decode_32tile_crt(
            &self.tbl,
            c_slice,
            combined_scale,
            &mut self.cr_tile,
            &mut self.ci_tile,
        );
        true
    }
}

fn global_npu() -> Option<&'static Mutex<NpuDevice>> {
    static DEVICE: OnceLock<Option<Mutex<NpuDevice>>> = OnceLock::new();
    DEVICE.get_or_init(|| NpuDevice::try_open().map(Mutex::new)).as_ref()
}

/// Minimum `m * k * n` work before routing `Complex64` GEMMs to the NPU.
pub fn min_npu_gemm_work() -> usize {
    static THRESH: OnceLock<usize> = OnceLock::new();
    *THRESH.get_or_init(|| {
        std::env::var("PRISM_NPU_MIN_WORK")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(DEFAULT_MIN_NPU_GEMM_WORK)
    })
}

/// Returns `true` if the XDNA 2 NPU device and 32-tile `.xclbin` initialized cleanly.
pub fn is_available() -> bool {
    global_npu().is_some()
}

/// Number of `zgemm_nn` / `zgemm_tn` calls executed on the NPU so far.
pub fn dispatch_count() -> u64 {
    NPU_DISPATCH_COUNT.load(Ordering::Relaxed)
}

/// Number of `256x256x256` NPU tiles executed so far.
pub fn tile_count() -> u64 {
    NPU_TILE_COUNT.load(Ordering::Relaxed)
}

/// Reset the NPU telemetry counters.
pub fn reset_counters() {
    NPU_DISPATCH_COUNT.store(0, Ordering::Relaxed);
    NPU_TILE_COUNT.store(0, Ordering::Relaxed);
}

fn mod_pow(mut base: i64, mut exp: i64, m: i64) -> i64 {
    let mut res = 1i64;
    base = base.rem_euclid(m);
    while exp > 0 {
        if exp & 1 == 1 {
            res = (res * base) % m;
        }
        base = (base * base) % m;
        exp >>= 1;
    }
    res
}

fn mod_inv(a: i32, p: i32) -> i32 {
    mod_pow(a as i64, (p - 2) as i64, p as i64) as i32
}

fn find_sqrt_neg1(p: i32) -> i32 {
    for s in 2..p {
        if ((s as i64 * s as i64) % p as i64) == (p - 1) as i64 {
            return s;
        }
    }
    unreachable!()
}

#[inline(always)]
fn barrett_u32(u: u32, p: u32, mu32: u64) -> i32 {
    let q = ((u as u64 * mu32) >> 32) as u32;
    let mut r = u - q * p;
    if r >= p {
        r -= p;
    }
    r as i32
}

#[inline(always)]
fn barrett_i64_pos(x: i64, p: u64, mu64: u128) -> i32 {
    let neg = x < 0;
    let u = x.unsigned_abs();
    let q = ((u as u128 * mu64) >> 64) as u64;
    let mut r = u - q * p;
    if r >= p {
        r -= p;
    }
    if neg && r != 0 {
        (p - r) as i32
    } else {
        r as i32
    }
}

struct OzakiTables {
    sqrt_neg1: [i32; NUM_MOD],
    inv2: [i32; NUM_MOD],
    inv2s: [i32; NUM_MOD],
    mu32: [u64; NUM_MOD],
    mu64: [u128; NUM_MOD],
    garner_inv: [[i32; NUM_MOD]; NUM_MOD],
    prefix_f64: [f64; NUM_MOD],
    half_p: [i32; NUM_MOD],
    bf16_lut: [[u16; 512]; NUM_MOD],
}

impl OzakiTables {
    fn new() -> Self {
        let mut sqrt_neg1 = [0i32; NUM_MOD];
        let mut inv2 = [0i32; NUM_MOD];
        let mut inv2s = [0i32; NUM_MOD];
        let mut mu32 = [0u64; NUM_MOD];
        let mut mu64 = [0u128; NUM_MOD];
        let mut garner_inv = [[0i32; NUM_MOD]; NUM_MOD];
        let mut prefix_f64 = [0.0f64; NUM_MOD];
        let mut half_p = [0i32; NUM_MOD];
        let mut bf16_lut = [[0u16; 512]; NUM_MOD];

        let mut prod = 1.0f64;
        for i in 0..NUM_MOD {
            let p = PRIMES[i];
            let s = find_sqrt_neg1(p);
            sqrt_neg1[i] = s;
            inv2[i] = mod_inv(2, p);
            inv2s[i] = mod_inv((2 * s) % p, p);
            mu32[i] = (1u64 << 32) / (p as u64);
            mu64[i] = (1u128 << 64) / (p as u128);
            half_p[i] = p / 2;
            prefix_f64[i] = prod;
            prod *= p as f64;
            for j in 0..i {
                garner_inv[i][j] = mod_inv(PRIMES[j], p);
            }
            for r in 0..p as usize {
                let centered = if r as i32 > p / 2 { r as i32 - p } else { r as i32 };
                bf16_lut[i][r] = ((centered as f32).to_bits() >> 16) as u16;
            }
        }

        Self {
            sqrt_neg1,
            inv2,
            inv2s,
            mu32,
            mu64,
            garner_inv,
            prefix_f64,
            half_p,
            bf16_lut,
        }
    }
}

fn encode_32tile_zero_copy(
    tbl: &OzakiTables,
    ar: &[i64],
    ai: &[i64],
    br: &[i64],
    bi: &[i64],
    a_out: &mut [u16],
    b_out: &mut [u16],
) {
    let a_chunk = 8 * K_TILES * A_SLAB_ELEMS;
    let b_chunk = 8 * K_TILES * TILE_ELEMS;

    std::thread::scope(|scope| {
        for (idx, (a_prime_out, b_prime_out)) in a_out
            .chunks_exact_mut(a_chunk)
            .zip(b_out.chunks_exact_mut(b_chunk))
            .enumerate()
        {
            let p = PRIMES[idx] as u32;
            let p64 = p as u64;
            let s = tbl.sqrt_neg1[idx] as u32;
            let mu32 = tbl.mu32[idx];
            let mu64 = tbl.mu64[idx];
            let lut = &tbl.bf16_lut[idx];

            scope.spawn(move || {
                let mut a_plus = vec![0u16; K_TILES * A_SLAB_ELEMS];
                let mut a_minus = vec![0u16; K_TILES * A_SLAB_ELEMS];

                for kt in 0..K_TILES {
                    for mt in 0..GRID {
                        let base = (kt * NUM_ROWS + mt) * TILE_ELEMS;
                        let dst_p = &mut a_plus[base..base + TILE_ELEMS];
                        let dst_m = &mut a_minus[base..base + TILE_ELEMS];
                        let mut pos = 0;
                        for mi in 0..16 {
                            for ki in 0..8 {
                                for r in 0..4 {
                                    let row_off = (mt * TILE + mi * 4 + r) * DIM + kt * TILE + ki * 8;
                                    for c in 0..8 {
                                        let off = row_off + c;
                                        let rp = barrett_i64_pos(ar[off], p64, mu64) as u32;
                                        let ip = barrett_i64_pos(ai[off], p64, mu64) as u32;
                                        let sip = barrett_u32(s * ip, p, mu32) as u32;
                                        let mut vp = rp + sip;
                                        if vp >= p {
                                            vp -= p;
                                        }
                                        let vm = if rp >= sip { rp - sip } else { rp + p - sip };
                                        dst_p[pos] = lut[vp as usize];
                                        dst_m[pos] = lut[vm as usize];
                                        pos += 1;
                                    }
                                }
                            }
                        }
                    }
                }

                let (b_plus_half, b_minus_half) =
                    b_prime_out.split_at_mut(GRID * K_TILES * TILE_ELEMS);
                for nt in 0..GRID {
                    let g_p = nt;
                    let g_m = GRID + nt;
                    a_prime_out[g_p * K_TILES * A_SLAB_ELEMS..][..K_TILES * A_SLAB_ELEMS]
                        .copy_from_slice(&a_plus);
                    a_prime_out[g_m * K_TILES * A_SLAB_ELEMS..][..K_TILES * A_SLAB_ELEMS]
                        .copy_from_slice(&a_minus);

                    let b_p_dst = &mut b_plus_half[nt * K_TILES * TILE_ELEMS..][..K_TILES * TILE_ELEMS];
                    let b_m_dst = &mut b_minus_half[nt * K_TILES * TILE_ELEMS..][..K_TILES * TILE_ELEMS];
                    for kt in 0..K_TILES {
                        let base = kt * TILE_ELEMS;
                        let mut pos = 0;
                        for ki in 0..8 {
                            for ni in 0..8 {
                                for r in 0..8 {
                                    let row_off = (kt * TILE + ki * 8 + r) * DIM + nt * TILE + ni * 8;
                                    for c in 0..8 {
                                        let off = row_off + c;
                                        let rp = barrett_i64_pos(br[off], p64, mu64) as u32;
                                        let ip = barrett_i64_pos(bi[off], p64, mu64) as u32;
                                        let sip = barrett_u32(s * ip, p, mu32) as u32;
                                        let mut vp = rp + sip;
                                        if vp >= p {
                                            vp -= p;
                                        }
                                        let vm = if rp >= sip { rp - sip } else { rp + p - sip };
                                        b_p_dst[base + pos] = lut[vp as usize];
                                        b_m_dst[base + pos] = lut[vm as usize];
                                        pos += 1;
                                    }
                                }
                            }
                        }
                    }
                }
            });
        }
    });
}

#[inline(always)]
fn garner_element_fast(tbl: &OzakiTables, res: &[i32; NUM_MOD], inv_scale: f64) -> f64 {
    let mut v = [0i32; NUM_MOD];
    v[0] = res[0];
    for i in 1..NUM_MOD {
        let p = PRIMES[i];
        let pu = p as u32;
        let mu = tbl.mu32[i];
        let mut t = res[i];
        for j in 0..i {
            // v[j] < PRIMES[0] = 509 < 2 * PRIMES[i] (min 2*317 = 634), so +2*p is always >= 0!
            let diff = (t - v[j] + 2 * p) as u32;
            t = barrett_u32(diff * (tbl.garner_inv[i][j] as u32), pu, mu);
        }
        v[i] = t;
    }

    let mut is_neg = false;
    for i in (0..NUM_MOD).rev() {
        if v[i] > tbl.half_p[i] {
            is_neg = true;
            break;
        } else if v[i] < tbl.half_p[i] {
            break;
        }
    }

    if is_neg {
        let mut borrow = 0i32;
        for i in 0..NUM_MOD {
            let d = -v[i] - borrow;
            if d < 0 {
                v[i] = d + PRIMES[i];
                borrow = 1;
            } else {
                v[i] = d;
                borrow = 0;
            }
        }
    }

    let mut mag = 0.0f64;
    for i in 0..NUM_MOD {
        mag += (v[i] as f64) * tbl.prefix_f64[i];
    }
    if is_neg { -mag * inv_scale } else { mag * inv_scale }
}

fn decode_32tile_crt(
    tbl: &OzakiTables,
    c_in: &[f32],
    combined_scale: f64,
    cr_out: &mut [f64],
    ci_out: &mut [f64],
) {
    let inv_scale = 1.0 / combined_scale;
    let n_threads = 16usize;
    let rows_per_thread = DIM / n_threads;

    std::thread::scope(|scope| {
        for (tid, (cr_slice, ci_slice)) in cr_out
            .chunks_exact_mut(rows_per_thread * DIM)
            .zip(ci_out.chunks_exact_mut(rows_per_thread * DIM))
            .enumerate()
        {
            let row_start = tid * rows_per_thread;
            scope.spawn(move || {
                let mut res_r = [0i32; NUM_MOD];
                let mut res_i = [0i32; NUM_MOD];

                for dr in 0..rows_per_thread {
                    let row = row_start + dr;
                    let mt = row / TILE;
                    let r_in_tile = row % TILE;
                    let mi = r_in_tile / 4;
                    let r_micro = r_in_tile % 4;

                    for col in 0..DIM {
                        let nt = col / TILE;
                        let c_in_tile = col % TILE;
                        let ni = c_in_tile / 8;
                        let c_micro = c_in_tile % 8;
                        let elem_in_tile = ((mi * 8 + ni) * 4 + r_micro) * 8 + c_micro;

                        for idx in 0..NUM_MOD {
                            let p = PRIMES[idx];
                            let pu = p as u32;
                            let mu = tbl.mu32[idx];
                            let g_plus = (2 * idx) * GRID + nt;
                            let g_minus = (2 * idx + 1) * GRID + nt;
                            let cp_raw = c_in
                                [(g_plus * NUM_ROWS + mt) * TILE_ELEMS + elem_in_tile]
                                .round() as i32;
                            let cm_raw = c_in
                                [(g_minus * NUM_ROWS + mt) * TILE_ELEMS + elem_in_tile]
                                .round() as i32;

                            let cp = if cp_raw >= 0 {
                                barrett_u32(cp_raw as u32, pu, mu)
                            } else {
                                let r = barrett_u32((-cp_raw) as u32, pu, mu);
                                if r == 0 { 0 } else { p - r }
                            };
                            let cm = if cm_raw >= 0 {
                                barrett_u32(cm_raw as u32, pu, mu)
                            } else {
                                let r = barrett_u32((-cm_raw) as u32, pu, mu);
                                if r == 0 { 0 } else { p - r }
                            };

                            let sum = (cp + cm) as u32;
                            let diff = (cp - cm + p) as u32;
                            res_r[idx] = barrett_u32(sum * (tbl.inv2[idx] as u32), pu, mu);
                            res_i[idx] = barrett_u32(diff * (tbl.inv2s[idx] as u32), pu, mu);
                        }

                        let out_idx = dr * DIM + col;
                        cr_slice[out_idx] = garner_element_fast(tbl, &res_r, inv_scale);
                        ci_slice[out_idx] = garner_element_fast(tbl, &res_i, inv_scale);
                    }
                }
            });
        }
    });
}

/// Power-of-2 scaling factor for a tile of `Complex64` values; returns `None` if tile is all zero.
fn tile_scale(max_abs: f64) -> Option<f64> {
    if max_abs == 0.0 || !max_abs.is_finite() {
        return None;
    }
    let exp = max_abs.log2().ceil() as i32;
    Some(2.0f64.powi(SCALE_BITS - exp))
}

/// Row-major `out = a · b` (`m × k` times `k × n` -> `m × n`) on the XDNA 2 NPU.
/// Returns `true` if executed on NPU, `false` to fall back to CPU `faer`.
pub fn zgemm_nn(
    out: &mut [Complex64],
    a: &[Complex64],
    b: &[Complex64],
    m: usize,
    k: usize,
    n: usize,
) -> bool {
    let Some(mutex) = global_npu() else {
        return false;
    };
    let Ok(mut dev) = mutex.lock() else {
        return false;
    };

    out.fill(Complex64::new(0.0, 0.0));

    for m0 in (0..m).step_by(DIM) {
        let mb = (m - m0).min(DIM);
        for n0 in (0..n).step_by(DIM) {
            let nb = (n - n0).min(DIM);
            for k0 in (0..k).step_by(DIM) {
                let kb = (k - k0).min(DIM);

                // Find max_abs for A and B sub-blocks
                let mut max_a = 0.0f64;
                for i in 0..mb {
                    let row = &a[(m0 + i) * k + k0..][..kb];
                    for z in row {
                        max_a = max_a.max(z.re.abs()).max(z.im.abs());
                    }
                }
                let mut max_b = 0.0f64;
                for kk in 0..kb {
                    let row = &b[(k0 + kk) * n + n0..][..nb];
                    for z in row {
                        max_b = max_b.max(z.re.abs()).max(z.im.abs());
                    }
                }
                let (Some(sa), Some(sb)) = (tile_scale(max_a), tile_scale(max_b)) else {
                    continue;
                };

                dev.ar_tile.fill(0);
                dev.ai_tile.fill(0);
                for i in 0..mb {
                    let src = &a[(m0 + i) * k + k0..][..kb];
                    let dst_off = i * DIM;
                    for kk in 0..kb {
                        dev.ar_tile[dst_off + kk] = (src[kk].re * sa).round() as i64;
                        dev.ai_tile[dst_off + kk] = (src[kk].im * sa).round() as i64;
                    }
                }

                dev.br_tile.fill(0);
                dev.bi_tile.fill(0);
                for kk in 0..kb {
                    let src = &b[(k0 + kk) * n + n0..][..nb];
                    let dst_off = kk * DIM;
                    for j in 0..nb {
                        dev.br_tile[dst_off + j] = (src[j].re * sb).round() as i64;
                        dev.bi_tile[dst_off + j] = (src[j].im * sb).round() as i64;
                    }
                }

                if !dev.run_tile(sa * sb) {
                    return false;
                }

                for i in 0..mb {
                    let out_row = &mut out[(m0 + i) * n + n0..][..nb];
                    let src_off = i * DIM;
                    for j in 0..nb {
                        out_row[j].re += dev.cr_tile[src_off + j];
                        out_row[j].im += dev.ci_tile[src_off + j];
                    }
                }
            }
        }
    }

    NPU_DISPATCH_COUNT.fetch_add(1, Ordering::Relaxed);
    true
}

/// Row-major `out = x^T · y` (with `y` conjugated when `CONJ_Y`) on the XDNA 2 NPU:
/// `x` is `r × m`, `y` is `r × n`, `out` is `m × n`.
pub fn zgemm_tn<const CONJ_Y: bool>(
    out: &mut [Complex64],
    x: &[Complex64],
    y: &[Complex64],
    r: usize,
    m: usize,
    n: usize,
) -> bool {
    let Some(mutex) = global_npu() else {
        return false;
    };
    let Ok(mut dev) = mutex.lock() else {
        return false;
    };

    out.fill(Complex64::new(0.0, 0.0));

    for m0 in (0..m).step_by(DIM) {
        let mb = (m - m0).min(DIM);
        for n0 in (0..n).step_by(DIM) {
            let nb = (n - n0).min(DIM);
            for k0 in (0..r).step_by(DIM) {
                let kb = (r - k0).min(DIM);

                let mut max_a = 0.0f64;
                for kk in 0..kb {
                    let row = &x[(k0 + kk) * m + m0..][..mb];
                    for z in row {
                        max_a = max_a.max(z.re.abs()).max(z.im.abs());
                    }
                }
                let mut max_b = 0.0f64;
                for kk in 0..kb {
                    let row = &y[(k0 + kk) * n + n0..][..nb];
                    for z in row {
                        max_b = max_b.max(z.re.abs()).max(z.im.abs());
                    }
                }
                let (Some(sa), Some(sb)) = (tile_scale(max_a), tile_scale(max_b)) else {
                    continue;
                };

                // Pack A = x^T: A[i, kk] = x[kk, i]
                dev.ar_tile.fill(0);
                dev.ai_tile.fill(0);
                for kk in 0..kb {
                    let src = &x[(k0 + kk) * m + m0..][..mb];
                    for i in 0..mb {
                        dev.ar_tile[i * DIM + kk] = (src[i].re * sa).round() as i64;
                        dev.ai_tile[i * DIM + kk] = (src[i].im * sa).round() as i64;
                    }
                }

                // Pack B = y (or conj(y))
                dev.br_tile.fill(0);
                dev.bi_tile.fill(0);
                for kk in 0..kb {
                    let src = &y[(k0 + kk) * n + n0..][..nb];
                    let dst_off = kk * DIM;
                    for j in 0..nb {
                        dev.br_tile[dst_off + j] = (src[j].re * sb).round() as i64;
                        let im = if CONJ_Y { -src[j].im } else { src[j].im };
                        dev.bi_tile[dst_off + j] = (im * sb).round() as i64;
                    }
                }

                if !dev.run_tile(sa * sb) {
                    return false;
                }

                for i in 0..mb {
                    let out_row = &mut out[(m0 + i) * n + n0..][..nb];
                    let src_off = i * DIM;
                    for j in 0..nb {
                        out_row[j].re += dev.cr_tile[src_off + j];
                        out_row[j].im += dev.ci_tile[src_off + j];
                    }
                }
            }
        }
    }

    NPU_DISPATCH_COUNT.fetch_add(1, Ordering::Relaxed);
    true
}

#[inline(always)]
fn f32_to_bf16_u16(x: f32) -> u16 {
    // Round-to-nearest-even f32 -> bf16
    let bits = x.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7fffu32 + lsb;
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

/// Zero-copy pack one 256x256 real tile of `A` and `Omega` directly from `Complex64` slices
/// into a single batch slot of the 32-tile XDNA 2 BF16 DMA buffers (`a_sub`, `b_sub`).
/// Eliminates all intermediate f32 allocations.
#[allow(clippy::too_many_arguments)]
fn pack_bf16_slot_direct<const CONJ_TRANS_A: bool>(
    a: &[Complex64],
    omega: &[Complex64],
    m: usize,
    k: usize,
    l: usize,
    mt: usize,
    kt: usize,
    kind: usize,
    inv_a: f32,
    inv_o: f32,
    a_slice_hi: bool,
    b_slice_hi: bool,
    a_sub: &mut [u16],
    b_sub: &mut [u16],
) {
    #[inline(always)]
    fn slice_val(val: f64, inv: f32, hi: bool) -> u16 {
        let s = (val as f32) * inv;
        let bf_hi = f32_to_bf16_u16(s);
        if hi {
            bf_hi
        } else {
            // Residual scaled up by 2^8 so it occupies full BF16 precision (~15-bit total)
            let s_hi = f32::from_bits((bf_hi as u32) << 16);
            f32_to_bf16_u16((s - s_hi) * 256.0)
        }
    }

    let mut a_packed = [0u16; K_TILES * A_SLAB_ELEMS];
    let mb = (m - mt * DIM).min(DIM);
    let kb = (k - kt * DIM).min(DIM);

    for k_sub in 0..K_TILES {
        for m_sub in 0..GRID {
            let base = (k_sub * NUM_ROWS + m_sub) * TILE_ELEMS;
            let dst = &mut a_packed[base..base + TILE_ELEMS];
            let mut pos = 0;
            for mi in 0..16 {
                for ki in 0..8 {
                    for r in 0..4 {
                        let local_i = m_sub * TILE + mi * 4 + r;
                        if local_i >= mb {
                            dst[pos..pos + 8].fill(0);
                            pos += 8;
                            continue;
                        }
                        let global_i = mt * DIM + local_i;
                        for c in 0..8 {
                            let local_j = k_sub * TILE + ki * 8 + c;
                            if local_j >= kb {
                                dst[pos] = 0;
                            } else {
                                let global_j = kt * DIM + local_j;
                                let val = if !CONJ_TRANS_A {
                                    let z = a[global_i * k + global_j];
                                    match kind {
                                        0 => z.re,
                                        1 => z.im,
                                        _ => z.re + z.im,
                                    }
                                } else {
                                    let z = a[global_j * m + global_i];
                                    match kind {
                                        0 => z.re,
                                        1 => -z.im,
                                        _ => z.re - z.im,
                                    }
                                };
                                dst[pos] = slice_val(val, inv_a, a_slice_hi);
                            }
                            pos += 1;
                        }
                    }
                }
            }
        }
    }

    for nt in 0..GRID {
        a_sub[nt * K_TILES * A_SLAB_ELEMS..][..K_TILES * A_SLAB_ELEMS].copy_from_slice(&a_packed);
        let b_dst = &mut b_sub[nt * K_TILES * TILE_ELEMS..][..K_TILES * TILE_ELEMS];
        for k_sub in 0..K_TILES {
            let base = k_sub * TILE_ELEMS;
            let mut pos = 0;
            for ki in 0..8 {
                for ni in 0..8 {
                    for r in 0..8 {
                        let local_j = k_sub * TILE + ki * 8 + r;
                        if local_j >= kb {
                            b_dst[base + pos..base + pos + 8].fill(0);
                            pos += 8;
                            continue;
                        }
                        let global_j = kt * DIM + local_j;
                        let src_row = &omega[global_j * l..][..l];
                        for c in 0..8 {
                            let local_c = nt * TILE + ni * 8 + c;
                            if local_c >= l {
                                b_dst[base + pos] = 0;
                            } else {
                                let z = src_row[local_c];
                                let val = match kind {
                                    0 => z.re,
                                    1 => z.im,
                                    _ => z.re + z.im,
                                };
                                b_dst[base + pos] = slice_val(val, inv_o, b_slice_hi);
                            }
                            pos += 1;
                        }
                    }
                }
            }
        }
    }
}

/// Unpack one of the 30 batch slots from the 32-tile NPU FP32 output buffer into row-major 256x256
/// with a scale multiplier (e.g., `1.0` for hi*hi, `1.0/256.0` for hi*lo / lo*hi).
fn unpack_f32_slot_add_scaled(slot: usize, c_in: &[f32], out_256: &mut [f32], scale: f32) {
    for mt in 0..GRID {
        for nt in 0..GRID {
            let g = slot * GRID + nt;
            let tile_base = (g * NUM_ROWS + mt) * TILE_ELEMS;
            let mut pos = 0;
            for mi in 0..16 {
                for ni in 0..8 {
                    for r in 0..4 {
                        let row_off = (mt * TILE + mi * 4 + r) * DIM + nt * TILE + ni * 8;
                        for c in 0..8 {
                            out_256[row_off + c] += c_in[tile_base + pos] * scale;
                            pos += 1;
                        }
                    }
                }
            }
        }
    }
}

/// Native BF16->FP32 complex sketch `Y = A * Omega` (or `A^H * Omega` when `CONJ_TRANS_A`)
/// on the 32-tile XDNA 2 NPU — ZERO Ozaki-II, ZERO Barrett, ZERO CRT, ZERO intermediate allocs!
///
/// - `two_slice = false`: 1-slice BF16 (~1e-3 resolution, 3 real GEMMs per complex block)
/// - `two_slice = true`:  2-slice BF16 (~FP32 ~1e-6..1e-7 resolution via A_hi*B_hi + (A_hi*B_lo + A_lo*B_hi)/256,
///                        9 real GEMMs per complex block, still zero CRT!)
pub fn bf16_sketch_complex<const CONJ_TRANS_A: bool>(
    a: &[Complex64],
    omega: &[Complex64],
    m: usize,
    k: usize,
    l: usize,
    two_slice: bool,
) -> Option<Vec<Complex64>> {
    assert!(l <= DIM, "sketch width l ({l}) must be <= {DIM}");
    let mutex = global_npu()?;
    let dev = mutex.lock().ok()?;

    let m_tiles = m.div_ceil(DIM);
    let k_tiles = k.div_ceil(DIM);

    let mut max_a = 1e-300f64;
    for z in a {
        max_a = max_a.max(z.re.abs()).max(z.im.abs());
    }
    let mut max_o = 1e-300f64;
    for z in omega {
        max_o = max_o.max(z.re.abs()).max(z.im.abs());
    }
    let inv_a = (1.0 / max_a) as f32;
    let inv_o = (1.0 / max_o) as f32;
    let rescale = max_a * max_o;

    let mut p1 = vec![vec![0.0f32; DIM * DIM]; m_tiles];
    let mut p2 = vec![vec![0.0f32; DIM * DIM]; m_tiles];
    let mut p3 = vec![vec![0.0f32; DIM * DIM]; m_tiles];

    // Each job: (mt, kt, kind, a_hi, b_hi, out_scale)
    let slice_pairs: &[(bool, bool, f32)] = if two_slice {
        &[(true, true, 1.0), (true, false, 1.0 / 256.0), (false, true, 1.0 / 256.0)]
    } else {
        &[(true, true, 1.0)]
    };

    let mut job_meta = Vec::with_capacity(m_tiles * k_tiles * 3 * slice_pairs.len());
    for mt in 0..m_tiles {
        for kt in 0..k_tiles {
            for kind in 0..3usize {
                for &(a_hi, b_hi, sc) in slice_pairs {
                    job_meta.push((mt, kt, kind, a_hi, b_hi, sc));
                }
            }
        }
    }

    let a_slot_stride = GRID * K_TILES * A_SLAB_ELEMS;
    let b_slot_stride = GRID * K_TILES * TILE_ELEMS;

    for chunk in job_meta.chunks(30) {
        let a_slice = unsafe { std::slice::from_raw_parts_mut(dev.a_map, TOTAL_A_ELEMS) };
        let b_slice = unsafe { std::slice::from_raw_parts_mut(dev.b_map, TOTAL_B_ELEMS) };
        let n_slots = chunk.len();

        std::thread::scope(|scope| {
            for (slot, (a_sub, b_sub)) in a_slice[..n_slots * a_slot_stride]
                .chunks_exact_mut(a_slot_stride)
                .zip(b_slice[..n_slots * b_slot_stride].chunks_exact_mut(b_slot_stride))
                .enumerate()
            {
                let (mt, kt, kind, a_hi, b_hi, _sc) = chunk[slot];
                scope.spawn(move || {
                    pack_bf16_slot_direct::<CONJ_TRANS_A>(
                        a, omega, m, k, l, mt, kt, kind, inv_a, inv_o, a_hi, b_hi, a_sub, b_sub,
                    );
                });
            }
        });

        let rc = unsafe { prism_npu_run(dev.ctx, 1) };
        if rc != 0 {
            return None;
        }
        NPU_TILE_COUNT.fetch_add(1, Ordering::Relaxed);

        let c_slice = unsafe { std::slice::from_raw_parts(dev.c_map, TOTAL_C_ELEMS) };
        for (slot, &(mt, _kt, kind, _a_hi, _b_hi, sc)) in chunk.iter().enumerate() {
            match kind {
                0 => unpack_f32_slot_add_scaled(slot, c_slice, &mut p1[mt], sc),
                1 => unpack_f32_slot_add_scaled(slot, c_slice, &mut p2[mt], sc),
                _ => unpack_f32_slot_add_scaled(slot, c_slice, &mut p3[mt], sc),
            }
        }
    }

    let mut out = vec![Complex64::new(0.0, 0.0); m * l];
    for mt in 0..m_tiles {
        let mb = (m - mt * DIM).min(DIM);
        for i in 0..mb {
            let row_out = &mut out[(mt * DIM + i) * l..][..l];
            let off = i * DIM;
            for c in 0..l {
                let v1 = p1[mt][off + c] as f64;
                let v2 = p2[mt][off + c] as f64;
                let v3 = p3[mt][off + c] as f64;
                row_out[c] = Complex64::new((v1 - v2) * rescale, (v3 - v1 - v2) * rescale);
            }
        }
    }
    NPU_DISPATCH_COUNT.fetch_add(1, Ordering::Relaxed);
    Some(out)
}
