//! Direct Rust -> XRT C++ shim -> 32-tile XDNA 2 (NPU2) BF16->FP32 2M Ozaki-II ZGEMM.
//!
//! Zero Python at runtime. Barrett-reduced encode & 15-step borrow-negated Garner CRT.

use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int};
use std::path::PathBuf;
use std::time::Instant;

const DIM: usize = 256;
const TILE: usize = 64;
const GRID: usize = DIM / TILE; // 4
const NUM_COLS: usize = 8;
const NUM_ROWS: usize = 4; // 32 AIE2P tiles total
const GROUPS_PER_COL: usize = 15; // 8 * 15 = 120 = 30 moduli * 4 n_tiles
const K_TILES: usize = 4;
const TILE_ELEMS: usize = TILE * TILE; // 4096

const A_SLAB_ELEMS: usize = NUM_ROWS * TILE_ELEMS; // 16384
const C_SLAB_ELEMS: usize = NUM_ROWS * TILE_ELEMS; // 16384
const TOTAL_A_ELEMS: usize = NUM_COLS * GROUPS_PER_COL * K_TILES * A_SLAB_ELEMS;
const TOTAL_B_ELEMS: usize = NUM_COLS * GROUPS_PER_COL * K_TILES * TILE_ELEMS;
const TOTAL_C_ELEMS: usize = NUM_COLS * GROUPS_PER_COL * C_SLAB_ELEMS;

const NUM_MOD: usize = 15;
const CALLS: usize = 2 * NUM_MOD; // 30
const SCALE_BITS: i32 = 53;

const PRIMES: [i32; NUM_MOD] = [
    509, 461, 457, 449, 433, 421, 409, 401, 397, 389, 373, 353, 349, 337, 317,
];

#[repr(C)]
struct NpuCtx {
    _private: [u8; 0],
}

extern "C" {
    fn npu_last_error() -> *const c_char;
    fn npu_init(
        xclbin_path: *const c_char,
        insts_path: *const c_char,
        a_bytes: usize,
        b_bytes: usize,
        c_bytes: usize,
    ) -> *mut NpuCtx;
    fn npu_a_ptr(ctx: *mut NpuCtx) -> *mut u16;
    fn npu_b_ptr(ctx: *mut NpuCtx) -> *mut u16;
    fn npu_c_ptr(ctx: *mut NpuCtx) -> *const f32;
    fn npu_run(ctx: *mut NpuCtx, sync_inputs: c_int) -> c_int;
    fn npu_free(ctx: *mut NpuCtx);
}

fn last_err() -> String {
    unsafe { CStr::from_ptr(npu_last_error()).to_string_lossy().into_owned() }
}

struct NpuHandle {
    ctx: *mut NpuCtx,
    a_map: *mut u16,
    b_map: *mut u16,
    c_map: *const f32,
}

impl NpuHandle {
    fn open(xclbin_path: &PathBuf, insts_path: &PathBuf) -> Self {
        let xclbin_c = CString::new(xclbin_path.to_str().unwrap()).unwrap();
        let insts_c = CString::new(insts_path.to_str().unwrap()).unwrap();
        let ctx = unsafe {
            npu_init(
                xclbin_c.as_ptr(),
                insts_c.as_ptr(),
                TOTAL_A_ELEMS * 2,
                TOTAL_B_ELEMS * 2,
                TOTAL_C_ELEMS * 4,
            )
        };
        assert!(!ctx.is_null(), "npu_init failed: {}", last_err());
        let a_map = unsafe { npu_a_ptr(ctx) };
        let b_map = unsafe { npu_b_ptr(ctx) };
        let c_map = unsafe { npu_c_ptr(ctx) };
        Self { ctx, a_map, b_map, c_map }
    }

    fn run(&self, sync_inputs: bool) {
        let rc = unsafe { npu_run(self.ctx, if sync_inputs { 1 } else { 0 }) };
        assert_eq!(rc, 0, "npu_run failed: {}", last_err());
    }
}

impl Drop for NpuHandle {
    fn drop(&mut self) {
        unsafe { npu_free(self.ctx) };
    }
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

/// Fast Barrett reduction for non-negative u < 2^31 mod p (p <= 509): 0 idiv instructions!
#[inline(always)]
fn barrett_u32(u: u32, p: u32, mu32: u64) -> i32 {
    let q = ((u as u64 * mu32) >> 32) as u32;
    let mut r = u - q * p;
    if r >= p {
        r -= p;
    }
    r as i32
}

/// Fast signed Barrett reduction for |x| < 2^60 mod p (p <= 509): 1 u128 mul-hi, 0 idiv!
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

fn scale_matrix(re: &[f64], im: &[f64]) -> (Vec<i64>, Vec<i64>, f64) {
    let mut max_abs = 1e-300f64;
    for (&r, &i) in re.iter().zip(im.iter()) {
        max_abs = max_abs.max(r.abs()).max(i.abs());
    }
    let exp = max_abs.log2().ceil() as i32;
    let scale = 2.0f64.powi(SCALE_BITS - exp);
    let r_int: Vec<i64> = re.iter().map(|&v| (v * scale).round() as i64).collect();
    let i_int: Vec<i64> = im.iter().map(|&v| (v * scale).round() as i64).collect();
    (r_int, i_int, scale)
}

/// Zero-copy Barrett-reduced encode directly into XRT DMA buffers.
fn encode_32tile_zero_copy(
    tbl: &OzakiTables,
    ar_f: &[f64],
    ai_f: &[f64],
    br_f: &[f64],
    bi_f: &[f64],
    a_out: &mut [u16],
    b_out: &mut [u16],
) -> f64 {
    let (ar, ai, sa) = scale_matrix(ar_f, ai_f);
    let (br, bi, sb) = scale_matrix(br_f, bi_f);

    let a_chunk = 8 * K_TILES * A_SLAB_ELEMS;
    let b_chunk = 8 * K_TILES * TILE_ELEMS;

    std::thread::scope(|scope| {
        for (idx, (a_prime_out, b_prime_out)) in a_out
            .chunks_exact_mut(a_chunk)
            .zip(b_out.chunks_exact_mut(b_chunk))
            .enumerate()
        {
            let ar = &ar;
            let ai = &ai;
            let br = &br;
            let bi = &bi;
            let p = PRIMES[idx] as u32;
            let p64 = p as u64;
            let s = tbl.sqrt_neg1[idx] as u32;
            let mu32 = tbl.mu32[idx];
            let mu64 = tbl.mu64[idx];
            let lut = &tbl.bf16_lut[idx];

            scope.spawn(move || {
                // Compute both + and - branches in a SINGLE pass over ar/ai (halves Barrett ops!)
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

    sa * sb
}

/// Fast Barrett Garner CRT with O(15) in-place mixed-radix borrow negation (zero idiv!).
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

    // Exact lexicographic sign test vs M/2
    let mut is_neg = false;
    for i in (0..NUM_MOD).rev() {
        if v[i] > tbl.half_p[i] {
            is_neg = true;
            break;
        } else if v[i] < tbl.half_p[i] {
            break;
        }
    }

    // O(15) in-place mixed-radix negation with borrow (replaces second Garner pass!)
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
    if is_neg {
        -mag * inv_scale
    } else {
        mag * inv_scale
    }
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

                            // Signed Barrett mod p for |c| < 2^24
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

fn cpu_complex_gemm(
    ar: &[f64],
    ai: &[f64],
    br: &[f64],
    bi: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let mut cr = vec![0.0f64; DIM * DIM];
    let mut ci = vec![0.0f64; DIM * DIM];
    let n_threads = 16usize;
    let rows_per_thread = DIM / n_threads;

    std::thread::scope(|scope| {
        for (tid, (cr_s, ci_s)) in cr
            .chunks_exact_mut(rows_per_thread * DIM)
            .zip(ci.chunks_exact_mut(rows_per_thread * DIM))
            .enumerate()
        {
            let r0 = tid * rows_per_thread;
            scope.spawn(move || {
                for dr in 0..rows_per_thread {
                    let i = r0 + dr;
                    for k in 0..DIM {
                        let a_r = ar[i * DIM + k];
                        let a_i = ai[i * DIM + k];
                        let b_row = k * DIM;
                        let c_row = dr * DIM;
                        for j in 0..DIM {
                            let b_r = br[b_row + j];
                            let b_i = bi[b_row + j];
                            cr_s[c_row + j] += a_r * b_r - a_i * b_i;
                            ci_s[c_row + j] += a_r * b_i + a_i * b_r;
                        }
                    }
                }
            });
        }
    });
    (cr, ci)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let cpu_only = args.iter().any(|a| a == "--cpu-only");
    let iters: usize = 20;

    let tbl = OzakiTables::new();

    let mut seed: u64 = 0x1234_5678_9abc_def0;
    let mut next_f64 = || -> f64 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        ((seed as f64) / (u64::MAX as f64)) * 2.0 - 1.0
    };

    let scale_norm = 1.0 / (DIM as f64).sqrt();
    let ar: Vec<f64> = (0..DIM * DIM).map(|_| next_f64() * scale_norm).collect();
    let ai: Vec<f64> = (0..DIM * DIM).map(|_| next_f64() * scale_norm).collect();
    let br: Vec<f64> = (0..DIM * DIM).map(|_| next_f64() * scale_norm).collect();
    let bi: Vec<f64> = (0..DIM * DIM).map(|_| next_f64() * scale_norm).collect();

    let (ref_r, ref_i) = cpu_complex_gemm(&ar, &ai, &br, &bi);

    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let build_dir = manifest_dir.parent().unwrap().join("build");
    let xclbin = build_dir.join("mm_bf16_f32_32tile_k256.xclbin");
    let insts = build_dir.join("mm_bf16_f32_32tile_k256.insts.bin");

    let mut cr = vec![0.0f64; DIM * DIM];
    let mut ci = vec![0.0f64; DIM * DIM];
    let bf16_flops = (CALLS * 2 * DIM * DIM * DIM) as f64;

    if cpu_only {
        let mut a_buf = vec![0u16; TOTAL_A_ELEMS];
        let mut b_buf = vec![0u16; TOTAL_B_ELEMS];
        let t0 = Instant::now();
        let combined_scale = encode_32tile_zero_copy(&tbl, &ar, &ai, &br, &bi, &mut a_buf, &mut b_buf);
        let t_enc_ms = t0.elapsed().as_secs_f64() * 1e3;
        let c_dummy = vec![0.0f32; TOTAL_C_ELEMS];
        let t1 = Instant::now();
        decode_32tile_crt(&tbl, &c_dummy, combined_scale, &mut cr, &mut ci);
        let t_dec_ms = t1.elapsed().as_secs_f64() * 1e3;
        println!("Barrett Rust encode: {t_enc_ms:.3} ms | Barrett Rust CRT decode: {t_dec_ms:.3} ms");
        return;
    }

    let npu = NpuHandle::open(&xclbin, &insts);
    let a_slice = unsafe { std::slice::from_raw_parts_mut(npu.a_map, TOTAL_A_ELEMS) };
    let b_slice = unsafe { std::slice::from_raw_parts_mut(npu.b_map, TOTAL_B_ELEMS) };
    let c_slice = unsafe { std::slice::from_raw_parts(npu.c_map, TOTAL_C_ELEMS) };

    // Warmup encode + run + decode
    let combined_scale = encode_32tile_zero_copy(&tbl, &ar, &ai, &br, &bi, a_slice, b_slice);
    npu.run(true);
    decode_32tile_crt(&tbl, c_slice, combined_scale, &mut cr, &mut ci);

    let t_enc0 = Instant::now();
    let combined_scale = encode_32tile_zero_copy(&tbl, &ar, &ai, &br, &bi, a_slice, b_slice);
    let t_enc_ms = t_enc0.elapsed().as_secs_f64() * 1e3;

    let mut full_times = Vec::with_capacity(iters);
    for _ in 0..iters {
        let ts = Instant::now();
        npu.run(true);
        full_times.push(ts.elapsed().as_secs_f64() * 1e3);
    }
    full_times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let t_npu_full = full_times[iters / 2];

    let mut res_times = Vec::with_capacity(iters);
    for _ in 0..iters {
        let ts = Instant::now();
        npu.run(false);
        res_times.push(ts.elapsed().as_secs_f64() * 1e3);
    }
    res_times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let t_npu_res = res_times[iters / 2];

    let t_dec0 = Instant::now();
    decode_32tile_crt(&tbl, c_slice, combined_scale, &mut cr, &mut ci);
    let t_dec_ms = t_dec0.elapsed().as_secs_f64() * 1e3;

    drop(npu);

    let mut err_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    let mut max_err = 0.0f64;
    for k in 0..DIM * DIM {
        let dr = cr[k] - ref_r[k];
        let di = ci[k] - ref_i[k];
        let e2 = dr * dr + di * di;
        err_sq += e2;
        ref_sq += ref_r[k] * ref_r[k] + ref_i[k] * ref_i[k];
        max_err = max_err.max(e2.sqrt());
    }
    let rel_l2 = (err_sq / ref_sq).sqrt();

    let total_e2e = t_enc_ms + t_npu_full + t_dec_ms;
    println!("=== Direct Rust (Barrett) -> XRT -> 32-Tile XDNA 2 BF16 2M Ozaki-II ===");
    println!("Matrix shape:             256x256x256 complex128 (zero Python!)");
    println!("Relative L2 error:        {rel_l2:.3e}  (complex128 eps = 2.22e-16)");
    println!("Max abs error:            {max_err:.3e}");
    println!("Barrett zero-copy encode: {t_enc_ms:.3} ms");
    println!(
        "NPU 32-tile (w/ sync):    {t_npu_full:.3} ms  ({:.1} GFLOPS bf16)",
        bf16_flops / (t_npu_full * 1e-3) / 1e9
    );
    println!(
        "NPU 32-tile (resident):   {t_npu_res:.3} ms  ({:.1} GFLOPS bf16)",
        bf16_flops / (t_npu_res * 1e-3) / 1e9
    );
    println!("Barrett Garner CRT:       {t_dec_ms:.3} ms");
    println!("Total end-to-end (Rust):  {total_e2e:.3} ms");
}
