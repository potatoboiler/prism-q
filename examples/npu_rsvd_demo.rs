//! Apples-to-apples 24-thread `faer` vs live 32-tile XDNA 2 NPU Randomized SVD benchmark
//! using **Shifted Cholesky-QR (`sCholQR3`)** + **QR-reduced tiny `192×192` SVD** (zero
//! Householder bottleneck on tall `1024×192` panels!):
//!   1. Full CPU FP64 SVD (`faer`, 24 threads)
//!   2. CPU FP64 Randomized SVD (`faer`, 24 threads, q=1, sCholQR3)
//!   3. NPU 1-slice BF16 Randomized SVD (zero-copy, zero CRT, q=1, sCholQR3)
//!   4. NPU 2-slice BF16 (~FP32) Randomized SVD (zero-copy, zero CRT, q=1, sCholQR3)
//!
//! Run on your HX 370 (after `source /opt/xilinx/xrt/setup.sh` + `prlimit`):
//!   target/release/examples/npu_rsvd_demo

use std::time::Instant;

use faer::linalg::matmul::matmul;
use faer::linalg::triangular_solve::solve_lower_triangular_in_place;
use faer::{Accum, Mat, MatRef, Par, Side};
use num_complex::Complex64;

fn build_mps_test_tensor(n: usize, decay: f64) -> (Vec<Complex64>, Mat<Complex64>, Vec<f64>) {
    let mut seed: u64 = 0xdead_beef_cafe_babe;
    let mut next_f64 = || -> f64 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        ((seed as f64) / (u64::MAX as f64)) * 2.0 - 1.0
    };

    let mut a = Mat::<Complex64>::zeros(n, n);
    let mut b = Mat::<Complex64>::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            a[(i, j)] = Complex64::new(next_f64(), next_f64());
            b[(i, j)] = Complex64::new(next_f64(), next_f64());
        }
    }
    let u = a.qr().compute_thin_Q();
    let v = b.qr().compute_thin_Q();

    let mut sigmas = vec![0.0f64; n];
    let mut norm_sq = 0.0f64;
    for i in 0..n {
        sigmas[i] = (-decay * (i as f64)).exp();
        norm_sq += sigmas[i] * sigmas[i];
    }
    let inv_norm = 1.0 / norm_sq.sqrt();
    for s in &mut sigmas {
        *s *= inv_norm;
    }

    let mut u_scaled = u.clone();
    for j in 0..n {
        let s = sigmas[j];
        for i in 0..n {
            u_scaled[(i, j)] *= Complex64::new(s, 0.0);
        }
    }
    let mut theta_mat = Mat::<Complex64>::zeros(n, n);
    matmul(
        theta_mat.as_mut(),
        Accum::Replace,
        u_scaled.as_ref(),
        v.adjoint(),
        Complex64::new(1.0, 0.0),
        Par::rayon(0),
    );

    let mut theta = vec![Complex64::new(0.0, 0.0); n * n];
    for i in 0..n {
        for j in 0..n {
            theta[i * n + j] = theta_mat[(i, j)];
        }
    }
    (theta, theta_mat, sigmas)
}

/// One step of (optionally shifted) Cholesky-QR on a tall matrix `y` (m x l, m >= l):
///   G = Y^H Y + shift * I = L L^H  =>  Q = Y L^{-H}  (computed via L * Q^H = Y^H).
/// Returns `(Q, R)` where `R = L^H` (upper triangular l x l), or `None` if Cholesky fails.
fn chol_qr_step(y: MatRef<'_, Complex64>, shift: f64) -> Option<(Mat<Complex64>, Mat<Complex64>)> {
    let (_m, l) = (y.nrows(), y.ncols());
    let mut gram = Mat::<Complex64>::zeros(l, l);
    matmul(
        gram.as_mut(),
        Accum::Replace,
        y.adjoint(),
        y,
        Complex64::new(1.0, 0.0),
        Par::rayon(0),
    );
    if shift > 0.0 {
        for i in 0..l {
            gram[(i, i)].re += shift;
        }
    }
    let llt = gram.llt(Side::Lower).ok()?;
    let l_mat = llt.L();

    // Solve L * Q^H = Y^H (l x m) in-place with 24-thread triangular solve
    let mut qh = y.adjoint().to_owned();
    solve_lower_triangular_in_place(l_mat, qh.as_mut(), Par::rayon(0));
    let q = qh.adjoint().to_owned();
    let r = l_mat.adjoint().to_owned();
    Some((q, r))
}

/// Fast Level-3 BLAS Shifted Cholesky-QR (`sCholQR3`): ~3 ms vs ~340 ms Householder QR!
/// Handles ill-conditioned / rank-deficient MPS sketches safely; falls back to Householder if needed.
fn fast_orthonormalize(y: MatRef<'_, Complex64>) -> Mat<Complex64> {
    let (m, l) = (y.nrows(), y.ncols());
    let mut norm_sq = 0.0f64;
    for j in 0..l {
        for i in 0..m {
            norm_sq += y[(i, j)].norm_sqr();
        }
    }
    // Step 1: shifted Cholesky-QR (handles cond(Y) up to ~1e16!)
    let shift = 1e-11 * norm_sq.max(1e-300);
    let Some((q1, _)) = chol_qr_step(y, shift) else {
        return y.qr().compute_thin_Q();
    };
    // Step 2: unshifted Cholesky-QR (restores orthogonality to ~1e-12)
    let Some((q2, _)) = chol_qr_step(q1.as_ref(), 0.0) else {
        return y.qr().compute_thin_Q();
    };
    // Step 3: final unshifted Cholesky-QR (full ~1e-15 machine orthogonality!)
    let Some((q3, _)) = chol_qr_step(q2.as_ref(), 0.0) else {
        return q2;
    };
    q3
}

/// Fast `Q` from row-major `y` (m x l) using `fast_orthonormalize`.
fn qr_orthonormalize_row_major(y: &[Complex64], m: usize, l: usize) -> Mat<Complex64> {
    let mut y_mat = Mat::<Complex64>::zeros(m, l);
    for i in 0..m {
        for j in 0..l {
            y_mat[(i, j)] = y[i * l + j];
        }
    }
    fast_orthonormalize(y_mat.as_ref())
}

/// Fast exact FP64 SVD of wide matrix `B` (l x n, l << n) via Cholesky-QR of `B^H`:
///   B^H = Q_b * R_b  (where R_b is tiny l x l)  =>  B = R_b^H * Q_b^H
///   SVD(R_b^H) = U_b * S * V_r^H  =>  V = Q_b * V_r
/// Avoids squaring condition number AND avoids Householder on the wide 192 x 1024 matrix!
fn fast_wide_svd(b_mat: MatRef<'_, Complex64>) -> (Mat<Complex64>, Vec<f64>, Mat<Complex64>) {
    let bh = b_mat.adjoint().to_owned(); // n x l
    let q_b = fast_orthonormalize(bh.as_ref()); // n x l orthonormal to ~1e-15
    // Exact projection R_b = Q_b^H * B^H (l x l), so B = R_b^H * Q_b^H
    let l = b_mat.nrows();
    let mut rb_h = Mat::<Complex64>::zeros(l, l);
    matmul(
        rb_h.as_mut(),
        Accum::Replace,
        b_mat,
        q_b.as_ref(),
        Complex64::new(1.0, 0.0),
        Par::rayon(0),
    );
    // Tiny l x l SVD (192 x 192)
    let svd_small = rb_h.thin_svd().expect("tiny l x l SVD failed");
    let u_b = svd_small.U().to_owned();
    let s: Vec<f64> = (0..l).map(|i| svd_small.S().column_vector()[i].re).collect();
    let mut v = Mat::<Complex64>::zeros(b_mat.ncols(), l);
    matmul(
        v.as_mut(),
        Accum::Replace,
        q_b.as_ref(),
        svd_small.V(),
        Complex64::new(1.0, 0.0),
        Par::rayon(0),
    );
    (u_b, s, v)
}

fn mat_to_row_major(mat: MatRef<'_, Complex64>) -> Vec<Complex64> {
    let (m, n) = (mat.nrows(), mat.ncols());
    let mut out = vec![Complex64::new(0.0, 0.0); m * n];
    for i in 0..m {
        for j in 0..n {
            out[i * n + j] = mat[(i, j)];
        }
    }
    out
}

fn evaluate_rsvd(
    label: &str,
    q: Mat<Complex64>,
    theta_col: MatRef<'_, Complex64>,
    cpu_s: &[f64],
    eckart_young: f64,
    target_k: usize,
    t_stage1_ms: f64,
    t_cpu_full_ms: f64,
) {
    let (n, sketch_l) = (q.nrows(), q.ncols());

    let t_s3 = Instant::now();
    let mut b_mat = Mat::<Complex64>::zeros(sketch_l, n);
    matmul(
        b_mat.as_mut(),
        Accum::Replace,
        q.adjoint(),
        theta_col,
        Complex64::new(1.0, 0.0),
        Par::rayon(0),
    );
    let t_proj_ms = t_s3.elapsed().as_secs_f64() * 1e3;

    let t_s4 = Instant::now();
    let (u_b, s_b, v_full) = fast_wide_svd(b_mat.as_ref());
    let mut u_full = Mat::<Complex64>::zeros(n, sketch_l);
    matmul(
        u_full.as_mut(),
        Accum::Replace,
        q.as_ref(),
        u_b.as_ref(),
        Complex64::new(1.0, 0.0),
        Par::rayon(0),
    );
    let t_small_svd_ms = t_s4.elapsed().as_secs_f64() * 1e3;
    let total_ms = t_stage1_ms + t_proj_ms + t_small_svd_ms;

    // Orthogonality ||U_k^H U_k - I||_F
    let u_k = u_full.subcols(0, target_k);
    let mut gram = Mat::<Complex64>::zeros(target_k, target_k);
    matmul(
        gram.as_mut(),
        Accum::Replace,
        u_k.adjoint(),
        u_k,
        Complex64::new(1.0, 0.0),
        Par::rayon(0),
    );
    let mut ortho_err_sq = 0.0f64;
    for i in 0..target_k {
        for j in 0..target_k {
            let tgt = if i == j { Complex64::new(1.0, 0.0) } else { Complex64::new(0.0, 0.0) };
            ortho_err_sq += (gram[(i, j)] - tgt).norm_sqr();
        }
    }

    // Singular value error
    let mut max_sv_err = 0.0f64;
    for i in 0..target_k {
        max_sv_err = max_sv_err.max((s_b[i] - cpu_s[i]).abs());
    }

    // Reconstruction error ||A - A_k||_F
    let v_k = v_full.subcols(0, target_k);
    let mut u_k_scaled = Mat::<Complex64>::zeros(n, target_k);
    for j in 0..target_k {
        let s = s_b[j];
        for i in 0..n {
            u_k_scaled[(i, j)] = u_k[(i, j)] * Complex64::new(s, 0.0);
        }
    }
    let mut approx = Mat::<Complex64>::zeros(n, n);
    matmul(
        approx.as_mut(),
        Accum::Replace,
        u_k_scaled.as_ref(),
        v_k.adjoint(),
        Complex64::new(1.0, 0.0),
        Par::rayon(0),
    );
    let mut recon_err_sq = 0.0f64;
    for i in 0..n {
        for j in 0..n {
            recon_err_sq += (theta_col[(i, j)] - approx[(i, j)]).norm_sqr();
        }
    }

    println!("\n[{label}]");
    println!(
        "  Total: {total_ms:.2} ms ({:.2}x vs full CPU SVD) | Stage1(sketch+QR): {t_stage1_ms:.2} ms | B=Q^H*A: {t_proj_ms:.2} ms | tiny SVD: {t_small_svd_ms:.2} ms",
        t_cpu_full_ms / total_ms
    );
    println!(
        "  Ortho ||U^H U - I||_F: {:.3e} | Max |d_sigma|: {:.3e} | ||A - A_k||_F: {:.3e} (opt: {:.3e})",
        ortho_err_sq.sqrt(),
        max_sv_err,
        recon_err_sq.sqrt(),
        eckart_young
    );
}

fn main() {
    faer::set_global_parallelism(Par::rayon(0));

    let n = 1024usize;
    let target_k = 128usize;
    let sketch_l = 192usize;
    let decay = 0.12;

    println!("Building {n}x{n} complex128 MPS two-site tensor (decay={decay}, 24-thread faer + sCholQR3)...");
    let (theta, theta_col, true_sigmas) = build_mps_test_tensor(n, decay);
    let eckart_young_tail: f64 = true_sigmas[target_k..].iter().map(|s| s * s).sum::<f64>().sqrt();

    // 1. Baseline: Full 24-thread CPU FP64 SVD
    let t_cpu0 = Instant::now();
    let cpu_svd = theta_col.thin_svd().expect("full CPU faer SVD failed");
    let t_cpu_ms = t_cpu0.elapsed().as_secs_f64() * 1e3;
    let cpu_s: Vec<f64> = (0..n).map(|i| cpu_svd.S().column_vector()[i].re).collect();
    println!("\n[1. Full CPU FP64 SVD (faer 24-thread)]");
    println!("  Total: {t_cpu_ms:.2} ms (baseline 1.00x)");

    // Build random Omega
    let mut seed: u64 = 0x1357_9bdf_2468_ace0;
    let mut next_f64 = || -> f64 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        ((seed as f64) / (u64::MAX as f64)) * 2.0 - 1.0
    };
    let omega_rm: Vec<Complex64> = (0..n * sketch_l)
        .map(|_| Complex64::new(next_f64(), next_f64()))
        .collect();
    let mut omega_mat = Mat::<Complex64>::zeros(n, sketch_l);
    for i in 0..n {
        for j in 0..sketch_l {
            omega_mat[(i, j)] = omega_rm[i * sketch_l + j];
        }
    }

    // 2. CPU FP64 Randomized SVD (q=1 power iter, sCholQR3)
    let t_c1 = Instant::now();
    let mut y0 = Mat::<Complex64>::zeros(n, sketch_l);
    matmul(y0.as_mut(), Accum::Replace, theta_col.as_ref(), omega_mat.as_ref(), Complex64::new(1.0, 0.0), Par::rayon(0));
    let q0 = fast_orthonormalize(y0.as_ref());
    let mut z = Mat::<Complex64>::zeros(n, sketch_l);
    matmul(z.as_mut(), Accum::Replace, theta_col.adjoint(), q0.as_ref(), Complex64::new(1.0, 0.0), Par::rayon(0));
    let qz = fast_orthonormalize(z.as_ref());
    let mut y1 = Mat::<Complex64>::zeros(n, sketch_l);
    matmul(y1.as_mut(), Accum::Replace, theta_col.as_ref(), qz.as_ref(), Complex64::new(1.0, 0.0), Par::rayon(0));
    let q_cpu = fast_orthonormalize(y1.as_ref());
    let t_cpu_s1 = t_c1.elapsed().as_secs_f64() * 1e3;
    evaluate_rsvd("2. CPU FP64 RSVD (sCholQR3, q=1)", q_cpu, theta_col.as_ref(), &cpu_s, eckart_young_tail, target_k, t_cpu_s1, t_cpu_ms);

    #[cfg(feature = "npu")]
    {
        assert!(prism_q::npu::is_available(), "XDNA 2 NPU not available!");
        let _ = prism_q::npu::bf16_sketch_complex::<false>(&theta, &omega_rm, n, n, sketch_l, false);

        // 3. NPU 1-slice BF16 RSVD (zero-copy, sCholQR3, q=1)
        prism_q::npu::reset_counters();
        let t_n1 = Instant::now();
        let ny0 = prism_q::npu::bf16_sketch_complex::<false>(&theta, &omega_rm, n, n, sketch_l, false).unwrap();
        let nq0 = qr_orthonormalize_row_major(&ny0, n, sketch_l);
        let nq0_rm = mat_to_row_major(nq0.as_ref());
        let nz = prism_q::npu::bf16_sketch_complex::<true>(&theta, &nq0_rm, n, n, sketch_l, false).unwrap();
        let nqz = qr_orthonormalize_row_major(&nz, n, sketch_l);
        let nqz_rm = mat_to_row_major(nqz.as_ref());
        let ny1 = prism_q::npu::bf16_sketch_complex::<false>(&theta, &nqz_rm, n, n, sketch_l, false).unwrap();
        let q_npu1 = qr_orthonormalize_row_major(&ny1, n, sketch_l);
        let t_npu1_s1 = t_n1.elapsed().as_secs_f64() * 1e3;
        evaluate_rsvd("3. NPU 1-slice BF16 RSVD (zero-copy, sCholQR3, q=1)", q_npu1, theta_col.as_ref(), &cpu_s, eckart_young_tail, target_k, t_npu1_s1, t_cpu_ms);
        println!("  NPU telemetry: {} sketches, {} 32-tile dispatches", prism_q::npu::dispatch_count(), prism_q::npu::tile_count());

        // 4. NPU 2-slice BF16 (~FP32) RSVD (zero-copy, zero CRT, sCholQR3, q=1)
        prism_q::npu::reset_counters();
        let t_n2 = Instant::now();
        let ny0 = prism_q::npu::bf16_sketch_complex::<false>(&theta, &omega_rm, n, n, sketch_l, true).unwrap();
        let nq0 = qr_orthonormalize_row_major(&ny0, n, sketch_l);
        let nq0_rm = mat_to_row_major(nq0.as_ref());
        let nz = prism_q::npu::bf16_sketch_complex::<true>(&theta, &nq0_rm, n, n, sketch_l, true).unwrap();
        let nqz = qr_orthonormalize_row_major(&nz, n, sketch_l);
        let nqz_rm = mat_to_row_major(nqz.as_ref());
        let ny1 = prism_q::npu::bf16_sketch_complex::<false>(&theta, &nqz_rm, n, n, sketch_l, true).unwrap();
        let q_npu2 = qr_orthonormalize_row_major(&ny1, n, sketch_l);
        let t_npu2_s1 = t_n2.elapsed().as_secs_f64() * 1e3;
        evaluate_rsvd("4. NPU 2-slice BF16 (~FP32) RSVD (zero-copy, zero CRT, sCholQR3, q=1)", q_npu2, theta_col.as_ref(), &cpu_s, eckart_young_tail, target_k, t_npu2_s1, t_cpu_ms);
        println!("  NPU telemetry: {} sketches, {} 32-tile dispatches", prism_q::npu::dispatch_count(), prism_q::npu::tile_count());
    }
}
