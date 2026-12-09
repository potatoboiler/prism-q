//! Live `prism-q` MPS simulation running `Complex64` contractions on the AMD XDNA 2 NPU
//! via 32-tile BF16->FP32 2M Ozaki-II (`--features npu`).
//!
//! Run on your HX 370 (after `source /opt/xilinx/xrt/setup.sh` + `prlimit`):
//!   PRISM_NPU_MIN_WORK=65536 cargo run --release --features npu --example npu_mps_demo

use std::time::Instant;

use prism_q::circuit::Circuit;
use prism_q::gates::Gate;
use prism_q::{BackendKind, simulate};

fn build_entangling_brickwork(n_qubits: usize, depth: usize) -> Circuit {
    let mut c = Circuit::new(n_qubits, 0);
    for layer in 0..depth {
        for q in 0..n_qubits {
            let a = 0.37 * (layer as f64 + 1.0) + 0.19 * (q as f64 + 1.0);
            let b = 0.53 * (layer as f64 + 1.0) - 0.29 * (q as f64 + 1.0);
            c.add_gate(Gate::Ry(a), &[q]);
            c.add_gate(Gate::Rz(b), &[q]);
        }
        let start = layer % 2;
        let mut q = start;
        while q + 1 < n_qubits {
            c.add_gate(Gate::Cx, &[q, q + 1]);
            q += 2;
        }
    }
    c
}

fn main() {
    let n_qubits = 14;
    let depth = 10;
    let max_bond_dim = 128; // exact for 14 qubits (2^7 = 128)!
    let circuit = build_entangling_brickwork(n_qubits, depth);

    // 1. Exact Statevector reference
    let t_sv = Instant::now();
    let sv_res = simulate(&circuit)
        .backend(BackendKind::Statevector)
        .seed(42)
        .run()
        .expect("statevector failed");
    let sv_ms = t_sv.elapsed().as_secs_f64() * 1e3;
    let sv_probs = sv_res.probabilities.expect("no sv probs").to_vec();

    // 2. MPS simulation (routed to XDNA 2 NPU when built with `--features npu`)
    #[cfg(feature = "npu")]
    {
        prism_q::npu::reset_counters();
        println!(
            "XDNA 2 NPU available: {} (min_work = {})",
            prism_q::npu::is_available(),
            prism_q::npu::min_npu_gemm_work()
        );
    }

    let t_mps = Instant::now();
    let mps_res = simulate(&circuit)
        .backend(BackendKind::Mps { max_bond_dim })
        .seed(42)
        .run()
        .expect("mps failed");
    let mps_ms = t_mps.elapsed().as_secs_f64() * 1e3;
    let mps_probs = mps_res.probabilities.expect("no mps probs").to_vec();

    let mut max_prob_diff = 0.0f64;
    let mut tvd = 0.0f64;
    for (&p_sv, &p_mps) in sv_probs.iter().zip(mps_probs.iter()) {
        let d = (p_sv - p_mps).abs();
        max_prob_diff = max_prob_diff.max(d);
        tvd += 0.5 * d;
    }

    println!("Circuit:          {n_qubits}q brickwork, depth={depth}, MPS chi={max_bond_dim}");
    println!("Statevector time: {sv_ms:.2} ms");
    println!("MPS time:         {mps_ms:.2} ms");
    println!("Max |p_mps-p_sv|: {max_prob_diff:.3e}");
    println!("TVD vs exact SV:  {tvd:.3e}");
    #[cfg(feature = "npu")]
    println!(
        "NPU telemetry:    {} GEMM dispatches, {} 256^3 NPU tiles executed",
        prism_q::npu::dispatch_count(),
        prism_q::npu::tile_count()
    );

    assert!(
        tvd < 1e-10,
        "MPS vs Statevector TVD too large: {tvd:.3e}"
    );
    println!("PASS: Live MPS simulation matches exact Statevector to machine precision!");
}
