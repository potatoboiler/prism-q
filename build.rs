use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    if env::var_os("CARGO_FEATURE_NPU").is_none() {
        return;
    }

    let xrt_root = env::var("XILINX_XRT").unwrap_or_else(|_| "/opt/xilinx/xrt".to_string());
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let obj_path = out_dir.join("xrt_npu_shim.o");
    let lib_path = out_dir.join("libxrt_npu_shim.a");

    println!("cargo:rerun-if-changed=src/npu/csrc/xrt_npu_shim.cpp");
    println!("cargo:rerun-if-env-changed=XILINX_XRT");

    let status = Command::new("g++")
        .args([
            "-O3",
            "-std=c++17",
            "-fPIC",
            "-c",
            "src/npu/csrc/xrt_npu_shim.cpp",
            &format!("-I{xrt_root}/include"),
            "-o",
            obj_path.to_str().unwrap(),
        ])
        .status()
        .expect("failed to invoke g++ for --features npu (install gcc-c++ and libuuid-devel)");
    assert!(status.success(), "g++ failed compiling src/npu/csrc/xrt_npu_shim.cpp");

    let status = Command::new("ar")
        .args(["rcs", lib_path.to_str().unwrap(), obj_path.to_str().unwrap()])
        .status()
        .expect("failed to invoke ar");
    assert!(status.success(), "ar failed");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-search=native={xrt_root}/lib64");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{xrt_root}/lib64");
    println!("cargo:rustc-link-lib=static=xrt_npu_shim");
    println!("cargo:rustc-link-lib=dylib=xrt_coreutil");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
