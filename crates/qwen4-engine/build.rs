use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const CUDA_ENV_VARS: [&str; 4] = [
    "CUDA_PATH",
    "CUDA_HOME",
    "CUDA_ROOT",
    "CUDA_TOOLKIT_ROOT_DIR",
];

fn has_real_nvrtc_lib() -> bool {
    for var in CUDA_ENV_VARS {
        if let Some(root) = env::var_os(var) {
            let p = PathBuf::from(root).join("lib").join("x64").join("nvrtc.lib");
            if p.exists() {
                return true;
            }
        }
    }
    Path::new(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\lib\x64\nvrtc.lib")
        .exists()
}

fn main() {
    for var in CUDA_ENV_VARS {
        println!("cargo:rerun-if-env-changed={var}");
    }

    if env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return;
    }

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_env = env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();
    if target_os != "windows" || target_env != "msvc" {
        return;
    }

    if has_real_nvrtc_lib() {
        return;
    }

    // Minimal CUDA toolkit installs on Windows may omit nvrtc.lib / nvrtc64_*.dll
    // even though cudarc (via candle-core) unconditionally passes `-l dylib=nvrtc`.
    // candle-core precompiles all kernels via nvcc and never invokes nvrtc at runtime;
    // build a local fallback archive in OUT_DIR so MSVC link.exe can resolve the link.
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR not set"));
    let stub_rs = out_dir.join("nvrtc_stub.rs");
    let stub_obj = out_dir.join("nvrtc_stub.obj");
    let stub_lib = out_dir.join("nvrtc.lib");

    let stub_src = r#"#![no_std]
#![allow(non_snake_case)]

const NVRTC_ERROR_INTERNAL_ERROR: u32 = 11;
static ERR_MSG: &[u8] = b"nvrtc is not installed in CUDA toolkit\0";

#[no_mangle]
pub extern "C" fn nvrtcGetErrorString(_res: u32) -> *const u8 {
    ERR_MSG.as_ptr()
}

macro_rules! nvrtc_stub {
    ($($name:ident),* $(,)?) => {
        $(
            #[no_mangle]
            pub extern "C" fn $name() -> u32 {
                NVRTC_ERROR_INTERNAL_ERROR
            }
        )*
    };
}

nvrtc_stub!(
    nvrtcAddNameExpression,
    nvrtcCompileProgram,
    nvrtcCreateProgram,
    nvrtcDestroyProgram,
    nvrtcGetCUBIN,
    nvrtcGetCUBINSize,
    nvrtcGetLTOIR,
    nvrtcGetLTOIRSize,
    nvrtcGetLoweredName,
    nvrtcGetNumSupportedArchs,
    nvrtcGetOptiXIR,
    nvrtcGetOptiXIRSize,
    nvrtcGetPTX,
    nvrtcGetPTXSize,
    nvrtcGetProgramLog,
    nvrtcGetProgramLogSize,
    nvrtcGetSupportedArchs,
    nvrtcVersion,
);
"#;

    fs::write(&stub_rs, stub_src).expect("failed to write nvrtc_stub.rs");

    let rustc = env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    let target = env::var("TARGET").expect("TARGET not set");
    let status = Command::new(rustc)
        .arg("--crate-type")
        .arg("lib")
        .arg("--emit=obj")
        .arg("--edition")
        .arg("2021")
        .arg("--target")
        .arg(&target)
        .arg("-C")
        .arg("opt-level=2")
        .arg("-C")
        .arg("panic=abort")
        .arg(&stub_rs)
        .arg("-o")
        .arg(&stub_obj)
        .status()
        .expect("failed to invoke rustc for nvrtc_stub.obj");

    assert!(status.success(), "rustc failed to build nvrtc_stub.obj");

    let lib_status = Command::new("lib.exe")
        .arg("/NOLOGO")
        .arg(format!("/OUT:{}", stub_lib.display()))
        .arg(&stub_obj)
        .status()
        .expect("failed to invoke lib.exe for nvrtc.lib stub");

    assert!(lib_status.success(), "lib.exe failed to build nvrtc.lib stub");
    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-arg=/NODEFAULTLIB:LIBCMT");
}
