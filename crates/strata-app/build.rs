use std::env;

fn main() {
    if env::var_os("CARGO_FEATURE_CUDA").is_some()
        && env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows")
        && env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc")
    {
        // candle-kernels (compiled by nvcc) references defaultlib LIBCMT.
        println!("cargo:rustc-link-arg-bins=/NODEFAULTLIB:LIBCMT");
    }
}
