fn main() {
    #[cfg(feature = "desktop")]
    tauri_build::build();
    println!("cargo:rerun-if-changed=web");
    println!("cargo:rerun-if-changed=catalog");
    // Windows gives the main thread 1 MiB; the clap tree overflows it in debug builds.
    let target = std::env::var("TARGET").unwrap_or_default();
    if target.contains("windows-msvc") {
        println!("cargo:rustc-link-arg-bins=/STACK:8388608");
    } else if target.contains("windows-gnu") {
        println!("cargo:rustc-link-arg-bins=-Wl,--stack,8388608");
    }
}
