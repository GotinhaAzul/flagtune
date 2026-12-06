fn main() {
    #[cfg(feature = "desktop")]
    tauri_build::build();
    println!("cargo:rerun-if-changed=web");
    println!("cargo:rerun-if-changed=catalog");
}
