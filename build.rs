fn main() {
    #[cfg(feature = "desktop")]
    tauri_build::build();
    work_assets();
    println!("cargo:rerun-if-changed=web/ui.html");
    println!("cargo:rerun-if-changed=web/lively");
    println!("cargo:rerun-if-changed=catalog");
    // Windows gives the main thread 1 MiB; the clap tree overflows it in debug builds.
    let target = std::env::var("TARGET").unwrap_or_default();
    if target.contains("windows-msvc") {
        println!("cargo:rustc-link-arg-bins=/STACK:8388608");
    } else if target.contains("windows-gnu") {
        println!("cargo:rustc-link-arg-bins=-Wl,--stack,8388608");
    }
}

/// Release jobs install the locked npm inputs before compiling; an ordinary
/// Rust-only build still works without Node and can opt into the PDF assets.
fn work_assets() {
    use std::path::Path;
    use std::{env, fs};

    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("web/work");
    let modules = root.join("node_modules");
    let pdf = modules.join("pdfjs-dist");
    let lib = modules.join("pdf-lib");
    let excel = modules.join("exceljs");
    let pako = modules.join("pako");
    println!("cargo:rerun-if-changed={}", pako.join("package.json").display());
    println!("cargo:rerun-if-changed={}", excel.join("package.json").display());
    println!("cargo:rerun-if-changed={}", root.join("package-lock.json").display());
    println!("cargo:rerun-if-changed={}", pdf.join("package.json").display());
    println!("cargo:rerun-if-changed={}", lib.join("package.json").display());
    // Every top-level page, script and stylesheet in web/work is served as-is.
    println!("cargo:rerun-if-changed={}", root.display());
    let mut pages: Vec<_> = fs::read_dir(&root)
        .expect("read web/work")
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| path.is_file())
        .filter_map(|path| {
            let name = path.file_name()?.to_str()?.to_owned();
            let mime = match path.extension()?.to_str()? {
                "html" => "text/html; charset=utf-8",
                "js" => "text/javascript; charset=utf-8",
                "css" => "text/css; charset=utf-8",
                "svg" => "image/svg+xml",
                _ => return None,
            };
            println!("cargo:rerun-if-changed={}", path.display());
            Some((name, mime, path))
        })
        .collect();
    pages.sort();
    let mut table = String::from("const WORK_PAGES: &[(&str, &str, &[u8])] = &[\n");
    for (name, mime, path) in pages {
        table.push_str(&format!("({:?}, {mime:?}, include_bytes!({:?})),\n", format!("/work/{name}"), path.to_string_lossy()));
    }
    table.push_str("];\n");
    let out = Path::new(&env::var_os("OUT_DIR").expect("OUT_DIR")).join("work_assets.rs");
    let mut files = vec![
        ("/work/vendor/pdf.mjs".to_owned(), "text/javascript; charset=utf-8", pdf.join("legacy/build/pdf.min.mjs")),
        ("/work/vendor/pdf.worker.mjs".to_owned(), "text/javascript; charset=utf-8", pdf.join("legacy/build/pdf.worker.min.mjs")),
        ("/work/vendor/pdf-lib.js".to_owned(), "text/javascript; charset=utf-8", lib.join("dist/pdf-lib.min.js")),
        ("/work/vendor/pdf.css".to_owned(), "text/css; charset=utf-8", pdf.join("web/pdf_viewer.css")),
        ("/work/vendor/PDFJS-LICENSE.txt".to_owned(), "text/plain; charset=utf-8", pdf.join("LICENSE")),
        ("/work/vendor/PDFLIB-LICENSE.txt".to_owned(), "text/plain; charset=utf-8", lib.join("LICENSE.md")),
    ];
    let mut source = String::from("const WORK_ASSETS: &[(&str, &str, &[u8])] = &[\n");
    if files.iter().all(|(_, _, file)| file.is_file()) {
        for dir in ["cmaps", "standard_fonts", "wasm", "iccs"] {
            if let Ok(entries) = fs::read_dir(pdf.join(dir)) {
                for entry in entries.flatten().filter(|entry| entry.path().is_file()) {
                    let name = entry.file_name().to_string_lossy().into_owned();
                    let mime = if name.ends_with(".wasm") {
                        "application/wasm"
                    } else if name.ends_with(".js") {
                        "text/javascript; charset=utf-8"
                    } else if name.starts_with("LICENSE") {
                        "text/plain; charset=utf-8"
                    } else {
                        "application/octet-stream"
                    };
                    files.push((format!("/work/vendor/{dir}/{name}"), mime, entry.path()));
                }
            }
        }
        if excel.join("dist/exceljs.min.js").is_file() {
            files.push(("/work/vendor/exceljs.js".into(), "text/javascript; charset=utf-8", excel.join("dist/exceljs.min.js")));
            files.push(("/work/vendor/EXCELJS-LICENSE.txt".into(), "text/plain; charset=utf-8", excel.join("LICENSE")));
        }
        if pako.join("dist/pako_inflate.min.js").is_file() {
            files.push(("/work/vendor/pako.js".into(), "text/javascript; charset=utf-8", pako.join("dist/pako_inflate.min.js")));
            files.push(("/work/vendor/PAKO-LICENSE.txt".into(), "text/plain; charset=utf-8", pako.join("LICENSE")));
        }
        files.sort_by(|a, b| a.0.cmp(&b.0));
        for (url, mime, file) in files {
            source.push_str(&format!("({url:?}, {mime:?}, include_bytes!({:?})),\n", file.to_string_lossy()));
        }
    }
    source.push_str("];\n");
    source.push_str(&table);
    fs::write(out, source).expect("write the PDF asset map");
}
