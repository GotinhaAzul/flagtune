//! The native window: the same app as `flagtune ui`, in a system WebView.
//!
//! The local server binds 127.0.0.1 on a fixed port (8090, or the next free
//! one), so the page's saved state survives restarts. Downloads land in the
//! Downloads folder, links to other sites open in the default browser, and
//! closing the window stops llama-server and any running job.

use std::path::{Path, PathBuf};

use tauri::webview::DownloadEvent;
use tauri::{RunEvent, Url, WebviewUrl, WebviewWindowBuilder};

use crate::app::{self, Config};
use crate::paths;
use crate::serve;

/// A file name for a download from our own server, or for a file the page made
/// itself: a blob address is only an id, so the webview's `suggested` name counts.
fn download_name(url: &Url, suggested: &Path) -> String {
    if url.scheme() == "blob" {
        let name = suggested.file_name().map(|n| n.to_string_lossy().into_owned());
        return name.unwrap_or_else(|| "download".into());
    }
    let segs: Vec<&str> = url.path_segments().map(|s| s.collect()).unwrap_or_default();
    match segs.as_slice() {
        ["api", "models", id, "export", name] if *name != "Modelfile" => format!("{id}-{name}"),
        [.., last] if !last.is_empty() => last.to_string(),
        _ => "download".into(),
    }
}

/// `dir/name`, or `dir/name (2)` and so on when it exists.
fn free_path(dir: PathBuf, name: &str) -> PathBuf {
    let first = dir.join(name);
    if !first.exists() {
        return first;
    }
    let (stem, ext) = match name.rsplit_once('.') {
        Some((s, e)) if !s.is_empty() => (s.to_string(), format!(".{e}")),
        _ => (name.to_string(), String::new()),
    };
    (2..1000).map(|i| dir.join(format!("{stem} ({i}){ext}"))).find(|p| !p.exists()).unwrap_or(first)
}

pub fn run() -> i32 {
    let cfg = Config { desktop: true, ..Config::default() };
    let (core, addr, _stop) = match app::start_server(cfg, "127.0.0.1", serve::DEFAULT_PORT, true) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("flagtune: {e}");
            return 2;
        }
    };
    let url: Url = format!("http://{addr}/").parse().expect("local url");
    let origin = url.origin();
    let on_exit = core.clone();
    let built = tauri::Builder::default()
        .setup(move |a| {
            WebviewWindowBuilder::new(a, "main", WebviewUrl::External(url.clone()))
                .title("flagtune")
                .inner_size(1180.0, 820.0)
                .min_inner_size(400.0, 560.0)
                .on_navigation(move |nav| {
                    if nav.origin() == origin || nav.scheme() == "about" || nav.scheme() == "data" || nav.scheme() == "blob" {
                        return true;
                    }
                    if matches!(nav.scheme(), "http" | "https" | "mailto") {
                        let _ = open::that_detached(nav.as_str());
                    }
                    false
                })
                .on_download(|_wv, event| {
                    if let DownloadEvent::Requested { url, destination } = event {
                        let dir = paths::downloads_dir();
                        let _ = std::fs::create_dir_all(&dir);
                        *destination = free_path(dir, &download_name(&url, destination));
                    }
                    true
                })
                .build()?;
            Ok(())
        })
        .build(tauri::generate_context!());
    let tauri_app = match built {
        Ok(a) => a,
        Err(e) => {
            eprintln!("flagtune: cannot open the window: {e}");
            eprintln!("flagtune: the browser version still works: flagtune ui");
            core.shutdown();
            return 2;
        }
    };
    // A logout or `kill` sends SIGTERM rather than closing the window; stop
    // llama-server (its own process group) so it does not keep the VRAM.
    let on_term = core.clone();
    crate::signals::on_terminate(move || {
        on_term.shutdown();
        std::process::exit(0);
    });
    tauri_app.run(move |_, event| {
        if let RunEvent::Exit = event {
            on_exit.shutdown();
        }
    });
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_downloads_like_the_server() {
        let u = |s: &str| -> Url { s.parse().unwrap() };
        assert_eq!(download_name(&u("http://127.0.0.1:8090/api/models/qwen/export/run.sh"), Path::new("")), "qwen-run.sh");
        assert_eq!(download_name(&u("http://127.0.0.1:8090/api/models/qwen/export/Modelfile"), Path::new("")), "Modelfile");
        assert_eq!(download_name(&u("http://127.0.0.1:8090/api/models/qwen.tar"), Path::new("")), "qwen.tar");
        let made = u("blob:http://127.0.0.1:8090/0b9e6a4c-77f0");
        assert_eq!(download_name(&made, Path::new("/home/me/Lisbon trip.md")), "Lisbon trip.md");
        assert_eq!(download_name(&made, Path::new("")), "download");
    }
}
