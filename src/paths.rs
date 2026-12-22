//! Where flagtune keeps its state, on every platform.
//!
//! Linux keeps the old layout (`~/.local/share/flagtune`), macOS uses
//! `~/Library/Application Support/flagtune`, Windows `%APPDATA%\flagtune`.
//! `FLAGTUNE_STATE` and `FLAGTUNE_MODELS` override them.

use std::env;
use std::path::{Path, PathBuf};

pub fn home() -> PathBuf {
    dirs::home_dir().unwrap_or_else(|| PathBuf::from("."))
}

/// `~` and `~/...` expanded; anything else unchanged.
pub fn expand_user(p: &str) -> PathBuf {
    if p == "~" {
        return home();
    }
    if let Some(rest) = p.strip_prefix("~/").or_else(|| p.strip_prefix("~\\")) {
        return home().join(rest);
    }
    PathBuf::from(p)
}

pub fn state_dir() -> PathBuf {
    if let Ok(v) = env::var("FLAGTUNE_STATE") {
        if !v.trim().is_empty() {
            return expand_user(&v);
        }
    }
    // Local, not roaming, on Windows: tens of GB of weights must not sync.
    dirs::data_local_dir().unwrap_or_else(|| home().join(".local").join("share")).join("flagtune")
}

pub fn models_dir() -> PathBuf {
    if let Ok(v) = env::var("FLAGTUNE_MODELS") {
        if !v.trim().is_empty() {
            return expand_user(&v);
        }
    }
    state_dir().join("models")
}

pub fn log_dir() -> PathBuf {
    state_dir().join("logs")
}

pub fn settings_path() -> PathBuf {
    state_dir().join("settings.json")
}

pub fn downloads_dir() -> PathBuf {
    dirs::download_dir().unwrap_or_else(|| home().join("Downloads"))
}

/// Absolute path without requiring the file to exist.
pub fn absolute(p: &Path) -> PathBuf {
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        env::current_dir().map(|d| d.join(p)).unwrap_or_else(|_| p.to_path_buf())
    }
}

/// `fs::canonicalize` without the `\\?\` prefix Windows adds.
pub fn resolve(p: &Path) -> PathBuf {
    match std::fs::canonicalize(p) {
        Ok(r) => strip_verbatim(r),
        Err(_) => absolute(p),
    }
}

fn strip_verbatim(p: PathBuf) -> PathBuf {
    #[cfg(windows)]
    {
        let s = p.to_string_lossy();
        if let Some(rest) = s.strip_prefix(r"\\?\UNC\") {
            return PathBuf::from(format!(r"\\{rest}"));
        }
        if let Some(rest) = s.strip_prefix(r"\\?\") {
            return PathBuf::from(rest.to_string());
        }
    }
    p
}

pub fn file_size(p: &Path) -> u64 {
    std::fs::metadata(p).map(|m| m.len()).unwrap_or(0)
}

pub fn mtime(p: &Path) -> f64 {
    std::fs::metadata(p)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

pub fn file_name(p: &Path) -> String {
    p.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default()
}

/// Free bytes on the filesystem holding `p` (or its nearest existing parent).
pub fn free_bytes(p: &Path) -> u64 {
    let mut probe = p.to_path_buf();
    while !probe.exists() {
        match probe.parent() {
            Some(parent) if parent != probe => probe = parent.to_path_buf(),
            _ => break,
        }
    }
    fs4::available_space(&probe).unwrap_or(0)
}

pub fn now_secs() -> f64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0)
}

pub fn exe_name(name: &str) -> String {
    if cfg!(windows) {
        format!("{name}.exe")
    } else if cfg!(target_os = "android") {
        // Android only runs programs from an app's library folder, and only
        // unpacks files into it that are named like libraries.
        format!("lib{name}.so")
    } else {
        name.to_string()
    }
}

/// `which`: the first executable called `name` on PATH.
pub fn which(name: &str) -> Option<PathBuf> {
    let path = env::var_os("PATH")?;
    let names: Vec<String> = if cfg!(windows) {
        let exts = env::var("PATHEXT").unwrap_or_else(|_| ".EXE;.CMD;.BAT".into());
        let mut v = vec![name.to_string()];
        v.extend(exts.split(';').filter(|e| !e.is_empty()).map(|e| format!("{name}{}", e.to_lowercase())));
        v
    } else {
        vec![name.to_string()]
    };
    for dir in env::split_paths(&path) {
        for n in &names {
            let c = dir.join(n);
            if is_executable(&c) {
                return Some(c);
            }
        }
    }
    None
}

pub fn is_executable(p: &Path) -> bool {
    let Ok(meta) = std::fs::metadata(p) else { return false };
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        meta.is_file() && meta.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    {
        meta.is_file()
    }
}
