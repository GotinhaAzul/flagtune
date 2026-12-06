//! `flagtune clean`: delete flagtune's own downloaded runtimes (llama.cpp
//! builds and Pi builds) from the state folder, and nothing else.
//!
//! What can go: `<state>/llama.cpp/*` (builds, unfinished `.partial` unpacks,
//! the `downloads` archive cache) and `<state>/pi/*` except `pi/agent`
//! (Pi's config). Models, settings, logs and anything outside the state
//! folder are never touched; a target that resolves elsewhere (a symlink, a
//! models folder placed inside) is refused.

use std::path::{Path, PathBuf};

use serde_json::{Map, Value};

use crate::library::dir_size;
use crate::paths;

/// One folder or file that `clean` would delete.
#[derive(Debug, Clone, PartialEq)]
pub struct Target {
    pub path: PathBuf,
    pub bytes: u64,
    /// "llama.cpp build", "Pi build", "unfinished unpack", "download cache".
    pub what: &'static str,
}

/// Pi keeps its config here; `clean --pi` leaves it alone.
const PI_KEEP: &[&str] = &["agent"];

fn kind(name: &str, build: &'static str) -> &'static str {
    if name == "downloads" {
        "download cache"
    } else if name.ends_with(".partial") {
        "unfinished unpack"
    } else {
        build
    }
}

/// What `clean` would delete under `state`. `models_dir` is protected even
/// if someone pointed it inside a runtime folder.
pub fn plan(state: &Path, llama: bool, pi: bool, models_dir: &Path) -> Result<Vec<Target>, String> {
    let root = canon(state).ok_or_else(|| format!("{}: no such folder", state.display()))?;
    let models = canon(models_dir);
    let mut out = Vec::new();
    let mut scan = |sub: &str, build: &'static str, keep: &[&str]| -> Result<(), String> {
        let dir = root.join(sub);
        if is_link(&dir) {
            return Err(format!("refusing {}: it is a symlink", dir.display()));
        }
        let Ok(rd) = std::fs::read_dir(&dir) else { return Ok(()) };
        let mut entries: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
        entries.sort();
        for p in entries {
            let name = paths::file_name(&p);
            if keep.contains(&name.as_str()) {
                continue;
            }
            check(&root, &dir, &p, models.as_deref())?;
            let bytes = if p.is_dir() { dir_size(&p) } else { paths::file_size(&p) };
            out.push(Target { what: kind(&name, build), path: p, bytes });
        }
        Ok(())
    };
    if llama {
        scan("llama.cpp", "llama.cpp build", &[])?;
    }
    if pi {
        scan("pi", "Pi build", PI_KEEP)?;
    }
    Ok(out)
}

fn canon(p: &Path) -> Option<PathBuf> {
    std::fs::symlink_metadata(p).is_ok().then(|| paths::resolve(p))
}

fn is_link(p: &Path) -> bool {
    std::fs::symlink_metadata(p).map(|m| m.file_type().is_symlink()).unwrap_or(false)
}

/// A target must be a real (non-symlink) direct child of `<state>/<sub>`
/// and must not hold the models folder.
fn check(root: &Path, parent: &Path, p: &Path, models: Option<&Path>) -> Result<(), String> {
    let refuse = |why: &str| Err(format!("refusing to delete {}: {why}", p.display()));
    if is_link(p) {
        return refuse("it is a symlink");
    }
    let Some(real) = canon(p) else { return refuse("cannot resolve it") };
    if real.parent() != Some(parent) || !real.starts_with(root) {
        return refuse("it is outside the flagtune state folder");
    }
    if let Some(m) = models {
        if m.starts_with(&real) {
            return refuse("the models folder is inside it");
        }
    }
    Ok(())
}

/// Delete the planned targets, re-checking each one. Returns the bytes freed.
pub fn run(state: &Path, models_dir: &Path, targets: &[Target]) -> Result<u64, String> {
    let root = canon(state).ok_or_else(|| format!("{}: no such folder", state.display()))?;
    let models = canon(models_dir);
    let mut freed = 0;
    for t in targets {
        let parent = t.path.parent().map(Path::to_path_buf).unwrap_or_default();
        if parent != root.join("llama.cpp") && parent != root.join("pi") {
            return Err(format!("refusing to delete {}: it is outside the flagtune state folder", t.path.display()));
        }
        check(&root, &parent, &t.path, models.as_deref())?;
        let r = if t.path.is_dir() { std::fs::remove_dir_all(&t.path) } else { std::fs::remove_file(&t.path) };
        r.map_err(|e| format!("{}: {e}", t.path.display()))?;
        freed += t.bytes;
    }
    Ok(freed)
}

/// Settings keys (`llama_bin`, `pi_bin`) that point into a deleted target
/// and so must be cleared, or the app would keep looking there.
pub fn stale_settings(settings: &Map<String, Value>, targets: &[Target]) -> Vec<String> {
    ["llama_bin", "pi_bin"]
        .into_iter()
        .filter(|k| {
            let Some(v) = settings.get(*k).and_then(|v| v.as_str()).filter(|s| !s.trim().is_empty()) else { return false };
            let p = paths::absolute(&paths::expand_user(v));
            let p = canon(&p).unwrap_or(p);
            targets.iter().any(|t| p.starts_with(&t.path))
        })
        .map(String::from)
        .collect()
}

/// Installed runtimes, for `doctor`: (llama.cpp bytes, Pi bytes).
pub fn runtime_bytes(state: &Path) -> (u64, u64) {
    let size = |sub: &str, keep: &[&str]| -> u64 {
        std::fs::read_dir(state.join(sub))
            .map(|rd| rd.flatten().filter(|e| !keep.contains(&paths::file_name(&e.path()).as_str())).map(|e| dir_size(&e.path())).sum())
            .unwrap_or(0)
    };
    (size("llama.cpp", &[]), size("pi", PI_KEEP))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn touch(p: &Path, n: usize) {
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, vec![0u8; n]).unwrap();
    }

    fn state() -> (tempfile::TempDir, PathBuf) {
        let d = tempfile::tempdir().unwrap();
        let s = d.path().join("flagtune state");
        touch(&s.join("llama.cpp/b13023-cuda-12.8/llama-server"), 1000);
        touch(&s.join("llama.cpp/b13023-cuda-12.8/libggml.so"), 500);
        touch(&s.join("llama.cpp/b14000-cpu.partial/x"), 10);
        touch(&s.join("llama.cpp/downloads/llama-b13023-bin.zip"), 300);
        touch(&s.join("pi/0.70.0/pi"), 200);
        touch(&s.join("pi/agent/settings.json"), 5);
        touch(&s.join("models/qwen/Qwen-Q4_K_M.gguf"), 4000);
        touch(&s.join("settings.json"), 2);
        (d, s)
    }

    #[test]
    fn cleans_only_runtimes() {
        let (_d, s) = state();
        let models = s.join("models");
        let t = plan(&s, true, true, &models).unwrap();
        let names: Vec<(String, &str)> = t.iter().map(|t| (paths::file_name(&t.path), t.what)).collect();
        assert_eq!(
            names,
            [
                ("b13023-cuda-12.8".to_string(), "llama.cpp build"),
                ("b14000-cpu.partial".to_string(), "unfinished unpack"),
                ("downloads".to_string(), "download cache"),
                ("0.70.0".to_string(), "Pi build"),
            ]
        );
        assert_eq!(t[0].bytes, 1500);
        assert_eq!(runtime_bytes(&s), (1810, 200));
        assert_eq!(run(&s, &models, &t).unwrap(), 2010);
        assert!(s.join("models/qwen/Qwen-Q4_K_M.gguf").is_file());
        assert!(s.join("pi/agent/settings.json").is_file());
        assert!(s.join("settings.json").is_file());
        assert!(s.join("llama.cpp").is_dir() && std::fs::read_dir(s.join("llama.cpp")).unwrap().next().is_none());
        assert!(plan(&s, true, true, &models).unwrap().is_empty());
    }

    #[test]
    fn one_kind_at_a_time() {
        let (_d, s) = state();
        let t = plan(&s, false, true, &s.join("models")).unwrap();
        assert_eq!(t.len(), 1);
        assert!(t[0].path.ends_with("pi/0.70.0"));
        let t = plan(&s, true, false, &s.join("models")).unwrap();
        assert!(t.iter().all(|t| t.path.parent().unwrap().ends_with("llama.cpp")));
    }

    #[test]
    fn refuses_anything_outside_the_state_folder() {
        let (d, s) = state();
        // A models folder someone placed inside the llama.cpp folder.
        let inside = s.join("llama.cpp/b13023-cuda-12.8/models");
        std::fs::create_dir_all(&inside).unwrap();
        assert!(plan(&s, true, false, &inside).unwrap_err().contains("models folder"));
        // A target handed to run() that is not a runtime folder.
        let bad = Target { path: s.join("models"), bytes: 0, what: "llama.cpp build" };
        assert!(run(&s, &s.join("models"), &[bad]).unwrap_err().contains("outside"));
        assert!(s.join("models/qwen/Qwen-Q4_K_M.gguf").is_file());
        #[cfg(unix)]
        {
            // A symlinked build pointing at user files is not followed.
            let user = d.path().join("my files");
            touch(&user.join("keep.txt"), 3);
            std::os::unix::fs::symlink(&user, s.join("llama.cpp/evil")).unwrap();
            assert!(plan(&s, true, false, &s.join("models")).unwrap_err().contains("symlink"));
            std::fs::remove_file(s.join("llama.cpp/evil")).unwrap();
            std::fs::remove_dir_all(s.join("pi")).unwrap();
            std::os::unix::fs::symlink(&user, s.join("pi")).unwrap();
            assert!(plan(&s, false, true, &s.join("models")).unwrap_err().contains("symlink"));
            assert!(user.join("keep.txt").is_file());
        }
    }

    #[test]
    fn settings_pointing_into_a_removed_build_are_cleared() {
        let (_d, s) = state();
        let t = plan(&s, true, true, &s.join("models")).unwrap();
        let mut m = Map::new();
        m.insert("llama_bin".into(), Value::String(s.join("llama.cpp/b13023-cuda-12.8").to_string_lossy().into()));
        m.insert("pi_bin".into(), Value::String("/usr/bin/pi".into()));
        assert_eq!(stale_settings(&m, &t), ["llama_bin"]);
    }
}
