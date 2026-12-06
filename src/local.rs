//! Find a model in a folder of weights, without downloading anything.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use regex::Regex;

use crate::paths;

pub const MIN_GROUP_BYTES: u64 = 50 * 1024 * 1024;

pub fn default_weights() -> PathBuf {
    paths::downloads_dir()
}

pub fn shard_re() -> Regex {
    Regex::new(r"(?i)-(\d{5})-of-(\d{5})\.gguf$").unwrap()
}

#[derive(Debug)]
pub struct WeightsError(pub String);

impl std::fmt::Display for WeightsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

/// Every `*.gguf` under `root`, recursively (symlinked dirs are not followed).
pub fn rglob_gguf(root: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&dir) else { continue };
        for e in rd.flatten() {
            let p = e.path();
            let Ok(ft) = e.file_type() else { continue };
            if ft.is_dir() {
                stack.push(p);
            } else if p.to_string_lossy().to_lowercase().ends_with(".gguf") && p.is_file() {
                out.push(p);
            }
        }
    }
    out.sort();
    out
}

/// Return the first shard of the one model in `path`.
///
/// A directory with a main file and an mmproj/MTP sibling resolves to the main
/// file; a directory with more than one real model is ambiguous.
pub fn resolve_model_path(path: &str) -> Result<String, WeightsError> {
    let p = paths::expand_user(path);
    if p.is_file() {
        if paths::file_name(&p).to_lowercase().contains("mmproj") {
            return Err(WeightsError(format!("{} is a vision projector, not a model", p.display())));
        }
        return Ok(p.to_string_lossy().into_owned());
    }
    if !p.is_dir() {
        return Err(WeightsError(format!("not a file or directory: {} (pass a .gguf or a folder of weights)", p.display())));
    }
    let files: Vec<PathBuf> = rglob_gguf(&p).into_iter().filter(|f| !paths::file_name(f).to_lowercase().contains("mmproj")).collect();
    if files.is_empty() {
        return Err(WeightsError(format!("no .gguf under {} (put one there, or pass the file)", p.display())));
    }
    let re = shard_re();
    let mut groups: BTreeMap<String, Vec<PathBuf>> = BTreeMap::new();
    for f in files {
        let name = paths::file_name(&f);
        let key = match re.find(&name) {
            Some(m) => name[..m.start()].to_string(),
            None => name.clone(),
        };
        groups.entry(key).or_default().push(f);
    }
    let size = |items: &Vec<PathBuf>| items.iter().map(|f| paths::file_size(f)).sum::<u64>();
    let mut ranked: Vec<(String, Vec<PathBuf>)> = groups.into_iter().collect();
    ranked.sort_by_key(|kv| std::cmp::Reverse(size(&kv.1)));
    let real: Vec<&(String, Vec<PathBuf>)> = ranked.iter().filter(|kv| size(&kv.1) >= MIN_GROUP_BYTES).collect();
    if real.len() > 1 {
        let top: Vec<String> = real.iter().take(4).map(|(k, items)| format!("{} ({:.1} GB)", k, size(items) as f64 / 1e9)).collect();
        return Err(WeightsError(format!(
            "more than one model under {}: {}; pass the .gguf (first shard) explicitly",
            p.display(),
            top.join(", ")
        )));
    }
    let chosen = if let Some(r) = real.first() { &r.1 } else { &ranked[0].1 };
    let first_re = Regex::new(r"(?i)-00001-of-").unwrap();
    let first = chosen.iter().find(|f| first_re.is_match(&paths::file_name(f))).unwrap_or(&chosen[0]);
    Ok(first.to_string_lossy().into_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sized(p: &Path, n: u64) {
        let f = std::fs::File::create(p).unwrap();
        f.set_len(n).unwrap();
    }

    #[test]
    fn picks_main_over_mmproj_and_first_shard() {
        let d = tempfile::tempdir().unwrap();
        sized(&d.path().join("model-00002-of-00002.gguf"), MIN_GROUP_BYTES);
        sized(&d.path().join("model-00001-of-00002.gguf"), MIN_GROUP_BYTES);
        sized(&d.path().join("mmproj-F16.gguf"), MIN_GROUP_BYTES);
        let got = resolve_model_path(d.path().to_str().unwrap()).unwrap();
        assert!(got.ends_with("model-00001-of-00002.gguf"), "{got}");
    }

    #[test]
    fn ambiguous_folder_is_an_error() {
        let d = tempfile::tempdir().unwrap();
        sized(&d.path().join("a.gguf"), MIN_GROUP_BYTES);
        sized(&d.path().join("b.gguf"), MIN_GROUP_BYTES);
        let e = resolve_model_path(d.path().to_str().unwrap()).unwrap_err();
        assert!(e.0.contains("more than one model"));
    }

    #[test]
    fn mmproj_file_is_refused() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("mmproj.gguf");
        sized(&p, 10);
        assert!(resolve_model_path(p.to_str().unwrap()).is_err());
    }
}
