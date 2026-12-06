//! Download exactly one GGUF from a curated choice, then tune it.
//!
//! The Hugging Face tree API gives the file list and sizes, `resolve/main`
//! gives the bytes, and an append/resume keeps a 30 GB shard from restarting
//! after a dropped connection.

use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use regex::Regex;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::catalog::{self, Fit, Model};
use crate::presets;

const CHUNK: usize = 1 << 20;
const USER_AGENT: &str = concat!("flagtune/", env!("CARGO_PKG_VERSION"));

#[derive(Debug, Clone)]
pub enum InstallError {
    Failed(String),
    /// A caller's cancel flag was set; the partial file is kept.
    Cancelled(String),
}

impl std::fmt::Display for InstallError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            InstallError::Failed(m) | InstallError::Cancelled(m) => f.write_str(m),
        }
    }
}

pub fn fail<T>(msg: impl Into<String>) -> Result<T, InstallError> {
    Err(InstallError::Failed(msg.into()))
}

pub fn hf_endpoint() -> String {
    std::env::var("HF_ENDPOINT")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .unwrap_or_else(|| "https://huggingface.co".into())
        .trim_end_matches('/')
        .to_string()
}

pub fn agent(read_timeout: Duration) -> ureq::Agent {
    ureq::AgentBuilder::new()
        .user_agent(USER_AGENT)
        .timeout_connect(Duration::from_secs(30))
        .timeout_read(read_timeout)
        .try_proxy_from_env(true)
        .build()
}

/// "HTTP Error 404: Not Found" / "<urlopen error ...>": the wording the hints match.
pub fn http_error(e: ureq::Error) -> String {
    match e {
        ureq::Error::Status(code, resp) => format!("HTTP Error {code}: {}", resp.status_text()),
        ureq::Error::Transport(t) => format!("<urlopen error {t}>"),
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct RemoteFile {
    pub path: String,
    pub size: u64,
    pub sha256: String,
}

pub fn fetch_tree(repo: &str) -> Result<Vec<Value>, InstallError> {
    let url = format!("{}/api/models/{}/tree/main?recursive=true", hf_endpoint(), repo);
    let resp = agent(Duration::from_secs(45))
        .get(&url)
        .call()
        .map_err(|e| InstallError::Failed(format!("cannot list {repo}: {}", http_error(e))))?;
    let data: Value = resp.into_json().map_err(|e| InstallError::Failed(format!("cannot list {repo}: {e}")))?;
    match data {
        Value::Array(a) => Ok(a),
        _ => fail(format!("unexpected tree response for {repo}")),
    }
}

fn sha_of(entry: &Value) -> String {
    let oid = entry.get("lfs").and_then(|l| l.get("oid")).and_then(|o| o.as_str()).unwrap_or("");
    if oid.len() == 64 && oid.chars().all(|c| c.is_ascii_digit() || ('a'..='f').contains(&c)) {
        oid.to_string()
    } else {
        String::new()
    }
}

fn shard_re() -> Regex {
    Regex::new(r"(?i)-(\d{5})-of-(\d{5})\.gguf$").unwrap()
}

fn path_of(e: &Value) -> String {
    e.get("path").and_then(|p| p.as_str()).unwrap_or("").to_string()
}

fn name_of(p: &str) -> String {
    p.rsplit('/').next().unwrap_or(p).to_string()
}

pub fn pick_files(tree: &[Value], quant: Option<&str>, files: Option<&[String]>, vision: bool) -> Result<Vec<RemoteFile>, InstallError> {
    let entries: Vec<&Value> =
        tree.iter().filter(|e| e.get("type").and_then(|t| t.as_str()).unwrap_or("file") == "file" || e.get("size").is_some()).collect();
    let mut chosen: Vec<&Value> = Vec::new();
    match files.filter(|f| !f.is_empty()) {
        Some(wanted) => {
            let missing: Vec<&String> = wanted.iter().filter(|p| !entries.iter().any(|e| path_of(e) == **p)).collect();
            if !missing.is_empty() {
                return fail(format!("not in repo: {}", missing.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(", ")));
            }
            for p in wanted {
                chosen.push(entries.iter().find(|e| path_of(e) == *p).unwrap());
            }
        }
        None => {
            let Some(quant) = quant.filter(|q| !q.is_empty()) else {
                return fail("a quant is required to choose files");
            };
            let q = quant.to_lowercase();
            chosen = entries
                .iter()
                .copied()
                .filter(|e| {
                    let p = path_of(e).to_lowercase();
                    p.ends_with(".gguf") && name_of(&p).contains(&q) && !p.contains("mmproj")
                })
                .collect();
            if !q.contains("mtp") {
                chosen.retain(|e| !path_of(e).to_lowercase().contains("mtp"));
            }
            if chosen.is_empty() {
                let mut names: Vec<String> = entries
                    .iter()
                    .map(|e| path_of(e))
                    .filter(|p| p.to_lowercase().ends_with(".gguf") && !p.to_lowercase().contains("mmproj"))
                    .map(|p| name_of(&p))
                    .collect();
                names.sort();
                names.dedup();
                names.truncate(12);
                return fail(format!(
                    "no .gguf matches {quant:?}; repo has: {}",
                    if names.is_empty() { "no GGUF".to_string() } else { names.join(", ") }
                ));
            }
        }
    }
    if vision {
        let have: Vec<String> = chosen.iter().map(|e| path_of(e)).collect();
        for e in &entries {
            let p = path_of(e);
            if p.to_lowercase().ends_with(".gguf") && p.to_lowercase().contains("mmproj") && !have.contains(&p) {
                chosen.push(e);
            }
        }
    }
    chosen.sort_by_key(|e| path_of(e));
    let re = shard_re();
    let mut groups: BTreeMap<(String, String), usize> = BTreeMap::new();
    for e in &chosen {
        let p = path_of(e);
        if let Some(c) = re.captures(&p) {
            let start = c.get(0).unwrap().start();
            *groups.entry((c[2].to_string(), p[..start].to_string())).or_default() += 1;
        }
    }
    for ((total, prefix), n) in groups {
        if n != total.parse::<usize>().unwrap_or(0) {
            return fail(format!("incomplete shard set {prefix}: {n} of {total}"));
        }
    }
    Ok(chosen
        .iter()
        .map(|e| RemoteFile { path: path_of(e), size: e.get("size").and_then(|s| s.as_u64()).unwrap_or(0), sha256: sha_of(e) })
        .collect())
}

pub fn sha256_file(path: &Path) -> std::io::Result<String> {
    let mut f = File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; CHUNK * 8];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

pub type Progress<'a> = dyn FnMut(&RemoteFile, u64, u64) + 'a;

fn io_err(path: &str, e: std::io::Error) -> InstallError {
    InstallError::Failed(format!("{path}: {e}"))
}

/// Download one file with resume. Setting `cancel` stops between chunks and
/// keeps the partial bytes so the next call resumes with a Range request.
pub fn download_file(
    repo: &str,
    remote: &RemoteFile,
    dest: &Path,
    progress: &mut Progress,
    cancel: Option<&AtomicBool>,
) -> Result<PathBuf, InstallError> {
    let url = format!("{}/{}/resolve/main/{}", hf_endpoint(), repo, quote_path(&remote.path));
    download_url(&url, remote, dest, progress, cancel)
}

/// Download `url` into `dest` with resume, size and SHA-256 checks.
pub fn download_url(
    url: &str,
    remote: &RemoteFile,
    dest: &Path,
    progress: &mut Progress,
    cancel: Option<&AtomicBool>,
) -> Result<PathBuf, InstallError> {
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent).map_err(|e| io_err(&remote.path, e))?;
    }
    let mut have = crate::paths::file_size(dest);
    if remote.size > 0 && have == remote.size {
        if !remote.sha256.is_empty() && sha256_file(dest).map_err(|e| io_err(&remote.path, e))? != remote.sha256 {
            std::fs::remove_file(dest).map_err(|e| io_err(&remote.path, e))?;
            have = 0;
        } else {
            progress(remote, have, remote.size);
            return Ok(dest.to_path_buf());
        }
    }
    if remote.size > 0 && have > remote.size {
        std::fs::remove_file(dest).map_err(|e| io_err(&remote.path, e))?;
        have = 0;
    }
    let mut req = agent(Duration::from_secs(90)).get(url);
    if have > 0 {
        req = req.set("Range", &format!("bytes={have}-"));
    }
    let resp = req.call().map_err(|e| InstallError::Failed(format!("download failed for {}: {}", remote.path, http_error(e))))?;
    let append = have > 0 && resp.status() == 206;
    if !append {
        have = 0;
    }
    let content_len: u64 = resp.header("Content-Length").and_then(|v| v.parse().ok()).unwrap_or(0);
    let total = if remote.size > 0 { remote.size } else { have + content_len };
    let mut f =
        if append { OpenOptions::new().append(true).open(dest) } else { File::create(dest) }.map_err(|e| io_err(&remote.path, e))?;
    let mut reader = resp.into_reader();
    let mut buf = vec![0u8; CHUNK];
    let mut last = Instant::now() - Duration::from_secs(5);
    loop {
        if cancel.map(|c| c.load(Ordering::SeqCst)).unwrap_or(false) {
            let _ = f.flush();
            progress(remote, have, total);
            return Err(InstallError::Cancelled(format!("cancelled at {have} of {total} bytes")));
        }
        let n =
            reader.read(&mut buf).map_err(|e| InstallError::Failed(format!("download failed for {}: <urlopen error {e}>", remote.path)))?;
        if n == 0 {
            break;
        }
        f.write_all(&buf[..n]).map_err(|e| io_err(&remote.path, e))?;
        have += n as u64;
        if last.elapsed() >= Duration::from_secs(1) {
            progress(remote, have, total);
            last = Instant::now();
        }
    }
    f.flush().map_err(|e| io_err(&remote.path, e))?;
    drop(f);
    progress(remote, have, total);
    let got = crate::paths::file_size(dest);
    if remote.size > 0 && got != remote.size {
        return fail(format!("{}: expected {} bytes, got {}", remote.path, remote.size, got));
    }
    if !remote.sha256.is_empty() && sha256_file(dest).map_err(|e| io_err(&remote.path, e))? != remote.sha256 {
        return fail(format!("{}: sha256 mismatch", remote.path));
    }
    Ok(dest.to_path_buf())
}

/// Percent-encode a repo path, keeping `/`.
pub fn quote_path(p: &str) -> String {
    let mut out = String::new();
    for b in p.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' | b'/' => out.push(b as char),
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

pub fn human(n: f64) -> String {
    let mut n = n;
    for unit in ["B", "KB", "MB", "GB", "TB"] {
        if n.abs() < 1000.0 || unit == "TB" {
            return format!("{n:.1} {unit}");
        }
        n /= 1000.0;
    }
    format!("{n:.1} TB")
}

pub fn install_files(
    repo: &str,
    files: &[RemoteFile],
    dest_dir: &Path,
    progress: &mut Progress,
    cancel: Option<&AtomicBool>,
) -> Result<Vec<PathBuf>, InstallError> {
    let mut out = Vec::new();
    for f in files {
        out.push(download_file(repo, f, &dest_dir.join(&f.path), progress, cancel)?);
    }
    Ok(out)
}

/// Bytes still to download, counting partial files already on disk.
pub fn missing_bytes(files: &[RemoteFile], dest_dir: &Path) -> u64 {
    files
        .iter()
        .map(|f| {
            let p = dest_dir.join(&f.path);
            let mut have = if p.is_file() { crate::paths::file_size(&p) } else { 0 };
            if f.size > 0 && have > f.size {
                have = 0;
            }
            f.size.saturating_sub(have)
        })
        .sum()
}

pub fn status_label(status: &str) -> &'static str {
    match status {
        "full" => "full GPU",
        "partial" => "offload",
        "cpu" => "CPU",
        _ => "tight",
    }
}

/// What `install` will do: one model, one quant, a context and a repo.
#[derive(Debug, Clone)]
pub struct Plan {
    pub model: Model,
    pub fit: Fit,
    pub quant: String,
    pub context: i64,
    pub repo: String,
    pub kind: Option<String>,
    pub rung: Option<Value>,
}

impl Plan {
    pub fn status(&self) -> &'static str {
        status_label(&self.fit.status)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn plan_install(
    models: &[Model],
    vram_mib: i64,
    ram_mib: i64,
    unified: bool,
    model_id: Option<&str>,
    quant: Option<&str>,
    context: i64,
    repo: Option<&str>,
    preset: Option<&str>,
) -> Result<Plan, InstallError> {
    let preset_obj = match preset {
        Some(p) => Some(presets::get(p).map_err(InstallError::Failed)?),
        None => None,
    };
    let target_context = |m: &Model, fallback: i64| -> i64 {
        match &preset_obj {
            None => fallback,
            Some(p) => match p.context {
                Some(c) => c.min(m.native_ctx),
                None => {
                    if m.practical_ctx > 0 {
                        m.practical_ctx
                    } else {
                        m.native_ctx
                    }
                }
            },
        }
    };
    let quant_arg = quant;
    let context_arg = context;
    let model: Model;
    let quant: String;
    let context: i64;
    let kind: Option<String>;
    let rung: Option<Value>;
    if let Some(id) = model_id.filter(|s| !s.is_empty()) {
        let Some(m) = models.iter().find(|m| m.id == id) else {
            return fail(format!("unknown catalog model {id}"));
        };
        let ctx = if context_arg > 0 { context_arg } else { target_context(m, 32768) };
        let q = match quant_arg.filter(|s| !s.is_empty()) {
            Some(q) if !m.has_quant(q) => {
                let mut qs: Vec<&str> = m.quants.iter().map(|(k, _)| k.as_str()).collect();
                qs.sort();
                return fail(format!("{} has quants: {}", m.id, qs.join(", ")));
            }
            Some(q) => q.to_string(),
            None => {
                let f = catalog::pick_quant(m, vram_mib, ram_mib, ctx, unified, "full")
                    .or_else(|| catalog::best_quant(m, vram_mib, ram_mib, ctx, unified));
                match f {
                    Some(f) => f.quant,
                    None => return fail(format!("{} does not fit this machine", m.id)),
                }
            }
        };
        model = m.clone();
        quant = q;
        context = ctx;
        kind = None;
        rung = None;
    } else {
        let picked = catalog::pick_tier(models, vram_mib, ram_mib, unified, None).map_err(InstallError::Failed)?;
        let Some((f, k, r)) = picked else {
            return fail("nothing in the catalog fits this machine");
        };
        context = if context_arg > 0 { context_arg } else { target_context(&f.model, f.context) };
        model = f.model;
        quant = f.quant;
        kind = Some(k);
        rung = Some(r);
    }
    let fit = catalog::fit_model(&model, &quant, vram_mib, ram_mib, context, unified, None);
    let repo = repo.filter(|r| !r.is_empty()).map(String::from).unwrap_or_else(|| model.repo.clone());
    if repo.is_empty() {
        return fail(format!("{} has no Hugging Face repo", model.id));
    }
    Ok(Plan { model, fit, quant, context, repo, kind, rung })
}

pub fn write_manifest(dest: &Path, plan: &Plan, files: &[RemoteFile]) -> std::io::Result<PathBuf> {
    std::fs::create_dir_all(dest)?;
    let path = dest.join("model.json");
    let data = json!({
        "model": plan.model.id,
        "name": plan.model.name,
        "repo": plan.repo,
        "quant": plan.quant,
        "context": plan.context,
        "files": files.iter().map(|f| json!({"path": f.path, "size": f.size, "sha256": f.sha256})).collect::<Vec<_>>(),
    });
    std::fs::write(&path, serde_json::to_string_pretty(&data).unwrap() + "\n")?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tree() -> Vec<Value> {
        serde_json::from_str(
            r#"[
            {"type":"file","path":"Model-Q4_K_M.gguf","size":100,"lfs":{"oid":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}},
            {"type":"file","path":"Model-Q4_K_M-mtp.gguf","size":120},
            {"type":"file","path":"Q8_0/Model-Q8_0-00001-of-00002.gguf","size":50},
            {"type":"file","path":"Q8_0/Model-Q8_0-00002-of-00002.gguf","size":50},
            {"type":"file","path":"mmproj-F16.gguf","size":10},
            {"type":"file","path":"README.md","size":1}
        ]"#,
        )
        .unwrap()
    }

    #[test]
    fn picks_quant_skipping_mtp_and_mmproj() {
        let f = pick_files(&tree(), Some("Q4_K_M"), None, false).unwrap();
        assert_eq!(f.len(), 1);
        assert_eq!(f[0].path, "Model-Q4_K_M.gguf");
        assert_eq!(f[0].sha256.len(), 64);
        let f = pick_files(&tree(), Some("Q4_K_M"), None, true).unwrap();
        assert_eq!(f.len(), 2);
        let f = pick_files(&tree(), Some("q8_0"), None, false).unwrap();
        assert_eq!(f.len(), 2);
        assert!(pick_files(&tree(), Some("IQ2"), None, false).is_err());
    }

    #[test]
    fn incomplete_shards_are_refused() {
        let t: Vec<Value> = tree().into_iter().filter(|e| !path_of(e).contains("00002-of")).collect();
        let e = pick_files(&t, Some("Q8_0"), None, false).unwrap_err();
        assert!(e.to_string().contains("incomplete shard set"));
    }

    #[test]
    fn human_and_quote() {
        assert_eq!(human(1_500_000_000.0), "1.5 GB");
        assert_eq!(quote_path("a b/c+d.gguf"), "a%20b/c%2Bd.gguf");
    }

    #[test]
    fn plan_install_picks_a_rung() {
        let ms = catalog::load(None).unwrap();
        let p = plan_install(&ms, 16384, 32768, false, None, None, 0, None, Some("balanced")).unwrap();
        assert!(!p.repo.is_empty());
        assert!(p.model.has_quant(&p.quant));
        assert!(plan_install(&ms, 16384, 32768, false, Some("nope"), None, 0, None, None).is_err());
    }
}
