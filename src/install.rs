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

/// File stem without `.gguf` and without the `-0000N-of-0000M` shard suffix, lowercased.
fn stem_of(path: &str) -> String {
    let name = name_of(path).to_lowercase();
    if let Some(m) = shard_re().find(&name) {
        return name[..m.start()].to_string();
    }
    name.strip_suffix(".gguf").unwrap_or(&name).to_string()
}

/// Draft models, projectors and imatrix files that sit next to the weights.
fn is_sidecar(path: &str) -> bool {
    let low = path.to_lowercase();
    let name = name_of(&low);
    low.contains("mmproj")
        || name.starts_with("imatrix")
        || ["mtp-", "dspark", "dflash", "draft-", "eagle"].iter().any(|p| name.starts_with(p))
        || low.split('/').rev().skip(1).any(|dir| matches!(dir, "mtp" | "dspark" | "dflash" | "draft"))
}

/// True when `quant` is the stem's last token (`Model-UD-IQ3_S`, `Model.Q8_0`),
/// so `Q2_0` never matches `PQ2_0` and `Q6_K` never matches `Q6_K_XL`.
fn quant_matches(path: &str, quant: &str) -> bool {
    let q = quant.to_lowercase();
    let stem = stem_of(path);
    if stem == q {
        return true;
    }
    if let Some(head) = stem.strip_suffix(&q) {
        return head.ends_with(['-', '_', '.']);
    }
    // A quant only in the folder name: `Q8_0/Model-00001-of-00002.gguf`.
    let low = path.to_lowercase();
    let dirs: Vec<&str> = low.split('/').collect();
    dirs.len() > 1 && dirs[..dirs.len() - 1].contains(&q.as_str())
}

/// A repo path that stays inside the destination folder: no absolute path, no `..`.
pub fn safe_rel(path: &str) -> bool {
    !path.is_empty()
        && !path.starts_with('/')
        && !path.starts_with('\\')
        && !path.contains(':')
        && path.split(['/', '\\']).all(|c| !c.is_empty() && c != "." && c != "..")
}

/// The vision projector to take along: one file, F16 or BF16 before Q8_0, never F32 when another exists.
fn pick_mmproj<'a>(entries: &[&'a Value]) -> Option<&'a Value> {
    let mut cands: Vec<&Value> = entries
        .iter()
        .copied()
        .filter(|e| path_of(e).to_lowercase().ends_with(".gguf") && path_of(e).to_lowercase().contains("mmproj"))
        .collect();
    let rank = |e: &Value| {
        let n = name_of(&path_of(e)).to_lowercase();
        let r = if n.contains("f16") && !n.contains("bf16") {
            0
        } else if n.contains("bf16") {
            1
        } else if n.contains("q8") {
            2
        } else if n.contains("f32") {
            4
        } else {
            3
        };
        (r, e.get("size").and_then(|s| s.as_u64()).unwrap_or(0))
    };
    cands.sort_by_key(|e| rank(e));
    cands.first().copied()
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
            chosen = entries
                .iter()
                .copied()
                .filter(|e| {
                    let p = path_of(e);
                    p.to_lowercase().ends_with(".gguf") && !is_sidecar(&p) && quant_matches(&p, quant)
                })
                .collect();
            // One model only: several distinct files (not shards of one set) are ambiguous.
            let mut stems: Vec<String> = chosen
                .iter()
                .map(|e| path_of(e))
                .map(|p| format!("{}/{}", p.rsplit_once('/').map(|x| x.0).unwrap_or(""), stem_of(&p)))
                .collect();
            stems.sort();
            stems.dedup();
            if stems.len() > 1 {
                let names: Vec<String> = chosen.iter().map(|e| name_of(&path_of(e))).collect();
                return fail(format!("{quant:?} matches more than one model file ({}); pass --file to pick one", names.join(", ")));
            }
            if chosen.is_empty() {
                let mut names: Vec<String> = entries
                    .iter()
                    .map(|e| path_of(e))
                    .filter(|p| p.to_lowercase().ends_with(".gguf") && !is_sidecar(p))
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
    if vision && !chosen.iter().any(|e| path_of(e).to_lowercase().contains("mmproj")) {
        if let Some(mm) = pick_mmproj(&entries) {
            chosen.push(mm);
        }
    }
    if let Some(bad) = chosen.iter().map(|e| path_of(e)).find(|p| !safe_rel(p)) {
        return fail(format!("refusing a file path outside the model folder: {bad}"));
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
    sha256_file_cancel(path, None).map(|s| s.unwrap_or_default())
}

/// SHA-256 of a file; `Ok(None)` when `cancel` was set while hashing (a 30 GB
/// shard takes minutes, and cancel has to work then too).
pub fn sha256_file_cancel(path: &Path, cancel: Option<&AtomicBool>) -> std::io::Result<Option<String>> {
    let mut f = File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; CHUNK * 8];
    loop {
        if cancel.map(|c| c.load(Ordering::SeqCst)).unwrap_or(false) {
            return Ok(None);
        }
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(Some(h.finalize().iter().map(|b| format!("{b:02x}")).collect()))
}

pub type Progress<'a> = dyn FnMut(&RemoteFile, u64, u64) + 'a;

fn io_err(path: &str, e: std::io::Error) -> InstallError {
    InstallError::Failed(format!("{path}: {e}"))
}

fn cancelled(cancel: Option<&AtomicBool>) -> bool {
    cancel.map(|c| c.load(Ordering::SeqCst)).unwrap_or(false)
}

/// Hash `dest` against `want`; Cancelled when the flag is set meanwhile.
fn hash_matches(dest: &Path, want: &str, name: &str, cancel: Option<&AtomicBool>) -> Result<bool, InstallError> {
    match sha256_file_cancel(dest, cancel).map_err(|e| io_err(name, e))? {
        None => Err(InstallError::Cancelled("cancelled while verifying".into())),
        Some(got) => Ok(got == want),
    }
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

/// The first byte a 206 response starts at (`Content-Range: bytes 100-199/200`).
fn range_start(resp: &ureq::Response) -> Option<u64> {
    let v = resp.header("Content-Range")?;
    v.trim().strip_prefix("bytes")?.trim().split('-').next()?.trim().parse().ok()
}

/// Download `url` into `dest` with resume, size and SHA-256 checks.
///
/// A file that is already complete is verified and reused; a partial one is
/// resumed with a Range request. Anything that cannot be trusted (bigger than
/// the remote, a server that resumes at the wrong offset, a finished file whose
/// hash does not match) is deleted, so the next attempt starts clean.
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
    let remove = |why: &str| -> Result<(), InstallError> {
        std::fs::remove_file(dest).map_err(|e| io_err(&remote.path, e))?;
        eprintln!("flagtune: {}: {why}; starting it again", remote.path);
        Ok(())
    };
    let mut have = crate::paths::file_size(dest);
    if have > 0 && remote.size > 0 && have == remote.size {
        if remote.sha256.is_empty() || hash_matches(dest, &remote.sha256, &remote.path, cancel)? {
            progress(remote, have, remote.size);
            return Ok(dest.to_path_buf());
        }
        remove("the file on disk does not match the remote SHA-256")?;
        have = 0;
    }
    // Size unknown (a GitHub asset listed without one): a finished file is
    // recognised by its hash instead of asking the server for bytes past the end.
    if have > 0 && remote.size == 0 && !remote.sha256.is_empty() && hash_matches(dest, &remote.sha256, &remote.path, cancel)? {
        progress(remote, have, have);
        return Ok(dest.to_path_buf());
    }
    if remote.size > 0 && have > remote.size {
        remove("the partial file is bigger than the remote one")?;
        have = 0;
    }
    let get = |from: u64| {
        let mut req = agent(Duration::from_secs(90)).get(url);
        if from > 0 {
            req = req.set("Range", &format!("bytes={from}-"));
        }
        req.call().map_err(Box::new)
    };
    let resp = match get(have).map_err(|e| *e) {
        Ok(r) => r,
        // Nothing left to send: the partial file is as long as the server's,
        // yet it did not verify above. Start over.
        Err(ureq::Error::Status(416, _)) if have > 0 => {
            remove("the server has no bytes past the partial file")?;
            have = 0;
            get(0).map_err(|e| InstallError::Failed(format!("download failed for {}: {}", remote.path, http_error(*e))))?
        }
        Err(e) => return fail(format!("download failed for {}: {}", remote.path, http_error(e))),
    };
    let mut append = have > 0 && resp.status() == 206;
    let resp = if append && range_start(&resp) != Some(have) {
        // A 206 that does not start where the file ends would splice the wrong bytes in.
        drop(resp);
        remove("the server resumed at the wrong offset")?;
        have = 0;
        append = false;
        get(0).map_err(|e| InstallError::Failed(format!("download failed for {}: {}", remote.path, http_error(*e))))?
    } else {
        resp
    };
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
        if cancelled(cancel) {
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
    if remote.size > 0 && got < remote.size {
        // The connection ended early: keep the bytes, the next attempt resumes.
        return fail(format!("download failed for {}: connection closed at {got} of {} bytes", remote.path, remote.size));
    }
    if remote.size > 0 && got != remote.size {
        let _ = std::fs::remove_file(dest);
        return fail(format!("{}: expected {} bytes, got {} (the file was removed)", remote.path, remote.size, got));
    }
    if !remote.sha256.is_empty() && !hash_matches(dest, &remote.sha256, &remote.path, cancel)? {
        let _ = std::fs::remove_file(dest);
        return fail(format!("{}: sha256 mismatch (the file was removed; the next attempt downloads it again)", remote.path));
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

    fn files(names: &[&str]) -> Vec<Value> {
        names.iter().map(|n| json!({"type": "file", "path": n, "size": 10})).collect()
    }

    fn picked(tree: &[Value], q: &str) -> Result<Vec<String>, String> {
        pick_files(tree, Some(q), None, false).map(|f| f.into_iter().map(|f| f.path).collect()).map_err(|e| e.to_string())
    }

    #[test]
    fn quant_names_match_whole_tokens_only() {
        // File names as the upstream repos publish them (Hugging Face trees, 2026-12).
        let bonsai = files(&[
            "Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf",
            "Ternary-Bonsai-2.5-27B-PQ2_0.gguf",
            "Ternary-Bonsai-2.5-27B-PTQ1_0.gguf",
            "Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf",
            "Ternary-Bonsai-2.5-27B-Q2_0.gguf",
            "Ternary-Bonsai-2.5-27B-mmproj-BF16.gguf",
        ]);
        // `Q2_0` used to match `PQ2_0` as well and download two models.
        assert_eq!(picked(&bonsai, "Q2_0").unwrap(), ["Ternary-Bonsai-2.5-27B-Q2_0.gguf"]);
        assert_eq!(picked(&bonsai, "Q2_0-mtp").unwrap(), ["Ternary-Bonsai-2.5-27B-Q2_0-mtp.gguf"]);
        let inkling =
            files(&["Inkling-2-Mini-UD-Q8_K_XL.gguf", "dspark-Inkling-2-Mini-Q8_0.gguf", "dspark/dspark-Inkling-2-Mini-BF16.gguf"]);
        // A draft model is not the model.
        assert!(picked(&inkling, "Q8_0").unwrap_err().contains("no .gguf matches"));
        let qwen36 = files(&["Qwen3.6-35B-A3B-UD-IQ4_NL.gguf", "Qwen3.6-35B-A3B-UD-IQ4_NL_XL.gguf"]);
        assert_eq!(picked(&qwen36, "UD-IQ4_NL").unwrap(), ["Qwen3.6-35B-A3B-UD-IQ4_NL.gguf"]);
        assert_eq!(picked(&qwen36, "UD-IQ4_NL_XL").unwrap(), ["Qwen3.6-35B-A3B-UD-IQ4_NL_XL.gguf"]);
        let qwen38 = files(&[
            "Qwen3.8-27B-UD-Q6_K.gguf",
            "Qwen3.8-27B-UD-Q6_K_L.gguf",
            "Qwen3.8-27B-UD-Q6_K_XL.gguf",
            "MTP/mtp-Qwen3.8-27B-Q4_0.gguf",
            "Qwen3.8-27B-Q4_0.gguf",
        ]);
        assert_eq!(picked(&qwen38, "UD-Q6_K").unwrap(), ["Qwen3.8-27B-UD-Q6_K.gguf"]);
        assert_eq!(picked(&qwen38, "Q4_0").unwrap(), ["Qwen3.8-27B-Q4_0.gguf"]);
        // Several different files for one name are refused rather than all downloaded.
        let two = files(&["Model-Q4_K_M.gguf", "Model-UD-Q4_K_M.gguf"]);
        assert!(picked(&two, "Q4_K_M").unwrap_err().contains("more than one"));
        // A quant that only names the folder.
        let folder = files(&["Q8_0/Model-00001-of-00002.gguf", "Q8_0/Model-00002-of-00002.gguf"]);
        assert_eq!(picked(&folder, "Q8_0").unwrap().len(), 2);
    }

    #[test]
    fn vision_takes_one_projector() {
        let t = files(&["M-Q4_K_M.gguf", "mmproj-BF16.gguf", "mmproj-F16.gguf", "mmproj-F32.gguf"]);
        let f = pick_files(&t, Some("Q4_K_M"), None, true).unwrap();
        assert_eq!(f.iter().map(|f| f.path.as_str()).collect::<Vec<_>>(), ["M-Q4_K_M.gguf", "mmproj-F16.gguf"]);
    }

    #[test]
    fn repo_paths_cannot_escape_the_model_folder() {
        for bad in ["../x.gguf", "/etc/x.gguf", "a/../../x.gguf", "C:\\x.gguf", "a//b.gguf"] {
            assert!(!safe_rel(bad), "{bad}");
        }
        assert!(safe_rel("UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"));
        let t = vec![json!({"type": "file", "path": "../evil-Q4_K_M.gguf", "size": 1})];
        assert!(pick_files(&t, None, Some(&["../evil-Q4_K_M.gguf".to_string()]), false).unwrap_err().to_string().contains("outside"));
    }

    fn remote(path: &str, body: &[u8]) -> RemoteFile {
        RemoteFile { path: path.into(), size: body.len() as u64, sha256: crate::testserver::sha(body) }
    }

    fn body(n: usize) -> Vec<u8> {
        (0..n).map(|i| (i * 7 % 251) as u8).collect()
    }

    #[test]
    fn downloads_resume_where_they_stopped() {
        let fake = crate::testserver::Fake::start();
        let data = body(3 * CHUNK + 123);
        fake.file("/m.gguf", data.clone());
        let r = remote("m.gguf", &data);
        let dir = tempfile::tempdir().unwrap();
        // Spaces and non-ASCII in the destination (a Windows user folder like "José Silva").
        let dest = dir.path().join("mödels dir").join("José Silva").join("m.gguf");
        std::fs::create_dir_all(dest.parent().unwrap()).unwrap();
        std::fs::write(&dest, &data[..CHUNK + 5]).unwrap();
        let url = format!("{}/m.gguf", fake.base);
        download_url(&url, &r, &dest, &mut |_, _, _| {}, None).unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), data);
        assert_eq!(fake.ranges.lock().unwrap().as_slice(), [format!("{}-", CHUNK + 5)]);
        // A complete file is verified and reused: no request at all.
        let hits = fake.hits.load(Ordering::SeqCst);
        download_url(&url, &r, &dest, &mut |_, _, _| {}, None).unwrap();
        assert_eq!(fake.hits.load(Ordering::SeqCst), hits);
    }

    #[test]
    fn untrusted_partials_start_over() {
        let fake = crate::testserver::Fake::start();
        let data = body(2 * CHUNK + 9);
        fake.file("/m.gguf", data.clone());
        let r = remote("m.gguf", &data);
        let url = format!("{}/m.gguf", fake.base);
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("m.gguf");
        // Same size, wrong bytes: rehashed, deleted, downloaded again.
        std::fs::write(&dest, vec![0u8; data.len()]).unwrap();
        download_url(&url, &r, &dest, &mut |_, _, _| {}, None).unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), data);
        // A server that answers a Range request from byte 0 must not be appended.
        fake.behaviour.wrong_offset.store(true, Ordering::SeqCst);
        std::fs::write(&dest, &data[..100]).unwrap();
        download_url(&url, &r, &dest, &mut |_, _, _| {}, None).unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), data);
        fake.behaviour.wrong_offset.store(false, Ordering::SeqCst);
        // A server that ignores Range sends 200: the file is rewritten, not appended.
        fake.behaviour.ignore_range.store(true, Ordering::SeqCst);
        std::fs::write(&dest, &data[..100]).unwrap();
        download_url(&url, &r, &dest, &mut |_, _, _| {}, None).unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), data);
    }

    #[test]
    fn a_finished_file_with_unknown_size_is_not_redownloaded() {
        // GitHub-style asset: hash known, size not. The old code sent
        // `Range: bytes=N-` for a complete file, got 416, and failed forever.
        let fake = crate::testserver::Fake::start();
        let data = body(5000);
        fake.file("/pi.tar.gz", data.clone());
        let r = RemoteFile { path: "pi.tar.gz".into(), size: 0, sha256: crate::testserver::sha(&data) };
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("pi.tar.gz");
        std::fs::write(&dest, &data).unwrap();
        download_url(&format!("{}/pi.tar.gz", fake.base), &r, &dest, &mut |_, _, _| {}, None).unwrap();
        assert_eq!(fake.hits.load(Ordering::SeqCst), 0);
        // Same length but corrupt: 416 from the server, so start over.
        std::fs::write(&dest, vec![1u8; data.len()]).unwrap();
        download_url(&format!("{}/pi.tar.gz", fake.base), &r, &dest, &mut |_, _, _| {}, None).unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), data);
    }

    #[test]
    fn a_hash_mismatch_removes_the_file_and_cancel_stops_verifying() {
        let fake = crate::testserver::Fake::start();
        let data = body(4000);
        fake.file("/m.gguf", data.clone());
        let mut r = remote("m.gguf", &data);
        r.sha256 = "0".repeat(64);
        let dir = tempfile::tempdir().unwrap();
        let dest = dir.path().join("m.gguf");
        let e = download_url(&format!("{}/m.gguf", fake.base), &r, &dest, &mut |_, _, _| {}, None).unwrap_err();
        assert!(e.to_string().contains("sha256 mismatch"), "{e}");
        assert!(!dest.exists(), "a file that failed its hash is not kept");
        // Verifying an existing file stops on cancel instead of hashing to the end.
        std::fs::write(&dest, &data).unwrap();
        let stop = AtomicBool::new(true);
        let e = download_url(&format!("{}/m.gguf", fake.base), &r, &dest, &mut |_, _, _| {}, Some(&stop)).unwrap_err();
        assert!(matches!(e, InstallError::Cancelled(_)), "{e}");
        assert!(dest.exists(), "cancel keeps the bytes");
    }

    #[test]
    fn split_downloads_verify_every_shard() {
        let fake = crate::testserver::Fake::start();
        let a = body(3000);
        let b: Vec<u8> = body(2000).into_iter().rev().collect();
        fake.file("/org/m/resolve/main/Q8_0/M-Q8_0-00001-of-00002.gguf", a.clone());
        fake.file("/org/m/resolve/main/Q8_0/M-Q8_0-00002-of-00002.gguf", b.clone());
        let files = vec![remote("Q8_0/M-Q8_0-00001-of-00002.gguf", &a), remote("Q8_0/M-Q8_0-00002-of-00002.gguf", &b)];
        let dir = tempfile::tempdir().unwrap();
        // download_file builds the URL from HF_ENDPOINT; download_url is the same path without the env var.
        for f in &files {
            let url = format!("{}/org/m/resolve/main/{}", fake.base, quote_path(&f.path));
            download_url(&url, f, &dir.path().join(&f.path), &mut |_, _, _| {}, None).unwrap();
        }
        assert_eq!(missing_bytes(&files, dir.path()), 0);
        std::fs::write(dir.path().join(&files[1].path), &b[..10]).unwrap();
        assert_eq!(missing_bytes(&files, dir.path()), b.len() as u64 - 10);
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
