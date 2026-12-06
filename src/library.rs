//! The model library: what is installed, bringing your own, and taking it out.
//!
//! Every model flagtune knows about is a folder under the models root with a
//! `model.json` manifest and, once tuned, a `profile.json`. A relative file
//! path lives inside that folder; an absolute path is a *linked* model that
//! stays where the owner keeps it, so flagtune never moves or deletes it.
//!
//! Library entries are JSON objects: the same shape the web app and
//! `flagtune list --json` show.

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

use regex::Regex;
use serde_json::{json, Map, Value};

use crate::catalog;
use crate::install::RemoteFile;
use crate::local;
use crate::paths::{self, file_name, file_size, mtime};

pub const MIN_MODEL_BYTES: u64 = 50 * 1024 * 1024;
pub const DEFAULT_CONTEXT: i64 = 32768;
const COPY_CHUNK: usize = 8 << 20;

#[derive(Debug, Clone)]
pub enum LibraryError {
    Failed(String),
    Cancelled,
}

impl std::fmt::Display for LibraryError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LibraryError::Failed(m) => f.write_str(m),
            LibraryError::Cancelled => f.write_str("cancelled"),
        }
    }
}

fn fail<T>(msg: impl Into<String>) -> Result<T, LibraryError> {
    Err(LibraryError::Failed(msg.into()))
}

fn io(e: std::io::Error) -> LibraryError {
    LibraryError::Failed(e.to_string())
}

pub fn read_json(path: &Path) -> Option<Map<String, Value>> {
    let text = std::fs::read_to_string(path).ok()?;
    serde_json::from_str::<Value>(&text).ok()?.as_object().cloned()
}

fn write_json(path: &Path, v: &Value) -> std::io::Result<()> {
    std::fs::write(path, serde_json::to_string_pretty(v).unwrap_or_default() + "\n")
}

pub fn slugify(text: &str) -> String {
    let re = Regex::new(r"[^a-z0-9._-]+").unwrap();
    let s = re.replace_all(&text.to_lowercase(), "-").to_string();
    let s = s.trim_matches(|c| c == '-' || c == '.' || c == '_').to_string();
    let s = Regex::new(r"-{2,}").unwrap().replace_all(&s, "-").to_string();
    let s: String = s.chars().take(64).collect();
    if s.is_empty() {
        "model".into()
    } else {
        s
    }
}

pub fn unique_id(root: &Path, base: &str) -> String {
    let base = slugify(base);
    let mut ident = base.clone();
    let mut n = 2;
    while root.join(&ident).exists() {
        ident = format!("{base}-{n}");
        n += 1;
    }
    ident
}

/// File name without .gguf and without the -0000N-of-0000M shard suffix.
pub fn model_stem(name: &str) -> String {
    if let Some(m) = local::shard_re().find(name) {
        return name[..m.start()].to_string();
    }
    if name.to_lowercase().ends_with(".gguf") {
        return name[..name.len() - 5].to_string();
    }
    name.to_string()
}

fn is_sep(c: char) -> bool {
    matches!(c, '-' | '_' | '.')
}

/// Quant tokens in a stem, in order (`Q4_K_M`, `IQ3_XXS`, `BF16`, ...).
fn quant_tokens(stem: &str) -> Vec<String> {
    let full = Regex::new(r"(?i)^(?:I?Q[1-8](?:_[0-9A-Z]{1,3}){0,3}|BF16|F16|F32|FP8|MXFP4(?:_MOE)?)$").unwrap();
    let chars: Vec<char> = stem.chars().collect();
    let n = chars.len();
    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        let mut starts = Vec::new();
        if i == 0 {
            starts.push(0);
        }
        if is_sep(chars[i]) {
            starts.push(i + 1);
        }
        let mut hit = None;
        'outer: for cs in starts {
            for e in (cs + 1..=n).rev() {
                let piece: String = chars[cs..e].iter().collect();
                if full.is_match(&piece) && (e == n || is_sep(chars[e])) {
                    hit = Some((piece, e));
                    break 'outer;
                }
            }
        }
        match hit {
            Some((piece, e)) => {
                out.push(piece);
                i = e;
            }
            None => i += 1,
        }
    }
    out
}

pub fn guess_quant(name: &str) -> String {
    let base = file_name(Path::new(name));
    let base = if base.is_empty() { name.to_string() } else { base };
    quant_tokens(&model_stem(&base)).last().map(|q| q.to_uppercase()).unwrap_or_default()
}

pub fn pretty_name(stem: &str) -> String {
    let q = guess_quant(&format!("{stem}.gguf"));
    if !q.is_empty() {
        let re = Regex::new(&format!(r"(?i)[-_.]{}$", regex::escape(&q))).unwrap();
        let out = re.replace(stem, "").to_string();
        if !out.is_empty() {
            return out;
        }
    }
    stem.to_string()
}

/// Every shard of a split GGUF (or just the file); refuses an incomplete set.
pub fn shard_set(first: &Path) -> Result<Vec<PathBuf>, LibraryError> {
    let name = file_name(first);
    let Some(c) = local::shard_re().captures(&name) else { return Ok(vec![first.to_path_buf()]) };
    let total: usize = c[2].parse().unwrap_or(0);
    let prefix = &name[..c.get(0).unwrap().start()];
    let mut out = Vec::new();
    for i in 1..=total {
        let p = first.with_file_name(format!("{prefix}-{i:05}-of-{total:05}.gguf"));
        if !p.is_file() {
            return fail(format!("incomplete split model: {} is missing", file_name(&p)));
        }
        out.push(p);
    }
    Ok(out)
}

/// The one vision projector next to a model, if there is exactly one.
pub fn mmproj_for(first: &Path) -> Option<PathBuf> {
    let dir = first.parent()?;
    let mut found: Vec<PathBuf> = std::fs::read_dir(dir)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            let n = file_name(p).to_lowercase();
            n.ends_with(".gguf") && n.contains("mmproj")
        })
        .collect();
    found.sort();
    if found.len() == 1 {
        found.pop()
    } else {
        None
    }
}

// --------------------------------------------------------------------------
// what is installed

pub fn profile_model(profile: &Map<String, Value>) -> Option<String> {
    if let Some(p) = profile.get("model").and_then(|m| m.get("path")).and_then(|p| p.as_str()) {
        if !p.is_empty() {
            return Some(p.to_string());
        }
    }
    let cmd: Vec<String> = profile
        .get("result")
        .and_then(|r| r.get("command"))
        .and_then(|c| c.as_array())
        .map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect())
        .unwrap_or_default();
    let i = cmd.iter().position(|a| a == "-m")?;
    cmd.get(i + 1).cloned()
}

pub fn profile_context(profile: &Map<String, Value>) -> Option<i64> {
    let c = profile.get("result")?.get("context")?;
    c.as_i64().or_else(|| c.as_f64().map(|f| f as i64)).or_else(|| c.as_str().and_then(|s| s.parse().ok()))
}

fn preset_name(profile: Option<&Map<String, Value>>) -> Value {
    match profile.and_then(|p| p.get("preset")) {
        Some(Value::Object(o)) => o.get("name").cloned().unwrap_or(Value::Null),
        Some(v) => v.clone(),
        None => Value::Null,
    }
}

fn sorted_dirs(root: &Path) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> =
        std::fs::read_dir(root).map(|rd| rd.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect()).unwrap_or_default();
    v.sort();
    v
}

/// Every folder under models_dir with a model.json and/or profile.json.
pub fn installed_models(models_dir: &Path) -> Vec<Value> {
    let mut out = Vec::new();
    if !models_dir.is_dir() {
        return out;
    }
    for d in sorted_dirs(models_dir) {
        let manifest = read_json(&d.join("model.json"));
        let profile_path = d.join("profile.json");
        let profile = if profile_path.is_file() { read_json(&profile_path) } else { None };
        if manifest.is_none() && profile.is_none() {
            continue;
        }
        let m = manifest.clone().unwrap_or_default();
        let files = m.get("files").and_then(|f| f.as_array()).cloned().unwrap_or_default();
        let (mut have, mut total) = (0u64, 0u64);
        let mut complete = !files.is_empty();
        let mut mains: Vec<String> = Vec::new();
        let mut mmproj: Option<String> = None;
        let mut paths_v: Vec<String> = Vec::new();
        let mut external = false;
        for f in &files {
            let rel = f.get("path").and_then(|p| p.as_str()).unwrap_or("").to_string();
            let p = d.join(&rel);
            external = external || Path::new(&rel).is_absolute();
            let size = f.get("size").and_then(|s| s.as_u64()).unwrap_or(0);
            let got = if p.is_file() { file_size(&p) } else { 0 };
            total += if size > 0 { size } else { got };
            have += if size > 0 { got.min(size) } else { got };
            if !p.is_file() || (size > 0 && got != size) {
                complete = false;
            }
            let ps = p.to_string_lossy().into_owned();
            paths_v.push(ps.clone());
            if file_name(Path::new(&rel)).to_lowercase().contains("mmproj") {
                if mmproj.is_none() {
                    mmproj = Some(ps);
                }
            } else {
                mains.push(ps);
            }
        }
        let mut model_path: Option<String> = None;
        if !mains.is_empty() {
            mains.sort();
            model_path = Some(mains[0].clone());
        } else if let Some(prof) = &profile {
            model_path = profile_model(prof);
            complete = model_path.as_ref().map(|p| Path::new(p).is_file()).unwrap_or(false);
            if let Some(mp) = &model_path {
                paths_v = vec![mp.clone()];
                total = file_size(Path::new(mp));
                have = total;
                external = true;
            }
        }
        // A profile measured on another file (an older quant in this folder, a
        // copied profile.json) does not describe these weights: ignore it.
        let stale = match (&profile, &model_path) {
            (Some(prof), Some(mp)) if !mains.is_empty() => {
                profile_model(prof).map(|pm| file_name(Path::new(&pm)) != file_name(Path::new(mp))).unwrap_or(false)
            }
            _ => false,
        };
        let profile = if stale { None } else { profile };
        let result = profile.as_ref().and_then(|p| p.get("result")).cloned().unwrap_or(Value::Null);
        let res = |k: &str| result.get(k).cloned().unwrap_or(Value::Null);
        let custom = m.get("custom").and_then(|v| v.as_bool()).unwrap_or(false);
        let source = m.get("source").and_then(|v| v.as_str()).filter(|s| !s.is_empty()).map(String::from).unwrap_or_else(|| {
            if manifest.is_some() && !custom {
                "catalog".into()
            } else {
                "local".into()
            }
        });
        let dname = file_name(&d);
        let name =
            m.get("name").and_then(|v| v.as_str()).filter(|s| !s.is_empty()).map(String::from).unwrap_or_else(|| match &model_path {
                Some(mp) => pretty_name(&model_stem(&file_name(Path::new(mp)))),
                None => dname.clone(),
            });
        let quant = m
            .get("quant")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(String::from)
            .unwrap_or_else(|| model_path.as_ref().map(|mp| guess_quant(mp)).unwrap_or_default());
        let context =
            profile.as_ref().and_then(profile_context).map(Value::from).unwrap_or_else(|| m.get("context").cloned().unwrap_or(Value::Null));
        let gpu = profile.as_ref().and_then(|p| p.get("hardware")).and_then(|h| h.get("gpu")).cloned().unwrap_or(Value::Null);
        out.push(json!({
            "id": dname,
            "dir": d.to_string_lossy(),
            "catalog_id": m.get("model").and_then(|v| v.as_str()).filter(|s| !s.is_empty()).unwrap_or(&dname),
            "name": name,
            "quant": quant,
            "context": context,
            "native_ctx": m.get("native_ctx").cloned().unwrap_or(Value::Null),
            "model_path": model_path,
            "mmproj": mmproj,
            "paths": paths_v,
            "complete": complete,
            "bytes_done": have,
            "bytes_total": total,
            "custom": custom || manifest.is_none(),
            "source": source,
            "repo": m.get("repo").and_then(|v| v.as_str()).unwrap_or(""),
            "linked": external,
            "origin": m.get("origin").and_then(|v| v.as_str()).unwrap_or(""),
            "tuned": profile.is_some(),
            "stale_profile": stale,
            "profile_path": if profile.is_some() { Some(profile_path.to_string_lossy().into_owned()) } else { None },
            "preset": preset_name(profile.as_ref()),
            "gpu": gpu,
            "decode_tok_s": res("decode_tok_s"),
            "prefill_tok_s": res("prefill_tok_s"),
            "command": res("command"),
            "flags": res("flags"),
            "validated": res("validated"),
            "tune_elapsed_s": res("elapsed_s"),
            "stopped": res("stopped"),
            "mtime": mtime(&d.join("model.json")).max(mtime(&profile_path)),
        }));
    }
    out
}

/// Small typed accessors for entry objects.
pub trait EntryExt {
    fn s(&self, k: &str) -> String;
    fn opt(&self, k: &str) -> Option<String>;
    fn b(&self, k: &str) -> bool;
    fn i(&self, k: &str) -> i64;
    fn f(&self, k: &str) -> f64;
    fn list(&self, k: &str) -> Vec<String>;
}

impl EntryExt for Value {
    fn s(&self, k: &str) -> String {
        self.opt(k).unwrap_or_default()
    }
    fn opt(&self, k: &str) -> Option<String> {
        match self.get(k) {
            Some(Value::String(s)) => Some(s.clone()),
            Some(Value::Number(n)) => Some(n.to_string()),
            _ => None,
        }
    }
    fn b(&self, k: &str) -> bool {
        match self.get(k) {
            Some(Value::Bool(b)) => *b,
            Some(Value::Null) | None => false,
            Some(Value::String(s)) => !s.is_empty(),
            Some(Value::Number(n)) => n.as_f64().unwrap_or(0.0) != 0.0,
            Some(_) => true,
        }
    }
    fn i(&self, k: &str) -> i64 {
        match self.get(k) {
            Some(Value::Number(n)) => n.as_i64().or_else(|| n.as_f64().map(|f| f as i64)).unwrap_or(0),
            Some(Value::String(s)) => s.trim().parse().unwrap_or(0),
            _ => 0,
        }
    }
    fn f(&self, k: &str) -> f64 {
        match self.get(k) {
            Some(Value::Number(n)) => n.as_f64().unwrap_or(0.0),
            _ => 0.0,
        }
    }
    fn list(&self, k: &str) -> Vec<String> {
        self.get(k).and_then(|v| v.as_array()).map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect()).unwrap_or_default()
    }
}

/// The folder a catalog model/quant installs into: the folder that already
/// holds that quant, else `<id>` when it is free (or holds an unfinished
/// download with no manifest), else `<id>-<quant>`, so a second quant never
/// overwrites the first one's manifest or inherits its profile.
pub fn catalog_dest(models_dir: &Path, model_id: &str, quant: &str) -> PathBuf {
    let same = |m: &Map<String, Value>| {
        m.get("model").and_then(|v| v.as_str()) == Some(model_id)
            && m.get("quant").and_then(|v| v.as_str()).map(|q| q.eq_ignore_ascii_case(quant)).unwrap_or(false)
            && !m.get("custom").and_then(|v| v.as_bool()).unwrap_or(false)
    };
    for d in sorted_dirs(models_dir) {
        if read_json(&d.join("model.json")).map(|m| same(&m)).unwrap_or(false) {
            return d;
        }
    }
    let plain = models_dir.join(model_id);
    if !plain.join("model.json").exists() && !plain.join("profile.json").exists() {
        return plain;
    }
    models_dir.join(format!("{model_id}-{}", slugify(quant)))
}

/// An exclusive lock on a model folder, held while a download or a tune
/// writes into it, so `flagtune remove` (from any process) refuses to delete
/// it underneath. Released when dropped, or when the process dies.
pub struct DirLock {
    _file: File,
}

pub const LOCK_FILE: &str = ".flagtune.lock";

pub fn lock_dir(dir: &Path) -> Result<DirLock, String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let path = dir.join(LOCK_FILE);
    let file = File::options().create(true).truncate(false).write(true).open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    match file.try_lock() {
        Ok(()) => Ok(DirLock { _file: file }),
        Err(std::fs::TryLockError::WouldBlock) => Err(format!("{} is in use by a running download or tune", dir.display())),
        Err(std::fs::TryLockError::Error(e)) => Err(format!("{}: {e}", path.display())),
    }
}

pub fn find(models_dir: &Path, ident: &str) -> Option<Value> {
    installed_models(models_dir).into_iter().find(|m| m.s("id") == ident)
}

/// The installed entry that already points at this file, if any.
pub fn owner_of(models_dir: &Path, path: &Path) -> Option<Value> {
    let target = paths::resolve(path);
    installed_models(models_dir).into_iter().find(|m| m.list("paths").iter().any(|p| paths::resolve(Path::new(p)) == target))
}

// --------------------------------------------------------------------------
// fit for models that are not in the catalog, from the GGUF header

type FactsKey = (String, u64, u64);

fn facts_cache() -> &'static Mutex<HashMap<FactsKey, Option<Value>>> {
    static C: std::sync::OnceLock<Mutex<HashMap<FactsKey, Option<Value>>>> = std::sync::OnceLock::new();
    C.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Architecture, native context, MoE and KV slope read from the GGUF header.
pub fn gguf_facts(path: &str) -> Option<Value> {
    let p = Path::new(path);
    let meta = std::fs::metadata(p).ok()?;
    let key = (path.to_string(), meta.len(), (mtime(p) * 1000.0) as u64);
    if let Some(v) = facts_cache().lock().unwrap().get(&key) {
        return v.clone();
    }
    let facts = crate::gguf::read_model(p).ok().map(|info| {
        let kv_1k = info.kv_tok("q8_0") * 1000.0 / (1024.0 * 1024.0);
        json!({
            "arch": info.arch,
            "native_ctx": info.context_length,
            "moe": info.is_moe(),
            "layers": info.block_count,
            "size_bytes": info.size_bytes,
            "kv_mib_per_1k": (kv_1k * 1000.0).round() / 1000.0,
            "summary": info.summary(),
        })
    });
    facts_cache().lock().unwrap().insert(key, facts.clone());
    facts
}

fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

/// catalog fit + grade for any GGUF, so own models get the same badges.
pub fn custom_fit(path: &str, vram_mib: i64, ram_mib: i64, unified: bool, context: i64) -> Option<Value> {
    let facts = gguf_facts(path)?;
    let native = facts.get("native_ctx").and_then(|v| v.as_i64()).filter(|v| *v > 0).unwrap_or(DEFAULT_CONTEXT);
    let moe = facts.b("moe");
    let model = catalog::Model {
        id: "custom".into(),
        name: file_name(Path::new(path)),
        moe,
        native_ctx: native,
        practical_ctx: native,
        quants: vec![("gguf".into(), facts.f("size_bytes") / 1e9)],
        kv_mib_per_1k: facts.f("kv_mib_per_1k").max(0.001),
        kv_source: "gguf".into(),
        ..Default::default()
    };
    let ctx = if context > 0 { context } else { DEFAULT_CONTEXT.min(native) };
    let fit = catalog::fit_model(&model, "gguf", vram_mib, ram_mib, ctx, unified, None);
    Some(json!({
        "grade": catalog::fit_grade(&fit, vram_mib, ram_mib, unified),
        "status": fit.status,
        "reason": fit.reason,
        "context": fit.context,
        "max_ctx": fit.max_ctx,
        "native_ctx": native,
        "total_gib": round1(fit.total_mib / 1024.0),
        "host_gib": round1(fit.host_mib / 1024.0),
        "headroom_gib": round1(fit.headroom_mib / 1024.0),
        "moe": moe,
        "arch": facts.s("arch"),
    }))
}

// --------------------------------------------------------------------------
// bring your own: register a file in place, or copy it in

#[allow(clippy::too_many_arguments)]
fn manifest_for(ident: &str, name: &str, first: &Path, files: &[PathBuf], linked: bool, source: &str, origin: &str, repo: &str) -> Value {
    let facts = gguf_facts(&first.to_string_lossy()).unwrap_or(Value::Null);
    let native = facts.get("native_ctx").and_then(|v| v.as_i64());
    json!({
        "model": ident,
        "name": name,
        "custom": true,
        "source": source,
        "repo": repo,
        "origin": origin,
        "quant": guess_quant(&file_name(first)),
        "context": native.map(|n| DEFAULT_CONTEXT.min(n)).unwrap_or(DEFAULT_CONTEXT),
        "native_ctx": native,
        "arch": facts.get("arch").cloned().unwrap_or(Value::Null),
        "added": paths::now_secs() as i64,
        "files": files.iter().map(|p| json!({
            "path": if linked { p.to_string_lossy().into_owned() } else { file_name(p) },
            "size": file_size(p),
            "sha256": "",
        })).collect::<Vec<_>>(),
    })
}

/// First shard plus every file to take along (all shards, the mmproj).
pub fn resolve_source(path: &str) -> Result<(PathBuf, Vec<PathBuf>), LibraryError> {
    let first = local::resolve_model_path(path).map_err(|e| LibraryError::Failed(e.0))?;
    let first = paths::resolve(Path::new(&first));
    let mut files = shard_set(&first)?;
    if let Some(mm) = mmproj_for(&first) {
        files.push(paths::resolve(&mm));
    }
    Ok((first, files))
}

/// Link a GGUF where it is: write a manifest pointing at it, copy nothing.
pub fn register_local(models_dir: &Path, path: &str, name: &str, profile: Option<&str>) -> Result<Value, LibraryError> {
    let (first, files) = resolve_source(path)?;
    if let Some(taken) = owner_of(models_dir, &first) {
        return fail(format!("already in flagtune as {}", taken.s("id")));
    }
    let stem = model_stem(&file_name(&first));
    let display = if name.trim().is_empty() { pretty_name(&stem) } else { name.trim().to_string() };
    std::fs::create_dir_all(models_dir).map_err(io)?;
    let ident = unique_id(models_dir, if name.is_empty() { &stem } else { name });
    let dest = models_dir.join(&ident);
    std::fs::create_dir(&dest).map_err(io)?;
    let manifest = manifest_for(&ident, &display, &first, &files, true, "local", &first.to_string_lossy(), "");
    write_json(&dest.join("model.json"), &manifest).map_err(io)?;
    if let Some(profile) = profile {
        let Some(data) = read_json(&paths::expand_user(profile)) else {
            return fail(format!("cannot read profile {profile}"));
        };
        write_json(&dest.join("profile.json"), &Value::Object(data)).map_err(io)?;
    }
    Ok(find(models_dir, &ident).unwrap_or_else(|| json!({"id": ident})))
}

/// Chunked copy that reports bytes and stops between chunks on cancel.
pub fn copy_file(src: &Path, dst: &Path, progress: &mut dyn FnMut(u64), cancel: Option<&AtomicBool>) -> Result<(), LibraryError> {
    if let Some(parent) = dst.parent() {
        std::fs::create_dir_all(parent).map_err(io)?;
    }
    let tmp = dst.with_file_name(format!("{}.part", file_name(dst)));
    let mut fi = File::open(src).map_err(io)?;
    let mut fo = File::create(&tmp).map_err(io)?;
    let mut buf = vec![0u8; COPY_CHUNK];
    let mut done = 0u64;
    loop {
        if cancel.map(|c| c.load(Ordering::SeqCst)).unwrap_or(false) {
            drop(fo);
            let _ = std::fs::remove_file(&tmp);
            return Err(LibraryError::Cancelled);
        }
        let n = fi.read(&mut buf).map_err(io)?;
        if n == 0 {
            break;
        }
        fo.write_all(&buf[..n]).map_err(io)?;
        done += n as u64;
        progress(done);
    }
    fo.flush().map_err(io)?;
    drop(fo);
    std::fs::rename(&tmp, dst).map_err(io)?;
    if let Ok(meta) = std::fs::metadata(src) {
        let _ = std::fs::set_permissions(dst, meta.permissions());
        if let Ok(m) = meta.modified() {
            let _ = File::options().write(true).open(dst).and_then(|f| f.set_modified(m));
        }
    }
    Ok(())
}

/// Copy a GGUF (all shards + mmproj) into the library; the source is untouched.
pub fn copy_in(
    models_dir: &Path,
    path: &str,
    name: &str,
    progress: &mut dyn FnMut(u64, u64, &str),
    cancel: Option<&AtomicBool>,
) -> Result<Value, LibraryError> {
    let (first, files) = resolve_source(path)?;
    std::fs::create_dir_all(models_dir).map_err(io)?;
    let stem = model_stem(&file_name(&first));
    let ident = unique_id(models_dir, if name.is_empty() { &stem } else { name });
    let dest = models_dir.join(&ident);
    let total: u64 = files.iter().map(|p| file_size(p)).sum();
    let free = paths::free_bytes(models_dir);
    if total + (512 << 20) > free {
        return fail(format!("not enough disk: need {:.1} GB, {:.1} GB free", total as f64 / 1e9, free as f64 / 1e9));
    }
    std::fs::create_dir(&dest).map_err(io)?;
    let mut base = 0u64;
    for p in &files {
        let fname = file_name(p);
        let r = copy_file(p, &dest.join(&fname), &mut |n| progress(base + n, total, &fname), cancel);
        if let Err(e) = r {
            let _ = std::fs::remove_dir_all(&dest);
            return Err(e);
        }
        base += file_size(p);
    }
    let display = if name.trim().is_empty() { pretty_name(&stem) } else { name.trim().to_string() };
    let copied: Vec<PathBuf> = files.iter().map(|p| dest.join(file_name(p))).collect();
    let manifest = manifest_for(&ident, &display, &dest.join(file_name(&first)), &copied, false, "local", &first.to_string_lossy(), "");
    write_json(&dest.join("model.json"), &manifest).map_err(io)?;
    Ok(find(models_dir, &ident).unwrap_or_else(|| json!({"id": ident})))
}

fn repo_base(repo: &str) -> String {
    repo.rsplit('/').next().unwrap_or(repo).replace("-GGUF", "").replace("-gguf", "")
}

/// Manifest for a Hugging Face repo that is not in the catalog.
pub fn write_hf_manifest(dest: &Path, ident: &str, repo: &str, files: &[RemoteFile], name: &str) -> std::io::Result<()> {
    std::fs::create_dir_all(dest)?;
    let mains: Vec<&RemoteFile> = files.iter().filter(|f| !f.path.to_lowercase().contains("mmproj")).collect();
    let main_path = mains.first().map(|f| f.path.clone()).unwrap_or_else(|| files[0].path.clone());
    let first_name = file_name(Path::new(&main_path));
    let old = read_json(&dest.join("model.json")).unwrap_or_default();
    let quant = guess_quant(&first_name);
    let display = if !name.trim().is_empty() {
        name.trim().to_string()
    } else if let Some(n) = old.get("name").and_then(|v| v.as_str()).filter(|s| !s.is_empty()) {
        n.to_string()
    } else {
        format!("{} {}", repo_base(repo), quant)
    };
    let mut manifest = json!({
        "model": ident, "name": display.trim(), "custom": true, "source": "hf", "repo": repo,
        "origin": format!("https://huggingface.co/{repo}"), "quant": quant,
        "context": old.get("context").cloned().unwrap_or(Value::Null),
        "native_ctx": old.get("native_ctx").cloned().unwrap_or(Value::Null),
        "added": old.get("added").cloned().filter(|v| !v.is_null()).unwrap_or_else(|| json!(paths::now_secs() as i64)),
        "files": files.iter().map(|f| json!({"path": f.path, "size": f.size, "sha256": f.sha256})).collect::<Vec<_>>(),
    });
    let first = dest.join(&main_path);
    if first.is_file() {
        if let Some(facts) = gguf_facts(&first.to_string_lossy()) {
            if let Some(native) = facts.get("native_ctx").and_then(|v| v.as_i64()).filter(|n| *n > 0) {
                manifest["native_ctx"] = json!(native);
                manifest["context"] = json!(DEFAULT_CONTEXT.min(native));
                manifest["arch"] = facts.get("arch").cloned().unwrap_or(Value::Null);
            }
        }
    }
    write_json(&dest.join("model.json"), &manifest)
}

/// An earlier (maybe partial) download of the same files, to resume into.
pub fn hf_entry_for(models_dir: &Path, repo: &str, wanted: &[String]) -> Option<Value> {
    let mut wanted = wanted.to_vec();
    wanted.sort();
    if !models_dir.is_dir() {
        return None;
    }
    for d in sorted_dirs(models_dir) {
        let m = read_json(&d.join("model.json")).unwrap_or_default();
        if m.get("repo").and_then(|v| v.as_str()) != Some(repo) {
            continue;
        }
        let mut have: Vec<String> = m
            .get("files")
            .and_then(|f| f.as_array())
            .map(|a| a.iter().filter_map(|f| f.get("path").and_then(|p| p.as_str()).map(String::from)).collect())
            .unwrap_or_default();
        have.sort();
        if have == wanted {
            return Some(json!({"id": file_name(&d), "dir": d.to_string_lossy()}));
        }
    }
    None
}

/// The GGUF choices in a Hugging Face repo: one row per model file / shard set.
pub fn hf_groups(tree: &[Value]) -> Value {
    let re = local::shard_re();
    let mut order: Vec<String> = Vec::new();
    let mut rows: HashMap<String, Map<String, Value>> = HashMap::new();
    let mut mmproj: Vec<Value> = Vec::new();
    for e in tree {
        let path = e.s("path");
        if !path.to_lowercase().ends_with(".gguf") {
            continue;
        }
        let size = e.get("size").and_then(|s| s.as_u64()).unwrap_or(0);
        if path.to_lowercase().contains("mmproj") {
            mmproj.push(json!({"path": path, "size": size}));
            continue;
        }
        let (key, shards) = match re.captures(&path) {
            Some(c) => (path[..c.get(0).unwrap().start()].to_string(), c[2].parse::<i64>().unwrap_or(1)),
            None => (path.clone(), 1),
        };
        if !rows.contains_key(&key) {
            order.push(key.clone());
            let mut r = Map::new();
            r.insert("key".into(), json!(key));
            r.insert("files".into(), json!([]));
            r.insert("size".into(), json!(0u64));
            r.insert("shards".into(), json!(shards));
            rows.insert(key.clone(), r);
        }
        let r = rows.get_mut(&key).unwrap();
        r.get_mut("files").unwrap().as_array_mut().unwrap().push(json!(path));
        let s = r["size"].as_u64().unwrap_or(0) + size;
        r.insert("size".into(), json!(s));
    }
    let mut out: Vec<Value> = Vec::new();
    for key in order {
        let mut r = rows.remove(&key).unwrap();
        let mut files: Vec<String> = r["files"].as_array().unwrap().iter().filter_map(|x| x.as_str().map(String::from)).collect();
        files.sort();
        let name = file_name(Path::new(&files[0]));
        let q = guess_quant(&name);
        r.insert("quant".into(), json!(if q.is_empty() { model_stem(&name) } else { q }));
        r.insert("label".into(), json!(model_stem(&name)));
        r.insert("complete".into(), json!(files.len() as i64 == r["shards"].as_i64().unwrap_or(1)));
        r.insert("mtp".into(), json!(name.to_lowercase().contains("mtp")));
        r.insert("files".into(), json!(files));
        out.push(Value::Object(r));
    }
    out.sort_by_key(|r| (r["mtp"].as_bool().unwrap_or(false), r["size"].as_u64().unwrap_or(0)));
    mmproj.sort_by_key(|r| r["size"].as_u64().unwrap_or(0));
    json!({"groups": out, "mmproj": mmproj})
}

/// Weights-only verdict for a file we have not downloaded yet.
pub fn rough_fit(size_bytes: u64, vram_mib: i64, ram_mib: i64, unified: bool) -> &'static str {
    let need = size_bytes as f64 / (1024.0 * 1024.0) + 768.0 + 1024.0;
    let vram_cap = if unified { ram_mib - 4096 } else { vram_mib - 512 } as f64;
    let ram_cap = (ram_mib - 1024) as f64;
    if vram_mib > 0 && need <= vram_cap {
        return "full";
    }
    if need <= vram_cap + ram_cap * 0.65 && vram_mib > 0 {
        return "partial";
    }
    if need <= ram_cap * 0.95 {
        return "cpu";
    }
    "no"
}

// --------------------------------------------------------------------------
// found on this machine

const SKIP_DIRS: [&str; 9] = [".git", "node_modules", "__pycache__", ".venv", "venv", "blobs", ".Trash", "proc", "sys"];

pub fn default_scan_roots(extra: &[String]) -> Vec<PathBuf> {
    let home = paths::home();
    let mut roots = vec![
        local::default_weights(),
        home.join("Downloads"),
        home.join("models"),
        home.join("Models"),
        home.join(".cache").join("huggingface").join("hub"),
        home.join(".lmstudio").join("models"),
        home.join(".cache").join("lm-studio").join("models"),
        home.join("llama.cpp").join("models"),
    ];
    if let Ok(env) = std::env::var("FLAGTUNE_SCAN") {
        roots.extend(std::env::split_paths(&env).filter(|p| !p.as_os_str().is_empty()));
    }
    roots.extend(extra.iter().filter(|p| !p.trim().is_empty()).map(PathBuf::from));
    let mut seen = Vec::new();
    let mut out = Vec::new();
    for r in roots {
        let r = paths::expand_user(&r.to_string_lossy());
        let key = r.to_string_lossy().into_owned();
        if !seen.contains(&key) {
            seen.push(key);
            out.push(r);
        }
    }
    out
}

fn label_for(path: &Path) -> String {
    for part in path.components() {
        let s = part.as_os_str().to_string_lossy();
        if let Some(rest) = s.strip_prefix("models--") {
            return rest.replace("--", "/");
        }
    }
    String::new()
}

/// GGUF models under the usual folders, grouped by shard set, newest first.
pub fn scan(roots: &[PathBuf], models_dir: Option<&Path>, max_depth: usize, limit: usize) -> Vec<Value> {
    let mut owned: Vec<PathBuf> = Vec::new();
    let mut skip_root = None;
    if let Some(md) = models_dir {
        for m in installed_models(md) {
            for p in m.list("paths") {
                owned.push(paths::resolve(Path::new(&p)));
            }
        }
        skip_root = Some(paths::resolve(md));
    }
    let re = local::shard_re();
    // (dir, key) -> (first, files)
    let mut order: Vec<(String, String)> = Vec::new();
    let mut groups: HashMap<(String, String), (Option<PathBuf>, Vec<PathBuf>)> = HashMap::new();
    for root in roots {
        if !root.is_dir() {
            continue;
        }
        let mut stack: Vec<(PathBuf, usize)> = vec![(root.clone(), 0)];
        while let Some((d, depth)) = stack.pop() {
            if let Some(sr) = &skip_root {
                if paths::resolve(&d).starts_with(sr) {
                    continue;
                }
            }
            let Ok(rd) = std::fs::read_dir(&d) else { continue };
            let mut entries: Vec<std::fs::DirEntry> = rd.flatten().collect();
            entries.sort_by_key(|e| e.file_name());
            for e in entries {
                let Ok(ft) = e.file_type() else { continue };
                let fname = e.file_name().to_string_lossy().into_owned();
                if ft.is_dir() {
                    if depth < max_depth && !SKIP_DIRS.contains(&fname.as_str()) && !(fname.starts_with('.') && depth != 0) {
                        stack.push((e.path(), depth + 1));
                    }
                    continue;
                }
                let low = fname.to_lowercase();
                if !low.ends_with(".gguf") || low.contains("mmproj") {
                    continue;
                }
                let p = e.path();
                let (key, is_first) = match re.captures(&fname) {
                    Some(c) => (fname[..c.get(0).unwrap().start()].to_string(), c[1].parse::<i64>().unwrap_or(1) == 1),
                    None => (fname.clone(), true),
                };
                let k = (d.to_string_lossy().into_owned(), key);
                let g = groups.entry(k.clone()).or_insert_with(|| {
                    order.push(k.clone());
                    (None, Vec::new())
                });
                if is_first {
                    g.0 = Some(p.clone());
                }
                g.1.push(p);
            }
        }
    }
    let mut out = Vec::new();
    for k in order {
        let (first, files) = groups.remove(&k).unwrap();
        let Some(first) = first else { continue };
        let size: u64 = files.iter().map(|p| file_size(p)).sum();
        if size < MIN_MODEL_BYTES {
            continue;
        }
        let resolved = paths::resolve(&first);
        let fname = file_name(&first);
        let stem = model_stem(&fname);
        out.push(json!({
            "path": first.to_string_lossy(),
            "name": pretty_name(&stem),
            "file": fname,
            "quant": guess_quant(&fname),
            "dir": first.parent().map(|p| p.to_string_lossy().into_owned()).unwrap_or_default(),
            "label": label_for(&first),
            "bytes": size,
            "shards": files.len(),
            "registered": owned.contains(&resolved),
            "mtime": mtime(&first) as i64,
        }));
    }
    out.sort_by_key(|r| (r["registered"].as_bool().unwrap_or(false), -r["mtime"].as_i64().unwrap_or(0)));
    out.truncate(limit);
    out
}

// --------------------------------------------------------------------------
// taking a model out

/// llama-server arguments without binary, host, port, model or projector.
pub fn strip_server_flags(command: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    let mut skip = false;
    for a in command {
        if skip {
            skip = false;
            continue;
        }
        if matches!(a.as_str(), "--host" | "--port" | "-h" | "-p") {
            skip = true;
            continue;
        }
        out.push(a.clone());
    }
    out
}

fn strip(argv: &[String]) -> Vec<String> {
    let mut args = argv.to_vec();
    if args.first().map(|a| file_name(Path::new(a)).starts_with("llama-server")).unwrap_or(false) {
        args.remove(0);
    }
    let args = strip_server_flags(&args);
    let mut out = Vec::new();
    let mut skip = false;
    for a in args {
        if skip {
            skip = false;
            continue;
        }
        if matches!(a.as_str(), "-m" | "--model" | "--mmproj" | "--alias" | "-a") {
            skip = true;
            continue;
        }
        out.push(a);
    }
    out
}

/// llama-server flags without binary, model, host or port.
pub fn tuned_args(entry: &Value) -> Vec<String> {
    let profile = entry.opt("profile_path").and_then(|p| read_json(Path::new(&p)));
    let command: Vec<String> = profile
        .as_ref()
        .and_then(|p| p.get("result"))
        .and_then(|r| r.get("command"))
        .and_then(|c| c.as_array())
        .map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect())
        .unwrap_or_default();
    let args = strip(&command);
    if !args.is_empty() {
        return args;
    }
    let ctx = if entry.i("context") > 0 { entry.i("context") } else { DEFAULT_CONTEXT };
    ["-c", &ctx.to_string(), "-ngl", "99", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0"].iter().map(|s| s.to_string()).collect()
}

fn pairs(args: &[String]) -> Vec<Vec<String>> {
    let neg = Regex::new(r"^-\d+(\.\d+)?$").unwrap();
    let mut out: Vec<Vec<String>> = Vec::new();
    for a in args {
        let attach = match out.last() {
            Some(last) => !a.starts_with('-') || (neg.is_match(a) && last.len() == 1),
            None => false,
        };
        if attach {
            out.last_mut().unwrap().push(a.clone());
        } else {
            out.push(vec![a.clone()]);
        }
    }
    out
}

/// POSIX shell quoting (Python's shlex.quote).
pub fn shquote(s: &str) -> String {
    if s.is_empty() {
        return "''".into();
    }
    if s.chars().all(|c| c.is_ascii_alphanumeric() || "@%+=:,./-_".contains(c)) {
        return s.to_string();
    }
    format!("'{}'", s.replace('\'', "'\"'\"'"))
}

pub fn shell_command(entry: &Value, server: &str, host: &str, port: u16) -> String {
    let mut parts = vec![server.to_string(), "-m".into(), entry.s("model_path")];
    if let Some(mm) = entry.opt("mmproj") {
        parts.extend(["--mmproj".into(), mm]);
    }
    parts.extend(tuned_args(entry));
    parts.extend(["--host".into(), host.into(), "--port".into(), port.to_string()]);
    parts.iter().map(|p| shquote(p)).collect::<Vec<_>>().join(" ")
}

fn header(entry: &Value) -> Vec<String> {
    let name = entry.opt("name").filter(|s| !s.is_empty()).unwrap_or_else(|| entry.s("id"));
    let quant = entry.s("quant");
    let mut lines = vec![format!("{}{}", name, if quant.is_empty() { String::new() } else { format!(" · {quant}") })];
    if entry.b("tuned") {
        let mut bits = Vec::new();
        if entry.f("decode_tok_s") > 0.0 {
            bits.push(format!("{:.1} tok/s decode", entry.f("decode_tok_s")));
        }
        if entry.f("prefill_tok_s") > 0.0 {
            bits.push(format!("{:.0} tok/s prefill", entry.f("prefill_tok_s")));
        }
        if entry.i("context") > 0 {
            bits.push(format!("context {}", entry.i("context")));
        }
        lines.push(format!("Tuned by flagtune on the machine that measured it: {}.", bits.join(", ")));
        lines.push("On other hardware these flags are a starting point; run `flagtune tune` there.".into());
    } else {
        lines.push("Not tuned yet: conservative flags (all layers on the GPU, 8-bit KV).".into());
    }
    lines
}

/// A POSIX sh launcher; in a bundle the paths are relative to the script.
pub fn run_script(entry: &Value, bundle: bool) -> String {
    let model_ref = |p: &str| -> String {
        if bundle {
            format!("\"$DIR/{}\"", file_name(Path::new(p)).replace('"', "\\\""))
        } else {
            shquote(p)
        }
    };
    let mut lines: Vec<String> = vec!["#!/bin/sh".into()];
    lines.extend(header(entry).into_iter().map(|l| format!("# {l}")));
    lines.extend([
        "#".to_string(),
        "# Serves an OpenAI-compatible API on http://$HOST:$PORT/v1 (default 127.0.0.1:8080).".into(),
        "#   LLAMA_SERVER=/path/to/llama-server HOST=0.0.0.0 PORT=8080 ./run.sh [extra llama-server flags]".into(),
        "set -e".into(),
    ]);
    if bundle {
        lines.push("DIR=$(CDPATH= cd -- \"$(dirname -- \"$0\")\" && pwd)".into());
    }
    let mut body = vec!["exec \"${LLAMA_SERVER:-llama-server}\"".to_string(), format!("-m {}", model_ref(&entry.s("model_path")))];
    if let Some(mm) = entry.opt("mmproj") {
        body.push(format!("--mmproj {}", model_ref(&mm)));
    }
    for pair in pairs(&tuned_args(entry)) {
        body.push(pair.iter().map(|x| shquote(x)).collect::<Vec<_>>().join(" "));
    }
    body.push("--host \"${HOST:-127.0.0.1}\" --port \"${PORT:-8080}\" \"$@\"".into());
    lines.push(body.join(" \\\n  "));
    lines.join("\n") + "\n"
}

fn flag(args: &[String], names: &[&str]) -> Option<String> {
    for (i, a) in args.iter().enumerate() {
        if names.contains(&a.as_str()) && i + 1 < args.len() {
            return Some(args[i + 1].clone());
        }
    }
    None
}

pub fn modelfile(entry: &Value, bundle: bool) -> String {
    let args = tuned_args(entry);
    let mp = entry.s("model_path");
    let src = if bundle { format!("./{}", file_name(Path::new(&mp))) } else { mp.clone() };
    let mut lines = vec![format!("# Ollama: ollama create {} -f Modelfile", entry.s("id"))];
    if local::shard_re().is_match(&file_name(Path::new(&mp))) {
        lines.push("# Split GGUF: merge it first (llama-gguf-split --merge first-shard.gguf out.gguf)".into());
        lines.push("# and point FROM at the merged file.".into());
    }
    lines.push(format!("FROM {src}"));
    if let Some(ctx) = flag(&args, &["-c", "--ctx-size"]) {
        lines.push(format!("PARAMETER num_ctx {ctx}"));
    }
    if let Some(ngl) = flag(&args, &["-ngl", "--n-gpu-layers", "--gpu-layers"]).filter(|v| v.chars().all(|c| c.is_ascii_digit())) {
        lines.push(format!("PARAMETER num_gpu {ngl}"));
    }
    if let Some(t) = flag(&args, &["-t", "--threads"]).filter(|v| v.chars().all(|c| c.is_ascii_digit())) {
        lines.push(format!("PARAMETER num_thread {t}"));
    }
    lines.join("\n") + "\n"
}

pub fn llama_swap(entry: &Value, server: &str) -> String {
    let mut parts = vec![server.to_string(), "--port".into(), "${PORT}".into(), "-m".into(), entry.s("model_path")];
    if let Some(mm) = entry.opt("mmproj") {
        parts.extend(["--mmproj".into(), mm]);
    }
    parts.extend(tuned_args(entry));
    let cmd = parts.iter().map(|p| if p == "${PORT}" { p.clone() } else { shquote(p) }).collect::<Vec<_>>().join(" ");
    format!("models:\n  \"{}\":\n    cmd: |\n      {}\n", entry.s("id"), cmd)
}

pub fn readme(entry: &Value) -> String {
    let files: Vec<String> = entry.list("paths").iter().map(|p| file_name(Path::new(p))).collect();
    let mut lines = header(entry);
    lines.push(String::new());
    lines.push("Files:".into());
    lines.extend(files.iter().map(|f| format!("  {f}")));
    lines.extend([
        String::new(),
        "Run it with llama.cpp:     ./run.sh".into(),
        format!("Use it from Ollama:        ollama create {} -f Modelfile", entry.s("id")),
        format!("Bring it back to flagtune: flagtune import {}", files.first().cloned().unwrap_or_else(|| "MODEL.gguf".into())),
        String::new(),
        "profile.json holds every measurement behind these flags.".into(),
    ]);
    lines.join("\n") + "\n"
}

pub fn export_info(entry: &Value, server: &str) -> Value {
    json!({
        "id": entry.s("id"),
        "name": entry.get("name").cloned().unwrap_or(Value::Null),
        "linked": entry.b("linked"),
        "paths": entry.list("paths"),
        "bytes": entry.i("bytes_total"),
        "command": shell_command(entry, server, "127.0.0.1", 8080),
        "run_sh": run_script(entry, false),
        "modelfile": modelfile(entry, false),
        "llama_swap": llama_swap(entry, server),
        "profile_path": entry.get("profile_path").cloned().unwrap_or(Value::Null),
        "dir": entry.get("dir").cloned().unwrap_or(Value::Null),
    })
}

/// name -> (text, unix mode) for the launch files of a bundle.
fn bundle_texts(entry: &Value) -> Vec<(String, String, u32)> {
    let mut texts = vec![
        ("run.sh".to_string(), run_script(entry, true), 0o755),
        ("Modelfile".to_string(), modelfile(entry, true), 0o644),
        ("README.txt".to_string(), readme(entry), 0o644),
    ];
    let mut manifest = read_json(&Path::new(&entry.s("dir")).join("model.json")).unwrap_or_default();
    manifest.insert(
        "files".into(),
        json!(entry
            .list("paths")
            .iter()
            .map(|p| json!({"path": file_name(Path::new(p)), "size": file_size(Path::new(p)), "sha256": ""}))
            .collect::<Vec<_>>()),
    );
    manifest.remove("origin");
    texts.push(("model.json".into(), serde_json::to_string_pretty(&Value::Object(manifest)).unwrap() + "\n", 0o644));
    if let Some(pp) = entry.opt("profile_path") {
        if let Some(prof) = read_json(Path::new(&pp)) {
            texts.push(("profile.json".into(), serde_json::to_string_pretty(&Value::Object(prof)).unwrap() + "\n", 0o644));
        }
    }
    texts
}

fn same_device(a: &Path, b: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        match (std::fs::metadata(a), std::fs::metadata(b)) {
            (Ok(x), Ok(y)) => x.dev() == y.dev(),
            _ => false,
        }
    }
    #[cfg(not(unix))]
    {
        let root = |p: &Path| paths::resolve(p).components().next().map(|c| c.as_os_str().to_ascii_lowercase());
        root(a).is_some() && root(a) == root(b)
    }
}

fn set_mode(_p: &Path, _mode: u32) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(_p, std::fs::Permissions::from_mode(_mode));
    }
}

/// Copy (or move) a model and its launch files into dest_root/<id>/.
///
/// Moving only applies to weights flagtune owns; a linked model's files are
/// always copied. After a move the library entry is removed.
pub fn export_bundle(
    entry: &Value,
    dest_root: &Path,
    move_: bool,
    models_dir: Option<&Path>,
    progress: &mut dyn FnMut(u64, u64, &str),
    cancel: Option<&AtomicBool>,
) -> Result<PathBuf, LibraryError> {
    if !entry.b("complete") {
        return fail("the download is not complete");
    }
    let dest_root = paths::expand_user(&dest_root.to_string_lossy());
    if !dest_root.is_absolute() {
        return fail("use an absolute destination folder");
    }
    let dest = dest_root.join(entry.s("id"));
    if dest.exists() && std::fs::read_dir(&dest).map(|mut r| r.next().is_some()).unwrap_or(false) {
        return fail(format!("{} already exists and is not empty", dest.display()));
    }
    let move_ = move_ && !entry.b("linked");
    let srcs: Vec<PathBuf> = entry.list("paths").iter().map(PathBuf::from).collect();
    let total: u64 = srcs.iter().map(|p| file_size(p)).sum();
    std::fs::create_dir_all(&dest).map_err(io)?;
    let same_fs = srcs.first().map(|s| same_device(s, &dest)).unwrap_or(false);
    if !(move_ && same_fs) {
        let free = paths::free_bytes(&dest);
        if total + (256 << 20) > free {
            return fail(format!(
                "not enough disk at {}: need {:.1} GB, {:.1} GB free",
                dest.display(),
                total as f64 / 1e9,
                free as f64 / 1e9
            ));
        }
    }
    let texts = bundle_texts(entry); // before moving: the profile path still resolves
    let mut base = 0u64;
    for p in &srcs {
        let fname = file_name(p);
        let target = dest.join(&fname);
        if move_ && same_fs {
            std::fs::rename(p, &target).map_err(io)?;
            base += file_size(&target);
            progress(base, total, &fname);
            continue;
        }
        copy_file(p, &target, &mut |n| progress(base + n, total, &fname), cancel)?;
        base += file_size(p);
        if move_ {
            std::fs::remove_file(p).map_err(io)?;
        }
    }
    for (name, text, mode) in texts {
        let f = dest.join(&name);
        std::fs::write(&f, text).map_err(io)?;
        set_mode(&f, mode);
    }
    if move_ {
        if let Some(md) = models_dir {
            let reg = PathBuf::from(entry.s("dir"));
            if reg.parent().map(paths::resolve) == Some(paths::resolve(md)) {
                let _ = std::fs::remove_dir_all(&reg);
            }
        }
    }
    Ok(dest)
}

/// Write <id>/{weights, run.sh, Modelfile, profile.json, README.txt} as a tar stream.
pub fn stream_tar(entry: &Value, out: &mut dyn Write) -> std::io::Result<()> {
    let root = entry.s("id");
    let mut tar = tar::Builder::new(out);
    let now = paths::now_secs() as u64;
    for (name, text, mode) in bundle_texts(entry) {
        let data = text.into_bytes();
        let mut h = tar::Header::new_gnu();
        h.set_size(data.len() as u64);
        h.set_mode(mode);
        h.set_mtime(now);
        h.set_entry_type(tar::EntryType::Regular);
        tar.append_data(&mut h, format!("{root}/{name}"), data.as_slice())?;
    }
    for p in entry.list("paths") {
        let p = PathBuf::from(p);
        let meta = std::fs::metadata(&p)?;
        let mut h = tar::Header::new_gnu();
        h.set_size(meta.len());
        h.set_mode(0o644);
        h.set_mtime(mtime(&p) as u64);
        h.set_uid(0);
        h.set_gid(0);
        h.set_entry_type(tar::EntryType::Regular);
        let f = File::open(&p)?;
        tar.append_data(&mut h, format!("{root}/{}", file_name(&p)), std::io::BufReader::with_capacity(1 << 20, f))?;
    }
    tar.finish()
}

pub fn dir_size(d: &Path) -> u64 {
    let mut total = 0;
    let mut stack = vec![d.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&dir) else { continue };
        for e in rd.flatten() {
            let Ok(ft) = e.file_type() else { continue };
            if ft.is_symlink() {
                continue;
            }
            if ft.is_dir() {
                stack.push(e.path());
            } else if ft.is_file() {
                total += e.metadata().map(|m| m.len()).unwrap_or(0);
            }
        }
    }
    total
}

#[derive(Debug)]
pub enum RemoveError {
    NotInstalled(String),
    Invalid(String),
    /// A download or tune is writing into the folder right now.
    Busy(String),
    Io(std::io::Error),
}

impl std::fmt::Display for RemoveError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RemoveError::NotInstalled(m) | RemoveError::Invalid(m) | RemoveError::Busy(m) => f.write_str(m),
            RemoveError::Io(e) => write!(f, "{e}"),
        }
    }
}

/// Delete one library folder. Linked weights are outside it and stay.
pub fn remove(models_dir: &Path, ident: &str) -> Result<Value, RemoveError> {
    let entry = find(models_dir, ident).ok_or_else(|| RemoveError::NotInstalled(format!("not installed: {ident}")))?;
    let id = entry.s("id");
    if file_name(Path::new(&id)) != id {
        return Err(RemoveError::Invalid("invalid model name".into()));
    }
    let root = paths::resolve(&paths::expand_user(&models_dir.to_string_lossy()));
    let raw = root.join(&id);
    let is_link = std::fs::symlink_metadata(&raw).map(|m| m.file_type().is_symlink()).unwrap_or(false);
    let dest = paths::resolve(&raw);
    if dest.parent() != Some(root.as_path()) || is_link || !dest.is_dir() {
        return Err(RemoveError::Invalid("invalid model path".into()));
    }
    // A download or a tune in any flagtune process holds this lock.
    drop(lock_dir(&dest).map_err(RemoveError::Busy)?);
    let freed = dir_size(&dest);
    std::fs::remove_dir_all(&dest).map_err(RemoveError::Io)?;
    let kept: Vec<String> = if entry.b("linked") {
        entry.list("paths").into_iter().filter(|p| !paths::absolute(Path::new(p)).starts_with(&dest)).collect()
    } else {
        Vec::new()
    };
    Ok(json!({"ok": true, "id": id, "freed_bytes": freed, "kept": kept, "linked": entry.b("linked")}))
}

// --------------------------------------------------------------------------
// plugging a harness in

/// Copy-paste config for the usual OpenAI-compatible clients.
pub fn connect_snippets(base_url: &str, models: &[Value], key_required: bool) -> Vec<Value> {
    let mut base = base_url.trim_end_matches('/').to_string();
    if !base.ends_with("/v1") {
        base += "/v1";
    }
    let model = models.first().map(|m| m.s("id")).unwrap_or_else(|| "MODEL_ID".into());
    let key = if key_required { "$FLAGTUNE_API_KEY" } else { "flagtune" };
    let key_lit = if key_required { "<your key>" } else { "flagtune" };
    let mut oc_models = Map::new();
    for m in models {
        let name = m.opt("name").filter(|s| !s.is_empty()).unwrap_or_else(|| m.s("id"));
        oc_models.insert(m.s("id"), json!({"name": name}));
    }
    if oc_models.is_empty() {
        oc_models.insert(model.clone(), json!({"name": model}));
    }
    let opencode = json!({
        "$schema": "https://opencode.ai/config.json",
        "provider": {
            "flagtune": {
                "npm": "@ai-sdk/openai-compatible",
                "name": "flagtune (local)",
                "options": {"baseURL": base, "apiKey": if key_required { "{env:FLAGTUNE_API_KEY}" } else { "flagtune" }},
                "models": oc_models,
            }
        },
    });
    let auth = format!(" -H \"Authorization: Bearer {key}\"");
    vec![
        json!({"id": "env", "title": "Environment (OpenAI SDKs, most harnesses)", "lang": "sh", "text":
            format!("export OPENAI_BASE_URL={base}\nexport OPENAI_API_BASE={base}\nexport OPENAI_API_KEY={key}\nexport OPENAI_MODEL={model}\n")}),
        json!({"id": "curl", "title": "curl", "lang": "sh", "text":
            format!("curl {base}/chat/completions \\\n  -H \"Content-Type: application/json\"{auth} \\\n  -d '{{\"model\": \"{model}\", \"messages\": [{{\"role\": \"user\", \"content\": \"Hello\"}}]}}'\n")}),
        json!({"id": "python", "title": "Python (openai)", "lang": "python", "text":
            format!("from openai import OpenAI\n\nclient = OpenAI(base_url=\"{base}\", api_key=\"{key_lit}\")\nreply = client.chat.completions.create(\n    model=\"{model}\",\n    messages=[{{\"role\": \"user\", \"content\": \"Hello\"}}],\n)\nprint(reply.choices[0].message.content)\n")}),
        json!({"id": "opencode", "title": "OpenCode (opencode.json)", "lang": "json",
            "text": serde_json::to_string_pretty(&opencode).unwrap() + "\n"}),
        json!({"id": "aider", "title": "aider", "lang": "sh", "text":
            format!("aider --model openai/{model} --openai-api-base {base} --openai-api-key {key}\n")}),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::testutil::llama_gguf;

    #[test]
    fn quant_guessing() {
        assert_eq!(guess_quant("Qwen3-8B-Q4_K_M.gguf"), "Q4_K_M");
        assert_eq!(guess_quant("model-UD-IQ3_XXS-00001-of-00003.gguf"), "IQ3_XXS");
        assert_eq!(guess_quant("gemma-3-4b-it-BF16.gguf"), "BF16");
        assert_eq!(guess_quant("Model.Q8_0.gguf"), "Q8_0");
        assert_eq!(guess_quant("q4_k_m.gguf"), "Q4_K_M");
        assert_eq!(guess_quant("plain-model.gguf"), "");
        assert_eq!(pretty_name("Qwen3-8B-Q4_K_M"), "Qwen3-8B");
        assert_eq!(model_stem("a-00001-of-00002.gguf"), "a");
        assert_eq!(slugify("My Model!! v2"), "my-model-v2");
    }

    fn manifest(dir: &Path, model: &str, quant: &str, file: &str) {
        std::fs::create_dir_all(dir).unwrap();
        let m = json!({"model": model, "quant": quant, "repo": "org/repo", "files": [{"path": file, "size": 0}]});
        std::fs::write(dir.join("model.json"), m.to_string()).unwrap();
    }

    #[test]
    fn a_second_quant_gets_its_own_folder() {
        let d = tempfile::tempdir().unwrap();
        let root = d.path();
        assert_eq!(catalog_dest(root, "qwen", "Q4_K_M"), root.join("qwen"));
        // An unfinished download with no manifest yet is resumed in place.
        std::fs::create_dir_all(root.join("qwen")).unwrap();
        assert_eq!(catalog_dest(root, "qwen", "Q4_K_M"), root.join("qwen"));
        manifest(&root.join("qwen"), "qwen", "Q4_K_M", "Qwen-Q4_K_M.gguf");
        assert_eq!(catalog_dest(root, "qwen", "q4_k_m"), root.join("qwen"));
        // Before: the second quant overwrote this manifest and inherited its profile.
        assert_eq!(catalog_dest(root, "qwen", "UD-IQ3_XXS"), root.join("qwen-ud-iq3_xxs"));
        manifest(&root.join("qwen-ud-iq3_xxs"), "qwen", "UD-IQ3_XXS", "Qwen-UD-IQ3_XXS.gguf");
        assert_eq!(catalog_dest(root, "qwen", "UD-IQ3_XXS"), root.join("qwen-ud-iq3_xxs"));
    }

    #[test]
    fn a_profile_for_other_weights_is_ignored() {
        let d = tempfile::tempdir().unwrap();
        let dir = d.path().join("qwen");
        manifest(&dir, "qwen", "Q4_K_M", "Qwen-Q4_K_M.gguf");
        llama_gguf(&dir.join("Qwen-Q4_K_M.gguf"), 4, 8192, 512, 8, 2, false, 1 << 20);
        let prof = |model: &str| json!({"model": {"path": model}, "result": {"ctx": 4096}}).to_string();
        std::fs::write(dir.join("profile.json"), prof(&dir.join("Qwen-Q4_K_M.gguf").to_string_lossy())).unwrap();
        let e = find(d.path(), "qwen").unwrap();
        assert!(e.b("tuned") && !e.b("stale_profile"), "{e}");
        // The profile was measured on another quant: not this model's tune.
        std::fs::write(dir.join("profile.json"), prof(&dir.join("Qwen-Q8_0.gguf").to_string_lossy())).unwrap();
        let e = find(d.path(), "qwen").unwrap();
        assert!(!e.b("tuned") && e.b("stale_profile"), "{e}");
    }

    #[test]
    fn a_folder_in_use_cannot_be_removed() {
        let d = tempfile::tempdir().unwrap();
        let dir = d.path().join("qwen");
        manifest(&dir, "qwen", "Q4_K_M", "Qwen-Q4_K_M.gguf");
        let lock = lock_dir(&dir).unwrap();
        assert!(lock_dir(&dir).is_err(), "a second download into the same folder is refused");
        match remove(d.path(), "qwen") {
            Err(RemoveError::Busy(m)) => assert!(m.contains("in use"), "{m}"),
            other => panic!("expected Busy, got {other:?}"),
        }
        assert!(dir.join("model.json").exists());
        drop(lock);
        remove(d.path(), "qwen").unwrap();
        assert!(!dir.exists());
    }

    #[test]
    fn split_models_are_complete_only_with_every_shard() {
        let d = tempfile::tempdir().unwrap();
        let dir = d.path().join("big");
        std::fs::create_dir_all(dir.join("Q8_0")).unwrap();
        let files = json!([
            {"path": "Q8_0/Big-Q8_0-00001-of-00002.gguf", "size": 100},
            {"path": "Q8_0/Big-Q8_0-00002-of-00002.gguf", "size": 50},
        ]);
        std::fs::write(dir.join("model.json"), json!({"model": "big", "quant": "Q8_0", "files": files}).to_string()).unwrap();
        std::fs::write(dir.join("Q8_0/Big-Q8_0-00001-of-00002.gguf"), vec![0u8; 100]).unwrap();
        std::fs::write(dir.join("Q8_0/Big-Q8_0-00002-of-00002.gguf"), vec![0u8; 20]).unwrap();
        let e = find(d.path(), "big").unwrap();
        assert!(!e.b("complete"), "{e}");
        std::fs::write(dir.join("Q8_0/Big-Q8_0-00002-of-00002.gguf"), vec![0u8; 50]).unwrap();
        let e = find(d.path(), "big").unwrap();
        assert!(e.b("complete"), "{e}");
        assert!(e.s("model_path").ends_with("00001-of-00002.gguf"), "{e}");
    }

    #[test]
    fn register_list_export_remove_linked() {
        let d = tempfile::tempdir().unwrap();
        let weights = d.path().join("weights");
        std::fs::create_dir(&weights).unwrap();
        let src = weights.join("Tiny-Q4_K_M.gguf");
        llama_gguf(&src, 4, 8192, 512, 8, 2, false, 2 << 20);
        let root = d.path().join("models");
        let e = register_local(&root, src.to_str().unwrap(), "", None).unwrap();
        assert_eq!(e.s("id"), "tiny-q4_k_m");
        assert!(e.b("linked") && e.b("complete") && !e.b("tuned"));
        assert_eq!(e.s("quant"), "Q4_K_M");
        assert_eq!(e.i("context"), 8192);
        assert!(register_local(&root, src.to_str().unwrap(), "", None).is_err());

        let script = run_script(&e, false);
        assert!(script.contains("-ctk q8_0"));
        assert!(modelfile(&e, false).contains("PARAMETER num_ctx 8192"));
        assert!(shell_command(&e, "llama-server", "127.0.0.1", 8080).contains("--port 8080"));

        let mut buf = Vec::new();
        stream_tar(&e, &mut buf).unwrap();
        let mut ar = tar::Archive::new(buf.as_slice());
        let names: Vec<String> = ar.entries().unwrap().map(|x| x.unwrap().path().unwrap().to_string_lossy().into_owned()).collect();
        assert!(names.contains(&"tiny-q4_k_m/run.sh".to_string()));
        assert!(names.contains(&"tiny-q4_k_m/Tiny-Q4_K_M.gguf".to_string()));

        let out = d.path().join("out");
        let dest = export_bundle(&e, &out, true, Some(&root), &mut |_, _, _| {}, None).unwrap();
        assert!(dest.join("Tiny-Q4_K_M.gguf").is_file());
        assert!(src.is_file(), "linked weights are copied, never moved");

        let r = remove(&root, "tiny-q4_k_m").unwrap();
        assert!(r.b("linked"));
        assert!(src.is_file());
        assert!(find(&root, "tiny-q4_k_m").is_none());
    }

    #[test]
    fn copy_in_and_scan() {
        let d = tempfile::tempdir().unwrap();
        let src = d.path().join("dl").join("Big-Q8_0.gguf");
        std::fs::create_dir_all(src.parent().unwrap()).unwrap();
        llama_gguf(&src, 4, 4096, 512, 8, 2, false, MIN_MODEL_BYTES);
        let root = d.path().join("models");
        let found = scan(&[d.path().join("dl")], Some(&root), 6, 200);
        assert_eq!(found.len(), 1);
        assert!(!found[0].b("registered"));
        let mut seen = 0;
        let e = copy_in(&root, src.to_str().unwrap(), "", &mut |done, _, _| seen = done, None).unwrap();
        assert_eq!(seen, MIN_MODEL_BYTES);
        assert!(!e.b("linked") && e.b("complete"));
        let r = remove(&root, &e.s("id")).unwrap();
        assert!(r.i("freed_bytes") as u64 >= MIN_MODEL_BYTES);
        assert!(src.is_file());
    }

    #[test]
    fn hf_grouping() {
        let tree: Vec<Value> = serde_json::from_str(
            r#"[{"path":"m-Q4_K_M.gguf","size":10},{"path":"Q8/m-Q8_0-00001-of-00002.gguf","size":20},
                {"path":"Q8/m-Q8_0-00002-of-00002.gguf","size":20},{"path":"mmproj-f16.gguf","size":3}]"#,
        )
        .unwrap();
        let g = hf_groups(&tree);
        let groups = g["groups"].as_array().unwrap();
        assert_eq!(groups.len(), 2);
        assert_eq!(groups[0]["quant"], "Q4_K_M");
        assert_eq!(groups[1]["size"], 40);
        assert_eq!(groups[1]["complete"], true);
        assert_eq!(g["mmproj"].as_array().unwrap().len(), 1);
    }

    #[test]
    fn snippets_and_quoting() {
        let s = connect_snippets("http://h:8090", &[json!({"id": "m1", "name": "M1"})], false);
        assert_eq!(s.len(), 5);
        assert!(s[0]["text"].as_str().unwrap().contains("OPENAI_BASE_URL=http://h:8090/v1"));
        assert_eq!(shquote("a b"), "'a b'");
        assert_eq!(shquote("it's"), "'it'\"'\"'s'");
        assert_eq!(pairs(&["-c".into(), "4096".into(), "-ot".into(), "x=CPU".into(), "--jinja".into()]).len(), 3);
    }
}
