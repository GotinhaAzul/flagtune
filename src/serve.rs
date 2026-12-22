//! Serve one tuned model: llama-server on the backend, the gateway in front.
//!
//! `flagtune serve` reads the profile written by `tune`/`install`, starts
//! llama-server with those exact flags, waits for /health, then exposes the
//! web app and an OpenAI-compatible /v1 surface on the gateway port.

use std::path::{Path, PathBuf};

use serde_json::{Map, Value};

use crate::app::{self, Config};
use crate::engine::find_binary;
use crate::library::{self, EntryExt};
use crate::local;

pub const DEFAULT_PORT: u16 = 8090;
pub const DEFAULT_BACKEND_PORT: u16 = 18091;

/// The profile (if any) and the path it came from.
pub type LoadedProfile = (Option<Map<String, Value>>, Option<PathBuf>);

pub fn load_profile(path: Option<&str>, model: Option<&Path>) -> Result<LoadedProfile, String> {
    let mut candidates = Vec::new();
    if let Some(p) = path.filter(|p| !p.is_empty()) {
        candidates.push(crate::paths::expand_user(p));
    }
    if let Some(m) = model {
        if let Some(parent) = m.parent() {
            candidates.push(parent.join("profile.json"));
        }
    }
    for c in candidates {
        if c.is_file() {
            let text = std::fs::read_to_string(&c).map_err(|e| format!("cannot read profile {}: {e}", c.display()))?;
            let data: Value = serde_json::from_str(&text).map_err(|e| format!("cannot read profile {}: {e}", c.display()))?;
            return Ok((data.as_object().cloned(), Some(c)));
        }
    }
    Ok((None, None))
}

/// The llama-server command for a model: the profile's measured flags, or
/// conservative ones, on the given backend port.
pub fn build_command(
    profile: Option<&Map<String, Value>>,
    model: &Path,
    bin_dir: Option<&str>,
    backend_port: u16,
    context: Option<i64>,
) -> Result<(Vec<String>, PathBuf), String> {
    let server = find_binary(bin_dir, "llama-server").map_err(|e| e.to_string())?;
    let mut command: Vec<String> = profile
        .and_then(|p| p.get("result"))
        .and_then(|r| r.get("command"))
        .and_then(|c| c.as_array())
        .map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect())
        .unwrap_or_default();
    if command.is_empty() {
        let ctx = context.filter(|c| *c > 0).or_else(|| profile.and_then(library::profile_context)).unwrap_or(32768);
        command = [
            "llama-server",
            "-m",
            &model.to_string_lossy(),
            "-c",
            &ctx.to_string(),
            "-ngl",
            "99",
            "-fa",
            "on",
            "-ctk",
            "q8_0",
            "-ctv",
            "q8_0",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        if cfg!(target_os = "android") {
            command.extend(["-t".into(), crate::hardware::cpu_threads().to_string()]);
        }
    }
    let rest: Vec<String> = if command.first().map(|c| c.ends_with("llama-server") || c.ends_with("llama-server.exe")).unwrap_or(false) {
        command[1..].to_vec()
    } else {
        command
    };
    let mut command = vec![server.to_string_lossy().into_owned()];
    command.extend(library::strip_server_flags(&rest));
    match command.iter().position(|a| a == "-m") {
        Some(i) if i + 1 < command.len() => command[i + 1] = model.to_string_lossy().into_owned(),
        _ => command.extend(["-m".into(), model.to_string_lossy().into_owned()]),
    }
    command.extend(["--host".into(), "127.0.0.1".into(), "--port".into(), backend_port.to_string()]);
    Ok((command, server))
}

/// The first free TCP port at or after `start` on `host`.
pub fn free_port(host: &str, start: u16) -> Result<u16, String> {
    for port in start..start.saturating_add(50) {
        if std::net::TcpListener::bind((host, port)).is_ok() {
            return Ok(port);
        }
    }
    Err(format!("no free port near {start}"))
}

fn newest_complete(models_dir: &Path) -> Option<Value> {
    let mut entries: Vec<Value> = library::installed_models(models_dir).into_iter().filter(|m| m.b("complete")).collect();
    entries.sort_by(|a, b| (b.b("tuned"), b.f("mtime")).partial_cmp(&(a.b("tuned"), a.f("mtime"))).unwrap_or(std::cmp::Ordering::Equal));
    entries.into_iter().next()
}

/// The command `serve` would start, without registering or starting anything.
pub fn dry_run_command(
    model: Option<&str>,
    profile_path: Option<&str>,
    bin_dir: Option<&str>,
    backend_port: u16,
    context: Option<i64>,
    models_dir: &Path,
) -> Result<(Vec<String>, PathBuf, Option<PathBuf>), String> {
    let entry = match model {
        Some(m) => library::find(models_dir, m),
        None => newest_complete(models_dir),
    };
    if let Some(entry) = entry {
        let model_path = PathBuf::from(entry.s("model_path"));
        // The entry already names its profile (None when there is none, or a
        // stale one from another file); never fall back to the folder's profile.json.
        let pp = profile_path.map(String::from).or_else(|| entry.opt("profile_path"));
        let (profile, used) = load_profile(pp.as_deref(), None)?;
        let (mut command, _) = build_command(profile.as_ref(), &model_path, bin_dir, backend_port, context)?;
        if let Some(mm) = entry.opt("mmproj") {
            command.extend(["--mmproj".into(), mm]);
        }
        command.extend(["--alias".into(), entry.s("id")]);
        return Ok((command, model_path, used));
    }
    let model_path = match model {
        Some(m) => PathBuf::from(local::resolve_model_path(m).map_err(|e| e.0)?),
        None => PathBuf::from(
            local::resolve_model_path(&local::default_weights().to_string_lossy())
                .map_err(|_| format!("no model found; run `flagtune install` or put one in {}", local::default_weights().display()))?,
        ),
    };
    let (profile, used) = load_profile(profile_path, Some(&model_path))?;
    let (command, _) = build_command(profile.as_ref(), &model_path, bin_dir, backend_port, context)?;
    Ok((command, model_path, used))
}

/// The library entry `serve` preloads: an id, a path (linked on first use) or the newest.
pub fn pick_entry(models_dir: &Path, model: Option<&str>, profile_path: Option<&str>) -> Result<Option<Value>, String> {
    if let Some(m) = model {
        if let Some(e) = library::find(models_dir, m) {
            return Ok(Some(e));
        }
        let first = crate::paths::resolve(Path::new(&local::resolve_model_path(m).map_err(|e| e.0)?));
        if let Some(owner) = library::owner_of(models_dir, &first) {
            return Ok(Some(owner));
        }
        let sibling = first.parent().map(|p| p.join("profile.json")).filter(|p| p.is_file());
        let profile = profile_path.map(String::from).or_else(|| sibling.map(|p| p.to_string_lossy().into_owned()));
        let entry = library::register_local(models_dir, &first.to_string_lossy(), "", profile.as_deref()).map_err(|e| e.to_string())?;
        println!("linked:   {} -> {} (the file stays where it is)", entry.s("id"), first.display());
        return Ok(Some(entry));
    }
    if let Some(e) = newest_complete(models_dir) {
        return Ok(Some(e));
    }
    let Ok(first) = local::resolve_model_path(&local::default_weights().to_string_lossy()) else { return Ok(None) };
    Ok(library::register_local(models_dir, &first, "", None).ok())
}

pub struct ServeArgs {
    pub model: Option<String>,
    pub profile: Option<String>,
    pub host: String,
    pub port: u16,
    pub context: Option<i64>,
    pub dry_run: bool,
}

/// One command for a harness: preload a model and serve /v1 (plus the web app).
pub fn run(cfg: Config, a: ServeArgs) -> Result<i32, String> {
    if a.dry_run {
        let (command, model_path, used) = dry_run_command(
            a.model.as_deref(),
            a.profile.as_deref(),
            cfg.llama_bin.as_deref(),
            cfg.backend_port,
            a.context,
            &cfg.models_dir,
        )?;
        println!("model:    {}", model_path.display());
        println!(
            "profile:  {}",
            used.map(|p| p.display().to_string()).unwrap_or_else(|| "none (conservative flags; `flagtune tune` makes one)".into())
        );
        println!("backend:  {}", command.join(" "));
        return Ok(0);
    }
    let mut entry = pick_entry(&cfg.models_dir, a.model.as_deref(), a.profile.as_deref())?;
    if let (Some(e), Some(ctx)) = (entry.as_mut(), a.context) {
        if !e.b("tuned") {
            e["context"] = Value::from(ctx);
        }
    }
    match &entry {
        None => println!("no model yet: open the web UI to install one, or `flagtune import FILE.gguf`"),
        Some(e) => println!(
            "model:    {}{}",
            e.s("id"),
            if e.b("tuned") {
                String::new()
            } else {
                format!(" (not tuned: conservative flags; `flagtune tune {}` measures it)", e.s("id"))
            }
        ),
    }
    app::run_server(cfg, &a.host, a.port, entry)
}
