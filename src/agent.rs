//! The chat's agent mode: Pi (<https://pi.dev>) in RPC mode, pointed at
//! flagtune's own gateway.
//!
//! Each agent conversation is one `pi --mode rpc` child that reads JSON
//! commands on stdin and writes JSONL events on stdout. flagtune turns those
//! events into a small stable stream (`text`, `reasoning`, `tool_started`,
//! `tool_progress`, `tool_finished`, `notice`, `error`, `done`) that the page
//! reads as SSE from `/api/agent/sessions/<id>/events`.
//!
//! Defaults are chosen for small local models and for safety:
//!
//! - its own config folder (`<data dir>/pi/agent`): the user's Pi settings,
//!   credentials, extensions, skills and MCP servers are never loaded;
//! - one provider, `flagtune`, that is this gateway and nothing else;
//! - four tools: read, bash, edit, write (PowerShell instead of bash on
//!   Windows without Git Bash);
//! - no session files, no startup network calls;
//! - a sandbox where the whole disk is read-only except the workspace folder,
//!   Pi's config and the temp folders: bubblewrap on Linux, Seatbelt
//!   (`sandbox-exec`) on macOS. Windows has no sandbox that needs no setup, so
//!   there Pi runs as the user, and the page says so.

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::path::{Component, Path, PathBuf};
use std::process::{Child, ChildStdin, Stdio};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use crate::{paths, procs, settings};

/// The npm package flagtune installs when `pi` is missing.
/// The Pi release flagtune downloads: tested with this RPC protocol. Bump it
/// together with the hashes (the release's `SHA256SUMS`).
pub const PI_VERSION: &str = "1.8.0";
const PI_REPO: &str = "earendil-works/pi";
const PI_ASSETS: &[(&str, &str, &str, &str)] = &[
    ("linux", "x86_64", "pi-linux-x64.tar.gz", "acb943e33e71fe6f4db786f869724d3f43fa20dccac5d6b6b7e0d7461831a2f0"),
    ("linux", "aarch64", "pi-linux-arm64.tar.gz", "028f26cc2d025091b994193660d5dc08ad50a71b4ec14928661ae3c9ab6e2f9e"),
    ("macos", "aarch64", "pi-darwin-arm64.tar.gz", "d5e34f47eea56ec0aad6ef1a3bebb7256dc33392cae5b642f51a35a8443604c4"),
    ("macos", "x86_64", "pi-darwin-x64.tar.gz", "54f3bfabcac202c0787aa80e5948798e4d35afeed8e492dab8e11e1cad21eccb"),
    ("windows", "x86_64", "pi-windows-x64.zip", "0281e77aa0f6f0c7d7dbdc06dd1506595641fc33668bade8ab5e319d686ed879"),
    ("windows", "aarch64", "pi-windows-arm64.zip", "d7360bf2c005df7c263385b7de5673f3cdc0cf3ec82aa4f19715f3ab8631f44c"),
];

/// Pi's self-contained build for this OS and CPU (no Node.js needed): (file, sha256).
pub fn asset() -> Option<(&'static str, &'static str)> {
    PI_ASSETS.iter().find(|a| a.0 == std::env::consts::OS && a.1 == std::env::consts::ARCH).map(|a| (a.2, a.3))
}
const MAX_SESSIONS: usize = 3;
const PREVIEW_CHARS: usize = 6000;

/// The events of one session, numbered from 1, with a condvar for readers.
#[derive(Default)]
struct Log {
    events: Vec<(u64, Value)>,
    busy: bool,
    alive: bool,
}

pub struct Session {
    pub id: String,
    pub model: String,
    pub sandboxed: bool,
    child: Mutex<Child>,
    stdin: Mutex<ChildStdin>,
    log: Mutex<Log>,
    cond: Condvar,
    created: Instant,
}

impl Session {
    fn push(&self, mut ev: Value) {
        let mut g = self.log.lock().unwrap();
        let id = g.events.last().map(|e| e.0).unwrap_or(0) + 1;
        if ev.get("type").and_then(|t| t.as_str()) == Some("done") {
            g.busy = false;
        }
        ev["id"] = json!(id);
        g.events.push((id, ev));
        // Keep memory bounded: a long session keeps its last 4096 events.
        if g.events.len() > 4096 {
            let n = g.events.len() - 4096;
            g.events.drain(..n);
        }
        drop(g);
        self.cond.notify_all();
    }

    fn send(&self, cmd: Value) -> Result<(), String> {
        let mut s = self.stdin.lock().unwrap();
        let line = serde_json::to_string(&cmd).map_err(|e| e.to_string())? + "\n";
        s.write_all(line.as_bytes()).and_then(|_| s.flush()).map_err(|e| format!("o agente fechou: {e}"))
    }

    fn last_id(&self) -> u64 {
        self.log.lock().unwrap().events.last().map(|e| e.0).unwrap_or(0)
    }

    /// Events after `after`, waiting up to `wait` for the first one.
    /// Returns them and whether the session can still produce more.
    pub fn next(&self, after: u64, wait: Duration) -> (Vec<Value>, bool) {
        let mut g = self.log.lock().unwrap();
        let deadline = Instant::now() + wait;
        loop {
            let out: Vec<Value> = g.events.iter().filter(|e| e.0 > after).map(|e| e.1.clone()).collect();
            if !out.is_empty() || !g.alive {
                return (out, g.alive);
            }
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return (out, true);
            }
            g = self.cond.wait_timeout(g, left).unwrap().0;
        }
    }

    fn kill(&self) {
        let _ = self.send(json!({"type": "abort"}));
        let mut c = self.child.lock().unwrap();
        procs::terminate(&mut c, Duration::from_secs(5));
    }
}

pub struct Agent {
    gateway: Mutex<String>,
    api_key: String,
    sessions: Mutex<HashMap<String, Arc<Session>>>,
    error: Mutex<String>,
    seq: Mutex<u64>,
}

/// Where flagtune installs its own copy of Pi.
pub fn install_dir() -> PathBuf {
    paths::state_dir().join("pi")
}

fn own_bin() -> PathBuf {
    install_dir().join(PI_VERSION).join(paths::exe_name("pi"))
}

/// The `pi` binary: the first of the app setting, `FLAGTUNE_PI`, flagtune's
/// own copy and PATH that accepts the arguments a session passes
/// (`--mode rpc --version` prints Pi's version). A candidate that does not
/// (a broken shim, `mise` itself, a wrapper that is not Pi) is skipped instead
/// of being advertised and then failing every session.
pub fn find_pi() -> Option<PathBuf> {
    let set = settings::load().get("pi_bin").and_then(|v| v.as_str()).map(String::from).filter(|s| !s.trim().is_empty());
    let env = std::env::var("FLAGTUNE_PI").ok().filter(|s| !s.trim().is_empty());
    let mut cands: Vec<PathBuf> = [set, env].into_iter().flatten().map(|c| paths::expand_user(&c)).collect();
    cands.push(own_bin());
    cands.extend(paths::which("pi"));
    first_usable(&cands)
}

/// The first candidate that is a file and runs as Pi. Results are cached by
/// path and mtime: `status()` is polled every few seconds.
fn first_usable(cands: &[PathBuf]) -> Option<PathBuf> {
    static SEEN: Mutex<Option<HashMap<PathBuf, (f64, bool)>>> = Mutex::new(None);
    cands.iter().filter(|p| p.is_file()).find_map(|p| {
        let mtime = paths::mtime(p);
        if let Some((m, ok)) = SEEN.lock().unwrap().get_or_insert_with(HashMap::new).get(p) {
            if *m == mtime {
                return ok.then(|| p.clone());
            }
        }
        let ok = looks_like_version(&run_pi(p, &["--mode", "rpc", "--version"]));
        SEEN.lock().unwrap().get_or_insert_with(HashMap::new).insert(p.clone(), (mtime, ok));
        ok.then(|| p.clone())
    })
}

/// `pi --version` prints a version (`1.8.0`, `pi 1.8.0`); a usage text or an
/// error does not count.
fn looks_like_version(out: &str) -> bool {
    let first = out.lines().next().unwrap_or("").trim();
    !first.is_empty()
        && first.len() < 64
        && first.split_whitespace().any(|w| {
            let w = w.trim_start_matches('v');
            let parts: Vec<&str> = w.split('.').collect();
            parts.len() >= 2 && parts.iter().take(2).all(|p| !p.is_empty() && p.chars().all(|c| c.is_ascii_digit()))
        })
}

/// The folder the agent works in: the app setting, or flagtune's own.
pub fn workspace() -> PathBuf {
    settings::load()
        .get("agent_dir")
        .and_then(|v| v.as_str())
        .filter(|s| !s.trim().is_empty())
        .map(paths::expand_user)
        .unwrap_or_else(|| paths::state_dir().join("workspace"))
}

/// The OS sandbox for Pi on this machine: bubblewrap on Linux, Seatbelt
/// (`sandbox-exec`) on macOS. Windows has none that needs no setup.
pub fn sandbox() -> Option<PathBuf> {
    if cfg!(target_os = "linux") {
        paths::which("bwrap")
    } else if cfg!(target_os = "macos") {
        let p = PathBuf::from("/usr/bin/sandbox-exec");
        p.is_file().then_some(p)
    } else {
        None
    }
}

/// Git Bash (or another bash) on Windows, which Pi's `bash` tool needs.
fn windows_bash() -> bool {
    let pf = |k: &str| std::env::var(k).ok().map(|d| PathBuf::from(d).join("Git").join("bin").join("bash.exe"));
    [pf("ProgramFiles"), pf("ProgramFiles(x86)")].into_iter().flatten().any(|p| p.is_file()) || paths::which("bash").is_some()
}

/// The four tools: read, edit, write and a shell. On Windows without Git
/// Bash the shell is PowerShell.
pub fn tools() -> &'static str {
    if cfg!(windows) && !windows_bash() {
        "read,powershell,edit,write"
    } else {
        "read,bash,edit,write"
    }
}

/// The command that starts Pi. On Unix that is the path exactly as found:
/// a symlink or a multiplexing shim (mise, asdf, Homebrew) decides what to
/// run from argv[0], so resolving it would run `mise --mode rpc` instead of
/// Pi. On Windows npm's `pi.cmd` shim is resolved to `node <cli.js>` when the
/// package is beside it, so no cmd.exe sits between flagtune and Pi.
fn launch(bin: &Path) -> Vec<String> {
    let is_shim = bin.extension().map(|e| e.eq_ignore_ascii_case("cmd") || e.eq_ignore_ascii_case("bat")).unwrap_or(false);
    if !is_shim && !cfg!(windows) {
        return vec![paths::absolute(bin).to_string_lossy().into_owned()];
    }
    let real = plain(&std::fs::canonicalize(bin).unwrap_or_else(|_| bin.to_path_buf()));
    if is_shim {
        let dir = real.parent().unwrap_or(Path::new("."));
        // npm global prefix (shim next to node_modules) or a local .bin.
        let roots = [dir.join("node_modules"), dir.parent().map(|p| p.to_path_buf()).unwrap_or_default()];
        for root in roots {
            let pkg = root.join("@earendil-works").join("pi-coding-agent");
            let Some(meta) = std::fs::read_to_string(pkg.join("package.json")).ok().and_then(|t| serde_json::from_str::<Value>(&t).ok())
            else {
                continue;
            };
            let rel = meta.pointer("/bin/pi").and_then(|v| v.as_str()).or_else(|| meta.get("bin").and_then(|v| v.as_str()));
            if let (Some(rel), Some(node)) = (rel, paths::which("node")) {
                let cli = pkg.join(rel);
                if cli.is_file() {
                    return vec![node.to_string_lossy().into_owned(), cli.to_string_lossy().into_owned()];
                }
            }
        }
    }
    vec![real.to_string_lossy().into_owned()]
}

/// A canonical path without Windows' `\\?\` verbatim prefix, which some
/// programs (cmd.exe, older Node) do not accept.
fn plain(p: &Path) -> PathBuf {
    let s = p.to_string_lossy();
    match s.strip_prefix(r"\\?\") {
        Some(rest) if !rest.starts_with("UNC") => PathBuf::from(rest),
        _ => p.to_path_buf(),
    }
}

/// A Seatbelt profile: everything allowed except writing outside the
/// workspace, Pi's config and the temp folders.
fn seatbelt_profile(ws: &Path, adir: &Path) -> String {
    let canon = |p: &Path| {
        std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf()).to_string_lossy().replace('\\', "\\\\").replace('"', "\\\"")
    };
    format!(
        "(version 1)\n(allow default)\n(deny file-write*)\n(allow file-write*\n  (subpath \"{}\")\n  (subpath \"{}\")\n  (subpath \"/private/tmp\")\n  (subpath \"/private/var/folders\")\n  (literal \"/dev/null\")\n  (literal \"/dev/tty\")\n  (regex #\"^/dev/fd/\"))\n",
        canon(ws),
        canon(adir)
    )
}

/// Pi's config folder for flagtune: never the user's `~/.pi/agent`.
fn agent_dir() -> PathBuf {
    install_dir().join("agent")
}

/// One line that says what a tool call does, for the page.
fn summarize(name: &str, args: &Value) -> String {
    let s = |k: &str| args.get(k).and_then(|v| v.as_str()).unwrap_or("").to_string();
    let text = match name {
        "bash" | "powershell" => s("command"),
        "read" | "write" | "edit" => {
            let p = s("path");
            if p.is_empty() {
                s("file_path")
            } else {
                p
            }
        }
        _ => serde_json::to_string(args).unwrap_or_default(),
    };
    text.chars().take(300).collect()
}

/// The text parts of a tool result.
fn result_text(v: &Value) -> String {
    let parts: Vec<String> = v
        .get("content")
        .and_then(|c| c.as_array())
        .map(|a| a.iter().filter_map(|p| p.get("text").and_then(|t| t.as_str()).map(String::from)).collect())
        .unwrap_or_default();
    let t = parts.join("\n");
    if t.chars().count() > PREVIEW_CHARS {
        let head: String = t.chars().take(PREVIEW_CHARS).collect();
        format!("{head}\n…")
    } else {
        t
    }
}

/// Translate one Pi RPC record into page events.
fn translate(rec: &Value) -> Vec<Value> {
    let t = rec.get("type").and_then(|t| t.as_str()).unwrap_or("");
    match t {
        "message_update" => {
            let e = &rec["assistantMessageEvent"];
            match e.get("type").and_then(|t| t.as_str()).unwrap_or("") {
                "text_delta" => vec![json!({"type": "text", "text": e["delta"]})],
                "thinking_delta" => vec![json!({"type": "reasoning", "text": e["delta"]})],
                _ => vec![],
            }
        }
        "message_end" => {
            let m = &rec["message"];
            if m.get("role").and_then(|r| r.as_str()) == Some("assistant") && m.get("stopReason").and_then(|r| r.as_str()) == Some("error")
            {
                let msg = m.get("errorMessage").and_then(|x| x.as_str()).unwrap_or("the model answered with an error");
                vec![json!({"type": "error", "message": msg, "recoverable": false})]
            } else {
                vec![]
            }
        }
        "tool_execution_start" => {
            let name = rec["toolName"].as_str().unwrap_or("tool");
            vec![json!({"type": "tool_started", "call_id": rec["toolCallId"], "name": name, "summary": summarize(name, &rec["args"])})]
        }
        "tool_execution_update" => {
            let tail = result_text(&rec["partialResult"]);
            let tail: String = tail.chars().rev().take(2000).collect::<Vec<_>>().into_iter().rev().collect();
            vec![json!({"type": "tool_progress", "call_id": rec["toolCallId"], "tail": tail})]
        }
        "tool_execution_end" => vec![json!({
            "type": "tool_finished", "call_id": rec["toolCallId"], "name": rec["toolName"],
            "is_error": rec["isError"].as_bool().unwrap_or(false), "duration_ms": rec["durationMs"],
            "preview": result_text(&rec["result"]),
        })],
        "auto_retry_start" => {
            vec![json!({"type": "notice", "message": format!("retrying: {}", rec["errorMessage"].as_str().unwrap_or(""))})]
        }
        "compaction_start" => vec![json!({"type": "notice", "message": "summarizing the conversation to fit the context…"})],
        "agent_settled" => {
            vec![json!({"type": "done", "status": if rec["aborted"].as_bool().unwrap_or(false) { "Cancelled" } else { "Done" }})]
        }
        "response" if rec["success"] == false => {
            let msg = rec["error"].as_str().unwrap_or("comando recusado").to_string();
            let mut out = vec![json!({"type": "error", "message": msg, "recoverable": false})];
            if rec["command"] == "prompt" {
                out.push(json!({"type": "done", "status": "Error"}));
            }
            out
        }
        "response" if rec["command"] == "prompt" && rec.pointer("/data/disposition").and_then(|d| d.as_str()) == Some("handled") => {
            vec![json!({"type": "done", "status": "Done"})]
        }
        _ => vec![],
    }
}

impl Agent {
    pub fn new(api_key: String) -> Agent {
        Agent {
            gateway: Mutex::new(String::new()),
            api_key,
            sessions: Mutex::new(HashMap::new()),
            error: Mutex::new(String::new()),
            seq: Mutex::new(0),
        }
    }

    /// The gateway base (`http://host:port`) Pi should call.
    pub fn set_gateway(&self, addr: std::net::SocketAddr) {
        let host = if addr.ip().is_unspecified() { "127.0.0.1".to_string() } else { addr.ip().to_string() };
        let host = if host.contains(':') { format!("[{host}]") } else { host };
        *self.gateway.lock().unwrap() = format!("http://{host}:{}", addr.port());
    }

    pub fn status(&self) -> Value {
        let bin = find_pi();
        let live = self.sessions.lock().unwrap().values().filter(|s| s.log.lock().unwrap().alive).count();
        json!({
            "engine": "pi",
            "available": bin.is_some(),
            "bin": bin.map(|b| b.to_string_lossy().into_owned()),
            "can_install": asset().is_some(),
            "workspace": workspace().to_string_lossy(),
            "sandboxed": sandbox().is_some(),
            "tools": tools(),
            "sessions": live,
            "error": *self.error.lock().unwrap(),
        })
    }

    pub fn stop(&self) {
        let all: Vec<Arc<Session>> = self.sessions.lock().unwrap().drain().map(|(_, s)| s).collect();
        for s in all {
            s.kill();
        }
    }

    pub fn get(&self, id: &str) -> Option<Arc<Session>> {
        self.sessions.lock().unwrap().get(id).cloned()
    }

    /// Point Pi at the gateway: one provider, one model.
    fn write_models(&self, model: &str, context: i64) -> Result<(), String> {
        let gateway = self.gateway.lock().unwrap().clone();
        if gateway.is_empty() {
            return Err("the flagtune gateway has no address yet".into());
        }
        let ctx = if context > 0 { context } else { 32768 };
        let cfg = json!({
            "providers": {"flagtune": {
                "name": "flagtune",
                "baseUrl": format!("{gateway}/v1"),
                "api": "openai-completions",
                "apiKey": if self.api_key.is_empty() { "flagtune".to_string() } else { "$FLAGTUNE_API_KEY".to_string() },
                "authHeader": true,
                "compat": {"supportsReasoningEffort": false, "supportsStore": false, "maxTokensField": "max_tokens"},
                "models": [{"id": model, "name": model, "contextWindow": ctx, "maxTokens": (ctx / 4).clamp(2048, 16384),
                            "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0}}],
            }}
        });
        let dir = agent_dir();
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        std::fs::write(dir.join("models.json"), serde_json::to_string_pretty(&cfg).unwrap_or_default()).map_err(|e| e.to_string())
    }

    /// Start a Pi session for `model` in the current workspace.
    pub fn create_session(&self, model: &str, context: i64) -> Result<Value, (u16, String)> {
        let boxed = sandbox().is_some();
        let mut r = self.spawn(model, context, boxed);
        if let (true, Err(e)) = (boxed, &r) {
            // A sandbox that will not start (an old macOS, a locked-down
            // kernel) must not leave the agent unusable; the page says so,
            // and the log keeps why.
            if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(paths::log_dir().join("agent.log")) {
                let _ = writeln!(f, "sandbox did not start ({}); continuing without it", e.1);
            }
            r = self.spawn(model, context, false);
        }
        *self.error.lock().unwrap() = r.as_ref().err().map(|e| e.1.clone()).unwrap_or_default();
        let s = r?;
        let info = json!({"id": s.id, "model": s.model, "sandboxed": s.sandboxed, "root": workspace().to_string_lossy(), "tools": tools()});
        let mut map = self.sessions.lock().unwrap();
        map.retain(|_, v| v.log.lock().unwrap().alive);
        while map.len() >= MAX_SESSIONS {
            let oldest = map.values().min_by_key(|v| v.created).map(|v| v.id.clone()).unwrap();
            if let Some(old) = map.remove(&oldest) {
                std::thread::spawn(move || old.kill());
            }
        }
        map.insert(s.id.clone(), s);
        Ok(info)
    }

    fn spawn(&self, model: &str, context: i64, boxed: bool) -> Result<Arc<Session>, (u16, String)> {
        let bin = find_pi().ok_or((503, "Pi is not installed".to_string()))?;
        let cwd = workspace();
        std::fs::create_dir_all(&cwd).map_err(|e| (500, format!("cannot create the folder {}: {e}", cwd.display())))?;
        self.write_models(model, context).map_err(|e| (500, e))?;
        let adir = agent_dir();
        let mut pi_args: Vec<String> = vec![
            "--mode".into(),
            "rpc".into(),
            "--agent-dir".into(),
            adir.to_string_lossy().into_owned(),
            "--provider".into(),
            "flagtune".into(),
            "--model".into(),
            model.into(),
            "--tools".into(),
            tools().into(),
            "--no-session".into(),
            "--offline".into(),
            "--no-extensions".into(),
            "--no-skills".into(),
            "--no-prompt-templates".into(),
            "--no-themes".into(),
            "--no-mcp".into(),
        ];
        let mut argv: Vec<String> = Vec::new();
        let sb = if boxed { sandbox() } else { None };
        if let Some(sb) = &sb {
            if cfg!(target_os = "macos") {
                argv.extend([sb.to_string_lossy().into_owned(), "-p".into(), seatbelt_profile(&cwd, &adir)]);
            } else {
                // The whole disk read-only; the workspace, Pi's own config and
                // a private /tmp writable. The network stays (the gateway is on
                // it). No --die-with-parent: it fires when the HTTP thread that
                // spawned Pi ends, not when flagtune does.
                let ws = cwd.to_string_lossy().into_owned();
                let ad = adir.to_string_lossy().into_owned();
                argv.extend([sb.to_string_lossy().into_owned(), "--ro-bind".into(), "/".into(), "/".into()]);
                argv.extend(["--dev".into(), "/dev".into(), "--proc".into(), "/proc".into(), "--tmpfs".into(), "/tmp".into()]);
                // Pi itself (and node, for an npm copy) stays visible even when
                // it lives under /tmp, which the private /tmp would hide.
                for exe in launch(&bin) {
                    let mut top = Path::new(&exe).components();
                    if let (Some(Component::RootDir), Some(Component::Normal(t)), Some(Component::Normal(x))) =
                        (top.next(), top.next(), top.next())
                    {
                        if t == "tmp" {
                            let d = format!("/tmp/{}", x.to_string_lossy());
                            argv.extend(["--ro-bind".into(), d.clone(), d]);
                        }
                    }
                }
                // The writable binds go last so nothing read-only covers them.
                argv.extend(["--bind".into(), ws.clone(), ws.clone(), "--bind".into(), ad.clone(), ad]);
                argv.extend(["--chdir".into(), ws, "--new-session".into(), "--".into()]);
            }
        }
        argv.extend(launch(&bin));
        argv.append(&mut pi_args);
        let id = {
            let mut n = self.seq.lock().unwrap();
            *n += 1;
            format!("pi-{}-{}", paths::now_secs() as u64, *n)
        };
        let _ = std::fs::create_dir_all(paths::log_dir());
        let log_path = paths::log_dir().join("agent.log");
        // Appended, so a sandbox that failed keeps its reason next to the retry.
        let mut log = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&log_path)
            .map_err(|e| (500, format!("cannot create the log: {e}")))?;
        let _ = writeln!(log, "--- {id}: {}", argv.join(" "));
        let mut c = procs::command(&argv[0]);
        c.args(&argv[1..]).current_dir(&cwd).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(log);
        c.env("PI_OFFLINE", "1").env("PI_CODING_AGENT_DIR", &adir);
        if !self.api_key.is_empty() {
            c.env("FLAGTUNE_API_KEY", &self.api_key);
        }
        procs::new_group(&mut c);
        let mut child = c.spawn().map_err(|e| (500, format!("cannot start Pi: {e}")))?;
        let stdin = child.stdin.take().ok_or((500, "no stdin".to_string()))?;
        let stdout = child.stdout.take().ok_or((500, "no stdout".to_string()))?;
        let s = Arc::new(Session {
            id,
            model: model.into(),
            sandboxed: sb.is_some(),
            child: Mutex::new(child),
            stdin: Mutex::new(stdin),
            log: Mutex::new(Log { alive: true, ..Default::default() }),
            cond: Condvar::new(),
            created: Instant::now(),
        });
        let (ready_tx, ready_rx) = std::sync::mpsc::channel::<Result<(), String>>();
        let reader = s.clone();
        std::thread::Builder::new()
            .name("flagtune-pi".into())
            .spawn(move || {
                let mut ready = Some(ready_tx);
                for line in BufReader::new(stdout).split(b'\n').map_while(Result::ok) {
                    let Ok(rec) = serde_json::from_slice::<Value>(&line) else { continue };
                    if rec["type"] == "response" && rec["id"] == "flagtune-init" {
                        if let Some(tx) = ready.take() {
                            let _ = tx.send(if rec["success"] == true {
                                Ok(())
                            } else {
                                Err(rec["error"].as_str().unwrap_or("?").to_string())
                            });
                        }
                        continue;
                    }
                    for ev in translate(&rec) {
                        reader.push(ev);
                    }
                }
                let was_busy = reader.log.lock().unwrap().busy;
                if was_busy {
                    reader.push(json!({"type": "error", "message": "the agent exited in the middle of the answer", "recoverable": false}));
                    reader.push(json!({"type": "done", "status": "Error"}));
                }
                reader.log.lock().unwrap().alive = false;
                reader.cond.notify_all();
                if let Some(tx) = ready.take() {
                    let _ = tx.send(Err("Pi closed while starting".into()));
                }
            })
            .map_err(|e| (500, e.to_string()))?;
        let tail = |why: String| -> (u16, String) {
            let t = std::fs::read_to_string(&log_path).unwrap_or_default();
            let lines: Vec<&str> = t.lines().filter(|l| !l.trim().is_empty()).collect();
            let t = lines[lines.len().saturating_sub(4)..].join(" · ");
            (503, if t.is_empty() { why } else { format!("{why}: {t}") })
        };
        if let Err(e) = s.send(json!({"id": "flagtune-init", "type": "get_state"})) {
            s.kill();
            return Err(tail(e));
        }
        match ready_rx.recv_timeout(Duration::from_secs(45)) {
            Ok(Ok(())) => Ok(s),
            Ok(Err(e)) => {
                s.kill();
                Err(tail(e))
            }
            Err(_) => {
                s.kill();
                Err(tail("Pi did not answer".into()))
            }
        }
    }

    /// Send one prompt; returns the event id the turn's events start after.
    pub fn turn(&self, id: &str, prompt: &str) -> Result<Value, (u16, String)> {
        let s =
            self.get(id).filter(|s| s.log.lock().unwrap().alive).ok_or((404, "the agent session ended; start a new one".to_string()))?;
        {
            let mut g = s.log.lock().unwrap();
            if g.busy {
                return Err((409, "the agent is still working; wait or stop it".into()));
            }
            g.busy = true;
        }
        let after = s.last_id();
        if let Err(e) = s.send(json!({"type": "prompt", "message": prompt})) {
            s.log.lock().unwrap().busy = false;
            return Err((404, e));
        }
        Ok(json!({"session_id": id, "after": after}))
    }

    pub fn cancel(&self, id: &str) -> Result<Value, (u16, String)> {
        let s = self.get(id).ok_or((404, "unknown session".to_string()))?;
        let busy = s.log.lock().unwrap().busy;
        if busy {
            s.send(json!({"type": "abort"})).map_err(|e| (404, e))?;
        }
        Ok(json!({"session_id": id, "cancelled": busy}))
    }
}

/// Download Pi's own build for this machine (checked against its SHA-256),
/// unpack it into `install_dir()/<version>` and check that it runs.
pub fn install(
    progress: &mut crate::install::Progress,
    on_stage: &mut dyn FnMut(&str),
    cancel: Option<&std::sync::atomic::AtomicBool>,
) -> Result<PathBuf, crate::install::InstallError> {
    use crate::install::{fail, RemoteFile};
    let bin = own_bin();
    if bin.is_file() {
        return Ok(bin);
    }
    let Some((name, sha)) = asset() else {
        return fail(format!("Pi has no build for {} {}", std::env::consts::OS, std::env::consts::ARCH));
    };
    let io = |e: std::io::Error| crate::install::InstallError::Failed(format!("instalando o Pi: {e}"));
    let root = install_dir();
    let url = format!("{}/{PI_REPO}/releases/download/v{PI_VERSION}/{name}", crate::llama::download_base());
    let remote = RemoteFile { path: name.to_string(), size: 0, sha256: sha.to_string() };
    let archive = crate::install::download_url(&url, &remote, &root.join("downloads").join(name), progress, cancel)?;
    on_stage("extracting");
    let dir = root.join(PI_VERSION);
    let partial = root.join(format!("{PI_VERSION}.partial"));
    if partial.exists() {
        std::fs::remove_dir_all(&partial).map_err(io)?;
    }
    crate::llama::extract(&archive, &partial)?;
    if !partial.join(paths::exe_name("pi")).is_file() {
        let _ = std::fs::remove_dir_all(&partial);
        return fail("the Pi archive has no pi executable");
    }
    if dir.exists() {
        std::fs::remove_dir_all(&dir).map_err(io)?;
    }
    std::fs::rename(&partial, &dir).map_err(io)?;
    on_stage("verifying");
    if version(&bin).is_empty() {
        // Not runnable: remove it so `find_pi` does not pick it up; the archive stays for a retry.
        let _ = std::fs::remove_dir_all(&dir);
        return fail(format!("Pi was installed but did not run ({})", bin.display()));
    }
    let _ = std::fs::remove_file(&archive);
    let _ = std::fs::remove_dir(root.join("downloads"));
    Ok(bin)
}

/// The Pi version, run exactly the way a session starts it ("" if it does not run).
pub fn version(bin: &Path) -> String {
    run_pi(bin, &["--version"])
}

/// Run Pi the way a session launches it; its stdout, or "" on failure.
fn run_pi(bin: &Path, args: &[&str]) -> String {
    let argv = launch(bin);
    let argv: Vec<&str> = argv.iter().map(String::as_str).chain(args.iter().copied()).collect();
    procs::run_capture(&argv, Duration::from_secs(20)).unwrap_or_default().trim().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_output_is_recognised() {
        assert!(looks_like_version("1.8.0"));
        assert!(looks_like_version("pi 0.70.2\n"));
        assert!(looks_like_version("v1.2"));
        assert!(!looks_like_version(""));
        assert!(!looks_like_version("Usage: mise [OPTIONS] [TASK] [COMMAND]"));
        assert!(!looks_like_version("error: unexpected argument '--mode' found"));
    }

    /// A mise-style shim: one program that decides what to be from argv[0].
    /// Resolving the symlink (as flagtune used to) turns `pi --mode rpc`
    /// into `mise --mode rpc`, which fails; the path as found works.
    #[cfg(unix)]
    #[test]
    fn a_multiplexing_shim_keeps_its_name() {
        use std::os::unix::fs::{symlink, PermissionsExt};
        let d = tempfile::tempdir().unwrap();
        let real = d.path().join("mise");
        std::fs::write(
            &real,
            "#!/bin/sh\ncase \"$(basename \"$0\")\" in\n  pi) for a; do [ \"$a\" = --version ] && echo 1.8.0; done; exit 0;;\n  *) [ \"$1\" = --version ] && { echo '2026.11.8 linux-x64'; exit 0; }\n     echo \"error: unexpected argument '$1' found\" >&2; exit 2;;\nesac\n",
        )
        .unwrap();
        std::fs::set_permissions(&real, std::fs::Permissions::from_mode(0o755)).unwrap();
        let shims = d.path().join("shims");
        std::fs::create_dir(&shims).unwrap();
        let shim = shims.join("pi");
        symlink(&real, &shim).unwrap();

        // The way it is launched now: argv[0] stays `pi`.
        assert_eq!(launch(&shim), [shim.to_string_lossy().into_owned()]);
        assert_eq!(version(&shim), "1.8.0");
        assert!(looks_like_version(&run_pi(&shim, &["--mode", "rpc", "--version"])));
        // The old way, canonicalized: argv[0] becomes `mise` and `--mode rpc` is rejected.
        let resolved = std::fs::canonicalize(&shim).unwrap();
        let old = procs::run_capture(&[&resolved.to_string_lossy(), "--mode", "rpc", "--version"], Duration::from_secs(5));
        assert_eq!(old, None, "the resolved shim must fail, or this test proves nothing");
        // `mise` itself answers a bare --version with a version, so validation probes with the session's flags.
        assert!(looks_like_version(&version(&resolved)));
        assert_eq!(first_usable(&[resolved.clone(), shim.clone()]), Some(shim.clone()));
        // Validation: a candidate that does not answer as Pi is skipped for the next one.
        let broken = d.path().join("not-pi");
        symlink(&real, &broken).unwrap();
        assert_eq!(first_usable(&[broken.clone(), d.path().join("missing"), shim.clone()]), Some(shim.clone()));
        assert_eq!(first_usable(&[broken]), None);
    }

    #[test]
    fn every_pi_build_is_pinned_by_hash() {
        for (os, arch, name, sha) in PI_ASSETS {
            assert!(name.starts_with("pi-") && (name.ends_with(".tar.gz") || name.ends_with(".zip")), "{os} {arch}");
            assert!(sha.len() == 64 && sha.chars().all(|c| c.is_ascii_hexdigit()), "{name}");
        }
        if cfg!(any(target_os = "linux", target_os = "macos", windows)) && cfg!(any(target_arch = "x86_64", target_arch = "aarch64")) {
            assert!(asset().is_some());
        }
    }

    #[test]
    fn gateway_uses_loopback_for_unspecified_binds() {
        let a = Agent::new(String::new());
        a.set_gateway("0.0.0.0:8090".parse().unwrap());
        assert_eq!(*a.gateway.lock().unwrap(), "http://127.0.0.1:8090");
        a.set_gateway("100.64.1.2:8090".parse().unwrap());
        assert_eq!(*a.gateway.lock().unwrap(), "http://100.64.1.2:8090");
    }

    #[test]
    fn unknown_sessions_are_404() {
        let a = Agent::new(String::new());
        assert_eq!(a.turn("nope", "hi").unwrap_err().0, 404);
    }

    #[test]
    fn npm_shims_resolve_to_node_and_the_cli() {
        let dir = tempfile::tempdir().unwrap();
        let pkg = dir.path().join("node_modules").join("@earendil-works").join("pi-coding-agent");
        std::fs::create_dir_all(pkg.join("dist")).unwrap();
        std::fs::write(pkg.join("package.json"), r#"{"bin":{"pi":"dist/cli.js"}}"#).unwrap();
        std::fs::write(pkg.join("dist").join("cli.js"), "").unwrap();
        let shim = dir.path().join("pi.cmd");
        std::fs::write(&shim, "@echo off").unwrap();
        let argv = launch(&shim);
        if paths::which("node").is_some() {
            assert_eq!(argv.len(), 2);
            assert!(argv[1].ends_with("cli.js"));
        } else {
            assert!(argv[0].ends_with("pi.cmd"));
        }
        assert_eq!(plain(Path::new(r"\\?\C:\x\pi.cmd")), PathBuf::from(r"C:\x\pi.cmd"));
    }

    #[test]
    fn seatbelt_allows_writes_only_in_the_workspace() {
        let p = seatbelt_profile(Path::new("/Users/me/ws"), Path::new("/Users/me/pi"));
        assert!(p.contains("(deny file-write*)"));
        assert!(p.contains("(subpath \"/Users/me/ws\")"));
    }

    #[test]
    fn pi_events_become_page_events() {
        let text = translate(&json!({"type":"message_update","assistantMessageEvent":{"type":"text_delta","contentIndex":0,"delta":"oi"}}));
        assert_eq!(text, vec![json!({"type":"text","text":"oi"})]);
        let start = translate(&json!({"type":"tool_execution_start","toolCallId":"c1","toolName":"bash","args":{"command":"ls -la"}}));
        assert_eq!(start[0]["summary"], "ls -la");
        let end = translate(&json!({"type":"tool_execution_end","toolCallId":"c1","toolName":"bash","isError":false,"durationMs":12,
            "result":{"content":[{"type":"text","text":"a\nb"}]}}));
        assert_eq!(end[0]["preview"], "a\nb");
        assert_eq!(translate(&json!({"type":"agent_settled","aborted":true}))[0]["status"], "Cancelled");
        let bad = translate(&json!({"type":"response","command":"prompt","success":false,"error":"x"}));
        assert_eq!(bad.len(), 2);
    }
}
