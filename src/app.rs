//! The app behind the web UI and the desktop window: hardware -> one model ->
//! install -> tune -> llama-server -> chat.
//!
//! One process serves the page, a small JSON/SSE API and the OpenAI-compatible
//! /v1 surface (see `web.rs`). Long work (downloads, tuning, model loads) runs
//! in background threads; HTTP requests never block on it.

use std::collections::VecDeque;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use regex::Regex;
use serde_json::{json, Map, Value};

use crate::catalog::{self, Model};
use crate::engine::find_binary;
use crate::hardware::{self, Hardware};
use crate::install::{self, InstallError, RemoteFile};
use crate::library::{self, EntryExt, LibraryError};
use crate::llama;
use crate::paths;
use crate::presets;
use crate::procs;
use crate::serve;

pub const TERMINAL: [&str; 3] = ["done", "error", "cancelled"];

#[derive(Debug, Clone)]
pub struct Config {
    pub llama_bin: Option<String>,
    pub vram_mib: i64,
    pub ram_mib: i64,
    pub models_dir: PathBuf,
    pub backend_port: u16,
    pub preset: String,
    pub max_seconds: i64,
    pub startup_timeout: u64,
    pub catalog: Option<String>,
    /// When set, /v1 needs "Authorization: Bearer <key>".
    pub api_key: String,
    /// Headless: only /v1 and /health, no web UI or /api.
    pub api_only: bool,
    /// A /v1 request naming an installed model loads it.
    pub autoload: bool,
    pub scan_dirs: Vec<String>,
    /// Running inside the desktop window (enables desktop-only affordances).
    pub desktop: bool,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            llama_bin: None,
            vram_mib: 0,
            ram_mib: 0,
            models_dir: paths::models_dir(),
            backend_port: serve::DEFAULT_BACKEND_PORT,
            preset: "balanced".into(),
            max_seconds: 300,
            startup_timeout: 300,
            catalog: None,
            api_key: String::new(),
            api_only: false,
            autoload: true,
            scan_dirs: Vec::new(),
            desktop: false,
        }
    }
}

// --------------------------------------------------------------------------
// errors -> actionable pt-BR text

fn oom_re() -> Regex {
    Regex::new(
        r"(?i)out of memory|cudaMalloc failed|failed to allocate|unable to allocate|ErrorOutOfDeviceMemory|insufficient memory|std::bad_alloc",
    )
    .unwrap()
}

/// Turn a raw error into one sentence a beginner can act on.
pub fn explain(error: &str) -> String {
    let low = error.to_lowercase();
    let s = if low.contains("llama-bench") || (low.contains("llama-server") && low.contains("could not find")) {
        "llama.cpp (the engine that runs the model) is not installed yet. flagtune downloads the right build \
         for your GPU by itself: click Install llama.cpp (or run `flagtune llama`). Already have one? \
         Choose its folder here in the app."
    } else if low.contains("did not see the gpu") {
        "The downloaded llama.cpp did not find the GPU. Update the graphics driver and try again, \
         or choose the folder of your own llama.cpp."
    } else if low.contains("llama.cpp releases") {
        "Could not reach GitHub to download llama.cpp. Check the internet connection and try again."
    } else if low.contains("nothing in the catalog fits") {
        "No catalog model fits this machine with room left for the system (flagtune keeps 3 to 4 GB \
         of RAM for the OS). Use your own GGUF in Models → Bring your own, or run `flagtune local`."
    } else if low.contains("http error 404") {
        "Hugging Face answered 404: the repository or file no longer exists. Update flagtune or choose another model."
    } else if low.contains("http error 401") || low.contains("http error 403") {
        "The repository is gated (401/403). Accept the license on Hugging Face or choose another model."
    } else if low.contains("http error 416") {
        "The partial file did not match the remote one. Try again; it is downloaded from the start."
    } else if low.contains("sha256 mismatch") || (low.contains("expected") && low.contains("bytes")) {
        "The downloaded file does not match Hugging Face (size/SHA) and was removed. Try again; that file downloads again."
    } else if low.contains("no space") || low.contains("not enough disk space") || low.contains("os error 28") {
        "The disk is full. Free some space and click Try again: the download continues where it stopped."
    } else if oom_re().is_match(error) || low.contains("out of memory") {
        "The GPU ran out of memory. Close other programs that use the GPU (another model server, for example) and try again."
    } else if low.contains("urlopen error") || low.contains("cannot list") || low.contains("timed out") {
        "No connection to Hugging Face. Check the internet connection and try again; the download continues."
    } else {
        "See the log below."
    };
    s.to_string()
}

pub fn fit_label(status: &str) -> (&'static str, &'static str) {
    match status {
        "full" => ("full GPU", "Fits entirely on the GPU"),
        "partial" => ("offload", "GPU + RAM: part of the model stays in system memory"),
        "cpu" => ("CPU", "Runs on the processor only (slower)"),
        _ => ("tight", "Very tight: may use swap"),
    }
}

fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

// --------------------------------------------------------------------------
// the one running llama-server

#[derive(Default)]
struct RunnerState {
    proc: Option<Arc<Mutex<Child>>>,
    state: String,
    model: Option<Value>,
    command: Vec<String>,
    port: u16,
    error: String,
    hint: String,
    log_path: String,
    started: f64,
    generation: u64,
    last_model_id: Option<String>,
}

/// Owns at most one llama-server, started from a tuned profile.
pub struct Runner {
    cfg: Config,
    st: Mutex<RunnerState>,
}

fn tail_file(path: &str, n: usize) -> String {
    if path.is_empty() {
        return String::new();
    }
    let Ok(bytes) = std::fs::read(path) else { return String::new() };
    let text = String::from_utf8_lossy(&bytes);
    let lines: Vec<&str> = text.lines().collect();
    lines[lines.len().saturating_sub(n)..].join("\n")
}

impl Runner {
    pub fn new(cfg: Config) -> Self {
        Runner { cfg, st: Mutex::new(RunnerState { state: "idle".into(), ..Default::default() }) }
    }

    pub fn status(&self) -> Value {
        let mut s = self.st.lock().unwrap();
        if s.state == "running" {
            let exited = s.proc.as_ref().and_then(|p| p.lock().unwrap().try_wait().ok().flatten());
            if let Some(code) = exited {
                s.state = "error".into();
                s.error = format!("llama-server exited (code {})", code.code().map(|c| c.to_string()).unwrap_or_else(|| "?".into()));
                s.hint = explain(&tail_file(&s.log_path, 12));
            }
        }
        let m = s.model.clone().unwrap_or(Value::Null);
        json!({
            "state": s.state,
            "model_id": m.get("id").cloned().unwrap_or(Value::Null),
            "name": m.get("name").cloned().unwrap_or(Value::Null),
            "served_name": m.opt("id").unwrap_or_else(|| "local-model".into()),
            "quant": m.get("quant").cloned().unwrap_or(Value::Null),
            "context": m.get("context").cloned().unwrap_or(Value::Null),
            "tuned": m.b("tuned"),
            "profile_path": m.get("profile_path").cloned().unwrap_or(Value::Null),
            "command": s.command,
            "port": s.port,
            "error": s.error,
            "hint": s.hint,
            "log_path": s.log_path,
            "log_tail": if s.state == "starting" || s.state == "error" { tail_file(&s.log_path, 15) } else { String::new() },
            "uptime_s": if s.state == "running" { (paths::now_secs() - s.started) as i64 } else { 0 },
        })
    }

    pub fn port(&self) -> u16 {
        self.st.lock().unwrap().port
    }

    /// The model id clients use: the library folder name.
    pub fn served_name(&self) -> String {
        self.st.lock().unwrap().model.as_ref().and_then(|m| m.opt("id")).unwrap_or_else(|| "local-model".into())
    }

    pub fn command(&self) -> Vec<String> {
        self.st.lock().unwrap().command.clone()
    }

    pub fn last_model_id(&self) -> Option<String> {
        self.st.lock().unwrap().last_model_id.clone()
    }

    pub fn running(&self) -> bool {
        self.status()["state"] == "running"
    }

    fn fail(s: &mut RunnerState, error: String, hint: String) -> bool {
        s.state = "error".into();
        s.error = error;
        s.hint = hint;
        false
    }

    fn stop_locked(s: &mut RunnerState) {
        if let Some(p) = s.proc.take() {
            let mut child = p.lock().unwrap();
            procs::terminate(&mut child, Duration::from_secs(8));
        }
    }

    /// Blocking: stop whatever runs, launch this model, wait for /health.
    pub fn start(&self, model: &Value) -> bool {
        let (gen, port, proc, alias) = {
            let mut s = self.st.lock().unwrap();
            Self::stop_locked(&mut s);
            s.generation += 1;
            s.model = Some(model.clone());
            s.state = "starting".into();
            s.error.clear();
            s.hint.clear();
            s.command.clear();
            if !model.b("complete") || model.opt("model_path").is_none() {
                return Self::fail(&mut s, "this model's download is incomplete".into(), "Click Resume to finish the download.".into());
            }
            let profile = model.opt("profile_path").and_then(|p| library::read_json(Path::new(&p)));
            let port = match serve::free_port("127.0.0.1", self.cfg.backend_port) {
                Ok(p) => p,
                Err(e) => return Self::fail(&mut s, e.clone(), explain(&e)),
            };
            let ctx = if profile.is_none() { Some(model.i("context")).filter(|c| *c > 0) } else { None };
            let mut command =
                match serve::build_command(profile.as_ref(), Path::new(&model.s("model_path")), self.cfg.llama_bin.as_deref(), port, ctx) {
                    Ok((c, _)) => c,
                    Err(e) => return Self::fail(&mut s, e.clone(), explain(&e)),
                };
            if let Some(mm) = model.opt("mmproj") {
                if !command.iter().any(|a| a == "--mmproj") {
                    command.extend(["--mmproj".into(), mm]);
                }
            }
            if !command.iter().any(|a| a == "--alias" || a == "-a") {
                command.extend(["--alias".into(), model.s("id")]);
            }
            let alias =
                command.iter().position(|a| a == "--alias" || a == "-a").and_then(|i| command.get(i + 1)).cloned().unwrap_or_default();
            s.port = port;
            s.command = command.clone();
            s.last_model_id = Some(model.s("id"));
            let log_dir = paths::log_dir();
            let _ = std::fs::create_dir_all(&log_dir);
            let log_path = log_dir.join(format!("ui-{}-{}.log", model.s("id"), paths::now_secs() as u64));
            s.log_path = log_path.to_string_lossy().into_owned();
            let log = match std::fs::File::create(&log_path) {
                Ok(f) => f,
                Err(e) => return Self::fail(&mut s, format!("cannot create the log: {e}"), explain(&e.to_string())),
            };
            let log2 = log.try_clone().ok();
            let mut c = procs::command(&command[0]);
            c.args(&command[1..]).stdin(Stdio::null()).stdout(log);
            if let Some(l2) = log2 {
                c.stderr(l2);
            }
            procs::new_group(&mut c);
            let child = match c.spawn() {
                Ok(ch) => ch,
                Err(e) => return Self::fail(&mut s, format!("cannot start llama-server: {e}"), explain(&e.to_string())),
            };
            let proc = Arc::new(Mutex::new(child));
            s.proc = Some(proc.clone());
            (s.generation, port, proc, alias)
        };
        let ready = wait_health(port, self.cfg.startup_timeout, &proc, &alias);
        let mut s = self.st.lock().unwrap();
        if gen != s.generation {
            return false; // stopped or replaced while loading
        }
        if let Err(why) = ready {
            let code = proc.lock().unwrap().try_wait().ok().flatten().and_then(|c| c.code());
            let tail = tail_file(&s.log_path, 12);
            Self::stop_locked(&mut s);
            s.state = "error".into();
            s.error = why.unwrap_or_else(|| {
                format!("llama-server did not become ready (code {})", code.map(|c| c.to_string()).unwrap_or_else(|| "None".into()))
            });
            s.hint = explain(&tail);
            return false;
        }
        s.state = "running".into();
        s.started = paths::now_secs();
        true
    }

    pub fn stop(&self) {
        let mut s = self.st.lock().unwrap();
        s.generation += 1;
        Self::stop_locked(&mut s);
        s.state = "idle".into();
        s.error.clear();
        s.hint.clear();
        s.model = None;
        s.command.clear();
        s.port = 0;
    }
}

/// The model ids a llama-server on `port` reports (`/v1/models`), if it answers.
pub fn backend_models(port: u16) -> Option<Vec<String>> {
    let agent = ureq::AgentBuilder::new().timeout(Duration::from_secs(3)).build();
    let v: Value = agent.get(&format!("http://127.0.0.1:{port}/v1/models")).call().ok()?.into_json().ok()?;
    Some(v["data"].as_array()?.iter().filter_map(|m| m["id"].as_str().map(String::from)).collect())
}

/// Wait for our llama-server to answer /health. Err(None) when it exited or
/// timed out; Err(Some(why)) when the port answers as a different model,
/// i.e. another server took the port between the free-port check and our bind.
fn wait_health(port: u16, timeout: u64, proc: &Arc<Mutex<Child>>, alias: &str) -> Result<(), Option<String>> {
    let deadline = Instant::now() + Duration::from_secs(timeout);
    while Instant::now() < deadline {
        if let Ok(Some(_)) = proc.lock().unwrap().try_wait() {
            return Err(None);
        }
        if crate::context::health_ok(port, Duration::from_secs(2), 500) {
            if let Ok(Some(_)) = proc.lock().unwrap().try_wait() {
                return Err(None);
            }
            return match backend_models(port) {
                Some(ids) if !ids.is_empty() && !ids.iter().any(|i| i == alias) => {
                    Err(Some(format!("port {port} is answered by another server ({}); is another llama-server running?", ids.join(", "))))
                }
                _ => Ok(()),
            };
        }
        std::thread::sleep(Duration::from_secs(1));
    }
    Err(None)
}

// --------------------------------------------------------------------------
// tune progress

/// Turn `flagtune tune` stdout into structured progress for the UI.
pub struct TuneTracker {
    pub data: Map<String, Value>,
    pub in_report: bool,
    re: TuneRes,
}

struct TuneRes {
    probe: Regex,
    fits: Regex,
    arrow: Regex,
    preload: Regex,
    screen: Regex,
    confirm: Regex,
    measure: Regex,
    reject: Regex,
    validate: Regex,
    report: Regex,
    best: Regex,
    decode: Regex,
    stopped: Regex,
    ctx_ok: Regex,
    ctx_bad: Regex,
    spec: Regex,
    spec_speed: Regex,
    spec_kept: Regex,
}

fn flag_map(label: &str) -> Value {
    let mut m = Map::new();
    for part in label.split_whitespace() {
        if let Some((k, v)) = part.split_once('=') {
            m.insert(k.into(), json!(v));
        }
    }
    Value::Object(m)
}

fn f(c: &regex::Captures, i: usize) -> Option<f64> {
    c.get(i).and_then(|m| m.as_str().parse().ok())
}

impl Default for TuneTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl TuneTracker {
    pub fn new() -> Self {
        let r = |p: &str| Regex::new(p).unwrap();
        TuneTracker {
            data: json!({
                "phase": "starting", "seen": [], "step": 0, "total": 0, "current": "",
                "best": null, "rows": [], "probes": [], "context": null, "validated": null, "stopped": "",
                "spec_rows": [], "spec": null,
            })
            .as_object()
            .unwrap()
            .clone(),
            in_report: false,
            re: TuneRes {
                probe: r(r"^probe\s+ncmoe=(\d+)\s+ub=(\d+)"),
                fits: r(r"^\s+-> fits, (\d+) MiB free \(([\d.]+)s\)"),
                arrow: r(r"^\s+-> (.*)"),
                preload: r(r"^preload\s+(.+)"),
                screen: r(r"^screen (\d+)/(\d+)\s+(.+)"),
                confirm: r(r"^confirm\s+(.+)"),
                measure: r(r"^\s+-> tg ([\d.]+)(?: ± ([\d.]+))?\s+pp ([\d.]+)"),
                reject: r(r"^\s+rejected: (.*)"),
                validate: r(r"^validate context (\d+)"),
                report: r(r"^flagtune \d+\.\d+"),
                best: r(r"^best\s+(\S.*)"),
                decode: r(r"^\s+decode\s+([\d.]+)(?: ± ([\d.]+))? tok/s\s+prefill\s+([\d.]+)"),
                stopped: r(r"^\s+stopped: (.*)"),
                ctx_ok: r(r"^context\s+(\d+) validated in ([\d.]+)s, (\d+) MiB"),
                ctx_bad: r(r"^context\s+NOT validated \((.*)\)"),
                spec: r(r"^spec\s+(\S+)$"),
                spec_speed: r(r"^\s+-> code ([\d.]+)\s+prose ([\d.]+) tok/s"),
                spec_kept: r(r"^spec: (?:(\S+) kept|no speculative)"),
            },
        }
    }

    fn phase(&mut self, p: &str) {
        self.data.insert("phase".into(), json!(p));
        let seen = self.data.get_mut("seen").unwrap().as_array_mut().unwrap();
        if !seen.iter().any(|s| s == p) {
            seen.push(json!(p));
        }
    }

    fn rows(&mut self) -> &mut Vec<Value> {
        self.data.get_mut("rows").unwrap().as_array_mut().unwrap()
    }

    fn rebest(&mut self) {
        let rows: Vec<Value> = self.data["rows"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|r| r["ok"] == true && r.get("tg").map(|t| !t.is_null()).unwrap_or(false))
            .cloned()
            .collect();
        let confirmed: Vec<&Value> = rows.iter().filter(|r| r["stage"] == "confirm").collect();
        let pool: Vec<&Value> = if confirmed.is_empty() { rows.iter().collect() } else { confirmed };
        let top = pool.into_iter().fold(None::<&Value>, |acc, r| match acc {
            Some(a) if a["tg"].as_f64().unwrap_or(0.0) >= r["tg"].as_f64().unwrap_or(0.0) => Some(a),
            _ => Some(r),
        });
        if let Some(top) = top {
            let label = top.s("label");
            self.data.insert(
                "best".into(),
                json!({"flags": label, "flag_map": flag_map(&label), "tg": top["tg"], "tg_std": top.get("tg_std").cloned().unwrap_or(Value::Null),
                       "pp": top["pp"], "stage": top["stage"], "final": false}),
            );
        }
    }

    fn last_open(&self, key: &str) -> bool {
        self.data[key].as_array().and_then(|a| a.last()).map(|r| r["ok"].is_null()).unwrap_or(false)
    }

    /// Feed one line; true when the snapshot changed.
    pub fn feed(&mut self, line: &str) -> bool {
        let line = line.trim_end_matches(['\n', '\r']);
        if self.in_report {
            if let Some(c) = self.re.best.captures(line) {
                let label = c[1].trim().to_string();
                let mut best = self.data["best"].as_object().cloned().unwrap_or_default();
                best.insert("flags".into(), json!(label));
                best.insert("flag_map".into(), flag_map(&label));
                best.insert("final".into(), json!(true));
                self.data.insert("best".into(), Value::Object(best));
                return true;
            }
            if let Some(c) = self.re.decode.captures(line) {
                if let Some(best) = self.data.get_mut("best").and_then(|b| b.as_object_mut()) {
                    best.insert("tg".into(), json!(f(&c, 1)));
                    best.insert("tg_std".into(), json!(f(&c, 2)));
                    best.insert("pp".into(), json!(f(&c, 3)));
                    return true;
                }
            }
            if let Some(c) = self.re.stopped.captures(line) {
                self.data.insert("stopped".into(), json!(c[1].trim()));
                return true;
            }
            if let Some(c) = self.re.ctx_ok.captures(line) {
                self.data.insert("context".into(), json!(c[1].parse::<i64>().unwrap_or(0)));
                self.data.insert("validated".into(), json!(true));
                self.data.insert("validated_free_mib".into(), json!(c[3].parse::<i64>().unwrap_or(0)));
                return true;
            }
            if let Some(c) = self.re.ctx_bad.captures(line) {
                self.data.insert("validated".into(), json!(false));
                self.data.insert("validation_error".into(), json!(&c[1]));
                return true;
            }
            return false;
        }
        if self.re.report.is_match(line) {
            self.in_report = true;
            self.phase("report");
            self.data.insert("current".into(), json!(""));
            return true;
        }
        if let Some(c) = self.re.probe.captures(line) {
            self.phase("placement");
            self.data.insert("current".into(), json!(format!("ncmoe={} ub={}", &c[1], &c[2])));
            let row = json!({"ncmoe": c[1].parse::<i64>().unwrap_or(0), "ubatch": c[2].parse::<i64>().unwrap_or(0), "ok": null});
            self.data.get_mut("probes").unwrap().as_array_mut().unwrap().push(row);
            return true;
        }
        if self.data["phase"] == "placement" && self.last_open("probes") {
            let fits = self.re.fits.captures(line).map(|c| (c[1].parse::<i64>().unwrap_or(0), f(&c, 2)));
            let arrow = self.re.arrow.captures(line).map(|c| c[1].trim().to_string());
            let last = self.data.get_mut("probes").unwrap().as_array_mut().unwrap().last_mut().unwrap();
            if let Some((free, load)) = fits {
                last["ok"] = json!(true);
                last["free_mib"] = json!(free);
                last["load_s"] = json!(load);
                return true;
            }
            if let Some(err) = arrow {
                last["ok"] = json!(false);
                last["error"] = json!(err);
                return true;
            }
        }
        if let Some(c) = self.re.preload.captures(line) {
            self.phase("screen");
            self.data.insert("current".into(), json!(c[1].trim()));
            return true;
        }
        if let Some(c) = self.re.screen.captures(line) {
            self.phase("screen");
            self.data.insert("step".into(), json!(c[1].parse::<i64>().unwrap_or(0)));
            self.data.insert("total".into(), json!(c[2].parse::<i64>().unwrap_or(0)));
            let cur = c[3].trim().to_string();
            self.data.insert("current".into(), json!(cur));
            self.rows().push(json!({"stage": "screen", "label": cur, "ok": null}));
            return true;
        }
        if let Some(c) = self.re.confirm.captures(line) {
            if self.data["phase"] != "confirm" {
                self.data.insert("step".into(), json!(0));
                self.data.insert("total".into(), json!(2));
            }
            self.phase("confirm");
            let step = self.data["step"].as_i64().unwrap_or(0) + 1;
            let total = self.data["total"].as_i64().unwrap_or(0).max(step);
            self.data.insert("step".into(), json!(step));
            self.data.insert("total".into(), json!(total));
            let cur = c[1].trim().to_string();
            self.data.insert("current".into(), json!(cur));
            self.rows().push(json!({"stage": "confirm", "label": cur, "ok": null}));
            return true;
        }
        if self.last_open("rows") {
            if let Some(c) = self.re.measure.captures(line) {
                let last = self.rows().last_mut().unwrap();
                last["ok"] = json!(true);
                last["tg"] = json!(f(&c, 1));
                last["tg_std"] = json!(f(&c, 2));
                last["pp"] = json!(f(&c, 3));
                self.rebest();
                return true;
            }
            if let Some(c) = self.re.reject.captures(line) {
                let err = c[1].trim().to_string();
                let last = self.rows().last_mut().unwrap();
                last["ok"] = json!(false);
                last["error"] = json!(err);
                return true;
            }
        }
        if let Some(c) = self.re.spec.captures(line) {
            self.phase("spec");
            self.data.insert("current".into(), json!(&c[1]));
            self.data.get_mut("spec_rows").unwrap().as_array_mut().unwrap().push(json!({"name": &c[1], "ok": null}));
            return true;
        }
        if self.data["phase"] == "spec" && self.last_open("spec_rows") {
            let speed = self.re.spec_speed.captures(line).map(|c| (f(&c, 1), f(&c, 2)));
            let reject = self.re.reject.captures(line).map(|c| c[1].trim().to_string());
            let last = self.data.get_mut("spec_rows").unwrap().as_array_mut().unwrap().last_mut().unwrap();
            if let Some((code, prose)) = speed {
                last["ok"] = json!(true);
                last["code"] = json!(code);
                last["prose"] = json!(prose);
                return true;
            }
            if let Some(err) = reject {
                last["ok"] = json!(false);
                last["error"] = json!(err);
                return true;
            }
        }
        if let Some(c) = self.re.spec_kept.captures(line) {
            self.phase("spec");
            self.data.insert("spec".into(), json!(c.get(1).map(|m| m.as_str()).unwrap_or("none")));
            return true;
        }
        if let Some(c) = self.re.validate.captures(line) {
            self.phase("validate");
            self.data.insert("context".into(), json!(c[1].parse::<i64>().unwrap_or(0)));
            self.data.insert("current".into(), json!(format!("context {}", &c[1])));
            return true;
        }
        if line.starts_with("context validated by placement probe") {
            self.phase("validate");
            self.data.insert("validated".into(), json!(true));
            return true;
        }
        if line.contains("context not validated") {
            self.data.insert("validated".into(), json!(false));
            return true;
        }
        false
    }

    pub fn snapshot(&self) -> Value {
        let mut snap = self.data.clone();
        let rows = snap["rows"].as_array().cloned().unwrap_or_default();
        snap.insert("rows".into(), json!(rows[rows.len().saturating_sub(24)..].to_vec()));
        Value::Object(snap)
    }
}

// --------------------------------------------------------------------------
// jobs

pub struct JobInner {
    pub data: Map<String, Value>,
    pub version: u64,
    pub log: VecDeque<String>,
}

pub struct Job {
    pub id: String,
    pub kind: String,
    pub options: Value,
    pub inner: Mutex<JobInner>,
    pub cond: Condvar,
    pub cancel: AtomicBool,
    pub pid: Mutex<Option<u32>>,
}

static JOB_IDS: AtomicU64 = AtomicU64::new(1);

fn rand_hex(n: usize) -> String {
    use std::hash::{BuildHasher, Hasher};
    let mut h = std::collections::hash_map::RandomState::new().build_hasher();
    h.write_u128(std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0));
    format!("{:016x}", h.finish())[..n].to_string()
}

impl Job {
    pub fn new(kind: &str, options: Value) -> Job {
        let id = format!("{}-{}", JOB_IDS.fetch_add(1, Ordering::SeqCst), rand_hex(6));
        let data = json!({
            "id": id, "kind": kind, "stage": "queued", "message": "", "error": "", "hint": "",
            "dry_run": options.b("dry_run"), "start": options.b("start"), "model": null, "files": [],
            "file": "", "file_index": 0, "file_count": 0, "bytes_done": 0, "bytes_total": 0, "percent": 0.0,
            "dest": "", "tune_command": [], "tune": null, "created": paths::now_secs(), "finished": null,
            "target": null, "options": options,
        });
        Job {
            id,
            kind: kind.into(),
            options,
            inner: Mutex::new(JobInner { data: data.as_object().unwrap().clone(), version: 0, log: VecDeque::new() }),
            cond: Condvar::new(),
            cancel: AtomicBool::new(false),
            pid: Mutex::new(None),
        }
    }

    pub fn update(&self, kw: Value) {
        let mut g = self.inner.lock().unwrap();
        if let Value::Object(m) = kw {
            let terminal = m.get("stage").and_then(|s| s.as_str()).map(|s| TERMINAL.contains(&s)).unwrap_or(false);
            for (k, v) in m {
                g.data.insert(k, v);
            }
            let total = g.data["bytes_total"].as_f64().unwrap_or(0.0);
            if total > 0.0 {
                let done = g.data["bytes_done"].as_f64().unwrap_or(0.0);
                g.data.insert("percent".into(), json!(round1((done * 100.0 / total).min(100.0))));
            }
            if terminal {
                g.data.insert("finished".into(), json!(paths::now_secs()));
            }
        }
        g.version += 1;
        self.cond.notify_all();
    }

    pub fn add_log(&self, line: &str) {
        let line = line.trim_end();
        if line.is_empty() {
            return;
        }
        let mut g = self.inner.lock().unwrap();
        g.log.push_back(line.to_string());
        while g.log.len() > 400 {
            g.log.pop_front();
        }
        g.version += 1;
        self.cond.notify_all();
    }

    pub fn get(&self, k: &str) -> Value {
        self.inner.lock().unwrap().data.get(k).cloned().unwrap_or(Value::Null)
    }

    pub fn stage(&self) -> String {
        self.get("stage").as_str().unwrap_or("").to_string()
    }

    pub fn terminal(&self) -> bool {
        TERMINAL.contains(&self.stage().as_str())
    }

    pub fn snapshot(&self, tail: usize) -> Value {
        let g = self.inner.lock().unwrap();
        let mut snap = g.data.clone();
        let log: Vec<&String> = g.log.iter().collect();
        snap.insert("log_tail".into(), json!(log[log.len().saturating_sub(tail)..].to_vec()));
        snap.insert("version".into(), json!(g.version));
        Value::Object(snap)
    }

    /// Wait for a version newer than `after` (or timeout); returns the current version.
    pub fn wait(&self, after: u64, timeout: Duration) -> u64 {
        let g = self.inner.lock().unwrap();
        let terminal = TERMINAL.contains(&g.data["stage"].as_str().unwrap_or(""));
        if g.version == after && !terminal {
            let (g, _) = self.cond.wait_timeout(g, timeout).unwrap();
            return g.version;
        }
        g.version
    }
}

#[derive(Debug)]
pub enum JobErr {
    Cancelled,
    Failed(String),
}

impl From<InstallError> for JobErr {
    fn from(e: InstallError) -> Self {
        match e {
            InstallError::Cancelled(_) => JobErr::Cancelled,
            InstallError::Failed(m) => JobErr::Failed(m),
        }
    }
}
impl From<LibraryError> for JobErr {
    fn from(e: LibraryError) -> Self {
        match e {
            LibraryError::Cancelled => JobErr::Cancelled,
            LibraryError::Failed(m) => JobErr::Failed(m),
        }
    }
}
impl From<String> for JobErr {
    fn from(e: String) -> Self {
        JobErr::Failed(e)
    }
}
impl From<std::io::Error> for JobErr {
    fn from(e: std::io::Error) -> Self {
        JobErr::Failed(e.to_string())
    }
}

type JobResult = Result<(), JobErr>;

/// Another job is running; holds its id.
pub struct Busy(pub String);

fn cancelled_text(kind: &str) -> &'static str {
    match kind {
        "install" | "hf" => "Cancelled. What was downloaded is kept; Resume continues where it stopped.",
        "tune" => "Tuning cancelled. The previous profile still applies.",
        "import" => "Cancelled. The original file was not touched.",
        "export" => "Cancelled. Nothing left the library.",
        "llama" => "Cancelled. What was downloaded is kept; trying again continues where it stopped.",
        "agent" => "Cancelled.",
        _ => "Cancelled.",
    }
}

/// The `flagtune tune` subprocess for a model (this same executable).
pub fn tune_command(
    tune_args: &[String],
    first: &Path,
    context: i64,
    preset: &str,
    max_seconds: i64,
    llama_bin: Option<&str>,
    profile: &Path,
) -> Vec<String> {
    let exe = std::env::current_exe().map(|p| p.to_string_lossy().into_owned()).unwrap_or_else(|_| "flagtune".into());
    let mut cmd = vec![exe, "tune".into(), first.to_string_lossy().into_owned(), "--preset".into(), preset.into()];
    if context > 0 {
        cmd.extend(["--context".into(), context.to_string()]);
    }
    cmd.extend(["--max-seconds".into(), max_seconds.to_string(), "--json".into(), profile.to_string_lossy().into_owned()]);
    if let Some(b) = llama_bin {
        cmd.extend(["--llama-bin".into(), b.into()]);
    }
    cmd.extend(tune_args.iter().cloned());
    cmd
}

/// The model file of a download (the first shard), never the projector.
pub fn main_file(files: &[RemoteFile]) -> &RemoteFile {
    files.iter().find(|f| !f.path.to_lowercase().contains("mmproj")).unwrap_or(&files[0])
}

pub fn repo_re() -> Regex {
    Regex::new(r"^[A-Za-z0-9][\w.-]*/[\w.-]+$").unwrap()
}

/// 'org/name', a huggingface.co URL or 'hf:org/name' -> 'org/name'.
pub fn normalize_repo(text: &str) -> Result<String, String> {
    let t = text.trim();
    let t = Regex::new(r"^(hf:|hf://|https?://(www\.)?huggingface\.co/)").unwrap().replace(t, "").to_string();
    let t = t.split('?').next().unwrap_or("").trim_matches('/').to_string();
    let parts: Vec<&str> = t.split('/').collect();
    let t = if parts.len() >= 2 { parts[..2].join("/") } else { t };
    if !repo_re().is_match(&t) {
        return Err("invalid repository: use owner/name, for example unsloth/Qwen3-8B-GGUF".into());
    }
    Ok(t)
}

struct Spec {
    repo: String,
    files: Vec<RemoteFile>,
    dest: PathBuf,
    profile: PathBuf,
    tcmd: Vec<String>,
    ident: String,
    manifest: Box<dyn Fn() -> std::io::Result<()> + Send>,
}

/// State shared by the HTTP handlers.
pub struct App {
    pub cfg: Config,
    pub runner: Runner,
    pub agent: crate::agent::Agent,
    jobs: Mutex<Vec<Arc<Job>>>,
    hw: Mutex<Option<(Hardware, Instant)>>,
    load_lock: Mutex<()>,
    scan_cache: Mutex<Option<(Instant, Value)>>,
    llama_plan_cache: Mutex<Option<(Instant, Value)>>,
}

impl App {
    pub fn new(cfg: Config) -> Arc<App> {
        Arc::new(App {
            runner: Runner::new(cfg.clone()),
            agent: crate::agent::Agent::new(cfg.api_key.clone()),
            cfg,
            jobs: Mutex::new(Vec::new()),
            hw: Mutex::new(None),
            load_lock: Mutex::new(()),
            scan_cache: Mutex::new(None),
            llama_plan_cache: Mutex::new(None),
        })
    }

    // --- hardware and recommendation

    pub fn hardware(&self, refresh: bool) -> Hardware {
        let mut g = self.hw.lock().unwrap();
        let stale = match &*g {
            None => true,
            Some((_, at)) => at.elapsed() > Duration::from_secs(20),
        };
        if refresh || stale {
            let disk = self.cfg.models_dir.clone();
            *g = Some((hardware::detect(self.cfg.vram_mib, Some(&disk)), Instant::now()));
        }
        g.as_ref().unwrap().0.clone()
    }

    pub fn budget(&self) -> (i64, i64, bool) {
        let hw = self.hardware(false);
        (
            if self.cfg.vram_mib > 0 { self.cfg.vram_mib } else { hw.vram_total_mib },
            if self.cfg.ram_mib > 0 { self.cfg.ram_mib } else { hw.ram_total_mib },
            hw.unified_memory,
        )
    }

    pub fn models(&self) -> Result<Vec<Model>, String> {
        catalog::load(self.cfg.catalog.as_deref())
    }

    pub fn plan(&self, model_id: Option<&str>, quant: Option<&str>, context: i64) -> Result<install::Plan, String> {
        let (vram, ram, unified) = self.budget();
        install::plan_install(&self.models()?, vram, ram, unified, model_id, quant, context, None, None).map_err(|e| e.to_string())
    }

    pub fn llama(&self) -> Value {
        let bench = find_binary(self.cfg.llama_bin.as_deref(), "llama-bench").ok();
        let server = find_binary(self.cfg.llama_bin.as_deref(), "llama-server").ok();
        let ok = bench.is_some() && server.is_some();
        let managed = server.as_ref().is_some_and(|p| p.starts_with(llama::root()));
        json!({
            "bench": bench.map(|p| p.to_string_lossy().into_owned()),
            "server": server.map(|p| p.to_string_lossy().into_owned()),
            "ok": ok,
            "hint": if ok { String::new() } else { explain("could not find llama-bench") },
            "configured": self.cfg.llama_bin.clone().or_else(crate::settings::llama_bin),
            "from_cli": self.cfg.llama_bin.is_some(),
            "can_install": self.cfg.llama_bin.is_none(),
            "managed": managed,
        })
    }

    pub fn recommendation(&self) -> Value {
        let plan = match self.plan(None, None, 0) {
            Ok(p) => p,
            Err(e) => return json!({"error": e}),
        };
        let (m, fit) = (&plan.model, &plan.fit);
        let (label, text) = fit_label(&fit.status);
        let dest = library::catalog_dest(&self.cfg.models_dir, &m.id, &plan.quant);
        let installed = library::installed_models(&self.cfg.models_dir)
            .into_iter()
            .find(|e| !e.b("custom") && e.s("catalog_id") == m.id && e.s("quant").eq_ignore_ascii_case(&plan.quant));
        let budget = plan.rung.as_ref().map(|r| {
            json!({"kind": plan.kind, "vram_gb": r.get("vram_gb").cloned().unwrap_or(Value::Null), "ram_gb": r.get("ram_gb").cloned().unwrap_or(Value::Null)})
        });
        json!({
            "id": m.id, "name": m.name, "repo": plan.repo, "quant": plan.quant,
            "download_gb": m.quant(&plan.quant), "context": plan.context, "native_ctx": m.native_ctx,
            "practical_ctx": m.practical_ctx, "max_ctx": fit.max_ctx, "license": m.license,
            "modalities": m.modalities, "moe": m.moe, "looped": m.looped(),
            "params_total_b": m.params_total_b, "params_active_b": m.params_active_b,
            "fit": fit.status, "fit_label": label, "fit_text": text,
            "host_gib": round1(fit.host_mib / 1024.0), "total_gib": round1(fit.total_mib / 1024.0),
            "reason": fit.reason, "evidence": m.evidence, "notes": m.notes,
            "tier": catalog::tier_name(m.tier("chat")), "budget": budget,
            "dest": dest.to_string_lossy(), "installed": installed,
        })
    }

    /// fit + grade for one catalog model/quant/context on this machine.
    pub fn grade_for(&self, model_id: &str, quant: &str, context: i64) -> Option<Value> {
        let models = self.models().ok()?;
        let m = models.iter().find(|m| m.id == model_id)?;
        if !m.has_quant(quant) {
            return None;
        }
        let (vram, ram, unified) = self.budget();
        let ctx = if context > 0 { context } else { catalog::DEFAULT_BROWSE_CONTEXT };
        let fit = catalog::fit_model(m, quant, vram, ram, ctx, unified, None);
        Some(json!({"grade": catalog::fit_grade(&fit, vram, ram, unified), "status": fit.status, "reason": fit.reason}))
    }

    pub fn browse(&self) -> Result<Value, String> {
        let (vram, ram, unified) = self.budget();
        let models = self.models()?;
        let data = catalog::browse(&models, vram, ram, unified, None)?;
        let mut out = Vec::new();
        for e in &data.entries {
            let m = &e.model;
            let quants: Vec<Value> = e
                .fits
                .iter()
                .map(|(q, fit, grade)| {
                    let (label, text) = fit_label(&fit.status);
                    json!({
                        "quant": q, "download_gb": m.quant(q), "context": fit.context, "status": fit.status,
                        "fit_label": label, "fit_text": text, "grade": grade,
                        "total_gib": round1(fit.total_mib / 1024.0), "host_gib": round1(fit.host_mib / 1024.0),
                        "headroom_gib": round1(fit.headroom_mib / 1024.0), "reason": fit.reason,
                    })
                })
                .collect();
            let mut badges = Vec::new();
            if e.recommended {
                badges.push("recommended");
            }
            match e.grade {
                "tight" => badges.push("tight"),
                "no" => badges.push("nofit"),
                _ => {}
            }
            badges.push(if m.moe { "moe" } else { "dense" });
            if m.looped() {
                badges.push("looped");
            }
            let manual = e.manual.as_ref();
            out.push(json!({
                "id": m.id, "name": m.name, "repo": m.repo, "badges": badges, "recommended": e.recommended,
                "grade": e.grade, "quant": e.quant, "context": e.context, "quants": quants, "moe": m.moe,
                "looped": m.looped(), "loop": m.loop_, "params_total_b": m.params_total_b,
                "params_active_b": m.params_active_b, "native_ctx": m.native_ctx, "practical_ctx": m.practical_ctx,
                "license": m.license, "modalities": m.modalities, "tier": catalog::tier_name(m.tier("chat")),
                "notes": m.notes, "evidence": m.evidence, "default_quant": m.default_quant,
                "manual_rank": manual.and_then(|x| x.get("rank")).cloned().unwrap_or(Value::Null),
                "manual_noted": manual.map(|x| x.b("noted")).unwrap_or(false),
                "manual_note": manual.and_then(|x| x.opt("note")).unwrap_or_default(),
                "installed": null,
            }));
        }
        // Installed state per catalog id.
        let installed = library::installed_models(&self.cfg.models_dir);
        for item in out.iter_mut() {
            if let Some(i) = installed.iter().find(|m| m.s("catalog_id") == item.s("id")) {
                item["installed"] = json!({
                    "id": i.s("id"), "quant": i.s("quant"), "complete": i.b("complete"), "tuned": i.b("tuned"),
                    "bytes_done": i.i("bytes_done"), "bytes_total": i.i("bytes_total"),
                });
            }
        }
        let manual = data.manual.as_ref().map(|m| {
            json!({"vram_gb": m.get("vram_gb").cloned().unwrap_or(Value::Null), "ram_gb": m.get("ram_gb").cloned().unwrap_or(Value::Null),
                   "note": m.get("note").cloned().unwrap_or(json!(""))})
        });
        Ok(json!({
            "models": out,
            "manual": manual,
            "budget": {"vram_mib": vram, "ram_mib": ram, "unified": unified},
            "thresholds": {
                "tight_vram_headroom_mib": catalog::TIGHT_VRAM_HEADROOM_MIB,
                "tight_host_share": catalog::TIGHT_HOST_SHARE,
                "tight_cpu_share": catalog::TIGHT_CPU_SHARE,
            },
        }))
    }

    pub fn state(&self) -> Value {
        let hw = self.hardware(false);
        let (vram, ram, unified) = self.budget();
        let active: Vec<Value> = self.jobs.lock().unwrap().iter().filter(|j| !j.terminal()).map(|j| j.snapshot(10)).collect();
        let mut hwj = hw.to_json();
        hwj["backend"] = json!(hw.backend);
        hwj["summary"] = json!(hw.summary());
        hwj["vram_budget_mib"] = json!(vram);
        hwj["ram_budget_mib"] = json!(ram);
        hwj["unified"] = json!(unified);
        hwj["has_gpu"] = json!(hw.has_gpu());
        json!({
            "hardware": hwj,
            "recommendation": self.recommendation(),
            "installed": self.library(),
            "running": self.runner.status(),
            "jobs": active,
            "llama": self.llama(),
            "agent": self.agent.status(),
            "models_dir": self.cfg.models_dir.to_string_lossy(),
            "api": {"key_required": !self.cfg.api_key.is_empty(), "autoload": self.cfg.autoload},
            "desktop": self.cfg.desktop,
            "version": crate::report::VERSION,
        })
    }

    pub fn library(&self) -> Vec<Value> {
        library::installed_models(&self.cfg.models_dir).into_iter().map(|m| self.graded(m)).collect()
    }

    pub fn graded(&self, mut entry: Value) -> Value {
        let mut g = None;
        if !entry.b("custom") {
            g = self.grade_for(&entry.s("catalog_id"), &entry.s("quant"), entry.i("context"));
        }
        if g.is_none() && entry.b("complete") {
            if let Some(mp) = entry.opt("model_path") {
                let (vram, ram, unified) = self.budget();
                g = library::custom_fit(&mp, vram, ram, unified, entry.i("context"));
            }
        }
        let g = g.unwrap_or(Value::Null);
        entry["grade"] = g.get("grade").cloned().unwrap_or(Value::Null);
        entry["fit_status"] = g.get("status").cloned().unwrap_or(Value::Null);
        entry
    }

    pub fn find_installed(&self, id: &str) -> Option<Value> {
        library::find(&self.cfg.models_dir, id)
    }

    fn job_on(&self, entry: &Value) -> Option<Arc<Job>> {
        self.jobs
            .lock()
            .unwrap()
            .iter()
            .find(|j| {
                !j.terminal()
                    && (j.get("target").as_str() == Some(&entry.s("id"))
                        || j.options.opt("model") == entry.opt("catalog_id") && j.options.opt("model").is_some())
            })
            .cloned()
    }

    /// Delete one library folder, stopping it first. Err((status, message)).
    pub fn uninstall_model(&self, id: &str) -> Result<Value, (u16, String)> {
        let entry = self.find_installed(id).ok_or((404, "model not installed".to_string()))?;
        if self.job_on(&entry).is_some() {
            return Err((409, "a job for this model is running".into()));
        }
        if self.runner.status()["model_id"].as_str() == Some(&entry.s("id")) {
            self.runner.stop();
        }
        library::remove(&self.cfg.models_dir, &entry.s("id")).map_err(|e| match e {
            library::RemoveError::NotInstalled(m) => (404, m),
            library::RemoveError::Invalid(_) => (409, "invalid model path".into()),
            library::RemoveError::Busy(m) => (409, m),
            library::RemoveError::Io(e) => (500, format!("cannot delete it: {e}")),
        })
    }

    // --- the gateway: which model answers a /v1 request

    /// An installed, complete model by id, file stem, catalog id or display name.
    pub fn resolve(&self, name: Option<&str>) -> Option<Value> {
        let mut n = name?.trim().to_string();
        if n.is_empty() {
            return None;
        }
        for prefix in ["flagtune/", "openai/", "local/"] {
            if n.to_lowercase().starts_with(prefix) {
                n = n[prefix.len()..].to_string();
            }
        }
        let low = n.to_lowercase();
        let entries: Vec<Value> = library::installed_models(&self.cfg.models_dir).into_iter().filter(|m| m.b("complete")).collect();
        let stem = |m: &Value| {
            m.opt("model_path").map(|p| Path::new(&p).file_stem().map(|s| s.to_string_lossy().to_lowercase()).unwrap_or_default())
        };
        let tests: [&dyn Fn(&Value) -> bool; 5] = [
            &|m| m.s("id") == n,
            &|m| m.s("id").to_lowercase() == low,
            &|m| stem(m).as_deref() == Some(low.as_str()),
            &|m| m.s("catalog_id").to_lowercase() == low,
            &|m| m.s("name").to_lowercase() == low,
        ];
        for t in tests {
            if let Some(hit) = entries.iter().find(|m| t(m)) {
                return Some(hit.clone());
            }
        }
        None
    }

    /// Last model started, else the newest tuned one, else the newest complete one.
    pub fn default_entry(&self) -> Option<Value> {
        let mut entries: Vec<Value> = library::installed_models(&self.cfg.models_dir).into_iter().filter(|m| m.b("complete")).collect();
        if let Some(last) = self.runner.last_model_id() {
            if let Some(e) = entries.iter().find(|m| m.s("id") == last) {
                return Some(e.clone());
            }
        }
        entries
            .sort_by(|a, b| (b.b("tuned"), b.f("mtime")).partial_cmp(&(a.b("tuned"), a.f("mtime"))).unwrap_or(std::cmp::Ordering::Equal));
        entries.into_iter().next()
    }

    /// A job that is measuring on (or loading into) the GPU right now.
    pub fn gpu_job(&self) -> Option<Arc<Job>> {
        self.jobs.lock().unwrap().iter().find(|j| !j.terminal() && matches!(j.stage().as_str(), "tuning" | "starting")).cloned()
    }

    /// Load this model unless it is already the one running; blocks until /health.
    pub fn ensure_running(&self, entry: &Value) -> bool {
        let _g = self.load_lock.lock().unwrap();
        let st = self.runner.status();
        let same = st["model_id"].as_str() == Some(&entry.s("id"));
        if same && st["state"] == "running" {
            return true;
        }
        if same && st["state"] == "starting" {
            let deadline = Instant::now() + Duration::from_secs(self.cfg.startup_timeout + 5);
            while Instant::now() < deadline && self.runner.status()["state"] == "starting" {
                std::thread::sleep(Duration::from_millis(200));
            }
            return self.runner.status()["state"] == "running";
        }
        self.runner.start(entry)
    }

    /// The entry that should answer, or (status, message).
    pub fn route_model(&self, name: Option<&str>) -> Result<Value, (u16, String)> {
        let st = self.runner.status();
        let running = st["state"] == "running";
        let running_id = st["model_id"].as_str().map(String::from);
        let entry = match self.resolve(name) {
            Some(e) => e,
            None => {
                if running {
                    let id = running_id.clone().unwrap_or_default();
                    return Ok(self.find_installed(&id).unwrap_or_else(|| json!({"id": id})));
                }
                if !self.cfg.autoload {
                    return Err((503, "no model is running; start one in the flagtune UI or with `flagtune serve`".into()));
                }
                self.default_entry().ok_or((503, "no model installed; open the flagtune UI or run `flagtune import`".to_string()))?
            }
        };
        if running && running_id.as_deref() == Some(&entry.s("id")) {
            return Ok(entry);
        }
        if !self.cfg.autoload {
            return Err((
                409,
                format!("model {} is not loaded ({} is); autoload is off", entry.s("id"), running_id.unwrap_or_else(|| "nothing".into())),
            ));
        }
        if let Some(busy) = self.gpu_job() {
            if busy.stage() == "tuning" {
                return Err((503, "flagtune is measuring flags on the GPU; try again in a few minutes".into()));
            }
        }
        if self.graded(entry.clone())["grade"] == "no" {
            return Err((409, format!("model {} does not fit this machine; start it from the UI to force it", entry.s("id"))));
        }
        if !self.ensure_running(&entry) {
            let st = self.runner.status();
            let err = st["error"].as_str().filter(|s| !s.is_empty()).unwrap_or("unknown error").to_string();
            return Err((502, format!("model {} failed to load: {}", entry.s("id"), err)));
        }
        Ok(entry)
    }

    // --- bring your own

    pub fn scan(&self, refresh: bool) -> Value {
        let mut g = self.scan_cache.lock().unwrap();
        let stale = match &*g {
            None => true,
            Some((at, _)) => at.elapsed() > Duration::from_secs(20),
        };
        if refresh || stale {
            let roots = library::default_scan_roots(&self.cfg.scan_dirs);
            let found = library::scan(&roots, Some(&self.cfg.models_dir), 6, 200);
            let shown: Vec<String> = roots.iter().filter(|r| r.is_dir()).map(|r| r.to_string_lossy().into_owned()).collect();
            *g = Some((Instant::now(), json!({"found": found, "roots": shown})));
        }
        g.as_ref().unwrap().1.clone()
    }

    pub fn forget_scan(&self) {
        *self.scan_cache.lock().unwrap() = None;
    }

    pub fn hf_choices(&self, repo: &str) -> Result<Value, String> {
        let tree = install::fetch_tree(repo).map_err(|e| e.to_string())?;
        let mut data = library::hf_groups(&tree);
        let (vram, ram, unified) = self.budget();
        for g in data["groups"].as_array_mut().unwrap() {
            let fit = library::rough_fit(g["size"].as_u64().unwrap_or(0), vram, ram, unified);
            g["fit"] = json!(fit);
            g["fit_label"] = json!(if fit == "no" { "does not fit" } else { fit_label(fit).0 });
            let files = g.list("files");
            g["installed"] = library::hf_entry_for(&self.cfg.models_dir, repo, &files).map(|p| p["id"].clone()).unwrap_or(Value::Null);
        }
        data["repo"] = json!(repo);
        Ok(data)
    }

    // --- jobs

    fn start_job(self: &Arc<Self>, kind: &str, options: Value, target: Option<String>) -> Result<Arc<Job>, Busy> {
        let job = {
            let mut jobs = self.jobs.lock().unwrap();
            if let Some(j) = jobs.iter().find(|j| !j.terminal()) {
                return Err(Busy(j.id.clone()));
            }
            let job = Arc::new(Job::new(kind, options));
            job.inner.lock().unwrap().data.insert("target".into(), json!(target));
            jobs.push(job.clone());
            // Keep the list bounded: finished jobs older than the last 50 go.
            let n = jobs.len();
            if n > 50 {
                jobs.drain(..n - 50);
            }
            job
        };
        let app = self.clone();
        let j = job.clone();
        std::thread::Builder::new()
            .name(format!("flagtune-{kind}-{}", job.id))
            .spawn(move || app.job_worker(&j))
            .expect("spawn job thread");
        Ok(job)
    }

    pub fn start_install(self: &Arc<Self>, options: Value) -> Result<Arc<Job>, Busy> {
        let kind = if options.opt("repo").map(|r| !r.is_empty()).unwrap_or(false) { "hf" } else { "install" };
        self.start_job(kind, options, None)
    }

    pub fn start_tune(self: &Arc<Self>, entry: &Value, mut options: Value) -> Result<Arc<Job>, Busy> {
        options["model_id"] = json!(entry.s("id"));
        self.start_job("tune", options, Some(entry.s("id")))
    }

    pub fn start_copy_import(self: &Arc<Self>, options: Value) -> Result<Arc<Job>, Busy> {
        self.start_job("import", options, None)
    }

    pub fn start_export(self: &Arc<Self>, entry: &Value, mut options: Value) -> Result<Arc<Job>, Busy> {
        options["model_id"] = json!(entry.s("id"));
        self.start_job("export", options, Some(entry.s("id")))
    }

    pub fn get_job(&self, id: &str) -> Option<Arc<Job>> {
        self.jobs.lock().unwrap().iter().find(|j| j.id == id).cloned()
    }

    pub fn active_jobs(&self) -> Vec<Arc<Job>> {
        self.jobs.lock().unwrap().iter().filter(|j| !j.terminal()).cloned().collect()
    }

    pub fn cancel_job(&self, job: &Job) {
        self.cancel_job_wait(job, false)
    }

    /// Set the cancel flag and stop the job's process group. With `wait`, block
    /// until the tune is gone (shutdown must not exit and orphan llama-bench).
    fn cancel_job_wait(&self, job: &Job, wait: bool) {
        job.cancel.store(true, Ordering::SeqCst);
        if let Some(pid) = *job.pid.lock().unwrap() {
            let kill = move || {
                procs::terminate_pid(pid);
                #[cfg(unix)]
                {
                    // Give it the grace period, then take the group down.
                    let deadline = Instant::now() + Duration::from_secs(8);
                    while Instant::now() < deadline && procs::alive(pid) {
                        std::thread::sleep(Duration::from_millis(100));
                    }
                    // The tune leads its own group (procs::new_group), so its pid is the
                    // group id even after the leader exits and llama-bench lingers.
                    unsafe {
                        if pid as libc::pid_t != libc::getpgid(0) {
                            libc::killpg(pid as libc::pid_t, libc::SIGKILL);
                        }
                    }
                }
            };
            if wait {
                kill();
            } else {
                std::thread::spawn(kill);
            }
        }
        if job.stage() == "starting" {
            self.runner.stop();
        }
    }

    fn job_worker(self: &Arc<Self>, job: &Arc<Job>) {
        let r = match job.kind.as_str() {
            "install" | "hf" => self.install_job(job),
            "llama" => self.llama_job(job),
            "agent" => self.agent_job(job),
            "tune" => self.retune(job),
            "import" => self.copy_import(job),
            "export" => self.export_job(job),
            other => Err(JobErr::Failed(format!("unknown job {other}"))),
        };
        match r {
            Ok(()) => {}
            Err(JobErr::Cancelled) => job.update(json!({"stage": "cancelled", "message": cancelled_text(&job.kind)})),
            Err(JobErr::Failed(msg)) => {
                job.add_log(&format!("error: {msg}"));
                job.update(json!({"stage": "error", "error": msg, "hint": explain(&msg)}));
            }
        }
    }

    fn check_cancel(job: &Job) -> JobResult {
        if job.cancel.load(Ordering::SeqCst) {
            return Err(JobErr::Cancelled);
        }
        Ok(())
    }

    /// A progress callback that tracks bytes and a smoothed speed.
    fn meter(job: &Arc<Job>, base: u64) -> impl FnMut(u64, Value) + '_ {
        let mut t = Instant::now();
        let mut b = base;
        let mut bps = 0.0f64;
        move |done: u64, extra: Value| {
            let dt = t.elapsed().as_secs_f64();
            if dt >= 2.0 {
                let inst = (done as f64 - b as f64) / dt;
                bps = if bps == 0.0 { inst } else { 0.6 * bps + 0.4 * inst };
                t = Instant::now();
                b = done;
            }
            let mut kw = json!({"bytes_done": done, "bps": bps.max(0.0).round()});
            if let Value::Object(m) = extra {
                for (k, v) in m {
                    kw[k] = v;
                }
            }
            job.update(kw);
        }
    }

    fn preset_for(&self, opts: &Value) -> Result<String, JobErr> {
        let p = opts.opt("preset").filter(|p| !p.is_empty()).unwrap_or_else(|| self.cfg.preset.clone());
        if !presets::exists(&p) {
            return Err(JobErr::Failed(format!("unknown preset {p}")));
        }
        Ok(p)
    }

    fn spec_catalog(&self, job: &Arc<Job>, preset: &str) -> Result<Spec, JobErr> {
        let o = &job.options;
        job.update(json!({"stage": "resolving", "message": "Choosing the model and listing its files on Hugging Face…"}));
        let plan = self.plan(
            o.opt("model").filter(|s| !s.is_empty()).as_deref(),
            o.opt("quant").filter(|s| !s.is_empty()).as_deref(),
            o.i("context"),
        )?;
        let m = plan.model.clone();
        let dest = library::catalog_dest(&self.cfg.models_dir, &m.id, &plan.quant);
        let ident = paths::file_name(&dest);
        job.update(json!({
            "model": {"id": m.id, "name": m.name, "quant": plan.quant, "context": plan.context, "repo": plan.repo, "fit": plan.fit.status},
            "target": ident,
        }));
        job.add_log(&format!("model: {} · {} · context {} · {}", m.name, plan.quant, plan.context, plan.repo));
        let tree = install::fetch_tree(&plan.repo)?;
        Self::check_cancel(job)?;
        let files = install::pick_files(&tree, Some(&plan.quant), None, o.b("vision"))?;
        let profile = dest.join("profile.json");
        let first = dest.join(&main_file(&files).path);
        let tcmd = if o.b("no_tune") {
            vec![]
        } else {
            tune_command(&m.tune_args, &first, plan.context, preset, self.cfg.max_seconds, self.cfg.llama_bin.as_deref(), &profile)
        };
        let (d2, p2, f2) = (dest.clone(), plan.clone(), files.clone());
        Ok(Spec {
            repo: plan.repo.clone(),
            files,
            dest,
            profile,
            tcmd,
            ident,
            manifest: Box::new(move || install::write_manifest(&d2, &p2, &f2).map(|_| ())),
        })
    }

    fn spec_hf(&self, job: &Arc<Job>, preset: &str) -> Result<Spec, JobErr> {
        let o = &job.options;
        let repo = normalize_repo(&o.s("repo"))?;
        job.update(json!({"stage": "resolving", "message": format!("Listing files in {repo}…")}));
        let tree = install::fetch_tree(&repo)?;
        Self::check_cancel(job)?;
        let wanted: Vec<String> = o.list("files").into_iter().filter(|f| !f.is_empty()).collect();
        let files = install::pick_files(
            &tree,
            o.opt("quant").filter(|q| !q.is_empty()).as_deref(),
            if wanted.is_empty() { None } else { Some(&wanted) },
            o.b("vision"),
        )?;
        let main = main_file(&files).clone();
        if main.path.to_lowercase().contains("mmproj") {
            return Err(JobErr::Failed("choose a model file, not only the mmproj".into()));
        }
        let paths_v: Vec<String> = files.iter().map(|f| f.path.clone()).collect();
        let prev = library::hf_entry_for(&self.cfg.models_dir, &repo, &paths_v);
        let quant = library::guess_quant(&main.path);
        let base_name = Regex::new(r"(?i)[-_]gguf$").unwrap().replace(repo.rsplit('/').next().unwrap_or(&repo), "").to_string();
        let base = if quant.is_empty() { base_name.clone() } else { format!("{base_name}-{quant}") };
        let ident = prev.map(|p| p.s("id")).unwrap_or_else(|| library::unique_id(&self.cfg.models_dir, &base));
        let dest = self.cfg.models_dir.join(&ident);
        let name = o.s("name").trim().to_string();
        let display = if name.is_empty() { format!("{base_name} {quant}") } else { name.clone() };
        job.update(json!({
            "model": {"id": ident, "name": display.trim(), "quant": quant, "context": null, "repo": repo, "fit": null, "custom": true},
            "target": ident,
        }));
        job.add_log(&format!("model: {} · {}", repo, paths_v.join(", ")));
        let profile = dest.join("profile.json");
        let tcmd = if o.b("no_tune") {
            vec![]
        } else {
            tune_command(&[], &dest.join(&main.path), 0, preset, self.cfg.max_seconds, self.cfg.llama_bin.as_deref(), &profile)
        };
        let (d2, i2, r2, f2) = (dest.clone(), ident.clone(), repo.clone(), files.clone());
        Ok(Spec {
            repo,
            files,
            dest,
            profile,
            tcmd,
            ident,
            manifest: Box::new(move || library::write_hf_manifest(&d2, &i2, &r2, &f2, &name)),
        })
    }

    fn install_job(self: &Arc<Self>, job: &Arc<Job>) -> JobResult {
        let o = job.options.clone();
        let preset = self.preset_for(&o)?;
        let spec = if job.kind == "hf" { self.spec_hf(job, &preset)? } else { self.spec_catalog(job, &preset)? };
        // llama.cpp first: small, and the model is useless without it.
        if !o.b("dry_run") && (!spec.tcmd.is_empty() || o.b("start")) {
            self.ensure_llama(job)?;
            self.ensure_agent(job)?;
            job.update(json!({"stage": "resolving", "message": "Preparing the model download…", "bps": 0}));
        }
        let files = spec.files.clone();
        let do_tune = !spec.tcmd.is_empty();
        let total: u64 = files.iter().map(|f| f.size).sum();
        let mut rows: Vec<Value> = files
            .iter()
            .map(|f| {
                let p = spec.dest.join(&f.path);
                let have = if p.is_file() { paths::file_size(&p) } else { 0 };
                json!({
                    "path": f.path, "size": f.size, "have": if f.size > 0 { have.min(f.size) } else { have },
                    "sha256": !f.sha256.is_empty(),
                    "state": if f.size > 0 && have == f.size { "done" } else if have > 0 { "partial" } else { "pending" },
                })
            })
            .collect();
        let left = install::missing_bytes(&files, &spec.dest);
        job.update(json!({
            "files": rows, "file_count": files.len(), "bytes_total": total, "bytes_done": total - left,
            "dest": spec.dest.to_string_lossy(), "tune_command": spec.tcmd,
        }));
        for f in &files {
            job.add_log(&format!("file: {}  {}", f.path, install::human(f.size as f64)));
        }
        if left < total {
            job.add_log(&format!("already on disk: {} (verified and reused)", install::human((total - left) as f64)));
        }
        if o.b("dry_run") {
            job.add_log("dry run: nothing was downloaded");
            job.update(json!({"stage": "done", "message": format!("Dry run: {} file(s), {}. Nothing was downloaded.", files.len(), install::human(total as f64))}));
            return Ok(());
        }
        let _lock = library::lock_dir(&spec.dest)?;
        let free = paths::free_bytes(&spec.dest);
        if left + (512 << 20) > free {
            return Err(JobErr::Failed(format!(
                "not enough disk space: {} still to download, {} free in {}",
                install::human(left as f64),
                install::human(free as f64),
                spec.dest.display()
            )));
        }
        (spec.manifest)()?;
        let mut done_before = 0u64;
        for (i, remote) in files.iter().enumerate() {
            Self::check_cancel(job)?;
            let path = spec.dest.join(&remote.path);
            let have = if path.is_file() { paths::file_size(&path) } else { 0 };
            if remote.size > 0 && have == remote.size {
                rows[i]["state"] = json!("verifying");
                job.update(json!({
                    "stage": "verifying", "file": remote.path, "file_index": i + 1, "files": rows,
                    "message": format!("Checking the file already on disk ({})…", if remote.sha256.is_empty() { "size" } else { "SHA-256" }),
                }));
            } else {
                job.update(json!({"stage": "downloading", "file": remote.path, "file_index": i + 1, "message": format!("Downloading file {} of {}", i + 1, files.len())}));
                if have > 0 {
                    job.add_log(&format!("resuming {} from {}", remote.path, install::human(have as f64)));
                }
            }
            {
                let mut meter = Self::meter(job, total - left);
                let rows_ref = &mut rows;
                let mut progress = |r: &RemoteFile, have: u64, _t: u64| {
                    rows_ref[i]["have"] = json!(have);
                    rows_ref[i]["state"] = json!(if r.size > 0 && have >= r.size { "done" } else { "downloading" });
                    meter(done_before + have, json!({"files": rows_ref.clone()}));
                };
                install::download_file(&spec.repo, remote, &path, &mut progress, Some(&job.cancel))?;
            }
            rows[i]["have"] = json!(remote.size);
            rows[i]["state"] = json!("done");
            done_before += remote.size;
            job.update(json!({"bytes_done": done_before, "files": rows}));
            job.add_log(&format!("ok: {}", remote.path));
        }
        (spec.manifest)()?; // again: a BYO manifest learns the native context from the file
        job.add_log(&format!("download complete in {}", spec.dest.display()));
        if do_tune {
            self.tune(job, &spec.tcmd, &spec.profile)?;
        }
        if o.b("start") {
            return self.start_after(job, &spec.ident);
        }
        job.update(json!({"stage": "done", "message": format!("Instalado{}.", if do_tune { " e ajustado" } else { "" })}));
        Ok(())
    }

    fn start_after(&self, job: &Arc<Job>, ident: &str) -> JobResult {
        Self::check_cancel(job)?;
        self.ensure_llama(job)?;
        let entry = self.find_installed(ident);
        job.update(json!({"stage": "starting", "message": "Loading the model with the tuned flags…"}));
        let ok = entry.as_ref().map(|e| self.ensure_running(e)).unwrap_or(false);
        if !ok {
            Self::check_cancel(job)?;
            let st = self.runner.status();
            let err = st["error"].as_str().filter(|s| !s.is_empty()).unwrap_or("llama-server did not start").to_string();
            return Err(JobErr::Failed(err));
        }
        job.add_log(&format!("running: {}", self.runner.command().join(" ")));
        job.update(json!({"stage": "done", "message": "Ready. The model is running."}));
        Ok(())
    }

    /// Measure flags for an installed model into its profile.
    fn tune_entry(&self, job: &Arc<Job>, entry: &Value, preset: &str) -> JobResult {
        if !entry.b("complete") || entry.opt("model_path").is_none() {
            return Err(JobErr::Failed("this model's download is incomplete".into()));
        }
        let models = self.models().unwrap_or_default();
        let cat = if entry.b("custom") { None } else { models.iter().find(|m| m.id == entry.s("catalog_id")) };
        let mut context = 0;
        let mut tune_args: Vec<String> = Vec::new();
        if let Some(c) = cat {
            let p = presets::get(preset).map_err(JobErr::Failed)?;
            context = match p.context {
                Some(pc) => pc.min(c.native_ctx),
                None => {
                    if c.practical_ctx > 0 {
                        c.practical_ctx
                    } else {
                        c.native_ctx
                    }
                }
            };
            tune_args = c.tune_args.clone();
        }
        let dest = PathBuf::from(entry.s("dir"));
        let _lock = if entry.b("linked") { None } else { Some(library::lock_dir(&dest)?) };
        let tmp = dest.join("profile.new.json");
        let tcmd = tune_command(
            &tune_args,
            Path::new(&entry.s("model_path")),
            context,
            preset,
            self.cfg.max_seconds,
            self.cfg.llama_bin.as_deref(),
            &tmp,
        );
        job.update(json!({"tune_command": tcmd}));
        let r = self.tune(job, &tcmd, &tmp).and_then(|_| std::fs::rename(&tmp, dest.join("profile.json")).map_err(JobErr::from));
        if tmp.exists() {
            let _ = std::fs::remove_file(&tmp);
        }
        r?;
        job.add_log(&format!("profile: {}", dest.join("profile.json").display()));
        Ok(())
    }

    fn retune(self: &Arc<Self>, job: &Arc<Job>) -> JobResult {
        let o = job.options.clone();
        let preset = self.preset_for(&o)?;
        let entry = self.find_installed(&o.s("model_id")).ok_or_else(|| JobErr::Failed("model not installed".into()))?;
        job.update(json!({
            "model": {"id": entry.s("id"), "name": entry.get("name"), "quant": entry.get("quant"), "context": entry.get("context"), "custom": entry.get("custom")},
            "target": entry.s("id"), "dest": entry.s("dir"),
        }));
        self.tune_entry(job, &entry, &preset)?;
        if o.b("start") {
            return self.start_after(job, &entry.s("id"));
        }
        job.update(json!({"stage": "done", "message": "Flags measured. The new profile applies from the next load."}));
        Ok(())
    }

    fn copy_import(self: &Arc<Self>, job: &Arc<Job>) -> JobResult {
        let o = job.options.clone();
        let preset = self.preset_for(&o)?;
        let (first, files) = library::resolve_source(&o.s("path"))?;
        if let Some(taken) = library::owner_of(&self.cfg.models_dir, &first) {
            return Err(JobErr::Failed(format!("already in flagtune as {}", taken.s("id"))));
        }
        let total: u64 = files.iter().map(|p| paths::file_size(p)).sum();
        let mut rows: Vec<Value> = files
            .iter()
            .map(|p| json!({"path": paths::file_name(p), "size": paths::file_size(p), "have": 0, "state": "pending"}))
            .collect();
        let fname = paths::file_name(&first);
        let name = o.s("name");
        job.update(json!({
            "stage": "copying", "message": "Copying into the library (the original stays where it is)…",
            "model": {"name": if name.is_empty() { library::pretty_name(&library::model_stem(&fname)) } else { name.clone() },
                      "quant": library::guess_quant(&fname), "custom": true},
            "files": rows, "file_count": files.len(), "bytes_total": total, "dest": self.cfg.models_dir.to_string_lossy(),
        }));
        let entry = {
            let mut meter = Self::meter(job, 0);
            let mut progress = |done: u64, _t: u64, n: &str| {
                let mut acc = 0u64;
                for r in rows.iter_mut() {
                    let size = r["size"].as_u64().unwrap_or(0);
                    let have = done.saturating_sub(acc).min(size);
                    r["have"] = json!(have);
                    r["state"] = json!(if have >= size {
                        "done"
                    } else if have > 0 {
                        "copying"
                    } else {
                        "pendente"
                    });
                    acc += size;
                }
                meter(done, json!({"file": n, "files": rows.clone()}));
            };
            library::copy_in(&self.cfg.models_dir, &first.to_string_lossy(), &name, &mut progress, Some(&job.cancel))?
        };
        job.update(json!({
            "target": entry.s("id"), "dest": entry.s("dir"),
            "model": {"id": entry.s("id"), "name": entry.get("name"), "quant": entry.get("quant"), "custom": true},
        }));
        job.add_log(&format!("copied to {}", entry.s("dir")));
        if o.b("tune") {
            let e = self.find_installed(&entry.s("id")).ok_or_else(|| JobErr::Failed("model not installed".into()))?;
            self.tune_entry(job, &e, &preset)?;
        }
        if o.b("start") {
            return self.start_after(job, &entry.s("id"));
        }
        job.update(json!({"stage": "done", "message": format!("Na biblioteca{}.", if o.b("tune") { " e medido" } else { "" })}));
        Ok(())
    }

    fn export_job(self: &Arc<Self>, job: &Arc<Job>) -> JobResult {
        let o = job.options.clone();
        let entry = self.find_installed(&o.s("model_id")).ok_or_else(|| JobErr::Failed("model not installed".into()))?;
        let move_ = o.b("move") && !entry.b("linked");
        if move_ && self.runner.status()["model_id"].as_str() == Some(&entry.s("id")) {
            self.runner.stop();
            job.add_log("model stopped so its files can be moved");
        }
        let dest = paths::expand_user(&o.s("dest"));
        let target = dest.join(entry.s("id"));
        job.update(json!({
            "stage": if move_ { "moving" } else { "copying" },
            "message": format!("{} to {}…", if move_ { "Moving" } else { "Copying" }, target.display()),
            "model": {"id": entry.s("id"), "name": entry.get("name"), "quant": entry.get("quant")},
            "bytes_total": entry.i("bytes_total"), "file_count": entry.list("paths").len(), "dest": target.to_string_lossy(),
        }));
        let out = {
            let mut meter = Self::meter(job, 0);
            let mut progress = |done: u64, _t: u64, n: &str| meter(done, json!({"file": n}));
            library::export_bundle(&entry, &dest, move_, Some(&self.cfg.models_dir), &mut progress, Some(&job.cancel))?
        };
        job.add_log(&format!("done: {}", out.display()));
        let msg = if move_ {
            format!("Moved to {}. It left the library; `flagtune import` brings it back.", out.display())
        } else {
            format!("Copied to {}. Run ./run.sh inside it.", out.display())
        };
        job.update(json!({"stage": "done", "dest": out.to_string_lossy(), "message": msg}));
        Ok(())
    }

    fn llama_ready(&self) -> bool {
        find_binary(self.cfg.llama_bin.as_deref(), "llama-bench").is_ok()
            && find_binary(self.cfg.llama_bin.as_deref(), "llama-server").is_ok()
    }

    /// Install llama.cpp when it is missing (unless the user pinned a folder).
    fn ensure_llama(&self, job: &Arc<Job>) -> JobResult {
        if self.llama_ready() {
            return Ok(());
        }
        if let Some(dir) = &self.cfg.llama_bin {
            let e = find_binary(Some(dir), "llama-bench").and_then(|_| find_binary(Some(dir), "llama-server"));
            return Err(JobErr::Failed(e.err().map(|e| e.to_string()).unwrap_or_default()));
        }
        self.install_llama(job, None).map(|_| ())
    }

    /// Download, unpack and test the right llama.cpp build; remember its folder.
    fn install_llama(&self, job: &Arc<Job>, backend: Option<&str>) -> Result<llama::Plan, JobErr> {
        job.update(json!({"stage": "resolving", "message": "Choosing the right llama.cpp for this machine…"}));
        let plan = llama::plan(&self.hardware(false), None, backend)?;
        Self::check_cancel(job)?;
        let total = plan.download_bytes();
        let mut rows: Vec<Value> = plan
            .files
            .iter()
            .map(|f| json!({"path": f.path, "size": f.size, "have": 0, "sha256": !f.sha256.is_empty(), "state": "pending"}))
            .collect();
        job.add_log(&format!("llama.cpp {} · {} · {}", plan.tag, plan.label(), install::human(total as f64)));
        if !plan.present {
            job.update(json!({
                "stage": "downloading", "file_count": plan.files.len(), "file_index": 1, "files": rows,
                "bytes_total": total, "bytes_done": 0, "bps": 0, "dest": plan.dir.to_string_lossy(),
                "message": format!("Downloading llama.cpp ({}), the engine that runs the model: {}", plan.label(), install::human(total as f64)),
            }));
        }
        let offsets: Vec<(String, u64)> = plan
            .files
            .iter()
            .scan(0u64, |acc, f| {
                let o = *acc;
                *acc += f.size;
                Some((f.path.clone(), o))
            })
            .collect();
        let dir = {
            let mut meter = Self::meter(job, 0);
            let mut progress = |r: &RemoteFile, have: u64, _t: u64| {
                let i = offsets.iter().position(|(p, _)| *p == r.path).unwrap_or(0);
                rows[i]["have"] = json!(have);
                rows[i]["state"] = json!(if r.size > 0 && have >= r.size { "done" } else { "downloading" });
                meter(offsets[i].1 + have, json!({"files": rows.clone(), "file": r.path, "file_index": i + 1}));
            };
            // A CPU build has no GPU to look for; say what the check really does.
            let check = if plan.variant == "cpu" { "Checking that llama.cpp runs…" } else { "Checking that llama.cpp sees the GPU…" };
            let mut on_stage = |s: &str| {
                let msg = if s == "extracting" { "Unpacking llama.cpp…" } else { check };
                job.update(json!({"stage": "verifying", "message": msg}));
            };
            llama::install(&plan, &mut progress, &mut on_stage, Some(&job.cancel))?
        };
        let mut update = Map::new();
        update.insert("llama_bin".into(), json!(dir.to_string_lossy()));
        crate::settings::save(&update)?;
        job.add_log(&format!("llama.cpp ready in {}", dir.display()));
        Ok(plan)
    }

    fn llama_job(self: &Arc<Self>, job: &Arc<Job>) -> JobResult {
        let backend = job.options.opt("backend").filter(|b| !b.is_empty());
        let plan = self.install_llama(job, backend.as_deref())?;
        job.update(json!({"stage": "done", "message": format!("llama.cpp ready: {} ({}).", plan.label(), plan.tag)}));
        Ok(())
    }

    /// The llama.cpp build `install_llama` would fetch (cached for 10 min).
    pub fn llama_plan(&self) -> Result<Value, String> {
        let mut g = self.llama_plan_cache.lock().unwrap();
        if let Some((at, v)) = &*g {
            if at.elapsed() < Duration::from_secs(600) {
                return Ok(v.clone());
            }
        }
        let v = llama::plan(&self.hardware(false), None, None).map_err(|e| e.to_string())?.to_json();
        *g = Some((Instant::now(), v.clone()));
        Ok(v)
    }

    pub fn start_llama(self: &Arc<Self>, options: Value) -> Result<Arc<Job>, Busy> {
        self.start_job("llama", options, None)
    }

    pub fn start_agent_install(self: &Arc<Self>) -> Result<Arc<Job>, Busy> {
        self.start_job("agent", json!({}), None)
    }

    /// Install Pi, the agent behind the chat's agent mode, with npm.
    fn agent_job(self: &Arc<Self>, job: &Arc<Job>) -> JobResult {
        let bin = self.install_agent(job)?;
        let v = crate::agent::version(&bin);
        job.update(json!({"stage": "done", "message": format!("Pi {v} ready. Agent mode can now be used in the chat.")}));
        Ok(())
    }

    /// Download Pi's own build (no Node.js needed) into the data folder.
    fn install_agent(&self, job: &Arc<Job>) -> Result<PathBuf, JobErr> {
        job.update(json!({
            "stage": "downloading", "file_count": 1, "file_index": 1, "files": [], "bytes_done": 0, "bytes_total": 0, "bps": 0,
            "message": format!("Downloading Pi {}, the chat's agent…", crate::agent::PI_VERSION),
        }));
        let bin = {
            let mut meter = Self::meter(job, 0);
            let mut progress = |r: &RemoteFile, have: u64, total: u64| meter(have, json!({"bytes_total": total, "file": r.path}));
            let mut on_stage = |s: &str| {
                let msg = if s == "extracting" { "Unpacking Pi…" } else { "Checking that Pi runs…" };
                job.update(json!({"stage": "verifying", "message": msg}));
            };
            crate::agent::install(&mut progress, &mut on_stage, Some(&job.cancel))?
        };
        job.add_log(&format!("Pi {} in {}", crate::agent::version(&bin), bin.display()));
        Ok(bin)
    }

    /// Fetch Pi next to llama.cpp, so agent mode works on the first chat. A
    /// failure here never stops the model install; the chat can retry.
    fn ensure_agent(&self, job: &Arc<Job>) -> JobResult {
        if crate::agent::find_pi().is_some() || crate::agent::asset().is_none() {
            return Ok(());
        }
        match self.install_agent(job) {
            Err(JobErr::Cancelled) => Err(JobErr::Cancelled),
            Err(JobErr::Failed(e)) => {
                job.add_log(&format!("Pi (agent mode) was not installed this time: {e}"));
                Ok(())
            }
            Ok(_) => Ok(()),
        }
    }

    fn tune(&self, job: &Arc<Job>, cmd: &[String], profile: &Path) -> JobResult {
        Self::check_cancel(job)?;
        self.ensure_llama(job)?;
        let st = self.runner.status();
        if st["state"] == "running" || st["state"] == "starting" {
            self.runner.stop(); // measuring next to a loaded model gives wrong numbers (or an OOM)
            job.add_log(&format!("stopped {} so the GPU is free for tuning", st["model_id"].as_str().unwrap_or("the model")));
        }
        job.update(json!({"stage": "tuning", "message": "Measuring the best flags for your machine (a few minutes)…"}));
        self.run_tune(job, cmd, profile)
    }

    /// Run the tune subprocess, stream its output into the job, and check it wrote the profile.
    fn run_tune(&self, job: &Arc<Job>, cmd: &[String], profile: &Path) -> JobResult {
        job.add_log(&format!("$ {}", cmd.join(" ")));
        let mut c = procs::command(&cmd[0]);
        c.args(&cmd[1..]).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).env("FLAGTUNE_CHILD", "1");
        procs::new_group(&mut c);
        let mut child = c.spawn().map_err(|e| JobErr::Failed(format!("cannot start the tune: {e}")))?;
        *job.pid.lock().unwrap() = Some(child.id());
        // A cancel that landed between the last check and the spawn saw no pid.
        if job.cancel.load(Ordering::SeqCst) {
            procs::terminate(&mut child, Duration::from_secs(8));
        }
        // stderr joins the same stream, line by line.
        let (tx, rx) = std::sync::mpsc::channel::<String>();
        let out = child.stdout.take().unwrap();
        let err = child.stderr.take().unwrap();
        let tx2 = tx.clone();
        let t1 = std::thread::spawn(move || {
            for line in BufReader::new(out).split(b'\n').map_while(Result::ok) {
                let _ = tx.send(String::from_utf8_lossy(&line).into_owned());
            }
        });
        let t2 = std::thread::spawn(move || {
            for line in BufReader::new(err).split(b'\n').map_while(Result::ok) {
                let _ = tx2.send(String::from_utf8_lossy(&line).into_owned());
            }
        });
        let mut tail: VecDeque<String> = VecDeque::new();
        let mut tracker = TuneTracker::new();
        job.update(json!({"tune": tracker.snapshot()}));
        for line in rx {
            let line = line.trim_end_matches('\r').to_string();
            tail.push_back(line.clone());
            if tail.len() > 60 {
                tail.pop_front();
            }
            job.add_log(&line);
            let changed = tracker.feed(&line);
            if !line.trim().is_empty() && !tracker.in_report {
                let msg: String = line.trim().chars().take(160).collect();
                job.update(json!({"message": msg, "tune": tracker.snapshot()}));
            } else if changed {
                job.update(json!({"tune": tracker.snapshot()}));
            }
        }
        let _ = t1.join();
        let _ = t2.join();
        let code = child.wait().ok().and_then(|s| s.code()).unwrap_or(-1);
        *job.pid.lock().unwrap() = None;
        Self::check_cancel(job)?;
        if code != 0 || !profile.is_file() {
            let text: Vec<String> = tail.into_iter().collect();
            let oom = oom_re().is_match(&text.join("\n"));
            return Err(JobErr::Failed(format!(
                "tune exited with code {code} (the download was kept){}",
                if oom { ": out of memory" } else { "" }
            )));
        }
        job.add_log(&format!("profile: {}", profile.display()));
        Ok(())
    }

    /// Stop the model and every running job (window closed, Ctrl-C, SIGTERM).
    pub fn shutdown(&self) {
        self.agent.stop();
        self.runner.stop();
        for j in self.active_jobs() {
            self.cancel_job_wait(&j, true);
        }
    }
}

// --------------------------------------------------------------------------
// running it

pub fn bind_address(host: &str) -> Result<String, String> {
    if host != "tailscale" {
        return Ok(host.to_string());
    }
    let out = procs::run_capture(&["tailscale", "ip", "-4"], Duration::from_secs(10)).ok_or("cannot read the Tailscale IP")?;
    out.lines().next().map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).ok_or_else(|| "cannot read the Tailscale IP".to_string())
}

pub fn harness_hint(base: &str, models: &[String], key_required: bool) -> String {
    let model = models.first().cloned().unwrap_or_else(|| "MODEL_ID".into());
    [
        format!("harness:  export OPENAI_BASE_URL={base}/v1"),
        format!("          export OPENAI_API_KEY={}", if key_required { "$FLAGTUNE_API_KEY" } else { "flagtune" }),
        format!("          export OPENAI_MODEL={model}"),
        "          (more: flagtune connect --format opencode|python|curl|aider)".into(),
    ]
    .join("\n")
}

/// Bind the server (trying the next ports when `scan` is set) and start it in
/// the background. Returns the app, the bound address and the stop flag.
pub fn start_server(cfg: Config, host: &str, port: u16, scan: bool) -> Result<(Arc<App>, std::net::SocketAddr, Arc<AtomicBool>), String> {
    let bind = bind_address(host)?;
    let mut last_err = String::new();
    let tries = if scan { 20 } else { 1 };
    for p in port..port.saturating_add(tries) {
        match std::net::TcpListener::bind((bind.as_str(), p)) {
            Ok(listener) => {
                let addr = listener.local_addr().map_err(|e| e.to_string())?;
                let app = App::new(cfg);
                app.agent.set_gateway(addr);
                let stop = Arc::new(AtomicBool::new(false));
                let (a2, s2) = (app.clone(), stop.clone());
                std::thread::Builder::new()
                    .name("flagtune-http".into())
                    .spawn(move || crate::web::serve(listener, a2, s2))
                    .map_err(|e| e.to_string())?;
                return Ok((app, addr, stop));
            }
            Err(e) => last_err = e.to_string(),
        }
    }
    Err(format!("cannot bind {bind}:{port}: {last_err} (is another flagtune running? pass --port)"))
}

/// `flagtune ui` / `flagtune serve`: serve until Ctrl-C or SIGTERM.
pub fn run_server(cfg: Config, host: &str, port: u16, preload: Option<Value>) -> Result<i32, String> {
    let api_only = cfg.api_only;
    let autoload = cfg.autoload;
    let key_required = !cfg.api_key.is_empty();
    let models_dir = cfg.models_dir.clone();
    let (app, addr, _stop) = start_server(cfg, host, port, false)?;
    let base = format!("http://{addr}");
    if !api_only {
        println!("web:      {base}/");
    }
    println!("api:      {base}/v1  (OpenAI-compatible{})", if autoload { "; models load on demand" } else { "" });
    println!("key:      {}", if key_required { "required (Authorization: Bearer ...)" } else { "none; any string works" });
    println!("models:   {}", models_dir.display());
    let llama = app.llama();
    println!("llama.cpp: {}", llama["server"].as_str().unwrap_or("not found (pass --llama-bin or set LLAMA_BIN)"));
    let mut ids: Vec<String> = library::installed_models(&models_dir).into_iter().filter(|m| m.b("complete")).map(|m| m.s("id")).collect();
    if let Some(p) = &preload {
        let pid = p.s("id");
        ids.retain(|i| *i != pid);
        ids.insert(0, pid);
    }
    println!("{}", harness_hint(&base, &ids, key_required));
    if let Some(p) = preload {
        let a = app.clone();
        let base2 = base.clone();
        std::thread::spawn(move || {
            println!("loading:  {} …", p.s("id"));
            if a.ensure_running(&p) {
                println!("ready:    {} on {}/v1", p.s("id"), base2);
            } else {
                let st = a.runner.status();
                println!("failed:   {}\n{}\n{}", st.s("error"), st.s("hint"), st.s("log_tail"));
            }
        });
    }
    // A supervisor stops this process with SIGTERM; stop llama-server first so
    // it does not keep the VRAM.
    let a = app.clone();
    crate::signals::on_terminate(move || {
        a.shutdown();
        std::process::exit(0);
    });
    loop {
        std::thread::sleep(Duration::from_secs(3600));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_foreign_server_on_the_backend_port_is_detected() {
        let fake = crate::testserver::Fake::start();
        fake.route("/v1/models", "application/json", r#"{"data":[{"id":"someone-else"}]}"#);
        let port: u16 = fake.base.rsplit(':').next().unwrap().parse().unwrap();
        assert_eq!(backend_models(port).unwrap(), ["someone-else"]);
        assert!(backend_models(1).is_none());
    }

    #[cfg(unix)]
    fn test_app(dir: &Path) -> Arc<App> {
        App::new(Config { models_dir: dir.to_path_buf(), ..Config::default() })
    }

    #[cfg(unix)]
    #[test]
    fn a_cancel_before_the_tune_spawned_still_stops_it() {
        let d = tempfile::tempdir().unwrap();
        let app = test_app(d.path());
        let job = Arc::new(Job::new("tune", json!({})));
        // The cancel landed after the last check but before the pid existed.
        job.cancel.store(true, Ordering::SeqCst);
        let t = Instant::now();
        let cmd: Vec<String> = ["sh", "-c", "sleep 30"].iter().map(|s| s.to_string()).collect();
        let r = app.run_tune(&job, &cmd, &d.path().join("profile.json"));
        assert!(matches!(r, Err(JobErr::Cancelled)), "{r:?}");
        assert!(t.elapsed() < Duration::from_secs(10), "took {:?}", t.elapsed());
    }

    #[cfg(unix)]
    #[test]
    fn shutdown_waits_for_the_tune_group_to_die() {
        let d = tempfile::tempdir().unwrap();
        let app = test_app(d.path());
        let job = Job::new("tune", json!({}));
        // A tune that ignores SIGTERM and has a child (like llama-bench) in its group.
        let mut c = procs::command("sh");
        c.args(["-c", "trap '' TERM; sleep 60 & wait"]);
        procs::new_group(&mut c);
        let mut child = c.spawn().unwrap();
        let pid = child.id();
        *job.pid.lock().unwrap() = Some(pid);
        std::thread::sleep(Duration::from_millis(200));
        app.cancel_job_wait(&job, true);
        // Returned only after the group was killed: nothing is left in it.
        std::thread::sleep(Duration::from_millis(100));
        let _ = child.wait();
        assert_ne!(unsafe { libc::killpg(pid as libc::pid_t, 0) }, 0, "process group {pid} survived");
    }

    #[test]
    fn tracker_follows_a_tune() {
        let mut t = TuneTracker::new();
        for l in [
            "probe    ncmoe=12 ub=512",
            "  -> fits, 900 MiB free (3.2s)",
            "preload  ngl=41 ncmoe=12 ub=512 kv=q8_0 fa=on",
            "screen 1/2  ngl=41 ncmoe=12 ub=512 kv=q8_0 fa=on",
            "  -> tg 40.5  pp 700  (3.0s)",
            "screen 2/2  ngl=41 ncmoe=12 ub=256 kv=q8_0 fa=on",
            "  rejected: llama-bench exited 1 (out of memory)",
            "confirm  ngl=41 ncmoe=12 ub=512 kv=q8_0 fa=on",
            "  -> tg 41.2 ± 0.3  pp 710 ± 4",
        ] {
            t.feed(l);
        }
        let s = t.snapshot();
        assert_eq!(s["phase"], "confirm");
        assert_eq!(s["probes"][0]["ok"], true);
        assert_eq!(s["rows"][1]["ok"], false);
        assert_eq!(s["best"]["tg"], 41.2);
        assert_eq!(s["best"]["flag_map"]["ub"], "512");
        for l in [
            "flagtune 0.2.0 — m.gguf",
            "best     ngl=41 ncmoe=12 ub=512 kv=q8_0 fa=on",
            "         decode   41.2 ± 0.3 tok/s   prefill    710 tok/s",
            "         stopped: plateau · 96s · 2 screened, 1 confirmed",
            "context  32768 validated in 6.4s, 1462 MiB VRAM free after load (target 512)",
        ] {
            t.feed(l);
        }
        let s = t.snapshot();
        assert_eq!(s["phase"], "report");
        assert_eq!(s["best"]["final"], true);
        assert_eq!(s["validated"], true);
        assert_eq!(s["context"], 32768);
        assert!(s["stopped"].as_str().unwrap().starts_with("plateau"));
    }

    #[test]
    fn explain_and_repo() {
        assert!(explain("could not find llama-bench").contains("llama.cpp"));
        assert!(explain("HTTP Error 404: Not Found").contains("404"));
        assert!(explain("CUDA error: out of memory").contains("GPU"));
        // The phrases other modules produce still map to their hints.
        assert!(explain("llama.cpp (cuda-12.8) did not see the GPU: no devices").contains("graphics driver"));
        assert!(explain("not enough disk space: 4 GB still to download, 1 GB free in /m").contains("disk is full"));
        assert!(explain("tune exited with code 1 (the download was kept): out of memory").contains("ran out of memory"));
        // An unknown error does not promise that retrying resumes anything.
        assert_eq!(explain("something odd"), "See the log below.");
        assert_eq!(normalize_repo("https://huggingface.co/unsloth/Qwen3-8B-GGUF/tree/main").unwrap(), "unsloth/Qwen3-8B-GGUF");
        assert_eq!(normalize_repo("hf:org/name").unwrap(), "org/name");
        assert!(normalize_repo("nope").is_err());
    }
}
