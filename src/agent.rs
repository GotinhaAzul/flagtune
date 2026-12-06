//! The chat's agent mode: a Totality sidecar (`tot serve`) pointed at
//! flagtune's own gateway and driven over its local HTTP API.
//!
//! Totality is a local-first agent harness built for small local models
//! (<https://github.com/GotinhaAzul/Totality>). flagtune starts one `tot serve`
//! on loopback when the chat first needs it, with strong defaults:
//!
//! - `--profile minimal` (read, bash, verify, skill): the smallest surface a
//!   local model can drive well;
//! - `--sandbox workspace-write`: commands run in an OS sandbox that can write
//!   only to the workspace folder and has no network;
//! - sessions in `skip-ask` mode, because nobody can answer a permission
//!   prompt over HTTP; the sandbox and Totality's own gates still apply.
//!
//! Where no sandbox backend exists (no bubblewrap or Landlock), it falls back
//! to `--profile coding` in `accept-edits` mode: the agent reads and edits
//! files in the workspace but runs no commands.
//!
//! The token never leaves this process: the browser talks to `/api/agent/*`
//! and flagtune adds the bearer header (Totality refuses browser origins).

use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Stdio};
use std::sync::Mutex;
use std::time::Duration;

use serde_json::{json, Map, Value};

use crate::{paths, procs, settings};

/// The Totality release flagtune installs when `tot` is missing.
pub const TOT_REPO: &str = "GotinhaAzul/Totality";

#[derive(Default)]
struct State {
    proc: Option<Child>,
    base: String,
    token: String,
    model: String,
    cwd: PathBuf,
    sandboxed: bool,
    error: String,
}

pub struct Agent {
    gateway: Mutex<String>,
    api_key: String,
    st: Mutex<State>,
}

/// Where flagtune keeps its own copy of `tot`.
pub fn bundled_bin() -> PathBuf {
    paths::state_dir().join("bin").join(paths::exe_name("tot"))
}

/// The `tot` binary: the app setting, `FLAGTUNE_TOT`, flagtune's own copy, PATH.
pub fn find_tot() -> Option<PathBuf> {
    let set = settings::load().get("tot_bin").and_then(|v| v.as_str()).map(String::from).filter(|s| !s.trim().is_empty());
    let env = std::env::var("FLAGTUNE_TOT").ok().filter(|s| !s.trim().is_empty());
    for c in [set, env].into_iter().flatten() {
        let p = paths::expand_user(&c);
        if paths::is_executable(&p) {
            return Some(p);
        }
    }
    let own = bundled_bin();
    if paths::is_executable(&own) {
        return Some(own);
    }
    paths::which("tot").or_else(|| {
        let p = paths::home().join(".local").join("bin").join(paths::exe_name("tot"));
        paths::is_executable(&p).then_some(p)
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

/// The release asset for this machine, when Totality ships one.
pub fn release_target() -> Option<&'static str> {
    match (std::env::consts::OS, std::env::consts::ARCH) {
        ("linux", "x86_64") => Some("x86_64-unknown-linux-musl"),
        ("linux", "aarch64") => Some("aarch64-unknown-linux-musl"),
        _ => None,
    }
}

fn http(read: Duration) -> ureq::Agent {
    ureq::AgentBuilder::new().timeout_connect(Duration::from_secs(5)).timeout_read(read).build()
}

impl Agent {
    pub fn new(api_key: String) -> Agent {
        Agent { gateway: Mutex::new(String::new()), api_key, st: Mutex::new(State::default()) }
    }

    /// The gateway base (`http://host:port`) Totality should call.
    pub fn set_gateway(&self, addr: std::net::SocketAddr) {
        let host = if addr.ip().is_unspecified() { "127.0.0.1".to_string() } else { addr.ip().to_string() };
        let host = if host.contains(':') { format!("[{host}]") } else { host };
        *self.gateway.lock().unwrap() = format!("http://{host}:{}", addr.port());
    }

    fn alive(s: &mut State) -> bool {
        match s.proc.as_mut() {
            Some(p) => matches!(p.try_wait(), Ok(None)),
            None => false,
        }
    }

    pub fn status(&self) -> Value {
        let bin = find_tot();
        let mut s = self.st.lock().unwrap();
        let running = Self::alive(&mut s);
        json!({
            "available": bin.is_some(),
            "bin": bin.map(|b| b.to_string_lossy().into_owned()),
            "can_install": release_target().is_some(),
            "workspace": workspace().to_string_lossy(),
            "running": running,
            "model": if running { json!(s.model) } else { Value::Null },
            "sandboxed": running && s.sandboxed,
            "error": s.error,
        })
    }

    pub fn stop(&self) {
        let mut s = self.st.lock().unwrap();
        Self::stop_locked(&mut s);
    }

    fn stop_locked(s: &mut State) {
        if let Some(mut p) = s.proc.take() {
            procs::terminate(&mut p, Duration::from_secs(12));
        }
        s.base.clear();
        s.token.clear();
    }

    /// A running `tot serve` for `model` in the current workspace.
    fn ensure(&self, model: &str) -> Result<(String, String, bool), String> {
        let cwd = workspace();
        let mut s = self.st.lock().unwrap();
        if Self::alive(&mut s) && s.model == model && s.cwd == cwd {
            return Ok((s.base.clone(), s.token.clone(), s.sandboxed));
        }
        Self::stop_locked(&mut s);
        let bin = find_tot().ok_or("o Totality (tot) não está instalado")?;
        std::fs::create_dir_all(&cwd).map_err(|e| format!("não consegui criar a pasta {}: {e}", cwd.display()))?;
        let gateway = self.gateway.lock().unwrap().clone();
        if gateway.is_empty() {
            return Err("o gateway do flagtune ainda não tem endereço".into());
        }
        let mut last = String::new();
        for sandboxed in [true, false] {
            match self.spawn(&bin, &gateway, model, &cwd, sandboxed) {
                Ok((child, base, token)) => {
                    *s = State { proc: Some(child), base, token, model: model.into(), cwd, sandboxed, error: String::new() };
                    return Ok((s.base.clone(), s.token.clone(), sandboxed));
                }
                Err(e) => {
                    // Only a missing sandbox earns the unsandboxed retry.
                    let retry = sandboxed && e.to_lowercase().contains("sandbox");
                    last = e;
                    if !retry {
                        break;
                    }
                }
            }
        }
        s.error = last.clone();
        Err(last)
    }

    fn spawn(&self, bin: &Path, gateway: &str, model: &str, cwd: &Path, sandboxed: bool) -> Result<(Child, String, String), String> {
        let dir = paths::state_dir().join("agent");
        std::fs::create_dir_all(paths::log_dir()).map_err(|e| e.to_string())?;
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        let log_path = paths::log_dir().join("agent.log");
        let log = std::fs::File::create(&log_path).map_err(|e| format!("não consegui criar o log: {e}"))?;
        let mut c = procs::command(bin);
        c.arg("--endpoint").arg(format!("{gateway}/v1")).arg("--model").arg(model);
        if sandboxed {
            c.args(["--profile", "minimal", "--sandbox", "workspace-write"]);
        } else {
            c.args(["--profile", "coding", "--no-sandbox"]);
        }
        c.args(["--no-color", "serve", "--bind", "127.0.0.1:0", "--token-file"]).arg(dir.join("token"));
        if sandboxed {
            c.arg("--allow-skip-ask");
        }
        c.current_dir(cwd).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(log);
        if !self.api_key.is_empty() {
            c.env("TOT_API_KEY", &self.api_key);
        }
        procs::new_group(&mut c);
        let mut child = c.spawn().map_err(|e| format!("não consegui iniciar o Totality: {e}"))?;
        let out = child.stdout.take().ok_or("sem stdout")?;
        let (tx, rx) = std::sync::mpsc::channel::<String>();
        std::thread::spawn(move || {
            let mut line = String::new();
            if BufReader::new(out).read_line(&mut line).is_ok() {
                let _ = tx.send(line);
            }
        });
        let fail = |child: &mut Child, why: String| -> String {
            procs::terminate(child, Duration::from_secs(3));
            let tail = std::fs::read_to_string(&log_path).unwrap_or_default();
            let tail: Vec<&str> = tail.lines().filter(|l| !l.trim().is_empty()).collect();
            let tail = tail[tail.len().saturating_sub(4)..].join(" · ");
            if tail.is_empty() {
                why
            } else {
                format!("{why}: {tail}")
            }
        };
        let line = match rx.recv_timeout(Duration::from_secs(30)) {
            Ok(l) if !l.trim().is_empty() => l,
            _ => return Err(fail(&mut child, "o Totality não abriu".into())),
        };
        let v: Value =
            serde_json::from_str(line.trim()).map_err(|_| fail(&mut child, format!("resposta estranha do tot serve: {line}")))?;
        let base = v.get("listening").and_then(|x| x.as_str()).unwrap_or("").to_string();
        let token_file = v.get("token_file").and_then(|x| x.as_str()).unwrap_or("").to_string();
        let token = std::fs::read_to_string(&token_file).map(|t| t.trim().to_string()).unwrap_or_default();
        if base.is_empty() || token.is_empty() {
            return Err(fail(&mut child, "o tot serve não entregou endereço e token".into()));
        }
        Ok((child, base, token))
    }

    /// Create a session (starting `tot serve` first if needed).
    pub fn create_session(&self, model: &str) -> Result<Value, (u16, String)> {
        let (base, token, sandboxed) = self.ensure(model).map_err(|e| (503, e))?;
        let mode = if sandboxed { "skip-ask" } else { "accept-edits" };
        let resp = http(Duration::from_secs(30))
            .post(&format!("{base}/v1/sessions"))
            .set("Authorization", &format!("Bearer {token}"))
            .send_json(json!({"permission_mode": mode}));
        let mut v = read_json(resp)?;
        if let Value::Object(m) = &mut v {
            m.insert("sandboxed".into(), json!(sandboxed));
            m.insert("model".into(), json!(model));
        }
        Ok(v)
    }

    fn conn(&self) -> Result<(String, String), (u16, String)> {
        let mut s = self.st.lock().unwrap();
        if !Self::alive(&mut s) {
            return Err((404, "a sessão do agente acabou; comece uma nova".into()));
        }
        Ok((s.base.clone(), s.token.clone()))
    }

    /// POST a JSON body to `tot serve` (turns, cancel).
    pub fn post(&self, path: &str, body: &Map<String, Value>) -> Result<Value, (u16, String)> {
        let (base, token) = self.conn()?;
        let resp = http(Duration::from_secs(30))
            .post(&format!("{base}{path}"))
            .set("Authorization", &format!("Bearer {token}"))
            .send_json(Value::Object(body.clone()));
        read_json(resp)
    }

    /// Open the SSE stream of one session.
    pub fn events(&self, path: &str, after: Option<&str>) -> Result<ureq::Response, (u16, String)> {
        let (base, token) = self.conn()?;
        let url = match after {
            Some(a) if a.chars().all(|c| c.is_ascii_digit()) && !a.is_empty() => format!("{base}{path}?after={a}"),
            _ => format!("{base}{path}"),
        };
        http(Duration::from_secs(120))
            .get(&url)
            .set("Authorization", &format!("Bearer {token}"))
            .set("Accept", "text/event-stream")
            .call()
            .map_err(|e| match e {
                ureq::Error::Status(code, r) => (code, error_text(r)),
                e => (502, format!("o agente não respondeu: {e}")),
            })
    }
}

fn error_text(r: ureq::Response) -> String {
    let v: Value = r.into_json().unwrap_or(Value::Null);
    v.pointer("/error/message").and_then(|m| m.as_str()).unwrap_or("erro do agente").to_string()
}

fn read_json(resp: Result<ureq::Response, ureq::Error>) -> Result<Value, (u16, String)> {
    match resp {
        Ok(r) => r.into_json().map_err(|e| (502, e.to_string())),
        Err(ureq::Error::Status(code, r)) => Err((code, error_text(r))),
        Err(e) => Err((502, format!("o agente não respondeu: {e}"))),
    }
}

/// Download the Totality release for this machine into `bundled_bin()`,
/// checked against the release's `SHA256SUMS`.
pub fn install(progress: &mut dyn FnMut(u64, u64), cancel: Option<&std::sync::atomic::AtomicBool>) -> Result<(PathBuf, String), String> {
    let target = release_target().ok_or("o Totality só tem binários prontos para Linux (x86_64 e aarch64)")?;
    let api = crate::install::agent(Duration::from_secs(30));
    let rel: Value = api
        .get(&format!("https://api.github.com/repos/{TOT_REPO}/releases/latest"))
        .set("Accept", "application/vnd.github+json")
        .call()
        .map_err(crate::install::http_error)?
        .into_json()
        .map_err(|e| e.to_string())?;
    let tag = rel.get("tag_name").and_then(|t| t.as_str()).ok_or("release sem tag")?.to_string();
    let name = format!("tot-{tag}-{target}.tar.gz");
    let assets = rel.get("assets").and_then(|a| a.as_array()).cloned().unwrap_or_default();
    let url_of = |n: &str| {
        assets
            .iter()
            .find(|a| a.get("name").and_then(|x| x.as_str()) == Some(n))
            .and_then(|a| Some((a.get("browser_download_url")?.as_str()?.to_string(), a.get("size").and_then(|s| s.as_u64()).unwrap_or(0))))
    };
    let (url, size) = url_of(&name).ok_or_else(|| format!("a release {tag} não tem {name}"))?;
    let (sums_url, _) = url_of("SHA256SUMS").ok_or("a release não tem SHA256SUMS")?;
    let sums = api.get(&sums_url).call().map_err(crate::install::http_error)?.into_string().map_err(|e| e.to_string())?;
    let sha = sums
        .lines()
        .find_map(|l| {
            let mut it = l.split_whitespace();
            let (h, f) = (it.next()?, it.next()?);
            (f.trim_start_matches('*') == name).then(|| h.to_lowercase())
        })
        .ok_or_else(|| format!("SHA256SUMS não lista {name}"))?;
    let tmp = paths::state_dir().join("downloads").join(&name);
    let remote = crate::install::RemoteFile { path: name.clone(), size, sha256: sha };
    let mut cb = |_: &crate::install::RemoteFile, have: u64, total: u64| progress(have, total);
    crate::install::download_url(&url, &remote, &tmp, &mut cb, cancel).map_err(|e| e.to_string())?;
    let unpack = paths::state_dir().join("downloads").join(format!("tot-{tag}"));
    let _ = std::fs::remove_dir_all(&unpack);
    crate::llama::extract(&tmp, &unpack).map_err(|e| e.to_string())?;
    let found = walk_find(&unpack, &paths::exe_name("tot")).ok_or("o pacote não tem o binário tot")?;
    let dest = bundled_bin();
    std::fs::create_dir_all(dest.parent().unwrap()).map_err(|e| e.to_string())?;
    std::fs::copy(&found, &dest).map_err(|e| format!("não consegui copiar o tot: {e}"))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&dest, std::fs::Permissions::from_mode(0o755));
    }
    let _ = std::fs::remove_dir_all(&unpack);
    let _ = std::fs::remove_file(&tmp);
    Ok((dest, tag))
}

fn walk_find(dir: &Path, name: &str) -> Option<PathBuf> {
    for e in std::fs::read_dir(dir).ok()?.flatten() {
        let p = e.path();
        if p.is_dir() {
            if let Some(f) = walk_find(&p, name) {
                return Some(f);
            }
        } else if p.file_name().map(|n| n == name).unwrap_or(false) {
            return Some(p);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gateway_uses_loopback_for_unspecified_binds() {
        let a = Agent::new(String::new());
        a.set_gateway("0.0.0.0:8090".parse().unwrap());
        assert_eq!(*a.gateway.lock().unwrap(), "http://127.0.0.1:8090");
        a.set_gateway("100.64.1.2:8090".parse().unwrap());
        assert_eq!(*a.gateway.lock().unwrap(), "http://100.64.1.2:8090");
    }

    #[test]
    fn no_session_without_a_running_server() {
        let a = Agent::new(String::new());
        assert_eq!(a.post("/v1/sessions/x/turns", &Map::new()).unwrap_err().0, 404);
    }
}
