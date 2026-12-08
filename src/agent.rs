//! A conversation uses one private, loopback-only Totality process. The
//! browser speaks Flagtune's existing JSON/SSE API; only this module holds
//! the sidecar's bearer token. The bundled agent has file tools, not a shell.

use std::collections::BTreeMap;
use std::io::{self, BufRead, BufReader, Read};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::process::{Child, Stdio};
use std::sync::{mpsc, Arc, Mutex};
use std::time::Duration;

use serde_json::{json, Value};

use crate::{paths, procs, settings};

const MAX_SESSIONS: usize = 3;
const SIDECAR: &str = "flagtune-totality";
const FILE_TOOLS: &str = "\"read\", \"grep\", \"glob\", \"write\", \"edit\", \"patch\", \"undo\"";
type AgentError = (u16, String);

/// Do not invoke a program found on PATH or use the person's own profile.
fn find_totality() -> Option<PathBuf> {
    if let Some(value) = std::env::var_os("FLAGTUNE_TOTALITY") {
        let candidate = PathBuf::from(value);
        return candidate.is_absolute().then_some(candidate).filter(|p| p.is_file());
    }
    let exe = std::env::current_exe().ok()?;
    let candidate = exe.parent()?.join(paths::exe_name(SIDECAR));
    candidate.is_file().then_some(candidate)
}

pub fn workspace() -> PathBuf {
    settings::load()
        .get("agent_dir")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(paths::expand_user)
        .unwrap_or_else(|| paths::state_dir().join("workspace"))
}

fn within(path: &Path, root: &Path) -> bool {
    // Canonical paths may still have different case on Windows.
    #[cfg(windows)]
    {
        let normalize = |path: &Path| PathBuf::from(path.to_string_lossy().to_lowercase());
        normalize(path).starts_with(normalize(root))
    }
    #[cfg(not(windows))]
    path.starts_with(root)
}

/// Reject a broad folder that covers the app's own state, executable, or per-session state.
pub fn check_workspace(root: &Path) -> Result<PathBuf, String> {
    #[cfg(windows)]
    if root.to_string_lossy().starts_with(r"\\") {
        return Err("Choose a local folder, not a network share.".into());
    }
    let root = paths::resolve(root);
    if within(&paths::resolve(&paths::state_dir()), &root)
        || std::env::current_exe().ok().is_some_and(|p| within(&paths::resolve(&p), &root))
        || find_totality().is_some_and(|p| within(&paths::resolve(&p), &root))
    {
        return Err("Choose a work folder that does not contain Flagtune or its data.".into());
    }
    Ok(root)
}

pub struct Session {
    sidecar_id: String,
    child: Mutex<Child>,
    client: ureq::Agent,
    addr: SocketAddr,
    bearer: String,
    // Stays alive until the sidecar is stopped; stores session snapshots for undo.
    _state: tempfile::TempDir,
}

impl Session {
    fn alive(&self) -> bool {
        matches!(self.child.lock().unwrap().try_wait(), Ok(None))
    }

    fn stop(&self) {
        procs::terminate(&mut self.child.lock().unwrap(), Duration::from_secs(2));
    }

    fn request(&self, method: &str, path: &str) -> ureq::Request {
        self.client.request(method, &format!("http://{}{}", self.addr, path)).set("Authorization", &self.bearer)
    }

    fn post(&self, path: &str, input: Value) -> Result<Value, AgentError> {
        self.request("POST", path)
            .timeout(Duration::from_secs(20))
            .send_json(input)
            .map_err(response_error)?
            .into_json()
            .map_err(|_| (502, "Totality returned an invalid response.".into()))
    }

    pub fn events(&self, after: u64) -> Result<Box<dyn Read + Send + Sync + 'static>, AgentError> {
        self.request("GET", &format!("/v1/sessions/{}/events?after={after}", self.sidecar_id))
            .set("Accept", "text/event-stream")
            .call()
            .map_err(response_error)
            .map(ureq::Response::into_reader)
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        self.stop();
    }
}

fn response_error(error: ureq::Error) -> AgentError {
    match error {
        ureq::Error::Status(code, response) => {
            let value: Value = response.into_json().unwrap_or_default();
            let msg = value["error"]["message"]
                .as_str()
                .or_else(|| value["message"].as_str())
                .unwrap_or("Totality could not complete the request.");
            (code, msg.chars().take(1024).collect())
        }
        ureq::Error::Transport(_) => (502, "The local Totality process did not answer.".into()),
    }
}

#[derive(Default)]
struct Sessions {
    // The public id is unique across processes, even if Totality's private ids collide.
    sequence: u64,
    active: BTreeMap<u64, Arc<Session>>,
}

pub struct Agent {
    gateway: Mutex<Option<SocketAddr>>,
    api_key: String,
    sessions: Mutex<Sessions>,
}

impl Agent {
    pub fn new(api_key: String) -> Self {
        Self { gateway: Mutex::new(None), api_key, sessions: Mutex::new(Sessions::default()) }
    }

    pub fn set_gateway(&self, addr: SocketAddr) {
        *self.gateway.lock().unwrap() = addr.ip().is_loopback().then_some(addr);
    }

    pub fn local(&self) -> bool {
        self.gateway.lock().unwrap().is_some()
    }

    pub fn status(&self) -> Value {
        let local = self.local();
        json!({
            "engine": "totality", "available": local && find_totality().is_some(), "can_install": false,
            "workspace": if local { workspace().to_string_lossy().into_owned() } else { String::new() },
            "sandboxed": false, "tools": "read,grep,glob,write,edit,patch,undo",
            "sessions": self.sessions.lock().unwrap().active.values().filter(|s| s.alive()).count(),
            "error": if !local { "Agent mode is only available in the local Flagtune window." } else {
                "Totality comes with the Flagtune desktop package."
            },
        })
    }

    pub fn stop(&self) {
        let all = std::mem::take(&mut self.sessions.lock().unwrap().active);
        for s in all.values() {
            s.stop();
        }
    }

    pub fn get(&self, id: &str) -> Option<Arc<Session>> {
        let idx: u64 = id.strip_prefix("agent-")?.parse().ok()?;
        let mut sessions = self.sessions.lock().unwrap();
        if sessions.active.get(&idx).is_some_and(|s| !s.alive()) {
            sessions.active.remove(&idx);
        }
        sessions.active.get(&idx).cloned()
    }

    pub fn create_session(&self, model: &str, context: i64) -> Result<Value, AgentError> {
        let local = self.gateway.lock().unwrap().ok_or((403, "Agent mode requires a loopback listener.".into()))?;
        let bin = find_totality().ok_or((503, "Totality is missing. Use a Flagtune package that includes the agent.".into()))?;
        let io_error = |_: io::Error| (500, "Could not prepare the local Totality process.".into());
        let root = check_workspace(&workspace()).map_err(|msg| (400, msg))?;
        std::fs::create_dir_all(&root).map_err(io_error)?;
        let state = tempfile::Builder::new().prefix("flagtune-agent-").tempdir().map_err(io_error)?;
        if within(&paths::resolve(state.path()), &root) {
            return Err((400, "Choose a work folder outside Flagtune's temporary agent data.".into()));
        }
        let conf = state.path().join("config");
        let token_file = state.path().join("bearer");
        std::fs::create_dir(&conf).map_err(io_error)?;
        let model_config = if context > 0 { format!("\n[model]\ncontext_window = {context}\n") } else { String::new() };
        let policy = format!(
            "[profile.flagtune]\npacks = []\ntools = [{FILE_TOOLS}]\n\n[gates]\nverify_detected = false\n\n[format]\non_edit = false\n\n[prompt]\nstate_block = \"off\"\nattach_named_files = false\n{model_config}"
        );
        std::fs::write(conf.join("config.toml"), policy).map_err(io_error)?;

        // Serialize startup and stop; bound the number of child processes even under concurrent callers.
        let mut sessions = self.sessions.lock().unwrap();
        sessions.active.retain(|_, session| session.alive());
        let mut command = procs::command(&bin);
        for (key, _) in std::env::vars_os() {
            let key_str = key.to_string_lossy().to_ascii_uppercase();
            if key_str.starts_with("TOT_") || key_str.starts_with("LH_") || key_str.ends_with("_PROXY") {
                command.env_remove(key);
            }
        }
        command
            // Launch in private state, not in a folder that could supply an
            // executable or library. Only the session gets the selected cwd.
            .current_dir(state.path())
            .env("PATH", state.path())
            .env("GIT_DIR", state.path().join("not-a-repository"))
            .env("TOT_CONFIG_DIR", &conf)
            .env("TOT_DATA_DIR", state.path().join("data"))
            .env("TOT_HOME", state.path())
            .env("TOT_API_KEY", &self.api_key)
            .env("NO_PROXY", "*")
            .args(["--endpoint", &format!("http://{local}"), "--model", model, "--profile", "flagtune"])
            .args(["--no-agents-md", "--path-jail", "--no-color", "serve", "--bind", "127.0.0.1:0", "--token-file"])
            .arg(&token_file)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        let mut child = procs::new_group(&mut command).spawn().map_err(io_error)?;
        let stdout = child.stdout.take().expect("piped stdout");
        let (tx, rx) = mpsc::sync_channel(1);
        std::thread::spawn(move || {
            let mut r = BufReader::new(stdout);
            let mut first = String::new();
            let _ = r.read_line(&mut first);
            let _ = tx.send(first);
            let _ = io::copy(&mut r, &mut io::sink());
        });
        let handshake = (|| -> Option<(SocketAddr, String)> {
            let value: Value = serde_json::from_str(&rx.recv_timeout(Duration::from_secs(12)).ok()?).ok()?;
            let addr: SocketAddr = value["listening"].as_str()?.strip_prefix("http://")?.parse().ok()?;
            if !addr.ip().is_loopback() || addr.port() == 0 {
                return None;
            }
            // Only ever read the file selected by Flagtune, not a child-supplied path.
            let token = std::fs::read_to_string(token_file).ok()?;
            let token = token.trim();
            if token.len() != 64 || !token.bytes().all(|c| c.is_ascii_hexdigit()) {
                return None;
            }
            Some((addr, format!("Bearer {token}")))
        })();
        let Some((addr, bearer)) = handshake else {
            procs::terminate(&mut child, Duration::from_secs(2));
            return Err((502, "Totality did not start its local server.".into()));
        };
        let client = ureq::AgentBuilder::new()
            .redirects(0)
            .try_proxy_from_env(false)
            .timeout_connect(Duration::from_secs(2))
            .timeout_read(Duration::from_secs(30))
            .build();
        let mut session = Session { sidecar_id: String::new(), child: Mutex::new(child), client, addr, bearer, _state: state };
        let created = session.post("/v1/sessions", json!({"cwd": root, "permission_mode": "accept-edits"}))?;
        session.sidecar_id = created["id"]
            .as_str()
            .filter(|id| !id.is_empty() && id.bytes().all(|c| c.is_ascii_alphanumeric() || matches!(c, b'.' | b'-' | b'_')))
            .ok_or((502, "Totality did not return a session id.".into()))?
            .into();
        if sessions.active.len() >= MAX_SESSIONS {
            if let Some((_, old)) = sessions.active.pop_first() {
                old.stop();
            }
        }
        sessions.sequence += 1;
        let idx = sessions.sequence;
        sessions.active.insert(idx, Arc::new(session));
        Ok(json!({"id": format!("agent-{idx}"), "model": model, "root": root, "sandboxed": false}))
    }

    pub fn turn(&self, id: &str, prompt: &str) -> Result<Value, AgentError> {
        let s = self.get(id).ok_or((404, "The agent session ended; start a new one.".into()))?;
        let res = s.post(&format!("/v1/sessions/{}/turns", s.sidecar_id), json!({"prompt": prompt}))?;
        let after = res["after"].as_u64().ok_or((502, "Totality did not return an event cursor.".into()))?;
        Ok(json!({"session_id": id, "after": after}))
    }

    pub fn cancel(&self, id: &str) -> Result<Value, AgentError> {
        let s = self.get(id).ok_or((404, "The agent session ended; start a new one.".into()))?;
        let res = s.post(&format!("/v1/sessions/{}/cancel", s.sidecar_id), json!({}))?;
        Ok(json!({"session_id": id, "cancelled": res["cancelled"]}))
    }
}
