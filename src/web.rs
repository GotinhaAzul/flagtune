//! The HTTP side: the page, the JSON/SSE API and the OpenAI-compatible /v1
//! gateway in front of llama-server. Thread per connection, `Connection: close`.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use regex::Regex;
use serde_json::{json, Map, Value};

use crate::app::{explain, normalize_repo, App, Busy, Job, TERMINAL};
use crate::catalog;
use crate::library::{self, EntryExt};
use crate::presets;

const MAX_BODY: usize = 64 * 1024;
const MAX_GATEWAY_BODY: usize = 64 * 1024 * 1024;
/// A browser keeps at most 400 days of cookie.
const DEVICE_COOKIE_AGE: u32 = 400 * 24 * 3600;

const UI_HTML: &[u8] = include_bytes!("../web/ui.html");
const STATIC: &[(&str, &str, &[u8])] = &[
    ("kit.css", "text/css; charset=utf-8", include_bytes!("../web/lively/kit.css")),
    ("kit.js", "text/javascript; charset=utf-8", include_bytes!("../web/lively/kit.js")),
    ("sprites.js", "text/javascript; charset=utf-8", include_bytes!("../web/lively/sprites.js")),
    ("fonts/geist.woff2", "font/woff2", include_bytes!("../web/lively/fonts/geist.woff2")),
    ("fonts/geist-mono.woff2", "font/woff2", include_bytes!("../web/lively/fonts/geist-mono.woff2")),
];

/// The page's own modules, icons and manifest: nothing private, no pairing needed.
const APP_FILES: &[(&str, &str, &[u8])] = &[
    ("/app/app.css", "text/css; charset=utf-8", include_bytes!("../web/app/app.css")),
    ("/app/theme.js", "text/javascript; charset=utf-8", include_bytes!("../web/app/theme.js")),
    ("/app/phone-app.js", "text/javascript; charset=utf-8", include_bytes!("../web/app/phone-app.js")),
    ("/app/i18n.js", "text/javascript; charset=utf-8", include_bytes!("../web/app/i18n.js")),
    ("/app/pt-BR.js", "text/javascript; charset=utf-8", include_bytes!("../web/app/pt-BR.js")),
    ("/app/md.js", "text/javascript; charset=utf-8", include_bytes!("../web/app/md.js")),
    ("/app/files.js", "text/javascript; charset=utf-8", include_bytes!("../web/app/files.js")),
    ("/app/model.js", "text/javascript; charset=utf-8", include_bytes!("../web/app/model.js")),
    ("/app/tools.js", "text/javascript; charset=utf-8", include_bytes!("../web/app/tools.js")),
    ("/app/qr.js", "text/javascript; charset=utf-8", include_bytes!("../web/app/qr.js")),
    ("/app/icon-128.png", "image/png", include_bytes!("../icons/128x128.png")),
    ("/app/icon-256.png", "image/png", include_bytes!("../icons/256x256.png")),
    ("/app/icon-512.png", "image/png", include_bytes!("../icons/512x512.png")),
    ("/app/maskable-512.png", "image/png", include_bytes!("../icons/maskable-512.png")),
    ("/favicon.ico", "image/png", include_bytes!("../icons/32x32.png")),
    ("/manifest.webmanifest", "application/manifest+json", include_bytes!("../web/app/manifest.webmanifest")),
];

const EXPORT_FILES: &[(&str, &str)] = &[
    ("run.sh", "text/x-shellscript"),
    ("Modelfile", "text/plain"),
    ("profile.json", "application/json"),
    ("llama-swap.yaml", "text/yaml"),
];

pub struct Request {
    pub peer_loopback: bool,
    pub method: String,
    pub path: String,
    pub query: Vec<(String, String)>,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
    pub local_port: u16,
    /// Came in through the phone listener rather than the main one.
    pub shared: bool,
}

impl Request {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find(|(k, _)| k.eq_ignore_ascii_case(name)).map(|(_, v)| v.as_str())
    }
    fn q(&self, name: &str) -> Option<&str> {
        self.query.iter().find(|(k, _)| k == name).map(|(_, v)| v.as_str())
    }
}

fn pct_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        match b[i] {
            b'+' => out.push(b' '),
            b'%' if i + 2 < b.len() => match u8::from_str_radix(std::str::from_utf8(&b[i + 1..i + 3]).unwrap_or("zz"), 16) {
                Ok(v) => {
                    out.push(v);
                    i += 2;
                }
                Err(_) => out.push(b'%'),
            },
            c => out.push(c),
        }
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn read_request(stream: &mut BufReader<TcpStream>, local_port: u16, peer_loopback: bool) -> Result<Option<Request>, String> {
    let mut line = String::new();
    if stream.read_line(&mut line).map_err(|e| e.to_string())? == 0 {
        return Ok(None);
    }
    let mut parts = line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let target = parts.next().unwrap_or("/").to_string();
    let mut headers = Vec::new();
    let mut total = line.len();
    loop {
        let mut h = String::new();
        let n = stream.read_line(&mut h).map_err(|e| e.to_string())?;
        total += n;
        if n == 0 || h == "\r\n" || h == "\n" {
            break;
        }
        if total > 64 * 1024 {
            return Err("headers too large".into());
        }
        if let Some((k, v)) = h.split_once(':') {
            headers.push((k.trim().to_string(), v.trim().to_string()));
        }
    }
    let (path, qs) = target.split_once('?').map(|(a, b)| (a.to_string(), b.to_string())).unwrap_or((target.clone(), String::new()));
    let query = qs
        .split('&')
        .filter(|s| !s.is_empty())
        .map(|kv| {
            let (k, v) = kv.split_once('=').unwrap_or((kv, ""));
            (pct_decode(k), pct_decode(v))
        })
        .collect();
    let mut req = Request { method, path: pct_decode(&path), query, headers, body: Vec::new(), local_port, peer_loopback, shared: false };
    let len: usize = req.header("Content-Length").and_then(|v| v.parse().ok()).unwrap_or(0);
    if len > MAX_GATEWAY_BODY {
        return Err("body too large".into());
    }
    if len > 0 {
        let mut body = vec![0u8; len];
        stream.read_exact(&mut body).map_err(|e| e.to_string())?;
        req.body = body;
    }
    Ok(Some(req))
}

/// Writes one response on a connection.
pub struct Resp<'a> {
    out: &'a mut TcpStream,
    quiet: bool,
    method: String,
    path: String,
}

fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        201 => "Created",
        202 => "Accepted",
        204 => "No Content",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        302 => "Found",
        409 => "Conflict",
        413 => "Payload Too Large",
        500 => "Internal Server Error",
        502 => "Bad Gateway",
        503 => "Service Unavailable",
        _ => "",
    }
}

impl Resp<'_> {
    fn log(&self, status: u16) {
        if !self.quiet {
            eprintln!("{} {} {}", self.method, self.path, status);
        }
    }

    pub fn head(&mut self, status: u16, headers: &[(&str, String)]) -> std::io::Result<()> {
        self.log(status);
        let mut h =
            format!("HTTP/1.1 {} {}\r\nServer: flagtune/{}\r\nConnection: close\r\n", status, reason(status), crate::report::VERSION);
        for (k, v) in headers {
            h.push_str(&format!("{k}: {v}\r\n"));
        }
        h.push_str("\r\n");
        self.out.write_all(h.as_bytes())
    }

    pub fn bytes(&mut self, status: u16, body: &[u8], ctype: &str, extra: &[(&str, String)]) {
        let mut headers = vec![
            ("Content-Type", ctype.to_string()),
            ("Content-Length", body.len().to_string()),
            ("Cache-Control", "no-store".to_string()),
            ("X-Content-Type-Options", "nosniff".to_string()),
        ];
        headers.extend(extra.iter().map(|(k, v)| (*k, v.clone())));
        if self.head(status, &headers).is_ok() {
            let _ = self.out.write_all(body);
        }
    }

    pub fn json(&mut self, status: u16, data: &Value) {
        let body = serde_json::to_string(data).unwrap_or_default() + "\n";
        self.bytes(status, body.as_bytes(), "application/json; charset=utf-8", &[]);
    }

    fn v1_error(&mut self, status: u16, message: &str, kind: &str) {
        self.json(status, &json!({"error": {"message": message, "type": kind, "code": status}}));
    }
}

pub fn serve(listener: TcpListener, app: Arc<App>, stop: Arc<AtomicBool>, shared: bool) {
    for conn in listener.incoming() {
        if stop.load(Ordering::SeqCst) {
            break;
        }
        let Ok(stream) = conn else { continue };
        let app = app.clone();
        let _ = std::thread::Builder::new().name("flagtune-conn".into()).spawn(move || handle(stream, &app, shared));
    }
}

fn handle(stream: TcpStream, app: &Arc<App>, shared: bool) {
    let local_port = stream.local_addr().map(|a| a.port()).unwrap_or(0);
    let peer_loopback = stream.peer_addr().is_ok_and(|a| a.ip().is_loopback());
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let Ok(mut out) = stream.try_clone() else { return };
    let mut reader = BufReader::new(stream);
    let mut req = match read_request(&mut reader, local_port, peer_loopback) {
        Ok(Some(r)) => r,
        Ok(None) => return,
        Err(e) => {
            let mut r = Resp { out: &mut out, quiet: true, method: String::new(), path: String::new() };
            r.json(400, &json!({"error": e}));
            return;
        }
    };
    req.shared = shared;
    let _ = out.set_read_timeout(None);
    let quiet = std::env::var_os("FLAGTUNE_UI_QUIET").is_some() || (req.method == "GET" && req.path.starts_with("/api/"));
    let mut resp = Resp { out: &mut out, quiet, method: req.method.clone(), path: req.path.clone() };
    if !from_phone_app(app, &req) {
        return resp.json(403, &json!({"error": "Only the flagtune app may connect here."}));
    }
    match req.method.as_str() {
        "GET" | "HEAD" => get(app, &req, &mut resp),
        "POST" => post(app, &req, &mut resp),
        "OPTIONS" => {
            let _ = resp.head(204, &[("Allow", "GET, POST, OPTIONS".into())]);
        }
        _ => resp.json(405, &json!({"error": "method not allowed"})),
    }
    let _ = out.flush();
    let _ = out.shutdown(std::net::Shutdown::Write);
}

fn hidden(app: &App, path: &str) -> bool {
    app.cfg.api_only && !(path.starts_with("/v1/") || path == "/v1" || path == "/health")
}

include!(concat!(env!("OUT_DIR"), "/work_assets.rs"));

fn work_page(req: &Request, r: &mut Resp) {
    let security = [
        ("Content-Security-Policy", "default-src 'none'; script-src 'self' 'wasm-unsafe-eval'; style-src 'self' 'unsafe-inline'; worker-src 'self' blob:; connect-src 'self'; img-src 'self' blob: data:; font-src 'self' blob: data:; object-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'".into()),
        ("Referrer-Policy", "no-referrer".into()),
    ];
    match req.path.as_str() {
        "/work" | "/work/" => r.bytes(200, include_bytes!("../web/work/index.html"), "text/html; charset=utf-8", &security),
        path => {
            if let Some((_, mime, bytes)) = WORK_PAGES.iter().chain(WORK_ASSETS).find(|(name, _, _)| *name == path) {
                return r.bytes(200, bytes, mime, &security);
            }
            r.json(404, &json!({"error": "PDF assets not bundled; see docs/work.md"}));
        }
    }
}

/// The agent can edit files, so it must not be reachable via a LAN listener
/// or through a web page using a non-local DNS name for this machine.
fn local_agent_request(app: &App, req: &Request) -> bool {
    app.agent.local() && local_browser_request(req)
}

fn local_browser_request(req: &Request) -> bool {
    let Some(host) = req.header("Host") else { return false };
    let port = req.local_port;
    let valid = [format!("127.0.0.1:{port}"), format!("localhost:{port}"), format!("[::1]:{port}")]
        .iter()
        .any(|name| name.eq_ignore_ascii_case(host));
    let origin = req.header("Origin").is_none_or(|origin| origin.eq_ignore_ascii_case(&format!("http://{host}")));
    req.peer_loopback && valid && origin
}

/// This computer's own browser or tools. The Host check keeps a web page from
/// reaching the app through a DNS name of its own that points at 127.0.0.1.
fn this_computer(req: &Request) -> bool {
    let host = req.header("Host").unwrap_or("");
    let name = match host.strip_prefix('[') {
        Some(v6) => v6.split(']').next().unwrap_or(""),
        None => host.split(':').next().unwrap_or(""),
    };
    req.peer_loopback && (name.eq_ignore_ascii_case("localhost") || name == "127.0.0.1" || name == "::1")
}

fn paired(app: &App, req: &Request) -> bool {
    let cookies = req.header("Cookie").unwrap_or("");
    cookies.split(';').filter_map(|c| c.trim().split_once('=')).any(|(k, v)| k == crate::phone::COOKIE && app.phone.knows(v))
}

/// On a phone, 127.0.0.1 is open to every installed app; the flagtune app
/// proves itself with the secret it started us with.
fn from_phone_app(app: &App, req: &Request) -> bool {
    let secret = app.cfg.app_secret.as_bytes();
    let cookies = req.header("Cookie").unwrap_or("");
    secret.is_empty()
        || cookies
            .split(';')
            .filter_map(|c| c.trim().split_once('='))
            .any(|(k, v)| k == crate::phone_app::COOKIE && ct_eq(v.as_bytes(), secret))
}

/// Everything but the page itself, pairing and the /v1 gateway needs this.
fn trusted(app: &App, req: &Request) -> bool {
    this_computer(req) || paired(app, req)
}

fn needs_pairing(path: &str) -> bool {
    (path.starts_with("/api/") && path != "/api/pair") || path == "/work" || path.starts_with("/work/")
}

fn refuse_unpaired(path: &str, r: &mut Resp) {
    if path.starts_with("/work") {
        r.bytes(302, b"", "text/plain", &[("Location", "/#/pair".into())]);
    } else {
        r.json(401, &json!({"error": "Pair this device with flagtune first.", "pair": true}));
    }
}

/// Someone on the network, through the phone listener, asking for /v1 with no
/// key set: the gateway was never offered to them.
fn gateway_closed(app: &App, req: &Request) -> bool {
    req.shared && app.cfg.api_key.is_empty() && !trusted(app, req)
}

fn base_url(req: &Request) -> String {
    format!("http://{}", req.header("Host").map(String::from).unwrap_or_else(|| format!("127.0.0.1:{}", req.local_port)))
}

fn same_origin(req: &Request) -> bool {
    let Some(origin) = req.header("Origin") else { return true };
    let netloc = origin.split("://").nth(1).unwrap_or("").split('/').next().unwrap_or("");
    netloc == req.header("Host").unwrap_or("")
}

pub(crate) fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

fn authorized(app: &App, req: &Request) -> bool {
    let key = &app.cfg.api_key;
    if key.is_empty() {
        return true;
    }
    let auth = req.header("Authorization").unwrap_or("");
    let token =
        if auth.len() >= 7 && auth[..7].eq_ignore_ascii_case("bearer ") { auth[7..].trim() } else { req.header("X-Api-Key").unwrap_or("") };
    ct_eq(token.as_bytes(), key.as_bytes())
}

fn json_body(req: &Request) -> Result<Map<String, Value>, String> {
    if req.body.len() > MAX_BODY {
        return Err("the request is too large".into());
    }
    if req.body.is_empty() {
        return Ok(Map::new());
    }
    match serde_json::from_slice::<Value>(&req.body) {
        Ok(Value::Object(m)) => Ok(m),
        Ok(_) => Err("expected a JSON object".into()),
        Err(e) => Err(e.to_string()),
    }
}

// --------------------------------------------------------------------------
// GET

fn get(app: &Arc<App>, req: &Request, r: &mut Resp) {
    let path = req.path.as_str();
    if hidden(app, path) || (path.starts_with("/api/agent/") || path == "/api/agent") && !local_agent_request(app, req) {
        return r.json(404, &json!({"error": "not found"}));
    }
    if needs_pairing(path) && !trusted(app, req) {
        return refuse_unpaired(path, r);
    }
    if path == "/work" || path.starts_with("/work/") {
        return work_page(req, r);
    }
    if let Some((_, ct, body)) = APP_FILES.iter().find(|(p, _, _)| *p == path) {
        return r.bytes(200, body, ct, &[("Cache-Control", "no-cache".into())]);
    }
    match path {
        "/" | "/index.html" => return r.bytes(200, UI_HTML, "text/html; charset=utf-8", &[]),
        "/health" => {
            let st = app.runner.status();
            return r.json(200, &json!({"ok": true, "backend": st["state"], "model": st["model_id"]}));
        }
        "/api/state" => {
            if req.q("refresh") == Some("1") {
                app.hardware(true);
            }
            let mut state = app.state();
            state["chat_web_search"] = json!(can_search(app, req));
            state["this_computer"] = json!(this_computer(req));
            return r.json(200, &state);
        }
        "/api/models" => {
            return match app.browse() {
                Ok(v) => r.json(200, &v),
                Err(e) => r.json(500, &json!({"error": e})),
            }
        }
        "/api/tiers" => {
            let text = app.models().and_then(|m| catalog::load_tiers(None).map(|t| catalog::tiers_text(&t, &m)));
            return match text {
                Ok(t) => r.json(200, &json!({"text": t})),
                Err(e) => r.json(500, &json!({"error": e})),
            };
        }
        "/api/status" => {
            let st = app.runner.status();
            let ok = st["state"] == "running" && crate::context::health_ok(app.runner.port(), Duration::from_secs(2), 500);
            return r.json(
                200,
                &json!({"ok": ok, "state": st["state"], "model": st["served_name"], "context": st["context"], "uptime_s": st["uptime_s"]}),
            );
        }
        "/api/chats" => return r.json(200, &app.chats.list(req.q("q").unwrap_or(""))),
        "/api/phone" => return r.json(200, &app.phone.status()),
        "/api/scan" => return r.json(200, &app.scan(req.q("refresh") == Some("1"))),
        "/api/hf" => {
            let res = normalize_repo(req.q("repo").unwrap_or("")).and_then(|repo| app.hf_choices(&repo));
            return match res {
                Ok(v) => r.json(200, &v),
                Err(e) => r.json(400, &json!({"error": e, "hint": explain(&e)})),
            };
        }
        "/api/settings" => return r.json(200, &json!({"settings": crate::settings::load(), "llama": app.llama()})),
        "/api/llama" => {
            return match app.llama_plan() {
                Ok(v) => r.json(200, &json!({"plan": v, "llama": app.llama()})),
                Err(e) => r.json(502, &json!({"error": e, "hint": explain(&e), "llama": app.llama()})),
            };
        }
        "/api/connect" => {
            let run = app.runner.status();
            let mut models: Vec<Value> =
                app.library().into_iter().filter(|m| m.b("complete")).map(|m| json!({"id": m["id"], "name": m["name"]})).collect();
            models.sort_by_key(|m| m["id"] != run["model_id"]);
            let base = base_url(req);
            let key = !app.cfg.api_key.is_empty();
            return r.json(
                200,
                &json!({"base_url": format!("{base}/v1"), "models": models, "key_required": key, "autoload": app.cfg.autoload,
                        "snippets": library::connect_snippets(&base, &models, key)}),
            );
        }
        _ => {}
    }
    if let Some(rel) = path.strip_prefix("/lively/") {
        return match STATIC.iter().find(|(p, _, _)| *p == rel) {
            Some((_, ct, body)) => r.bytes(200, body, ct, &[("Cache-Control", "no-cache".into())]),
            None => r.json(404, &json!({"error": "not found"})),
        };
    }
    if let Some(id) = path.strip_prefix("/api/chats/") {
        return reply(r, app.chats.get(id));
    }
    if path.starts_with("/v1/") || path == "/v1" {
        return gateway_get(app, req, r);
    }
    let export = Regex::new(r"^/api/models/([\w.\-]+)/export(?:/(.+))?$").unwrap();
    if let Some(c) = export.captures(path) {
        return export_get(app, &c[1], c.get(2).map(|m| m.as_str()), r);
    }
    let tar = Regex::new(r"^/api/models/([\w.\-]+)\.tar$").unwrap();
    if let Some(c) = tar.captures(path) {
        return export_tar(app, &c[1], r);
    }
    if path == "/api/agent" {
        return r.json(200, &app.agent.status());
    }
    let agent_ev = Regex::new(r"^/api/agent/sessions/([\w.\-]+)/events$").unwrap();
    if let Some(c) = agent_ev.captures(path) {
        return agent_events(app, &c[1], req, r);
    }
    let jobs = Regex::new(r"^/api/jobs/([\w-]+)(/events)?$").unwrap();
    if let Some(c) = jobs.captures(path) {
        return match app.get_job(&c[1]) {
            None => r.json(404, &json!({"error": "job not found"})),
            Some(job) if c.get(2).is_some() => events(&job, r),
            Some(job) => r.json(200, &job.snapshot(200)),
        };
    }
    r.json(404, &json!({"error": "not found"}))
}

fn model_cards(app: &App) -> Vec<Value> {
    let st = app.runner.status();
    let mut cards: Vec<Value> = library::installed_models(&app.cfg.models_dir)
        .into_iter()
        .filter(|m| m.b("complete"))
        .map(|m| {
            let mine = st["model_id"].as_str() == Some(&m.s("id"));
            let loaded = st["state"] == "running" && mine;
            json!({
                "id": m["id"], "object": "model", "created": m.f("mtime") as i64, "owned_by": "flagtune",
                "name": m["name"], "quant": m["quant"], "context": m["context"], "tuned": m["tuned"],
                "decode_tok_s": m["decode_tok_s"], "loaded": loaded,
                "status": if loaded { "loaded" } else if mine && st["state"] == "starting" { "loading" } else { "available" },
            })
        })
        .collect();
    cards.sort_by_key(|c| (c["loaded"] != true, c.s("id")));
    cards
}

fn gateway_get(app: &App, req: &Request, r: &mut Resp) {
    if gateway_closed(app, req) || !authorized(app, req) {
        return r.v1_error(401, "missing or wrong API key (Authorization: Bearer <key>)", "invalid_request_error");
    }
    let path = req.path.as_str();
    if path == "/v1/models" || path == "/v1/models/" {
        return r.json(200, &json!({"object": "list", "data": model_cards(app)}));
    }
    if let Some(id) = path.strip_prefix("/v1/models/") {
        return match model_cards(app).into_iter().find(|c| c.s("id") == id) {
            Some(c) => r.json(200, &c),
            None => r.v1_error(404, &format!("model {id} is not installed"), "invalid_request_error"),
        };
    }
    if !app.runner.running() {
        return r.v1_error(
            503,
            "no model is running; start one in the flagtune UI or send a request naming an installed model",
            "unavailable",
        );
    }
    proxy(app, req, r, "GET", path, Vec::new());
}

fn export_get(app: &App, ident: &str, name: Option<&str>, r: &mut Resp) {
    let Some(entry) = app.find_installed(ident).filter(|e| e.opt("model_path").is_some()) else {
        return r.json(404, &json!({"error": "model not installed"}));
    };
    let server = app.llama()["server"].as_str().unwrap_or("llama-server").to_string();
    let Some(name) = name else {
        return r.json(200, &library::export_info(&entry, &server));
    };
    let Some((_, ctype)) = EXPORT_FILES.iter().find(|(n, _)| *n == name) else {
        return r.json(404, &json!({"error": "not found"}));
    };
    let text = match name {
        "run.sh" => library::run_script(&entry, false),
        "Modelfile" => library::modelfile(&entry, false),
        "llama-swap.yaml" => library::llama_swap(&entry, &server),
        _ => match entry.opt("profile_path").and_then(|p| std::fs::read_to_string(p).ok()) {
            Some(t) => t,
            None => return r.json(404, &json!({"error": "this model has not been tuned yet"})),
        },
    };
    let filename = if name == "Modelfile" { "Modelfile".to_string() } else { format!("{}-{}", entry.s("id"), name) };
    r.bytes(
        200,
        text.as_bytes(),
        &format!("{ctype}; charset=utf-8"),
        &[("Content-Disposition", format!("attachment; filename=\"{filename}\""))],
    );
}

fn export_tar(app: &App, ident: &str, r: &mut Resp) {
    let Some(entry) = app.find_installed(ident).filter(|e| e.b("complete")) else {
        return r.json(404, &json!({"error": "model not installed or incomplete"}));
    };
    let ok = r.head(
        200,
        &[
            ("Content-Type", "application/x-tar".into()),
            ("Content-Disposition", format!("attachment; filename=\"{}.tar\"", entry.s("id"))),
            ("Cache-Control", "no-store".into()),
        ],
    );
    if ok.is_ok() {
        let _ = library::stream_tar(&entry, r.out);
    }
}

fn events(job: &Job, r: &mut Resp) {
    let ok = r.head(
        200,
        &[
            ("Content-Type", "text/event-stream; charset=utf-8".into()),
            ("Cache-Control", "no-cache".into()),
            ("X-Accel-Buffering", "no".into()),
        ],
    );
    if ok.is_err() {
        return;
    }
    let mut last: u64 = u64::MAX;
    loop {
        let version =
            if last == u64::MAX { job.inner.lock().unwrap().version.wrapping_add(1) } else { job.wait(last, Duration::from_secs(15)) };
        let res = if version == last {
            r.out.write_all(b": ping\n\n")
        } else {
            let snap = job.snapshot(40);
            last = snap["version"].as_u64().unwrap_or(0);
            let data = serde_json::to_string(&snap).unwrap_or_default();
            let mut res = r.out.write_all(format!("event: progress\ndata: {data}\n\n").as_bytes());
            if res.is_ok() && TERMINAL.contains(&snap["stage"].as_str().unwrap_or("")) {
                let _ = r.out.write_all(b"event: end\ndata: {}\n\n");
                let _ = r.out.flush();
                return;
            }
            if res.is_ok() {
                res = r.out.flush();
            }
            res
        };
        if res.is_err() {
            return;
        }
    }
}

// --------------------------------------------------------------------------
// POST

fn post(app: &Arc<App>, req: &Request, r: &mut Resp) {
    let path = req.path.as_str();
    if hidden(app, path) || (path.starts_with("/api/agent/") || path == "/api/agent") && !local_agent_request(app, req) {
        return r.json(404, &json!({"error": "not found"}));
    }
    if path.starts_with("/v1/") {
        if gateway_closed(app, req) || !authorized(app, req) {
            return r.v1_error(401, "missing or wrong API key (Authorization: Bearer <key>)", "invalid_request_error");
        }
        return gateway_post(app, req, r, path);
    }
    if !same_origin(req) {
        return r.json(403, &json!({"error": "origin not allowed"}));
    }
    if needs_pairing(path) && !trusted(app, req) {
        return refuse_unpaired(path, r);
    }
    if let Some(id) = path.strip_prefix("/api/chats/") {
        return post_chat(app, id, req, r);
    }
    if path == "/api/chat/completions" {
        return gateway_post(app, req, r, "/v1/chat/completions");
    }
    let body = match json_body(req) {
        Ok(b) => b,
        Err(e) => return r.json(400, &json!({"error": format!("invalid JSON: {e}")})),
    };
    let bodyv = Value::Object(body.clone());
    match path {
        "/api/chat/web-search" => return chat_web_search(app, req, &bodyv, r),
        "/api/install" => return post_install(app, &bodyv, r),
        "/api/import/hf" => {
            let mut opts = pick(&bodyv, &["repo", "files", "quant", "name", "vision", "no_tune", "start", "preset", "dry_run"]);
            match normalize_repo(&bodyv.s("repo")) {
                Ok(repo) => opts["repo"] = json!(repo),
                Err(e) => return r.json(400, &json!({"error": e})),
            }
            if let Some(p) = bad_preset(&opts) {
                return r.json(400, &json!({"error": format!("unknown preset: {p}")}));
            }
            return job_reply(r, app.start_install(opts));
        }
        "/api/import/local" => return post_import_local(app, &bodyv, r),
        "/api/pair" => {
            let secret = match app.phone.pair(&bodyv.s("code"), &bodyv.s("name")) {
                Ok(s) => s,
                Err((code, msg)) => return r.json(code, &json!({"error": msg})),
            };
            // Plain HTTP on a home network, so no Secure attribute.
            let cookie = format!("{}={secret}; Path=/; Max-Age={DEVICE_COOKIE_AGE}; HttpOnly; SameSite=Strict", crate::phone::COOKIE);
            return r.bytes(200, b"{\"ok\": true}\n", "application/json; charset=utf-8", &[("Set-Cookie", cookie)]);
        }
        "/api/phone" => {
            let done = if bodyv.b("enabled") { app.share_with_phone() } else { app.phone.disable() };
            return reply(r, done.map(|_| app.phone.status()));
        }
        "/api/phone/code" => {
            app.phone.fresh_code(false);
            return r.json(200, &app.phone.status());
        }
        "/api/phone/forget" => return reply(r, app.phone.forget(&bodyv.s("id")).map(|_| app.phone.status())),
        "/api/stop" => {
            app.agent.stop();
            app.runner.stop();
            return r.json(200, &json!({"ok": true, "running": app.runner.status()}));
        }
        "/api/settings" => {
            if body.contains_key("agent_dir") && !local_agent_request(app, req) {
                return r.json(403, &json!({"error": "The agent folder can only be set from local Flagtune."}));
            }
            return post_settings(app, &body, r);
        }
        "/api/agent/install" => {
            return r.json(400, &json!({"error": "Totality comes with the Flagtune package; it is not downloaded separately."}));
        }
        "/api/agent/sessions" => {
            let running = app.runner.status();
            if running["state"] != "running" {
                return r.json(409, &json!({"error": "Start a model before using the agent."}));
            }
            let Some(model) = running["served_name"].as_str() else {
                return r.json(409, &json!({"error": "The running model did not provide a name."}));
            };
            if bodyv.opt("model").is_some_and(|requested| !requested.is_empty() && requested != model) {
                return r.json(409, &json!({"error": "The active model changed. Refresh and try again."}));
            }
            let context = running["context"].as_i64().unwrap_or(0);
            return match app.agent.create_session(model, context) {
                Ok(v) => r.json(201, &v),
                Err((code, msg)) => r.json(code, &json!({"error": msg})),
            };
        }
        "/api/agent/stop" => {
            app.agent.stop();
            return r.json(200, &json!({"ok": true}));
        }
        "/api/llama/install" => {
            if app.cfg.llama_bin.is_some() {
                return r.json(409, &json!({"error": "the llama.cpp folder was set with --llama-bin"}));
            }
            let backend = bodyv.opt("backend").filter(|b| !b.is_empty());
            if let Some(b) = &backend {
                if !matches!(b.as_str(), "cuda" | "vulkan" | "cpu" | "metal") {
                    return r.json(400, &json!({"error": format!("unknown backend: {b}")}));
                }
            }
            return job_reply(r, app.start_llama(json!({"backend": backend})));
        }
        _ => {}
    }
    let agent_call = Regex::new(r"^/api/agent/sessions/([\w.\-]+)/(turns|cancel)$").unwrap();
    if let Some(c) = agent_call.captures(path) {
        let res = if &c[2] == "turns" {
            let prompt = bodyv.s("prompt");
            if prompt.trim().is_empty() {
                return r.json(400, &json!({"error": "the message is empty"}));
            }
            app.agent.turn(&c[1], &prompt)
        } else {
            app.agent.cancel(&c[1])
        };
        return match res {
            Ok(v) => r.json(if &c[2] == "turns" { 202 } else { 200 }, &v),
            Err((code, msg)) => r.json(code, &json!({"error": msg})),
        };
    }
    let cancel = Regex::new(r"^/api/jobs/([\w-]+)/cancel$").unwrap();
    if let Some(c) = cancel.captures(path) {
        return match app.get_job(&c[1]) {
            None => r.json(404, &json!({"error": "job not found"})),
            Some(job) => {
                app.cancel_job(&job);
                r.json(200, &json!({"ok": true, "job_id": job.id}))
            }
        };
    }
    let action = Regex::new(r"^/api/models/([\w.\-]+)/(uninstall|start|tune|export)$").unwrap();
    if let Some(c) = action.captures(path) {
        let (ident, action) = (&c[1], &c[2]);
        if action == "uninstall" {
            return match app.uninstall_model(ident) {
                Ok(v) => r.json(200, &v),
                Err((code, msg)) => r.json(code, &json!({"error": msg})),
            };
        }
        let Some(entry) = app.find_installed(ident) else {
            return r.json(404, &json!({"error": "model not installed"}));
        };
        match action {
            "start" => return post_start(app, &entry, &bodyv, r),
            "tune" => {
                let preset = bodyv.opt("preset").filter(|p| !p.is_empty()).unwrap_or_else(|| app.cfg.preset.clone());
                if !presets::exists(&preset) {
                    return r.json(400, &json!({"error": format!("unknown preset: {preset}")}));
                }
                if !entry.b("complete") {
                    return r.json(409, &json!({"error": "this model's download is incomplete"}));
                }
                return job_reply(r, app.start_tune(&entry, json!({"preset": preset, "start": bodyv.b("start")})));
            }
            _ => {
                let dest = bodyv.s("dest").trim().to_string();
                if dest.is_empty() || !crate::paths::expand_user(&dest).is_absolute() {
                    return r.json(400, &json!({"error": "give an absolute destination folder, for example ~/models"}));
                }
                if !entry.b("complete") {
                    return r.json(409, &json!({"error": "this model's download is incomplete"}));
                }
                return job_reply(r, app.start_export(&entry, json!({"dest": dest, "move": bodyv.b("move")})));
            }
        }
    }
    r.json(404, &json!({"error": "not found"}))
}

fn reply(r: &mut Resp, result: Result<Value, (u16, String)>) {
    match result {
        Ok(v) => r.json(200, &v),
        Err((code, msg)) => r.json(code, &json!({"error": msg})),
    }
}

/// `/api/chats/<id>` saves, `/api/chats/<id>/delete` and `/api/chats/delete-all` remove.
fn post_chat(app: &App, rest: &str, req: &Request, r: &mut Resp) {
    if rest == "delete-all" {
        return reply(r, app.chats.delete_all());
    }
    if let Some(id) = rest.strip_suffix("/delete") {
        return reply(r, app.chats.delete(id));
    }
    if req.body.len() > crate::chats::MAX_CHAT {
        return r.json(413, &json!({"error": "This conversation is too large to save. Start a new one or remove photos."}));
    }
    match serde_json::from_slice::<Value>(&req.body) {
        Ok(Value::Object(body)) => reply(r, app.chats.save(rest, &body)),
        _ => r.json(400, &json!({"error": "expected a JSON object"})),
    }
}

fn pick(body: &Value, keys: &[&str]) -> Value {
    let mut m = Map::new();
    for k in keys {
        m.insert((*k).into(), body.get(*k).cloned().unwrap_or(Value::Null));
    }
    Value::Object(m)
}

fn bad_preset(opts: &Value) -> Option<String> {
    opts.opt("preset").filter(|p| !p.is_empty() && !presets::exists(p))
}

// Separate from the shared completion gateway: Work, Agent and /v1 never
// perform a lookup, even if their request body contains a similarly named field.
fn can_search(app: &App, req: &Request) -> bool {
    local_agent_request(app, req) || paired(app, req)
}

fn chat_web_search(app: &App, req: &Request, body: &Value, r: &mut Resp) {
    if !can_search(app, req) {
        return r.json(404, &json!({"error": "not found"}));
    }
    if req.header("Origin").is_none() || req.header("Sec-Fetch-Site").is_some_and(|site| site != "same-origin") {
        return r.json(403, &json!({"error": "Web search must be requested from the local Chat page."}));
    }
    let query = body["query"].as_str().unwrap_or("").trim();
    if query.is_empty() || query.chars().count() > 600 {
        return r.json(400, &json!({"error": "Keep the web search query to 600 characters or send without Web search."}));
    }
    let endpoint = crate::web_search::DUCKDUCKGO;
    #[cfg(test)]
    let endpoint = app.cfg.web_search_endpoint.as_deref().unwrap_or(endpoint);

    match crate::web_search::search(endpoint, query) {
        Ok(results) => r.json(200, &results),
        Err(message) => r.json(502, &json!({"error": message})),
    }
}

fn job_reply(r: &mut Resp, started: Result<Arc<Job>, Busy>) {
    match started {
        Ok(job) => r.json(202, &json!({"job_id": job.id, "events": format!("/api/jobs/{}/events", job.id)})),
        Err(Busy(id)) => r.json(409, &json!({"error": "another job is already running", "job_id": id})),
    }
}

fn post_install(app: &Arc<App>, body: &Value, r: &mut Resp) {
    let mut opts = pick(body, &["model", "quant", "context", "dry_run", "no_tune", "start", "vision", "preset"]);
    if let Some(p) = bad_preset(&opts) {
        return r.json(400, &json!({"error": format!("unknown preset: {p}")}));
    }
    if let (Some(model), Some(quant)) = (opts.opt("model").filter(|s| !s.is_empty()), opts.opt("quant").filter(|s| !s.is_empty())) {
        let preset = opts.opt("preset").filter(|p| !p.is_empty()).unwrap_or_else(|| app.cfg.preset.clone());
        let Ok(plan) = app.plan(Some(&model), Some(&quant), opts.i("context"), &preset) else {
            return r.json(400, &json!({"error": "unknown catalog model/quant"}));
        };
        let (vram, ram, unified) = app.budget();
        let grade = catalog::fit_grade(&plan.fit, vram, ram, unified);
        if grade == "no" && !opts.b("dry_run") && !body.b("force") {
            return r.json(
                409,
                &json!({"error": format!("this model does not fit this machine ({}); send force to download it anyway", plan.fit.reason), "grade": "no"}),
            );
        }
        if grade != "ok" {
            opts["start"] = json!(false); // do not auto-start tight or forced fits
        }
    }
    job_reply(r, app.start_install(opts));
}

fn post_import_local(app: &Arc<App>, body: &Value, r: &mut Resp) {
    let path = body.s("path").trim().to_string();
    if path.is_empty() {
        return r.json(400, &json!({"error": "give the path of a .gguf file or a folder"}));
    }
    let mode = body.opt("mode").filter(|m| !m.is_empty()).unwrap_or_else(|| "link".into());
    let name = body.s("name");
    if mode == "copy" {
        let opts = json!({"path": path, "name": name, "tune": body.b("tune"), "start": body.b("start"), "preset": body.opt("preset").filter(|p| !p.is_empty())});
        return job_reply(r, app.start_copy_import(opts));
    }
    if mode != "link" {
        return r.json(400, &json!({"error": format!("unknown mode: {mode}")}));
    }
    match library::register_local(&app.cfg.models_dir, &path, &name, None) {
        Ok(entry) => {
            app.forget_scan();
            r.json(201, &json!({"ok": true, "model": app.graded(entry)}))
        }
        Err(e) => {
            let msg = e.to_string();
            r.json(if msg.contains("already") { 409 } else { 400 }, &json!({"error": msg}))
        }
    }
}

fn post_start(app: &Arc<App>, entry: &Value, body: &Value, r: &mut Resp) {
    if app.graded(entry.clone())["grade"] == "no" && !body.b("force") {
        return r.json(409, &json!({"error": "this model does not fit this machine; send force to try anyway", "grade": "no"}));
    }
    if let Some(busy) = app.gpu_job() {
        if busy.stage() == "tuning" {
            return r.json(409, &json!({"error": "a tune is using the GPU; wait for it to finish", "job_id": busy.id}));
        }
    }
    if app.runner.status()["model_id"].as_str() != Some(&entry.s("id")) {
        app.agent.stop();
    }
    let (a, e) = (app.clone(), entry.clone());
    std::thread::spawn(move || a.ensure_running(&e));
    for _ in 0..40 {
        // let the state flip before answering
        if app.runner.status()["model_id"].as_str() == Some(&entry.s("id")) {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    r.json(202, &json!({"ok": true, "running": app.runner.status()}));
}

/// Remember the llama.cpp folder chosen in the app.
fn post_settings(app: &App, body: &Map<String, Value>, r: &mut Resp) {
    let mut update = Map::new();
    if let Some(v) = body.get("llama_bin") {
        let dir = v.as_str().unwrap_or("").trim().to_string();
        if dir.is_empty() {
            update.insert("llama_bin".into(), Value::Null);
        } else {
            let p = crate::paths::expand_user(&dir);
            if let Err(e) = crate::engine::find_binary(Some(&p.to_string_lossy()), "llama-server") {
                return r.json(400, &json!({"error": format!("no llama-server in that folder: {e}")}));
            }
            update.insert("llama_bin".into(), json!(p.to_string_lossy()));
        }
    }
    if let Some(v) = body.get("agent_dir") {
        let dir = v.as_str().unwrap_or("").trim().to_string();
        if dir.is_empty() {
            update.insert("agent_dir".into(), Value::Null);
        } else {
            let p = crate::paths::expand_user(&dir);
            if !p.is_absolute() {
                return r.json(400, &json!({"error": "use an absolute path, for example ~/projects/site"}));
            }
            let p = match crate::agent::check_workspace(&p) {
                Ok(p) => p,
                Err(e) => return r.json(400, &json!({"error": e})),
            };
            if let Err(e) = std::fs::create_dir_all(&p) {
                return r.json(400, &json!({"error": format!("cannot use that folder: {e}")}));
            }
            update.insert("agent_dir".into(), json!(p.to_string_lossy()));
        }
    }
    if let Err(e) = crate::settings::save(&update) {
        return r.json(500, &json!({"error": format!("cannot save: {e}")}));
    }
    if update.contains_key("agent_dir") {
        app.agent.stop();
    }
    r.json(200, &json!({"ok": true, "settings": crate::settings::load(), "llama": app.llama(), "agent": app.agent.status()}));
}

/// Relay the already-framed SSE stream without exposing the sidecar token.
fn agent_events(app: &App, id: &str, req: &Request, r: &mut Resp) {
    let Some(session) = app.agent.get(id) else {
        return r.json(404, &json!({"error": "the agent session ended; start a new one"}));
    };
    let after = req.q("after").or_else(|| req.header("Last-Event-ID")).and_then(|a| a.parse().ok()).unwrap_or(0);
    let mut stream = match session.events(after) {
        Ok(stream) => stream,
        Err((status, msg)) => return r.json(status, &json!({"error": msg})),
    };
    let headers = [("Content-Type", "text/event-stream".into()), ("Cache-Control", "no-store".into()), ("X-Accel-Buffering", "no".into())];
    if r.head(200, &headers).is_ok() && req.method != "HEAD" {
        let _ = std::io::copy(&mut stream, &mut r.out);
    }
}

fn gateway_post(app: &App, req: &Request, r: &mut Resp, path: &str) {
    let mut payload: Option<Value> = serde_json::from_slice(&req.body).ok();
    let name = payload.as_ref().and_then(|p| p.get("model")).and_then(|m| m.as_str()).filter(|s| !s.is_empty()).map(String::from);
    let entry = match app.route_model(name.as_deref()) {
        Ok(e) => e,
        Err((code, msg)) => return r.v1_error(code, &msg, "unavailable"),
    };
    let mut raw = req.body.clone();
    if let Some(Value::Object(p)) = payload.as_mut() {
        if name.is_none() {
            p.insert("model".into(), json!(entry.s("id")));
            raw = serde_json::to_vec(p).unwrap_or(raw);
        }
    }
    proxy(app, req, r, "POST", path, raw);
}

/// Forward to llama-server, streaming SSE through as it arrives.
fn proxy(app: &App, req: &Request, r: &mut Resp, method: &str, path: &str, body: Vec<u8>) {
    let _reply = app.reply_guard();
    let url = format!("http://127.0.0.1:{}{}", app.runner.port(), path);
    let agent = ureq::AgentBuilder::new().timeout_connect(Duration::from_secs(5)).timeout_read(Duration::from_secs(600)).build();
    let mut call = agent.request(method, &url);
    for key in ["Content-Type", "Accept", "Authorization"] {
        if let Some(v) = req.header(key) {
            call = call.set(key, v);
        }
    }
    if let Some(auth) = crate::phone_app::backend_auth().filter(|_| req.header("Authorization").is_none()) {
        call = call.set("Authorization", &auth);
    }
    if !body.is_empty() && req.header("Content-Type").is_none() {
        call = call.set("Content-Type", "application/json");
    }
    let stream = serde_json::from_slice::<Value>(&body).ok().map(|p| p.b("stream")).unwrap_or(false);
    let result = if body.is_empty() && method == "GET" { call.call() } else { call.send_bytes(&body) };
    let resp = match result {
        Ok(resp) => resp,
        Err(ureq::Error::Status(_, resp)) => resp,
        Err(e) => return r.json(502, &json!({"error": {"message": format!("backend unavailable: {e}"), "type": "unavailable"}})),
    };
    let status = resp.status();
    let mut headers: Vec<(&str, String)> = Vec::new();
    let names = resp.headers_names();
    let mut owned: Vec<(String, String)> = Vec::new();
    for n in &names {
        let low = n.to_lowercase();
        if matches!(low.as_str(), "transfer-encoding" | "connection" | "content-length" | "server" | "keep-alive") {
            continue;
        }
        if let Some(v) = resp.header(n) {
            owned.push((n.clone(), v.to_string()));
        }
    }
    let sse = stream || resp.header("Content-Type").map(|c| c.contains("text/event-stream")).unwrap_or(false);
    let mut reader = resp.into_reader();
    if sse {
        for (k, v) in &owned {
            headers.push((k.as_str(), v.clone()));
        }
        headers.push(("Cache-Control", "no-cache".into()));
        headers.push(("X-Accel-Buffering", "no".into()));
        if r.head(status, &headers).is_err() {
            return;
        }
        let mut buf = [0u8; 16384];
        loop {
            match reader.read(&mut buf) {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    if r.out.write_all(&buf[..n]).is_err() || r.out.flush().is_err() {
                        break;
                    }
                }
            }
        }
    } else {
        let mut data = Vec::new();
        let _ = reader.read_to_end(&mut data);
        for (k, v) in &owned {
            headers.push((k.as_str(), v.clone()));
        }
        headers.push(("Content-Length", data.len().to_string()));
        if r.head(status, &headers).is_ok() {
            let _ = r.out.write_all(&data);
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::app::{start_server, Config};
    use serde_json::{json, Value};

    struct Srv {
        base: String,
        app: std::sync::Arc<crate::app::App>,
        _dir: tempfile::TempDir,
    }

    fn server(f: impl FnOnce(&mut Config)) -> Srv {
        server_bound("127.0.0.1", f)
    }

    fn server_bound(host: &str, f: impl FnOnce(&mut Config)) -> Srv {
        let dir = tempfile::tempdir().unwrap();
        let mut cfg = Config {
            models_dir: dir.path().join("models"),
            state_dir: dir.path().join("state"),
            llama_bin: Some(dir.path().join("nollama").to_string_lossy().into()),
            ..Config::default()
        };
        f(&mut cfg);
        let (app, addr, _) = start_server(cfg, host, 0, false).unwrap();
        Srv { base: format!("http://127.0.0.1:{}", addr.port()), app, _dir: dir }
    }

    fn get(url: &str, headers: &[(&str, &str)]) -> (u16, Value) {
        let mut r = ureq::get(url);
        for (k, v) in headers {
            r = r.set(k, v);
        }
        match r.call() {
            Ok(resp) => (resp.status(), resp.into_json().unwrap_or(Value::Null)),
            Err(ureq::Error::Status(code, resp)) => (code, resp.into_json().unwrap_or(Value::Null)),
            Err(e) => panic!("{e}"),
        }
    }

    fn post(url: &str, body: Value, headers: &[(&str, &str)]) -> (u16, Value) {
        let mut r = ureq::post(url);
        for (k, v) in headers {
            r = r.set(k, v);
        }
        match r.send_json(body) {
            Ok(resp) => (resp.status(), resp.into_json().unwrap_or(Value::Null)),
            Err(ureq::Error::Status(code, resp)) => (code, resp.into_json().unwrap_or(Value::Null)),
            Err(e) => panic!("{e}"),
        }
    }

    #[test]
    fn serves_page_state_and_gateway() {
        let s = server(|_| {});
        let page = ureq::get(&format!("{}/", s.base)).call().unwrap();
        assert!(page.header("Content-Type").unwrap().starts_with("text/html"));
        assert!(page.into_string().unwrap().contains("flagtune"));
        let (code, st) = get(&format!("{}/api/state", s.base), &[]);
        assert_eq!(code, 200);
        assert_eq!(st["running"]["state"], "idle");
        assert_eq!(st["llama"]["ok"], false);
        assert!(st["llama"]["hint"].as_str().unwrap().contains("llama.cpp"));
        let (_, models) = get(&format!("{}/v1/models", s.base), &[]);
        assert_eq!(models, json!({"object": "list", "data": []}));
        let (code, err) = post(&format!("{}/v1/chat/completions", s.base), json!({"messages": []}), &[]);
        assert_eq!(code, 503);
        assert!(err["error"]["message"].as_str().unwrap().contains("no model installed"));
        assert_eq!(get(&format!("{}/lively/kit.js", s.base), &[]).0, 200);
        assert_eq!(get(&format!("{}/lively/../Cargo.toml", s.base), &[]).0, 404);
    }

    #[test]
    fn inside_the_phone_app_only_the_app_is_answered() {
        let s = server(|c| c.app_secret = "s3cret".into());
        let url = |p: &str| format!("{}{p}", s.base);
        for path in ["/", "/health", "/api/state", "/api/chats", "/v1/models", "/work"] {
            assert_eq!(get(&url(path), &[]).0, 403, "{path}");
            assert_eq!(get(&url(path), &[("Cookie", "flagtune_app=guess")]).0, 403, "{path}");
        }
        assert_eq!(post(&url("/api/chats/delete-all"), json!({}), &[]).0, 403);
        let app = ("Cookie", "other=1; flagtune_app=s3cret");
        let (code, state) = get(&url("/api/state"), &[app]);
        assert_eq!((code, &state["phone_app"]), (200, &json!(true)));
        assert_eq!(state["llama"]["can_install"], false);
        assert_eq!(get(&url("/v1/models"), &[app]).0, 200);
        assert!(!s.app.replying());
    }

    #[test]
    fn web_search_is_a_separate_local_chat_request() {
        use std::io::{BufRead, BufReader, Write};
        use std::sync::atomic::Ordering;

        let fake = crate::testserver::Fake::start();
        fake.route(
            "/search",
            "text/html",
            br#"
            <div class="result result--ad"><a class="result__a" href="https://example.org/ad">Ad</a></div>
            <div class="result results_links_deep">
              <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.org%2Fsource%3Fx%3D1%26y%3D2&amp;rut=ignored">Source &amp; facts</a>
              <a class="result__snippet">An <b>excerpt</b> &amp; evidence</a>
            </div>
            <div class="result"><a class="result__a" href="https://example.org/source?x=1&amp;y=2">Duplicate</a></div>
            <div class="result"><a class="result__a" href="/l/?uddg=javascript%3Aalert(1)">Bad scheme</a></div>
            "#,
        );
        let endpoint = format!("{}/search", fake.base);
        let s = server(|c| c.web_search_endpoint = Some(endpoint.clone()));
        let lan = server_bound("0.0.0.0", |c| c.web_search_endpoint = Some(endpoint.clone()));
        let headless = server(|c| {
            c.web_search_endpoint = Some(endpoint);
            c.api_only = true;
        });
        let path = "/api/chat/web-search";
        let route = format!("{}{path}", s.base);
        let body = json!({"query":"local & private?"});
        let here = [("Origin", s.base.as_str()), ("Sec-Fetch-Site", "same-origin")];
        let (_, state) = get(&format!("{}/api/state", s.base), &[]);
        assert_eq!(state["chat_web_search"], true);
        let (_, state) = get(&format!("{}/api/state", lan.base), &[]);
        assert_eq!(state["chat_web_search"], false);
        assert_eq!(post(&route, body.clone(), &[]).0, 403);
        assert_eq!(post(&route, body.clone(), &[("Origin", "http://other.example")]).0, 403);
        assert_eq!(post(&route, body.clone(), &[("Origin", &s.base), ("Sec-Fetch-Site", "cross-site")]).0, 403);
        assert_eq!(post(&format!("{}{path}", lan.base), body.clone(), &[("Origin", &lan.base)]).0, 404);
        assert_eq!(post(&format!("{}{path}", headless.base), body.clone(), &[("Origin", &headless.base)]).0, 404);
        assert_eq!(post(&route, json!({"query":" "}), &here).0, 400);
        assert_eq!(post(&route, json!({"query":"x".repeat(601)}), &here).0, 400);
        for path in ["/api/chat/completions", "/v1/chat/completions"] {
            let completion = json!({"messages":[{"role":"user","content":"hi"}], "web_search": body});
            assert_eq!(post(&format!("{}{path}", s.base), completion, &here).0, 503);
        }
        assert_eq!(fake.hits.load(Ordering::SeqCst), 0);
        let (code, result) = post(&route, body, &here);
        assert_eq!(code, 200);
        assert_eq!(
            result,
            json!({"results":[{"url":"https://example.org/source?x=1&y=2","title":"Source & facts","snippet":"An excerpt & evidence"}]})
        );
        assert_eq!(fake.hits.load(Ordering::SeqCst), 1);

        fake.route("/search", "text/html", br#"<form id="challenge-form"></form>"#);
        assert!(post(&route, json!({"query":"challenge"}), &here).1["error"].as_str().unwrap().contains("limited"));
        fake.route("/search", "text/html", br#"<div class="no-results__message">No results.</div>"#);
        assert_eq!(post(&route, json!({"query":"no matches"}), &here), (200, json!({"results": []})));
        fake.route("/search", "text/html", br#"<h1>Unexpected HTML</h1>"#);
        assert_eq!(post(&route, json!({"query":"changed markup"}), &here).0, 502);

        // Only the current query reaches the provider. Redirects are not followed.
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = format!("http://{}/search", listener.local_addr().unwrap());
        let provider = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut request = String::new();
            while reader.read_line(&mut request).unwrap() > 2 {}
            let query = request.split_whitespace().nth(1).unwrap().strip_prefix("/search?q=").unwrap();
            assert_eq!(super::pct_decode(query), "local & private?");
            assert!(!request.contains("never sent"));
            write!(stream, "HTTP/1.1 302 Found\r\nLocation: {}/search\r\nContent-Length: 0\r\nConnection: close\r\n\r\n", fake.base)
                .unwrap();
            fake
        });
        let s = server(|c| c.web_search_endpoint = Some(endpoint));
        let (status, err) =
            post(&format!("{}{path}", s.base), json!({"query":"local & private?", "history":["never sent"]}), &[("Origin", &s.base)]);
        assert_eq!(status, 502);
        assert!(err["error"].as_str().unwrap().contains("unavailable"));
        assert_eq!(provider.join().unwrap().hits.load(Ordering::SeqCst), 4);
    }

    /// The interface is English; a few pt-BR words that used to be on it must not come back.
    #[test]
    fn the_page_is_english() {
        let s = server(|_| {});
        let page = ureq::get(&format!("{}/", s.base)).call().unwrap().into_string().unwrap();
        let kit = ureq::get(&format!("{}/lively/kit.js", s.base)).call().unwrap().into_string().unwrap();
        assert!(page.contains("<html lang=\"en\">"));
        // Whole words only: `newConversation` is an identifier, not text.
        let says = |text: &str, word: &str| {
            text.match_indices(word).any(|(i, _)| {
                let before = text[..i].chars().next_back().is_none_or(|c| !c.is_alphanumeric());
                let after = text[i + word.len()..].chars().next().is_none_or(|c| !c.is_alphanumeric());
                before && after
            })
        };
        for marker in ["Modelos", "Conversa", "Apagar", "Baixar", "Escolher", "não", "Você", "Carregando"] {
            assert!(!says(&page, marker), "page still says {marker:?}");
            assert!(!says(&kit, marker), "kit.js still says {marker:?}");
        }
        let (_, st) = get(&format!("{}/api/state", s.base), &[]);
        assert!(!st["llama"]["hint"].as_str().unwrap().contains("não"));
    }

    #[test]
    fn blocks_cross_site_posts_and_checks_the_key() {
        let s = server(|c| c.api_key = "sekrit".into());
        let (code, _) = post(&format!("{}/api/stop", s.base), json!({}), &[("Origin", "http://evil.example")]);
        assert_eq!(code, 403);
        let host = s.base.trim_start_matches("http://").to_string();
        let origin = s.base.clone();
        let (code, _) = post(&format!("{}/api/stop", s.base), json!({}), &[("Origin", &origin), ("Host", &host)]);
        assert_eq!(code, 200);
        assert_eq!(get(&format!("{}/v1/models", s.base), &[]).0, 401);
        assert_eq!(get(&format!("{}/v1/models", s.base), &[("Authorization", "Bearer nope")]).0, 401);
        assert_eq!(get(&format!("{}/v1/models", s.base), &[("Authorization", "Bearer sekrit")]).0, 200);
        assert_eq!(get(&format!("{}/v1/models", s.base), &[("X-Api-Key", "sekrit")]).0, 200);
        // the page itself needs no key
        assert_eq!(get(&format!("{}/api/state", s.base), &[]).0, 200);
    }

    #[test]
    fn agent_routes_require_a_local_listener_host_and_origin() {
        let local = server(|_| {});
        let lan = server_bound("0.0.0.0", |_| {});
        let restricted = [
            (&lan, vec![], 403),
            (&local, vec![("Host", "outside.example")], 401),
            (&local, vec![("Origin", "http://outside.example")], 403),
        ];
        for (server, headers, settings) in restricted {
            assert_eq!(get(&format!("{}/api/agent", server.base), &headers).0, 404);
            assert_eq!(post(&format!("{}/api/agent/sessions", server.base), json!({}), &headers).0, 404);
            assert_eq!(post(&format!("{}/api/settings", server.base), json!({"agent_dir": "/somewhere"}), &headers).0, settings);
        }
        assert_eq!(get(&format!("{}/api/agent", local.base), &[]).0, 200);
        assert_eq!(post(&format!("{}/api/agent/sessions", local.base), json!({}), &[]).0, 409);
    }

    /// What a phone sees: `Host` is the network name, and there is no cookie yet.
    #[test]
    fn another_device_sees_nothing_until_it_pairs() {
        let s = server_bound("0.0.0.0", |_| {});
        let url = |path: &str| format!("{}{path}", s.base);
        let host = ("Host", "192.168.0.7:8190");
        for path in ["/api/state", "/api/chats", "/api/phone", "/api/settings", "/api/chats/some-chat"] {
            let (code, body) = get(&url(path), &[host]);
            assert_eq!((code, &body["pair"]), (401, &json!(true)), "{path}");
        }
        for path in ["/api/chats/some-chat", "/api/chats/delete-all", "/api/phone", "/api/phone/code", "/api/chat/completions", "/api/stop"]
        {
            assert_eq!(post(&url(path), json!({}), &[host]).0, 401, "{path}");
        }
        // Work sends a browser to the pairing page; the page itself has to open.
        let agent = ureq::AgentBuilder::new().redirects(0).build();
        let work = agent.get(&url("/work")).set("Host", host.1).call().unwrap();
        assert_eq!((work.status(), work.header("Location")), (302, Some("/#/pair")));
        assert_eq!(ureq::get(&url("/")).set("Host", host.1).call().unwrap().status(), 200);

        assert_eq!(post(&url("/api/pair"), json!({"code": "WRONG", "name": "x"}), &[host]).0, 403);
        let code = get(&url("/api/phone"), &[]).1["code"].as_str().unwrap().to_string();
        // Another website cannot pair on someone's behalf.
        assert_eq!(post(&url("/api/pair"), json!({"code": code}), &[host, ("Origin", "http://evil.example")]).0, 403);
        let paired = ureq::post(&url("/api/pair")).set("Host", host.1).send_json(json!({"code": code, "name": "Pocket"})).unwrap();
        let cookie = paired.header("Set-Cookie").unwrap().to_string();
        assert!(cookie.contains("HttpOnly") && cookie.contains("SameSite=Strict"), "{cookie}");
        let cookie = ("Cookie", cookie.split(';').next().unwrap());

        assert_eq!(get(&url("/api/state"), &[host, cookie]).1["this_computer"], false);
        assert_eq!(agent.get(&url("/work")).set("Host", host.1).set(cookie.0, cookie.1).call().unwrap().status(), 200);
        assert_eq!(post(&url("/api/pair"), json!({"code": code}), &[host]).0, 403, "a code works once");
        // Pairing is for the app; files on this computer stay out of reach.
        assert_eq!(get(&url("/api/agent"), &[host, cookie]).0, 404);
        assert_eq!(post(&url("/api/settings"), json!({"agent_dir": "/"}), &[host, cookie]).0, 403);

        let id = get(&url("/api/phone"), &[]).1["devices"][0]["id"].as_str().unwrap().to_string();
        assert_eq!(post(&url("/api/phone/forget"), json!({"id": id}), &[]).0, 200);
        assert_eq!(get(&url("/api/state"), &[host, cookie]).0, 401);
    }

    #[test]
    fn phone_access_opens_and_closes_its_own_listener() {
        let s = server(|_| {});
        let url = |path: &str| format!("{}{path}", s.base);
        let on = post(&url("/api/phone"), json!({"enabled": true}), &[]);
        assert_eq!((on.0, &on.1["enabled"]), (200, &json!(true)));
        let saved: Value = serde_json::from_slice(&std::fs::read(s._dir.path().join("state/devices.json")).unwrap()).unwrap();
        let shared = format!("http://127.0.0.1:{}", saved["port"]);
        let host = ("Host", "192.168.0.7:8190");
        assert_eq!(get(&format!("{shared}/api/state"), &[host]).0, 401);
        // The model gateway was never offered to the whole network.
        assert_eq!(get(&format!("{shared}/v1/models"), &[host]).0, 401);
        assert_eq!(post(&format!("{shared}/v1/chat/completions"), json!({}), &[host]).0, 401);
        assert_eq!(get(&url("/v1/models"), &[]).0, 200);

        assert_eq!(post(&url("/api/phone"), json!({"enabled": false}), &[]).1["enabled"], false);
        let port = saved["port"].as_u64().unwrap() as u16;
        let closed = (0..50).any(|_| {
            std::thread::sleep(std::time::Duration::from_millis(20));
            std::net::TcpStream::connect(("127.0.0.1", port)).is_err()
        });
        assert!(closed, "the phone port still answers");
    }

    #[test]
    fn conversations_are_kept_and_never_overwritten_by_an_older_copy() {
        let s = server(|_| {});
        let url = |path: &str| format!("{}/api/chats{path}", s.base);
        let chat = json!({"title": "Trip", "rev": 0, "messages": [{"role": "user", "content": "Pack an umbrella"}]});
        let (code, saved) = post(&url("/trip-1"), chat.clone(), &[]);
        assert_eq!(code, 200, "{saved}");
        assert_eq!(get(&url("/trip-1"), &[]).1["messages"][0]["content"], "Pack an umbrella");
        assert_eq!(post(&url("/trip-1"), chat, &[]).0, 409);
        assert_eq!(get(&url("?q=UMBRELLA"), &[]).1["chats"].as_array().unwrap().len(), 1);
        assert_eq!(get(&url("?q=sunscreen"), &[]).1["chats"].as_array().unwrap().len(), 0);
        assert_eq!(get(&url("/..%2Fdevices"), &[]).0 / 100, 4);
        assert_eq!(post(&url("/trip-1/delete"), json!({}), &[]).0, 200);
        assert_eq!(get(&url("/trip-1"), &[]).0, 404);
    }

    #[test]
    fn api_only_hides_the_app() {
        let s = server(|c| c.api_only = true);
        assert_eq!(get(&format!("{}/api/state", s.base), &[]).0, 404);
        assert_eq!(get(&format!("{}/health", s.base), &[]).0, 200);
        assert_eq!(get(&format!("{}/v1/models", s.base), &[]).0, 200);
    }

    #[test]
    fn links_lists_and_forgets_a_local_gguf() {
        let s = server(|_| {});
        let src = s._dir.path().join("weights");
        std::fs::create_dir_all(&src).unwrap();
        let gguf = src.join("Tiny-Model-Q4_K_M.gguf");
        crate::gguf::testutil::llama_gguf(&gguf, 4, 4096, 256, 4, 4, false, 60 << 20);
        let (code, r) = post(&format!("{}/api/import/local", s.base), json!({"path": gguf.to_string_lossy()}), &[]);
        assert_eq!(code, 201, "{r}");
        let id = r["model"]["id"].as_str().unwrap().to_string();
        assert_eq!(r["model"]["quant"], "Q4_K_M");
        let (_, models) = get(&format!("{}/v1/models", s.base), &[]);
        assert_eq!(models["data"][0]["id"], id.as_str());
        assert_eq!(models["data"][0]["status"], "available");
        let (code, _) = post(&format!("{}/api/import/local", s.base), json!({"path": gguf.to_string_lossy()}), &[]);
        assert_eq!(code, 409, "linking the same file twice is refused");
        let (code, info) = get(&format!("{}/api/models/{id}/export", s.base), &[]);
        assert_eq!(code, 200);
        assert!(info["command"].as_str().unwrap().contains("Tiny-Model-Q4_K_M.gguf"));
        let (code, _) = post(&format!("{}/api/models/{id}/uninstall", s.base), json!({}), &[]);
        assert_eq!(code, 200);
        assert!(gguf.exists(), "forgetting a linked model keeps the file");
        assert!(s.app.library().is_empty());
    }

    #[test]
    fn a_job_streams_to_the_end() {
        let s = server(|_| {});
        // No such repo on a dead endpoint: the job fails fast with a hint.
        std::env::set_var("HF_ENDPOINT", "http://127.0.0.1:9");
        let (code, r) = post(&format!("{}/api/import/hf", s.base), json!({"repo": "org/name", "quant": "Q4_K_M", "no_tune": true}), &[]);
        assert_eq!(code, 202, "{r}");
        let events = ureq::get(&format!("{}{}", s.base, r["events"].as_str().unwrap())).call().unwrap();
        assert!(events.header("Content-Type").unwrap().starts_with("text/event-stream"));
        let text = events.into_string().unwrap();
        assert!(text.contains("event: progress"));
        assert!(text.trim_end().ends_with("event: end\ndata: {}"));
        let (_, job) = get(&format!("{}/api/jobs/{}", s.base, r["job_id"].as_str().unwrap()), &[]);
        assert_eq!(job["stage"], "error");
        assert!(job["hint"].as_str().unwrap().contains("Hugging Face"), "{job}");
    }
}
