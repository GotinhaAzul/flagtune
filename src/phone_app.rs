//! Running inside the Android app (`android/`).
//!
//! The app starts this same binary as `flagtune ui` next to its WebView and
//! talks to it over 127.0.0.1. Every other app on a phone can reach that
//! address too, so the shell hands over a secret for this run and nothing is
//! answered without it.

use std::io::{Read, Write};
use std::sync::Arc;
use std::time::Duration;

use serde_json::{json, Value};

use crate::app::App;

/// Set by the shell: the secret its WebView sends back as a cookie.
pub const SECRET_ENV: &str = "FLAGTUNE_APP_SECRET";
/// The same idea for llama-server, which reads this name itself.
pub const BACKEND_KEY_ENV: &str = "LLAMA_API_KEY";
pub const COOKIE: &str = "flagtune_app";

fn env(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.is_empty())
}

pub fn secret() -> String {
    env(SECRET_ENV).unwrap_or_default()
}

/// The `Authorization` header our own llama-server expects, if it has a key.
pub fn backend_auth() -> Option<String> {
    env(BACKEND_KEY_ENV).map(|k| format!("Bearer {k}"))
}

/// What the shell shows in its notification while the page is out of sight.
fn working(app: &App) -> Value {
    if let Some(job) = app.active_jobs().first() {
        return json!({"event": "busy", "kind": job.kind, "stage": job.stage(), "percent": job.get("percent").as_f64().unwrap_or(0.0) as i64});
    }
    if app.replying() || app.runner.status()["state"] == "starting" {
        return json!({"event": "busy", "kind": "reply", "stage": "", "percent": 0});
    }
    json!({"event": "idle"})
}

fn say(event: &Value) {
    println!("flagtune-app {event}");
    let _ = std::io::stdout().flush();
}

/// Tell the shell where the page is and when work starts or ends, one JSON
/// line each; stop with the shell, whose end closes our stdin.
pub fn attach(app: Arc<App>, base: &str) {
    say(&json!({"event": "ready", "url": base}));
    let a = app.clone();
    std::thread::spawn(move || {
        let mut last = json!({"event": "idle"});
        loop {
            let now = working(&a);
            if now != last {
                say(&now);
                last = now;
            }
            std::thread::sleep(Duration::from_millis(700));
        }
    });
    std::thread::spawn(move || {
        let _ = std::io::stdin().lock().read_to_end(&mut Vec::new());
        app.shutdown();
        std::process::exit(0);
    });
}
