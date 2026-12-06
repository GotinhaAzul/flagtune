//! Settings the desktop app remembers between launches (`settings.json`).
//!
//! Only what a user sets from the UI lives here; command-line flags still win.

use serde_json::{Map, Value};

use crate::paths;

pub fn load() -> Map<String, Value> {
    std::fs::read_to_string(paths::settings_path())
        .ok()
        .and_then(|t| serde_json::from_str::<Value>(&t).ok())
        .and_then(|v| v.as_object().cloned())
        .unwrap_or_default()
}

pub fn save(update: &Map<String, Value>) -> std::io::Result<()> {
    let mut data = load();
    for (k, v) in update {
        if v.is_null() {
            data.remove(k);
        } else {
            data.insert(k.clone(), v.clone());
        }
    }
    let path = paths::settings_path();
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(path, serde_json::to_string_pretty(&Value::Object(data)).unwrap_or_default() + "\n")
}

/// The llama.cpp folder chosen in the app, if any.
pub fn llama_bin() -> Option<String> {
    load().get("llama_bin").and_then(|v| v.as_str()).map(String::from).filter(|s| !s.trim().is_empty())
}
