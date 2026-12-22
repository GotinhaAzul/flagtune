//! Conversations, kept as one JSON file each in `<data dir>/chats`.
//!
//! They live with the server rather than in the browser so the same history
//! is there on the computer and on a paired phone. Nothing leaves the machine.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use serde_json::{json, Map, Value};

use crate::paths;

/// One conversation, attached photos included.
pub const MAX_CHAT: usize = 32 * 1024 * 1024;
const MAX_TITLE: usize = 120;

type ChatError = (u16, String);

struct Indexed {
    stamp: (f64, u64),
    meta: Value,
    /// Lower-case title and text, for search.
    text: String,
}

pub struct Chats {
    dir: PathBuf,
    index: Mutex<HashMap<String, Indexed>>,
}

fn valid_id(id: &str) -> bool {
    !id.is_empty() && id.len() <= 64 && id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
}

fn message_text(m: &Value) -> &str {
    m["content"].as_str().unwrap_or("")
}

/// Write next to the target, then rename: a crash never leaves half a chat.
pub(crate) fn write_private(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let dir = path.parent().unwrap_or(Path::new("."));
    std::fs::create_dir_all(dir)?;
    // tempfile creates it readable by the owner only.
    let mut tmp = tempfile::NamedTempFile::new_in(dir)?;
    std::io::Write::write_all(&mut tmp, bytes)?;
    tmp.persist(path).map(|_| ()).map_err(|e| e.error)
}

impl Chats {
    pub fn new(dir: PathBuf) -> Self {
        Chats { dir, index: Mutex::new(HashMap::new()) }
    }

    fn path(&self, id: &str) -> Result<PathBuf, ChatError> {
        if valid_id(id) {
            Ok(self.dir.join(format!("{id}.json")))
        } else {
            Err((400, "invalid conversation id".into()))
        }
    }

    fn read(&self, id: &str) -> Result<Value, ChatError> {
        let bytes = std::fs::read(self.path(id)?).map_err(|_| (404, "that conversation is no longer here".to_string()))?;
        serde_json::from_slice(&bytes).map_err(|_| (500, "that conversation's file is damaged".to_string()))
    }

    /// Re-read only the files that changed since the last listing.
    fn sync(&self, index: &mut HashMap<String, Indexed>) {
        let mut seen = Vec::new();
        for entry in std::fs::read_dir(&self.dir).into_iter().flatten().flatten() {
            let path = entry.path();
            let Some(id) = path.file_name().and_then(|n| n.to_str()).and_then(|n| n.strip_suffix(".json")).filter(|id| valid_id(id)) else {
                continue;
            };
            let stamp = (paths::mtime(&path), paths::file_size(&path));
            seen.push(id.to_string());
            if index.get(id).is_some_and(|i| i.stamp == stamp) {
                continue;
            }
            let Ok(chat) = self.read(id) else {
                index.remove(id);
                continue;
            };
            let messages = chat["messages"].as_array().cloned().unwrap_or_default();
            let mut text = chat["title"].as_str().unwrap_or("").to_lowercase();
            for m in &messages {
                text.push('\n');
                text.push_str(&message_text(m).to_lowercase());
            }
            let meta = json!({
                "id": id, "title": chat["title"], "created": chat["created"], "updated": chat["updated"],
                "rev": chat["rev"], "mode": chat["mode"], "messages": messages.len(),
            });
            index.insert(id.to_string(), Indexed { stamp, meta, text });
        }
        index.retain(|id, _| seen.iter().any(|s| s == id));
    }

    /// Newest first; every word of `query` must appear somewhere in the chat.
    pub fn list(&self, query: &str) -> Value {
        let mut index = self.index.lock().unwrap();
        self.sync(&mut index);
        let query = query.to_lowercase();
        let words: Vec<&str> = query.split_whitespace().collect();
        let mut out: Vec<Value> = index.values().filter(|i| words.iter().all(|w| i.text.contains(w))).map(|i| i.meta.clone()).collect();
        out.sort_by(|a, b| b["updated"].as_f64().unwrap_or(0.0).total_cmp(&a["updated"].as_f64().unwrap_or(0.0)));
        json!({"chats": out})
    }

    pub fn get(&self, id: &str) -> Result<Value, ChatError> {
        self.read(id)
    }

    /// Save a whole conversation. `rev` is the revision the page last saw: when
    /// another device saved in between, nothing is overwritten (409).
    pub fn save(&self, id: &str, body: &Map<String, Value>) -> Result<Value, ChatError> {
        let path = self.path(id)?;
        let Some(messages) = body.get("messages").and_then(Value::as_array) else {
            return Err((400, "a conversation needs messages".into()));
        };
        let _g = self.index.lock().unwrap();
        let old = if path.exists() { Some(self.read(id)?) } else { None };
        let rev = old.as_ref().and_then(|o| o["rev"].as_u64()).unwrap_or(0);
        if body.get("rev").and_then(Value::as_u64).unwrap_or(0) != rev {
            return Err((409, "this conversation changed on another device".into()));
        }
        let now = paths::now_secs();
        let title: String = body.get("title").and_then(Value::as_str).unwrap_or("").trim().chars().take(MAX_TITLE).collect();
        let chat = json!({
            "id": id,
            "title": if title.is_empty() { "New chat".to_string() } else { title },
            "created": old.as_ref().map(|o| o["created"].clone()).unwrap_or(json!(now)),
            "updated": now,
            "rev": rev + 1,
            "mode": if body.get("mode").and_then(Value::as_str) == Some("agent") { "agent" } else { "chat" },
            "messages": messages,
        });
        let bytes = serde_json::to_vec(&chat).map_err(|e| (500, e.to_string()))?;
        write_private(&path, &bytes).map_err(|e| (500, format!("cannot save the conversation: {e}")))?;
        Ok(json!({"id": id, "title": chat["title"], "rev": rev + 1, "updated": now}))
    }

    pub fn delete(&self, id: &str) -> Result<Value, ChatError> {
        let path = self.path(id)?;
        let _g = self.index.lock().unwrap();
        std::fs::remove_file(path).map_err(|_| (404, "that conversation is no longer here".to_string()))?;
        Ok(json!({"ok": true}))
    }

    pub fn delete_all(&self) -> Result<Value, ChatError> {
        let mut index = self.index.lock().unwrap();
        self.sync(&mut index);
        let mut n = 0;
        for id in index.keys() {
            std::fs::remove_file(self.path(id)?).map_err(|e| (500, format!("cannot delete a conversation: {e}")))?;
            n += 1;
        }
        Ok(json!({"ok": true, "deleted": n}))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn body(v: Value) -> Map<String, Value> {
        v.as_object().unwrap().clone()
    }

    #[test]
    fn saves_lists_searches_and_deletes() {
        let dir = tempfile::tempdir().unwrap();
        let c = Chats::new(dir.path().join("chats"));
        assert_eq!(c.list("")["chats"].as_array().unwrap().len(), 0);
        let msgs = json!([{"role": "user", "content": "Bolo de FUBÁ"}, {"role": "assistant", "content": "Mix the eggs"}]);
        let r = c.save("a-1", &body(json!({"title": " Cake ", "messages": msgs}))).unwrap();
        assert_eq!((r["rev"].as_u64(), r["title"].as_str()), (Some(1), Some("Cake")));
        c.save("b", &body(json!({"messages": []}))).unwrap();
        assert_eq!(c.list("")["chats"][0]["id"], "b", "newest first");
        assert_eq!(c.list("fubá eggs")["chats"][0]["id"], "a-1");
        assert_eq!(c.list("fubá car")["chats"].as_array().unwrap().len(), 0);
        assert_eq!(c.get("a-1").unwrap()["messages"], msgs);
        c.delete("a-1").unwrap();
        assert_eq!(c.get("a-1").unwrap_err().0, 404);
        assert_eq!(c.delete_all().unwrap()["deleted"], 1);
        assert_eq!(c.list("")["chats"].as_array().unwrap().len(), 0);
    }

    #[test]
    fn never_overwrites_a_newer_revision_or_leaves_the_folder() {
        let dir = tempfile::tempdir().unwrap();
        let c = Chats::new(dir.path().join("chats"));
        c.save("x", &body(json!({"messages": []}))).unwrap();
        c.save("x", &body(json!({"messages": [], "rev": 1, "title": "phone"}))).unwrap();
        assert_eq!(c.save("x", &body(json!({"messages": [], "rev": 1, "title": "laptop"}))).unwrap_err().0, 409);
        assert_eq!(c.get("x").unwrap()["title"], "phone");
        for id in ["", "../x", "a/b", "a.b", "a\\b", &"x".repeat(65)] {
            assert_eq!(c.save(id, &body(json!({"messages": []}))).unwrap_err().0, 400, "{id}");
        }
    }
}
