//! Opt-in search for a single plain-chat turn. No page fetching or model tools.

use std::io::Read;
use std::time::Duration;

use serde_json::{json, Value};

pub(crate) const BRAVE: &str = "https://api.search.brave.com/res/v1/web/search";

pub(crate) fn search(endpoint: &str, key: &str, query: &str) -> Result<Value, &'static str> {
    let agent = ureq::AgentBuilder::new().timeout(Duration::from_secs(10)).redirects(0).build();
    let response = agent
        .get(endpoint)
        .set("X-Subscription-Token", key)
        .set("Accept", "application/json")
        .query("q", query)
        .query("count", "5")
        .query("text_decorations", "false")
        .call()
        .map_err(|e| match e {
            ureq::Error::Status(401 | 403, _) => "Brave rejected the API key. Check it in Chat settings.",
            ureq::Error::Status(429, _) => "Brave's search limit was reached. Try again later.",
            _ => "Couldn't reach Brave Search. Try again or send without Web search.",
        })?;
    if response.status() != 200 {
        return Err("Brave Search returned an unexpected response.");
    }
    let mut bytes = Vec::new();
    const LIMIT: u64 = 256 * 1024;
    response.into_reader().take(LIMIT + 1).read_to_end(&mut bytes).map_err(|_| "Couldn't read the Brave Search response.")?;
    if bytes.len() as u64 > LIMIT {
        return Err("Brave Search returned too much data.");
    }
    let data: Value = serde_json::from_slice(&bytes).map_err(|_| "Brave Search returned invalid data.")?;
    let results: Vec<_> = data["web"]["results"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|row| {
            let url = row["url"].as_str()?;
            if !(url.starts_with("https://") || url.starts_with("http://")) || url.len() > 2048 {
                return None;
            }
            let bounded = |k: &str, limit| row[k].as_str().unwrap_or("").chars().take(limit).collect::<String>();
            Some(json!({"url": url, "title": bounded("title", 160), "snippet": bounded("description", 480)}))
        })
        .take(5)
        .collect();
    Ok(json!({"results": results}))
}
