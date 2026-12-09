//! Best-effort DuckDuckGo HTML search for one plain-chat turn.
//! No API key, alternate providers, or result-page fetching.

use std::io::Read;
use std::time::Duration;

use scraper::{ElementRef, Html, Selector};
use serde_json::{json, Value};
use url::Url;

pub(crate) const DUCKDUCKGO: &str = "https://html.duckduckgo.com/html/";
const UNAVAILABLE: &str = "DuckDuckGo search is unavailable here. Open it in your browser or send without Web search.";
const BLOCKED: &str = "DuckDuckGo limited this request. Open it in your browser or send without Web search.";

pub(crate) fn search(endpoint: &str, query: &str) -> Result<Value, &'static str> {
    let agent = ureq::AgentBuilder::new().timeout(Duration::from_secs(10)).redirects(0).build();
    let response = agent.get(endpoint).set("Accept", "text/html").query("q", query).call().map_err(|error| match error {
        ureq::Error::Status(403 | 429, _) => BLOCKED,
        _ => UNAVAILABLE,
    })?;
    match response.status() {
        200 => {}
        202 => return Err(BLOCKED),
        _ => return Err(UNAVAILABLE),
    }
    const LIMIT: u64 = 512 * 1024;
    let mut bytes = Vec::new();
    response.into_reader().take(LIMIT + 1).read_to_end(&mut bytes).map_err(|_| UNAVAILABLE)?;
    if bytes.len() as u64 > LIMIT {
        return Err(UNAVAILABLE);
    }
    parse(&String::from_utf8_lossy(&bytes))
}

fn destination(href: &str) -> Option<Url> {
    let base = Url::parse("https://duckduckgo.com/").unwrap();
    let link = base.join(href).ok()?;
    let is_ddg = matches!(link.host_str(), Some("duckduckgo.com" | "html.duckduckgo.com" | "www.duckduckgo.com"));
    let result = if is_ddg && link.path().trim_end_matches('/') == "/l" {
        // Decode only the organic result's target, never follow the wrapper.
        let (_, target) = link.query_pairs().find(|(name, _)| name == "uddg")?;
        Url::parse(&target).ok()?
    } else {
        // Plain result targets must themselves be absolute URLs.
        Url::parse(href).ok()?
    };
    if !matches!(result.scheme(), "http" | "https")
        || result.host_str().is_none()
        || !result.username().is_empty()
        || result.password().is_some()
        || result.as_str().len() > 2048
    {
        return None;
    }
    Some(result)
}

fn plain_text(element: ElementRef<'_>, limit: usize) -> String {
    element.text().collect::<String>().split_whitespace().collect::<Vec<_>>().join(" ").chars().take(limit).collect()
}

fn parse(source: &str) -> Result<Value, &'static str> {
    let doc = Html::parse_document(source);
    let selector = |value| Selector::parse(value).unwrap();
    if doc.select(&selector("#challenge-form, #anomaly, .anomaly-modal__modal")).next().is_some() {
        return Err(BLOCKED);
    }
    let row = selector(".result:not(.result--ad)");
    let title = selector("a.result__a[href]");
    let snippet = selector(".result__snippet");
    let mut seen = std::collections::HashSet::new();
    let results: Vec<_> = doc
        .select(&row)
        .filter_map(|result| {
            let link = result.select(&title).next()?;
            let url = destination(link.value().attr("href")?)?;
            let title = plain_text(link, 160);
            if title.is_empty() || !seen.insert(url.clone()) {
                return None;
            }
            let snippet = result.select(&snippet).next().map_or_else(String::new, |el| plain_text(el, 480));
            Some(json!({"url": url.as_str(), "title": title, "snippet": snippet}))
        })
        .take(5)
        .collect();
    if results.is_empty() && doc.select(&selector(".no-results, .no-results__message")).next().is_none() {
        // A different or unexpected page is not evidence that nothing matched.
        return Err(UNAVAILABLE);
    }
    Ok(json!({"results": results}))
}
