//! Speculative decoding stage: does drafting pay on this model and machine?
//!
//! llama-bench cannot draft, and whether a draft pays depends on the workload:
//! n-gram lookup wins big when the answer repeats the prompt (editing code,
//! quoting a document) and costs a little when it does not. So the stage loads
//! llama-server once per spec type and times two real requests through it:
//! a code edit that mostly echoes its input and free prose. A type is kept only
//! when it helps overall and does not slow the prose down; otherwise the
//! profile stays without speculation.

use std::path::Path;
use std::process::Stdio;
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use crate::context::{free_port, health_ok, server_command};
use crate::gguf::ModelInfo;
use crate::planner::Candidate;
use crate::procs;
use crate::progress::{Event, Progress};

/// Overall gain a spec type must show to be kept.
pub const MIN_GAIN: f64 = 1.05;
/// Prose may not get slower than this, whatever the code edit gains.
pub const MIN_PROSE: f64 = 0.97;
/// Context the measuring server loads with (the requests are short).
pub const MEASURE_CTX: i64 = 8192;
const CODE_TOKENS: i64 = 320;
const PROSE_TOKENS: i64 = 224;

#[derive(Debug, Clone, PartialEq)]
pub struct SpecConfig {
    pub name: String,
    pub args: Vec<String>,
    /// Needs memory of its own (a draft head or model): load-check at full context.
    pub needs_memory: bool,
}

impl SpecConfig {
    fn new(name: &str, args: &[&str], needs_memory: bool) -> Self {
        SpecConfig { name: name.into(), args: args.iter().map(|s| s.to_string()).collect(), needs_memory }
    }
}

#[derive(Debug, Clone, Default)]
pub struct Speed {
    pub code: f64,
    pub prose: f64,
    /// Accepted / drafted tokens over both requests (0 without drafting).
    pub accept: f64,
}

#[derive(Debug, Clone)]
pub struct SpecRow {
    pub name: String,
    pub args: Vec<String>,
    pub speed: Option<Speed>,
    pub error: String,
    /// Overall gain against no speculation (geometric mean of both requests).
    pub gain: f64,
    pub prose_ratio: f64,
}

#[derive(Debug, Clone, Default)]
pub struct SpecOutcome {
    pub rows: Vec<SpecRow>,
    pub chosen: Option<SpecRow>,
    pub elapsed_s: f64,
    pub stopped: String,
}

impl SpecOutcome {
    pub fn args(&self) -> Vec<String> {
        self.chosen.as_ref().map(|c| c.args.clone()).unwrap_or_default()
    }
}

/// `--spec-type` values this llama-server accepts, from its `--help`.
pub fn supported_types(help: &str) -> Vec<String> {
    for line in help.lines() {
        let t = line.trim_start();
        if let Some(rest) = t.strip_prefix("--spec-type") {
            let list = rest.split_whitespace().next().unwrap_or("");
            return list.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty() && s != "none").collect();
        }
    }
    vec![]
}

pub fn server_help(server: &Path) -> String {
    procs::command(server)
        .arg("--help")
        .stdin(Stdio::null())
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).into_owned() + &String::from_utf8_lossy(&o.stderr))
        .unwrap_or_default()
}

/// The GGUF carries multi-token-prediction layers (`<arch>.nextn_predict_layers`).
pub fn has_mtp(model: &ModelInfo) -> bool {
    model.metadata.get(&format!("{}.nextn_predict_layers", model.arch)).map(|v| v.as_int(0) > 0).unwrap_or(false)
}

/// Spec types worth timing for this model: the n-gram lookups everywhere,
/// the model's own MTP head when it has one. The baseline comes first.
pub fn configs(model: &ModelInfo, supported: &[String]) -> Vec<SpecConfig> {
    let has = |t: &str| supported.iter().any(|s| s == t);
    let mut out = vec![SpecConfig::new("none", &[], false)];
    if has("draft-mtp") && has_mtp(model) {
        out.push(SpecConfig::new("mtp-2", &["--spec-type", "draft-mtp", "--spec-draft-n-max", "2"], true));
        out.push(SpecConfig::new("mtp-3", &["--spec-type", "draft-mtp", "--spec-draft-n-max", "3"], true));
    }
    if has("ngram-simple") {
        out.push(SpecConfig::new("ngram-simple", &["--spec-type", "ngram-simple"], false));
    }
    if has("ngram-mod") {
        out.push(SpecConfig::new("ngram-mod", &["--spec-type", "ngram-mod"], false));
    }
    if out.len() == 1 {
        return vec![];
    }
    out
}

pub type MeasureFn<'a> = dyn Fn(&SpecConfig) -> Result<Speed, String> + 'a;

/// Time every config, baseline first, and keep the best one that pays.
pub fn choose(configs: &[SpecConfig], budget_s: f64, measure: &MeasureFn, say: &mut dyn FnMut(&str)) -> SpecOutcome {
    choose_with_progress(configs, budget_s, measure, &mut Progress::new(say, false))
}

pub(crate) fn choose_with_progress(configs: &[SpecConfig], budget_s: f64, measure: &MeasureFn, progress: &mut Progress<'_>) -> SpecOutcome {
    let t0 = Instant::now();
    let mut out = SpecOutcome { stopped: "done".into(), ..Default::default() };
    let mut base: Option<Speed> = None;
    for (i, cfg) in configs.iter().enumerate() {
        if i > 0 && base.is_none() {
            out.stopped = "no baseline".into();
            break;
        }
        // The first load tells how long each one takes; leave room for one more.
        if i > 1 && t0.elapsed().as_secs_f64() * (i as f64 + 1.0) / i as f64 > budget_s {
            out.stopped = "budget".into();
            break;
        }
        progress.emit(Event::Spec { name: cfg.name.clone() });
        progress.note(&format!("spec     {}", cfg.name));
        let mut row =
            SpecRow { name: cfg.name.clone(), args: cfg.args.clone(), speed: None, error: String::new(), gain: 0.0, prose_ratio: 0.0 };
        match measure(cfg) {
            Ok(s) if s.code > 0.0 && s.prose > 0.0 => {
                if let Some(b) = &base {
                    row.prose_ratio = s.prose / b.prose;
                    row.gain = (s.code / b.code * row.prose_ratio).sqrt();
                } else {
                    row.gain = 1.0;
                    row.prose_ratio = 1.0;
                    base = Some(s.clone());
                }
                let accept = if s.accept > 0.0 { format!("  accept {:.0}%", s.accept * 100.0) } else { String::new() };
                progress.note(&format!(
                    "  -> code {:.1}  prose {:.1} tok/s{}  ({:+.0}%)",
                    s.code,
                    s.prose,
                    accept,
                    (row.gain - 1.0) * 100.0
                ));
                row.speed = Some(s);
            }
            Ok(_) => {
                row.error = "no tokens timed".into();
                progress.note("  rejected: no tokens timed");
            }
            Err(e) => {
                progress.note(&format!("  rejected: {}", e.lines().next().unwrap_or("")));
                row.error = e;
            }
        }
        progress.emit(Event::SpecResult {
            code: row.speed.as_ref().map(|r| r.code),
            prose: row.speed.as_ref().map(|r| r.prose),
            error: row.error.lines().next().unwrap_or_default().into(),
        });
        out.rows.push(row);
    }
    out.chosen = out
        .rows
        .iter()
        .skip(1)
        .filter(|r| r.speed.is_some() && r.gain >= MIN_GAIN && r.prose_ratio >= MIN_PROSE)
        .max_by(|a, b| a.gain.partial_cmp(&b.gain).unwrap_or(std::cmp::Ordering::Equal))
        .cloned();
    out.elapsed_s = t0.elapsed().as_secs_f64();
    out
}

const CODE_SOURCE: &str = r#"import csv
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Row:
    name: str
    city: str
    amount: float
    paid: bool


def parse_row(raw: dict) -> Row:
    name = raw.get("name", "").strip()
    city = raw.get("city", "").strip().title()
    amount = float(raw.get("amount", "0").replace(",", "."))
    paid = raw.get("paid", "").strip().lower() in ("1", "yes", "true")
    return Row(name=name, city=city, amount=amount, paid=paid)


def load(path: Path) -> list[Row]:
    with path.open(newline="", encoding="utf-8") as fh:
        return [parse_row(r) for r in csv.DictReader(fh)]


def totals_by_city(rows: list[Row]) -> dict[str, float]:
    out: dict[str, float] = {}
    for row in rows:
        if not row.paid:
            continue
        out[row.city] = out.get(row.city, 0.0) + row.amount
    return dict(sorted(out.items(), key=lambda kv: kv[1], reverse=True))


def unpaid(rows: list[Row]) -> list[str]:
    return sorted({row.name for row in rows if not row.paid})


if __name__ == "__main__":
    rows = load(Path("sales.csv"))
    for city, total in totals_by_city(rows).items():
        print(f"{city:<20} {total:>10.2f}")
    print("unpaid:", ", ".join(unpaid(rows)))
"#;

fn requests() -> [(String, i64); 2] {
    [
        (
            format!(
                "Rename the function `parse_row` to `parse_record` everywhere in this file and change nothing else. \
                 Reply with the whole file in one code block, no explanation.\n\n```python\n{CODE_SOURCE}```"
            ),
            CODE_TOKENS,
        ),
        ("Write a short story, about 300 words, about a lighthouse keeper who finds a message in a bottle.".into(), PROSE_TOKENS),
    ]
}

/// One chat request; (predicted tok/s, drafted, accepted).
fn time_request(port: u16, prompt: &str, max_tokens: i64) -> Result<(f64, f64, f64), String> {
    let agent = ureq::AgentBuilder::new().timeout(Duration::from_secs(600)).build();
    let body = json!({
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.7,
        "top_p": 0.95,
        "seed": 7,
        "cache_prompt": false,
        "chat_template_kwargs": {"enable_thinking": false},
    });
    let mut call = agent.post(&format!("http://127.0.0.1:{port}/v1/chat/completions"));
    if let Some(auth) = crate::phone_app::backend_auth() {
        call = call.set("Authorization", &auth);
    }
    let resp: Value =
        call.send_json(body).map_err(|e| format!("request failed: {e}"))?.into_json().map_err(|e| format!("bad response: {e}"))?;
    let t = resp.get("timings").ok_or("no timings in the response")?;
    let g = |k: &str| t.get(k).and_then(|v| v.as_f64()).unwrap_or(0.0);
    Ok((g("predicted_per_second"), g("draft_n"), g("draft_n_accepted")))
}

/// Load llama-server with the tuned flags plus `cfg`, time both requests.
#[allow(clippy::too_many_arguments)]
pub fn measure_server(
    server: &Path,
    model_path: &str,
    cand: &Candidate,
    context: i64,
    extra: &[String],
    cfg: &SpecConfig,
    timeout: u64,
) -> Result<Speed, String> {
    let port = free_port();
    let mut args: Vec<String> = extra.to_vec();
    args.extend(cfg.args.iter().cloned());
    let cmd = server_command(&server.to_string_lossy(), model_path, cand, context, port, &args);
    let log_path = std::env::temp_dir().join(format!("flagtune-spec-{}-{port}.log", std::process::id()));
    let log = std::fs::File::create(&log_path).map_err(|e| format!("cannot create a log file: {e}"))?;
    let log2 = log.try_clone().map_err(|e| format!("cannot create a log file: {e}"))?;
    let mut c = procs::command(&cmd[0]);
    c.args(&cmd[1..]).stdin(Stdio::null()).stdout(log).stderr(log2);
    procs::new_group(&mut c);
    let mut child = c.spawn().map_err(|e| format!("cannot start llama-server: {e}"))?;
    let deadline = Instant::now() + Duration::from_secs(timeout);
    let mut ready = false;
    while Instant::now() < deadline {
        if let Ok(Some(_)) = child.try_wait() {
            break;
        }
        if health_ok(port, Duration::from_secs(1), 300) {
            ready = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(250));
    }
    let result = if !ready {
        let text = std::fs::read(&log_path).map(|b| String::from_utf8_lossy(&b).into_owned()).unwrap_or_default();
        let last = text.trim().lines().rev().find(|l| !l.trim().is_empty()).unwrap_or("").to_string();
        Err(format!("server did not load: {last}"))
    } else {
        (|| {
            // Warm the graphs so the first timed request does not pay for them.
            time_request(port, "Say hi.", 8)?;
            let mut speed = Speed::default();
            let (mut drafted, mut accepted) = (0.0, 0.0);
            for (i, (prompt, n)) in requests().iter().enumerate() {
                let (tps, d, a) = time_request(port, prompt, *n)?;
                drafted += d;
                accepted += a;
                if i == 0 {
                    speed.code = tps;
                } else {
                    speed.prose = tps;
                }
            }
            speed.accept = if drafted > 0.0 { accepted / drafted } else { 0.0 };
            Ok(speed)
        })()
    };
    procs::terminate(&mut child, Duration::from_secs(15));
    let _ = std::fs::remove_file(&log_path);
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_spec_types_from_help() {
        let help = "--spec-type none,draft-simple,draft-mtp,ngram-simple,ngram-mod\n      comma-separated list";
        assert_eq!(supported_types(help), vec!["draft-simple", "draft-mtp", "ngram-simple", "ngram-mod"]);
        assert!(supported_types("--no-spec here").is_empty());
    }

    fn sup() -> Vec<String> {
        ["draft-mtp", "ngram-simple", "ngram-mod"].iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn mtp_only_when_the_model_has_the_head() {
        let mut m = ModelInfo { arch: "qwen".into(), ..Default::default() };
        let names = |m: &ModelInfo| configs(m, &sup()).into_iter().map(|c| c.name).collect::<Vec<_>>();
        assert_eq!(names(&m), vec!["none", "ngram-simple", "ngram-mod"]);
        m.metadata.insert("qwen.nextn_predict_layers".into(), crate::gguf::Value::Int(1));
        assert_eq!(names(&m), vec!["none", "mtp-2", "mtp-3", "ngram-simple", "ngram-mod"]);
        assert!(configs(&m, &[]).is_empty());
    }

    fn run(table: Vec<(&'static str, f64, f64)>) -> SpecOutcome {
        let cfgs: Vec<SpecConfig> = table.iter().map(|(n, _, _)| SpecConfig::new(n, &[], false)).collect();
        let f = move |c: &SpecConfig| {
            let (_, code, prose) = table.iter().find(|(n, _, _)| *n == c.name).unwrap();
            Ok(Speed { code: *code, prose: *prose, accept: 0.0 })
        };
        choose(&cfgs, 600.0, &f, &mut |_| {})
    }

    #[test]
    fn keeps_a_type_that_pays_and_spares_prose() {
        let o = run(vec![("none", 50.0, 50.0), ("ngram-simple", 80.0, 49.5), ("ngram-mod", 90.0, 45.0)]);
        // ngram-mod gains more on code but slows prose by 10%: rejected.
        assert_eq!(o.chosen.unwrap().name, "ngram-simple");
    }

    #[test]
    fn nothing_kept_when_the_gain_is_noise() {
        let o = run(vec![("none", 50.0, 50.0), ("ngram-simple", 52.0, 50.0)]);
        assert!(o.chosen.is_none());
        assert!(o.args().is_empty());
    }

    #[test]
    fn a_failed_baseline_stops_the_stage() {
        let cfgs = vec![SpecConfig::new("none", &[], false), SpecConfig::new("ngram-simple", &[], false)];
        let o = choose(&cfgs, 600.0, &|_| Err("server did not load".into()), &mut |_| {});
        assert_eq!(o.rows.len(), 1);
        assert_eq!(o.stopped, "no baseline");
        assert!(o.chosen.is_none());
    }
}
