//! llama-bench adapter: one process per candidate, JSON in, numbers out.
//!
//! A process per candidate keeps failures attributable (an OOM is one invalid
//! candidate, not a dead sweep) and costs only ~0.2 s.

use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, Instant};

use serde_json::Value;

use crate::paths;
use crate::planner::Candidate;
use crate::procs;

#[derive(Debug, Clone)]
pub enum EngineError {
    /// A setup problem (missing binary, unsupported flag).
    Setup(String),
    /// One candidate failed to run; `oom` when it ran out of memory.
    Bench { message: String, oom: bool },
}

impl std::fmt::Display for EngineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            EngineError::Setup(m) => f.write_str(m),
            EngineError::Bench { message, .. } => f.write_str(message),
        }
    }
}

fn bench_err(message: impl Into<String>) -> EngineError {
    EngineError::Bench { message: message.into(), oom: false }
}

#[derive(Debug, Clone, Default)]
pub struct BenchResult {
    pub tg: f64,
    pub pp: f64,
    pub tg_std: f64,
    pub pp_std: f64,
    pub wall_s: f64,
}

/// Locate a llama.cpp binary without assuming any install layout.
///
/// Order: the given directory (or the binary itself), `LLAMA_BIN`, the folder
/// saved in the app settings, PATH, then the usual install folders.
pub fn find_binary(bin_dir: Option<&str>, name: &str) -> Result<PathBuf, EngineError> {
    let exe = paths::exe_name(name);
    let mut candidates: Vec<PathBuf> = Vec::new();
    let bin_dir = bin_dir.filter(|b| !b.trim().is_empty()).map(paths::expand_user);
    if let Some(b) = &bin_dir {
        candidates.push(b.join(&exe));
        candidates.push(b.join("bin").join(&exe));
        candidates.push(b.join("build").join("bin").join(&exe));
        candidates.push(b.clone());
    }
    if let Ok(env) = std::env::var("LLAMA_BIN") {
        if !env.trim().is_empty() {
            candidates.push(paths::expand_user(&env).join(&exe));
        }
    }
    if bin_dir.is_none() {
        if let Some(saved) = crate::settings::llama_bin() {
            let s = paths::expand_user(&saved);
            candidates.push(s.join(&exe));
            candidates.push(s.join("bin").join(&exe));
            candidates.push(s.join("build").join("bin").join(&exe));
        }
    }
    if let Some(found) = paths::which(name) {
        candidates.push(found);
    }
    if bin_dir.is_none() {
        // A build flagtune installed itself (`flagtune llama`, or the app).
        candidates.extend(crate::llama::installed().into_iter().map(|d| d.join(&exe)));
    }
    // Apps started from a launcher (Finder, a .desktop file) get a short PATH
    // that misses the usual package-manager folders.
    for dir in ["/opt/homebrew/bin", "/usr/local/bin", "~/.local/bin", "~/llama.cpp/build/bin"] {
        if cfg!(unix) {
            candidates.push(paths::expand_user(dir).join(&exe));
        }
    }
    for c in &candidates {
        if paths::is_executable(c) {
            let is_dir_arg = bin_dir.as_ref() == Some(c);
            if !is_dir_arg || paths::file_name(c).starts_with(name) {
                return Ok(c.clone());
            }
        }
    }
    Err(EngineError::Setup(format!("could not find {name}; pass --llama-bin <dir>, set LLAMA_BIN, or run `flagtune llama` to install it")))
}

/// The interface the search drives (the real llama-bench, or a fake in tests).
pub trait Engine {
    fn run(&self, model: &str, cand: &Candidate, n_prompt: i64, n_gen: i64, reps: i64, warmup: bool) -> Result<BenchResult, EngineError>;
}

#[derive(Debug, Clone, Default)]
pub struct Caps {
    pub kv: bool,
    pub ncmoe: bool,
    pub no_warmup: bool,
    pub json: bool,
    pub fa: bool,
    pub nopo: bool,
    pub ot: bool,
    pub server: bool,
}

pub struct BenchEngine {
    pub bench: PathBuf,
    pub timeout: Duration,
    pub no_op_offload: bool,
    pub override_tensor: Vec<String>,
    caps: std::sync::OnceLock<Caps>,
}

impl BenchEngine {
    pub fn new(bin_dir: Option<&str>, no_op_offload: bool, override_tensor: Vec<String>) -> Result<Self, EngineError> {
        Ok(BenchEngine {
            bench: find_binary(bin_dir, "llama-bench")?,
            timeout: Duration::from_secs(900),
            no_op_offload,
            override_tensor,
            caps: std::sync::OnceLock::new(),
        })
    }

    /// What this build supports, from `--help` (no model load).
    pub fn capabilities(&self) -> Result<Caps, EngineError> {
        if let Some(c) = self.caps.get() {
            return Ok(c.clone());
        }
        let out = procs::command(&self.bench)
            .arg("--help")
            .stdin(Stdio::null())
            .output()
            .map_err(|e| EngineError::Setup(format!("failed to run {} --help: {e}", self.bench.display())))?;
        let text = String::from_utf8_lossy(&out.stdout).into_owned() + &String::from_utf8_lossy(&out.stderr);
        let server = self.bench.parent().map(|d| d.join(paths::exe_name("llama-server")).is_file()).unwrap_or(false);
        let caps = Caps {
            kv: text.contains("-ctk") && text.contains("-ctv"),
            ncmoe: text.contains("-ncmoe"),
            no_warmup: text.contains("--no-warmup"),
            json: text.contains("json") && text.contains("-o,"),
            fa: text.contains("-fa"),
            nopo: text.contains("-nopo"),
            ot: text.contains("-ot"),
            server,
        };
        let _ = self.caps.set(caps.clone());
        Ok(caps)
    }

    pub fn command(
        &self,
        model: &str,
        cand: &Candidate,
        n_prompt: i64,
        n_gen: i64,
        reps: i64,
        warmup: bool,
    ) -> Result<Vec<String>, EngineError> {
        let caps = self.capabilities()?;
        let mut cmd: Vec<String> = vec![
            self.bench.to_string_lossy().into_owned(),
            "-m".into(),
            model.into(),
            "-p".into(),
            n_prompt.to_string(),
            "-n".into(),
            n_gen.to_string(),
            "-r".into(),
            reps.to_string(),
            "-o".into(),
            "json".into(),
            "-ngl".into(),
            cand.ngl.to_string(),
            "-t".into(),
            cand.threads.to_string(),
            "-b".into(),
            cand.batch.to_string(),
            "-ub".into(),
            cand.ubatch.to_string(),
        ];
        if caps.kv {
            cmd.extend(["-ctk".into(), cand.ctk.clone(), "-ctv".into(), cand.ctv.clone()]);
        }
        if caps.ncmoe && cand.ncmoe != 0 {
            cmd.extend(["-ncmoe".into(), cand.ncmoe.to_string()]);
        }
        if self.no_op_offload {
            if !caps.nopo {
                return Err(EngineError::Setup("this llama-bench build has no --no-op-offload".into()));
            }
            cmd.extend(["-nopo".into(), "1".into()]);
        }
        if !self.override_tensor.is_empty() {
            if !caps.ot {
                return Err(EngineError::Setup("this llama-bench build has no --override-tensor".into()));
            }
            cmd.extend(["-ot".into(), self.override_tensor.join(";")]);
        }
        if caps.fa {
            cmd.extend(["-fa".into(), cand.fa.clone()]);
        }
        if caps.no_warmup && !warmup {
            cmd.push("--no-warmup".into());
        }
        Ok(cmd)
    }
}

impl Engine for BenchEngine {
    fn run(&self, model: &str, cand: &Candidate, n_prompt: i64, n_gen: i64, reps: i64, warmup: bool) -> Result<BenchResult, EngineError> {
        let cmd = self.command(model, cand, n_prompt, n_gen, reps, warmup)?;
        let t0 = Instant::now();
        let mut child = procs::command(&cmd[0])
            .args(&cmd[1..])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| EngineError::Setup(format!("failed to execute llama-bench: {e}")))?;
        let mut so = child.stdout.take().unwrap();
        let mut se = child.stderr.take().unwrap();
        let ro = std::thread::spawn(move || {
            let mut s = Vec::new();
            let _ = so.read_to_end(&mut s);
            String::from_utf8_lossy(&s).into_owned()
        });
        let re = std::thread::spawn(move || {
            let mut s = Vec::new();
            let _ = se.read_to_end(&mut s);
            String::from_utf8_lossy(&s).into_owned()
        });
        let status = match procs::wait_timeout(&mut child, self.timeout) {
            Some(st) => st,
            None => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(bench_err(format!("timed out after {}s", self.timeout.as_secs())));
            }
        };
        let stdout = ro.join().unwrap_or_default();
        let stderr = re.join().unwrap_or_default();
        let wall = t0.elapsed().as_secs_f64();
        if !status.success() {
            let blob = format!("{stderr}{stdout}");
            let blob = blob.trim();
            let tail: String = tail_chars(blob, 600);
            let low = blob.to_lowercase();
            let oom = ["failed to allocate", "out of memory", "cuda error: out of memory", "oom"].iter().any(|s| low.contains(s));
            return Err(EngineError::Bench {
                message: format!(
                    "llama-bench exited {}{}\n{}",
                    status.code().unwrap_or(-1),
                    if oom { " (out of memory)" } else { "" },
                    tail
                ),
                oom,
            });
        }
        parse_result(&stdout, wall)
    }
}

pub fn tail_chars(s: &str, n: usize) -> String {
    let count = s.chars().count();
    s.chars().skip(count.saturating_sub(n)).collect()
}

fn head_chars(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}

fn num(v: Option<&Value>, default: f64) -> f64 {
    match v {
        Some(Value::Number(n)) => n.as_f64().unwrap_or(default),
        Some(Value::String(s)) => s.parse().unwrap_or(default),
        _ => default,
    }
}

/// Rows of llama-bench JSON: an array, one object, or one object per line.
pub fn parse_rows(stdout: &str) -> Result<Vec<Value>, EngineError> {
    let text = stdout.trim();
    if text.is_empty() {
        return Err(bench_err("llama-bench printed nothing"));
    }
    let (start, end) = (text.find('['), text.rfind(']'));
    match (start, end) {
        (Some(s), Some(e)) if e > s => {
            let data: Value = serde_json::from_str(&text[s..=e]).map_err(|e| bench_err(format!("invalid JSON from llama-bench: {e}")))?;
            Ok(match data {
                Value::Array(a) => a,
                other => vec![other],
            })
        }
        _ => {
            let rows: Vec<Value> = text
                .lines()
                .map(|l| l.trim())
                .filter(|l| l.starts_with('{') && l.ends_with('}'))
                .filter_map(|l| serde_json::from_str(l).ok())
                .collect();
            if rows.is_empty() {
                return Err(bench_err(format!("could not find JSON in llama-bench output: {}", head_chars(text, 300))));
            }
            Ok(rows)
        }
    }
}

pub fn parse_result(stdout: &str, wall: f64) -> Result<BenchResult, EngineError> {
    let rows = parse_rows(stdout)?;
    let mut r = BenchResult { wall_s: wall, ..Default::default() };
    for row in rows {
        let np = num(row.get("n_prompt"), -1.0) as i64;
        let ng = num(row.get("n_gen"), -1.0) as i64;
        let avg = num(row.get("avg_ts"), 0.0);
        let std = num(row.get("stddev_ts"), 0.0);
        if np > 0 && ng == 0 {
            r.pp = avg;
            r.pp_std = std;
        } else if ng > 0 && np == 0 {
            r.tg = avg;
            r.tg_std = std;
        }
    }
    if r.tg <= 0.0 && r.pp <= 0.0 {
        return Err(bench_err(format!("llama-bench produced no usable rows: {}", tail_chars(stdout, 400))));
    }
    Ok(r)
}

/// llama-server next to llama-bench, used for the load checks.
pub fn server_near(bench: &Path) -> Option<PathBuf> {
    let p = bench.parent()?.join(paths::exe_name("llama-server"));
    p.is_file().then_some(p)
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use std::cell::RefCell;

    type Fn3 = Box<dyn Fn(&Candidate, i64, i64) -> f64>;

    /// Deterministic engine: no model, no GPU.
    pub struct FakeEngine {
        pub tg: Fn3,
        pub pp: Fn3,
        pub fail: Vec<String>,
        pub calls: RefCell<Vec<Candidate>>,
    }

    impl FakeEngine {
        #[allow(clippy::new_without_default)]
        pub fn new() -> Self {
            FakeEngine { tg: Box::new(|_, _, _| 50.0), pp: Box::new(|_, _, _| 500.0), fail: vec![], calls: RefCell::new(vec![]) }
        }
    }

    impl Default for FakeEngine {
        fn default() -> Self {
            Self::new()
        }
    }

    impl Engine for FakeEngine {
        fn run(&self, _m: &str, cand: &Candidate, p: i64, n: i64, _r: i64, _w: bool) -> Result<BenchResult, EngineError> {
            self.calls.borrow_mut().push(cand.clone());
            if self.fail.contains(&cand.label()) {
                return Err(EngineError::Bench { message: "simulated OOM".into(), oom: true });
            }
            Ok(BenchResult { tg: (self.tg)(cand, p, n), pp: (self.pp)(cand, p, n), tg_std: 0.5, pp_std: 5.0, wall_s: 0.01 })
        }
    }

    #[test]
    fn parses_array_and_lines() {
        let a =
            r#"noise [{"n_prompt":128,"n_gen":0,"avg_ts":800.5,"stddev_ts":2},{"n_prompt":0,"n_gen":32,"avg_ts":55.1,"stddev_ts":0.4}]"#;
        let r = parse_result(a, 1.0).unwrap();
        assert_eq!(r.pp, 800.5);
        assert_eq!(r.tg, 55.1);
        let l = "{\"n_prompt\":0,\"n_gen\":32,\"avg_ts\":\"12.5\"}\n";
        assert_eq!(parse_result(l, 1.0).unwrap().tg, 12.5);
        assert!(parse_result("", 1.0).is_err());
        assert!(parse_result("[]", 1.0).is_err());
    }
}
