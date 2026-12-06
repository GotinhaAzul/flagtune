//! Load-only context validation through llama-server's /health endpoint.
//!
//! llama-bench cannot size a context, so the only honest check is "does the
//! engine load at this ctx with this ubatch". The free VRAM measured while
//! loaded is the real headroom number.

use std::process::Stdio;
use std::time::{Duration, Instant};

use crate::engine::find_binary;
use crate::hardware;
use crate::planner::Candidate;
use crate::procs;

#[derive(Debug, Clone, Default)]
pub struct ProbeResult {
    pub ok: bool,
    pub context: i64,
    pub ubatch: i64,
    pub vram_free_mib: i64,
    pub load_s: f64,
    pub error: String,
    pub log_tail: String,
}

pub fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0").and_then(|l| l.local_addr()).map(|a| a.port()).unwrap_or(18200)
}

/// GET http://127.0.0.1:port/health; true on a status below `max_status`.
pub fn health_ok(port: u16, timeout: Duration, max_status: u16) -> bool {
    let agent = ureq::AgentBuilder::new().timeout(timeout).build();
    match agent.get(&format!("http://127.0.0.1:{port}/health")).call() {
        Ok(r) => r.status() < max_status,
        Err(ureq::Error::Status(code, _)) => code < max_status,
        Err(_) => false,
    }
}

pub fn server_command(server: &str, model_path: &str, cand: &Candidate, context: i64, port: u16, extra: &[String]) -> Vec<String> {
    let mut cmd: Vec<String> = vec![
        server.into(),
        "-m".into(),
        model_path.into(),
        "-c".into(),
        context.to_string(),
        "-ngl".into(),
        cand.ngl.to_string(),
        "-t".into(),
        cand.threads.to_string(),
        "-b".into(),
        cand.batch.to_string(),
        "-ub".into(),
        cand.ubatch.to_string(),
        "-ctk".into(),
        cand.ctk.clone(),
        "-ctv".into(),
        cand.ctv.clone(),
        "-fa".into(),
        cand.fa.clone(),
        "--host".into(),
        "127.0.0.1".into(),
        "--port".into(),
        port.to_string(),
    ];
    if cand.ncmoe != 0 {
        cmd.extend(["-ncmoe".into(), cand.ncmoe.to_string()]);
    }
    cmd.extend(extra.iter().cloned());
    cmd
}

pub type ProbeFn<'a> = dyn Fn(&str, &Candidate, i64, u64, Option<&str>, &[String]) -> ProbeResult + 'a;

pub fn probe(model_path: &str, cand: &Candidate, context: i64, timeout: u64, bin_dir: Option<&str>, server_args: &[String]) -> ProbeResult {
    let fail = |error: &str| ProbeResult { ok: false, context, ubatch: cand.ubatch, error: error.into(), ..Default::default() };
    let Ok(server) = find_binary(bin_dir, "llama-server") else {
        return fail("llama-server not found");
    };
    let port = free_port();
    let cmd = server_command(&server.to_string_lossy(), model_path, cand, context, port, server_args);
    let log_path = std::env::temp_dir().join(format!("flagtune-server-{}-{port}.log", std::process::id()));
    let Ok(log) = std::fs::File::create(&log_path) else { return fail("cannot create a log file") };
    let Ok(log2) = log.try_clone() else { return fail("cannot create a log file") };
    let t0 = Instant::now();
    let mut c = procs::command(&cmd[0]);
    c.args(&cmd[1..]).stdin(Stdio::null()).stdout(log).stderr(log2);
    procs::new_group(&mut c);
    let mut child = match c.spawn() {
        Ok(ch) => ch,
        Err(e) => {
            let _ = std::fs::remove_file(&log_path);
            return fail(&format!("cannot start llama-server: {e}"));
        }
    };
    let deadline = t0 + Duration::from_secs(timeout);
    let mut result = None;
    while Instant::now() < deadline {
        if let Ok(Some(_)) = child.try_wait() {
            break;
        }
        if health_ok(port, Duration::from_secs(1), 201) {
            let load_s = t0.elapsed().as_secs_f64();
            let free = hardware::vram_free_mib();
            result = Some(ProbeResult { ok: true, context, ubatch: cand.ubatch, vram_free_mib: free, load_s, ..Default::default() });
            break;
        }
        std::thread::sleep(Duration::from_millis(250));
    }
    let result = result.unwrap_or_else(|| {
        let exited = matches!(child.try_wait(), Ok(Some(_)));
        let text = std::fs::read(&log_path).map(|b| String::from_utf8_lossy(&b).into_owned()).unwrap_or_default();
        ProbeResult {
            ok: false,
            context,
            ubatch: cand.ubatch,
            load_s: t0.elapsed().as_secs_f64(),
            error: if exited { "server exited".into() } else { "timed out loading".into() },
            log_tail: crate::engine::tail_chars(&text, 1200),
            ..Default::default()
        }
    });
    procs::terminate(&mut child, Duration::from_secs(15));
    let _ = std::fs::remove_file(&log_path);
    result
}

/// Load the winning config, stepping down ubatch then context on failure.
///
/// A smaller ubatch shrinks the attention-mask compute buffer, which is what
/// usually overflows at long context; context gives back 25% at a time.
pub fn validate(
    model_path: &str,
    cand: &Candidate,
    context: i64,
    timeout: u64,
    bin_dir: Option<&str>,
    server_args: &[String],
    probe_fn: &ProbeFn,
) -> (ProbeResult, Candidate, i64) {
    let mut attempts: Vec<i64> = Vec::new();
    let mut ub = cand.ubatch;
    while ub > 64 {
        if !attempts.contains(&ub) {
            attempts.push(ub);
        }
        ub /= 2;
    }
    for ub in [256, 128, 64] {
        if !attempts.contains(&ub) {
            attempts.push(ub);
        }
    }
    for ub in attempts {
        let c = cand.with_placement(cand.ncmoe, ub);
        let res = probe_fn(model_path, &c, context, timeout, bin_dir, server_args);
        if res.ok {
            return (res, c, context);
        }
    }
    let mut ladder: Vec<i64> = Vec::new();
    for frac in [1.0, 0.75, 0.5, 0.25] {
        let c = ((context as f64 * frac) as i64 / 256 * 256).max(2048);
        if !ladder.contains(&c) {
            ladder.push(c);
        }
    }
    if !ladder.contains(&2048) {
        ladder.push(2048);
    }
    let mut ctx = context;
    for c in ladder {
        ctx = c;
        let res = probe_fn(model_path, cand, c, timeout, bin_dir, server_args);
        if res.ok {
            return (res, cand.clone(), c);
        }
    }
    (
        ProbeResult {
            ok: false,
            context: ctx,
            ubatch: cand.ubatch,
            error: "could not load at any tried context".into(),
            ..Default::default()
        },
        cand.clone(),
        ctx,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cand(ub: i64) -> Candidate {
        Candidate { ngl: 33, ncmoe: 0, threads: 8, batch: ub, ubatch: ub, ctk: "q8_0".into(), ctv: "q8_0".into(), fa: "on".into() }
    }

    #[test]
    fn validate_steps_ubatch_then_context() {
        let tried = std::cell::RefCell::new(Vec::new());
        let f = |_: &str, c: &Candidate, ctx: i64, _: u64, _: Option<&str>, _: &[String]| {
            tried.borrow_mut().push((c.ubatch, ctx));
            ProbeResult { ok: c.ubatch <= 128 && ctx == 65536, context: ctx, ubatch: c.ubatch, ..Default::default() }
        };
        let (res, c, ctx) = validate("m", &cand(1024), 65536, 1, None, &[], &f);
        assert!(res.ok);
        assert_eq!(c.ubatch, 128);
        assert_eq!(ctx, 65536);
        assert_eq!(tried.borrow()[0], (1024, 65536));

        let g = |_: &str, c: &Candidate, ctx: i64, _: u64, _: Option<&str>, _: &[String]| ProbeResult {
            ok: ctx <= 16384,
            context: ctx,
            ubatch: c.ubatch,
            ..Default::default()
        };
        let (res, _c, ctx) = validate("m", &cand(512), 65536, 1, None, &[], &g);
        assert!(res.ok);
        assert_eq!(ctx, 16384);
    }
}
