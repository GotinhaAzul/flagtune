//! Human report and machine-readable profile.

use serde_json::{json, Value};

use crate::context::ProbeResult;
use crate::gguf::ModelInfo;
use crate::hardware::Hardware;
use crate::placement::PlacementRow;
use crate::planner::{Candidate, Plan};
use crate::presets::Preset;
use crate::search::{Measurement, Outcome};
use crate::spec::SpecOutcome;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

pub fn server_command(model_path: &str, cand: &Candidate, context: i64, extra: &[String]) -> Vec<String> {
    let mut cmd: Vec<String> = vec![
        "llama-server".into(),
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
    ];
    if cand.ncmoe != 0 {
        cmd.extend(["-ncmoe".into(), cand.ncmoe.to_string()]);
    }
    cmd.extend(extra.iter().cloned());
    cmd
}

pub struct ReportInput<'a> {
    pub model: &'a ModelInfo,
    pub hw: &'a Hardware,
    pub preset: &'a Preset,
    pub plan: &'a Plan,
    pub outcome: &'a Outcome,
    pub probe: Option<&'a ProbeResult>,
    pub final_cand: Option<&'a Candidate>,
    pub final_context: Option<i64>,
    pub extra_args: &'a [String],
    pub placement: &'a [PlacementRow],
    pub spec: Option<&'a SpecOutcome>,
}

fn first_line(s: &str) -> &str {
    s.lines().next().unwrap_or("")
}

fn sorted_stage<'a>(o: &'a Outcome, stage: &str) -> Vec<&'a Measurement> {
    let mut v: Vec<&Measurement> = o.measurements.iter().filter(|m| m.stage == stage).collect();
    v.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
    v
}

fn basename(p: &str) -> String {
    std::path::Path::new(p).file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| p.to_string())
}

pub fn report(r: &ReportInput) -> String {
    let mut lines: Vec<String> = Vec::new();
    lines.push(format!("flagtune {} — {}", VERSION, basename(&r.model.path)));
    lines.push(format!("preset   {}: {}", r.preset.name, r.preset.tagline));
    lines.push(format!("hardware {}", r.hw.summary()));
    lines.push(format!("model    {}", r.model.summary()));
    lines.push(format!(
        "plan     {} candidate(s), ctx {}, KV {:.0} MiB, weights {:.0} MiB{}, {}",
        r.plan.candidates.len(),
        r.plan.context,
        r.plan.kv_mib,
        r.plan.weights_mib,
        if r.plan.overridden_mib > 0.0 { format!(" ({:.0} offloaded by -ot)", r.plan.overridden_mib) } else { String::new() },
        if r.plan.fits_full { "fits in VRAM" } else { "partial placement" }
    ));
    if !r.plan.note.is_empty() {
        lines.push(format!("note     {}", r.plan.note));
    }
    if !r.placement.is_empty() {
        lines.push(format!("placement (load probe at {})", r.plan.context));
        for row in r.placement {
            let status = if row.ok {
                format!("fits, {} MiB free ({:.1}s)", row.vram_free_mib, row.load_s)
            } else if row.error.is_empty() {
                "failed".into()
            } else {
                row.error.clone()
            };
            lines.push(format!("  ncmoe={:<3} ub={:<4} {}", row.ncmoe, row.ubatch, status));
        }
    }
    lines.push(String::new());

    let stage1 = sorted_stage(r.outcome, "screen");
    if !stage1.is_empty() {
        lines.push(format!("screened ({}/32, 1 rep)", r.outcome.screen_prompt.max(1)));
        for m in stage1 {
            if m.ok {
                lines.push(format!("  {:<42} tg {:>6.1}  pp {:>6.0}  {:.1}s", m.cand.label(), m.tg, m.pp, m.wall_s));
            } else {
                lines.push(format!("  {:<42} rejected: {}", m.cand.label(), first_line(&m.error)));
            }
        }
        lines.push(String::new());
    }
    let stage2 = sorted_stage(r.outcome, "confirm");
    if !stage2.is_empty() {
        lines.push(format!("confirmed ({}/128, 3 reps)", r.outcome.confirm_prompt.max(1)));
        for m in stage2 {
            if m.ok {
                lines.push(format!("  {:<42} tg {:>6.1} ± {:>4.1}  pp {:>6.0} ± {:>4.0}", m.cand.label(), m.tg, m.tg_std, m.pp, m.pp_std));
            } else {
                lines.push(format!("  {:<42} rejected: {}", m.cand.label(), first_line(&m.error)));
            }
        }
        lines.push(String::new());
    }

    let Some(best) = &r.outcome.best else {
        lines.push("no configuration loaded successfully — nothing to recommend".into());
        return lines.join("\n");
    };
    let cand = r.final_cand.unwrap_or(&best.cand);
    let ctx = r.final_context.unwrap_or(r.plan.context);
    lines.push(format!("best     {}", cand.label()));
    lines.push(format!("         decode {:>6.1} ± {:.1} tok/s   prefill {:>6.0} tok/s", best.tg, best.tg_std, best.pp));
    if let Some(ru) = r.outcome.runner_up.as_ref().filter(|ru| ru.score > 0.0) {
        let gap = (best.score - ru.score) / best.score * 100.0;
        lines.push(format!("         runner-up within {:.1}% — {}", gap.abs(), if r.outcome.plateau { "plateau" } else { "clear winner" }));
    }
    if let Some(fc) = r.final_cand {
        if fc.label() != best.cand.label() {
            lines.push(format!("         measurements are for {}; load-checked with {}", best.cand.label(), fc.label()));
        }
    }
    lines.push(format!(
        "         stopped: {} · {:.0}s · {} screened, {} confirmed",
        r.outcome.stopped, r.outcome.elapsed_s, r.outcome.screened, r.outcome.confirmed
    ));
    if let Some(p) = r.probe {
        if p.ok {
            lines.push(format!(
                "context  {} validated in {:.1}s, {} MiB VRAM free after load (target {})",
                ctx, p.load_s, p.vram_free_mib, r.preset.headroom_mib
            ));
            if p.vram_free_mib > 0 && p.vram_free_mib < r.preset.headroom_mib {
                lines.push(format!("         WARNING: below the preset's {} MiB headroom", r.preset.headroom_mib));
            }
        } else {
            lines.push(format!("context  NOT validated ({}); the config may fail to load at {}", p.error, ctx));
            if let Some(last) = p.log_tail.trim().lines().last() {
                lines.push(format!("         {}", last.chars().take(160).collect::<String>()));
            }
        }
    }
    if r.probe.is_none() {
        lines.push("context  not load-checked; benchmark only".into());
    }
    if let Some(s) = r.spec.filter(|s| !s.rows.is_empty()) {
        let base = s.rows.first().and_then(|b| b.speed.clone());
        lines.push(format!(
            "speculative (code edit / prose, tok/s){}",
            if s.stopped != "done" { format!(" — stopped: {}", s.stopped) } else { String::new() }
        ));
        for row in &s.rows {
            match &row.speed {
                Some(sp) => lines.push(format!(
                    "  {:<14} code {:>6.1}  prose {:>6.1}{}{}",
                    row.name,
                    sp.code,
                    sp.prose,
                    if sp.accept > 0.0 { format!("  accept {:>3.0}%", sp.accept * 100.0) } else { String::new() },
                    if base.is_some() && row.name != "none" { format!("  {:+.0}%", (row.gain - 1.0) * 100.0) } else { String::new() }
                )),
                None => lines.push(format!("  {:<14} rejected: {}", row.name, first_line(&row.error))),
            }
        }
        match &s.chosen {
            Some(c) => lines.push(format!(
                "spec     {} ({:+.0}% overall, prose {:+.0}%)",
                c.name,
                (c.gain - 1.0) * 100.0,
                (c.prose_ratio - 1.0) * 100.0
            )),
            None => lines.push("spec     none (no type paid off on both requests)".into()),
        }
    }
    if r.probe.is_none_or(|p| p.ok) {
        lines.push(String::new());
        lines.push(if r.probe.is_some() { "run it:" } else { "try it (load not validated):" }.into());
        lines.push(format!("  {}", server_command(&r.model.path, cand, ctx, r.extra_args).join(" ")));
    }
    lines.join("\n")
}

fn round(v: f64, digits: i32) -> f64 {
    let f = 10f64.powi(digits);
    (v * f).round() / f
}

fn flags(c: &Candidate) -> Value {
    json!({"ngl": c.ngl, "ncmoe": c.ncmoe, "threads": c.threads, "batch": c.batch, "ubatch": c.ubatch,
           "ctk": c.ctk, "ctv": c.ctv, "fa": c.fa})
}

pub fn as_json(r: &ReportInput) -> Value {
    let best = r.outcome.best.as_ref();
    let cand = r.final_cand.cloned().or_else(|| best.map(|b| b.cand.clone())).unwrap_or_else(|| r.plan.candidates[0].clone());
    let ctx = r.final_context.unwrap_or(r.plan.context);
    json!({
        "tool": "flagtune",
        "version": VERSION,
        "model": {
            "path": r.model.path,
            "arch": r.model.arch,
            "layers": r.model.block_count,
            "context_length": r.model.context_length,
            "size_bytes": r.model.size_bytes,
            "moe": r.model.is_moe(),
        },
        "hardware": {
            "gpu": r.hw.gpu_name,
            "vram_total_mib": r.hw.vram_total_mib,
            "vram_free_mib": r.hw.vram_free_mib,
            "cpu_physical": r.hw.cpu_physical,
            "ram_total_mib": r.hw.ram_total_mib,
            "backend": r.hw.backend,
        },
        "preset": {
            "name": r.preset.name,
            "kv_types": r.preset.kv_types,
            "context_target": r.preset.context,
            "headroom_mib": r.preset.headroom_mib,
        },
        "plan": {
            "context": r.plan.context,
            "kv_mib": round(r.plan.kv_mib, 1),
            "fits_full": r.plan.fits_full,
            "candidates": r.plan.candidates.iter().map(flags).collect::<Vec<_>>(),
        },
        "result": {
            "context": ctx,
            "flags": flags(&cand),
            "decode_tok_s": best.map(|b| round(b.tg, 2)).unwrap_or(0.0),
            "decode_std": best.map(|b| round(b.tg_std, 2)).unwrap_or(0.0),
            "prefill_tok_s": best.map(|b| round(b.pp, 1)).unwrap_or(0.0),
            "plateau": r.outcome.plateau,
            "stopped": r.outcome.stopped,
            "elapsed_s": round(r.outcome.elapsed_s, 1),
            "validated": r.probe.map(|p| p.ok).unwrap_or(false),
            "validation_status": match r.probe { Some(p) if p.ok => "passed", Some(_) => "failed", None => "not_checked" },
            "vram_free_after_load_mib": r.probe.filter(|p| p.ok).map(|p| p.vram_free_mib),
            "command": server_command(&r.model.path, &cand, ctx, r.extra_args),
            "extra_args": r.extra_args,
        },
        "measurements": r.outcome.measurements.iter().map(|m| json!({
            "stage": m.stage,
            "config": m.cand.label(),
            "tg": round(m.tg, 2),
            "pp": round(m.pp, 1),
            "tg_std": round(m.tg_std, 2),
            "pp_std": round(m.pp_std, 1),
            "score": round(m.score, 4),
            "wall_s": round(m.wall_s, 2),
            "ok": m.ok,
            "error": first_line(&m.error),
        })).collect::<Vec<_>>(),
        "spec": r.spec.map(|s| json!({
            "chosen": s.chosen.as_ref().map(|c| c.name.clone()),
            "args": s.args(),
            "stopped": s.stopped,
            "elapsed_s": round(s.elapsed_s, 1),
            "rows": s.rows.iter().map(|row| json!({
                "name": row.name,
                "code_tok_s": row.speed.as_ref().map(|x| round(x.code, 2)),
                "prose_tok_s": row.speed.as_ref().map(|x| round(x.prose, 2)),
                "accept": row.speed.as_ref().map(|x| round(x.accept, 3)),
                "gain": round(row.gain, 3),
                "error": first_line(&row.error),
            })).collect::<Vec<_>>(),
        })),
        "placement": r.placement.iter().map(|p| json!({
            "ncmoe": p.ncmoe, "ubatch": p.ubatch, "ok": p.ok, "vram_free_mib": p.vram_free_mib,
            "load_s": round(p.load_s, 2), "error": p.error,
        })).collect::<Vec<_>>(),
    })
}

pub fn write_json(path: &std::path::Path, payload: &Value) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    std::fs::write(path, serde_json::to_string_pretty(payload).unwrap_or_default() + "\n")
}
