//! Find the MoE offload frontier with load-only probes.
//!
//! Arithmetic narrows the `-ncmoe` neighbourhood; the loader settles it. This
//! phase probes a small ladder of (ncmoe, ubatch) pairs, keeps the lowest ncmoe
//! that loads with headroom for each ubatch, and hands only those to the search.

use std::time::Instant;

use crate::context::{ProbeFn, ProbeResult};
use crate::gguf::ModelInfo;
use crate::hardware::Hardware;
use crate::planner::{Candidate, Plan};
use crate::progress::{Event, Progress};

#[derive(Debug, Clone, Default)]
pub struct PlacementRow {
    pub ncmoe: i64,
    pub ubatch: i64,
    pub ok: bool,
    pub vram_free_mib: i64,
    pub load_s: f64,
    pub error: String,
}

pub fn needs_probe(model: &ModelInfo, hw: &Hardware, plan: &Plan) -> bool {
    hw.has_gpu() && model.is_moe() && !plan.fits_full
}

/// (ncmoe values ascending, ubatch values descending), with quarter points added.
pub fn ladder(plan: &Plan, layers: i64) -> (Vec<i64>, Vec<i64>) {
    let mut ncmoe: Vec<i64> = plan.candidates.iter().map(|c| c.ncmoe).collect();
    if layers > 0 {
        ncmoe.extend([(layers / 4).max(1), (layers / 2).max(1), (layers * 3 / 4).max(1)]);
    }
    ncmoe.sort();
    ncmoe.dedup();
    let mut ub: Vec<i64> = plan.candidates.iter().map(|c| c.ubatch).collect();
    ub.sort();
    ub.dedup();
    ub.reverse();
    (ncmoe, ub)
}

pub struct FrontierOpts<'a> {
    pub headroom_mib: i64,
    pub bin_dir: Option<&'a str>,
    pub server_args: &'a [String],
    pub max_probes: usize,
    pub budget_s: f64,
    pub timeout: u64,
}

#[allow(clippy::too_many_arguments)]
pub fn find_frontier(
    model_path: &str,
    context: i64,
    template: &Candidate,
    ncmoe_values: &[i64],
    ubatch_values: &[i64],
    o: &FrontierOpts,
    say: &mut dyn FnMut(&str),
    probe_fn: &ProbeFn,
) -> Vec<PlacementRow> {
    find_frontier_with_progress(model_path, context, template, ncmoe_values, ubatch_values, o, &mut Progress::new(say, false), probe_fn)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn find_frontier_with_progress(
    model_path: &str,
    context: i64,
    template: &Candidate,
    ncmoe_values: &[i64],
    ubatch_values: &[i64],
    o: &FrontierOpts,
    progress: &mut Progress<'_>,
    probe_fn: &ProbeFn,
) -> Vec<PlacementRow> {
    let mut rows: Vec<PlacementRow> = Vec::new();
    let mut probes = 0usize;
    let start = Instant::now();
    let over = |probes: usize| probes >= o.max_probes || start.elapsed().as_secs_f64() >= o.budget_s;

    let mut try_one = |ncmoe: i64, ub: i64, rows: &mut Vec<PlacementRow>, probes: &mut usize| -> bool {
        let cand = template.with_placement(ncmoe, ub);
        progress.emit(Event::Probe { ncmoe, ubatch: ub });
        progress.note(&format!("probe    ncmoe={ncmoe} ub={ub}"));
        let res: ProbeResult = probe_fn(model_path, &cand, context, o.timeout, o.bin_dir, o.server_args);
        *probes += 1;
        let ok = res.ok && (res.vram_free_mib == 0 || res.vram_free_mib >= o.headroom_mib);
        let error = if res.ok && !ok {
            format!("loaded with {} MiB free, below the {} MiB target", res.vram_free_mib, o.headroom_mib)
        } else if res.ok {
            String::new()
        } else {
            res.error.clone()
        };
        let row = PlacementRow { ncmoe, ubatch: ub, ok, vram_free_mib: res.vram_free_mib, load_s: res.load_s, error };
        if ok {
            progress.note(&format!("  -> fits, {} MiB free ({:.1}s)", row.vram_free_mib, row.load_s));
        } else {
            progress.note(&format!("  -> {}", if row.error.is_empty() { "failed" } else { &row.error }));
        }
        progress.emit(Event::ProbeResult { ok, free_mib: row.vram_free_mib, load_s: row.load_s, error: row.error.clone() });
        rows.push(row);
        ok
    };

    for &ub in ubatch_values {
        let mut frontier = None;
        for &ncmoe in ncmoe_values {
            if over(probes) {
                break;
            }
            if try_one(ncmoe, ub, &mut rows, &mut probes) {
                frontier = Some(ncmoe);
                break;
            }
        }
        let Some(f) = frontier else { continue };
        // Walk down to the exact minimum: one layer of offload is worth real tok/s.
        let mut ncmoe = f - 1;
        let mut steps = 0;
        while ncmoe >= 0 && steps < 3 && !over(probes) {
            if !try_one(ncmoe, ub, &mut rows, &mut probes) {
                break;
            }
            ncmoe -= 1;
            steps += 1;
        }
        if over(probes) {
            break;
        }
    }
    rows
}

/// Lowest successful ncmoe per ubatch, largest ubatch first.
pub fn feasible(rows: &[PlacementRow]) -> Vec<PlacementRow> {
    let mut best: Vec<PlacementRow> = Vec::new();
    for r in rows.iter().filter(|r| r.ok) {
        match best.iter_mut().find(|b| b.ubatch == r.ubatch) {
            Some(b) if r.ncmoe < b.ncmoe => *b = r.clone(),
            Some(_) => {}
            None => best.push(r.clone()),
        }
    }
    best.sort_by_key(|r| std::cmp::Reverse(r.ubatch));
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn walks_down_to_the_lowest_ncmoe_that_loads() {
        let t =
            Candidate { ngl: 41, ncmoe: 0, threads: 8, batch: 512, ubatch: 512, ctk: "q8_0".into(), ctv: "q8_0".into(), fa: "on".into() };
        let f = |_: &str, c: &Candidate, ctx: i64, _: u64, _: Option<&str>, _: &[String]| ProbeResult {
            ok: c.ncmoe >= 10 + c.ubatch / 256,
            context: ctx,
            ubatch: c.ubatch,
            vram_free_mib: 900,
            load_s: 1.0,
            ..Default::default()
        };
        let o = FrontierOpts { headroom_mib: 512, bin_dir: None, server_args: &[], max_probes: 20, budget_s: 60.0, timeout: 1 };
        let mut log = Vec::new();
        let rows = find_frontier("m", 32768, &t, &[5, 13, 20], &[512, 256], &o, &mut |s| log.push(s.to_string()), &f);
        let best = feasible(&rows);
        assert_eq!(best[0].ubatch, 512);
        assert_eq!(best[0].ncmoe, 12);
        assert_eq!(best[1].ncmoe, 11);
        assert!(log[0].starts_with("probe    ncmoe=5 ub=512"));
    }
}
