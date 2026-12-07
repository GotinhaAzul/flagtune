//! Budgeted two-stage search: screen everything cheap, confirm the winners.
//!
//! Stage 1 ranks every planned candidate with a small payload (no warmup),
//! then refines the screened winner along axes that are cheap to vary and
//! only matter on some machines (threads, when the CPU computes).
//! Stage 2 re-measures the top two with a longer workload and three
//! repetitions; their standard deviation decides the plateau.
//!
//! The prompt is never shorter than the largest ubatch being compared: a
//! 128-token prompt fits in one ubatch of any size, so prefill would not see
//! the ubatch at all and the axis would be chosen by noise.

use std::time::Instant;

use crate::engine::{Engine, EngineError};
use crate::planner::Candidate;
use crate::presets::Preset;
use crate::progress::{self, Event, Progress};

pub const SCREEN_PROMPT: i64 = 128;
pub const SCREEN_GEN: i64 = 32;
pub const CONFIRM_PROMPT: i64 = 512;
pub const CONFIRM_GEN: i64 = 128;
pub const CONFIRM_REPS: i64 = 3;
pub const PLATEAU_MARGIN: f64 = 0.03;
pub const EARLY_STOP_AFTER_STALE: i64 = 3;
/// Longest prompt a screen or confirm run uses, however large the ubatch.
pub const MAX_PROMPT: i64 = 2048;

/// Prompt length that lets every candidate's ubatch take effect.
pub fn prompt_for(cands: &[&Candidate], floor: i64) -> i64 {
    let ub = cands.iter().map(|c| c.ubatch).max().unwrap_or(0);
    ub.clamp(floor, MAX_PROMPT.max(floor))
}

#[derive(Debug, Clone)]
pub struct Measurement {
    pub cand: Candidate,
    pub stage: String,
    pub tg: f64,
    pub pp: f64,
    pub tg_std: f64,
    pub pp_std: f64,
    pub wall_s: f64,
    pub score: f64,
    pub ok: bool,
    pub error: String,
}

impl Measurement {
    fn failed(cand: &Candidate, stage: &str, error: String) -> Self {
        Measurement {
            cand: cand.clone(),
            stage: stage.into(),
            tg: 0.0,
            pp: 0.0,
            tg_std: 0.0,
            pp_std: 0.0,
            wall_s: 0.0,
            score: 0.0,
            ok: false,
            error,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct Outcome {
    pub best: Option<Measurement>,
    pub measurements: Vec<Measurement>,
    pub elapsed_s: f64,
    pub stopped: String,
    pub plateau: bool,
    pub screened: usize,
    pub confirmed: usize,
    pub runner_up: Option<Measurement>,
    /// Prompt tokens used by each stage (they follow the largest ubatch).
    pub screen_prompt: i64,
    pub confirm_prompt: i64,
}

fn refs(rows: &[Measurement]) -> (f64, f64) {
    let valid: Vec<&Measurement> = rows.iter().filter(|r| r.ok && (r.tg > 0.0 || r.pp > 0.0)).collect();
    if valid.is_empty() {
        return (0.0, 0.0);
    }
    (valid.iter().map(|r| r.tg).fold(f64::MIN, f64::max), valid.iter().map(|r| r.pp).fold(f64::MIN, f64::max))
}

/// One confirm run, estimated from the screened throughput.
fn confirm_cost(m: &Measurement, screen_prompt: i64, confirm_prompt: i64) -> f64 {
    let pp = m.pp.max(1e-6);
    let tg = m.tg.max(1e-6);
    let load = (m.wall_s - screen_prompt as f64 / pp - SCREEN_GEN as f64 / tg).max(0.5);
    (load + (confirm_prompt * (CONFIRM_REPS + 1)) as f64 / pp + (CONFIRM_GEN * (CONFIRM_REPS + 1)) as f64 / tg).max(2.0)
}

fn first_line(s: &str) -> String {
    s.lines().next().unwrap_or("").to_string()
}

fn by_score_desc(rows: &mut [Measurement]) {
    rows.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
}

pub struct Clock(Box<dyn Fn() -> f64>);

impl Clock {
    pub fn real() -> Self {
        let t0 = Instant::now();
        Clock(Box::new(move || t0.elapsed().as_secs_f64()))
    }
    pub fn custom(f: impl Fn() -> f64 + 'static) -> Self {
        Clock(Box::new(f))
    }
    fn now(&self) -> f64 {
        (self.0)()
    }
}

pub fn tune(
    engine: &dyn Engine,
    model_path: &str,
    candidates: &[Candidate],
    preset: &Preset,
    budget_s: f64,
    say: &mut dyn FnMut(&str),
    clock: &Clock,
) -> Outcome {
    tune_with(engine, model_path, candidates, preset, budget_s, say, clock, &|_| vec![])
}

/// Variants of a screened winner to screen as well (see `planner::thread_variants`).
pub type RefineFn<'a> = dyn Fn(&Candidate) -> Vec<Candidate> + 'a;

#[allow(clippy::too_many_arguments)]
pub fn tune_with(
    engine: &dyn Engine,
    model_path: &str,
    candidates: &[Candidate],
    preset: &Preset,
    budget_s: f64,
    say: &mut dyn FnMut(&str),
    clock: &Clock,
    refine: &RefineFn,
) -> Outcome {
    tune_with_progress(engine, model_path, candidates, preset, budget_s, &mut Progress::new(say, false), clock, refine)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn tune_with_progress(
    engine: &dyn Engine,
    model_path: &str,
    candidates: &[Candidate],
    preset: &Preset,
    budget_s: f64,
    progress: &mut Progress<'_>,
    clock: &Clock,
    refine: &RefineFn,
) -> Outcome {
    let start = clock.now();
    let all: Vec<&Candidate> = candidates.iter().collect();
    let screen_prompt = prompt_for(&all, SCREEN_PROMPT);
    let mut measurements: Vec<Measurement> = Vec::new();
    let mut screen_ok: Vec<Measurement> = Vec::new();
    let (mut ref_tg, mut ref_pp) = (0.0, 0.0);
    let mut best_score = 0.0;
    let mut stale = 0;
    let mut stopped = "done".to_string();

    // One tiny pass before screening: the first load pays the disk read.
    if candidates.len() > 1 {
        progress.emit(Event::Phase { phase: "screen".into(), current: candidates[0].label() });
        progress.note(&format!("preload  {}", candidates[0].label()));
        if let Ok(pre) = engine.run(model_path, &candidates[0], 16, 4, 1, false) {
            progress.note(&format!("  -> page cache warm ({:.1}s)", pre.wall_s));
        }
    }

    let mut queue: Vec<Candidate> = candidates.to_vec();
    let mut refined = false;
    let mut idx = 0;
    while idx < queue.len() || !refined {
        if idx >= queue.len() {
            // Every planned candidate is screened: vary the winner once.
            refined = true;
            let Some(best) = screen_ok.iter().max_by(|a, b| a.score.partial_cmp(&b.score).unwrap_or(std::cmp::Ordering::Equal)) else {
                break;
            };
            let extra: Vec<Candidate> = refine(&best.cand).into_iter().filter(|c| !queue.contains(c)).collect();
            if extra.is_empty() || clock.now() - start >= budget_s * 0.75 {
                break;
            }
            progress.note(&format!("refine   {} variant(s) of {}", extra.len(), best.cand.label()));
            stale = 0;
            queue.extend(extra);
            continue;
        }
        let cand = queue[idx].clone();
        let cand = &cand;
        idx += 1;
        let elapsed = clock.now() - start;
        if !screen_ok.is_empty() && elapsed >= budget_s * if refined { 0.75 } else { 0.65 } {
            stopped = "budget".into();
            if refined {
                break;
            }
            // Skip the rest of the plan but still give the winner its variants.
            idx = queue.len();
            continue;
        }
        if !refined && screen_ok.len() >= 4 && stale >= EARLY_STOP_AFTER_STALE {
            stopped = "plateau".into();
            idx = queue.len();
            continue;
        }
        progress.emit(progress::candidate("screen", cand, idx, queue.len()));
        progress.note(&format!("screen {}/{}  {}", idx, queue.len(), cand.label()));
        let m = match engine.run(model_path, cand, screen_prompt, SCREEN_GEN, 1, false) {
            Ok(r) => {
                let mut m = Measurement {
                    cand: cand.clone(),
                    stage: "screen".into(),
                    tg: r.tg,
                    pp: r.pp,
                    tg_std: r.tg_std,
                    pp_std: r.pp_std,
                    wall_s: r.wall_s,
                    score: 0.0,
                    ok: true,
                    error: String::new(),
                };
                screen_ok.push(m.clone());
                if ref_tg == 0.0 {
                    (ref_tg, ref_pp) = refs(&screen_ok);
                }
                m.score = preset.score(m.tg, m.pp, ref_tg, ref_pp);
                screen_ok.last_mut().unwrap().score = m.score;
                if m.score > best_score * (1.0 + PLATEAU_MARGIN) {
                    best_score = m.score;
                    stale = 0;
                } else {
                    best_score = f64::max(best_score, m.score);
                    stale += 1;
                }
                m
            }
            Err(EngineError::Setup(e)) | Err(EngineError::Bench { message: e, .. }) => {
                progress.note(&format!("  rejected: {}", first_line(&e)));
                Measurement::failed(cand, "screen", e)
            }
        };
        if m.ok {
            progress.note(&format!("  -> tg {:.1}  pp {:.0}  ({:.1}s)", m.tg, m.pp, m.wall_s));
        } else {
            progress.note("  -> no result");
        }
        progress.emit(progress::measurement(&m));
        measurements.push(m);
    }

    let screened = screen_ok.len();
    progress.note(&format!("screened {} candidate(s) in {:.0}s", screened, clock.now() - start));
    if screen_ok.is_empty() {
        return Outcome {
            best: None,
            measurements,
            elapsed_s: clock.now() - start,
            stopped: "no-valid".into(),
            screen_prompt,
            ..Default::default()
        };
    }

    let mut ranked = screen_ok.clone();
    by_score_desc(&mut ranked);

    let mut confirmed: Vec<Measurement> = Vec::new();
    let top: Vec<&Candidate> = ranked.iter().take(2).map(|m| &m.cand).collect();
    let confirm_prompt = prompt_for(&top, CONFIRM_PROMPT);
    for (idx, cm) in ranked.iter().take(2).enumerate() {
        let elapsed = clock.now() - start;
        if elapsed + confirm_cost(cm, screen_prompt, confirm_prompt) > budget_s * 0.95 {
            stopped = "budget".into();
            break;
        }
        progress.emit(progress::candidate("confirm", &cm.cand, idx + 1, top.len()));
        progress.note(&format!("confirm  {}", cm.cand.label()));
        match engine.run(model_path, &cm.cand, confirm_prompt, CONFIRM_GEN, CONFIRM_REPS, true) {
            Ok(r) => {
                let m = Measurement {
                    cand: cm.cand.clone(),
                    stage: "confirm".into(),
                    tg: r.tg,
                    pp: r.pp,
                    tg_std: r.tg_std,
                    pp_std: r.pp_std,
                    wall_s: r.wall_s,
                    score: 0.0,
                    ok: true,
                    error: String::new(),
                };
                progress.note(&format!("  -> tg {:.1} ± {:.1}  pp {:.0} ± {:.0}", m.tg, m.tg_std, m.pp, m.pp_std));
                progress.emit(progress::measurement(&m));
                confirmed.push(m.clone());
                measurements.push(m);
            }
            Err(EngineError::Setup(e)) | Err(EngineError::Bench { message: e, .. }) => {
                progress.note(&format!("  rejected: {}", first_line(&e)));
                let m = Measurement::failed(&cm.cand, "confirm", e);
                progress.emit(progress::measurement(&m));
                measurements.push(m);
            }
        }
    }

    let (best, runner, mut plateau);
    if !confirmed.is_empty() {
        let (ctg, cpp) = refs(&confirmed);
        for m in confirmed.iter_mut() {
            m.score = if m.ok { preset.score(m.tg, m.pp, ctg, cpp) } else { 0.0 };
        }
        // Keep the scores on the recorded measurements too (the report sorts by them).
        for m in measurements.iter_mut().filter(|m| m.stage == "confirm" && m.ok) {
            m.score = preset.score(m.tg, m.pp, ctg, cpp);
        }
        by_score_desc(&mut confirmed);
        best = confirmed[0].clone();
        runner = confirmed.get(1).cloned();
        plateau = false;
    } else {
        best = ranked[0].clone();
        runner = ranked.get(1).cloned();
        plateau = stopped == "plateau";
    }
    if let Some(r) = &runner {
        if best.score > 0.0 {
            plateau = (best.score - r.score) / best.score < PLATEAU_MARGIN;
        }
    }
    // The screen measurements carry the scores computed while screening.
    for m in measurements.iter_mut().filter(|m| m.stage == "screen" && m.ok) {
        if let Some(s) = screen_ok.iter().find(|s| s.cand == m.cand) {
            m.score = s.score;
        }
    }
    if stopped == "done" && plateau {
        stopped = "plateau".into();
    }
    Outcome {
        best: Some(best),
        measurements,
        elapsed_s: clock.now() - start,
        stopped,
        plateau,
        screened,
        confirmed: confirmed.len(),
        runner_up: runner,
        screen_prompt,
        confirm_prompt,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::tests::FakeEngine;
    use crate::presets;

    fn cands() -> Vec<Candidate> {
        [256, 512, 1024, 2048]
            .iter()
            .map(|ub| Candidate {
                ngl: 33,
                ncmoe: 0,
                threads: 8,
                batch: *ub,
                ubatch: *ub,
                ctk: "q8_0".into(),
                ctv: "q8_0".into(),
                fa: "on".into(),
            })
            .collect()
    }

    #[test]
    fn finds_the_fastest_and_confirms_two() {
        let mut e = FakeEngine::new();
        e.tg = Box::new(|c, _, _| 50.0 - (c.ubatch - 1024).abs() as f64 / 100.0);
        let preset = presets::get("fastest").unwrap();
        let mut log = Vec::new();
        let o = tune(&e, "m", &cands(), &preset, 300.0, &mut |s| log.push(s.to_string()), &Clock::custom(|| 0.0));
        assert_eq!(o.best.as_ref().unwrap().cand.ubatch, 1024);
        assert_eq!(o.confirmed, 2);
        assert_eq!(o.screened, 4);
        assert!(log.iter().any(|l| l.starts_with("screen 1/4")));
        assert!(log.iter().any(|l| l.starts_with("confirm")));
    }

    #[test]
    fn oom_candidates_are_rejected_not_fatal() {
        let mut e = FakeEngine::new();
        let c = cands();
        e.fail = vec![c[0].label(), c[1].label()];
        let preset = presets::get("balanced").unwrap();
        let o = tune(&e, "m", &c, &preset, 300.0, &mut |_| {}, &Clock::custom(|| 0.0));
        assert!(o.best.is_some());
        assert_eq!(o.measurements.iter().filter(|m| !m.ok).count(), 2);
    }

    #[test]
    fn nothing_loads() {
        let mut e = FakeEngine::new();
        let c = cands();
        e.fail = c.iter().map(|x| x.label()).collect();
        let preset = presets::get("balanced").unwrap();
        let o = tune(&e, "m", &c, &preset, 300.0, &mut |_| {}, &Clock::custom(|| 0.0));
        assert!(o.best.is_none());
        assert_eq!(o.stopped, "no-valid");
    }

    #[test]
    fn the_prompt_covers_the_largest_ubatch() {
        let e = std::rc::Rc::new(std::cell::RefCell::new(Vec::<i64>::new()));
        struct Rec(std::rc::Rc<std::cell::RefCell<Vec<i64>>>);
        impl Engine for Rec {
            fn run(&self, _m: &str, _c: &Candidate, p: i64, _n: i64, _r: i64, _w: bool) -> Result<crate::engine::BenchResult, EngineError> {
                self.0.borrow_mut().push(p);
                Ok(crate::engine::BenchResult { tg: 50.0, pp: 500.0, ..Default::default() })
            }
        }
        let preset = presets::get("balanced").unwrap();
        let o = tune(&Rec(e.clone()), "m", &cands(), &preset, 300.0, &mut |_| {}, &Clock::custom(|| 0.0));
        let prompts = e.borrow().clone();
        // preload (16), every screen at 2048 (the largest ubatch); the confirm
        // follows the pair it compares (all tie, so ub 256 and 512: 512).
        assert_eq!(prompts, vec![16, 2048, 2048, 2048, 2048, 512, 512]);
        assert_eq!((o.screen_prompt, o.confirm_prompt), (2048, 512));
        let small: Vec<Candidate> = cands().into_iter().take(1).collect();
        let refs: Vec<&Candidate> = small.iter().collect();
        assert_eq!(prompt_for(&refs, SCREEN_PROMPT), 256);
        assert_eq!(prompt_for(&refs, CONFIRM_PROMPT), 512);
    }

    #[test]
    fn refine_screens_variants_of_the_winner_and_can_win() {
        let mut e = FakeEngine::new();
        // Fewer threads decode faster on this "CPU".
        e.tg = Box::new(|c, _, _| 40.0 + (8 - c.threads) as f64 * 3.0 + if c.ubatch == 512 { 1.0 } else { 0.0 });
        let preset = presets::get("fastest").unwrap();
        let refine = |c: &Candidate| vec![Candidate { threads: 7, ..c.clone() }, Candidate { threads: 4, ..c.clone() }];
        let mut log = Vec::new();
        let o = tune_with(&e, "m", &cands(), &preset, 300.0, &mut |s| log.push(s.to_string()), &Clock::custom(|| 0.0), &refine);
        let best = o.best.unwrap().cand;
        assert_eq!((best.threads, best.ubatch), (4, 512));
        assert!(log.iter().any(|l| l.starts_with("refine   2 variant(s)")));
        assert_eq!(o.screened, 6);
    }

    #[test]
    fn identical_configs_plateau() {
        let e = FakeEngine::new();
        let preset = presets::get("balanced").unwrap();
        let o = tune(&e, "m", &cands(), &preset, 300.0, &mut |_| {}, &Clock::custom(|| 0.0));
        assert!(o.plateau);
        assert_eq!(o.stopped, "plateau");
    }
}
