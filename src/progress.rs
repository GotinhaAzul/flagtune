//! Internal tune-child protocol. Human output is never an input to the UI.
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use crate::planner::Candidate;

pub(crate) const CHILD_ENV: &str = "FLAGTUNE_CHILD";
pub(crate) const PREFIX: &str = "@flagtune-tune-v1 ";

#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub(crate) enum Event {
    Phase { phase: String, current: String },
    Probe { ncmoe: i64, ubatch: i64 },
    ProbeResult { ok: bool, free_mib: i64, load_s: f64, error: String },
    Candidate { stage: String, label: String, flags: Map<String, Value>, step: usize, total: usize },
    Measurement { ok: bool, tg: f64, tg_std: f64, pp: f64, error: String },
    Spec { name: String },
    SpecResult { code: Option<f64>, prose: Option<f64>, error: String },
    SpecChoice { name: String },
    Context { context: i64, validated: Option<bool>, free_mib: Option<i64>, error: Option<String> },
    Report { best: Option<Value>, stopped: String },
}

pub(crate) struct Progress<'a> {
    output: &'a mut dyn FnMut(&str),
    events: bool,
}

impl<'a> Progress<'a> {
    pub(crate) fn new(output: &'a mut dyn FnMut(&str), events: bool) -> Self {
        Self { output, events }
    }

    pub(crate) fn note(&mut self, message: &str) {
        (self.output)(message);
    }

    pub(crate) fn emit(&mut self, event: Event) {
        if self.events {
            (self.output)(&format!("{PREFIX}{}", serde_json::to_string(&event).expect("serializable progress event")));
        }
    }
}

pub(crate) fn parse(line: &str) -> Option<Event> {
    serde_json::from_str(line.strip_prefix(PREFIX)?).ok()
}

fn flags(c: &Candidate) -> Map<String, Value> {
    let mut flags = Map::from_iter([
        ("ngl".into(), json!(c.ngl.to_string())),
        ("ub".into(), json!(c.ubatch.to_string())),
        ("kv".into(), json!(c.ctk)),
        ("t".into(), json!(c.threads.to_string())),
    ]);
    if c.ncmoe != 0 {
        flags.insert("ncmoe".into(), json!(c.ncmoe.to_string()));
    }
    if c.fa != "auto" {
        flags.insert("fa".into(), json!(c.fa));
    }
    flags
}

pub(crate) fn candidate(stage: &str, c: &Candidate, step: usize, total: usize) -> Event {
    Event::Candidate { stage: stage.into(), label: c.label(), flags: flags(c), step, total }
}

pub(crate) fn measurement(m: &crate::search::Measurement) -> Event {
    Event::Measurement { ok: m.ok, tg: m.tg, tg_std: m.tg_std, pp: m.pp, error: m.error.lines().next().unwrap_or_default().into() }
}

pub(crate) fn winner(c: &Candidate, m: &crate::search::Measurement) -> Value {
    json!({"flags": c.label(), "flag_map": flags(c), "tg": m.tg, "tg_std": m.tg_std, "pp": m.pp, "stage": m.stage, "final": true})
}

pub(crate) struct Tracker(Value);

impl Tracker {
    pub(crate) fn new() -> Self {
        Self(json!({
            "phase": "starting", "seen": [], "step": 0, "total": 0, "current": "",
            "best": null, "rows": [], "probes": [], "context": null, "validated": null,
            "stopped": "", "spec_rows": [], "spec": null
        }))
    }

    fn phase(&mut self, phase: &str, current: &str) {
        self.0["phase"] = json!(phase);
        self.0["current"] = json!(current);
        let seen = self.0["seen"].as_array_mut().unwrap();
        if !seen.iter().any(|p| p == phase) {
            seen.push(json!(phase));
        }
    }

    fn append(&mut self, key: &str, row: Value) {
        self.0[key].as_array_mut().unwrap().push(row);
    }

    fn last(&mut self, key: &str) -> Option<&mut Value> {
        self.0[key].as_array_mut()?.last_mut()
    }

    pub(crate) fn apply(&mut self, event: Event) {
        match event {
            Event::Phase { phase, current } => self.phase(&phase, &current),
            Event::Probe { ncmoe, ubatch } => {
                self.phase("placement", &format!("ncmoe={ncmoe} ub={ubatch}"));
                self.append("probes", json!({"ncmoe": ncmoe, "ubatch": ubatch, "ok": null}));
            }
            Event::ProbeResult { ok, free_mib, load_s, error } => {
                if let Some(row) = self.last("probes") {
                    row["ok"] = json!(ok);
                    if ok {
                        row["free_mib"] = json!(free_mib);
                        row["load_s"] = json!(load_s);
                    } else {
                        row["error"] = json!(error);
                    }
                }
            }
            Event::Candidate { stage, label, flags, step, total } => {
                self.phase(&stage, &label);
                self.0["step"] = json!(step);
                self.0["total"] = json!(total);
                self.append("rows", json!({"stage": stage, "label": label, "flags": flags, "ok": null}));
            }
            Event::Measurement { ok, tg, tg_std, pp, error } => {
                let Some(row) = self.last("rows") else { return };
                row["ok"] = json!(ok);
                if !ok {
                    row["error"] = json!(error);
                    return;
                }
                row["tg"] = json!(tg);
                row["tg_std"] = json!(tg_std);
                row["pp"] = json!(pp);
                let stage = row["stage"].as_str().unwrap();
                let candidate = json!({"flags": row["label"], "flag_map": row["flags"], "tg": tg, "tg_std": tg_std, "pp": pp, "stage": stage, "final": false});
                let previous = &self.0["best"];
                if previous.is_null()
                    || (previous["stage"] == candidate["stage"] && tg > previous["tg"].as_f64().unwrap_or_default())
                    || (previous["stage"] == "screen" && candidate["stage"] == "confirm")
                {
                    self.0["best"] = candidate;
                }
            }
            Event::Spec { name } => {
                self.phase("spec", &name);
                self.append("spec_rows", json!({"name": name, "ok": null}));
            }
            Event::SpecResult { code, prose, error } => {
                if let Some(row) = self.last("spec_rows") {
                    row["ok"] = json!(code.is_some());
                    if code.is_some() {
                        row["code"] = json!(code);
                        row["prose"] = json!(prose);
                    } else {
                        row["error"] = json!(error);
                    }
                }
            }
            Event::SpecChoice { name } => {
                self.phase("spec", "");
                self.0["spec"] = json!(name);
            }
            Event::Context { context, validated, free_mib, error } => {
                self.phase("validate", &format!("context {context}"));
                self.0["context"] = json!(context);
                self.0["validated"] = json!(validated);
                if let Some(free_mib) = free_mib {
                    self.0["validated_free_mib"] = json!(free_mib);
                }
                if let Some(error) = error {
                    self.0["validation_error"] = json!(error);
                }
            }
            Event::Report { best, stopped } => {
                self.phase("report", "");
                self.0["best"] = json!(best);
                self.0["stopped"] = json!(stopped);
            }
        }
    }

    pub(crate) fn in_report(&self) -> bool {
        self.0["phase"] == "report"
    }

    pub(crate) fn snapshot(&self) -> Value {
        let mut snapshot = self.0.clone();
        let rows = snapshot["rows"].as_array_mut().unwrap();
        rows.drain(..rows.len().saturating_sub(24));
        for row in rows {
            row.as_object_mut().unwrap().remove("flags");
        }
        snapshot
    }
}
