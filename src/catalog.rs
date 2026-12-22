//! Curated model catalog and deterministic fit arithmetic.
//!
//! The catalog is editorial data (sizes, context, KV slope, tiers); the fit is
//! arithmetic against the machine. No model is loaded here, so the result is a
//! budget, not a benchmark.

use std::cmp::Ordering;
use std::path::PathBuf;

use serde_json::{json, Map, Value};

pub const OVERHEAD_MIB: f64 = 768.0;
pub const GB_TO_MIB: f64 = 1e9 / (1024.0 * 1024.0);
pub const OS_RESERVE_DEFAULT_GB: f64 = 3.0;
pub const DEFAULT_BROWSE_CONTEXT: i64 = if cfg!(target_os = "android") { 8192 } else { 32768 };

pub const TIGHT_VRAM_HEADROOM_MIB: f64 = 1024.0;
pub const TIGHT_HOST_SHARE: f64 = 0.60;
pub const TIGHT_CPU_SHARE: f64 = 0.80;
/// Most of the usable RAM a host offload may take (the rest is page cache and apps).
pub const HOST_SHARE_MAX: f64 = 0.65;
/// Smallest share of a MoE assumed to stay on the GPU (attention, shared experts,
/// embeddings); the model's active/total parameter ratio is used when larger,
/// since the always-on weights are a subset of the active ones.
pub const MOE_GPU_FLOOR_MIN: f64 = 0.06;
/// A dense split below this GPU share decodes at roughly CPU speed: not offered.
pub const DENSE_MIN_GPU_SHARE: f64 = 0.5;
/// Below this share a dense split works but is slow enough to call tight.
pub const DENSE_TIGHT_GPU_SHARE: f64 = 0.75;
/// Shortest context an offload may cut down to before it is not worth offering.
pub const MIN_OFFLOAD_CTX: i64 = 8192;

const EMBEDDED_MODELS: &str = include_str!("../catalog/models.json");
const EMBEDDED_TIERS: &str = include_str!("../catalog/tiers.json");

const REQUIRED: [&str; 12] = [
    "id",
    "name",
    "params_total_b",
    "params_active_b",
    "moe",
    "license",
    "native_ctx",
    "modalities",
    "quants",
    "kv_mib_per_1k",
    "tiers",
    "evidence",
];

pub fn tier_name(t: i64) -> &'static str {
    match t {
        3 => "S",
        2 => "A",
        1 => "B",
        _ => "-",
    }
}

#[derive(Debug, Clone, Default)]
pub struct Model {
    pub id: String,
    pub name: String,
    pub repo: String,
    pub params_total_b: f64,
    pub params_active_b: f64,
    pub moe: bool,
    pub license: String,
    pub native_ctx: i64,
    pub practical_ctx: i64,
    pub modalities: Vec<String>,
    /// Quant name -> download size in GB, in catalog order.
    pub quants: Vec<(String, f64)>,
    /// The quant offered first when no tier picks one (`default` in models.json).
    pub default_quant: String,
    pub kv_mib_per_1k: f64,
    pub kv_source: String,
    pub tiers: Vec<(String, i64)>,
    pub evidence: String,
    pub notes: String,
    pub tune_args: Vec<String>,
    /// Looped architectures, e.g. {"blocks": 24, "passes": 48}.
    pub loop_: Map<String, Value>,
}

impl Model {
    pub fn quant(&self, q: &str) -> Option<f64> {
        self.quants.iter().find(|(k, _)| k == q).map(|(_, v)| *v)
    }
    pub fn has_quant(&self, q: &str) -> bool {
        self.quant(q).is_some()
    }
    pub fn tier(&self, use_: &str) -> i64 {
        self.tiers.iter().find(|(k, _)| k == use_).map(|(_, v)| *v).unwrap_or(0)
    }
    pub fn tier_max(&self) -> i64 {
        self.tiers.iter().map(|(_, v)| *v).max().unwrap_or(0)
    }
    pub fn looped(&self) -> bool {
        !self.loop_.is_empty()
    }
    /// Quants ordered largest download first (stable for ties).
    pub fn quants_by_size_desc(&self) -> Vec<String> {
        let mut q = self.quants.clone();
        q.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));
        q.into_iter().map(|(k, _)| k).collect()
    }
}

#[derive(Debug, Clone)]
pub struct Fit {
    pub model: Model,
    pub quant: String,
    /// full, partial, cpu, no
    pub status: String,
    pub context: i64,
    pub max_ctx: i64,
    pub weights_mib: f64,
    pub kv_mib: f64,
    pub total_mib: f64,
    pub host_mib: f64,
    pub headroom_mib: f64,
    pub reason: String,
}

#[allow(clippy::too_many_arguments)]
fn fit(
    model: &Model,
    quant: &str,
    status: &str,
    context: i64,
    max_ctx: i64,
    weights: f64,
    kv: f64,
    total: f64,
    host: f64,
    headroom: f64,
    reason: impl Into<String>,
) -> Fit {
    Fit {
        model: model.clone(),
        quant: quant.to_string(),
        status: status.to_string(),
        context,
        max_ctx,
        weights_mib: weights,
        kv_mib: kv,
        total_mib: total,
        host_mib: host,
        headroom_mib: headroom,
        reason: reason.into(),
    }
}

fn env_path(var: &str) -> Option<PathBuf> {
    std::env::var(var).ok().filter(|v| !v.trim().is_empty()).map(PathBuf::from)
}

fn read_source(path: Option<&str>, env: &str, embedded: &'static str) -> Result<String, String> {
    let p = path.map(PathBuf::from).or_else(|| env_path(env));
    match p {
        Some(p) => std::fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display())),
        None => Ok(embedded.to_string()),
    }
}

/// Phones report less RAM than they are sold with and keep more of it busy,
/// so they climb a ladder of their own.
fn use_phone_ladder(tiers: &mut Value) {
    if let Some(phone) = tiers.get("phone").cloned() {
        tiers["ram"] = phone;
    }
    if let Some(reserve) = tiers["os_reserve_gb"].get("android").cloned() {
        tiers["os_reserve_gb"] = json!({"default": reserve});
    }
}

pub fn load_tiers(path: Option<&str>) -> Result<Value, String> {
    let text = read_source(path, "FLAGTUNE_TIERS", EMBEDDED_TIERS)?;
    let mut data: Value = serde_json::from_str(&text).map_err(|e| format!("tiers.json: {e}"))?;
    if cfg!(target_os = "android") {
        use_phone_ladder(&mut data);
    }
    for key in ["ram", "vram", "combined"] {
        if data.get(key).is_none() {
            return Err(format!("tiers.json: missing {key}"));
        }
    }
    Ok(data)
}

fn platform_key() -> &'static str {
    if cfg!(target_os = "linux") {
        "linux"
    } else if cfg!(target_os = "macos") {
        "macos"
    } else if cfg!(windows) {
        "windows"
    } else {
        ""
    }
}

fn num(v: &Value) -> Option<f64> {
    match v {
        Value::Number(n) => n.as_f64(),
        Value::String(s) => s.trim().parse().ok(),
        _ => None,
    }
}

fn getf(v: &Value, key: &str, default: f64) -> f64 {
    v.get(key).and_then(num).unwrap_or(default)
}

/// RAM kept for the OS before a model may use the rest (tiers.json `os_reserve_gb`).
pub fn os_reserve_mib(tiers: Option<&Value>) -> f64 {
    let owned;
    let tiers = match tiers {
        Some(t) => Some(t),
        None => {
            owned = load_tiers(None).ok();
            owned.as_ref()
        }
    };
    let table = tiers.and_then(|t| t.get("os_reserve_gb")).cloned().unwrap_or(Value::Null);
    let gb = table.get(platform_key()).and_then(num).or_else(|| table.get("default").and_then(num)).unwrap_or(OS_RESERVE_DEFAULT_GB);
    ((gb * 1024.0) as i64) as f64
}

/// (budget, ram, rung, kind) rows the machine reaches, highest quality first.
pub fn tier_candidates(tiers: &Value, vram_mib: i64, ram_mib: i64, unified: bool) -> Vec<(f64, f64, Value, String)> {
    let vram_gb = vram_mib as f64 * 1.048576 / 1000.0;
    let ram_gb = ram_mib as f64 * 1.048576 / 1000.0;
    let list = |k: &str| tiers.get(k).and_then(|v| v.as_array()).cloned().unwrap_or_default();
    let ram_rows = || {
        let mut v: Vec<(f64, f64, Value, String)> = list("ram")
            .into_iter()
            .filter(|t| getf(t, "ram_gb", 0.0) <= ram_gb)
            .map(|t| (getf(&t, "ram_gb", 0.0), 0.0, t, "ram".to_string()))
            .collect();
        v.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal));
        v
    };
    if unified || vram_mib <= 0 {
        return ram_rows();
    }
    let mut rows = Vec::new();
    for t in list("combined") {
        if getf(&t, "vram_gb", 0.0) <= vram_gb && getf(&t, "ram_gb", 0.0) <= ram_gb {
            rows.push((getf(&t, "vram_gb", 0.0), getf(&t, "ram_gb", 0.0), t, "combined".to_string()));
        }
    }
    for t in list("vram") {
        if getf(&t, "vram_gb", 0.0) <= vram_gb {
            rows.push((getf(&t, "vram_gb", 0.0), 0.0, t, "vram".to_string()));
        }
    }
    rows.sort_by(|a, b| (b.0, b.1).partial_cmp(&(a.0, a.1)).unwrap_or(Ordering::Equal));
    // A card below the smallest GPU rung still runs the RAM ladder, with the
    // GPU taking what it can (attention and KV for a MoE, some layers for a dense model).
    rows.extend(ram_rows());
    rows
}

/// (fit, kind, rung) from the quality ladder, walking down past rungs whose
/// arithmetic says they cannot load.
pub fn pick_tier(
    models: &[Model],
    vram_mib: i64,
    ram_mib: i64,
    unified: bool,
    tiers: Option<&Value>,
) -> Result<Option<(Fit, String, Value)>, String> {
    let owned;
    let data = match tiers {
        Some(t) => t,
        None => {
            owned = load_tiers(None)?;
            &owned
        }
    };
    let reserve = os_reserve_mib(Some(data));
    let mut first = None;
    for (_v, _r, rung, kind) in tier_candidates(data, vram_mib, ram_mib, unified) {
        let id = rung.get("model").and_then(|v| v.as_str()).unwrap_or("");
        let Some(model) = models.iter().find(|m| m.id == id) else {
            return Err(format!("tiers.json references unknown model {id}"));
        };
        let context = (getf(&rung, "context", 32768.0) as i64).min(model.practical_ctx);
        let quant = rung.get("quant").and_then(|v| v.as_str()).unwrap_or("");
        if !model.has_quant(quant) {
            return Err(format!("tiers.json: {id} has no quant {quant}"));
        }
        let f = fit_model(model, quant, vram_mib, ram_mib, context, unified, Some(reserve));
        let ok = f.status != "no";
        if first.is_none() {
            first = Some((f.clone(), kind.clone(), rung.clone()));
        }
        if ok {
            return Ok(Some((f, kind, rung)));
        }
    }
    Ok(first)
}

pub fn tiers_text(tiers: &Value, models: &[Model]) -> String {
    let line = |row: &Value, budget: String| -> String {
        let id = row.get("model").and_then(|v| v.as_str()).unwrap_or("");
        let name = models.iter().find(|m| m.id == id).map(|m| m.name.clone()).unwrap_or_else(|| id.to_string());
        format!(
            "  {:<9} {} · {} · {}K",
            budget,
            name,
            row.get("quant").and_then(|v| v.as_str()).unwrap_or(""),
            getf(row, "context", 0.0) as i64 / 1024
        )
    };
    let list = |k: &str| tiers.get(k).and_then(|v| v.as_array()).cloned().unwrap_or_default();
    let mut out =
        vec![format!("RAM only (total RAM; each rung leaves {} GB for the OS)", (os_reserve_mib(Some(tiers)) / 1024.0).round() as i64)];
    for row in list("ram") {
        out.push(line(&row, format!("{} GB", getf(&row, "ram_gb", 0.0) as i64)));
    }
    out.push(String::new());
    out.push("VRAM (system RAM assumed available)".into());
    for row in list("vram") {
        out.push(line(&row, format!("{} GB", getf(&row, "vram_gb", 0.0) as i64)));
    }
    out.push(String::new());
    out.push("RAM + VRAM".into());
    for row in list("combined") {
        out.push(line(&row, format!("{}+{}", getf(&row, "vram_gb", 0.0) as i64, getf(&row, "ram_gb", 0.0) as i64)));
    }
    out.join("\n")
}

fn str_of(raw: &Value, k: &str) -> String {
    raw.get(k).and_then(|v| v.as_str()).unwrap_or("").to_string()
}

pub fn load(path: Option<&str>) -> Result<Vec<Model>, String> {
    let text = read_source(path, "FLAGTUNE_CATALOG", EMBEDDED_MODELS)?;
    let data: Value = serde_json::from_str(&text).map_err(|e| format!("models.json: {e}"))?;
    let mut out = Vec::new();
    for raw in data.get("models").and_then(|v| v.as_array()).cloned().unwrap_or_default() {
        let missing: Vec<&str> = REQUIRED.iter().copied().filter(|k| raw.get(*k).is_none()).collect();
        if !missing.is_empty() {
            return Err(format!("{}: missing {}", raw.get("id").and_then(|v| v.as_str()).unwrap_or("?"), missing.join(", ")));
        }
        let native = num(&raw["native_ctx"]).unwrap_or(0.0) as i64;
        let practical = raw.get("practical_ctx").and_then(num).map(|v| v as i64).filter(|v| *v > 0).unwrap_or(native);
        let quants =
            raw["quants"].as_object().map(|m| m.iter().map(|(k, v)| (k.clone(), num(v).unwrap_or(0.0))).collect()).unwrap_or_default();
        let tiers = raw["tiers"]
            .as_object()
            .map(|m| m.iter().map(|(k, v)| (k.clone(), num(v).unwrap_or(0.0) as i64)).collect())
            .unwrap_or_default();
        let strings = |k: &str| -> Vec<String> {
            raw.get(k)
                .and_then(|v| v.as_array())
                .map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect())
                .unwrap_or_default()
        };
        out.push(Model {
            id: str_of(&raw, "id"),
            name: str_of(&raw, "name"),
            repo: str_of(&raw, "repo"),
            params_total_b: num(&raw["params_total_b"]).unwrap_or(0.0),
            params_active_b: num(&raw["params_active_b"]).unwrap_or(0.0),
            moe: raw["moe"].as_bool().unwrap_or(false),
            license: str_of(&raw, "license"),
            native_ctx: native,
            practical_ctx: practical,
            modalities: strings("modalities"),
            default_quant: str_of(&raw, "default"),
            quants,
            kv_mib_per_1k: num(&raw["kv_mib_per_1k"]).unwrap_or(0.0),
            kv_source: str_of(&raw, "kv_source"),
            tiers,
            evidence: str_of(&raw, "evidence"),
            notes: str_of(&raw, "notes"),
            tune_args: strings("tune_args"),
            loop_: raw.get("loop").and_then(|v| v.as_object()).cloned().unwrap_or_default(),
        });
    }
    Ok(out)
}

fn caps(vram_mib: i64, ram_mib: i64, unified: bool) -> (f64, f64) {
    if unified {
        return ((ram_mib - 4096).max(0) as f64, (ram_mib - 1024).max(0) as f64);
    }
    ((vram_mib - 512).max(0) as f64, (ram_mib - 1024).max(0) as f64)
}

/// RAM a CPU-only load may use: the whole machine minus the OS reserve.
fn cpu_cap(ram_mib: i64, unified: bool, reserve_mib: Option<f64>) -> f64 {
    let reserve = reserve_mib.unwrap_or_else(|| os_reserve_mib(None));
    if unified {
        return (ram_mib as f64 - reserve.max(4096.0)).max(0.0);
    }
    (ram_mib as f64 - reserve).max(0.0)
}

pub fn fit_model(model: &Model, quant: &str, vram_mib: i64, ram_mib: i64, context: i64, unified: bool, reserve_mib: Option<f64>) -> Fit {
    let weights = model.quant(quant).unwrap_or(0.0) * GB_TO_MIB;
    let ctx = context.min(model.practical_ctx).max(1024);
    let kv = model.kv_mib_per_1k * ctx as f64 / 1000.0;
    let total = weights + kv + OVERHEAD_MIB;
    let (vram_cap, ram_cap) = caps(vram_mib, ram_mib, unified);

    if !unified && vram_mib <= 0 {
        let cap = cpu_cap(ram_mib, unified, reserve_mib);
        if total <= cap * 0.95 {
            return fit(model, quant, "cpu", ctx, model.practical_ctx, weights, kv, total, 0.0, 0.0, "CPU only; expect single-digit tok/s");
        }
        return fit(model, quant, "no", ctx, 0, weights, kv, total, 0.0, 0.0, "does not fit in RAM");
    }

    if total <= vram_cap {
        let max_ctx = ((vram_cap - weights - OVERHEAD_MIB) / model.kv_mib_per_1k.max(1e-6) * 1000.0) as i64;
        let max_ctx = max_ctx.min(model.practical_ctx).max(1024);
        return fit(model, quant, "full", ctx, max_ctx, weights, kv, total, 0.0, vram_cap - total, "fully resident");
    }

    // RAM offload is a real option: a MoE keeps attention, shared weights and
    // the KV cache on the card and streams experts from RAM (decode stays
    // fast, since only the active experts are read); a dense model splits by
    // layer, and the host share slows decode in proportion.
    let host_cap = ram_cap * HOST_SHARE_MAX;
    if unified {
        // One pool of memory: there is no host to offload to.
        return fit(
            model,
            quant,
            "no",
            ctx,
            0,
            weights,
            kv,
            total,
            0.0,
            0.0,
            format!("needs {:.1} GiB of the unified memory", total / 1024.0),
        );
    }
    if model.moe {
        let floor = weights * moe_gpu_floor(model);
        let kv_room = vram_cap - floor - OVERHEAD_MIB;
        let fit_ctx = ((kv_room / model.kv_mib_per_1k.max(1e-6) * 1000.0) as i64).min(model.practical_ctx);
        let ctx_p = ctx.min(fit_ctx);
        if kv_room > 0.0 && ctx_p >= MIN_OFFLOAD_CTX.min(ctx) {
            let kv_p = model.kv_mib_per_1k * ctx_p as f64 / 1000.0;
            let on_gpu = (vram_cap - kv_p - OVERHEAD_MIB).min(weights);
            let host = weights - on_gpu;
            if host <= host_cap {
                let reason = if ctx_p < ctx {
                    format!("experts on the host; context cut to {}K to fit the card", ctx_p / 1024)
                } else {
                    "experts on the host".into()
                };
                let total_p = weights + kv_p + OVERHEAD_MIB;
                return fit(
                    model,
                    quant,
                    "partial",
                    ctx_p,
                    fit_ctx.max(ctx_p),
                    weights,
                    kv_p,
                    total_p,
                    host,
                    vram_cap - (on_gpu + kv_p + OVERHEAD_MIB),
                    reason,
                );
            }
        }
    } else {
        // KV follows its layer, so the split is over weights + KV.
        let share = ((vram_cap - OVERHEAD_MIB) / (weights + kv)).clamp(0.0, 1.0);
        let host = (1.0 - share) * (weights + kv);
        if share >= DENSE_MIN_GPU_SHARE && host <= host_cap {
            return fit(
                model,
                quant,
                "partial",
                ctx,
                ctx,
                weights,
                kv,
                total,
                host,
                0.0,
                format!("{:.0}% of the layers on the host; decode slows with the host share", (1.0 - share) * 100.0),
            );
        }
    }
    fit(model, quant, "no", ctx, 0, weights, kv, total, 0.0, 0.0, format!("needs {:.1} GiB VRAM + KV; no safe offload", weights / 1024.0))
}

/// Share of a MoE's weights that must stay on the GPU with every expert on the host.
pub fn moe_gpu_floor(model: &Model) -> f64 {
    let ratio = if model.params_total_b > 0.0 { model.params_active_b / model.params_total_b } else { 0.0 };
    ratio.clamp(MOE_GPU_FLOOR_MIN, 1.0)
}

/// Share of a dense model that stays on the GPU (1.0 for anything else).
pub fn gpu_share(f: &Fit) -> f64 {
    if f.status != "partial" || f.model.moe || f.total_mib <= 0.0 {
        return 1.0;
    }
    let split = f.weights_mib + f.kv_mib;
    if split <= 0.0 {
        return 1.0;
    }
    1.0 - f.host_mib / split
}

/// "ok", "tight" or "no": what a beginner must know about a fit.
pub fn fit_grade(f: &Fit, vram_mib: i64, ram_mib: i64, unified: bool) -> &'static str {
    if f.status == "no" {
        return "no";
    }
    let (_vram_cap, ram_cap) = caps(vram_mib, ram_mib, unified);
    if f.status == "full" && f.headroom_mib < TIGHT_VRAM_HEADROOM_MIB {
        return "tight";
    }
    if f.status == "partial" && ram_cap > 0.0 && f.host_mib > ram_cap * TIGHT_HOST_SHARE {
        return "tight";
    }
    if f.status == "partial" && gpu_share(f) < DENSE_TIGHT_GPU_SHARE {
        return "tight";
    }
    if f.status == "cpu" && f.total_mib > cpu_cap(ram_mib, unified, None) * TIGHT_CPU_SHARE {
        return "tight";
    }
    "ok"
}

/// The owner's hand-ordered list for the largest budget this machine reaches.
pub fn manual_row(tiers: &Value, vram_mib: i64, ram_mib: i64, unified: bool) -> Option<Value> {
    let rows = tiers.get("manual").and_then(|v| v.as_array()).cloned().unwrap_or_default();
    let vram_gb = if unified { 0.0 } else { vram_mib as f64 * 1.048576 / 1000.0 };
    let ram_gb = ram_mib as f64 * 1.048576 / 1000.0;
    let mut best: Option<Value> = None;
    for r in rows {
        if getf(&r, "vram_gb", 0.0) <= vram_gb + 0.5 && getf(&r, "ram_gb", 0.0) <= ram_gb + 0.5 {
            let key = (getf(&r, "vram_gb", 0.0), getf(&r, "ram_gb", 0.0));
            let better = match &best {
                None => true,
                Some(b) => key > (getf(b, "vram_gb", 0.0), getf(b, "ram_gb", 0.0)),
            };
            if better {
                best = Some(r);
            }
        }
    }
    best
}

pub fn status_rank(status: &str) -> i64 {
    match status {
        "full" => 3,
        "partial" => 2,
        "cpu" => 1,
        _ => 0,
    }
}

fn grade_rank(g: &str) -> i64 {
    match g {
        "ok" => 0,
        "tight" => 1,
        _ => 2,
    }
}

pub struct BrowseEntry {
    pub model: Model,
    pub quant: String,
    pub context: i64,
    /// (quant, fit, grade), largest download first.
    pub fits: Vec<(String, Fit, &'static str)>,
    pub grade: &'static str,
    pub recommended: bool,
    /// The manual row's entry for this model, with its 1-based "rank".
    pub manual: Option<Value>,
}

pub struct Browse {
    pub entries: Vec<BrowseEntry>,
    pub manual: Option<Value>,
    pub pick: Option<Fit>,
}

/// Every catalog model fitted to this machine, for a manual override.
pub fn browse(models: &[Model], vram_mib: i64, ram_mib: i64, unified: bool, tiers: Option<&Value>) -> Result<Browse, String> {
    let owned;
    let data = match tiers {
        Some(t) => t,
        None => {
            owned = load_tiers(None)?;
            &owned
        }
    };
    let pick = pick_tier(models, vram_mib, ram_mib, unified, Some(data))?.map(|p| p.0);
    let manual = manual_row(data, vram_mib, ram_mib, unified);
    let mut manual_by_id: Vec<(String, Value)> = Vec::new();
    if let Some(m) = &manual {
        for (i, row) in m.get("models").and_then(|v| v.as_array()).cloned().unwrap_or_default().into_iter().enumerate() {
            let mut row = row;
            if let Some(obj) = row.as_object_mut() {
                obj.insert("rank".into(), json!(i + 1));
            }
            let id = row.get("model").and_then(|v| v.as_str()).unwrap_or("").to_string();
            manual_by_id.push((id, row));
        }
    }
    let mut entries = Vec::new();
    for model in models {
        let over = manual_by_id.iter().find(|(id, _)| *id == model.id).map(|(_, r)| r.clone());
        let is_pick = pick.as_ref().map(|p| p.model.id == model.id).unwrap_or(false);
        let (mut quant, context) = if is_pick {
            let p = pick.as_ref().unwrap();
            (Some(p.quant.clone()), p.context)
        } else if let Some(o) =
            over.as_ref().filter(|o| o.get("quant").and_then(|q| q.as_str()).map(|q| model.has_quant(q)).unwrap_or(false))
        {
            let ctx = o.get("context").and_then(num).map(|v| v as i64).filter(|v| *v > 0).unwrap_or(DEFAULT_BROWSE_CONTEXT);
            (o.get("quant").and_then(|q| q.as_str()).map(String::from), ctx)
        } else {
            (None, DEFAULT_BROWSE_CONTEXT.min(model.practical_ctx))
        };
        let mut fits = Vec::new();
        for q in model.quants_by_size_desc() {
            let f = fit_model(model, &q, vram_mib, ram_mib, context, unified, None);
            let g = fit_grade(&f, vram_mib, ram_mib, unified);
            fits.push((q, f, g));
        }
        // The model's default quant when it is as good a fit as any other.
        if quant.is_none() {
            let best = fits.iter().map(|f| (grade_rank(f.2), -status_rank(&f.1.status))).min();
            quant = fits
                .iter()
                .find(|f| f.0 == model.default_quant && Some((grade_rank(f.2), -status_rank(&f.1.status))) == best)
                .map(|f| f.0.clone());
        }
        if quant.is_none() {
            let mut ordered: Vec<&(String, Fit, &str)> = fits.iter().collect();
            ordered.sort_by(|a, b| {
                let ka = (grade_rank(a.2), -status_rank(&a.1.status));
                let kb = (grade_rank(b.2), -status_rank(&b.1.status));
                ka.cmp(&kb).then_with(|| {
                    let sa = -model.quant(&a.0).unwrap_or(0.0);
                    let sb = -model.quant(&b.0).unwrap_or(0.0);
                    sa.partial_cmp(&sb).unwrap_or(Ordering::Equal)
                })
            });
            quant = ordered.first().map(|f| f.0.clone());
        }
        let quant = quant.unwrap_or_default();
        let grade = fits.iter().find(|f| f.0 == quant).map(|f| f.2).unwrap_or("no");
        entries.push(BrowseEntry { model: model.clone(), quant, context, fits, grade, recommended: is_pick, manual: over });
    }
    entries.sort_by(|a, b| {
        let key = |e: &BrowseEntry| {
            (
                if e.recommended { 0 } else { 1 },
                e.manual.as_ref().and_then(|m| m.get("rank")).and_then(|r| r.as_i64()).unwrap_or(99),
                grade_rank(e.grade),
                -e.model.tier("chat"),
            )
        };
        key(a).cmp(&key(b)).then_with(|| b.model.params_total_b.partial_cmp(&a.model.params_total_b).unwrap_or(Ordering::Equal))
    });
    Ok(Browse { entries, manual, pick })
}

/// Placement class for ranking: full GPU and a MoE offload both decode at GPU
/// speed (only the active experts are read from RAM), a dense split does not.
/// On the CPU every token reads the active weights from RAM: a big dense
/// model is too slow to recommend there even when it fits.
pub const CPU_DENSE_ACTIVE_MAX_B: f64 = 8.0;

pub fn placement_class(f: &Fit) -> i64 {
    match f.status.as_str() {
        "full" => 4,
        "partial" if f.model.moe => 4,
        "partial" => 3,
        "cpu" if f.model.params_active_b <= CPU_DENSE_ACTIVE_MAX_B => 2,
        "cpu" => 1,
        _ => 0,
    }
}

pub fn best_quant(model: &Model, vram_mib: i64, ram_mib: i64, context: i64, unified: bool) -> Option<Fit> {
    let fits: Vec<Fit> =
        model.quants_by_size_desc().iter().map(|q| fit_model(model, q, vram_mib, ram_mib, context, unified, None)).collect();
    // The best placement class first; within it a fit that is not tight, then
    // the largest quant that does not cost context (more bits are not worth a
    // shorter window). A MoE offload counts as fast as full residency, so a
    // bigger quant with experts in RAM beats a tiny one squeezed onto the card.
    for class in [4, 3, 2, 1] {
        let same: Vec<&Fit> = fits.iter().filter(|f| placement_class(f) == class).collect();
        if same.is_empty() {
            continue;
        }
        let ok: Vec<&Fit> = same.iter().copied().filter(|f| fit_grade(f, vram_mib, ram_mib, unified) == "ok").collect();
        let pool = if ok.is_empty() { same } else { ok };
        let Some(ctx) = pool.iter().map(|f| f.context).max() else { continue };
        if let Some(f) = pool.into_iter().find(|f| f.context == ctx) {
            return Some(f.clone());
        }
    }
    fits.into_iter().next()
}

pub const PREFERRED_QUANTS: [&str; 12] = [
    "Q4_K_M",
    "UD-Q4_K_XL",
    "UD-Q5_K_XL",
    "Q5_K_M",
    "IQ4_XS",
    "UD-IQ4_XS",
    "Q8_0",
    "IQ3_S",
    "UD-IQ3_XXS",
    "UD-Q3_K_XL",
    "UD-Q2_K_XL",
    "UD-IQ1_M",
];

/// One quant: a sane default first, then the largest that fits.
pub fn pick_quant(model: &Model, vram_mib: i64, ram_mib: i64, context: i64, unified: bool, status: &str) -> Option<Fit> {
    for q in std::iter::once(model.default_quant.as_str()).chain(PREFERRED_QUANTS) {
        if model.has_quant(q) {
            let f = fit_model(model, q, vram_mib, ram_mib, context, unified, None);
            if f.status == status {
                return Some(f);
            }
        }
    }
    for q in model.quants_by_size_desc() {
        let f = fit_model(model, &q, vram_mib, ram_mib, context, unified, None);
        if f.status == status {
            return Some(f);
        }
    }
    None
}

/// One model for a beginner when the ladder has nothing.
pub fn pick_model(models: &[Model], vram_mib: i64, ram_mib: i64, context: i64, unified: bool) -> Option<Fit> {
    let gpu = unified || vram_mib > 0;
    let mut candidates = Vec::new();
    for m in models.iter().filter(|m| m.tier("chat") >= 2) {
        if let Some(f) = pick_quant(m, vram_mib, ram_mib, context, unified, if gpu { "full" } else { "cpu" }) {
            candidates.push(f);
        }
    }
    if candidates.is_empty() && gpu {
        for m in models.iter().filter(|m| m.tier("chat") >= 2) {
            if let Some(f) = pick_quant(m, vram_mib, ram_mib, context, unified, "partial") {
                candidates.push(f);
            }
        }
    }
    candidates.sort_by(|a, b| {
        let ta = a.model.tier("chat");
        let tb = b.model.tier("chat");
        let pa = if gpu { a.model.params_total_b } else { -a.model.params_total_b };
        let pb = if gpu { b.model.params_total_b } else { -b.model.params_total_b };
        (tb, 0).cmp(&(ta, 0)).then_with(|| pb.partial_cmp(&pa).unwrap_or(Ordering::Equal))
    });
    candidates.into_iter().next()
}

fn use_tier(model: &Model, use_: &str) -> i64 {
    if use_ == "vision" {
        return model.tier("vision").max(model.tier("ocr"));
    }
    model.tier(use_)
}

#[allow(clippy::too_many_arguments)]
pub fn recommend(
    models: &[Model],
    vram_mib: i64,
    ram_mib: i64,
    context: i64,
    use_: &str,
    unified: bool,
    limit: usize,
    require_tier: bool,
) -> Vec<Fit> {
    let mut rows = Vec::new();
    for m in models {
        if require_tier && use_tier(m, use_) <= 0 {
            continue;
        }
        match best_quant(m, vram_mib, ram_mib, context, unified) {
            Some(f) if f.status != "no" => rows.push(f),
            _ => {}
        }
    }
    // Quality tier, then a placement that decodes at GPU speed, then the
    // bigger file (parameters x bits: a 2-bit 27B is not better than a 4-bit
    // 19B), then context.
    rows.sort_by(|a, b| {
        let ka = (use_tier(&a.model, use_), placement_class(a), std::cmp::Reverse(grade_rank(fit_grade(a, vram_mib, ram_mib, unified))));
        let kb = (use_tier(&b.model, use_), placement_class(b), std::cmp::Reverse(grade_rank(fit_grade(b, vram_mib, ram_mib, unified))));
        kb.cmp(&ka)
            .then_with(|| b.weights_mib.partial_cmp(&a.weights_mib).unwrap_or(Ordering::Equal))
            .then_with(|| b.context.cmp(&a.context))
    });
    rows.truncate(limit);
    rows
}

pub const CLASSES: [(&str, i64, i64, bool); 9] = [
    ("8 GB / 16 GB RAM", 8192, 16384, false),
    ("12 GB / 32 GB RAM", 12288, 32768, false),
    ("16 GB / 32 GB RAM", 16384, 32768, false),
    ("24 GB / 64 GB RAM", 24576, 65536, false),
    ("48 GB / 128 GB RAM", 49152, 131072, false),
    ("Apple 16 GB unified", 16384, 16384, true),
    ("Apple 32 GB unified", 32768, 32768, true),
    ("Apple 64 GB unified", 65536, 65536, true),
    ("CPU only / 32 GB", 0, 32768, false),
];

pub const MATRIX_USES: [(&str, &str); 4] = [("chat", "Chat"), ("long", "Long context"), ("code", "Code"), ("vision", "Vision/OCR")];

pub struct MatrixRow {
    pub class: &'static str,
    pub vram_mib: i64,
    pub ram_mib: i64,
    pub unified: bool,
    pub picks: Vec<(&'static str, Option<Fit>)>,
}

pub fn matrix(models: &[Model], context: i64) -> Vec<MatrixRow> {
    CLASSES
        .iter()
        .map(|(label, vram, ram, unified)| MatrixRow {
            class: label,
            vram_mib: *vram,
            ram_mib: *ram,
            unified: *unified,
            picks: MATRIX_USES
                .iter()
                .map(|(use_, _)| (*use_, recommend(models, *vram, *ram, context, use_, *unified, 1, true).into_iter().next()))
                .collect(),
        })
        .collect()
}

pub fn matrix_markdown(models: &[Model], context: i64) -> String {
    let titles: Vec<&str> = MATRIX_USES.iter().map(|(_, t)| *t).collect();
    let mut lines = vec![format!("| hardware | {} |", titles.join(" | ")), format!("|---|{}", "---|".repeat(MATRIX_USES.len()))];
    for row in matrix(models, context) {
        let cells: Vec<String> = row
            .picks
            .iter()
            .map(|(_, f)| match f {
                None => "—".to_string(),
                Some(f) => {
                    let tag = match f.status.as_str() {
                        "partial" => " ⤓",
                        "cpu" => " CPU",
                        _ => "",
                    };
                    format!("{} {} {}K{}", f.model.name, f.quant, f.context / 1024, tag)
                }
            })
            .collect();
        lines.push(format!("| {} | {} |", row.class, cells.join(" | ")));
    }
    lines.push(String::new());
    lines.push(
        "⤓ = part of the model in host RAM (MoE experts: still fast; dense layers: slower); CPU = RAM-only (slow). Context shown is the requested target, not a measured ceiling.".into(),
    );
    lines.join("\n")
}

/// The `--json` view of a fit (`pick`, `models`).
pub fn fit_json(f: &Fit) -> Value {
    let r2 = |v: f64| (v / 1024.0 * 100.0).round() / 100.0;
    json!({
        "id": f.model.id,
        "name": f.model.name,
        "repo": f.model.repo,
        "quant": f.quant,
        "download_gb": f.model.quant(&f.quant),
        "status": f.status,
        "context": f.context,
        "max_ctx": f.max_ctx,
        "weights_gib": r2(f.weights_mib),
        "kv_gib": r2(f.kv_mib),
        "total_gib": r2(f.total_mib),
        "host_gib": r2(f.host_mib),
        "tier": f.model.tier("chat"),
        "license": f.model.license,
        "modalities": f.model.modalities,
        "evidence": f.model.evidence,
        "reason": f.reason,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn models() -> Vec<Model> {
        load(None).unwrap()
    }

    /// Every (model, quant, context) a tier table names.
    fn tier_refs(tiers: &Value) -> Vec<(String, String, i64, String)> {
        let mut out = Vec::new();
        let mut add = |row: &Value, at: String| {
            out.push((
                row["model"].as_str().unwrap_or("").to_string(),
                row["quant"].as_str().unwrap_or("").to_string(),
                row["context"].as_i64().unwrap_or(0),
                at,
            ))
        };
        for kind in ["ram", "phone", "vram", "combined"] {
            for (i, rung) in tiers[kind].as_array().unwrap().iter().enumerate() {
                add(rung, format!("{kind}[{i}]"));
            }
        }
        for (i, row) in tiers["manual"].as_array().unwrap().iter().enumerate() {
            for (k, m) in row["models"].as_array().unwrap().iter().enumerate() {
                add(m, format!("manual[{i}].models[{k}]"));
            }
        }
        out
    }

    /// The data contract for catalog PRs; CI runs it with `cargo test`.
    #[test]
    fn catalog_is_valid() {
        let raw: Value = serde_json::from_str(EMBEDDED_MODELS).unwrap();
        let ms = models();
        assert!(ms.len() > 5);
        let mut ids = std::collections::HashSet::new();
        for (m, r) in ms.iter().zip(raw["models"].as_array().unwrap()) {
            let id = &m.id;
            assert!(ids.insert(id.clone()), "{id}: duplicate id");
            assert!(m.repo.split('/').count() == 2 && !m.repo.contains(' '), "{id}: repo must be org/name");
            assert!(!m.quants.is_empty(), "{id}: no quants");
            for (q, gb) in &m.quants {
                assert!(
                    !q.is_empty() && !q.contains(char::is_whitespace) && !q.to_lowercase().ends_with(".gguf"),
                    "{id}: bad quant name {q:?}"
                );
                assert!(r["quants"][q].is_number(), "{id}/{q}: size must be a number");
                assert!(*gb > 0.05 && *gb < 500.0, "{id}/{q}: size {gb} GB is not plausible");
                // The name must select exactly one file named the way GGUF repos name them.
                let tree = vec![
                    json!({"type": "file", "path": format!("Model-{q}.gguf"), "size": 1}),
                    json!({"type": "file", "path": "mmproj-F16.gguf", "size": 1}),
                ];
                let f = crate::install::pick_files(&tree, Some(q), None, false).unwrap_or_else(|e| panic!("{id}/{q}: {e}"));
                assert_eq!(f.len(), 1, "{id}/{q}");
            }
            assert!(m.has_quant(&m.default_quant), "{id}: default {:?} is not one of its quants", m.default_quant);
            assert!(m.kv_mib_per_1k > 0.0, "{id}: KV slope missing");
            assert!(!m.kv_source.trim().is_empty(), "{id}: kv_source must say where the KV slope comes from");
            assert!(r["sources"].as_str().map(|s| !s.trim().is_empty()).unwrap_or(false), "{id}: sources must cite the sizes");
            assert!(!m.evidence.trim().is_empty(), "{id}: evidence missing");
            assert!(m.native_ctx >= 1024 && m.practical_ctx <= m.native_ctx, "{id}: practical_ctx must not exceed native_ctx");
            assert!(m.modalities.iter().any(|x| x == "text"), "{id}: modalities must include text");
            assert!(m.params_active_b <= m.params_total_b, "{id}: active > total params");
        }
        let tiers = load_tiers(None).unwrap();
        let mut tier_quants: std::collections::HashMap<String, Vec<String>> = Default::default();
        for (id, q, ctx, at) in tier_refs(&tiers) {
            let m = ms.iter().find(|m| m.id == id).unwrap_or_else(|| panic!("{at}: unknown model {id:?}"));
            assert!(m.has_quant(&q), "{at}: {id} has no quant {q:?}");
            assert!(ctx >= 1024 && ctx <= m.practical_ctx, "{at}: context {ctx} outside 1K..{} for {id}", m.practical_ctx);
            tier_quants.entry(id).or_default().push(q);
        }
        // One default per model, and the tiers agree with it.
        for m in &ms {
            if let Some(qs) = tier_quants.get(&m.id) {
                assert!(qs.contains(&m.default_quant), "{}: default {} is not a quant the tiers use ({qs:?})", m.id, m.default_quant);
            }
        }
        assert!(tiers["manual"].as_array().unwrap().iter().all(|r| r.get("note_pt").is_none()));
    }

    /// Every quant against the live Hugging Face tree: it resolves to exactly
    /// the files a download would take, and the size matches.
    /// `cargo test -- --ignored catalog_matches_upstream` (needs network).
    #[test]
    #[ignore]
    fn catalog_matches_upstream() {
        let mut bad = Vec::new();
        for m in models() {
            let tree = match crate::install::fetch_tree(&m.repo) {
                Ok(t) => t,
                Err(e) => {
                    bad.push(format!("{}: {e}", m.repo));
                    continue;
                }
            };
            for (q, gb) in &m.quants {
                match crate::install::pick_files(&tree, Some(q), None, false) {
                    Ok(files) => {
                        let real = files.iter().map(|f| f.size).sum::<u64>() as f64 / 1e9;
                        if (real - gb).abs() > 0.011 {
                            bad.push(format!("{}/{q}: catalog {gb} GB, upstream {real:.3} GB", m.id));
                        }
                    }
                    Err(e) => bad.push(format!("{}/{q}: {e}", m.id)),
                }
            }
        }
        assert!(bad.is_empty(), "{}", bad.join("\n"));
    }

    #[test]
    fn browse_offers_the_default_quant() {
        let ms = models();
        // A big machine: every quant of the 12B fits, the default is still offered first.
        let b = browse(&ms, 49152, 131072, false, Some(&json!({"ram": [], "vram": [], "combined": [], "manual": []}))).unwrap();
        let e = b.entries.iter().find(|e| e.model.id == "gemma4-12b").unwrap();
        assert_eq!(e.quant, e.model.default_quant);
    }

    #[test]
    fn pick_tier_for_common_budgets() {
        let ms = models();
        for (vram, ram, unified) in [(16384, 32768, false), (8192, 16384, false), (0, 32768, false), (0, 16384, true)] {
            let p = pick_tier(&ms, vram, ram, unified, None).unwrap();
            let (f, _kind, _rung) = p.expect("something fits");
            assert_ne!(f.status, "no", "{vram}/{ram}");
        }
        assert!(pick_tier(&ms, 0, 2048, false, None).unwrap().is_none());
    }

    #[test]
    fn phones_get_a_model_that_leaves_them_usable() {
        let ms = models();
        let mut tiers = load_tiers(None).unwrap();
        use_phone_ladder(&mut tiers);
        // MemTotal as phones sold with 6, 8, 12 and 16 GB report it.
        for (ram, id) in [(5500, "lfm3-17b"), (7350, "gemma4-e2b"), (11200, "gemma4-e2b"), (15100, "gemma4-e2b")] {
            let (f, ..) = pick_tier(&ms, 0, ram, false, Some(&tiers)).unwrap().expect("a rung");
            assert_eq!((f.model.id.as_str(), f.status.as_str()), (id, "cpu"), "{ram} MiB");
        }
        assert!(pick_tier(&ms, 0, 3700, false, Some(&tiers)).unwrap().is_none(), "4 GB is too little");
    }

    #[test]
    fn cpu_fit_leaves_room_for_the_os() {
        let ms = models();
        let m = &ms[0];
        let q = m.quants[0].0.clone();
        let weights_gb = m.quant(&q).unwrap();
        let ram = (weights_gb * GB_TO_MIB) as i64 + 1024;
        let f = fit_model(m, &q, 0, ram, 4096, false, Some(3072.0));
        assert_eq!(f.status, "no");
        let f = fit_model(m, &q, 0, ram + 8192, 4096, false, Some(3072.0));
        assert_eq!(f.status, "cpu");
    }

    #[test]
    fn grades() {
        let m = Model {
            id: "x".into(),
            name: "X".into(),
            practical_ctx: 32768,
            native_ctx: 32768,
            quants: vec![("Q4".into(), 4.0)],
            kv_mib_per_1k: 100.0,
            ..Default::default()
        };
        let f = fit_model(&m, "Q4", 16384, 32768, 8192, false, None);
        assert_eq!(f.status, "full");
        assert_eq!(fit_grade(&f, 16384, 32768, false), "ok");
        let f = fit_model(&m, "Q4", 6000, 32768, 8192, false, None);
        assert_eq!(fit_grade(&f, 6000, 32768, false), "tight");
        let f = fit_model(&m, "Q4", 2048, 32768, 8192, false, None);
        assert_eq!(fit_grade(&f, 2048, 32768, false), "no");
    }

    #[test]
    fn browse_puts_recommended_first() {
        let ms = models();
        let b = browse(&ms, 16384, 32768, false, None).unwrap();
        assert_eq!(b.entries.len(), ms.len());
        assert!(b.entries[0].recommended);
        for e in &b.entries {
            assert!(e.model.has_quant(&e.quant));
        }
    }

    /// More memory never buys a smaller quant of the same model.
    #[test]
    fn ladder_never_downgrades_a_quant_with_more_memory() {
        let ms = models();
        let tiers = load_tiers(None).unwrap();
        let size = |row: &Value| {
            let m = ms.iter().find(|m| m.id == row["model"].as_str().unwrap()).unwrap();
            m.quant(row["quant"].as_str().unwrap()).unwrap()
        };
        for (kind, keys) in [("ram", vec!["ram_gb"]), ("vram", vec!["vram_gb"]), ("combined", vec!["vram_gb", "ram_gb"])] {
            let rows = tiers[kind].as_array().unwrap();
            for a in rows {
                for b in rows {
                    let ge = keys.iter().all(|k| getf(b, k, 0.0) >= getf(a, k, 0.0));
                    if ge && a["model"] == b["model"] && a != b {
                        assert!(size(b) >= size(a), "{kind}: {b} has a smaller quant than {a}");
                    }
                }
            }
        }
    }

    fn moe(id: &str, gb: f64, kv: f64) -> Model {
        Model {
            id: id.into(),
            name: id.into(),
            moe: true,
            params_total_b: 30.0,
            params_active_b: 3.0,
            practical_ctx: 131072,
            native_ctx: 131072,
            quants: vec![("Q4".into(), gb)],
            kv_mib_per_1k: kv,
            ..Default::default()
        }
    }

    #[test]
    fn moe_offload_counts_kv_on_the_card_and_cuts_context_to_fit() {
        // 13 GB MoE, 29 MiB/1K KV: 128K of KV (3.7 GiB) cannot sit on a 6 GB card next to the floor.
        let m = moe("m", 13.0, 29.0);
        let f = fit_model(&m, "Q4", 6144, 32768, 131072, false, None);
        assert_eq!(f.status, "partial");
        assert!(f.context < 131072 && f.context >= MIN_OFFLOAD_CTX, "{}", f.context);
        assert!(f.headroom_mib >= -1.0, "VRAM over budget: {}", f.headroom_mib);
        assert!(f.reason.contains("context cut"));
        // Plenty of card: the full context stays.
        let f = fit_model(&m, "Q4", 12288, 32768, 131072, false, None);
        assert_eq!((f.status.as_str(), f.context), ("partial", 131072));
        // Not enough RAM for the experts: no.
        assert_eq!(fit_model(&m, "Q4", 6144, 8192, 32768, false, None).status, "no");
    }

    #[test]
    fn dense_offload_is_offered_when_most_of_it_stays_on_the_gpu() {
        let mut m = moe("d", 10.0, 40.0);
        m.moe = false;
        // 9.3 GiB + 1.3 GiB KV on a 8 GB card: ~70% on the GPU, slow but viable.
        let f = fit_model(&m, "Q4", 8192, 32768, 32768, false, None);
        assert_eq!(f.status, "partial");
        assert!(f.reason.contains("layers on the host"));
        assert_eq!(fit_grade(&f, 8192, 32768, false), "tight");
        assert_eq!(placement_class(&f), 3);
        // A 4 GB card would hold under half of it: not offered.
        assert_eq!(fit_model(&m, "Q4", 4096, 32768, 32768, false, None).status, "no");
    }

    #[test]
    fn unified_memory_never_offloads_to_itself() {
        let m = moe("m", 13.0, 29.0);
        assert_eq!(fit_model(&m, "Q4", 12288, 12288, 32768, true, None).status, "no");
        assert_eq!(fit_model(&m, "Q4", 32768, 32768, 32768, true, None).status, "full");
    }

    #[test]
    fn a_card_below_the_gpu_rungs_still_reaches_the_ram_ladder() {
        let ms = models();
        let tiers = load_tiers(None).unwrap();
        let (f, kind, _) = pick_tier(&ms, 4096, 32768, false, Some(&tiers)).unwrap().unwrap();
        assert_eq!(kind, "ram");
        assert_ne!(f.status, "no");
    }

    #[test]
    fn matrix_prefers_a_bigger_moe_offload_over_a_smaller_full_fit() {
        let ms = models();
        let best = recommend(&ms, 24576, 65536, 32768, "chat", false, 1, true).into_iter().next().unwrap();
        assert!(best.model.params_total_b >= 30.0, "{} {}", best.model.id, best.quant);
    }

    #[test]
    fn matrix_renders() {
        let md = matrix_markdown(&models(), 32768);
        assert!(md.starts_with("| hardware |"));
        assert_eq!(md.lines().filter(|l| l.starts_with("| ")).count(), CLASSES.len() + 1);
    }
}
