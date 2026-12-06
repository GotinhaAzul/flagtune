//! Turn model metadata + hardware + preset into a small set of candidates.
//!
//! Most of the flag space is decided by arithmetic before anything loads, so
//! the benchmark only has to settle the few axes that interact with this machine.

use crate::gguf::ModelInfo;
use crate::hardware::Hardware;
use crate::presets::Preset;

/// CUDA context, compute buffers and allocator slack, in MiB.
pub const OVERHEAD_MIB: f64 = 768.0;
pub const MIN_CONTEXT: i64 = 2048;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Candidate {
    pub ngl: i64,
    pub ncmoe: i64,
    pub threads: i64,
    pub batch: i64,
    pub ubatch: i64,
    pub ctk: String,
    pub ctv: String,
    pub fa: String,
}

impl Candidate {
    pub fn label(&self) -> String {
        let mut parts = vec![format!("ngl={}", self.ngl)];
        if self.ncmoe != 0 {
            parts.push(format!("ncmoe={}", self.ncmoe));
        }
        parts.push(format!("ub={}", self.ubatch));
        parts.push(format!("kv={}", self.ctk));
        if self.fa != "auto" {
            parts.push(format!("fa={}", self.fa));
        }
        parts.join(" ")
    }

    /// Same flags with another (ncmoe, ubatch) placement.
    pub fn with_placement(&self, ncmoe: i64, ubatch: i64) -> Candidate {
        Candidate { ncmoe, batch: ubatch, ubatch, ..self.clone() }
    }
}

#[derive(Debug, Clone)]
pub struct Plan {
    pub candidates: Vec<Candidate>,
    pub context: i64,
    pub context_wanted: i64,
    pub fits_full: bool,
    pub kv_mib: f64,
    pub usable_mib: i64,
    pub note: String,
    pub weights_mib: f64,
    pub overridden_mib: f64,
}

#[derive(Debug)]
pub struct PlanError(pub String);

impl std::fmt::Display for PlanError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

pub fn usable_vram_mib(hw: &Hardware, preset: &Preset) -> i64 {
    if !hw.has_gpu() {
        return 0;
    }
    (hw.vram_free_mib - preset.headroom_mib - OVERHEAD_MIB as i64).max(0)
}

/// Largest context to aim for, before any load.
pub fn fit_context(model: &ModelInfo, hw: &Hardware, preset: &Preset, override_ctx: Option<i64>, override_tensor: &[String]) -> i64 {
    let native = MIN_CONTEXT.max(model.context_length);
    if let Some(o) = override_ctx.filter(|o| *o > 0) {
        return MIN_CONTEXT.max(o.min(native));
    }
    let kv_tok = model.kv_tok("q8_0") / (1024.0 * 1024.0);
    let usable = usable_vram_mib(hw, preset) as f64;
    let weights = (model.weights_mib() - model.overridden_mib(override_tensor)).max(0.0);
    if let Some(target) = preset.context {
        let target = MIN_CONTEXT.max(target.min(native));
        if !hw.has_gpu() || kv_tok <= 0.0 {
            return target;
        }
        if model.is_moe() && weights > usable {
            // Experts move to the host; the KV cache still gets the card.
            return target;
        }
        let room = usable - weights;
        if room <= 0.0 {
            return MIN_CONTEXT;
        }
        let fitting = MIN_CONTEXT.max((room / kv_tok) as i64 / 1024 * 1024);
        return target.min(fitting);
    }
    if !hw.has_gpu() {
        return native.min(8192);
    }
    if kv_tok <= 0.0 {
        return native;
    }
    if model.is_moe() && weights > usable {
        // 128K is the practical long-context tier; the load check walks it down.
        return native.min(131072);
    }
    let ctx = ((usable - weights) / kv_tok) as i64;
    let ctx = ctx.min(native).max(MIN_CONTEXT);
    (ctx / 1024) * 1024
}

fn ncmoe_ladder(model: &ModelInfo, deficit_mib: f64, weights_mib: f64) -> Vec<i64> {
    let layers = model.block_count;
    let per_layer = weights_mib / (layers + 1) as f64;
    let estimate = (deficit_mib.max(0.0) / per_layer.max(1e-6)).ceil() as i64 + 1;
    let raw = [estimate, estimate + 4, estimate + 8, (estimate - 6).max(1), (estimate / 2).max(1), (layers as f64 * 0.5) as i64];
    let mut out: Vec<i64> = Vec::new();
    for v in raw {
        let v = v.min(layers).max(1);
        if !out.contains(&v) {
            out.push(v);
        }
    }
    out.truncate(5);
    out
}

fn ubatches(model: &ModelInfo, hw: &Hardware, fits_full: bool, context: i64) -> Vec<i64> {
    if !hw.has_gpu() {
        return vec![256, 512];
    }
    if !fits_full || context >= 65536 {
        return vec![128, 256, 512];
    }
    if hw.vram_free_mib as f64 - model.weights_mib() >= 2048.0 {
        return vec![512, 1024, 2048];
    }
    vec![256, 512, 1024]
}

fn ngl_options(
    model: &ModelInfo,
    hw: &Hardware,
    preset: &Preset,
    fits_full: bool,
    kv_mib: f64,
    weights_mib: f64,
) -> Result<Vec<i64>, PlanError> {
    // -ngl counts logical layers on looped architectures.
    let all_layers = model.layer_slots() + 1;
    if fits_full || !hw.has_gpu() {
        return Ok(vec![if hw.has_gpu() { all_layers } else { 0 }]);
    }
    if model.is_moe() {
        return Ok(vec![all_layers]);
    }
    if !preset.allow_partial {
        return Err(PlanError(format!(
            "model does not fit fully on this GPU at the target context (needs {:.0} MiB, budget {} MiB). \
             Use --preset fastest, a smaller quant, or --context {}.",
            weights_mib + kv_mib,
            usable_vram_mib(hw, preset),
            MIN_CONTEXT
        )));
    }
    let per_layer = weights_mib / all_layers as f64;
    let ngl_max = ((usable_vram_mib(hw, preset) as f64 - kv_mib) / per_layer.max(1e-6)) as i64;
    let ngl_max = ngl_max.min(all_layers).max(1);
    let mut opts = vec![ngl_max];
    if ngl_max > 2 {
        opts.push((ngl_max - 2).max(1));
    }
    Ok(opts)
}

#[derive(Default)]
pub struct BuildOpts<'a> {
    pub kv_types: Option<Vec<String>>,
    pub max_candidates: usize,
    pub ncmoe_override: Option<Vec<i64>>,
    pub ubatch_override: Option<Vec<i64>>,
    pub threads_override: Option<i64>,
    pub override_tensor: &'a [String],
}

pub fn build(model: &ModelInfo, hw: &Hardware, preset: &Preset, context: i64, o: &BuildOpts) -> Result<Plan, PlanError> {
    let kv_list: Vec<String> =
        o.kv_types.clone().filter(|v| !v.is_empty()).unwrap_or_else(|| preset.kv_types.iter().map(|s| s.to_string()).collect());
    let max_candidates = if o.max_candidates == 0 { 12 } else { o.max_candidates };
    let overridden = model.overridden_mib(o.override_tensor);
    let weights_mib = (model.weights_mib() - overridden).max(0.0);
    let kv_mib = model.kv_bytes_per_token(&kv_list[0]).map_err(|e| PlanError(e.0))? * context as f64 / (1024.0 * 1024.0);
    let usable = usable_vram_mib(hw, preset);
    let fits_full = hw.has_gpu() && (weights_mib + kv_mib) <= usable as f64;

    let mut note = String::new();
    if !hw.has_gpu() {
        note = "no GPU detected: tuning CPU only".into();
    } else if !fits_full && !preset.allow_partial && !model.is_moe() {
        note = "model exceeds VRAM; partial dense offload is not offered by this preset".into();
    }

    let ngls = ngl_options(model, hw, preset, fits_full, kv_mib, weights_mib)?;
    let mut ncmoe_opts = if fits_full || !hw.has_gpu() || !model.is_moe() {
        vec![0]
    } else {
        ncmoe_ladder(model, weights_mib + kv_mib - usable as f64, weights_mib)
    };
    let mut ubs = ubatches(model, hw, fits_full, context);
    let cores = if hw.cpu_physical > 0 {
        hw.cpu_physical
    } else if hw.cpu_logical > 0 {
        hw.cpu_logical
    } else {
        4
    };
    let mut threads = cores.min(16);
    if !hw.has_gpu() {
        threads = (cores / 2).max(2);
    }
    if let Some(v) = &o.ncmoe_override {
        let mut s: Vec<i64> = v.iter().map(|x| (*x).min(model.layer_slots()).max(0)).collect();
        s.sort();
        s.dedup();
        ncmoe_opts = s;
    }
    if let Some(v) = &o.ubatch_override {
        let mut s: Vec<i64> = v.iter().map(|x| (*x).clamp(64, 8192)).collect();
        s.sort();
        s.dedup();
        ubs = s;
    }
    if let Some(t) = o.threads_override {
        let cap = if hw.cpu_logical > 0 { hw.cpu_logical } else { t };
        threads = t.min(cap).max(1);
    }

    // Order matters when the cap truncates: closest-to-fit placement first,
    // then ubatch, then KV alternatives.
    let mut ordered: Vec<Candidate> = Vec::new();
    for &ngl in &ngls {
        for &ncmoe in &ncmoe_opts {
            for &ub in &ubs {
                for kv in &kv_list {
                    let fa = if kv == "f16" { "auto" } else { "on" };
                    let c = Candidate { ngl, ncmoe, threads, batch: ub, ubatch: ub, ctk: kv.clone(), ctv: kv.clone(), fa: fa.into() };
                    if !ordered.contains(&c) {
                        ordered.push(c);
                    }
                }
            }
        }
    }
    if ordered.len() > max_candidates {
        ordered.truncate(max_candidates);
        if !note.is_empty() {
            note += "; ";
        }
        note += &format!("candidate set capped at {max_candidates}");
    }
    if ordered.is_empty() {
        return Err(PlanError("no candidate configuration could be built".into()));
    }
    Ok(Plan {
        candidates: ordered,
        context,
        context_wanted: context,
        fits_full,
        kv_mib,
        usable_mib: usable,
        note,
        weights_mib,
        overridden_mib: overridden,
    })
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::presets;

    pub fn model(layers: i64, size_gib: f64, moe: bool) -> ModelInfo {
        ModelInfo {
            path: "/m.gguf".into(),
            size_bytes: (size_gib * 1024f64.powi(3)) as u64,
            arch: "llama".into(),
            block_count: layers,
            context_length: 131072,
            embedding_length: 4096,
            head_count: 32,
            head_count_kv: vec![8; layers as usize],
            key_length: 128,
            value_length: 128,
            expert_count: if moe { 64 } else { 0 },
            expert_used_count: if moe { 8 } else { 0 },
            ..Default::default()
        }
    }

    pub fn gpu(vram: i64) -> Hardware {
        Hardware {
            gpu_name: "Test GPU".into(),
            vram_total_mib: vram,
            vram_free_mib: vram,
            cpu_physical: 8,
            cpu_logical: 16,
            ram_total_mib: 32768,
            ram_available_mib: 30000,
            backend: "cuda".into(),
            gpu_vendor: "nvidia".into(),
            gpu_count: 1,
            ..Default::default()
        }
    }

    #[test]
    fn small_model_fits_fully_with_all_layers() {
        let m = model(32, 4.0, false);
        let hw = gpu(16384);
        let p = presets::get("balanced").unwrap();
        let ctx = fit_context(&m, &hw, &p, None, &[]);
        assert_eq!(ctx, 65536);
        let plan = build(&m, &hw, &p, ctx, &BuildOpts::default()).unwrap();
        assert!(plan.fits_full);
        assert!(plan.candidates.iter().all(|c| c.ngl == 33 && c.ncmoe == 0 && c.ctk == "q8_0"));
        assert_eq!(plan.candidates.len(), 3);
    }

    #[test]
    fn big_dense_model_refused_by_balanced_but_offloaded_by_fastest() {
        let m = model(48, 20.0, false);
        let hw = gpu(8192);
        let bal = presets::get("balanced").unwrap();
        assert!(build(&m, &hw, &bal, 8192, &BuildOpts::default()).is_err());
        let fast = presets::get("fastest").unwrap();
        let plan = build(&m, &hw, &fast, 8192, &BuildOpts::default()).unwrap();
        assert!(!plan.fits_full);
        assert!(plan.candidates.iter().all(|c| c.ngl < 49));
    }

    #[test]
    fn moe_that_does_not_fit_gets_an_ncmoe_ladder() {
        let m = model(40, 18.0, true);
        let hw = gpu(8192);
        let p = presets::get("balanced").unwrap();
        let ctx = fit_context(&m, &hw, &p, None, &[]);
        assert_eq!(ctx, 65536);
        let plan = build(&m, &hw, &p, ctx, &BuildOpts::default()).unwrap();
        assert!(plan.candidates.iter().any(|c| c.ncmoe > 0));
        assert!(plan.candidates.len() <= 12);
    }

    #[test]
    fn cpu_only_uses_half_the_cores() {
        let m = model(32, 4.0, false);
        let hw = Hardware { cpu_physical: 8, cpu_logical: 16, ram_total_mib: 32768, ..Hardware::cpu() };
        let p = presets::get("balanced").unwrap();
        let plan = build(&m, &hw, &p, 8192, &BuildOpts::default()).unwrap();
        assert!(plan.candidates.iter().all(|c| c.ngl == 0 && c.threads == 4));
        assert_eq!(plan.note, "no GPU detected: tuning CPU only");
    }

    #[test]
    fn overrides_apply() {
        let m = model(32, 4.0, false);
        let hw = gpu(16384);
        let p = presets::get("fastest").unwrap();
        let o = BuildOpts { ubatch_override: Some(vec![9000, 32]), threads_override: Some(99), ..Default::default() };
        let plan = build(&m, &hw, &p, 8192, &o).unwrap();
        let ubs: Vec<i64> = plan.candidates.iter().map(|c| c.ubatch).collect();
        assert!(ubs.contains(&64) && ubs.contains(&8192));
        assert!(plan.candidates.iter().all(|c| c.threads == 16));
    }
}
