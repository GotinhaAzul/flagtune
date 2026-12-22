//! Tuning presets: the three products the tool ships with.
//!
//! A preset is a policy bundle, not a magic mode: it fixes what may be traded
//! away (KV precision, context, VRAM headroom) and how throughput is scored.
//! Quality-affecting choices are constraints, never objectives.

#[derive(Debug, Clone, PartialEq)]
pub struct Preset {
    pub name: &'static str,
    pub tagline: &'static str,
    pub kv_types: &'static [&'static str],
    /// None = largest that fits.
    pub context: Option<i64>,
    pub headroom_mib: i64,
    pub weight_tg: f64,
    pub weight_pp: f64,
    pub allow_partial: bool,
}

impl Preset {
    /// Catalog target before probing the actual load. An explicit context
    /// override is handled by the caller.
    pub fn target_context(&self, native: i64, practical: i64) -> i64 {
        let native = if native > 0 { native } else { 32768 };
        self.context.unwrap_or(if practical > 0 { practical } else { native }).min(native)
    }

    /// Weighted, scale-free score inside one measurement stage.
    pub fn score(&self, tg: f64, pp: f64, best_tg: f64, best_pp: f64) -> f64 {
        let tg_part = if best_tg > 0.0 { tg / best_tg } else { 0.0 };
        let pp_part = if best_pp > 0.0 { pp / best_pp } else { 0.0 };
        self.weight_tg * tg_part + self.weight_pp * pp_part
    }
}

pub const NAMES: [&str; 3] = ["balanced", "fastest", "quality"];

pub fn all() -> [Preset; 3] {
    if cfg!(target_os = "android") {
        on_a_phone(everywhere())
    } else {
        everywhere()
    }
}

/// A phone's memory is shared with everything else open on it, and its
/// processor reads a long context slowly: shorter memory at every preset.
fn on_a_phone(mut presets: [Preset; 3]) -> [Preset; 3] {
    for p in &mut presets {
        p.context = Some(match p.name {
            "fastest" => 4096,
            "quality" => 16384,
            _ => 8192,
        });
    }
    presets
}

fn everywhere() -> [Preset; 3] {
    [
        Preset {
            name: "fastest",
            tagline: "everything for decode speed; KV precision and context may drop",
            kv_types: &["q8_0", "q4_0"],
            context: Some(8192),
            headroom_mib: 256,
            weight_tg: 0.8,
            weight_pp: 0.2,
            allow_partial: true,
        },
        Preset {
            name: "balanced",
            tagline: "q8_0 KV, aim for 64K context, step down only if it does not fit",
            kv_types: &["q8_0"],
            context: Some(65536),
            headroom_mib: 512,
            weight_tg: 0.5,
            weight_pp: 0.5,
            // Offload is a real option (the recommender offers it); the context
            // is still stepped down first when no context is asked for.
            allow_partial: true,
        },
        Preset {
            name: "quality",
            tagline: "q8_0 KV, largest context that fits, 1 GiB headroom",
            kv_types: &["q8_0"],
            context: None,
            headroom_mib: 1024,
            weight_tg: 0.3,
            weight_pp: 0.7,
            allow_partial: true,
        },
    ]
}

pub fn get(name: &str) -> Result<Preset, String> {
    all().into_iter().find(|p| p.name == name).ok_or_else(|| format!("unknown preset {name:?} (choose fastest, balanced, quality)"))
}

pub fn exists(name: &str) -> bool {
    get(name).is_ok()
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_phone_keeps_a_shorter_memory() {
        let phone = super::on_a_phone(super::everywhere());
        assert_eq!(phone.each_ref().map(|p| p.target_context(1 << 20, 1 << 17)), [4096, 8192, 16384]);
        assert_eq!(phone.each_ref().map(|p| p.name).len(), super::NAMES.len());
    }
}
