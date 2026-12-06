//! Engine recommendation: which runtime to use for a model on this machine.
//!
//! A rule engine, not a benchmark. Every recommendation carries its reasons so
//! a user can disagree with a specific rule instead of the whole verdict.

use crate::gguf::ModelInfo;
use crate::hardware::Hardware;

const OVERHEAD_MIB: f64 = 768.0;

#[derive(Debug, Clone)]
pub struct EngineInfo {
    pub id: &'static str,
    pub name: &'static str,
    pub formats: &'static [&'static str],
    pub platforms: &'static [&'static str],
    pub concurrency: &'static str,
    pub partial: bool,
    pub setup: &'static str,
    pub note: &'static str,
}

macro_rules! eng {
    ($id:expr, $name:expr, $f:expr, $p:expr, $c:expr, $partial:expr, $setup:expr, $note:expr) => {
        EngineInfo { id: $id, name: $name, formats: $f, platforms: $p, concurrency: $c, partial: $partial, setup: $setup, note: $note }
    };
}

pub const ENGINES: &[EngineInfo] = &[
    eng!(
        "llamacpp",
        "llama.cpp",
        &["gguf"],
        &["cuda", "rocm", "metal", "vulkan", "cpu", "xpu"],
        "single",
        true,
        "none",
        "GGUF everywhere; the only engine that offloads layers and experts well"
    ),
    eng!(
        "mlx",
        "MLX (mlx-lm)",
        &["mlx", "safetensors"],
        &["metal"],
        "single",
        false,
        "pip",
        "Apple silicon only; fastest path for MLX-format weights"
    ),
    eng!(
        "vllm",
        "vLLM",
        &["safetensors", "gguf"],
        &["cuda", "rocm", "xpu"],
        "high",
        false,
        "pip",
        "high-concurrency serving; full model in VRAM; GGUF is experimental"
    ),
    eng!("sglang", "SGLang", &["safetensors"], &["cuda", "rocm"], "high", false, "pip", "high-concurrency serving with RadixAttention"),
    eng!(
        "trtllm",
        "TensorRT-LLM",
        &["safetensors"],
        &["cuda"],
        "high",
        false,
        "build",
        "maximum NVIDIA throughput; engine build per model"
    ),
    eng!("exllama", "ExLlamaV2 / TabbyAPI", &["exl2"], &["cuda"], "single", false, "pip", "single-user speed on NVIDIA with EXL2 quants"),
    eng!("ik", "ik_llama.cpp", &["gguf"], &["cpu", "cuda"], "single", true, "build", "CPU/AMX-tuned llama.cpp fork for GGUF"),
    eng!(
        "kt",
        "KTransformers",
        &["gguf", "safetensors"],
        &["cpu", "cuda"],
        "single",
        true,
        "build",
        "CPU+GPU hybrid for very large MoE models"
    ),
    eng!(
        "llamafile",
        "llamafile",
        &["gguf"],
        &["cpu", "cuda", "metal", "vulkan"],
        "single",
        true,
        "none",
        "single-file portable llama.cpp; zero install"
    ),
    eng!(
        "ninfer",
        "NInfer",
        &["ninfer"],
        &["cuda"],
        "single",
        true,
        "build",
        "model-specific engine; measured faster than llama.cpp on Inkling 2"
    ),
];

fn chat_score(id: &str) -> f64 {
    match id {
        "llamacpp" => 60.0,
        "mlx" => 58.0,
        "exllama" => 50.0,
        "vllm" | "sglang" | "kt" => 38.0,
        "trtllm" => 30.0,
        "ik" | "llamafile" => 45.0,
        "ninfer" => 48.0,
        _ => 30.0,
    }
}

fn server_score(id: &str) -> f64 {
    match id {
        "vllm" | "sglang" => 62.0,
        "trtllm" => 55.0,
        "llamacpp" => 48.0,
        "exllama" | "llamafile" => 30.0,
        "mlx" => 32.0,
        "ik" | "ninfer" => 35.0,
        "kt" => 40.0,
        _ => 30.0,
    }
}

#[derive(Debug, Clone)]
pub struct Recommendation {
    pub engine: EngineInfo,
    pub score: f64,
    pub verdict: String,
    pub reasons: Vec<String>,
}

pub fn format_of(path: Option<&str>, explicit: Option<&str>) -> Option<String> {
    if let Some(e) = explicit {
        return Some(e.to_lowercase());
    }
    let lower = path?.to_lowercase();
    for (ext, fmt) in [(".gguf", "gguf"), (".ninfer", "ninfer"), (".safetensors", "safetensors"), (".exl2", "exl2"), (".mlx", "mlx")] {
        if lower.ends_with(ext) {
            return Some(fmt.into());
        }
    }
    None
}

fn need_mib(model: Option<&ModelInfo>, context: i64) -> f64 {
    match model {
        None => 0.0,
        Some(m) => m.weights_mib() + m.kv_tok("q8_0") * context as f64 / (1024.0 * 1024.0) + OVERHEAD_MIB,
    }
}

pub fn recommend(
    hw: &Hardware,
    model: Option<&ModelInfo>,
    fmt: Option<&str>,
    workload: &str,
    concurrency: i64,
    context: i64,
) -> Vec<Recommendation> {
    let high = workload == "server" || concurrency >= 4;
    let capacity = hw.capacity_mib() as f64;
    let need = need_mib(model, context);
    let fits = model.is_some() && need <= capacity;
    let mut available: Vec<&str> = hw.backends.iter().map(|s| s.as_str()).collect();
    available.push(hw.backend.as_str());

    let mut out = Vec::new();
    for e in ENGINES {
        let mut score = if high { server_score(e.id) } else { chat_score(e.id) };
        let mut reasons: Vec<String> = Vec::new();
        let mut compatible = true;

        if !e.platforms.iter().any(|p| available.contains(p)) {
            compatible = false;
            reasons.push(format!("requires {}", e.platforms.join("/")));
        }
        if compatible {
            if let Some(fmt) = fmt {
                if !e.formats.contains(&fmt) {
                    match (e.id, fmt) {
                        ("llamacpp", "safetensors") => {
                            score -= 30.0;
                            reasons.push("safetensors needs conversion to GGUF".into());
                        }
                        ("mlx", "gguf") => {
                            score -= 20.0;
                            reasons.push("GGUF needs conversion to MLX".into());
                        }
                        ("vllm", "gguf") => {
                            score -= 25.0;
                            reasons.push("GGUF support is experimental".into());
                        }
                        ("ninfer", "gguf") => {
                            score -= 10.0;
                            reasons.push("needs conversion to .ninfer".into());
                        }
                        _ => {
                            compatible = false;
                            reasons.push(format!("does not read {fmt} weights"));
                        }
                    }
                } else {
                    score += 10.0;
                    reasons.push(format!("native {}", fmt.to_uppercase()));
                }
            }
        }
        if compatible && model.is_some() {
            if fits {
                score += 10.0;
                reasons.push(format!("fits fully in {:.1} GiB", capacity / 1024.0));
            } else if e.partial {
                score -= 8.0;
                reasons.push(format!("needs {:.1} GiB; offload allowed", need / 1024.0));
            } else {
                compatible = false;
                reasons.push(format!(
                    "needs {:.1} GiB against {:.1} GiB available, and has no practical CPU offload",
                    need / 1024.0,
                    capacity / 1024.0
                ));
            }
        }
        if compatible {
            if high && e.concurrency == "single" {
                score -= 25.0;
                reasons.push("single-user design".into());
            } else if high && e.concurrency == "high" {
                score += 5.0;
                reasons.push("concurrent serving".into());
            } else if !high && e.concurrency == "high" {
                score -= 5.0;
                reasons.push("built for concurrent serving".into());
            }
        }
        if e.setup == "build" && compatible {
            score -= 8.0;
            reasons.push("build/setup required".into());
        }
        if compatible && hw.unified_memory && e.id == "mlx" {
            score += 12.0;
            reasons.push("Apple unified memory".into());
        }
        if compatible && e.id == "ik" {
            if hw.has_amx() || hw.has_avx512() {
                score += 6.0;
                reasons.push("CPU has AVX-512/AMX".into());
            } else {
                score -= 4.0;
            }
        }
        if compatible && e.id == "kt" {
            if model.map(|m| m.is_moe()).unwrap_or(false) && !fits {
                score += 8.0;
                reasons.push("MoE too large for VRAM".into());
            } else {
                score -= 10.0;
            }
        }
        if compatible && e.id == "ninfer" {
            if model.map(|m| m.arch.contains("inkling")).unwrap_or(false) {
                score += 20.0;
                reasons.push("model-specific engine for Inkling".into());
            } else {
                compatible = false;
                reasons.push("only handles specific converted models".into());
            }
        }
        if compatible && e.id == "trtllm" && high && fits {
            score += 8.0;
        }
        if !compatible {
            score = 0.0;
        }
        out.push(Recommendation {
            engine: e.clone(),
            score,
            verdict: if compatible { "candidate" } else { "not compatible" }.into(),
            reasons,
        });
    }
    let (mut ok, bad): (Vec<_>, Vec<_>) = out.into_iter().partition(|r| r.verdict != "not compatible");
    ok.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
    for (i, r) in ok.iter_mut().enumerate() {
        r.verdict = match i {
            0 => "recommended",
            1 | 2 => "alternative",
            _ => "possible",
        }
        .into();
    }
    ok.into_iter().chain(bad).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::planner::tests::{gpu, model};

    #[test]
    fn llamacpp_wins_single_user_gguf() {
        let mut hw = gpu(16384);
        hw.backends = vec!["cuda".into()];
        let m = model(32, 4.0, false);
        let recs = recommend(&hw, Some(&m), Some("gguf"), "chat", 1, 8192);
        assert_eq!(recs[0].engine.id, "llamacpp");
        assert_eq!(recs[0].verdict, "recommended");
        assert!(recs.iter().any(|r| r.engine.id == "mlx" && r.verdict == "not compatible"));
    }

    #[test]
    fn server_workload_prefers_vllm_when_it_fits() {
        let mut hw = gpu(24576);
        hw.backends = vec!["cuda".into()];
        let m = model(32, 4.0, false);
        let recs = recommend(&hw, Some(&m), Some("safetensors"), "server", 8, 8192);
        assert!(["vllm", "sglang"].contains(&recs[0].engine.id));
    }
}
