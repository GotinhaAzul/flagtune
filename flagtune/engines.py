"""Engine recommendation: which runtime to use for a model on this machine.

This is a rule engine, not a benchmark. The rules encode hard compatibility
(platform, weight format), the memory arithmetic, and the workload shape
(single user vs concurrent serving). Every recommendation carries its reasons
so a user can disagree with a specific rule instead of the whole verdict.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

from .gguf import ModelInfo
from .hardware import Hardware

OVERHEAD_MIB = 768


@dataclass(frozen=True)
class Engine:
    id: str
    name: str
    formats: Tuple[str, ...]
    platforms: Tuple[str, ...]
    concurrency: str  # "single" or "high"
    partial: bool
    setup: str  # "none", "pip", "build"
    note: str


ENGINES: Tuple[Engine, ...] = (
    Engine(
        "llamacpp", "llama.cpp", ("gguf",),
        ("cuda", "rocm", "metal", "vulkan", "cpu", "xpu"),
        "single", True, "none",
        "GGUF everywhere; the only engine that offloads layers and experts well",
    ),
    Engine(
        "mlx", "MLX (mlx-lm)", ("mlx", "safetensors"),
        ("metal",), "single", False, "pip",
        "Apple silicon only; fastest path for MLX-format weights",
    ),
    Engine(
        "vllm", "vLLM", ("safetensors", "gguf"),
        ("cuda", "rocm", "xpu"), "high", False, "pip",
        "high-concurrency serving; full model in VRAM; GGUF is experimental",
    ),
    Engine(
        "sglang", "SGLang", ("safetensors",),
        ("cuda", "rocm"), "high", False, "pip",
        "high-concurrency serving with RadixAttention",
    ),
    Engine(
        "trtllm", "TensorRT-LLM", ("safetensors",),
        ("cuda",), "high", False, "build",
        "maximum NVIDIA throughput; engine build per model",
    ),
    Engine(
        "exllama", "ExLlamaV2 / TabbyAPI", ("exl2",),
        ("cuda",), "single", False, "pip",
        "single-user speed on NVIDIA with EXL2 quants",
    ),
    Engine(
        "ik", "ik_llama.cpp", ("gguf",),
        ("cpu", "cuda"), "single", True, "build",
        "CPU/AMX-tuned llama.cpp fork for GGUF",
    ),
    Engine(
        "kt", "KTransformers", ("gguf", "safetensors"),
        ("cpu", "cuda"), "single", True, "build",
        "CPU+GPU hybrid for very large MoE models",
    ),
    Engine(
        "llamafile", "llamafile", ("gguf",),
        ("cpu", "cuda", "metal", "vulkan"), "single", True, "none",
        "single-file portable llama.cpp; zero install",
    ),
    Engine(
        "ninfer", "NInfer", ("ninfer",),
        ("cuda",), "single", True, "build",
        "model-specific engine; measured faster than llama.cpp on Inkling 2",
    ),
)

CHAT_SCORE = {
    "llamacpp": 60, "mlx": 58, "exllama": 50, "vllm": 38, "sglang": 38,
    "trtllm": 30, "ik": 45, "kt": 38, "llamafile": 45, "ninfer": 48,
}
SERVER_SCORE = {
    "vllm": 62, "sglang": 62, "trtllm": 55, "llamacpp": 48, "exllama": 30,
    "mlx": 32, "ik": 35, "kt": 40, "llamafile": 30, "ninfer": 35,
}


@dataclass
class Recommendation:
    engine: Engine
    score: float
    verdict: str
    reasons: List[str]


def format_of(path: Optional[str] = None, explicit: Optional[str] = None) -> Optional[str]:
    if explicit:
        return explicit.lower()
    if not path:
        return None
    lower = path.lower()
    if lower.endswith(".gguf"):
        return "gguf"
    if lower.endswith(".ninfer"):
        return "ninfer"
    if lower.endswith(".safetensors"):
        return "safetensors"
    if lower.endswith(".exl2"):
        return "exl2"
    if lower.endswith(".mlx"):
        return "mlx"
    return None


def _model_need_mib(model: Optional[ModelInfo], context: int) -> float:
    if model is None:
        return 0.0
    kv = model.kv_bytes_per_token("q8_0") * context / (1024.0 * 1024.0)
    return model.weights_mib + kv + OVERHEAD_MIB


def recommend(
    hw: Hardware,
    model: Optional[ModelInfo] = None,
    fmt: Optional[str] = None,
    workload: str = "chat",
    concurrency: int = 1,
    context: int = 8192,
) -> List[Recommendation]:
    high = workload == "server" or concurrency >= 4
    base = SERVER_SCORE if high else CHAT_SCORE
    capacity = hw.capacity_mib
    need = _model_need_mib(model, context)
    fits = model is not None and need <= capacity

    out: List[Recommendation] = []
    for engine in ENGINES:
        score = float(base.get(engine.id, 30))
        reasons: List[str] = []
        compatible = True

        # Platform gate.
        platforms = set(engine.platforms)
        available = set(hw.backends) | {hw.backend}
        if not (platforms & available):
            compatible = False
            reasons.append("requires %s" % "/".join(engine.platforms))

        # Weight-format gate.
        if compatible and fmt:
            if fmt not in engine.formats:
                if engine.id == "llamacpp" and fmt == "safetensors":
                    score -= 30
                    reasons.append("safetensors needs conversion to GGUF")
                elif engine.id == "mlx" and fmt == "gguf":
                    score -= 20
                    reasons.append("GGUF needs conversion to MLX")
                elif engine.id == "vllm" and fmt == "gguf":
                    score -= 25
                    reasons.append("GGUF support is experimental")
                elif engine.id == "ninfer" and fmt == "gguf":
                    score -= 10
                    reasons.append("needs conversion to .ninfer")
                else:
                    compatible = False
                    reasons.append("does not read %s weights" % fmt)
            else:
                score += 10
                reasons.append("native %s" % fmt.upper())

        # Memory gate.
        if compatible and model is not None:
            if fits:
                score += 10
                reasons.append("fits fully in %.1f GiB" % (capacity / 1024.0))
            elif engine.partial:
                score -= 8
                reasons.append("needs %.1f GiB; offload allowed" % (need / 1024.0))
            else:
                compatible = False
                reasons.append(
                    "needs %.1f GiB against %.1f GiB available, and has no practical CPU offload"
                    % (need / 1024.0, capacity / 1024.0)
                )

        # Workload shape.
        if compatible:
            if high and engine.concurrency == "single":
                score -= 25
                reasons.append("single-user design")
            elif high and engine.concurrency == "high":
                score += 5
                reasons.append("concurrent serving")
            elif not high and engine.concurrency == "high":
                score -= 5
                reasons.append("built for concurrent serving")

        if engine.setup == "build" and compatible:
            score -= 8
            reasons.append("build/setup required")

        if compatible and hw.unified_memory and engine.id == "mlx":
            score += 12
            reasons.append("Apple unified memory")
        if compatible and engine.id == "ik":
            if hw.has_amx or hw.has_avx512:
                score += 6
                reasons.append("CPU has AVX-512/AMX")
            else:
                score -= 4
        if compatible and engine.id == "kt":
            if model is not None and model.is_moe and not fits:
                score += 8
                reasons.append("MoE too large for VRAM")
            else:
                score -= 10
        if compatible and engine.id == "ninfer":
            if model is not None and "inkling" in model.arch:
                score += 20
                reasons.append("model-specific engine for Inkling")
            else:
                compatible = False
                reasons.append("only handles specific converted models")
        if compatible and engine.id == "trtllm" and high and fits:
            score += 8

        if not compatible:
            score = 0.0
        out.append(
            Recommendation(
                engine, score, "candidate" if compatible else "not compatible", reasons
            )
        )

    compatible_rows = sorted(
        [r for r in out if r.verdict != "not compatible"],
        key=lambda r: r.score,
        reverse=True,
    )
    for index, row in enumerate(compatible_rows):
        if index == 0:
            row.verdict = "recommended"
        elif index < 3:
            row.verdict = "alternative"
        else:
            row.verdict = "possible"
    return compatible_rows + [r for r in out if r.verdict == "not compatible"]
