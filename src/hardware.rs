//! Hardware detection with no driver bindings.
//!
//! NVIDIA through nvidia-smi, AMD through rocm-smi, Apple through sysctl, and
//! everything falls back to a CPU profile. Unknown fields stay empty rather
//! than becoming guesses.

use std::time::Duration;

use serde_json::{json, Value};

use crate::paths;
use crate::procs::run_capture;

#[derive(Debug, Clone, Default)]
pub struct Hardware {
    pub gpu_name: String,
    pub vram_total_mib: i64,
    pub vram_free_mib: i64,
    pub cpu_physical: i64,
    pub cpu_logical: i64,
    pub ram_total_mib: i64,
    pub ram_available_mib: i64,
    pub backend: String,
    pub gpu_vendor: String,
    pub gpu_count: i64,
    pub compute_cap: String,
    pub driver: String,
    pub unified_memory: bool,
    pub cpu_flags: Vec<String>,
    pub os_name: String,
    pub disk_free_gib: f64,
    pub backends: Vec<String>,
}

impl Hardware {
    pub fn cpu() -> Self {
        Hardware { backend: "cpu".into(), gpu_vendor: "none".into(), ..Default::default() }
    }

    pub fn has_gpu(&self) -> bool {
        self.vram_total_mib > 0 || matches!(self.gpu_vendor.as_str(), "nvidia" | "amd" | "apple" | "intel")
    }

    /// Memory a model can use, with the desktop's share removed.
    pub fn capacity_mib(&self) -> i64 {
        if self.unified_memory {
            return (self.ram_total_mib - 4096).max(0);
        }
        if self.has_gpu() && self.vram_total_mib > 0 {
            return (self.vram_total_mib - 512).max(0);
        }
        (self.ram_available_mib - 2048).max(0)
    }

    pub fn has_avx512(&self) -> bool {
        self.cpu_flags.iter().any(|f| f.starts_with("avx512f") || f == "avx512")
    }

    pub fn has_amx(&self) -> bool {
        self.cpu_flags.iter().any(|f| f.starts_with("amx_"))
    }

    fn cores(&self) -> i64 {
        if self.cpu_physical > 0 {
            self.cpu_physical
        } else {
            self.cpu_logical
        }
    }

    pub fn summary(&self) -> String {
        if self.has_gpu() {
            let mut label = if self.gpu_name.is_empty() { self.gpu_vendor.clone() } else { self.gpu_name.clone() };
            if self.gpu_count > 1 {
                label += &format!(" ×{}", self.gpu_count);
            }
            return format!(
                "{} · {} MiB VRAM ({} free) · {} cores · {:.1} GiB RAM",
                label,
                self.vram_total_mib,
                self.vram_free_mib,
                self.cores(),
                self.ram_total_mib as f64 / 1024.0
            );
        }
        format!("CPU-only · {} cores · {:.1} GiB RAM", self.cores(), self.ram_total_mib as f64 / 1024.0)
    }

    /// The `doctor --json` / `/api/state` view.
    pub fn to_json(&self) -> Value {
        let flags: Vec<&String> =
            self.cpu_flags.iter().filter(|f| matches!(f.as_str(), "avx2" | "avx512f" | "amx_bf16" | "amx_int8")).collect();
        json!({
            "os": self.os_name,
            "cpu_physical": self.cpu_physical,
            "cpu_logical": self.cpu_logical,
            "cpu_flags": flags,
            "avx512": self.has_avx512(),
            "amx": self.has_amx(),
            "ram_total_mib": self.ram_total_mib,
            "ram_available_mib": self.ram_available_mib,
            "gpu_name": self.gpu_name,
            "gpu_vendor": self.gpu_vendor,
            "gpu_count": self.gpu_count,
            "vram_total_mib": self.vram_total_mib,
            "vram_free_mib": self.vram_free_mib,
            "compute_cap": self.compute_cap,
            "driver": self.driver,
            "unified_memory": self.unified_memory,
            "capacity_mib": self.capacity_mib(),
            "backends": self.backends,
            "disk_free_gib": (self.disk_free_gib * 10.0).round() / 10.0,
        })
    }
}

fn run(argv: &[&str]) -> Option<String> {
    paths::which(argv[0])?;
    run_capture(argv, Duration::from_secs(10))
}

fn nvidia() -> Option<Hardware> {
    let out =
        run(&["nvidia-smi", "--query-gpu=name,memory.total,memory.free,compute_cap,driver_version", "--format=csv,noheader,nounits"])?;
    let mut names = Vec::new();
    let (mut total, mut free) = (0i64, 0i64);
    let mut caps = std::collections::BTreeSet::new();
    let mut drivers = std::collections::BTreeSet::new();
    for line in out.trim().lines() {
        let parts: Vec<&str> = line.split(',').map(|p| p.trim()).collect();
        if parts.len() < 5 {
            continue;
        }
        names.push(parts[0].to_string());
        if let (Ok(t), Ok(f)) = (parts[1].parse::<f64>(), parts[2].parse::<f64>()) {
            total += t as i64;
            free += f as i64;
        }
        if !parts[3].is_empty() {
            caps.insert(parts[3].to_string());
        }
        if !parts[4].is_empty() {
            drivers.insert(parts[4].to_string());
        }
    }
    if names.is_empty() {
        return None;
    }
    let name = if names.len() == 1 { names[0].clone() } else { format!("{} ×{}", names[0], names.len()) };
    Some(Hardware {
        gpu_name: name,
        vram_total_mib: total,
        vram_free_mib: free,
        backend: "cuda".into(),
        gpu_vendor: "nvidia".into(),
        gpu_count: names.len() as i64,
        compute_cap: caps.into_iter().collect::<Vec<_>>().join(","),
        driver: drivers.into_iter().collect::<Vec<_>>().join(","),
        ..Default::default()
    })
}

fn amd() -> Option<Hardware> {
    paths::which("rocm-smi")?;
    let (mut total, mut free, mut count) = (0i64, 0i64, 0i64);
    if let Some(out) = run(&["rocm-smi", "--showmeminfo", "vram", "--json"]) {
        if let Ok(Value::Object(cards)) = serde_json::from_str::<Value>(&out) {
            for card in cards.values() {
                let Some(card) = card.as_object() else { continue };
                let num = |k: &str| -> i64 {
                    match card.get(k) {
                        Some(Value::String(s)) => s.parse().unwrap_or(0),
                        Some(v) => v.as_i64().unwrap_or(0),
                        None => 0,
                    }
                };
                let t = num("VRAM Total Memory (B)");
                let u = num("VRAM Total Used Memory (B)");
                total += t / (1024 * 1024);
                free += (t - u).max(0) / (1024 * 1024);
                count += 1;
            }
        }
    }
    let mut name = "AMD GPU".to_string();
    if let Some(prod) = run(&["rocm-smi", "--showproductname", "--json"]) {
        if let Ok(Value::Object(cards)) = serde_json::from_str::<Value>(&prod) {
            if let Some(card) = cards.values().find_map(|c| c.as_object()) {
                if let Some(n) = card.get("Card series").or_else(|| card.get("Card SKU")).and_then(|v| v.as_str()) {
                    name = n.to_string();
                }
            }
        }
    }
    Some(Hardware {
        gpu_name: name,
        vram_total_mib: total,
        vram_free_mib: if free > 0 { free } else { total },
        backend: "rocm".into(),
        gpu_vendor: "amd".into(),
        gpu_count: count.max(1),
        ..Default::default()
    })
}

fn apple() -> Option<Hardware> {
    if !(cfg!(target_os = "macos") && cfg!(target_arch = "aarch64")) {
        return None;
    }
    let chip = run(&["sysctl", "-n", "machdep.cpu.brand_string"])
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "Apple Silicon".into());
    let (total, avail) = ram_mib();
    Some(Hardware {
        gpu_name: chip,
        vram_total_mib: total,
        vram_free_mib: avail,
        backend: "metal".into(),
        gpu_vendor: "apple".into(),
        gpu_count: 1,
        unified_memory: true,
        ..Default::default()
    })
}

fn intel() -> Option<Hardware> {
    if paths::which("xpu-smi").is_none() && paths::which("sycl-ls").is_none() {
        return None;
    }
    Some(Hardware { gpu_name: "Intel GPU".into(), backend: "xpu".into(), gpu_vendor: "intel".into(), gpu_count: 1, ..Default::default() })
}

/// How many cores to compute on when they are not alike: phones pair a few
/// fast cores with small ones, and a model waits for the slowest thread.
/// `power` is each core's capacity or top clock; half the best still helps.
fn fast_cores(power: &[u64]) -> i64 {
    let best = power.iter().copied().max().unwrap_or(0);
    power.iter().filter(|p| **p * 2 >= best).count() as i64
}

/// Each core's relative power, on systems that say (`cpu_capacity` compares
/// different designs; the clock alone does not).
fn core_power() -> Vec<u64> {
    let read = |file: &str| -> Vec<u64> {
        (0..64)
            .map_while(|n| std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{n}/{file}")).ok())
            .filter_map(|s| s.trim().parse().ok())
            .collect()
    };
    let capacity = read("cpu_capacity");
    if capacity.is_empty() {
        read("cpufreq/cpuinfo_max_freq")
    } else {
        capacity
    }
}

fn cpu_counts() -> (i64, i64) {
    let logical = std::thread::available_parallelism().map(|n| n.get() as i64).unwrap_or(1);
    if cfg!(target_os = "android") {
        let fast = fast_cores(&core_power());
        return (if fast > 0 { fast.min(logical) } else { logical }, logical);
    }
    let physical = sysinfo::System::physical_core_count().map(|n| n as i64).unwrap_or(logical);
    (physical.max(1), logical.max(1))
}

/// Threads for a model nobody has measured yet.
pub fn cpu_threads() -> i64 {
    cpu_counts().0
}

/// (total, available) RAM in MiB.
pub fn ram_mib() -> (i64, i64) {
    let mut sys = sysinfo::System::new();
    sys.refresh_memory();
    let mib = |b: u64| (b / (1024 * 1024)) as i64;
    let total = mib(sys.total_memory());
    let avail = mib(sys.available_memory());
    (total, if avail > 0 { avail } else { total })
}

fn cpu_flags() -> Vec<String> {
    let mut flags = std::collections::BTreeSet::new();
    if cfg!(target_os = "linux") {
        if let Ok(text) = std::fs::read_to_string("/proc/cpuinfo") {
            if let Some(line) = text.lines().find(|l| l.to_lowercase().starts_with("flags")) {
                if let Some((_, rest)) = line.split_once(':') {
                    flags.extend(rest.split_whitespace().map(|s| s.to_string()));
                }
            }
        }
    } else if cfg!(target_os = "macos") {
        for key in ["machdep.cpu.features", "machdep.cpu.leaf7_features"] {
            if let Some(out) = run(&["sysctl", "-n", key]) {
                flags.extend(out.split_whitespace().map(|t| t.to_lowercase()));
            }
        }
    } else {
        #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
        {
            if std::is_x86_feature_detected!("avx2") {
                flags.insert("avx2".to_string());
            }
            if std::is_x86_feature_detected!("avx512f") {
                flags.insert("avx512f".to_string());
            }
        }
    }
    flags.into_iter().collect()
}

fn backends() -> Vec<String> {
    let mut found = Vec::new();
    if paths::which("nvidia-smi").is_some() {
        found.push("cuda".to_string());
    }
    if paths::which("rocm-smi").is_some() {
        found.push("rocm".to_string());
    }
    if cfg!(target_os = "macos") {
        found.push("metal".to_string());
    }
    if paths::which("vulkaninfo").is_some() {
        found.push("vulkan".to_string());
    }
    if paths::which("sycl-ls").is_some() {
        found.push("xpu".to_string());
    }
    found
}

fn os_name() -> String {
    let name = sysinfo::System::long_os_version().unwrap_or_else(|| std::env::consts::OS.to_string());
    let kernel = sysinfo::System::kernel_version().unwrap_or_default();
    format!("{} · {} · {}", name, kernel, std::env::consts::ARCH).replace(" ·  · ", " · ")
}

pub fn detect(vram_mib_override: i64, disk_path: Option<&std::path::Path>) -> Hardware {
    let mut hw = nvidia().or_else(amd).or_else(apple).or_else(intel).unwrap_or_else(Hardware::cpu);
    if vram_mib_override > 0 {
        hw.vram_total_mib = vram_mib_override;
        hw.vram_free_mib = vram_mib_override;
        if hw.gpu_name.is_empty() {
            hw.gpu_name = "manual override".into();
        }
        if hw.gpu_vendor == "none" {
            hw.gpu_vendor = "manual".into();
        }
        if hw.backend == "cpu" {
            hw.backend = "manual".into();
        }
    }
    (hw.cpu_physical, hw.cpu_logical) = cpu_counts();
    (hw.ram_total_mib, hw.ram_available_mib) = ram_mib();
    hw.cpu_flags = cpu_flags();
    hw.os_name = os_name();
    let disk = disk_path.map(|p| p.to_path_buf()).unwrap_or_else(paths::home);
    hw.disk_free_gib = paths::free_bytes(&disk) as f64 / 1024f64.powi(3);
    hw.backends = backends();
    hw
}

/// Live free VRAM (or unified memory), used while a server is loaded.
pub fn vram_free_mib() -> i64 {
    if cfg!(target_os = "macos") {
        return ram_mib().1;
    }
    if let Some(hw) = nvidia() {
        return hw.vram_free_mib;
    }
    amd().map(|hw| hw.vram_free_mib).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    #[test]
    fn small_cores_are_left_out() {
        // One prime, four big and three little cores; then a phone with only big ones.
        assert_eq!(super::fast_cores(&[325, 325, 325, 828, 828, 828, 828, 1024]), 5);
        assert_eq!(super::fast_cores(&[790, 790, 790, 790, 790, 790, 1024, 1024]), 8);
        assert_eq!(super::fast_cores(&[]), 0);
    }
}
