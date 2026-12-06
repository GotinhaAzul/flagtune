//! Install llama.cpp for the user: the official prebuilt release that fits this
//! OS, CPU architecture and GPU, unpacked into flagtune's data folder.
//!
//! NVIDIA gets the CUDA build plus its runtime archive (without `cudart` the
//! Linux CUDA build silently runs on the CPU), AMD and Intel get Vulkan, macOS
//! gets the Metal build, everything else the CPU build. A pinned release keeps
//! installs reproducible; `FLAGTUNE_LLAMA_TAG` (or `--tag`) picks another one,
//! `latest` the newest.

use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::time::Duration;

use regex::Regex;
use serde_json::{json, Value};

use crate::hardware::Hardware;
use crate::install::{self, InstallError, RemoteFile};
use crate::paths;

/// The llama.cpp release flagtune was tested with.
pub const PINNED_TAG: &str = "b13023";
const REPO: &str = "ggml-org/llama.cpp";

/// What this machine is, as far as picking a build goes.
#[derive(Debug, Clone, PartialEq)]
pub struct Target {
    /// "ubuntu" (any Linux), "win" or "macos": the release's own names.
    pub os: &'static str,
    /// "x64" or "arm64".
    pub arch: &'static str,
    /// "nvidia", "amd", "intel", "apple" or "none".
    pub vendor: String,
    /// The newest CUDA the NVIDIA driver supports, e.g. (13, 2).
    pub driver_cuda: Option<(u32, u32)>,
    /// Lowest compute capability among the NVIDIA GPUs, e.g. 12.0.
    pub compute_cap: f64,
}

/// One build chosen from a release.
#[derive(Debug, Clone, PartialEq)]
pub struct Choice {
    /// "cuda-13.5", "vulkan", "metal" or "cpu".
    pub variant: String,
    /// The main archive, then the CUDA runtime archive when there is one.
    pub assets: Vec<String>,
}

#[derive(Debug, Clone, PartialEq)]
struct Asset {
    cudart: bool,
    os: String,
    backend: String,
    cuda: Option<(u32, u32)>,
    arch: String,
}

fn version(s: &str) -> Option<(u32, u32)> {
    let mut it = s.split('.');
    Some((it.next()?.parse().ok()?, it.next().unwrap_or("0").parse().ok()?))
}

fn parse_asset(name: &str) -> Option<Asset> {
    let main = Regex::new(r"^llama-b\d+-bin-(ubuntu|win|macos)-(?:(.+)-)?(x64|arm64)\.(?:tar\.gz|zip)$").unwrap();
    let rt = Regex::new(r"^cudart-llama-(?:b\d+-)?bin-(ubuntu|win)-cuda-([\d.]+)-(x64|arm64)\.(?:tar\.gz|zip)$").unwrap();
    if let Some(c) = rt.captures(name) {
        return Some(Asset { cudart: true, os: c[1].into(), backend: "cuda".into(), cuda: version(&c[2]), arch: c[3].into() });
    }
    let c = main.captures(name)?;
    let rest = c.get(2).map(|m| m.as_str()).unwrap_or("cpu");
    let (backend, cuda) = match rest.strip_prefix("cuda-") {
        Some(v) => ("cuda".to_string(), version(v)),
        None => (rest.to_string(), None),
    };
    Some(Asset { cudart: false, os: c[1].into(), backend, cuda, arch: c[3].into() })
}

/// Pick the build for `t` from a release's asset names. `backend` forces
/// "cuda", "vulkan", "cpu" or "metal".
pub fn choose(names: &[String], t: &Target, backend: Option<&str>) -> Option<Choice> {
    let assets: Vec<(String, Asset)> = names.iter().filter_map(|n| parse_asset(n).map(|a| (n.clone(), a))).collect();
    let mains = |b: &str| -> Vec<&(String, Asset)> {
        assets.iter().filter(|(_, a)| !a.cudart && a.os == t.os && a.arch == t.arch && a.backend == b).collect()
    };
    if t.os == "macos" {
        if backend.is_some_and(|b| b != "metal") {
            return None;
        }
        return mains("cpu").first().map(|(n, _)| Choice { variant: "metal".into(), assets: vec![n.clone()] });
    }
    let order: Vec<&str> = match backend {
        Some(b) => vec![b],
        None if t.vendor == "nvidia" => vec!["cuda", "vulkan", "cpu"],
        None if matches!(t.vendor.as_str(), "amd" | "intel") => vec!["vulkan", "cpu"],
        None => vec!["cpu"],
    };
    for b in order {
        if b == "cuda" {
            let Some(driver) = t.driver_cuda else { continue };
            // CUDA 13 dropped GPUs older than Turing (compute capability 7.5).
            let max_major = if t.compute_cap > 0.0 && t.compute_cap < 7.5 { driver.0.min(12) } else { driver.0 };
            let mut cands: Vec<&(String, Asset)> =
                mains("cuda").into_iter().filter(|(_, a)| a.cuda.is_some_and(|v| v.0 <= max_major)).collect();
            // Newest version the driver covers exactly first, then the newest of the same major.
            cands.sort_by_key(|(_, a)| {
                let v = a.cuda.unwrap();
                (v <= driver, v)
            });
            for (name, a) in cands.into_iter().rev() {
                let rt = assets.iter().find(|(_, r)| r.cudart && r.os == t.os && r.arch == t.arch && r.cuda == a.cuda);
                if let Some((rt_name, _)) = rt {
                    let (ma, mi) = a.cuda.unwrap();
                    return Some(Choice { variant: format!("cuda-{ma}.{mi}"), assets: vec![name.clone(), rt_name.clone()] });
                }
            }
            continue;
        }
        if let Some((n, _)) = mains(b).first() {
            return Some(Choice { variant: b.into(), assets: vec![n.clone()] });
        }
    }
    None
}

/// The CUDA version in `nvidia-smi`'s banner ("CUDA Version: 12.6", or
/// "CUDA UMD Version: 13.4" on newer drivers).
pub fn parse_driver_cuda(text: &str) -> Option<(u32, u32)> {
    let c = Regex::new(r"(?i)CUDA (?:UMD )?Version\s*:\s*([\d.]+)").unwrap().captures(text)?;
    version(&c[1])
}

/// Without the banner: the minimum driver for each CUDA major (Linux and Windows agree closely).
fn cuda_from_driver(driver: &str) -> Option<(u32, u32)> {
    let major: u32 = driver.split(['.', ',']).next()?.trim().parse().ok()?;
    match major {
        580.. => Some((13, 0)),
        570.. => Some((12, 8)),
        525.. => Some((12, 0)),
        _ => None,
    }
}

fn driver_cuda(driver: &str) -> Option<(u32, u32)> {
    crate::procs::run_capture(&["nvidia-smi"], Duration::from_secs(10))
        .and_then(|out| parse_driver_cuda(&out))
        .or_else(|| cuda_from_driver(driver))
}

pub fn target(hw: &Hardware) -> Result<Target, String> {
    let os = match std::env::consts::OS {
        "linux" => "ubuntu",
        "windows" => "win",
        "macos" => "macos",
        other => return Err(format!("no prebuilt llama.cpp for {other}; build it from source and choose its folder")),
    };
    let arch = match std::env::consts::ARCH {
        "x86_64" => "x64",
        "aarch64" => "arm64",
        other => return Err(format!("no prebuilt llama.cpp for {other}; build it from source and choose its folder")),
    };
    let vendor = hw.gpu_vendor.to_lowercase();
    let nvidia = vendor == "nvidia";
    let compute_cap =
        hw.compute_cap
            .split(',')
            .filter_map(|c| c.trim().parse::<f64>().ok())
            .fold(0.0, |acc: f64, c| if acc == 0.0 { c } else { acc.min(c) });
    Ok(Target { os, arch, vendor, driver_cuda: if nvidia { driver_cuda(&hw.driver) } else { None }, compute_cap })
}

pub fn root() -> PathBuf {
    paths::state_dir().join("llama.cpp")
}

/// Installed builds (folders holding llama-server), newest first.
pub fn installed() -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(root())
        .map(|rd| rd.filter_map(|e| e.ok()).map(|e| e.path()).collect::<Vec<_>>())
        .unwrap_or_default()
        .into_iter()
        .filter(|p: &PathBuf| p.join(paths::exe_name("llama-server")).is_file() && !p.to_string_lossy().ends_with(".partial"))
        .collect();
    dirs.sort_by(|a, b| paths::mtime(b).partial_cmp(&paths::mtime(a)).unwrap_or(std::cmp::Ordering::Equal));
    dirs
}

fn api_get(url: &str) -> Result<Value, InstallError> {
    let resp = install::agent(Duration::from_secs(30))
        .get(url)
        .set("Accept", "application/vnd.github+json")
        .call()
        .map_err(|e| InstallError::Failed(format!("cannot list llama.cpp releases: {}", install::http_error(e))))?;
    resp.into_json().map_err(|e| InstallError::Failed(format!("cannot list llama.cpp releases: {e}")))
}

fn api_base() -> String {
    std::env::var("FLAGTUNE_GITHUB_API").ok().filter(|s| !s.is_empty()).unwrap_or_else(|| "https://api.github.com".into())
}

pub fn download_base() -> String {
    std::env::var("FLAGTUNE_GITHUB").ok().filter(|s| !s.is_empty()).unwrap_or_else(|| "https://github.com".into())
}

/// What `install` would do; nothing is downloaded.
#[derive(Debug, Clone)]
pub struct Plan {
    pub tag: String,
    pub variant: String,
    pub files: Vec<RemoteFile>,
    pub dir: PathBuf,
    /// Already unpacked there.
    pub present: bool,
}

impl Plan {
    pub fn download_bytes(&self) -> u64 {
        self.files.iter().map(|f| f.size).sum()
    }

    pub fn label(&self) -> String {
        match self.variant.as_str() {
            v if v.starts_with("cuda-") => format!("NVIDIA CUDA {}", &v[5..]),
            "vulkan" => "Vulkan (GPU)".into(),
            "metal" => "Metal (Apple)".into(),
            _ => "CPU".into(),
        }
    }

    pub fn to_json(&self) -> Value {
        json!({
            "tag": self.tag, "variant": self.variant, "label": self.label(), "present": self.present,
            "download_bytes": self.download_bytes(), "dir": self.dir.to_string_lossy(),
            "files": self.files.iter().map(|f| json!({"name": f.path, "size": f.size})).collect::<Vec<_>>(),
        })
    }
}

pub fn plan(hw: &Hardware, tag: Option<&str>, backend: Option<&str>) -> Result<Plan, InstallError> {
    let t = target(hw).map_err(InstallError::Failed)?;
    let env_tag = std::env::var("FLAGTUNE_LLAMA_TAG").ok().filter(|s| !s.is_empty());
    let tag = tag.map(String::from).or(env_tag).unwrap_or_else(|| PINNED_TAG.into());
    let release = if tag == "latest" {
        let list = api_get(&format!("{}/repos/{REPO}/releases?per_page=5", api_base()))?;
        list.as_array()
            .and_then(|a| a.iter().find(|r| r["draft"] != true && r["assets"].as_array().is_some_and(|x| x.len() > 3)).cloned())
            .ok_or_else(|| InstallError::Failed("no llama.cpp release found".into()))?
    } else {
        api_get(&format!("{}/repos/{REPO}/releases/tags/{tag}", api_base()))?
    };
    let tag = release["tag_name"].as_str().unwrap_or(&tag).to_string();
    let assets = release["assets"].as_array().cloned().unwrap_or_default();
    let names: Vec<String> = assets.iter().filter_map(|a| a["name"].as_str().map(String::from)).collect();
    let choice = choose(&names, &t, backend).ok_or_else(|| {
        InstallError::Failed(format!("llama.cpp {tag} has no {} build for {} {}", backend.unwrap_or("matching"), t.os, t.arch))
    })?;
    let files = choice
        .assets
        .iter()
        .map(|n| {
            let a = assets.iter().find(|a| a["name"] == n.as_str()).unwrap();
            let digest = a["digest"].as_str().unwrap_or("");
            RemoteFile {
                path: n.clone(),
                size: a["size"].as_u64().unwrap_or(0),
                sha256: digest.strip_prefix("sha256:").unwrap_or("").to_string(),
            }
        })
        .collect();
    let dir = root().join(format!("{tag}-{}", choice.variant));
    let present = dir.join(paths::exe_name("llama-server")).is_file() && dir.join(paths::exe_name("llama-bench")).is_file();
    Ok(Plan { tag, variant: choice.variant, files, dir, present })
}

/// The path inside an archive with one shared top folder removed; None for
/// anything that would escape the destination.
fn clean_rel(p: &Path, strip: bool) -> Option<PathBuf> {
    let mut out = PathBuf::new();
    for (i, c) in p.components().enumerate() {
        match c {
            Component::Normal(s) if !(strip && i == 0) => out.push(s),
            Component::Normal(_) | Component::CurDir => {}
            _ => return None,
        }
    }
    (!out.as_os_str().is_empty()).then_some(out)
}

fn single_top<'a>(names: impl Iterator<Item = &'a Path>) -> bool {
    let mut top: Option<PathBuf> = None;
    let mut deeper = false;
    for n in names {
        let mut comps = n.components().filter(|c| !matches!(c, Component::CurDir));
        let Some(first) = comps.next() else { continue };
        let first = PathBuf::from(first.as_os_str());
        if comps.next().is_some() {
            deeper = true;
        }
        match &top {
            None => top = Some(first),
            Some(t) if *t != first => return false,
            _ => {}
        }
    }
    deeper
}

fn io(e: impl std::fmt::Display) -> InstallError {
    InstallError::Failed(format!("unpacking llama.cpp: {e}"))
}

/// Unpack a .tar.gz or .zip flat into `dest` (one top folder is dropped).
pub fn extract(archive: &Path, dest: &Path) -> Result<(), InstallError> {
    std::fs::create_dir_all(dest).map_err(io)?;
    let name = archive.to_string_lossy().to_lowercase();
    if name.ends_with(".zip") {
        let mut z = zip::ZipArchive::new(std::fs::File::open(archive).map_err(io)?).map_err(io)?;
        let names: Vec<PathBuf> =
            (0..z.len()).filter_map(|i| z.by_index(i).ok().and_then(|f| f.name().ok().map(|n| PathBuf::from(n.as_ref())))).collect();
        let strip = single_top(names.iter().map(|p| p.as_path()));
        for i in 0..z.len() {
            let mut f = z.by_index(i).map_err(io)?;
            let Some(rel) = f.enclosed_name().and_then(|p| clean_rel(&p, strip)) else { continue };
            let out = dest.join(rel);
            if f.is_dir() {
                std::fs::create_dir_all(&out).map_err(io)?;
                continue;
            }
            if let Some(parent) = out.parent() {
                std::fs::create_dir_all(parent).map_err(io)?;
            }
            let mut w = std::fs::File::create(&out).map_err(io)?;
            std::io::copy(&mut f, &mut w).map_err(io)?;
            #[cfg(unix)]
            if let Some(mode) = f.unix_mode() {
                use std::os::unix::fs::PermissionsExt;
                let _ = std::fs::set_permissions(&out, std::fs::Permissions::from_mode(mode & 0o777));
            }
        }
        return Ok(());
    }
    let open = || -> Result<tar::Archive<flate2::read::GzDecoder<std::fs::File>>, InstallError> {
        Ok(tar::Archive::new(flate2::read::GzDecoder::new(std::fs::File::open(archive).map_err(io)?)))
    };
    let names: Vec<PathBuf> = {
        let mut a = open()?;
        let entries = a.entries().map_err(io)?;
        entries.filter_map(|e| e.ok().and_then(|e| e.path().ok().map(|p| p.into_owned()))).collect()
    };
    let strip = single_top(names.iter().map(|p| p.as_path()));
    let mut a = open()?;
    a.set_preserve_permissions(true);
    for entry in a.entries().map_err(io)? {
        let mut e = entry.map_err(io)?;
        let path = e.path().map_err(io)?.into_owned();
        let Some(rel) = clean_rel(&path, strip) else { continue };
        let kind = e.header().entry_type();
        if kind.is_symlink() || kind.is_hard_link() {
            // Links must stay inside the folder too.
            let target = e.link_name().map_err(io)?.map(|t| t.into_owned()).unwrap_or_default();
            if target.is_absolute() || target.components().any(|c| matches!(c, Component::ParentDir)) {
                continue;
            }
        }
        let out = dest.join(&rel);
        if let Some(parent) = out.parent() {
            std::fs::create_dir_all(parent).map_err(io)?;
        }
        if out.symlink_metadata().is_ok() && !kind.is_dir() {
            let _ = std::fs::remove_file(&out);
        }
        e.unpack(&out).map_err(io)?;
    }
    Ok(())
}

/// Run `llama-server --list-devices` and check the GPU build sees a GPU.
pub fn verify(dir: &Path, variant: &str) -> Result<String, String> {
    let server = dir.join(paths::exe_name("llama-server"));
    let s = server.to_string_lossy().into_owned();
    let out = crate::procs::run_capture(&[&s, "--list-devices"], Duration::from_secs(90))
        .ok_or_else(|| format!("llama-server não rodou ({s} --list-devices)"))?;
    let want: &[&str] = match variant {
        v if v.starts_with("cuda") => &["CUDA"],
        "vulkan" => &["Vulkan"],
        "metal" => &["Metal", "MTL"],
        _ => &[],
    };
    if !want.is_empty() && !want.iter().any(|w| out.contains(w)) {
        return Err(format!("o llama.cpp ({variant}) não enxergou a GPU: {}", out.trim().lines().last().unwrap_or("sem saída")));
    }
    Ok(out.trim().to_string())
}

/// Download, unpack and test the build; returns its folder.
pub fn install(
    plan: &Plan,
    progress: &mut dyn FnMut(&RemoteFile, u64, u64),
    on_stage: &mut dyn FnMut(&str),
    cancel: Option<&AtomicBool>,
) -> Result<PathBuf, InstallError> {
    if plan.present {
        return Ok(plan.dir.clone());
    }
    let downloads = root().join("downloads");
    let free = paths::free_bytes(&root());
    let need = plan.download_bytes() * 3; // archives + unpacked
    if need > free {
        return install::fail(format!(
            "espaço insuficiente para o llama.cpp: precisa de {}, livres {}",
            install::human(need as f64),
            install::human(free as f64)
        ));
    }
    let mut archives = Vec::new();
    for f in &plan.files {
        let url = format!("{}/{REPO}/releases/download/{}/{}", download_base(), plan.tag, f.path);
        archives.push(install::download_url(&url, f, &downloads.join(&f.path), progress, cancel)?);
    }
    on_stage("extracting");
    let partial = PathBuf::from(format!("{}.partial", plan.dir.to_string_lossy()));
    if partial.exists() {
        std::fs::remove_dir_all(&partial).map_err(io)?;
    }
    for a in &archives {
        extract(a, &partial)?;
    }
    if !partial.join(paths::exe_name("llama-server")).is_file() {
        let _ = std::fs::remove_dir_all(&partial);
        return install::fail("o pacote do llama.cpp não trouxe o llama-server");
    }
    if plan.dir.exists() {
        std::fs::remove_dir_all(&plan.dir).map_err(io)?;
    }
    std::fs::rename(&partial, &plan.dir).map_err(io)?;
    on_stage("verifying");
    if let Err(e) = verify(&plan.dir, &plan.variant) {
        // A build that failed its check must not count as installed (`present`,
        // `installed()`), or the next run would use it silently. The archives
        // stay, so a retry after a driver update unpacks again without a download.
        let _ = std::fs::remove_dir_all(&plan.dir);
        return install::fail(e);
    }
    for a in archives {
        let _ = std::fs::remove_file(a);
    }
    let _ = std::fs::remove_dir(&downloads); // only when empty
    Ok(plan.dir.clone())
}

/// Read a little of a file (tests and diagnostics).
pub fn head(path: &Path, n: usize) -> String {
    let mut buf = vec![0u8; n];
    let got = std::fs::File::open(path).and_then(|mut f| f.read(&mut buf)).unwrap_or(0);
    String::from_utf8_lossy(&buf[..got]).into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names() -> Vec<String> {
        [
            "cudart-llama-b13023-bin-ubuntu-cuda-12.8-x64.tar.gz",
            "cudart-llama-b13023-bin-ubuntu-cuda-13.5-arm64.tar.gz",
            "cudart-llama-b13023-bin-ubuntu-cuda-13.5-x64.tar.gz",
            "cudart-llama-bin-win-cuda-12.4-x64.zip",
            "cudart-llama-bin-win-cuda-13.5-x64.zip",
            "llama-b13023-bin-macos-arm64.tar.gz",
            "llama-b13023-bin-macos-x64.tar.gz",
            "llama-b13023-bin-ubuntu-26.04-s390x.tar.gz",
            "llama-b13023-bin-ubuntu-arm64.tar.gz",
            "llama-b13023-bin-ubuntu-cuda-12.8-x64.tar.gz",
            "llama-b13023-bin-ubuntu-cuda-13.5-arm64.tar.gz",
            "llama-b13023-bin-ubuntu-cuda-13.5-x64.tar.gz",
            "llama-b13023-bin-ubuntu-rocm-10.0-x64.tar.gz",
            "llama-b13023-bin-ubuntu-vulkan-arm64.tar.gz",
            "llama-b13023-bin-ubuntu-vulkan-x64.tar.gz",
            "llama-b13023-bin-ubuntu-x64.tar.gz",
            "llama-b13023-bin-win-cpu-x64.zip",
            "llama-b13023-bin-win-cuda-12.4-x64.zip",
            "llama-b13023-bin-win-cuda-13.5-x64.zip",
            "llama-b13023-bin-win-vulkan-x64.zip",
            "llama-b13023-ui.tar.gz",
            "llama-b13023-xcframework.zip",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect()
    }

    fn t(os: &'static str, arch: &'static str, vendor: &str, cuda: Option<(u32, u32)>, cc: f64) -> Target {
        Target { os, arch, vendor: vendor.into(), driver_cuda: cuda, compute_cap: cc }
    }

    fn pick(t: &Target) -> (String, Vec<String>) {
        let c = choose(&names(), t, None).unwrap();
        (c.variant, c.assets)
    }

    #[test]
    fn nvidia_gets_cuda_and_its_runtime() {
        // Never a CUDA newer than the driver when an older build is there:
        // minor-version compatibility breaks on PTX-only kernels.
        assert_eq!(pick(&t("ubuntu", "x64", "nvidia", Some((13, 4)), 12.0)).0, "cuda-12.8");
        let (v, a) = pick(&t("ubuntu", "x64", "nvidia", Some((13, 6)), 12.0));
        assert_eq!(v, "cuda-13.5");
        assert_eq!(a, ["llama-b13023-bin-ubuntu-cuda-13.5-x64.tar.gz", "cudart-llama-b13023-bin-ubuntu-cuda-13.5-x64.tar.gz"]);
        let (v, a) = pick(&t("win", "x64", "nvidia", Some((12, 6)), 8.6));
        assert_eq!(v, "cuda-12.4");
        assert_eq!(a[1], "cudart-llama-bin-win-cuda-12.4-x64.zip");
    }

    #[test]
    fn reads_the_driver_cuda_version() {
        assert_eq!(parse_driver_cuda("| NVIDIA-SMI 615.78.08   KMD Version: 615.78.08   CUDA UMD Version: 13.4   |"), Some((13, 4)));
        assert_eq!(parse_driver_cuda("| NVIDIA-SMI 560.35.03  Driver Version: 560.35.03  CUDA Version: 12.6 |"), Some((12, 6)));
        assert_eq!(cuda_from_driver("615.78.08"), Some((13, 0)));
        assert_eq!(cuda_from_driver("535.104"), Some((12, 0)));
        assert_eq!(cuda_from_driver("470.2"), None);
    }

    #[test]
    fn old_gpus_and_old_drivers_step_down() {
        // Pascal cannot run CUDA 13 even on a new driver.
        assert_eq!(pick(&t("ubuntu", "x64", "nvidia", Some((13, 5)), 6.1)).0, "cuda-12.8");
        // A CUDA 11 driver has no build: Vulkan still uses the GPU.
        assert_eq!(pick(&t("ubuntu", "x64", "nvidia", Some((11, 8)), 8.6)).0, "vulkan");
        assert_eq!(pick(&t("ubuntu", "x64", "nvidia", None, 8.6)).0, "vulkan");
    }

    #[test]
    fn others_get_vulkan_metal_or_cpu() {
        assert_eq!(pick(&t("ubuntu", "x64", "amd", None, 0.0)).0, "vulkan");
        assert_eq!(pick(&t("win", "x64", "intel", None, 0.0)).0, "vulkan");
        assert_eq!(pick(&t("ubuntu", "x64", "none", None, 0.0)), ("cpu".into(), vec!["llama-b13023-bin-ubuntu-x64.tar.gz".into()]));
        assert_eq!(pick(&t("win", "x64", "none", None, 0.0)).1, ["llama-b13023-bin-win-cpu-x64.zip"]);
        assert_eq!(pick(&t("macos", "arm64", "apple", None, 0.0)), ("metal".into(), vec!["llama-b13023-bin-macos-arm64.tar.gz".into()]));
        assert_eq!(pick(&t("ubuntu", "arm64", "none", None, 0.0)).1, ["llama-b13023-bin-ubuntu-arm64.tar.gz"]);
        assert_eq!(choose(&names(), &t("ubuntu", "x64", "nvidia", Some((13, 2)), 12.0), Some("cpu")).unwrap().variant, "cpu");
    }

    #[test]
    #[cfg(unix)]
    fn unpacks_flat_and_refuses_escapes() {
        let dir = tempfile::tempdir().unwrap();
        // tar.gz with one top folder, a symlink and an escaping entry
        let tgz = dir.path().join("a.tar.gz");
        {
            let gz = flate2::write::GzEncoder::new(std::fs::File::create(&tgz).unwrap(), flate2::Compression::fast());
            let mut b = tar::Builder::new(gz);
            let mut h = tar::Header::new_gnu();
            h.set_size(2);
            h.set_mode(0o755);
            b.append_data(&mut h, "llama-b1/llama-server", &b"hi"[..]).unwrap();
            let mut l = tar::Header::new_gnu();
            l.set_entry_type(tar::EntryType::Symlink);
            l.set_size(0);
            b.append_link(&mut l, "llama-b1/libx.so", "libx.so.1").unwrap();
            let mut bad = tar::Header::new_gnu();
            bad.set_entry_type(tar::EntryType::Symlink);
            bad.set_size(0);
            b.append_link(&mut bad, "llama-b1/evil", "/etc/passwd").unwrap();
            b.into_inner().unwrap().finish().unwrap();
        }
        // flat zip, like the Windows and cudart archives
        let zp = dir.path().join("b.zip");
        {
            let mut z = zip::ZipWriter::new(std::fs::File::create(&zp).unwrap());
            z.start_file("cudart64_13.dll", zip::write::SimpleFileOptions::default()).unwrap();
            std::io::Write::write_all(&mut z, b"dll").unwrap();
            z.finish().unwrap();
        }
        let out = dir.path().join("out");
        extract(&tgz, &out).unwrap();
        extract(&zp, &out).unwrap();
        assert_eq!(head(&out.join("llama-server"), 10), "hi");
        assert_eq!(head(&out.join("cudart64_13.dll"), 10), "dll");
        assert!(out.join("libx.so").symlink_metadata().unwrap().file_type().is_symlink());
        assert!(out.join("evil").symlink_metadata().is_err());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(std::fs::metadata(out.join("llama-server")).unwrap().permissions().mode() & 0o111, 0o111);
        }
    }
}
