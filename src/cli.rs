//! Command line: every subcommand of the old Python CLI, same flags and output.

use std::io::{BufRead, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use clap::{Args, Parser, Subcommand};
use serde_json::{json, Value};

use crate::app::{self, Config};
use crate::catalog::{self, Fit};
use crate::context::{self, ProbeResult};
use crate::engine::{find_binary, BenchEngine, Engine};
use crate::engines;
use crate::gguf::{read_model, ModelInfo};
use crate::hardware::{detect, Hardware};
use crate::install::{self, RemoteFile};
use crate::library::{self, EntryExt};
use crate::local;
use crate::paths;
use crate::placement::{self, FrontierOpts};
use crate::planner::{build, fit_context, usable_vram_mib, BuildOpts, Candidate};
use crate::presets;
use crate::progress::{self, Event, Progress};
use crate::report::{self, ReportInput, VERSION};
use crate::search::{self, Clock};
use crate::serve;

const DEFAULT_BUDGET: i64 = 300;
pub(crate) const LOAD_FAILED: i32 = 4;

#[derive(Parser)]
#[command(
    name = "flagtune",
    version = VERSION,
    about = "The easiest path to a local AI: pick the model that fits, download it, tune it, and chat.",
    long_about = "The easiest path to a local AI: pick the model that fits, download it, tune it, and chat.\n\n\
                  Run without arguments to open the desktop app."
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Command,
}

fn preset_arg(s: &str) -> Result<String, String> {
    if presets::exists(s) {
        Ok(s.to_string())
    } else {
        Err(format!("invalid choice: {s} (choose from {})", presets::NAMES.join(", ")))
    }
}

fn int_list(s: &str) -> Result<Vec<i64>, String> {
    s.split(',')
        .map(str::trim)
        .filter(|p| !p.is_empty())
        .map(|p| p.parse::<i64>().map_err(|_| format!("expected a comma list of integers, got {s:?}")))
        .collect()
}

#[derive(Args, Clone)]
pub struct TuneOpts {
    /// directory with llama-bench/llama-server (or LLAMA_BIN)
    #[arg(long)]
    pub llama_bin: Option<String>,
    /// override detected VRAM
    #[arg(long, default_value_t = 0)]
    pub vram_mib: i64,
    #[arg(long, default_value = "balanced", value_parser = preset_arg)]
    pub preset: String,
    /// context to target, overriding the preset
    #[arg(long)]
    pub context: Option<i64>,
    /// comma list of cache types, e.g. q8_0,q4_0
    #[arg(long)]
    pub kv: Option<String>,
    #[arg(long, default_value_t = DEFAULT_BUDGET)]
    pub max_seconds: i64,
    #[arg(long, default_value_t = 12)]
    pub max_candidates: i64,
    /// write the profile to this path
    #[arg(long)]
    pub json: Option<String>,
    #[arg(long)]
    pub dry_run: bool,
    /// skip the load-only context check
    #[arg(long)]
    pub no_validate: bool,
    /// pass --no-op-offload to every candidate
    #[arg(long)]
    pub no_op_offload: bool,
    /// extra -ot pattern, repeated for each rule
    #[arg(long, value_name = "PATTERN")]
    pub override_tensor: Vec<String>,
    /// comma list of -ncmoe values to try
    #[arg(long, value_parser = int_list)]
    pub ncmoe_list: Option<Vec<i64>>,
    /// comma list of ubatch values to try
    #[arg(long, value_parser = int_list)]
    pub ubatch_list: Option<Vec<i64>>,
    /// override the thread count
    #[arg(long)]
    pub threads: Option<i64>,
    /// skip the load probes that find the MoE offload frontier
    #[arg(long)]
    pub no_placement_probe: bool,
    /// cap the placement probes (default 8)
    #[arg(long, default_value_t = 8)]
    pub max_probes: i64,
    /// skip the speculative-decoding stage (n-gram lookup, MTP)
    #[arg(long)]
    pub no_spec: bool,
}

#[derive(Subcommand)]
pub enum Command {
    /// search flags and print a ready llama-server command
    Tune {
        /// path to a .gguf file (first shard if split), folder, or library id
        model: String,
        #[command(flatten)]
        opts: TuneOpts,
    },
    /// read model metadata and show the memory arithmetic
    Info {
        /// path to a .gguf file (first shard if split), folder, or library id
        model: String,
        #[arg(long)]
        llama_bin: Option<String>,
        #[arg(long, default_value_t = 0)]
        vram_mib: i64,
    },
    /// tune weights already on disk (file or folder; no download)
    Local {
        /// GGUF file or folder of weights (default ~/Downloads)
        model: Option<String>,
        #[command(flatten)]
        opts: TuneOpts,
    },
    /// detect hardware and available backends
    Doctor {
        #[arg(long, default_value_t = 0)]
        vram_mib: i64,
        #[arg(long, default_value = "")]
        disk_path: String,
        #[arg(long)]
        json: bool,
    },
    /// rank inference engines for this machine
    Engines {
        /// GGUF model used to size the recommendation
        #[arg(long)]
        model: Option<String>,
        /// weights size when the model is not a GGUF
        #[arg(long)]
        size_gib: Option<f64>,
        #[arg(long, value_parser = ["gguf", "safetensors", "exl2", "mlx", "ninfer"])]
        format: Option<String>,
        #[arg(long, default_value = "chat", value_parser = ["chat", "server"])]
        workload: String,
        #[arg(long, default_value_t = 1)]
        concurrency: i64,
        #[arg(long, default_value_t = 8192)]
        context: i64,
        #[arg(long, default_value_t = 0)]
        vram_mib: i64,
        #[arg(long)]
        json: bool,
    },
    /// fit the curated catalog to this machine
    Models {
        #[arg(long, default_value_t = 0)]
        vram_mib: i64,
        #[arg(long, default_value_t = 0)]
        ram_mib: i64,
        /// context to fit (default 32K)
        #[arg(long, default_value_t = 32768)]
        context: i64,
        #[arg(long = "use", default_value = "chat", value_parser = ["chat", "code", "long", "agentic", "vision", "ocr", "fast"])]
        use_: String,
        /// Apple/unified memory
        #[arg(long)]
        unified: bool,
        /// print the hardware-class matrix
        #[arg(long)]
        matrix: bool,
        /// path to models.json
        #[arg(long)]
        catalog: Option<String>,
        #[arg(long)]
        json: bool,
    },
    /// choose one model for this machine (beginner path)
    Pick {
        #[arg(long, default_value_t = 0)]
        vram_mib: i64,
        #[arg(long, default_value_t = 0)]
        ram_mib: i64,
        /// override the tier context
        #[arg(long, default_value_t = 0)]
        context: i64,
        #[arg(long)]
        unified: bool,
        #[arg(long)]
        catalog: Option<String>,
        #[arg(long)]
        json: bool,
    },
    /// print the RAM/VRAM quality ladder
    Tiers {
        #[arg(long)]
        catalog: Option<String>,
    },
    /// pick one model, download it, and tune it
    Install {
        /// catalog id (default: pick for this machine)
        #[arg(long)]
        model: Option<String>,
        #[arg(long)]
        quant: Option<String>,
        #[arg(long, default_value_t = 0)]
        context: i64,
        /// download root (default: the flagtune models folder)
        #[arg(long)]
        dir: Option<String>,
        #[arg(long, default_value = "balanced", value_parser = preset_arg)]
        preset: String,
        #[arg(long)]
        llama_bin: Option<String>,
        #[arg(long, default_value_t = 300)]
        max_seconds: i64,
        /// download only
        #[arg(long)]
        no_tune: bool,
        /// resolve and print, download nothing
        #[arg(long)]
        dry_run: bool,
        /// do not ask for confirmation
        #[arg(long)]
        yes: bool,
        /// also download the mmproj
        #[arg(long)]
        vision: bool,
        /// override the Hugging Face repo
        #[arg(long)]
        repo: Option<String>,
        /// exact Hugging Face path (repeatable)
        #[arg(long)]
        file: Vec<String>,
        #[arg(long, default_value_t = 0)]
        vram_mib: i64,
        #[arg(long, default_value_t = 0)]
        ram_mib: i64,
    },
    /// OpenAI-compatible gateway for a harness (plus the web UI)
    Serve {
        /// library id, GGUF or folder to preload (default: newest installed model)
        model: Option<String>,
        #[arg(long)]
        profile: Option<String>,
        #[arg(long)]
        llama_bin: Option<String>,
        /// bind address (or 'tailscale', or 0.0.0.0)
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(long, default_value_t = serve::DEFAULT_PORT)]
        port: u16,
        #[arg(long, default_value_t = serve::DEFAULT_BACKEND_PORT)]
        backend_port: u16,
        #[arg(long)]
        dir: Option<String>,
        /// require this bearer token on /v1 (or set FLAGTUNE_API_KEY)
        #[arg(long)]
        api_key: Option<String>,
        /// serve /v1 and /health only, no web UI
        #[arg(long)]
        api_only: bool,
        /// do not load a model when a request names a different installed one
        #[arg(long)]
        no_autoload: bool,
        /// override context when no profile
        #[arg(long, default_value_t = 0)]
        context: i64,
        #[arg(long, default_value_t = 300)]
        startup_timeout: u64,
        /// print the commands, start nothing
        #[arg(long)]
        dry_run: bool,
    },
    /// print config to plug a harness into the gateway
    Connect {
        #[arg(long, default_value_t = format!("http://127.0.0.1:{}", serve::DEFAULT_PORT))]
        url: String,
        #[arg(long, default_value = "all", value_parser = ["all", "env", "curl", "python", "opencode", "aider"])]
        format: String,
        /// model id to put first
        #[arg(long)]
        model: Option<String>,
        #[arg(long)]
        api_key: Option<String>,
        /// write snippets that read $FLAGTUNE_API_KEY
        #[arg(long)]
        key_required: bool,
        #[arg(long)]
        dir: Option<String>,
    },
    /// installed models (catalog, downloaded and your own)
    #[command(visible_alias = "ls")]
    List {
        #[arg(long)]
        dir: Option<String>,
        #[arg(long)]
        json: bool,
    },
    /// bring your own model: a GGUF on disk or a Hugging Face repo
    Import {
        /// GGUF file, folder, or Hugging Face repo (org/name or hf:org/name)
        source: String,
        /// copy into the library instead of linking in place
        #[arg(long)]
        copy: bool,
        /// display name (also the id)
        #[arg(long)]
        name: Option<String>,
        /// an existing flagtune profile.json for this file
        #[arg(long)]
        profile: Option<String>,
        /// Hugging Face: which quant to download
        #[arg(long)]
        quant: Option<String>,
        /// Hugging Face: exact file path (repeatable)
        #[arg(long)]
        file: Vec<String>,
        /// Hugging Face: also download the mmproj
        #[arg(long)]
        vision: bool,
        /// measure flags right after importing
        #[arg(long)]
        tune: bool,
        #[arg(long, default_value = "balanced", value_parser = preset_arg)]
        preset: String,
        #[arg(long, default_value_t = 300)]
        max_seconds: i64,
        #[arg(long)]
        llama_bin: Option<String>,
        #[arg(long)]
        dir: Option<String>,
        /// do not ask before downloading
        #[arg(long)]
        yes: bool,
    },
    /// take a model out: bundle with run.sh/Modelfile, or print its command
    Export {
        /// library id (see `flagtune list`)
        id: String,
        /// folder to write <id>/ into
        dest: Option<String>,
        /// move the weights out instead of copying (linked models are always copied)
        #[arg(long = "move")]
        move_: bool,
        /// print one launch format instead of writing a bundle
        #[arg(long, value_parser = ["command", "script", "modelfile", "llama-swap"])]
        print: Option<String>,
        #[arg(long)]
        llama_bin: Option<String>,
        #[arg(long)]
        dir: Option<String>,
    },
    /// delete a downloaded model, or forget a linked one
    #[command(visible_alias = "rm")]
    Remove {
        id: String,
        #[arg(long)]
        yes: bool,
        #[arg(long)]
        dir: Option<String>,
    },
    /// delete flagtune's downloaded llama.cpp and Pi builds (never models)
    Clean {
        /// only llama.cpp builds and their download cache
        #[arg(long)]
        llama: bool,
        /// only Pi builds (Pi's settings in pi/agent are kept)
        #[arg(long)]
        pi: bool,
        /// list what would be deleted, delete nothing
        #[arg(long)]
        dry_run: bool,
        /// do not ask for confirmation
        #[arg(long)]
        yes: bool,
    },
    /// install llama.cpp: the official build for this OS and GPU (CUDA, Vulkan, Metal or CPU)
    Llama {
        /// llama.cpp release tag, or "latest" (default: the tested one)
        #[arg(long)]
        tag: Option<String>,
        /// force a build instead of picking for the GPU
        #[arg(long, value_parser = ["cuda", "vulkan", "metal", "cpu"])]
        backend: Option<String>,
        /// show what would be downloaded, download nothing
        #[arg(long)]
        dry_run: bool,
        /// do not ask for confirmation
        #[arg(long)]
        yes: bool,
    },
    /// local web app in your browser: detect, install, tune, run and chat
    Ui {
        /// bind address (or 'tailscale')
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(long, default_value_t = 8090)]
        port: u16,
        /// first port tried for the internal llama-server
        #[arg(long, default_value_t = 18091)]
        backend_port: u16,
        #[arg(long)]
        llama_bin: Option<String>,
        #[arg(long)]
        dir: Option<String>,
        #[arg(long, default_value = "balanced", value_parser = preset_arg)]
        preset: String,
        /// tune budget
        #[arg(long, default_value_t = 300)]
        max_seconds: i64,
        #[arg(long, default_value_t = 300)]
        startup_timeout: u64,
        #[arg(long, default_value_t = 0)]
        vram_mib: i64,
        #[arg(long, default_value_t = 0)]
        ram_mib: i64,
        #[arg(long)]
        api_key: Option<String>,
        #[arg(long)]
        no_autoload: bool,
        /// extra folder to look for GGUFs in 'bring your own' (repeatable)
        #[arg(long, value_name = "DIR")]
        scan: Vec<String>,
    },
    /// open the desktop app (the default when run without arguments)
    #[cfg(feature = "desktop")]
    App,
}

fn err(msg: impl std::fmt::Display) -> i32 {
    eprintln!("flagtune: {msg}");
    2
}

fn models_dir(dir: &Option<String>) -> PathBuf {
    match dir {
        Some(d) if !d.is_empty() => paths::expand_user(d),
        _ => paths::models_dir(),
    }
}

fn api_key(k: &Option<String>) -> String {
    k.clone().or_else(|| std::env::var("FLAGTUNE_API_KEY").ok()).unwrap_or_default().trim().to_string()
}

fn confirm(question: &str) -> Option<bool> {
    if !std::io::stdin().is_terminal() {
        return None;
    }
    print!("{question} [y/N] ");
    let _ = std::io::stdout().flush();
    let mut line = String::new();
    let _ = std::io::stdin().lock().read_line(&mut line);
    Some(matches!(line.trim().to_lowercase().as_str(), "y" | "yes"))
}

fn r1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

pub fn run(cli: Cli) -> i32 {
    match cli.command {
        Command::Tune { model, opts } => tune_cmd(model, opts, false),
        Command::Local { model, opts } => {
            let m = model.unwrap_or_else(|| local::default_weights().to_string_lossy().into_owned());
            tune_cmd(m, opts, true)
        }
        Command::Info { model, vram_mib, .. } => {
            let path = match resolve_model_arg(&model, false) {
                Ok(p) => p,
                Err(code) => return code,
            };
            let m = match read_model(Path::new(&path)) {
                Ok(m) => m,
                Err(e) => return err(e),
            };
            print_info(&m, &detect(vram_mib, None));
            0
        }
        Command::Doctor { vram_mib, disk_path, json } => {
            let disk = (!disk_path.is_empty()).then(|| PathBuf::from(&disk_path));
            let hw = detect(vram_mib, disk.as_deref());
            if json {
                println!("{}", serde_json::to_string_pretty(&json!({"hardware": hw.to_json()})).unwrap());
            } else {
                doctor(&hw);
            }
            0
        }
        Command::Engines { model, size_gib, format, workload, concurrency, context, vram_mib, json } => {
            engines_cmd(model, size_gib, format, &workload, concurrency, context, vram_mib, json)
        }
        Command::Models { vram_mib, ram_mib, context, use_, unified, matrix, catalog, json } => {
            models_cmd(vram_mib, ram_mib, context, &use_, unified, matrix, catalog.as_deref(), json)
        }
        Command::Pick { vram_mib, ram_mib, context, unified, catalog, json } => {
            pick(vram_mib, ram_mib, context, unified, catalog.as_deref(), json)
        }
        Command::Tiers { catalog } => {
            match catalog::load(catalog.as_deref()).and_then(|m| catalog::load_tiers(None).map(|t| catalog::tiers_text(&t, &m))) {
                Ok(t) => {
                    println!("{t}");
                    0
                }
                Err(e) => err(format!("tiers: {e}")),
            }
        }
        Command::Install {
            model,
            quant,
            context,
            dir,
            preset,
            llama_bin,
            max_seconds,
            no_tune,
            dry_run,
            yes,
            vision,
            repo,
            file,
            vram_mib,
            ram_mib,
        } => install_cmd(InstallArgs {
            model,
            quant,
            context,
            dir,
            preset,
            llama_bin,
            max_seconds,
            no_tune,
            dry_run,
            yes,
            vision,
            repo,
            file,
            vram_mib,
            ram_mib,
        }),
        Command::Serve {
            model,
            profile,
            llama_bin,
            host,
            port,
            backend_port,
            dir,
            api_key: key,
            api_only,
            no_autoload,
            context,
            startup_timeout,
            dry_run,
        } => {
            let cfg = Config {
                llama_bin,
                models_dir: models_dir(&dir),
                backend_port,
                startup_timeout,
                api_key: api_key(&key),
                api_only,
                autoload: !no_autoload,
                ..Config::default()
            };
            let a = serve::ServeArgs { model, profile, host, port, context: (context > 0).then_some(context), dry_run };
            serve::run(cfg, a).unwrap_or_else(|e| err(format!("serve: {e}")))
        }
        Command::Connect { url, format, model, api_key: key, key_required, dir } => {
            connect(&url, &format, model, &api_key(&key), key_required, &dir)
        }
        Command::List { dir, json } => list(&models_dir(&dir), json),
        Command::Import { source, copy, name, profile, quant, file, vision, tune, preset, max_seconds, llama_bin, dir, yes } => {
            import(ImportArgs {
                source,
                copy,
                name: name.unwrap_or_default(),
                profile,
                quant,
                file,
                vision,
                tune,
                preset,
                max_seconds,
                llama_bin,
                root: models_dir(&dir),
                yes,
            })
        }
        Command::Export { id, dest, move_, print, llama_bin, dir } => export(&id, dest, move_, print, llama_bin, &models_dir(&dir)),
        Command::Llama { tag, backend, dry_run, yes } => llama_cmd(tag.as_deref(), backend.as_deref(), dry_run, yes),
        Command::Remove { id, yes, dir } => remove(&id, yes, &models_dir(&dir)),
        Command::Clean { llama, pi, dry_run, yes } => clean_cmd(llama, pi, dry_run, yes),
        Command::Ui {
            host,
            port,
            backend_port,
            llama_bin,
            dir,
            preset,
            max_seconds,
            startup_timeout,
            vram_mib,
            ram_mib,
            api_key: key,
            no_autoload,
            scan,
        } => {
            let cfg = Config {
                llama_bin,
                vram_mib,
                ram_mib,
                models_dir: models_dir(&dir),
                backend_port,
                preset,
                max_seconds,
                startup_timeout,
                api_key: api_key(&key),
                autoload: !no_autoload,
                scan_dirs: scan,
                app_secret: crate::phone_app::secret(),
                ..Config::default()
            };
            app::run_server(cfg, &host, port, None).unwrap_or_else(|e| err(format!("ui: {e}")))
        }
        #[cfg(feature = "desktop")]
        Command::App => crate::desktop::run(),
    }
}

// --------------------------------------------------------------------------
// tune / info

/// A library id -> its GGUF; a folder -> its first GGUF.
fn resolve_model_arg(model: &str, local_mode: bool) -> Result<String, i32> {
    let mut m = model.to_string();
    if !local_mode && !paths::expand_user(&m).exists() {
        if let Some(entry) = library::find(&paths::models_dir(), &m) {
            if let Some(p) = entry.opt("model_path") {
                m = p;
            }
        }
    }
    if local_mode || paths::expand_user(&m).is_dir() {
        return local::resolve_model_path(&m).map_err(|e| err(format!("local: {e}")));
    }
    Ok(paths::expand_user(&m).to_string_lossy().into_owned())
}

fn tune_cmd(model_arg: String, mut a: TuneOpts, local_mode: bool) -> i32 {
    // A library id: tune the file it points at, into its profile.
    if !local_mode && !paths::expand_user(&model_arg).exists() {
        if let Some(entry) = library::find(&paths::models_dir(), &model_arg) {
            if entry.opt("model_path").is_some() && a.json.is_none() && !a.dry_run {
                a.json = Some(Path::new(&entry.s("dir")).join("profile.json").to_string_lossy().into_owned());
            }
        }
    }
    let path = match resolve_model_arg(&model_arg, local_mode) {
        Ok(p) => p,
        Err(code) => return code,
    };
    let model = match read_model(Path::new(&path)) {
        Ok(m) => m,
        Err(e) => return err(e),
    };
    let hw = detect(a.vram_mib, None);
    let preset = presets::get(&a.preset).expect("validated by clap");
    let kv: Option<Vec<String>> =
        a.kv.as_deref()
            .map(|k| k.split(',').map(|p| p.trim().to_string()).filter(|p| !p.is_empty()).collect::<Vec<_>>())
            .filter(|v| !v.is_empty());
    let ot = a.override_tensor.clone();
    let ctx = fit_context(&model, &hw, &preset, a.context, &ot);
    let opts = BuildOpts {
        kv_types: kv,
        max_candidates: a.max_candidates.max(1) as usize,
        ncmoe_override: a.ncmoe_list.clone().filter(|v| !v.is_empty()),
        ubatch_override: a.ubatch_list.clone().filter(|v| !v.is_empty()),
        threads_override: a.threads,
        override_tensor: &ot,
    };
    let mut plan = match build(&model, &hw, &preset, ctx, &opts) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("flagtune: {e}");
            return 3;
        }
    };
    let engine = match BenchEngine::new(a.llama_bin.as_deref(), a.no_op_offload, ot.clone()) {
        Ok(e) => e,
        Err(e) => return err(e),
    };
    if a.dry_run {
        return match dry_run(&model, &hw, &preset, &plan, &engine, a.max_seconds) {
            Ok(()) => 0,
            Err(e) => err(e),
        };
    }
    let start = Instant::now();
    if let Err(e) = engine.capabilities() {
        return err(e);
    }
    let mut say = |msg: &str| {
        println!("{msg}");
        let _ = std::io::stdout().flush();
    };
    let mut progress = Progress::new(&mut say, std::env::var_os(progress::CHILD_ENV).as_deref() == Some(std::ffi::OsStr::new("1")));
    let mut server_extra: Vec<String> = Vec::new();
    if a.no_op_offload {
        server_extra.push("--no-op-offload".into());
    }
    for p in &ot {
        server_extra.extend(["-ot".into(), p.clone()]);
    }
    let mut placement_rows = Vec::new();
    if !a.no_placement_probe && placement::needs_probe(&model, &hw, &plan) && a.max_seconds >= 60 {
        let (ncmoe_values, ubatch_values) = placement::ladder(&plan, model.block_count);
        let fo = FrontierOpts {
            headroom_mib: preset.headroom_mib,
            bin_dir: a.llama_bin.as_deref(),
            server_args: &server_extra,
            max_probes: a.max_probes.max(1) as usize,
            budget_s: (a.max_seconds as f64 * 0.35).clamp(20.0, 120.0),
            timeout: a.max_seconds.min(120) as u64,
        };
        let template = plan.candidates[0].clone();
        placement_rows = placement::find_frontier_with_progress(
            &model.path,
            plan.context,
            &template,
            &ncmoe_values,
            &ubatch_values,
            &fo,
            &mut progress,
            &context::probe,
        );
        let feasible = placement::feasible(&placement_rows);
        if !feasible.is_empty() {
            plan.candidates = feasible.iter().map(|row| template.with_placement(row.ncmoe, row.ubatch)).collect();
            progress.note(&format!("placement: {} feasible pair(s), benchmarking those", feasible.len()));
        } else {
            progress.note("placement: no pair loaded, falling back to the arithmetic plan");
        }
    }
    let tune_budget = (a.max_seconds as f64 - start.elapsed().as_secs_f64()).max(20.0);
    let refine = |c: &Candidate| if a.threads.is_some() { vec![] } else { crate::planner::thread_variants(&model, &hw, c) };
    let outcome = search::tune_with_progress(
        &engine as &dyn Engine,
        &model.path,
        &plan.candidates,
        &preset,
        tune_budget,
        &mut progress,
        &Clock::real(),
        &refine,
    );

    let mut probe: Option<ProbeResult> = None;
    let best_cand: Option<Candidate> = outcome.best.as_ref().map(|b| b.cand.clone());
    let mut final_cand = best_cand.clone();
    let mut final_ctx = plan.context;
    let matched = best_cand
        .as_ref()
        .and_then(|best| placement_rows.iter().find(|row| row.ok && plan.candidates[0].with_placement(row.ncmoe, row.ubatch) == *best));
    if let Some(m) = matched {
        probe = Some(ProbeResult {
            ok: true,
            context: plan.context,
            ubatch: m.ubatch,
            vram_free_mib: m.vram_free_mib,
            load_s: m.load_s,
            ..Default::default()
        });
        progress.note(&format!("context validated by placement probe ({:.1}s)", m.load_s));
    } else if let (false, Some(best), true) = (a.no_validate, best_cand.as_ref(), hw.has_gpu()) {
        if start.elapsed().as_secs_f64() + 20.0 <= a.max_seconds as f64 * 1.25 {
            match find_binary(a.llama_bin.as_deref(), "llama-server") {
                Ok(_) => {
                    progress.emit(Event::Context { context: plan.context, validated: None, free_mib: None, error: None });
                    progress.note(&format!("validate context {}  {}", plan.context, best.label()));
                    let (p, c, x) =
                        context::validate(&model.path, best, plan.context, 300, a.llama_bin.as_deref(), &server_extra, &context::probe);
                    probe = Some(p);
                    final_cand = Some(c);
                    final_ctx = x;
                }
                Err(e) => progress.note(&format!("note: context not validated ({e})")),
            }
        } else {
            progress.note("note: budget spent, context not validated");
        }
    }
    if let Some(p) = &probe {
        progress.emit(Event::Context {
            context: final_ctx,
            validated: Some(p.ok),
            free_mib: p.ok.then_some(p.vram_free_mib),
            error: (!p.ok).then(|| p.error.clone()),
        });
    }
    let mut spec_outcome: Option<crate::spec::SpecOutcome> = None;
    let loaded = probe.as_ref().map(|p| p.ok).unwrap_or(!hw.has_gpu());
    if let (false, Some(fc), true) = (a.no_spec, final_cand.as_ref(), loaded) {
        // A stage of its own budget: it pays back on every request after the tune.
        let left = a.max_seconds as f64 * 1.25 - start.elapsed().as_secs_f64();
        let budget = left.max(a.max_seconds as f64 * 0.4).min(240.0);
        match find_binary(a.llama_bin.as_deref(), "llama-server") {
            Ok(server) => {
                let cfgs = crate::spec::configs(&model, &crate::spec::supported_types(&crate::spec::server_help(&server)));
                if cfgs.is_empty() {
                    progress.note("note: this llama-server has no speculative decoding to try");
                } else {
                    let measure_ctx = final_ctx.min(crate::spec::MEASURE_CTX);
                    let measure = |cfg: &crate::spec::SpecConfig| {
                        crate::spec::measure_server(&server, &model.path, fc, measure_ctx, &server_extra, cfg, 300)
                    };
                    let mut o = crate::spec::choose_with_progress(&cfgs, budget, &measure, &mut progress);
                    // A draft head needs memory: it must still load at the full context.
                    if let Some(ch) = o.chosen.clone().filter(|ch| cfgs.iter().any(|c| c.name == ch.name && c.needs_memory)) {
                        let mut args = server_extra.clone();
                        args.extend(ch.args.iter().cloned());
                        progress.note(&format!("validate context {}  {} + {}", final_ctx, fc.label(), ch.name));
                        let p = context::probe(&model.path, fc, final_ctx, 300, a.llama_bin.as_deref(), &args);
                        let ok = p.ok && (p.vram_free_mib == 0 || p.vram_free_mib >= preset.headroom_mib);
                        if ok {
                            probe = Some(p);
                        } else {
                            progress
                                .note(&format!("  -> {} does not fit at {}; keeping the best that needs no memory", ch.name, final_ctx));
                            o.chosen = o
                                .rows
                                .iter()
                                .skip(1)
                                .filter(|r| {
                                    r.speed.is_some()
                                        && r.gain >= crate::spec::MIN_GAIN
                                        && r.prose_ratio >= crate::spec::MIN_PROSE
                                        && cfgs.iter().any(|c| c.name == r.name && !c.needs_memory)
                                })
                                .max_by(|x, y| x.gain.partial_cmp(&y.gain).unwrap_or(std::cmp::Ordering::Equal))
                                .cloned();
                        }
                    }
                    progress.emit(Event::SpecChoice { name: o.chosen.as_ref().map_or("none", |c| c.name.as_str()).into() });
                    match &o.chosen {
                        Some(c) => progress.note(&format!("spec: {} kept, {:+.0}% overall", c.name, (c.gain - 1.0) * 100.0)),
                        None => progress.note("spec: no speculative type paid off; serving without it"),
                    }
                    spec_outcome = Some(o);
                }
            }
            Err(e) => progress.note(&format!("note: speculative decoding not measured ({e})")),
        }
    }
    let mut final_extra = server_extra.clone();
    if let Some(o) = &spec_outcome {
        final_extra.extend(o.args());
    }
    let input = ReportInput {
        model: &model,
        hw: &hw,
        preset: &preset,
        plan: &plan,
        outcome: &outcome,
        probe: probe.as_ref(),
        final_cand: final_cand.as_ref(),
        final_context: Some(final_ctx),
        extra_args: &final_extra,
        placement: &placement_rows,
        spec: spec_outcome.as_ref(),
    };
    progress.emit(Event::Report {
        best: outcome.best.as_ref().map(|m| progress::winner(final_cand.as_ref().unwrap_or(&m.cand), m)),
        stopped: format!(
            "{} · {:.0}s · {} screened, {} confirmed",
            outcome.stopped, outcome.elapsed_s, outcome.screened, outcome.confirmed
        ),
    });
    println!();
    println!("{}", report::report(&input));
    if outcome.best.is_none() {
        return 3;
    }
    if probe.as_ref().is_some_and(|p| !p.ok) {
        eprintln!("flagtune: benchmark measured; load validation failed, no profile saved");
        return LOAD_FAILED;
    }
    if let Some(j) = &a.json {
        if let Err(e) = report::write_json(&paths::expand_user(j), &report::as_json(&input)) {
            return err(format!("cannot write {j}: {e}"));
        }
        println!("\nprofile written to {j}");
    }
    0
}

fn dry_run(
    model: &ModelInfo,
    hw: &Hardware,
    preset: &presets::Preset,
    plan: &crate::planner::Plan,
    engine: &BenchEngine,
    budget: i64,
) -> Result<(), String> {
    println!("flagtune {VERSION} — dry run");
    println!("model    {}", model.summary());
    println!("hardware {}", hw.summary());
    println!("preset   {}", preset.name);
    println!(
        "context  {} · KV {:.0} MiB · weights {:.0} MiB{} · {}",
        plan.context,
        plan.kv_mib,
        plan.weights_mib,
        if plan.overridden_mib > 0.0 { format!(" ({:.0} offloaded)", plan.overridden_mib) } else { String::new() },
        if plan.fits_full { "fits" } else { "partial placement" }
    );
    if placement::needs_probe(model, hw, plan) {
        let (n, u) = placement::ladder(plan, model.block_count);
        let j = |v: &[i64]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",");
        println!("probe    would try ncmoe={} × ub={}", j(&n), j(&u));
    }
    if !plan.note.is_empty() {
        println!("note     {}", plan.note);
    }
    println!("budget   {budget}s");
    println!();
    println!("{} planned candidate(s):", plan.candidates.len());
    for (i, cand) in plan.candidates.iter().enumerate() {
        let cmd = engine.command(&model.path, cand, 128, 32, 1, false).map_err(|e| e.to_string())?;
        println!("  {:>2}. {}", i + 1, cand.label());
        println!("      {}", cmd.join(" "));
    }
    println!();
    println!("dry run: nothing was loaded");
    Ok(())
}

fn print_info(model: &ModelInfo, hw: &Hardware) {
    println!("model    {}", model.path);
    println!("format   GGUF · {} · {}", model.arch, if model.is_moe() { "MoE" } else { "dense" });
    let passes = if model.logical_layers() != model.block_count { format!(" / {} passes", model.logical_layers()) } else { String::new() };
    println!("layers   {} physical{} · native context {}", model.block_count, passes, model.context_length);
    println!("weights  {:.1} GiB", model.size_bytes as f64 / 1024f64.powi(3));
    println!("hardware {}", hw.summary());
    println!();
    println!("KV cache per token");
    for kv in ["f16", "q8_0", "q4_0"] {
        if let Ok(b) = model.kv_bytes_per_token(kv) {
            println!("  {:<6} {:.3} MiB", kv, b / (1024.0 * 1024.0));
        }
    }
    println!();
    println!("fit at each preset's target");
    for name in ["fastest", "balanced", "quality"] {
        let p = presets::get(name).unwrap();
        let ctx = fit_context(model, hw, &p, None, &[]);
        let kv_mib = model.kv_tok("q8_0") * ctx as f64 / (1024.0 * 1024.0);
        let need = model.weights_mib() + kv_mib;
        let budget = if hw.has_gpu() { usable_vram_mib(hw, &p) as f64 } else { 0.0 };
        let verdict = if !hw.has_gpu() {
            "CPU only".to_string()
        } else if need <= budget {
            format!("fits ({need:.0} / {budget:.0} MiB)")
        } else if model.is_moe() {
            format!("needs expert offload ({need:.0} / {budget:.0} MiB)")
        } else {
            format!("does not fit ({need:.0} / {budget:.0} MiB)")
        };
        println!("  {:<8} ctx {:>6}  {}", name, ctx, verdict);
    }
}

fn doctor(hw: &Hardware) {
    println!("platform  {}", if hw.os_name.is_empty() { "unknown" } else { &hw.os_name });
    let flags: Vec<&str> =
        ["avx2", "avx512f", "amx_bf16", "amx_int8"].into_iter().filter(|f| hw.cpu_flags.iter().any(|x| x == f)).collect();
    println!(
        "cpu       {} cores / {} threads — {}",
        hw.cpu_physical,
        hw.cpu_logical,
        if flags.is_empty() { "baseline".to_string() } else { flags.join(", ") }
    );
    println!("ram       {:.1} GiB total, {:.1} GiB available", hw.ram_total_mib as f64 / 1024.0, hw.ram_available_mib as f64 / 1024.0);
    if hw.has_gpu() {
        println!("gpu       {}", hw.gpu_name);
        let mut extra = Vec::new();
        if !hw.compute_cap.is_empty() {
            extra.push(format!("sm_{}", hw.compute_cap.replace('.', "")));
        }
        if !hw.driver.is_empty() {
            extra.push(format!("driver {}", hw.driver));
        }
        println!(
            "          {} MiB total, {} MiB free{}",
            hw.vram_total_mib,
            hw.vram_free_mib,
            if extra.is_empty() { String::new() } else { format!(" · {}", extra.join(" · ")) }
        );
    } else {
        println!("gpu       none detected");
    }
    println!("backends  {}", if hw.backends.is_empty() { "cpu".to_string() } else { hw.backends.join(", ") });
    println!("disk      {:.0} GiB free", hw.disk_free_gib);
    let (llama, pi) = crate::clean::runtime_bytes(&crate::paths::state_dir());
    if llama + pi > 0 {
        let mut parts = Vec::new();
        if llama > 0 {
            parts.push(format!("llama.cpp {}", install::human(llama as f64)));
        }
        if pi > 0 {
            parts.push(format!("Pi {}", install::human(pi as f64)));
        }
        println!("runtimes  {} in {} (remove with `flagtune clean`)", parts.join(", "), crate::paths::state_dir().display());
    }
}

fn synthetic_model(size_gib: f64, context: i64, path: &str) -> ModelInfo {
    ModelInfo {
        path: path.into(),
        size_bytes: (size_gib * 1024f64.powi(3)) as u64,
        arch: "unknown".into(),
        context_length: context,
        ..Default::default()
    }
}

#[allow(clippy::too_many_arguments)]
fn engines_cmd(
    model: Option<String>,
    size_gib: Option<f64>,
    format: Option<String>,
    workload: &str,
    concurrency: i64,
    context: i64,
    vram_mib: i64,
    json_out: bool,
) -> i32 {
    let hw = detect(vram_mib, None);
    let fmt = engines::format_of(model.as_deref(), format.as_deref());
    let m = match (&model, size_gib) {
        (Some(p), _) => match read_model(Path::new(p)) {
            Ok(m) => Some(m),
            Err(e) => match size_gib {
                Some(s) => Some(synthetic_model(s, context, p)),
                None => return err(format!("{e} (pass --size-gib for non-GGUF models)")),
            },
        },
        (None, Some(s)) => Some(synthetic_model(s, context, "")),
        _ => None,
    };
    let recs = engines::recommend(&hw, m.as_ref(), fmt.as_deref(), workload, concurrency, context);
    if json_out {
        let model_json = m.as_ref().map(|m| {
            json!({"path": if m.path.is_empty() { Value::Null } else { json!(m.path) }, "format": fmt,
                   "size_gib": (m.weights_mib() / 1024.0 * 100.0).round() / 100.0, "moe": m.is_moe()})
        });
        let recs_json: Vec<Value> = recs
            .iter()
            .map(|r| json!({"id": r.engine.id, "name": r.engine.name, "verdict": r.verdict, "score": r1(r.score), "reasons": r.reasons}))
            .collect();
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({"hardware": hw.to_json(), "model": model_json, "workload": workload, "concurrency": concurrency, "recommendations": recs_json}))
                .unwrap()
        );
        return 0;
    }
    println!("hardware  {}", hw.summary());
    if let Some(m) = &m {
        println!(
            "model     {:.1} GiB{}, context {}",
            m.weights_mib() / 1024.0,
            fmt.as_ref().map(|f| format!(" {}", f.to_uppercase())).unwrap_or_default(),
            context
        );
    }
    println!("workload  {workload}, concurrency {concurrency}");
    println!();
    let mut shown = 0;
    for r in recs.iter().filter(|r| r.verdict != "not compatible") {
        println!("  {:<2} {:<20} {:<13} {}", shown + 1, r.engine.name, r.verdict, r.reasons.join("; "));
        shown += 1;
        if shown >= 5 {
            break;
        }
    }
    let bad: Vec<_> = recs.iter().filter(|r| r.verdict == "not compatible").collect();
    if !bad.is_empty() {
        println!("\nnot compatible");
        for r in bad {
            println!("     {:<20} {}", r.engine.name, r.reasons.join("; "));
        }
    }
    0
}

// --------------------------------------------------------------------------
// catalog

fn budget(vram_mib: i64, ram_mib: i64, unified: bool) -> (Hardware, i64, i64, bool) {
    let hw = detect(vram_mib, None);
    let vram = if vram_mib > 0 { vram_mib } else { hw.vram_total_mib };
    let ram = if ram_mib > 0 { ram_mib } else { hw.ram_total_mib };
    let unified = unified || hw.unified_memory;
    (hw, vram, ram, unified)
}

#[allow(clippy::too_many_arguments)]
fn models_cmd(
    vram_mib: i64,
    ram_mib: i64,
    context: i64,
    use_: &str,
    unified: bool,
    matrix: bool,
    cat: Option<&str>,
    json_out: bool,
) -> i32 {
    let models = match catalog::load(cat) {
        Ok(m) => m,
        Err(e) => return err(format!("catalog: {e}")),
    };
    if matrix {
        if json_out {
            let rows: Vec<Value> = catalog::matrix(&models, context)
                .iter()
                .map(|row| {
                    let mut item = json!({"class": row.class, "vram_mib": row.vram_mib, "ram_mib": row.ram_mib, "unified": row.unified});
                    for (use_, fit) in &row.picks {
                        item[*use_] = fit.as_ref().map(catalog::fit_json).unwrap_or(Value::Null);
                    }
                    item
                })
                .collect();
            println!("{}", serde_json::to_string_pretty(&rows).unwrap());
        } else {
            println!("{}", catalog::matrix_markdown(&models, context));
        }
        return 0;
    }
    let (hw, vram, ram, unified) = budget(vram_mib, ram_mib, unified);
    let fits = catalog::recommend(&models, vram, ram, context, use_, unified, 10, true);
    if json_out {
        let v = json!({"hardware": hw.to_json(), "vram_mib": vram, "ram_mib": ram, "unified": unified, "use": use_, "context": context,
                       "fits": fits.iter().map(catalog::fit_json).collect::<Vec<_>>()});
        println!("{}", serde_json::to_string_pretty(&v).unwrap());
        return 0;
    }
    let where_ = if unified {
        format!("{:.1} GiB unified", ram as f64 / 1024.0)
    } else if vram > 0 {
        format!("{:.1} GiB VRAM · {:.1} GiB RAM", vram as f64 / 1024.0, ram as f64 / 1024.0)
    } else {
        format!("CPU · {:.1} GiB RAM", ram as f64 / 1024.0)
    };
    println!("{where_} · use={use_} @ {}K", context / 1024);
    if fits.is_empty() {
        println!("nothing in the catalog fits; try a smaller quant or --context");
        return 0;
    }
    for (i, f) in fits.iter().enumerate() {
        let label = match f.status.as_str() {
            "full" => "full GPU",
            "partial" => "offload",
            _ => "CPU",
        };
        let extra = if f.status == "partial" { format!(" · {:.1} GiB host", f.host_mib / 1024.0) } else { String::new() };
        println!(
            "{:>2}. {:<25} {:<11} {:<7} {:>3}K  {:>5.1} GiB{}",
            i + 1,
            f.model.name,
            f.quant,
            label,
            f.context / 1024,
            f.total_mib / 1024.0,
            extra
        );
    }
    println!();
    println!("fit only — no model was loaded. Verify the frontier with `flagtune tune --dry-run`.");
    0
}

fn pick(vram_mib: i64, ram_mib: i64, context: i64, unified: bool, cat: Option<&str>, json_out: bool) -> i32 {
    let models = match catalog::load(cat) {
        Ok(m) => m,
        Err(e) => return err(format!("catalog: {e}")),
    };
    let (hw, vram, ram, unified) = budget(vram_mib, ram_mib, unified);
    let picked = match catalog::pick_tier(&models, vram, ram, unified, None) {
        Ok(p) => p,
        Err(e) => return err(format!("tiers: {e}")),
    };
    let (mut fit, kind, rung): (Fit, String, Option<Value>) = match picked {
        Some((f, k, r)) => (f, k, Some(r)),
        None => match catalog::pick_model(&models, vram, ram, 32768, unified) {
            Some(f) => (f, "fallback".into(), None),
            None => {
                eprintln!("flagtune: nothing in the catalog fits this machine safely");
                return 3;
            }
        },
    };
    if context > 0 {
        fit = catalog::fit_model(&fit.model, &fit.quant, vram, ram, context, unified, None);
    }
    if json_out {
        let tier = rung.as_ref().map(|r| json!({"kind": kind, "rung": r}));
        let v = json!({"hardware": hw.to_json(), "vram_mib": vram, "ram_mib": ram, "unified": unified, "tier": tier, "one": catalog::fit_json(&fit)});
        println!("{}", serde_json::to_string_pretty(&v).unwrap());
        return 0;
    }
    let label = match fit.status.as_str() {
        "full" => "full GPU",
        "partial" => "offload",
        "cpu" => "CPU",
        _ => "tight",
    };
    let grade = catalog::tier_name(fit.model.tier("chat"));
    println!("one model for this machine");
    println!("  {} · {}", fit.model.name, fit.quant);
    if let Some(r) = &rung {
        let g = |k: &str| r.get(k).and_then(|v| v.as_f64()).unwrap_or(0.0);
        let b = match kind.as_str() {
            "ram" => format!("RAM {:.0} GB", g("ram_gb")),
            "vram" => format!("VRAM {:.0} GB", g("vram_gb")),
            _ => format!("{:.0} GB VRAM + {:.0} GB RAM", g("vram_gb"), g("ram_gb")),
        };
        println!("  tier: {b}");
    }
    println!(
        "  {:.1} GB download · {}K target · {} · up to {}K",
        fit.model.quant(&fit.quant).unwrap_or(0.0),
        fit.context / 1024,
        label,
        fit.max_ctx / 1024
    );
    if !fit.model.repo.is_empty() {
        println!("  {} · {} · {}", fit.model.repo, fit.model.license, fit.model.modalities.join(", "));
    }
    let extra = if fit.status == "partial" { format!(", {:.1} GiB on the host", fit.host_mib / 1024.0) } else { String::new() };
    println!("  why: chat tier {}, {}{}", grade, fit.reason, extra);
    if !fit.model.evidence.is_empty() {
        println!("  measured: {}", fit.model.evidence);
    }
    if !fit.model.notes.is_empty() {
        println!("  note: {}", fit.model.notes);
    }
    if fit.status == "no" {
        println!("  warning: the arithmetic is tight; expect mmap/swap to carry it");
    }
    println!();
    println!("next: `flagtune install` downloads and tunes it, or open the app");
    0
}

// --------------------------------------------------------------------------
// install / library

struct InstallArgs {
    model: Option<String>,
    quant: Option<String>,
    context: i64,
    dir: Option<String>,
    preset: String,
    llama_bin: Option<String>,
    max_seconds: i64,
    no_tune: bool,
    dry_run: bool,
    yes: bool,
    vision: bool,
    repo: Option<String>,
    file: Vec<String>,
    vram_mib: i64,
    ram_mib: i64,
}

fn run_child(cmd: &[String]) -> i32 {
    match std::process::Command::new(&cmd[0]).args(&cmd[1..]).status() {
        Ok(s) => s.code().unwrap_or(1),
        Err(e) => err(format!("cannot run {}: {e}", cmd[0])),
    }
}

/// Prints download progress every 5% or 5 s per file.
fn download_printer(count: usize) -> impl FnMut(&RemoteFile, u64, u64) {
    let mut seen: Vec<(String, Instant, u64)> = Vec::new();
    move |remote: &RemoteFile, done: u64, total: u64| {
        let total = if total > 0 { total } else { remote.size };
        let idx = match seen.iter().position(|(p, _, _)| *p == remote.path) {
            Some(i) => i,
            None => {
                seen.push((remote.path.clone(), Instant::now() - std::time::Duration::from_secs(60), 0));
                seen.len() - 1
            }
        };
        let pct = (done * 100).checked_div(total).unwrap_or(0);
        let final_ = total > 0 && done >= total;
        let (_, last, next) = &mut seen[idx];
        if pct >= *next || last.elapsed().as_secs() >= 5 || final_ {
            println!(
                "  [{}/{}] {} {:>3}% {}/{}",
                idx + 1,
                count,
                remote.path,
                pct,
                install::human(done as f64),
                install::human(total as f64)
            );
            let _ = std::io::stdout().flush();
            *last = Instant::now();
            *next = (pct / 5 + 1) * 5;
        }
    }
}

fn install_cmd(a: InstallArgs) -> i32 {
    let models = match catalog::load(None) {
        Ok(m) => m,
        Err(e) => return err(format!("catalog: {e}")),
    };
    let (_, vram, ram, unified) = budget(a.vram_mib, a.ram_mib, false);
    let plan = match install::plan_install(
        &models,
        vram,
        ram,
        unified,
        a.model.as_deref(),
        a.quant.as_deref(),
        a.context,
        a.repo.as_deref(),
        Some(&a.preset),
    ) {
        Ok(p) => p,
        Err(e) => return err(format!("install: {e}")),
    };
    let files = match install::fetch_tree(&plan.repo)
        .and_then(|tree| install::pick_files(&tree, Some(&plan.quant), (!a.file.is_empty()).then_some(&a.file[..]), a.vision))
    {
        Ok(f) => f,
        Err(e) => return err(format!("install: {e}")),
    };
    let total: u64 = files.iter().map(|f| f.size).sum();
    let dest = library::catalog_dest(&models_dir(&a.dir), &plan.model.id, &plan.quant);
    let profile = dest.join("profile.json");
    let first = dest.join(&app::main_file(&files).path);
    let tcmd = app::tune_command(&plan.model.tune_args, &first, plan.context, &a.preset, a.max_seconds, a.llama_bin.as_deref(), &profile);
    println!("one model: {} · {}", plan.model.name, plan.quant);
    println!("repo:      {}", plan.repo);
    println!("files:     {} · {}", files.len(), install::human(total as f64));
    println!("dest:      {}", dest.display());
    println!("fit:       {} at {}K", plan.status(), plan.context / 1024);
    if a.dry_run {
        for f in &files {
            println!("  {}  {}", f.path, install::human(f.size as f64));
        }
        if !a.no_tune {
            println!("tune:      {}", tcmd.join(" "));
        }
        println!("dry run: nothing downloaded");
        return 0;
    }
    if !a.yes {
        match confirm(&format!("download {} to {}?", install::human(total as f64), dest.display())) {
            None => return err(format!("pass --yes to download {} non-interactively", install::human(total as f64))),
            Some(false) => {
                println!("cancelled");
                return 1;
            }
            Some(true) => {}
        }
    }
    let left = install::missing_bytes(&files, &dest);
    let free = paths::free_bytes(&dest);
    if left + (512 << 20) > free {
        return err(format!(
            "install: not enough disk at {}: {} still to download, {} free",
            dest.display(),
            install::human(left as f64),
            install::human(free as f64)
        ));
    }
    let _lock = match library::lock_dir(&dest) {
        Ok(l) => l,
        Err(e) => return err(format!("install: {e}")),
    };
    // The manifest goes first: an interrupted download shows up in `flagtune
    // list` as incomplete (and `flagtune remove` can delete it); running the
    // same command again resumes it.
    if let Err(e) = install::write_manifest(&dest, &plan, &files) {
        return err(format!("install: {e}"));
    }
    let mut progress = download_printer(files.len());
    let paths_ = match install::install_files(&plan.repo, &files, &dest, &mut progress, None) {
        Ok(p) => p,
        Err(e) => return err(format!("install: {e} (run the same command again to resume)")),
    };
    println!("downloaded {} file(s) to {}", paths_.len(), dest.display());
    if a.no_tune {
        println!("next: {}", tcmd.join(" "));
        return 0;
    }
    if let Err(e) = find_binary(a.llama_bin.as_deref(), "llama-bench") {
        println!("download complete; tune skipped: {e}");
        println!("next: {}", tcmd.join(" "));
        return 0;
    }
    println!("tuning ...");
    let code = run_child(&tcmd);
    if code == 0 {
        println!("profile: {}", profile.display());
    } else {
        eprintln!("tune exited {code}; the download is kept");
    }
    code
}

fn list(root: &Path, json_out: bool) -> i32 {
    let entries = library::installed_models(root);
    if json_out {
        println!("{}", serde_json::to_string_pretty(&entries).unwrap());
        return 0;
    }
    if entries.is_empty() {
        println!("nothing installed in {}", root.display());
        println!("  flagtune install          download the model picked for this machine");
        println!("  flagtune import FILE      bring your own GGUF (linked in place, nothing copied)");
        return 0;
    }
    println!("{:<28} {:<9} {:>6} {:>9} {:>8}  source", "id", "quant", "ctx", "decode", "size");
    for m in &entries {
        let ctx = if m.i("context") > 0 { format!("{}K", m.i("context") / 1024) } else { "-".into() };
        let tg = if m.f("decode_tok_s") > 0.0 {
            format!("{:.1} t/s", m.f("decode_tok_s"))
        } else if m.b("complete") {
            "untuned".into()
        } else {
            "-".into()
        };
        let mut src = if m.b("linked") { "linked".to_string() } else { m.s("source") };
        if !m.b("complete") {
            src.push_str(" (incomplete)");
        }
        let id: String = m.s("id").chars().take(28).collect();
        let q = m.opt("quant").filter(|q| !q.is_empty()).unwrap_or_else(|| "-".into());
        let q: String = q.chars().take(9).collect();
        println!("{:<28} {:<9} {:>6} {:>9} {:>8}  {}", id, q, ctx, tg, install::human(m.i("bytes_total") as f64), src);
    }
    0
}

struct ImportArgs {
    source: String,
    copy: bool,
    name: String,
    profile: Option<String>,
    quant: Option<String>,
    file: Vec<String>,
    vision: bool,
    tune: bool,
    preset: String,
    max_seconds: i64,
    llama_bin: Option<String>,
    root: PathBuf,
    yes: bool,
}

fn import(a: ImportArgs) -> i32 {
    let src = a.source.clone();
    let hf = src.starts_with("hf:")
        || src.starts_with("https://huggingface.co/")
        || (!paths::expand_user(&src).exists() && app::repo_re().is_match(src.trim_matches('/')));
    if hf {
        return import_hf(&a);
    }
    let res = if a.copy {
        let mut last = Instant::now() - std::time::Duration::from_secs(60);
        let mut progress = |done: u64, total: u64, name: &str| {
            if last.elapsed().as_secs() >= 2 || done >= total {
                last = Instant::now();
                println!("  {} {:>3}% {}/{}", name, done * 100 / total.max(1), install::human(done as f64), install::human(total as f64));
            }
        };
        library::copy_in(&a.root, &src, &a.name, &mut progress, None)
    } else {
        library::register_local(&a.root, &src, &a.name, a.profile.as_deref())
    };
    let entry = match res {
        Ok(e) => e,
        Err(e) => return err(format!("import: {e}")),
    };
    println!("{} {} as {}", if a.copy { "copied" } else { "linked" }, entry.s("model_path"), entry.s("id"));
    if !a.copy {
        println!("the file stays where it is; `flagtune remove {}` only forgets it", entry.s("id"));
    }
    after_import(&a, &entry)
}

fn import_hf(a: &ImportArgs) -> i32 {
    let repo = match app::normalize_repo(&a.source) {
        Ok(r) => r,
        Err(e) => return err(format!("import: {e}")),
    };
    let tree = match install::fetch_tree(&repo) {
        Ok(t) => t,
        Err(e) => return err(format!("import: {e}")),
    };
    if a.quant.is_none() && a.file.is_empty() {
        println!("{repo} has these GGUF choices; pass --quant or --file:");
        for g in library::hf_groups(&tree)["groups"].as_array().cloned().unwrap_or_default() {
            println!(
                "  {:<12} {:>9}  {}",
                g.s("quant"),
                install::human(g["size"].as_f64().unwrap_or(0.0)),
                g.list("files").first().cloned().unwrap_or_default()
            );
        }
        return 2;
    }
    let files = match install::pick_files(&tree, a.quant.as_deref(), (!a.file.is_empty()).then_some(&a.file[..]), a.vision) {
        Ok(f) => f,
        Err(e) => return err(format!("import: {e}")),
    };
    let main = files.iter().find(|f| !f.path.to_lowercase().contains("mmproj")).unwrap_or(&files[0]);
    let paths_v: Vec<String> = files.iter().map(|f| f.path.clone()).collect();
    let prev = library::hf_entry_for(&a.root, &repo, &paths_v);
    let quant = library::guess_quant(&main.path);
    let short = repo.rsplit('/').next().unwrap_or(&repo).replace("-GGUF", "").replace("-gguf", "");
    let base = if quant.is_empty() { short } else { format!("{short}-{quant}") };
    let ident = prev.map(|p| p.s("id")).unwrap_or_else(|| library::unique_id(&a.root, &base));
    let dest = a.root.join(&ident);
    let total: u64 = files.iter().map(|f| f.size).sum();
    println!("repo:  {repo}\nfiles: {}\nsize:  {}\ndest:  {}", paths_v.join(", "), install::human(total as f64), dest.display());
    if !a.yes {
        match confirm("download?") {
            None => return err("pass --yes to download non-interactively"),
            Some(false) => {
                println!("cancelled");
                return 1;
            }
            Some(true) => {}
        }
    }
    let _lock = match library::lock_dir(&dest) {
        Ok(l) => l,
        Err(e) => return err(format!("import: {e}")),
    };
    if let Err(e) = library::write_hf_manifest(&dest, &ident, &repo, &files, &a.name) {
        return err(format!("import: {e}"));
    }
    let mut progress = download_printer(files.len());
    if let Err(e) = install::install_files(&repo, &files, &dest, &mut progress, None) {
        return err(format!("import: {e} (run again to resume)"));
    }
    let _ = library::write_hf_manifest(&dest, &ident, &repo, &files, &a.name);
    let Some(entry) = library::find(&a.root, &ident) else { return err("import: the download vanished") };
    println!("downloaded {repo} as {ident}");
    after_import(a, &entry)
}

fn after_import(a: &ImportArgs, entry: &Value) -> i32 {
    if !a.tune {
        println!("next:  flagtune tune {id}    (measure flags)   or   flagtune serve {id}", id = entry.s("id"));
        return 0;
    }
    let cmd = app::tune_command(
        &[],
        Path::new(&entry.s("model_path")),
        0,
        &a.preset,
        a.max_seconds,
        a.llama_bin.as_deref(),
        &Path::new(&entry.s("dir")).join("profile.json"),
    );
    println!("tuning ...");
    run_child(&cmd)
}

fn export(id: &str, dest: Option<String>, move_: bool, print: Option<String>, llama_bin: Option<String>, root: &Path) -> i32 {
    let Some(entry) = library::find(root, id).filter(|e| e.opt("model_path").is_some()) else {
        return err(format!("export: {id} is not installed (see `flagtune list`)"));
    };
    let server = find_binary(llama_bin.as_deref(), "llama-server")
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_else(|_| "llama-server".into());
    if let Some(p) = print {
        let text = match p.as_str() {
            "command" => library::shell_command(&entry, &server, "127.0.0.1", 8080) + "\n",
            "script" => library::run_script(&entry, false),
            "modelfile" => library::modelfile(&entry, false),
            _ => library::llama_swap(&entry, &server),
        };
        print!("{text}");
        return 0;
    }
    let Some(dest) = dest else {
        return err("export: pass a destination folder, or --print command|script|modelfile|llama-swap");
    };
    let dest = paths::absolute(&paths::expand_user(&dest));
    let mut last = Instant::now() - std::time::Duration::from_secs(60);
    let mut progress = |done: u64, total: u64, name: &str| {
        if last.elapsed().as_secs() >= 2 || done >= total {
            last = Instant::now();
            println!("  {} {:>3}%", name, done * 100 / total.max(1));
        }
    };
    let out = match library::export_bundle(&entry, &dest, move_, Some(root), &mut progress, None) {
        Ok(o) => o,
        Err(e) => return err(format!("export: {e}")),
    };
    let moved = move_ && !entry.b("linked");
    println!("{} to {}", if moved { "moved" } else { "copied" }, out.display());
    println!("run it:   {o}/run.sh        ollama: ollama create {} -f {o}/Modelfile", entry.s("id"), o = out.display());
    if moved {
        println!("it left the library; `flagtune import {}` brings it back", out.display());
    }
    0
}

fn clean_cmd(llama: bool, pi: bool, dry_run: bool, yes: bool) -> i32 {
    // Neither flag: both kinds.
    let (llama, pi) = if !llama && !pi { (true, true) } else { (llama, pi) };
    let state = crate::paths::state_dir();
    let models = crate::paths::models_dir();
    if !state.is_dir() {
        println!("nothing to clean: {} does not exist", state.display());
        return 0;
    }
    let targets = match crate::clean::plan(&state, llama, pi, &models) {
        Ok(t) => t,
        Err(e) => return err(format!("clean: {e}")),
    };
    if targets.is_empty() {
        println!("nothing to clean in {}", state.display());
        return 0;
    }
    let total: u64 = targets.iter().map(|t| t.bytes).sum();
    println!("{}", if dry_run { "would delete:" } else { "will delete:" });
    for t in &targets {
        println!("  {:>9}  {}  ({})", install::human(t.bytes as f64), t.path.display(), t.what);
    }
    println!("  {:>9}  total; models, settings and logs are not touched", install::human(total as f64));
    if dry_run {
        return 0;
    }
    if !yes {
        match confirm("delete these?") {
            None => return err("pass --yes to delete them"),
            Some(false) => {
                println!("cancelled");
                return 1;
            }
            Some(true) => {}
        }
    }
    let stale = crate::clean::stale_settings(&crate::settings::load(), &targets);
    match crate::clean::run(&state, &models, &targets) {
        Ok(freed) => {
            if !stale.is_empty() {
                let clear: serde_json::Map<String, Value> = stale.iter().map(|k| (k.clone(), Value::Null)).collect();
                match crate::settings::save(&clear) {
                    Ok(()) => println!("cleared setting {} (it pointed into a deleted build)", stale.join(", ")),
                    Err(e) => eprintln!("flagtune: could not clear setting {}: {e}", stale.join(", ")),
                }
            }
            println!("freed {}; `flagtune llama` installs llama.cpp again when needed", install::human(freed as f64));
            0
        }
        Err(e) => err(format!("clean: {e}")),
    }
}

fn remove(id: &str, yes: bool, root: &Path) -> i32 {
    let Some(entry) = library::find(root, id) else {
        return err(format!("remove: {id} is not installed"));
    };
    let what = if entry.b("linked") {
        format!("forget {id} (the linked files stay where they are)")
    } else {
        format!("delete {id} and {} of weights", install::human(entry.i("bytes_total") as f64))
    };
    if !yes {
        match confirm(&format!("{what}?")) {
            None => return err(format!("pass --yes to {what}")),
            Some(false) => {
                println!("cancelled");
                return 1;
            }
            Some(true) => {}
        }
    }
    match library::remove(root, id) {
        Ok(r) => {
            println!("removed {}, freed {}", r.s("id"), install::human(r["freed_bytes"].as_f64().unwrap_or(0.0)));
            for p in r.list("kept") {
                println!("kept    {p}");
            }
            0
        }
        Err(e) => err(format!("remove: {e}")),
    }
}

fn connect(url: &str, format: &str, model: Option<String>, key: &str, key_required: bool, dir: &Option<String>) -> i32 {
    let mut url = url.trim_end_matches('/').to_string();
    if url.ends_with("/v1") {
        url.truncate(url.len() - 3);
    }
    let mut call = ureq::get(&format!("{url}/v1/models")).timeout(std::time::Duration::from_secs(3));
    if !key.is_empty() {
        call = call.set("Authorization", &format!("Bearer {key}"));
    }
    let fetched: Option<Vec<Value>> = call.call().ok().and_then(|r| r.into_json::<Value>().ok()).map(|v| {
        v["data"]
            .as_array()
            .cloned()
            .unwrap_or_default()
            .iter()
            .map(|m| json!({"id": m["id"], "name": m.opt("name").unwrap_or_else(|| m.s("id"))}))
            .collect()
    });
    let reachable = fetched.is_some();
    let mut models = fetched.unwrap_or_else(|| {
        library::installed_models(&models_dir(dir))
            .into_iter()
            .filter(|m| m.b("complete"))
            .map(|m| json!({"id": m["id"], "name": m["name"]}))
            .collect()
    });
    if let Some(first) = &model {
        models.sort_by_key(|m| m.s("id") != *first);
    }
    let snippets = library::connect_snippets(&url, &models, !key.is_empty() || key_required);
    if !reachable {
        eprintln!("# {url} is not answering; start it with: flagtune serve");
    }
    for s in snippets {
        if format != "all" && s.s("id") != format {
            continue;
        }
        if format == "all" {
            println!("# {}", s.s("title"));
        }
        print!("{}", s.s("text"));
        if format == "all" {
            println!();
        }
    }
    0
}

fn llama_cmd(tag: Option<&str>, backend: Option<&str>, dry_run: bool, yes: bool) -> i32 {
    let hw = detect(0, None);
    let plan = match crate::llama::plan(&hw, tag, backend) {
        Ok(p) => p,
        Err(e) => return err(format!("llama: {e}")),
    };
    let total = plan.download_bytes();
    println!("llama.cpp {} · {}", plan.tag, plan.label());
    for f in &plan.files {
        println!("  {}  {}", f.path, install::human(f.size as f64));
    }
    println!("dest:     {}", plan.dir.display());
    if plan.present {
        println!("already installed");
    } else if dry_run {
        println!("dry run: nothing downloaded");
        return 0;
    } else if !yes {
        match confirm(&format!("download {}?", install::human(total as f64))) {
            None => return err(format!("pass --yes to download {} non-interactively", install::human(total as f64))),
            Some(false) => {
                println!("cancelled");
                return 1;
            }
            Some(true) => {}
        }
    }
    let mut progress = download_printer(plan.files.len());
    let mut on_stage = |s: &str| println!("{}", if s == "extracting" { "unpacking ..." } else { "checking the GPU ..." });
    let dir = match crate::llama::install(&plan, &mut progress, &mut on_stage, None) {
        Ok(d) => d,
        Err(e) => return err(format!("llama: {e}")),
    };
    if let Ok(devices) = crate::llama::verify(&dir, &plan.variant) {
        for line in devices.lines().filter(|l| !l.trim().is_empty()) {
            println!("  {line}");
        }
    }
    let mut update = serde_json::Map::new();
    update.insert("llama_bin".into(), json!(dir.to_string_lossy()));
    if let Err(e) = crate::settings::save(&update) {
        return err(format!("llama: cannot save settings: {e}"));
    }
    println!("ready:    {} (flagtune uses it from now on; --llama-bin still wins)", dir.display());
    0
}
