//! Exercise the shipped binary and web API without a GPU or external service.
#![cfg(unix)]

use serde_json::{json, Value};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::time::{Duration, Instant};
use tempfile::TempDir;

struct Fixture {
    root: TempDir,
}

impl Fixture {
    fn new() -> Self {
        let root = tempfile::tempdir().unwrap();
        let f = Self { root };
        f.script("nvidia-smi", "echo 'Fixture GPU, 8192, 8192, 8.6, 570.00'");
        f.script(
            "llama-bench",
            r#"if [ "$1" = "--help" ]; then echo '-o, json -ctk -ctv -fa --no-warmup'; exit 0; fi
echo '[{"n_prompt":512,"n_gen":0,"avg_ts":400,"stddev_ts":1},{"n_prompt":0,"n_gen":32,"avg_ts":35,"stddev_ts":0.2}]'"#,
        );
        f.script("llama-server", "echo 'fixture deliberately refuses to load' >&2; exit 1");
        f
    }

    fn dir(&self) -> &Path {
        self.root.path()
    }

    fn script(&self, name: &str, body: &str) {
        let file = self.dir().join(name);
        fs::write(&file, format!("#!/bin/sh\n{body}\n")).unwrap();
        fs::set_permissions(file, fs::Permissions::from_mode(0o755)).unwrap();
    }

    fn model(&self) -> PathBuf {
        fn string(out: &mut Vec<u8>, value: &str) {
            out.extend((value.len() as u64).to_le_bytes());
            out.extend(value.as_bytes());
        }
        let values: [(&str, u32); 7] = [
            ("llama.block_count", 24),
            ("llama.context_length", 32768),
            ("llama.embedding_length", 2048),
            ("llama.attention.head_count", 16),
            ("llama.attention.head_count_kv", 4),
            ("llama.attention.key_length", 128),
            ("llama.attention.value_length", 128),
        ];
        let mut header = b"GGUF".to_vec();
        header.extend(3u32.to_le_bytes());
        header.extend(0u64.to_le_bytes()); // no actual weights
        header.extend((values.len() as u64 + 1).to_le_bytes());
        string(&mut header, "general.architecture");
        header.extend(8u32.to_le_bytes());
        string(&mut header, "llama");
        for (key, value) in values {
            string(&mut header, key);
            header.extend(4u32.to_le_bytes());
            header.extend(value.to_le_bytes());
        }
        let path = self.dir().join("fixture.gguf");
        let mut file = fs::File::create(&path).unwrap();
        file.write_all(&header).unwrap();
        file.set_len(1 << 30).unwrap(); // sparse file: realistic weight size for the planner
        path
    }

    fn command(&self) -> Command {
        let mut c = Command::new(env!("CARGO_BIN_EXE_flagtune"));
        let path = std::env::var_os("PATH").unwrap_or_default();
        let path = std::env::join_paths(std::iter::once(self.dir().to_path_buf()).chain(std::env::split_paths(&path))).unwrap();
        c.env("PATH", path)
            .env("FLAGTUNE_STATE", self.dir().join("state"))
            .env("FLAGTUNE_MODELS", self.dir().join("models"))
            .env_remove("FLAGTUNE_API_KEY")
            .env_remove("FLAGTUNE_CATALOG")
            .env_remove("FLAGTUNE_TIERS")
            .env_remove("FLAGTUNE_CHILD");
        for name in ["HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"] {
            c.env_remove(name);
        }
        c
    }

    fn ui(&self, hf_endpoint: Option<&str>) -> Ui {
        let reservation = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = reservation.local_addr().unwrap().port();
        drop(reservation);
        let mut cli = self.command();
        cli.args(["ui", "--port", &port.to_string(), "--vram-mib", "32768", "--ram-mib", "65536", "--max-seconds", "45"]);
        cli.arg("--llama-bin").arg(self.dir());
        if let Some(endpoint) = hf_endpoint {
            cli.env("HF_ENDPOINT", endpoint);
        }
        let child = cli.stdout(Stdio::null()).stderr(Stdio::null()).spawn().unwrap();
        let ui = Ui {
            base: format!("http://127.0.0.1:{port}"),
            run: child,
            client: ureq::AgentBuilder::new().timeout(Duration::from_secs(2)).try_proxy_from_env(false).build(),
        };
        let deadline = Instant::now() + Duration::from_secs(10);
        while ui.client.get(&format!("{}/health", ui.base)).call().is_err() {
            assert!(Instant::now() < deadline, "flagtune ui never opened");
            std::thread::sleep(Duration::from_millis(30));
        }
        ui
    }
}

struct Ui {
    base: String,
    run: Child,
    client: ureq::Agent,
}

impl Ui {
    fn get(&self, path: &str) -> Value {
        self.client.get(&format!("{}{path}", self.base)).call().unwrap().into_json().unwrap()
    }

    fn job(&self, path: &str, body: Value) -> Value {
        let reply: Value =
            self.client.post(&format!("{}{path}", self.base)).set("Origin", &self.base).send_json(body).unwrap().into_json().unwrap();
        let events = reply["events"].as_str().unwrap();
        let response = self.client.get(&format!("{}{events}", self.base)).timeout(Duration::from_secs(15)).call().unwrap();
        assert!(response.header("Content-Type").unwrap().starts_with("text/event-stream"));
        let mut last = None;
        for line in BufReader::new(response.into_reader()).lines() {
            let line = line.unwrap();
            if let Some(data) = line.strip_prefix("data: ") {
                let job: Value = serde_json::from_str(data).unwrap();
                if job.get("stage").is_some() {
                    last = Some(job);
                }
            } else if line == "event: end" {
                return last.expect("terminal SSE snapshot");
            }
        }
        panic!("job SSE closed before end: {last:?}");
    }
}

impl Drop for Ui {
    fn drop(&mut self) {
        let _ = self.run.kill();
        let _ = self.run.wait();
    }
}

fn checked(output: Output) -> String {
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    String::from_utf8(output.stdout).unwrap()
}

#[test]
fn failed_load_is_not_a_success_and_preserves_the_existing_profile() {
    let f = Fixture::new();
    let model = f.model();
    let old = f.dir().join("profile.json");
    fs::write(&old, "{\"previous\":true}").unwrap();
    let out = f
        .command()
        .arg("tune")
        .arg(model)
        .arg("--llama-bin")
        .arg(f.dir())
        .args(["--context", "8192", "--max-seconds", "45", "--max-candidates", "1", "--no-spec"])
        .arg("--json")
        .arg(&old)
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(4));
    let human = String::from_utf8(out.stdout).unwrap();
    assert!(human.contains("context  NOT validated"), "{human}");
    assert!(!human.contains("run it:"), "{human}");
    assert!(!human.contains("@flagtune-tune-v1"), "{human}");
    assert_eq!(fs::read_to_string(old).unwrap(), "{\"previous\":true}");
}

#[test]
fn web_retune_streams_measurements_but_does_not_promote_a_failed_load() {
    let f = Fixture::new();
    let model = f.model();
    checked(f.command().arg("import").arg(&model).args(["--name", "Fixture"]).output().unwrap());
    let ui = f.ui(None);
    let state = ui.get("/api/state");
    let installed = &state["installed"][0];
    let id = installed["id"].as_str().unwrap();
    let directory = PathBuf::from(installed["dir"].as_str().unwrap());
    let previous = directory.join("profile.json");
    fs::write(&previous, "{\"previous\":true}").unwrap();
    let job = ui.job(&format!("/api/models/{id}/tune"), json!({"preset":"fastest","start":true}));
    assert_eq!(job["stage"], "error", "{job}");
    assert!(job["error"].as_str().unwrap().contains("could not load"), "{job}");
    assert_eq!(job["tune"]["phase"], "report", "{job}");
    assert_eq!(job["tune"]["best"]["tg"], 35.0, "{job}");
    assert_eq!(job["tune"]["best"]["final"], true, "{job}");
    assert_eq!(job["tune"]["validated"], false, "{job}");
    assert!(!job["log_tail"].to_string().contains("@flagtune-tune-v1"), "{job}");
    assert_eq!(fs::read_to_string(previous).unwrap(), "{\"previous\":true}");
    assert!(!directory.join("profile.new.json").exists());
    assert_ne!(ui.get("/health")["backend"], "running");
}

#[test]
fn install_preview_uses_the_same_preset_in_cli_and_web() {
    let f = Fixture::new();
    let mirror = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let endpoint = format!("http://{}", mirror.local_addr().unwrap());
    std::thread::spawn(move || {
        let payload = json!([{"type":"file","path":"Qwen4-35B-A3B-UD-IQ4_XS.gguf","size":32_040_000_000u64}]).to_string();
        for mut connection in mirror.incoming().take(3).map(Result::unwrap) {
            connection.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
            let mut received = Vec::new();
            let mut bytes = [0; 512];
            while !received.windows(4).any(|b| b == b"\r\n\r\n") {
                let n = connection.read(&mut bytes).unwrap();
                if n == 0 {
                    break;
                }
                received.extend_from_slice(&bytes[..n]);
            }
            assert!(String::from_utf8_lossy(&received).starts_with("GET /api/models/unsloth/Qwen4-35B-A3B-GGUF/tree/main"));
            write!(
                connection,
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                payload.len()
            )
            .unwrap();
        }
    });
    let model = "qwen4-35b-a3b";
    let quant = "UD-IQ4_XS";
    let cli = checked(
        f.command()
            .env("HF_ENDPOINT", &endpoint)
            .args([
                "install",
                "--dry-run",
                "--model",
                model,
                "--quant",
                quant,
                "--preset",
                "fastest",
                "--vram-mib",
                "32768",
                "--ram-mib",
                "65536",
            ])
            .output()
            .unwrap(),
    );
    assert!(cli.contains("--context 8192"), "{cli}");
    let ui = f.ui(Some(&endpoint));
    let browse = ui.get("/api/models");
    let listing = browse["models"].as_array().unwrap().iter().find(|m| m["id"] == model).unwrap();
    assert_eq!(listing["preset_contexts"]["fastest"], 8192);
    let mut body = json!({"model":model, "quant":quant, "dry_run":true, "preset":"fastest"});
    let job = ui.job("/api/install", body.clone());
    assert_eq!(job["stage"], "done", "{job}");
    assert_eq!(job["model"]["context"], 8192, "{job}");
    body["context"] = json!(12288);
    let job = ui.job("/api/install", body);
    assert_eq!(job["stage"], "done", "{job}");
    assert_eq!(job["model"]["context"], 12288, "{job}");
}
