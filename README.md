<p align="center">
  <img src="docs/hero.jpg" alt="flagtune on a computer and on a phone: a chat with everyday tools such as Translate, Fix my writing and Summarize" width="860">
</p>

<h1 align="center">flagtune</h1>

<p align="center"><b>English</b> · <a href="README.pt-BR.md">Português</a></p>

<p align="center">
  <b>A private AI for everyday things, on your own computer.</b><br>
  Chat, translate, fix your writing, summarize, read photos, work on documents. On your phone too.
</p>

<p align="center">
  <a href="https://github.com/GotinhaAzul/flagtune/actions/workflows/ci.yml"><img src="https://github.com/GotinhaAzul/flagtune/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="License: MIT"></a>
  <a href="https://github.com/GotinhaAzul/flagtune/releases/latest"><img src="https://img.shields.io/github/v/release/GotinhaAzul/flagtune" alt="Latest release"></a>
  <img src="https://img.shields.io/badge/platform-linux%20%7C%20windows%20%7C%20macos-blue.svg" alt="Linux, Windows, macOS">
  <a href="#contributing"><img src="https://img.shields.io/badge/PRs-welcome-brightgreen.svg" alt="PRs welcome"></a>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#let-your-agent-set-it-up">Let your agent set it up</a> ·
  <a href="#web-app">Web app</a> ·
  <a href="#documentation">Docs</a>
</p>

**What you can do with it**

- **Chat** with a history you can search, attach photos, PDFs, Word files and
  text, edit a question, retry an answer or have it read aloud.
- **Tools** for the small daily jobs: translate, fix your writing (and see what
  changed), summarize long texts, write a reply, explain something, read a photo.
- **Work** on PDFs, Word documents, spreadsheets and designs.
- **On your phone**: the [Android app](docs/android.md) runs the model on the
  phone itself, offline. Or scan a code, on any phone, and flagtune opens in the
  browser while the AI keeps running on your computer. No account, no cloud.

flagtune takes a machine from nothing to a working local model. It reads the
hardware, chooses the best model and quant that actually fit, downloads that one
GGUF, finds the fastest llama.cpp flags for it, and serves a chat with an
OpenAI-compatible endpoint. No cloud, no telemetry, no config file: a native
desktop app for Linux, Windows and macOS, written in Rust, that is also a
single-binary command line.

The tuning engine is what makes the shortcut honest. "Best llama.cpp flags" from
a blog post were measured on a different card, driver and model file, so they do
not transfer; flagtune reads the model's own header, screens a handful of
configurations, confirms the two best, and stops when further candidates stop
paying for themselves. Every tune ends with a measured, ready-to-run command:

```
$ flagtune tune model.gguf --llama-bin build/bin --preset balanced
best     ngl=43 ub=1024 kv=q8_0 fa=on
         decode 54.6 ± 0.9 tok/s   prefill 815 tok/s
         runner-up within 2.8% — plateau
         stopped: plateau · 96s · 6 screened, 2 confirmed
context  32768 validated in 6.4s, 1462 MiB VRAM free after load (target 512)

run it:
  llama-server -m model.gguf -c 32768 -ngl 43 -t 6 -b 1024 -ub 1024 -ctk q8_0 -ctv q8_0 -fa on
```

No runtime, no service. It reads a model file and runs the llama.cpp binary you
point it at.

## Why it exists

- **One path from nothing to chat.** Detect the hardware, pick the one model
  that fits (not the biggest that loads), download that single GGUF, tune it,
  serve it with a chat page.
- **Your machine decides.** The GGUF header gives layers, KV heads, expert
  counts and context, so most of the flag space is arithmetic before anything
  loads; a short measured search settles the rest.
- **A small search, not a sweep.** One short screen (the prompt as long as the
  largest ubatch, so ubatch is actually measured), threads refined only when the
  CPU computes, a confirmation of the top two, and a plateau stop; then n-gram /
  MTP speculation is timed on a code edit and on prose and kept only when it
  pays. A tune takes minutes, not
  hours.
- **Placement is probed, not predicted.** For a MoE that does not fit, flagtune
  loads `llama-server` at the target context for a few `(ncmoe, ubatch)` pairs
  and keeps the lowest expert offload that actually allocates.
- **Quality is a gate.** A preset fixes the KV type, context and VRAM headroom;
  the search cannot win by degrading the model past what you allowed. Weights
  are never modified or re-quantized.
- **Nothing locked in.** Any model exports as weights + `run.sh` + `Modelfile`,
  and the chat is a plain OpenAI-compatible `/v1`.

## Quick start

**Download the app** for your system from the
[latest release](https://github.com/GotinhaAzul/flagtune/releases/latest):

| System | File |
|---|---|
| Windows 10/11 | `flagtune_*_x64-setup.exe` (or the `.msi`) |
| macOS, Apple Silicon / Intel | `flagtune_*_aarch64.dmg` / `flagtune_*_x64.dmg` |
| Ubuntu, Debian | `flagtune_*_amd64.deb` |
| Fedora, openSUSE | `flagtune-*.x86_64.rpm` |
| Any Linux | `flagtune_*_amd64.AppImage` |
| Android 10 or later, 6 GB of RAM or more | [built from source](docs/android.md) for now |
| A Linux server without a desktop | `flagtune-cli-*-linux-*.tar.gz` |

flagtune installs [llama.cpp](https://github.com/ggml-org/llama.cpp) for you during
onboarding: it picks the official build for your GPU (CUDA with its runtime for
NVIDIA, Vulkan for AMD and Intel, Metal on a Mac, CPU otherwise), checks its
SHA-256, unpacks it into flagtune's data folder and confirms it sees the GPU before
the model download starts. Already have llama.cpp? flagtune finds it on `PATH` or in
`LLAMA_BIN`, or you can pick its folder in the app.

Open flagtune. It checks the hardware, recommends one model, shows the size before
downloading, tunes it with live progress, and ends in a chat. The builds are not
code-signed yet: on Windows choose *More info → Run anyway*; on macOS right-click
the app and choose *Open* the first time.

The app is also the command line. Run without arguments it opens the window; with
a subcommand it is the CLI (on macOS the binary is
`/Applications/flagtune.app/Contents/MacOS/flagtune`):

```bash
flagtune llama                    # install the llama.cpp build for this GPU
flagtune pick                     # what should this machine run?
flagtune install                  # download + tune the pick
flagtune serve                    # chat + OpenAI-compatible /v1
flagtune ui --host 0.0.0.0        # the app in a browser; prints a pairing link for other devices
flagtune clean --llama            # delete the downloaded llama.cpp builds (~1 GB each)
```

Already have weights? `flagtune tune model.gguf --llama-bin DIR` tunes them in
place; `doctor` prints the hardware, and `tune --dry-run` prints the plan and the
exact commands without loading anything.

### Build from source

You need Rust 1.92+. The desktop build also needs the system WebView headers on
Linux (`libwebkit2gtk-4.1-dev`; on Windows and macOS the WebView ships with the
OS).

```bash
git clone https://github.com/GotinhaAzul/flagtune.git
cd flagtune
cargo run --release                              # the desktop app
cargo run --release -- doctor                    # the CLI
cargo build --release --no-default-features      # CLI + browser UI only, no WebView needed
```

To build an installer with the native Totality companion, use the
[Tauri CLI](https://v2.tauri.app/reference/cli/) and stage the sidecar first
(from Git Bash on Windows):

```bash
npm install -g @tauri-apps/cli@2
bash scripts/package-totality.sh
tauri build --config tauri.release.conf.json
```

The standard Cargo commands above do not build Totality. For a source build
of Flagtune, set `FLAGTUNE_TOTALITY` to the absolute path of the staged binary
in `binaries/` to try Agent mode.

## The one-click path

`pick` reads a curated quality ladder (`catalog/tiers.json`) with three tables —
RAM only, VRAM, and RAM + VRAM — and returns exactly one model and quant.
`install` is the whole path: pick, download that one GGUF, tune it, and write a
profile.

```bash
flagtune pick                     # what should this machine run?
flagtune install                  # download + tune the pick
flagtune serve                    # llama-server + chat + OpenAI-compatible /v1
flagtune ui --port 8090           # the same path as a local web app
```

Already have weights? `flagtune local ~/Downloads/model.gguf` tunes them in
place. Any GGUF can be linked, copied or pulled from Hugging Face with
`flagtune import`, and exported back out with `flagtune export` — the bundle
runs without flagtune. Details: [docs/usage.md](docs/usage.md),
[docs/library.md](docs/library.md).

`serve` and `ui` expose the running model on an OpenAI-compatible endpoint, so
any harness that speaks `/v1` can use it:
[docs/gateway.md](docs/gateway.md).

## Presets

The preset fixes what may be traded away.

| preset | KV cache | context | VRAM headroom | optimizes |
|---|---|---|---|---|
| `fastest` | q8_0 or q4_0 | 8K | 256 MiB | decode, 80/20 |
| `balanced` | q8_0 | aim for 64K, step down to fit | 512 MiB | decode and prefill equally |
| `quality` | q8_0 | largest that fits (128K for a host-expert MoE) | 1 GiB | prefill, 70/30 |

More on the trade-offs: [docs/usage.md#presets](docs/usage.md#presets).

## Web app

The desktop window and `flagtune ui` show the same local page (English or Brazilian Portuguese,
phone-friendly, no build step, no CDN) with **Chat**, **Tools**, **Work** and
**Models**, after a four-step first run. Before any install or tune, one screen
asks how the model should run: **Speed**, **Balanced** or **Quality**,
with the context each one gives. The chat has an **Agent** switch: a
[Totality](https://github.com/GotinhaAzul/Totality) agent that uses the running
model to read and edit files in one folder, without shell commands or network
tools. The OpenAI-compatible endpoint and harness snippets are under
**Use in other apps**. The desktop window talks to a server bound to
`127.0.0.1`.

**On your phone:** open **Use on your phone**, turn it on and scan the code.
Each device pairs once and can be removed at any time. On a machine without a
screen, `flagtune ui --host tailscale` prints a pairing link in the terminal. On
your own network the connection is plain HTTP; use Tailscale for an encrypted
one, also away from home. Agent mode works only on the computer itself.

Onboarding, agent mode, API and the model sheet: [docs/web-ui.md](docs/web-ui.md).

**Optional web search (beta):** In local plain Chat, turn on **Web search** for the next message. It uses [DuckDuckGo HTML](https://duckduckgo.com/duckduckgo-help-pages/features/non-javascript), free and without an account or API key. Only that message is sent to DuckDuckGo; chat history and local files stay local. The local model answers from short excerpts, and the toggle resets after sending. If search is blocked, you'll get a link to continue in your browser; there is no automatic fallback to another provider. Web search is not available in Agent, Work, the OpenAI-compatible API, or on devices that are not paired.

## Work with documents

Open **Work** and choose a folder. Ask about PDFs or XLSX workbooks with
`@file` mentions. Annotate, rotate, move, or remove PDF pages, or select cells
and edit values and basic formulas in a workbook. On browsers with writing
permissions, save to the original and undo the last save. Other browsers
download a copy. [Details and limits](docs/work.md).

## Let your agent set it up

Paste this into a coding agent with shell access:

```text
Set up flagtune on this machine:
1. Download the right flagtune build from
   https://github.com/GotinhaAzul/flagtune/releases/latest (the CLI tarball on
   a machine without a desktop), or build it with `cargo build --release`.
2. Run `flagtune llama --dry-run`, show me which llama.cpp build it picked, then
   `flagtune llama --yes` (or point LLAMA_BIN at an existing build).
3. Run `flagtune doctor` and fix what it reports.
4. Run `flagtune pick` and tell me which model it recommends, but do not
   download anything yet.

Never read ~/.ssh, .env files or credential stores, and stop before any
download larger than 1 GB until I approve it.
```

## How it works

1. **Read the header.** Parse the GGUF metadata and the tensor table — including
   looped architectures and lazy tensors — and compute what fits where.
2. **Plan a dozen candidates.** Build `-ngl` / `-ncmoe` / `-ubatch` / KV ladders
   from the preset, and probe the load frontier when arithmetic cannot decide.
3. **Screen, then confirm.** Rank everyone cheaply, re-measure the top two with
   repetitions, stop on a plateau, then prove the winner loads at the target
   context.

The long version, including the measurements behind the rules:
[docs/usage.md](docs/usage.md).

## Status

0.4.0 — the first public release: a native desktop app (Rust +
[Tauri](https://tauri.app)) and a single-binary CLI, with an English interface, a
Pi agent mode in the chat, and a catalog checked against Hugging Face. The tuner
adapts its search to the model (ubatch measured with a long enough prompt, f16 KV
when it fits, threads when the CPU computes) and times n-gram / MTP speculative
decoding on real requests; the recommender treats RAM offload as a real option
for MoE and dense models. Failure paths are hardened: resumable downloads that
verify every file, a folder per quant, cancel and shutdown that leave nothing
running, and `flagtune clean` for downloaded runtimes.

On the current branch, Totality replaces Pi in Agent mode. Desktop release
installers and Linux CLI archives bundle it next to the app, separately from
llama.cpp and the model.

Early software: the API and the catalog format may change between releases. CI
runs lint, an MSRV check and the tests on Linux and Windows; the release workflow
also builds macOS, but macOS runners have not been available to this repository,
so those installer builds are not verified yet.

Known limits: llama.cpp only (other engines are ranked, not tuned); single GPU; no
separate draft-model tuning (n-gram and built-in MTP are tuned); the tier ladder and speed claims were measured on one
reference machine (RTX 5060 Ti 16 GB, 32 GB RAM); iPhones use the computer's
model through the browser, only Android has an app that runs one. The list lives in
[docs/usage.md#limits](docs/usage.md#limits).

## Documentation

- [Usage: presets, tuning options, output, limits](docs/usage.md)
- [The Android app: what it does, building it, limits](docs/android.md)
- [The model library: import, export, remove](docs/library.md)
- [Gateway: OpenAI-compatible `/v1` for harnesses](docs/gateway.md)
- [Web app: onboarding, API, model sheets](docs/web-ui.md)

## Contributing

Issues and PRs are welcome — hardware reports are especially useful: open an
issue with the output of `flagtune doctor`, the model, and the tune report.
Tests are hermetic (fake `llama-bench`, a fake Hugging Face server, synthetic
GGUFs, no network), so they run anywhere:

```bash
cargo test
```

The catalog (`catalog/models.json`, `catalog/tiers.json`) is data; a catalog PR
cites a source for every size, context and KV slope, and `cargo test` checks the
rest. Build, lint, catalog rules and running the web app headless:
[CONTRIBUTING.md](CONTRIBUTING.md). Security reports: [SECURITY.md](SECURITY.md).

## Credits

flagtune stands on other people's work:

- **[llama.cpp](https://github.com/ggml-org/llama.cpp)** — Georgi Gerganov and the ggml-org
  contributors. Every token flagtune measures and serves comes from this engine; the tuner only
  chooses its flags.
- **[Totality](https://github.com/GotinhaAzul/Totality)** — the local agent harness
  behind Agent mode. Flagtune bundles a pinned build and drives its local HTTP API.
- **[inference-optimisation](https://github.com/sybil-solutions/inference-optimisation-skill)** —
  0xSero ([sybil-solutions](https://github.com/sybil-solutions)). The hill-climb method behind the
  tuner: compute the ceiling first, change one thing at a time, measure against interleaved
  controls, keep a ledger of the failures, and qualify a pinned build before publishing.

## License

[MIT](LICENSE)
