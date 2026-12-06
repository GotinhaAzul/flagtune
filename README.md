<p align="center">
  <img src="docs/hero.jpg" alt="flagtune's first-run screen: hardware checks on the left, the five-step onboarding on top — choose a model, download it, tune it, chat" width="860">
</p>

<h1 align="center">flagtune</h1>

<p align="center">
  <b>Your GPU is not someone else's GPU.</b><br>
  Find the fastest llama.cpp flags for one model, on one machine, in minutes.
</p>

<p align="center">
  <a href="https://github.com/GotinhaAzul/flagtune/actions/workflows/ci.yml"><img src="https://github.com/GotinhaAzul/flagtune/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="License: MIT"></a>
  <img src="https://img.shields.io/badge/python-3.9%2B-blue.svg" alt="Python 3.9+">
  <img src="https://img.shields.io/badge/platform-linux-blue.svg" alt="Linux">
  <a href="#contributing"><img src="https://img.shields.io/badge/PRs-welcome-brightgreen.svg" alt="PRs welcome"></a>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#let-your-agent-set-it-up">Let your agent set it up</a> ·
  <a href="#web-app">Web app</a> ·
  <a href="#documentation">Docs</a>
</p>

"Best llama.cpp flags" from a blog post were measured on a different card,
driver and model file, so they do not transfer. Point flagtune at one GGUF and
one llama.cpp build: it reads the model's own metadata, plans the offload
placement, screens a handful of configurations, confirms the two best, and stops
when further candidates stop paying for themselves. The result is a ready
`llama-server` command with the numbers behind it.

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

No dependencies, no service, no telemetry. It reads a model file and runs the
binary you point it at.

## Why it exists

- **Metadata before benchmarks.** Layers, KV heads, expert counts and native
  context come from the GGUF header, so most of the flag space — full offload,
  KV type, the context that fits — is arithmetic decided before anything loads.
- **A small search, not a sweep.** One screen at 128/32 tokens, a confirmation
  of the top two at 512/128, and a plateau stop. A tune takes minutes, not
  hours.
- **Placement is probed, not predicted.** For a MoE that does not fit, flagtune
  loads `llama-server` at the target context for a few `(ncmoe, ubatch)` pairs
  and keeps the lowest expert offload that actually allocates.
- **Quality is a gate.** A preset fixes the KV type, context and VRAM headroom;
  the search cannot win by degrading the model past what you allowed. Weights
  are never modified or re-quantized.
- **One-click path included.** `pick`, `install`, `serve` and a local web app go
  from hardware detection to a tuned model and a chat page.

## Quick start

You need Python 3.9+ and a [llama.cpp](https://github.com/ggml-org/llama.cpp)
build containing `llama-bench` (and `llama-server` for the context check).

```bash
git clone https://github.com/GotinhaAzul/flagtune.git
cd flagtune
python3 -m flagtune doctor
python3 -m flagtune tune model.gguf --llama-bin /path/to/llama.cpp/build/bin
```

No install step is required — `python3 -m flagtune` runs from the checkout. Or
`pip install .` to get the `flagtune` command. The llama.cpp directory can also
live in `LLAMA_BIN`.

`doctor` prints what it found (GPU, VRAM, RAM, disk, backends); `tune --dry-run`
prints the plan and the exact commands without loading anything.

## Presets

The preset fixes what may be traded away.

| preset | KV cache | context | VRAM headroom | optimizes |
|---|---|---|---|---|
| `fastest` | q8_0 or q4_0 | 8K | 256 MiB | decode, 80/20 |
| `balanced` | q8_0 | aim for 64K, step down to fit | 512 MiB | decode and prefill equally |
| `quality` | q8_0 | largest that fits (128K for a host-expert MoE) | 1 GiB | prefill, 70/30 |

More on the trade-offs: [docs/usage.md#presets](docs/usage.md#presets).

## From zero to a chat

The beginner path is one download, not a catalog: `pick` chooses one model and
quant from a quality ladder for this machine's VRAM/RAM, `install` downloads
that one GGUF and tunes it, `serve` starts it and opens a chat.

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

## Web app

`flagtune ui` serves a single local page (pt-BR, phone-friendly, no build step,
no CDN): a first-run onboarding wizard, the model library, presets, live tune
progress, chat, and copy-paste harness setup. The CLI and JSON output are
English; the web interface currently ships in Portuguese.

<p align="center">
  <img src="docs/hero.jpg" alt="the onboarding wizard with hardware checks" width="720">
</p>

Onboarding, API and the library sheet: [docs/web-ui.md](docs/web-ui.md).

## Let your agent set it up

Paste this into a coding agent with shell access:

```text
Set up flagtune on this machine:
1. Clone https://github.com/GotinhaAzul/flagtune.git and install it with `pip install .`.
2. Find or build llama.cpp (llama-bench and llama-server) and export LLAMA_BIN.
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

0.1.0 — llama.cpp + GGUF tuning, hardware detection and engine recommendation
for dense and MoE placements, with three presets and the one-click path. Early
software: the API and the catalog format may change between releases. CI runs
the suite on Linux with Python 3.9 through 3.13; macOS is not in the matrix yet.

Known limits: llama.cpp only (other engines are ranked, not tuned); no AMD/Apple
VRAM detection yet (pass `--vram-mib`); single GPU; no draft-model tuning. The
list lives in [docs/usage.md#limits](docs/usage.md#limits).

## Documentation

- [Usage: presets, tuning options, output, limits](docs/usage.md)
- [The model library: import, export, remove](docs/library.md)
- [Gateway: OpenAI-compatible `/v1` for harnesses](docs/gateway.md)
- [Web app: onboarding, API, model sheets](docs/web-ui.md)

## Contributing

Issues and PRs are welcome — hardware reports are especially useful: open an
issue with the output of `flagtune doctor`, the model, and the tune report.
Tests are hermetic (fake `llama-bench`, fake Hugging Face), so they run anywhere:

```bash
python3 -m pytest tests/ -q
```

The catalog (`catalog/models.json`, `catalog/tiers.json`) is data; adding a model
is a PR that needs file sizes, a KV slope and a source for both.

## License

[MIT](LICENSE)
