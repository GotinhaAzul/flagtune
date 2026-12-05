# flagtune

Your GPU is not someone else's GPU. "Best llama.cpp flags" from a blog post were measured on a
different card, driver and model file, so they do not transfer. flagtune measures **your** machine
and returns a ready `llama-server` command with the numbers behind it.

Point it at one GGUF and one llama.cpp build. It decides the offload placement from the model's own
metadata, screens a handful of configurations, confirms the two best, and stops when further
candidates stop paying for themselves. Its companion catalog answers the question before that:
which model and quant fit this VRAM/RAM pair at all.

```
flagtune tune model.gguf --llama-bin /path/to/llama.cpp/build/bin --preset fastest
```

## Presets

The preset fixes what may be traded away, so the search can never "win" by making the model dumber
than you allowed.

| preset | KV cache | context | VRAM headroom | optimizes |
|---|---|---|---|---|
| `fastest` | q8_0 or q4_0 | 8K | 256 MiB | decode, 80/20 |
| `balanced` | q8_0 | aim for 64K, step down to fit | 512 MiB | decode and prefill equally |
| `quality` | q8_0 | largest that fits (128K when a MoE needs expert offload) | 1 GiB | prefill, 70/30 |

* **fastest** — everything for tokens per second: KV precision may drop to q4_0, context is kept
  small, and partial offload is allowed when the model does not fit.
* **balanced** — 8-bit KV, target 64K context, half a gigabyte of headroom, speed and prompt
  processing weighed the same. It aims for 64K first and only steps the context down when the
  model or the compute buffers do not fit.
* **quality** — 8-bit KV, the largest context that fits with a full gigabyte of headroom, prefill
  weighted higher because long prompts are what hurt at that size. No partial dense offload: if
  the model does not fit, flagtune says so instead of silently streaming layers over PCIe. On a
  MoE too large to be fully resident, the context target is 128K (or native, if smaller) and
  experts move to the host; the load check walks the context down if the compute buffers disagree.

`quality` here means "the trades the owner of the machine chose", not a quality score. flagtune
never touches the weights and never quantizes anything.

## Hardware and engine recommendation

```
flagtune doctor
flagtune engines --model model.gguf --workload chat
```

`doctor` reads the machine (NVIDIA/AMD/Apple/Intel, compute capability, driver, CPU flags, RAM,
free disk, available backends) and prints it. `engines` ranks inference runtimes for that hardware
and the model's weight format: llama.cpp, MLX, vLLM, SGLang, TensorRT-LLM, ExLlamaV2,
ik_llama.cpp, KTransformers, llamafile and model-specific engines such as NInfer.

The ranking is a rule engine, not a benchmark. Hard gates decide compatibility (platform, weight
format, whether the engine can offload at all); the score then weighs native format, whether the
model fits, single-user versus concurrent serving, and setup cost. Every row carries its reasons,
so a wrong verdict points at one rule instead of a black box.

## One model (the beginner path)

The product goal is one download, not a catalog. `pick` reads a curated quality ladder
(`catalog/tiers.json`) with three tables — RAM only, VRAM, and RAM + VRAM — and returns exactly one
model and one quant. `install` is the whole one-click path: pick, download that one GGUF, tune it,
and write a profile.

```
flagtune pick
flagtune tiers
flagtune install
flagtune local
flagtune serve
```

`install` resolves the file set from the Hugging Face tree, checks split shards, downloads with
resume and size/SHA verification, then runs the normal tune. `--dry-run` shows the files and the
tune command without downloading; `--no-tune` stops after the download; `--vision` adds the mmproj;
`--dir` changes the cache (default `~/.local/share/flagtune/models`). If `llama-bench` is not
installed it keeps the download and prints the exact tune command.

If the weights are already on disk, skip all of that: `flagtune local FILE_OR_DIR` tunes them
directly. A folder is searched for one model (mmproj and MTP siblings ignored, split shards resolved
to the first one); two real models in the same folder are an explicit error rather than a guess. It
defaults to `~/Base/ether/inbox/weights`.

`serve` is the last step: it reads the profile written by `install` or `local`, starts
`llama-server` with those flags, waits for `/health`, and puts a chat UI plus an
OpenAI-compatible `/v1` gateway in front. With no argument it finds the newest installed profile.
Use `--host tailscale` to expose the chat only on your tailnet, and `--dry-run` to print the
backend command without starting anything.

### The web app

```
flagtune ui --port 8090 --llama-bin /path/to/llama.cpp/bin
```

One local page (pt-BR, works on a phone, no build step, no CDN) for the whole path. The first
visit is an onboarding wizard (a page, not a modal): welcome + privacy + a hardware check, the
model choice (recommended, or browse), the download, the tune with its real stages, and a ready
summary that opens the chat. It resumes after a reload (the step is kept in the browser, the job
on the server), shows only on a first run (no installed tuned model), and offers **Pular tour** and
**Rever onboarding**; skipping never cancels a download. After that the page has Início (the one
primary action, **Instalar e conversar** / **Conversar**), Modelos, and Conversa.

The look is the Lively UI kit (`flagtune/web/lively/`: `kit.css`, `kit.js`, `sprites.js`, Geist
fonts), served by the same process under `/lively/`; the app script is a module so it never
redeclares the kit's globals. It honours `prefers-reduced-motion`.

Installed weights can be removed from the Início list or a model card with **Desinstalar**; it asks
for confirmation, stops the model first if needed, and deletes only that model's directory under
`models_dir`. The API is `POST /api/models/<id>/uninstall`; it refuses a model with an install job
still running.

During the tune, the job's `tune` field is parsed from the real `flagtune tune` output: the phase
(`placement` probe, `screen`, `confirm`, `validate`, then the report), step i/n, the config being
tried, every measurement, the placement probes, the best flags and tok/s so far, and whether the
context was validated. Under the hood:

* `POST /api/install` starts a background job and returns its id right away;
  `GET /api/jobs/<id>/events` streams progress over SSE (`resolving`, `downloading`,
  `verifying`, `tuning`, `starting`, `done`/`error`/`cancelled`) with bytes, percent, current file
  and the tune log tail. `{"dry_run": true}` resolves the files and the tune command and downloads
  nothing. `POST /api/jobs/<id>/cancel` stops the download between chunks (the partial file stays
  and the next install resumes it with a Range request) or kills the tune process group.
* Files already on disk are checked by size and SHA-256 and reused. Free disk space and the
  llama.cpp binaries are checked *before* a download starts. Errors come with a pt-BR hint
  (no llama.cpp, no space, HF 404/401, GPU out of memory).
* Tuning is the same `flagtune tune ... --json profile.json` subprocess `install` runs; starting a
  model is `serve`'s `build_command` on that profile. One model runs at a time, on an internal
  port starting at 18091.
* The chat is part of the same page, and the server proxies the OpenAI-compatible `/v1` to the
  running llama-server (reusing the `serve` gateway), so `http://127.0.0.1:8090/v1` works for
  other clients too. It returns 503 while no model is running.
* `GET /api/state` is everything the page shows: hardware, recommendation, installed models,
  running model with its exact command, active jobs, whether llama.cpp was found.

**Escolher outro modelo** (`#/models`, `GET /api/models`) is the manual override: every catalog
model, fitted to this machine with `catalog.fit_model`, with a quant selector and badges:

| badge | meaning |
|---|---|
| Recomendado | the `pick_tier` choice for this machine |
| Encaixe justo (tight) | loads by the arithmetic, near an edge: under 1 GiB VRAM headroom when fully resident, host experts above 60% of usable RAM (the offload ceiling is 65%), or a CPU load above 80% of RAM |
| Não cabe (no fit) | `fit_model` says it does not load; shown, but install is disabled |
| MoE / Denso | `moe` in the catalog |
| Loop | the catalog's `loop` metadata (e.g. Inkling 2 Mini: 24 blocks, 48 passes) |

`catalog.fit_grade()` defines tight/no; `catalog.browse()` orders the list: Recommended first, then
the owner's hand-ordered row for this budget (`manual` in `tiers.json`; for 16 GB + 32 GB:
Qwen4, then Qwen3.8, with Inkling 2 Mini noted for long context), then the rest by grade
and chat tier. Tight fits are
installed without auto-start unless the user ticks it; a no-fit install or start is refused with
409 unless the request sends `force`, and even then it never auto-starts.

`HF_ENDPOINT` points the downloader at a Hugging Face mirror.

Each rung is the best model judged worth running at that memory budget, not the largest thing that
loads. Above the VRAM-only tiers the model is expected to keep experts on the host: a 16 GB card
with 32 GB of RAM picks Qwen4-35B-A3B, exactly as this desktop runs it, rather than a smaller model
that fits entirely. `flagtune tiers` prints the whole ladder; `pick` selects the highest rung the
machine reaches.

The full catalog stays available as a raw fit view (not the quality ladder):

```
flagtune models
flagtune models --vram-mib 8192 --ram-mib 16384 --use code
```

The catalog is editorial data in `catalog/models.json`: file sizes per quant, native and practical
context, measured KV growth per 1K tokens, license, modalities and a per-use tier. The fit is
arithmetic — weights + KV at the target context + 768 MiB overhead against usable memory — and it
never loads a model. Three outcomes:

* `full GPU` — the whole thing fits with headroom.
* `offload` — a MoE whose experts spill to host RAM (host requirement shown; dense models are
  never marked partial).
* `CPU` — RAM-only; useful for a small model, single-digit tok/s for a large one.

The `models` list is a budget check, not a ranking; the quality call lives in `catalog/tiers.json`.
The KV slopes say whether they are measured or estimated in the JSON.

This is the one-click layer: detect hardware → pick a model/quant from the ladder → install that
single GGUF → tune its flags → serve it. It stays standalone; nothing here reads `profiles.json` or
calls a running gateway.

## Why it is fast

* **Metadata first.** The GGUF header gives layers, KV heads, key/value dimensions, expert counts
  and native context. Most of the flag space — full offload, KV size, the context that fits, the
  expert-offload neighbourhood — is arithmetic, decided before anything loads.
* **Small screen.** Stage one runs every surviving candidate at 128 prompt / 32 generated tokens,
  one repetition, no warmup: enough to rank, cheap to repeat. A single tiny preload first warms the
  page cache, so the candidate that happens to run first is not penalised by the disk read.
* **Successive halving.** Only the top two see the normal 512/128 workload with three repetitions,
  which is also where the standard deviation comes from.
* **Plateau stop.** Three consecutive candidates that fail to beat the incumbent by more than the
  noise margin end the screen early; a winner within 3% of the runner-up is reported as a plateau,
  not as a discovery.
* **Load-only validation.** The winning config gets one `llama-server` load at the target context
  (`/health`, then killed). That catches the estimate overshooting on hybrid/SWA models and reports
  the real free VRAM after load.

A process per candidate keeps an out-of-memory failure attributable to one config instead of
killing a whole sweep; with the model already in the page cache, a reload costs a few seconds.

## Install

No dependencies, Python 3.9+.

```
pip install .
# or, without installing:
python -m flagtune --help
```

You also need a llama.cpp build with `llama-bench` (`llama-server` for the context check). Pass its
directory with `--llama-bin` or set `LLAMA_BIN`.

## Commands

```
flagtune info model.gguf                 # metadata, KV cost per token, fit per preset
flagtune tune model.gguf [options]       # search and print the command
flagtune tune model.gguf --dry-run       # show the plan and exact commands, load nothing
```

Options for `tune`:

```
--preset fastest|balanced|quality   default: balanced
--context N                         override the preset's context target
--kv q8_0,q4_0                      override the allowed cache types
--max-seconds N                     wall-clock budget, default 300
--max-candidates N                  cap the screen, default 12
--json profile.json                 write the machine-readable profile
--no-validate                       skip the load-only context check
--vram-mib N                        override detected VRAM (AMD, eGPUs, containers)
--no-op-offload                     pass --no-op-offload to every candidate
--override-tensor PATTERN           extra -ot rule (repeatable, applied to all candidates)
--ncmoe-list 0,18,24,48             replace the planner's -ncmoe ladder
--ubatch-list 128,256               replace the planner's ubatch set
--threads N                         override the thread count
--no-placement-probe                skip the load probes that find the MoE frontier
--max-probes 8                      cap the placement probes
```

## Looped and host-expert models

Some architectures run one block of weights several times per token (`inkling2_loop` is one: 24
physical blocks, 48 logical passes). The metadata reports the physical count, while `-ncmoe` counts
logical slots, so flagtune exposes `2 × block_count` slots for those models and accepts a manual
ladder past the physical layers.

Two levers matter there and neither is guessed from arithmetic:

* `--no-op-offload` usually shrinks a multi-GB compute buffer to under 2 GB and is what lets more
  experts stay on the card.
* a small ubatch shrinks the attention-mask buffer; at long context that is the difference between
  an OOM and a load. Pass `--ubatch-list 128,256` and let the screen decide.

### The offload frontier is probed, not predicted

For a MoE that does not fit, `-ncmoe` is the main knob: every layer left on the host is throughput
lost, but one layer too few is an OOM at the target context. Arithmetic gets close and cannot close
it: the engine's real KV allocation and attention layout are not in the GGUF, and a uniform
per-layer estimate misses by several layers.

Before any benchmark, flagtune starts `llama-server` for a handful of `(ncmoe, ubatch)` pairs at
the target context and waits for `/health`. A load is the exact question — the buffers are either
allocated or they are not. For each ubatch it keeps the **lowest** ncmoe that loads with the
preset's headroom, walks down one layer at a time to find the exact minimum, then benchmarks only
those frontier pairs. The winning pair reuses its probe as the context validation.

A warm 30 GB model takes roughly 3–6 s per probe; the phase is capped (`--max-probes`, default 8)
and budgeted at ~35 % of `--max-seconds`. `--no-placement-probe` falls back to the arithmetic plan.
Probing while another GPU app is running measures that occupancy; close it for the best placement.

```
flagtune tune inkling.gguf --llama-bin build/bin --preset balanced \
  --context 65536 --no-op-offload --ncmoe-list 0,18,24,48 --ubatch-list 128,256
```

`--vram-mib` also makes the tool usable on machines where VRAM cannot be queried.

## Output

The screen and confirm tables, then:

```
best     ngl=43 ub=1024 kv=q8_0 fa=on
         decode 54.6 ± 0.9 tok/s   prefill 815 tok/s
         runner-up within 2.8% — plateau
         stopped: plateau · 96s · 6 screened, 2 confirmed
context  32768 validated in 6.4s, 1462 MiB VRAM free after load (target 512)

run it:
  llama-server -m model.gguf -c 32768 -ngl 43 -t 6 -b 1024 -ub 1024 -ctk q8_0 -ctv q8_0 -fa on
```

`--json` writes the same information as a profile: hardware, plan, every measurement with its
standard deviation, the chosen flags, the validation result and the argv.

## What it does not do

* `tune` itself does no downloads and keeps no config or service; it reads one model file and runs
  one binary that you point it at. Downloads happen only in `install` / `ui`, when asked. No
  telemetry.
* No quality benchmark. The presets bound the quality trade (cache type, headroom, context); if you
  need to compare models or quants, that is a different tool.
* No AMD/Apple VRAM detection yet (CPU tuning works; pass `--vram-mib`).
* Single GPU. `--tensor-split`, `--main-gpu` and draft-model tuning are not searched in 0.1.
  Per-tensor `-ot` rules can be supplied with `--override-tensor`, but the tool does not invent
  them or vary them; the `-ncmoe` ladder is the automatic MoE lever.

## Status

0.1.0 — llama.cpp + GGUF tuning, hardware detection and engine recommendation for dense and MoE
placements, with three presets. It is the tuning engine of a larger "one-click local AI" idea,
built as a standalone tool so it can be open-sourced on its own.

MIT.
