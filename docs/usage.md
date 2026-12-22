# Usage

Everything `flagtune` does, in depth. The [README](../README.md) covers the
short path; this page is the manual.

- [Presets](#presets)
- [Hardware and engine recommendation](#hardware-and-engine-recommendation)
- [From zero to chat](#from-zero-to-chat)
- [Tuning options](#tuning-options)
- [Reading the output](#reading-the-output)
- [Looped and host-expert models](#looped-and-host-expert-models)
- [Why it is fast](#why-it-is-fast)
- [Limits](#limits)

## Presets

A preset fixes what may be traded away, so the search can never "win" by making
the model dumber than you allowed.

| preset | KV cache | context | VRAM headroom | optimizes |
|---|---|---|---|---|
| `fastest` | q8_0 or q4_0 | 8K | 256 MiB | decode, 80/20 |
| `balanced` | q8_0 | aim for 64K, step down to fit | 512 MiB | decode and prefill equally |
| `quality` | q8_0 | largest that fits (128K when a MoE needs expert offload) | 1 GiB | prefill, 70/30 |

* **fastest** — everything for tokens per second: KV precision may drop to
  q4_0, context is kept small, and partial offload is allowed when the model
  does not fit.
* **balanced** — 8-bit KV, target 64K context, half a gigabyte of headroom,
  speed and prompt processing weighed the same. It aims for 64K first and only
  steps the context down when the model or the compute buffers do not fit.
* **quality** — 8-bit KV, the largest context that fits with a full gigabyte of
  headroom, prefill weighted higher because long prompts are what hurt at that
  size. No partial dense offload: if the model does not fit, flagtune says so
  instead of silently streaming layers over PCIe. On a MoE too large to be fully
  resident, the context target is 128K (or native, if smaller) and experts move
  to the host; the load check walks the context down if the compute buffers
  disagree.

`quality` here means "the trades the owner of the machine chose", not a quality
score. flagtune never touches the weights and never quantizes anything.

## Hardware and engine recommendation

```
flagtune doctor
flagtune engines --model model.gguf --workload chat
```

`doctor` reads the machine (NVIDIA/AMD/Apple/Intel, compute capability, driver,
CPU flags, RAM, free disk, available backends) and prints it. `engines` ranks
inference runtimes for that hardware and the model's weight format: llama.cpp,
MLX, vLLM, SGLang, TensorRT-LLM, ExLlamaV2, ik_llama.cpp, KTransformers,
llamafile and model-specific engines such as NInfer.

The ranking is a rule engine, not a benchmark. Hard gates decide compatibility
(platform, weight format, whether the engine can offload at all); the score then
weighs native format, whether the model fits, single-user versus concurrent
serving, and setup cost. Every row carries its reasons, so a wrong verdict
points at one rule instead of a black box.

## From zero to chat

The product goal is one download, not a catalog. `pick` reads a curated quality
ladder (`catalog/tiers.json`) with three tables — RAM only, VRAM, and RAM + VRAM
— and returns exactly one model and one quant. `install` is the whole one-click
path: pick, download that one GGUF, tune it, and write a profile.

```
flagtune llama
flagtune pick
flagtune tiers
flagtune install
flagtune local
flagtune serve
```

`install` resolves the file set from the Hugging Face tree, checks split shards,
downloads with resume and size/SHA verification, then runs the normal tune.
`--dry-run` shows the files and the tune command without downloading; `--no-tune`
stops after the download; `--vision` adds the mmproj; `--dir` changes the cache
(default `~/.local/share/flagtune/models` on Linux, `~/Library/Application Support/flagtune/models` on macOS, `%LOCALAPPDATA%\flagtune\models` on Windows). If `llama-bench` is not installed it
keeps the download and prints the exact tune command.

`llama` installs llama.cpp itself: it reads the GPU vendor, the CUDA version the
NVIDIA driver supports and the compute capability, then takes the matching
official release asset (CUDA plus its `cudart` runtime archive, Vulkan, Metal or
CPU; never a CUDA newer than the driver when an older build exists, and no CUDA
13 for GPUs older than Turing). The archives are checked against GitHub's
SHA-256, unpacked flat into `<data>/llama.cpp/<tag>-<variant>/`, and
`llama-server --list-devices` must show the GPU before the folder is saved as the
default. `--dry-run` shows the pick, `--backend cuda|vulkan|metal|cpu` overrides
it, and `--tag` picks another release (`latest` for the newest; the default is
the release flagtune was tested with, also settable with `FLAGTUNE_LLAMA_TAG`).
The app runs the same step automatically before the first model download.

A build is about 1 GB (CUDA builds bundle the runtime). `flagtune clean` deletes
flagtune's own runtimes from the data folder and nothing else: llama.cpp builds,
unfinished unpacks and the archive cache under `<data>/llama.cpp/`, and legacy Pi
builds from older installs under `<data>/pi/` (Pi's settings stay). The bundled
Totality companion is not affected. `--llama` or `--pi`
limits it to one kind, `--dry-run` only lists, and it asks before deleting unless
given `--yes`. It prints every path and its size first, refuses symlinks and
anything outside the data folder, never touches models, settings or logs, and
clears the `llama_bin` setting if it pointed into a deleted build. `doctor` shows
how much the runtimes take. Stop a running `flagtune ui`/`serve` first: the next
model load reinstalls llama.cpp.

If the weights are already on disk, skip all of that: `flagtune local FILE_OR_DIR`
tunes them directly. A folder is searched for one model (mmproj and MTP siblings
ignored, split shards resolved to the first one); two real models in the same
folder are an explicit error rather than a guess. It defaults to `~/Downloads`.

`serve` is the last step: it reads the profile written by `install` or `local`,
starts `llama-server` with those flags, waits for `/health`, and puts a chat UI
plus an OpenAI-compatible `/v1` gateway in front (see
[gateway.md](gateway.md)). With no argument it finds the newest installed
profile. Use `--host tailscale` to expose the chat only on your tailnet, and
`--dry-run` to print the backend command without starting anything.

Each rung is the best model judged worth running at that memory budget, not the
largest thing that loads. The RAM-only table is total machine memory and still
leaves 3 GB (Linux) or 4 GB (macOS/Windows) for the OS — a 4 GB machine gets no
recommendation instead of a model that would swap. Above the VRAM-only tiers the
model is expected to keep experts on the host: a 16 GB card with 32 GB of RAM
picks Qwen4-35B-A3B rather than a smaller model that fits entirely.
`flagtune tiers` prints the whole ladder; `pick` selects the highest rung the
machine reaches.

The full catalog stays available as a raw fit view (not the quality ladder):

```
flagtune models
flagtune models --vram-mib 8192 --ram-mib 16384 --use code
```

The catalog is editorial data in `catalog/models.json`: file sizes per quant,
native and practical context, measured KV growth per 1K tokens, license,
modalities and a per-use tier. The fit is arithmetic — weights + KV at the
target context + 768 MiB overhead against usable memory — and it never loads a
model. Three outcomes:

* `full GPU` — the whole thing fits with headroom.
* `offload` — a MoE whose experts spill to host RAM (host requirement shown;
  dense models are never marked partial).
* `CPU` — RAM-only; useful for a small model, single-digit tok/s for a large one.

The `models` list is a budget check, not a ranking; the quality call lives in
`catalog/tiers.json`. The KV slopes say whether they are measured or estimated
in the JSON.

This is the one-click layer: detect hardware → pick a model/quant from the
ladder → install that single GGUF → tune its flags → serve it. It stays
standalone; nothing here reads a fleet config or calls a running gateway.

## Tuning options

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
--no-spec                           skip the speculative-decoding stage
```

## Reading the output

A completed benchmark is not proof that the server can load the model. If the
load check fails at every attempted context, `tune` exits with code 4 and does
not write or replace `--json`'s profile. If the check did not run (for example
with `--no-validate`), the report marks the result as not load-checked.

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

`--json` writes the same information as a profile: hardware, plan, every
measurement with its standard deviation, the chosen flags, the validation result
and the argv.

## Looped and host-expert models

Some architectures run one block of weights several times per token
(`inkling2_loop` is one: 24 physical blocks, 48 logical passes). The metadata
reports the physical count, while `-ncmoe` counts logical slots, so flagtune
exposes `2 × block_count` slots for those models and accepts a manual ladder past
the physical layers.

Two levers matter there and neither is guessed from arithmetic:

* `--no-op-offload` usually shrinks a multi-GB compute buffer to under 2 GB and
  is what lets more experts stay on the card.
* a small ubatch shrinks the attention-mask buffer; at long context that is the
  difference between an OOM and a load. Pass `--ubatch-list 128,256` and let the
  screen decide.

### The offload frontier is probed, not predicted

For a MoE that does not fit, `-ncmoe` is the main knob: every layer left on the
host is throughput lost, but one layer too few is an OOM at the target context.
Arithmetic gets close and cannot close it: the engine's real KV allocation and
attention layout are not in the GGUF, and a uniform per-layer estimate misses by
several layers.

Before any benchmark, flagtune starts `llama-server` for a handful of
`(ncmoe, ubatch)` pairs at the target context and waits for `/health`. A load is
the exact question — the buffers are either allocated or they are not. For each
ubatch it keeps the **lowest** ncmoe that loads with the preset's headroom, walks
down one layer at a time to find the exact minimum, then benchmarks only those
frontier pairs. The winning pair reuses its probe as the context validation.

A warm 30 GB model takes roughly 3–6 s per probe; the phase is capped
(`--max-probes`, default 8) and budgeted at ~35 % of `--max-seconds`.
`--no-placement-probe` falls back to the arithmetic plan. Probing while another
GPU app is running measures that occupancy; close it for the best placement.

```
flagtune tune inkling.gguf --llama-bin build/bin --preset balanced \
  --context 65536 --no-op-offload --ncmoe-list 0,18,24,48 --ubatch-list 128,256
```

`--vram-mib` also makes the tool usable on machines where VRAM cannot be
queried.

## Why it is fast

* **Metadata first.** The GGUF header gives layers, KV heads, key/value
  dimensions, expert counts and native context. Most of the flag space — full
  offload, KV size, the context that fits, the expert-offload neighbourhood — is
  arithmetic, decided before anything loads.
* **Small screen.** Stage one runs every surviving candidate with 32 generated
  tokens, one repetition, no warmup: enough to rank, cheap to repeat. The prompt
  is as long as the largest ubatch being compared (128 at least, 2048 at most):
  a prompt shorter than the ubatch fits in one batch of any size, so prefill
  would not see the ubatch and the axis would be chosen by noise. A single tiny
  preload first warms the page cache, so the candidate that happens to run first
  is not penalised by the disk read.
* **What gets searched depends on the model.** Fully on the GPU: ubatch and the
  KV type (f16 is added next to the preset's q8_0 whenever it fits; it is never
  a quality loss and small models often decode faster with it). Weights on the
  host (MoE experts or dense layers): larger ubatches (512–2048), because each
  ubatch streams those weights to the GPU and bigger ones amortise the
  transfer, then the screened winner is refined over thread counts (physical
  cores, one fewer, half), since host decode is memory-bound and often peaks
  below the core count. CPU only: ubatch and threads.
* **Successive halving.** Only the top two see the longer workload (prompt at
  least 512, as long as their ubatch) with three repetitions, which is also
  where the standard deviation comes from.
* **Plateau stop.** Three consecutive candidates that fail to beat the incumbent
  by more than the noise margin end the screen early; a winner within 3% of the
  runner-up is reported as a plateau, not as a discovery.
* **Load-only validation.** The winning config gets one `llama-server` load at
  the target context (`/health`, then killed). That catches the estimate
  overshooting on hybrid/SWA models and reports the real free VRAM after load.
* **Speculative decoding is measured, not assumed.** llama-bench cannot draft,
  so the last stage loads `llama-server` once per spec type (no speculation,
  `ngram-simple`, `ngram-mod`, and the model's own MTP head with 2 and 3
  draft tokens when the GGUF has one) and times two real requests: a code edit
  that mostly repeats its input, where n-gram lookup shines, and free prose,
  where it can only cost. A type is kept when the geometric mean of both gains
  at least 5% and prose loses no more than 3%; an MTP head must also still load
  at the full context with the preset's headroom. The chosen `--spec-type` goes
  into the profile's command. `--no-spec` skips the stage.

A process per candidate keeps an out-of-memory failure attributable to one config
instead of killing a whole sweep; with the model already in the page cache, a
reload costs a few seconds.

## Limits

* `tune` itself does no downloads and keeps no config or service; it reads one
  model file and runs one binary that you point it at. Downloads happen only in
  `install` / `ui`, when asked. No telemetry.
* No quality benchmark. The presets bound the quality trade (cache type,
  headroom, context); if you need to compare models or quants, that is a
  different tool.
* No AMD/Apple VRAM detection yet (CPU tuning works; pass `--vram-mib`).
* The catalog's tier ladder and speed claims come from one reference machine
  (RTX 5060 Ti 16 GB, Ryzen 5 5500, 32 GB RAM); the fit arithmetic is general,
  the "this model wins this budget" choices are editorial. Sizes were checked
  against Hugging Face on 2026-12-06.
* With `--host`, other devices pair with a code before the web app answers them,
  but `/v1` stays open to the network unless you set `--api-key`.
* Single GPU. `--tensor-split`, `--main-gpu` and separate draft models are not
  searched (n-gram lookup and a built-in MTP head are). Per-tensor `-ot` rules can be supplied with `--override-tensor`,
  but the tool does not invent them or vary them; the `-ncmoe` ladder is the
  automatic MoE lever.
