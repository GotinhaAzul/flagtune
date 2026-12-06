# The web app

The desktop app opens this page in a native window. Without a desktop (or to
reach it from a phone) serve it to a browser:

```
flagtune ui --port 8090 --llama-bin /path/to/llama.cpp/bin
```

The llama.cpp folder can also be chosen on the page (it is saved in
`settings.json` in the flagtune data folder, `POST /api/settings`); a
`--llama-bin` flag wins over it.

One local page (pt-BR, works on a phone, no build step, no CDN) for the whole
path. The first visit is an onboarding wizard (a page, not a modal): welcome +
privacy + a hardware check, the model choice (recommended, or browse), the
download, the tune with its real stages, and a ready summary that opens the
chat. It resumes after a reload (the step is kept in the browser, the job on the
server), shows only on a first run (no installed tuned model), and offers
**Pular tour** and **Rever onboarding**; skipping never cancels a download. After
that the page has Início (the one primary action, **Instalar e conversar** /
**Conversar**, the library, the gateway URL), Modelos (the catalog and
**Trazer o seu**), Conversa, and Conectar (copy-paste harness setup).

The look is built on the Lively UI kit (`web/lively/`: `kit.css`,
`kit.js`, `sprites.js`, Geist fonts) with flagtune's own skin: a violet night
with one signal-lime accent, a dot grid, keycap buttons, LED meters for tok/s, a
top pill nav (a floating dock on phones), a radio mascot, and a pixel "tuner" on
Início that only moves while a model is on air or a job runs. It is served by the
same process under `/lively/`; the app script is a module so it never redeclares
the kit's globals. It honours `prefers-reduced-motion` and light mode.

Every library row opens a model sheet: start/stop, **Medir flags** with a preset,
**Levar para fora** (see [library.md](library.md)) and **Desinstalar**.
Desinstalar asks for confirmation, stops the model first if needed, and deletes
only that model's directory under `models_dir`; for a linked model it is **Tirar
da biblioteca** and the original file is never touched. The API is
`POST /api/models/<id>/uninstall`; it refuses a model with an install job still
running.

During the tune, the job's `tune` field is parsed from the real
`flagtune tune` output: the phase (`placement` probe, `screen`, `confirm`,
`validate`, then the report), step i/n, the config being tried, every
measurement, the placement probes, the best flags and tok/s so far, and whether
the context was validated.

## API

- `POST /api/install` starts a background job and returns its id right away;
  `GET /api/jobs/<id>/events` streams progress over SSE (`resolving`,
  `downloading`, `verifying`, `tuning`, `starting`, `done`/`error`/`cancelled`)
  with bytes, percent, current file and the tune log tail.
  `{"dry_run": true}` resolves the files and the tune command and downloads
  nothing. `POST /api/jobs/<id>/cancel` stops the download between chunks (the
  partial file stays and the next install resumes it with a Range request) or
  kills the tune process group.
- Files already on disk are checked by size and SHA-256 and reused. Free disk
  space and the llama.cpp binaries are checked *before* a download starts. Errors
  come with a pt-BR hint (no llama.cpp, no space, HF 404/401, GPU out of memory).
- Tuning is the same `flagtune tune ... --json profile.json` subprocess `install`
  runs; starting a model is `serve`'s `build_command` on that profile. One model
  runs at a time, on an internal port starting at 18091.
- The chat is part of the same page, and the server proxies the
  OpenAI-compatible `/v1` to the running llama-server, so
  `http://127.0.0.1:8090/v1` works for other clients too (see
  [gateway.md](gateway.md)). The page's own chat uses `/api/chat/completions` on
  the same origin, so it keeps working when `/v1` requires a key.
- `GET /api/state` is everything the page shows: hardware, recommendation,
  installed models, running model with its exact command, active jobs, whether
  llama.cpp was found.

## Choosing another model

`#/models` (`GET /api/models`) is the manual override: every catalog model,
fitted to this machine with `catalog.fit_model`, with a quant selector and
badges:

| badge | meaning |
|---|---|
| Recomendado | the `pick_tier` choice for this machine |
| Encaixe justo (tight) | loads by the arithmetic, near an edge: under 1 GiB VRAM headroom when fully resident, host experts above 60% of usable RAM (the offload ceiling is 65%), or a CPU load above 80% of RAM |
| Não cabe (no fit) | `fit_model` says it does not load; shown, but install is disabled |
| MoE / Denso | `moe` in the catalog |
| Loop | the catalog's `loop` metadata (e.g. Inkling 2 Mini: 24 blocks, 48 passes) |

`catalog.fit_grade()` defines tight/no; `catalog.browse()` orders the list:
Recommended first, then the owner's hand-ordered row for this budget (`manual` in
`tiers.json`; for 16 GB + 32 GB: Qwen4, then Qwen3.8, with Inkling 2 Mini noted
for long context), then the rest by grade and chat tier. Tight fits are installed
without auto-start unless the user ticks it; a no-fit install or start is refused
with 409 unless the request sends `force`, and even then it never auto-starts.

`HF_ENDPOINT` points the downloader at a Hugging Face mirror.

## Bring your own model

The UI lists GGUFs it finds on the machine (`~/Downloads`, `~/models`, the
Hugging Face cache, LM Studio, `FLAGTUNE_SCAN`, `ui --scan DIR`), each one tap
from linking. A model you bring gets the same memory-fit grade as the catalog
(read from its GGUF header), can be started untuned with conservative flags, or
tuned with any preset; the profile lands next to `model.json`. See
[library.md](library.md) for the CLI side.
