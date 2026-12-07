# The web app

The desktop app opens this page in a native window. Without a desktop (or to
reach it from a phone) serve it to a browser:

```
flagtune ui --port 8090 --llama-bin /path/to/llama.cpp/bin
```

The llama.cpp folder can also be chosen on the page (it is saved in
`settings.json` in the flagtune data folder, `POST /api/settings`); a
`--llama-bin` flag wins over it.

One local page (English, works on a phone, no build step, no CDN), kept as small
as the job allows. It has two tabs:

- **Chat** (the home view): the chat with the running model, plus an
  **Agent** switch (see below). The gear opens temperature, max tokens, the
  system prompt and the agent folder.
- **Models**: the pixel tuner with live status, the recommended model while it
  is not installed (one button), **Your models**, and **Others that fit**
  (catalog models that fit).

The first visit is a four-step wizard (a page, not a modal): **Model** (the
recommendation, with the hardware check and another model tucked in a
disclosure), **Profile**, **Prepare** (download, then the tune with its real
stages) and **Chat**.

**Profile** is its own screen: three cards, **Speed**, **Balanced**
(recommended) and **Quality**, each with the context it gives that model, what
it is good for and what it trades away (the `fastest`, `balanced` and `quality`
presets). Every install goes through it: the wizard, the recommended model and the
catalog (`#/profile/install/<catalog id>[?quant=Q]`), and so does measuring again from the
model sheet (`#/profile/tune/<installed id>`; links saved as `#/perfil/...` by 0.2.x still open). Its button starts the download, or
the tune. It resumes after a reload, shows
only on a first run, and offers **Skip**; skipping never cancels a download.

Two doors stay out of the way: **Add a GGUF** (`#/models/add`, a link at
the foot of Models and in the wizard) takes a file path, which is linked in
place, or an `owner/name` Hugging Face repo, which lists its quants; and the
plug icon in the top bar opens **Use in other apps** (`#/connect`): the `/v1`
base URL, model ids and copy-paste snippets.

The look is built on the Lively UI kit (`web/lively/`: `kit.css`,
`kit.js`, `sprites.js`, Geist fonts) with flagtune's own skin: a violet night
with one signal-lime accent, a dot grid, keycap buttons, LED meters for tok/s, a
top pill nav (a floating dock on phones), a radio mascot, and a pixel "tuner"
that only moves while a model is on air or a job runs. It honours
`prefers-reduced-motion` and light mode.

Every model row opens a sheet: start/stop, the current profile with **Change
profile** (the profile screen, then a new tune), **Use outside flagtune** (the measured
command, `run.sh`, `Modelfile`, the whole model as `.tar`; see
[library.md](library.md)) and **Delete** (for a linked model, **Remove from the
list**: the original file is never touched).

## Agent mode (Pi)

The **Agent** chip in the composer turns the chat into an agent that reads,
writes and runs commands in one folder. It is [Pi](https://pi.dev)
(`@earendil-works/pi-coding-agent`), which runs on Linux, macOS and Windows.
flagtune starts one `pi --mode rpc` process per conversation, points it at its
own `/v1` gateway and the running model (a `flagtune` provider in a private
`models.json`, with the model's real context window), and relays its JSONL events
to the page as SSE under `/api/agent/*`.

Defaults are deliberately strong:

| | |
|---|---|
| tools | `read`, `bash`, `edit`, `write` (on Windows without Git Bash, `powershell` instead of `bash`) |
| isolation | its own agent dir (`<data dir>/pi/agent`, never `~/.pi`), `--offline`, `--no-session`, no extensions, skills, prompt templates, themes or MCP |
| sandbox | Linux: bubblewrap, the whole system read-only except the folder and a private `/tmp`. macOS: `sandbox-exec`, writes only to the folder and temp dirs. Windows: none |
| folder | `<data dir>/workspace`, changeable from the gear (`agent_dir` in `settings.json`) |
| sessions | at most 3 alive; the oldest is closed |

Pi comes with the engine: when a model is installed, flagtune fetches Pi right
after llama.cpp, so agent mode works on the first chat. It downloads Pi's own
self-contained build (no Node.js), pinned to a tested release (`PI_VERSION` in
`src/agent.rs`) and checked against that release's SHA-256, into
`<data dir>/pi/<version>/`. A failed Pi download never stops the model install;
the chat then offers **Install Pi**.

When the sandbox is missing or fails to start, Pi runs with the user's own
permissions, the chat says so ("no sandbox") and `<data dir>/logs/agent.log`
records why. flagtune finds `pi` in the `pi_bin` setting, `FLAGTUNE_PI`, its own
copy, or `PATH`, and takes the first one that answers `--version` with a version,
so a broken candidate is skipped rather than advertised. It runs the path as found:
shims that pick the program from their name (mise, asdf) keep working. npm's `.cmd`
shims on Windows are run through `node` directly.

API: `GET /api/agent` (status), `POST /api/agent/install` (a job),
`POST /api/agent/sessions` (`{"model"?}`), `POST /api/agent/sessions/<id>/turns`
(`{"prompt"}`), `GET /api/agent/sessions/<id>/events?after=N` (SSE: `text`,
`reasoning`, `tool_started`, `tool_progress`, `tool_finished`, `notice`, `error`,
`done`), `POST /api/agent/sessions/<id>/cancel`, `POST /api/agent/stop`.

During the tune, the job's `tune` field is parsed from the real
structured events from the `flagtune tune` child: the phase (`placement` probe, `screen`, `confirm`,
`validate`, then the report), step i/n, the config being tried, every
measurement, the placement probes, the best flags and tok/s so far, and whether
the context was validated.

## API

- `POST /api/install` starts a background job and returns its id right away;
  `GET /api/jobs/<id>/events` streams progress over SSE (`resolving`,
  `downloading`, `verifying`, `tuning`, `starting`, `done`/`error`/`cancelled`)
  with bytes, percent, current file and the tune log tail.
  `{"dry_run": true}` resolves the files and the tune command and downloads
  nothing. Omit `context` to let the server resolve the selected `preset`,
  just as the CLI does; an explicit context still takes precedence.
  `POST /api/jobs/<id>/cancel` stops the download between chunks (the
  partial file stays and the next install resumes it with a Range request) or
  kills the tune process group.
- Files already on disk are checked by size and SHA-256 and reused. Free disk
  space and the llama.cpp binaries are checked *before* a download starts. Errors
  come with a one-sentence hint (no llama.cpp, no space, HF 404/401, a file that
  failed its hash, GPU out of memory); job messages say what actually happened
  (cancelled while verifying, the file was removed, the download was kept).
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

`GET /api/models` is the manual override: every catalog model, fitted to this
machine with `catalog.fit_model`. The page shows each model's default quant (the
catalog's `default`, unless a tier picks another) with these badges; the **+** on a
row picks another of the catalog's quants:

| badge | meaning |
|---|---|
| Recommended | the `pick_tier` choice for this machine |
| Tight | loads by the arithmetic, near an edge: under 1 GiB VRAM headroom when fully resident, host experts above 60% of usable RAM (the offload ceiling is 65%), or a CPU load above 80% of RAM |
| Does not fit | `fit_model` says it does not load; shown, but install is disabled |

`catalog.fit_grade()` defines tight/no; `catalog.browse()` orders the list:
Recommended first, then the owner's hand-ordered row for this budget (`manual` in
`tiers.json`; for 16 GB + 32 GB, 100K+ context only: Qwen4, then Groot, with Inkling 2 Mini
noted for long context), then the rest by grade and chat tier. Tight fits are installed
without auto-start; a no-fit install or start is refused
with 409 unless the request sends `force`, and even then it never auto-starts.

`HF_ENDPOINT` points the downloader at a Hugging Face mirror.

## Adding your own GGUF

**Add a GGUF** lists GGUFs it finds on the machine (`~/Downloads`, `~/models`, the
Hugging Face cache, LM Studio, `FLAGTUNE_SCAN`, `ui --scan DIR`), each one tap
from linking. A model you bring gets the same memory-fit grade as the catalog
(read from its GGUF header), can be started untuned with conservative flags, or
tuned with any preset; the profile lands next to `model.json`. See
[library.md](library.md) for the CLI side.
