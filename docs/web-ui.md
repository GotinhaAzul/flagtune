# The web app

The desktop app opens this page in a native window. Without a desktop (or to
reach it from a phone) serve it to a browser:

```
flagtune ui --port 8090 --llama-bin /path/to/llama.cpp/bin
```

The llama.cpp folder can also be chosen on the page (it is saved in
`settings.json` in the flagtune data folder, `POST /api/settings`); a
`--llama-bin` flag wins over it.

One local page (works on a phone, no build step, no CDN), kept as small
as the job allows. It has four places, and **Settings** behind the icon at the top right:

- **Chat** (the home view): conversations on the left (search, rename, save as a
  file, delete with undo), the open one on the right. Attach photos, PDFs, Word
  files or text by button, paste or drop; edit an earlier message; retry, copy
  or listen to an answer. If no model is running, sending a message loads the
  last one used. `/?q=text` prefills a message and never sends it.
- **Tools** (`#/tools/<id>`): `translate`, `write`, `summarize`, `reply`,
  `explain` and `photo`. Text longer than the model's memory is handled in parts.
  Any result can continue in Chat.
- **Work**: documents, sheets, PDFs and designs; see [work.md](work.md).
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
only on a first run, and comes before the rest of the app; **Replay the
introduction** in Models opens it again, with a **Close** button.

**Settings** has the theme, language (English or Brazilian Portuguese; it follows
the device until you choose), text size, answer style, an *About you* note added
to every chat, the agent folder, and export or deletion of all chats.

Reading photos needs a model with vision and its extra file: tick **Can read
photos** when installing. Reading aloud uses only voices installed on the
device.

Two doors stay out of the way: **Add a GGUF** (`#/models/add`, a link at
the foot of Models and in the wizard) takes a file path, which is linked in
place, or an `owner/name` Hugging Face repo, which lists its quants; and the
link beside it opens **Use in other apps** (`#/connect`): the `/v1`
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

## Where conversations live

Each chat is one JSON file in `chats/` inside the flagtune state folder, readable
only by your user, and shared by every paired device. `GET /api/chats[?q=words]`
lists them, `GET /api/chats/<id>` reads one, `POST /api/chats/<id>` saves,
`POST /api/chats/<id>/delete` and `POST /api/chats/delete-all` remove. A save
carries the `rev` it started from; an older copy gets a 409 instead of replacing
a newer one, and the page keeps it as a second chat.

## On your phone

**Use on your phone** (`#/phone`) opens a second listener on the network (port
8190, or the next free one, remembered afterwards) and shows a QR code. The code
works for one device and ten minutes. The device then keeps a secret in an
HttpOnly cookie; `devices.json` in the state folder holds only its hash. Remove a
device there to end its access, or turn the whole thing off to close the port.

`flagtune ui --host ADDRESS` asks for the same pairing: any browser that is not on
this computer needs it, and the terminal prints the link. This also covers a
reverse proxy (including `tailscale serve`), because the page is then opened under another
name. The page itself loads without pairing; everything under `/api/` and Work
does not. `/v1` keeps its own rule: open on `--host` unless you set
`--api-key`, and closed on the phone listener without one.

The connection is plain HTTP. That is acceptable on a home network, not on public
Wi-Fi; Tailscale encrypts it.

## Agent mode (Totality)

Start a model in Chat and switch on **Agent**. The local
[Totality](https://github.com/GotinhaAzul/Totality) companion can read and modify
files in one folder. Change the folder in the chat settings before giving it
work. By default it uses `<data dir>/workspace`.

- The agent reuses the running model through flagtune's loopback gateway. No
  cloud account, separate model download or editor is required.
- The agent gets file tools only, with a workspace path restriction. It can
  change files in that folder, so use a dedicated folder with only the files
  it should access. It cannot run shell commands, use network tools, or load project
  hooks or MCP servers. This is not an OS sandbox.
- Agent mode is off when flagtune is bound to a LAN address, and on paired
  devices. Normal chat is still available there.
- Supported desktop installers and Linux CLI archives include the native
  companion. Source builds can use a compatible local executable by setting
  `FLAGTUNE_TOTALITY` to its absolute path. Flagtune does not search `PATH` or
  download an agent during model setup.

The Flagtune backend starts `tot serve` and relays its events to the page. The
companion's local bearer token is not sent to the browser. The page uses
`GET /api/agent` for status, `POST /api/agent/sessions` to start a session,
`POST /api/agent/sessions/<id>/turns` to send a prompt,
`GET /api/agent/sessions/<id>/events?after=N` to stream events,
`POST /api/agent/sessions/<id>/cancel` to stop a turn, and
`POST /api/agent/stop` to stop the companion.

## Job progress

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
