# Contributing

Thanks for taking the time. Two things make a contribution easy to review:

- **A real reproduction.** `flagtune doctor` output, the model (repo and quant),
  the exact command, and what happened. Measured numbers beat opinions.
- **A test.** The suite is hermetic — fake `llama-bench`, a fake Hugging Face
  server (`src/testserver.rs`), synthetic GGUF headers (`gguf::testutil`) — so a
  bug fix or a planner rule can be exercised on any machine, GPU or network or
  not. Every bug fix comes with a test that fails without it.

## Development

You need Rust 1.92+. On Linux the desktop build also needs `libwebkit2gtk-4.1-dev`
(and `libxdo-dev`, `librsvg2-dev`); `--no-default-features` builds the CLI and
browser UI without any of that.

```bash
git clone https://github.com/GotinhaAzul/flagtune.git
cd flagtune
cargo test                                   # the whole suite (hermetic: no GPU, no network)
cargo clippy --all-targets -- -D warnings    # CI also runs it with --no-default-features
cargo fmt --check
cargo run -- --help                          # the CLI
cargo run                                    # the desktop window
```

CI runs fmt, clippy (both feature sets), a Rust 1.92 (MSRV) check, and the tests
on Linux and Windows (macOS runners have not started for this repository, so
macOS is built by the release workflow but not tested).

### The web app without a window

The page is served by the same binary; on a headless machine, or to keep your
real models and settings out of the way, give it its own folders and port:

```bash
cargo build --release
FLAGTUNE_STATE=/tmp/ft-state FLAGTUNE_MODELS=/tmp/ft-models \
  ./target/release/flagtune ui --host 127.0.0.1 --port 8097
```

and open <http://127.0.0.1:8097/>. `web/ui.html`, `web/app/` and `web/lively/` are embedded
at build time, so rebuild after editing them. `--host tailscale` serves it on
your tailnet only.

Code lives in `src/` (one module per concern: `gguf`, `planner`, `search`,
`placement`, `catalog`, `install`, `library`, `app` for jobs and the model runner,
`web` for HTTP, `desktop` for the Tauri window, `cli`). The page is
`web/ui.html`, its modules in `web/app/` (tools, attachments, streaming, QR) and
the Lively kit in `web/lively/`, embedded into the binary at build time.
`node tests/app_modules.mjs` checks the modules and
`python tests/everyday_smoke.py target/debug/flagtune` drives the page in Chromium
with a stand-in model. The catalog is plain JSON in `catalog/`, also embedded;
`FLAGTUNE_CATALOG` / `FLAGTUNE_TIERS` point at a local copy while you edit it.

The Android app is `android/`: a WebView and a few hundred lines of Java around
the same binary. `android/build.sh` builds it and `node tests/android_smoke.mjs`
checks it on a connected phone or emulator; see [docs/android.md](docs/android.md).

Releases: bump `version` in `Cargo.toml`, then push a tag `vX.Y.Z`. The release
workflow builds the installers and publishes the GitHub release.

## Hardware reports

The most useful issue is a tune that should have found something and did not.
Include:

```
flagtune doctor
flagtune info model.gguf
flagtune tune model.gguf --llama-bin DIR --preset balanced --dry-run
```

and, if you can share it, the tune report itself (delete the model path if it
is private).

## Catalog changes

Catalog changes are data PRs. `catalog/models.json` holds one entry per model:
the GGUF repo, file size per quant, a `default` quant, a KV growth slope per 1K
tokens, license, context, modalities and a per-use tier. Every number needs a
source, written into the entry:

- **sizes**: the GGUF file sizes in the repo's Hugging Face tree (decimal GB,
  split shards summed); say so in `sources`. Quant names are the upstream ones
  (`UD-IQ3_S`, not `IQ3_S`), because they select the files to download.
- **context, params, license**: the GGUF metadata (the Hugging Face model API
  shows it) or the model card.
- **KV slope**: a measurement (`flagtune tune` output) or the formula from the
  architecture, in `kv_source`.
- **speed claims**: a measurement with the hardware, in `evidence`.

`cargo test` runs `catalog_is_valid`: sizes parse, quant names select exactly one
file, the default is one of the quants, every model has a KV slope with a source,
and every tier names a real model and quant within its context. With network
access, `cargo test -- --ignored catalog_matches_upstream` resolves every quant
against the live Hugging Face tree and compares the sizes; run it for a catalog
PR.

`catalog/tiers.json` is the editorial quality ladder; changes there should say
which budget the rung is for and why that model wins it. Paste
`flagtune models --matrix`, `flagtune pick` and `flagtune tiers` before and after.
`FLAGTUNE_CATALOG` / `FLAGTUNE_TIERS` point the binary at your edited copy.

## Style

- Few dependencies, all pure Rust where possible (rustls, not OpenSSL). No new
  dependency without a discussion first.
- User-facing text (CLI, web app, job messages, errors) is English in the source.
  On the page, wrap it as ``tx`Loading ${name}…` `` and add the Portuguese to
  `web/app/pt-BR.js` under the key `Loading {0}…`; `node tests/i18n.mjs` lists what
  is missing. The server's messages stay English and go through `tr()` on the page.
  Prompts for the model are not translated. Keep errors
  one sentence and actionable, with the flag that fixes them, and make job
  messages say what actually happened (kept, removed, resumed, cancelled).
- The HTTP API and CLI are public: do not rename flags, routes or JSON keys.
- The web app has no build step and no CDN; keep it that way.

By contributing you agree your work is licensed under the [MIT license](LICENSE).
