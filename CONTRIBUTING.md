# Contributing

Thanks for taking the time. Two things make a contribution easy to review:

- **A real reproduction.** `flagtune doctor` output, the model (repo and quant),
  the exact command, and what happened. Measured numbers beat opinions.
- **A test.** The suite is hermetic — fake `llama-bench`, fake Hugging Face —
  so a bug fix or a planner rule can be exercised on any machine, GPU or not.

## Development

You need Rust 1.92+. On Linux the desktop build also needs `libwebkit2gtk-4.1-dev`
(and `libxdo-dev`, `librsvg2-dev`); `--no-default-features` builds the CLI and
browser UI without any of that.

```bash
git clone https://github.com/GotinhaAzul/flagtune.git
cd flagtune
cargo test                                   # the whole suite
cargo clippy --all-targets -- -D warnings    # what CI enforces, plus cargo fmt --check
cargo run -- --help                          # the CLI
cargo run                                    # the desktop window
```

Code lives in `src/` (one module per concern: `gguf`, `planner`, `search`,
`placement`, `catalog`, `install`, `library`, `app` for jobs and the model runner,
`web` for HTTP, `desktop` for the Tauri window, `cli`). The page is
`web/ui.html` plus the Lively kit in `web/lively/`, embedded into the binary at
build time. The catalog is plain JSON in `catalog/`, also embedded;
`FLAGTUNE_CATALOG` / `FLAGTUNE_TIERS` point at a local copy while you edit it.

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

## Catalog additions

`catalog/models.json` holds one entry per model family: file sizes per quant, a
KV growth slope per 1K tokens and whether it was measured or estimated, license,
context, modalities and a per-use tier. A PR that adds a model needs a source
for every number. `catalog/tiers.json` is the editorial quality ladder; changes
there should say which budget the rung is for and why that model wins it.

## Style

- Few dependencies, all pure Rust where possible (rustls, not OpenSSL). No new
  dependency without a discussion first.
- Keep user-facing errors one sentence and actionable, with the flag that fixes
  them.
- The web app has no build step and no CDN; keep it that way.

By contributing you agree your work is licensed under the [MIT license](LICENSE).
