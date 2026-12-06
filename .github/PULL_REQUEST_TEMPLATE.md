## What and why

<!-- One paragraph: the problem and how this change solves it. Link the issue if there is one. -->

## How it was checked

<!-- Commands you ran and what they printed. A bug fix comes with a test that fails without it. -->

- [ ] `cargo test`
- [ ] `cargo clippy --all-targets -- -D warnings` (and `--no-default-features`)
- [ ] `cargo fmt --check`

## Catalog changes (delete if none)

<!-- Every number needs a source: the Hugging Face tree for sizes, GGUF metadata or the model card
     for context/params/license, a measurement (flagtune tune output) or the formula for the KV slope. -->

- [ ] Each changed size/context/KV slope is cited in `sources` / `kv_source` / `evidence`
- [ ] `cargo test -- --ignored catalog_matches_upstream` passes (needs network)

## Notes for the reviewer

<!-- Anything that is not obvious: compatibility, UI changes (a screenshot helps), follow-ups. -->
