# Contributing

Thanks for taking the time. Two things make a contribution easy to review:

- **A real reproduction.** `flagtune doctor` output, the model (repo and quant),
  the exact command, and what happened. Measured numbers beat opinions.
- **A test.** The suite is hermetic — fake `llama-bench`, fake Hugging Face —
  so a bug fix or a planner rule can be exercised on any machine, GPU or not.

## Development

No dependencies beyond Python 3.9+ and pytest.

```bash
git clone https://github.com/GotinhaAzul/flagtune.git
cd flagtune
python3 -m pytest tests/ -q
python3 -m flagtune --help
```

The package is `flagtune/`, tests are `tests/`, and the catalog is plain JSON in
`catalog/`. Run from the repository root; `python3 -m flagtune` is the entry
point, no install required.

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

- Python 3.9 compatible, standard library only. No new runtime dependency without
  a discussion first.
- Keep user-facing errors one sentence and actionable, with the flag that fixes
  them.
- The web app has no build step and no CDN; keep it that way.

By contributing you agree your work is licensed under the [MIT license](LICENSE).
