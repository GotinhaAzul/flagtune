# Gateway (for harnesses)

`flagtune serve` and `flagtune ui` expose one OpenAI-compatible endpoint:

```
flagtune serve                                     # newest library model, 127.0.0.1:8090/v1
flagtune serve my-model --host tailscale           # pick a model, tailnet only
FLAGTUNE_API_KEY=secret flagtune serve --api-only  # headless: /v1 only, bearer key required
flagtune connect --format opencode                 # paste-ready config: env|curl|python|opencode|aider
```

* `GET /v1/models` lists every installed model (with `loaded`), even when
  nothing is running.
* `POST /v1/chat/completions`, `/v1/completions`, `/v1/embeddings` …: the `model`
  field picks a library model by id, name or file stem (`flagtune/` prefixes are
  ignored); if it is not the one loaded, it is loaded on demand with its tuned
  flags (one at a time; `--no-autoload` turns this off). A missing `model` uses
  the loaded or newest one. Streams pass through unbuffered.
* `--api-key` / `FLAGTUNE_API_KEY` requires `Authorization: Bearer <key>` (or
  `X-Api-Key`) on `/v1`; errors are OpenAI-shaped JSON. `--api-only` hides the
  web page and `/api`.
* Defaults: port 8090, internal llama-server ports from 18091. The startup line
  prints the base URL and a ready `OPENAI_BASE_URL` snippet; the **Use in other apps** page
  shows the same for every harness.
