# Security

flagtune runs local servers and, in agent mode, lets a model run commands. If you
find a way to abuse that, please report it privately.

## Reporting

Use GitHub's private vulnerability reporting:
<https://github.com/GotinhaAzul/flagtune/security/advisories/new>. Include the
version (`flagtune --version`), the platform, and the steps. Please do not open a
public issue for a vulnerability before it is fixed.

Only the latest release gets fixes.

## What is in scope

- The HTTP server (`flagtune ui`, `flagtune serve`): cross-origin requests to
  `/api/*`, bypassing `--api-key` on `/v1`, path traversal through the static
  files, exports or model ids.
- Downloads: a Hugging Face tree or GitHub release that makes flagtune write
  outside its folders, or accept a file that fails its SHA-256.
- Agent mode (Pi): escaping the sandbox on Linux (bubblewrap) or macOS
  (`sandbox-exec`) to write outside the agent folder.
- `flagtune clean` or `remove` deleting anything outside flagtune's own data.

## What the defaults are

- The servers bind `127.0.0.1` unless you pass `--host`. On another address
  anyone who can reach the port can use the model and the app; set `--api-key`
  (or `FLAGTUNE_API_KEY`) for `/v1`, and prefer `--host tailscale` to `0.0.0.0`.
  The web app's own `/api/*` has no login: expose it only on a network you trust.
- `/api/*` refuses cross-site POSTs (an `Origin` that is not the page's own).
- Agent mode runs with your permissions where there is no sandbox (Windows, or
  Linux without bubblewrap); the chat says so.
- Models are third-party files. flagtune verifies them against the hashes their
  host publishes; it does not vouch for what a model says or does.
