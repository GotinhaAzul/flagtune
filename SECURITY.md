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
- Pairing: reaching `/api/*` or Work from another device without a paired
  device's cookie, or guessing or reusing a pairing code.
- Downloads: a Hugging Face tree or GitHub release that makes flagtune write
  outside its folders, or accept a file that fails its SHA-256.
- Agent mode (Pi): escaping the sandbox on Linux (bubblewrap) or macOS
  (`sandbox-exec`) to write outside the agent folder.
- `flagtune clean` or `remove` deleting anything outside flagtune's own data.

## What the defaults are

- The servers bind `127.0.0.1` unless you pass `--host`. The app
  (`/api/*` and Work) answers this computer and devices paired with a one-time
  code. On `--host`, `/v1` is open to anyone who can reach the port: set
  `--api-key` (or `FLAGTUNE_API_KEY`), and prefer `--host tailscale` to `0.0.0.0`.
- **Use on your phone** is off until you turn it on. It opens a port on every
  network the computer is on; `/v1` stays closed there without a key.
- A paired device can do what the page does: read and delete chats, install and
  remove models, pair or remove devices. It cannot use Agent mode.
- In the Android app everything stays in the app's private storage and out of
  cloud backups. Its server listens on the phone's `127.0.0.1`, which other apps
  can reach, so it answers only requests that carry a secret made at each start.
- Connections from other devices are plain HTTP. Someone on the same network
  could read them; use Tailscale outside a network you trust.
- Chats and paired devices are plain files readable by your user, not encrypted.
- `/api/*` refuses cross-site POSTs (an `Origin` that is not the page's own).
- Agent mode runs with your permissions where there is no sandbox (Windows, or
  Linux without bubblewrap); the chat says so.
- Models are third-party files. flagtune verifies them against the hashes their
  host publishes; it does not vouch for what a model says or does.
