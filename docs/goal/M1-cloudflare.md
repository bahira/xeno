# M1 - Cloudflare hygiene (issue #51)

Done:
- `cloudflare/kofi-webhook.js`: the hard-coded Ko-fi token is gone; the worker reads
  the `KOFI_TOKEN` binding (service-worker format: bindings are globals) and answers
  500 `Server misconfigured` when it is absent.
- `cloudflare/wrangler.toml` -> `cloudflare/wrangler.jsonc` (the content was already
  JSON; wrangler parses `.toml` as TOML, so deploys failed).

Verified:
- `node --check cloudflare/kofi-webhook.js` -> OK (no output).
- `wrangler.jsonc` is valid JSON (reviewed content).

Not checked:
- No live deploy (no Cloudflare credentials here).
- The token leaked in git history and must be ROTATED on the Ko-fi side; setting the
  new one is `wrangler secret put KOFI_TOKEN`.

Residual risk: deploy untested; history still contains the old token.
