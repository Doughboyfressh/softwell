# softwell rendezvous — Cloudflare Worker + D1

Discovery for the hostless endpoint (docs/HOSTLESS-ENDPOINT.md §2, build
step 2). Donors announce themselves; the phone reads live rows only.
Free tier only: Workers Free + D1 Free. Nothing here uses or needs a
paid Cloudflare product.

## Live deployment (2026-11-23)

- Worker: `softwell-rendezvous`
- URL: https://softwell-rendezvous.softwell.workers.dev
- D1 database: `softwell-rendezvous`, uuid
  `8431ba6a-cfe1-42da-81c6-9aa67e7dca54` (also in `wrangler.toml`)
- Cron sweep: `* * * * *` (1 minute, deletes rows past TTL)
- Donor TTL: 120 s; heartbeat: 30 s (Theorem H1, docs §2.4)

## Measured (live, 2026-11-23)

- Read propagation **p = 497 ms** — time from PUT /donors success to the
  first GET /donors showing the row, polling every ~500 ms. The row was
  visible on the first poll, so the true p is somewhere in (0, 497 ms].
  The design assumed p in seconds; the H1 bound holds with wide margin.
- Live checks, all pass: healthz 200; owner-signed allowlist add 200;
  bad owner signature → 401; unapproved donor announce → 403; donor
  announce 200; read after the 120 s TTL shows 0 donors (expiry filter);
  the 1-minute cron sweep deleted the expired row from D1 (~38 s after
  the expiry check). Test rows cleaned up: donors=0, allowlist=0.
- Local unit tests: 12/12 pass (`node --test
  rendezvous/test/rendezvous.test.ts`); rendezvous tsc and root tsc clean.

## ⚠️ Re-key before real use

The deployed Worker is keyed to a **throwaway test owner public key**
generated in-memory for the deploy test (current value, base64:
`gDPQvUh7lX3iVQEMuEHTPlo8cN1cWaG5HppDA+Lp4iQ=`). Its private key was
never written anywhere and died with the test process. **Before any
real donor is approved, re-upload the Worker with the user's real
owner public key** (generated on the phone) as the `OWNER_PUBKEY` var —
see the rekey note in `docs/HOSTLESS-ENDPOINT.md` §7 Step 2. Until then
nobody can add to the allowlist, by design.

## Endpoints

- `GET /healthz` → `{ ok: true }` (open, no auth).
- `PUT /donors` — announce. Body: the donor record (§2.2: `donorId`,
  `pubkey`, `endpoints` {srflx, relay, host}, `caps` {model,
  hotResident, vramGiB, load, maxSessions}, `relay` {offered,
  maxAllocations, inUse}) plus `signature` (Ed25519 over the canonical
  record string, §2.3). Rejects: malformed → 400, bad donor signature
  → 401, donor key not in the owner allowlist → 403. Upserts the row
  with `expiresAt = now + 120 s`.
- `GET /donors` — live rows only (`expires_at > now`), plus the
  allowlist. Open read (the phone needs no key to discover donors).
- `POST /allowlist` — owner adds a donor key. Body: `pubkey` +
  `signature` (owner Ed25519 over `softwell-allowlist:v1:<pubkey>`).
  Bad owner signature → 401; misconfigured owner key → 500.
- Cron trigger (1 min) — deletes donor rows past TTL.

## Known limitation (flagged, not fixed)

The signed record carries no timestamp or nonce, so a replayed announce
re-upserts the same record with a fresh expiry — an attacker replaying
a captured record could keep a dead donor listed past the H1 window.
The fix (an `announcedAt` field in the signed record plus a staleness
window) is a schema change for the parent to approve, not a silent
addition.

## Deploy notes (lessons from the first deploy)

- API-uploaded Workers do **not** get their `workers.dev` route enabled
  by default. The symptom is HTTP 404 with Cloudflare error code 1042
  ("workers.dev URL with no Worker serving it"). Fix: `POST
  /accounts/{id}/workers/scripts/{script_name}/subdomain` with
  `{ enabled: true, previews_enabled: true }`. (The script-level
  `settings` PATCH has no `workers_dev` field in the current API, and
  neither the script upload nor the versions metadata accepts one —
  the per-script subdomain endpoint is the only switch.)
- The account's `workers.dev` subdomain (`softwell`) must exist before
  the cron schedule PUT — the cron endpoint requires it.
- The Worker was deployed through the Cloudflare connector's `execute`
  tool (no wrangler, no token extraction): D1 create → migration →
  esbuild bundle upload (multipart, `main_module: worker.mjs`) →
  subdomain enable → cron schedule. Deploy/test scripts live in /tmp
  (`/tmp/deploy-step2.mjs`, `/tmp/live-test-step2.mjs`) and are not
  part of the repo; the bundle is rebuilt from `src/` by esbuild.
- The first live-test run crashed mid-poll on a sandbox egress-proxy
  socket drop in Node's fetch (undici); the retry used curl (fresh
  connection per call, `--retry 3`) and completed cleanly.

## Files

- `src/record.ts` — record types, canonical signing string, Ed25519
  verify (Web Crypto subtle; works in workerd and Node).
- `src/handler.ts` — pure handler logic over a minimal D1 interface:
  announce / read / allowlist-add / sweep, injectable clock.
- `src/index.ts` — Worker entrypoint: fetch routing + scheduled sweep.
- `migrations/0001_init.sql` — `donors` + `allowlist` tables.
- `wrangler.toml` — Worker + D1 binding + 1-minute cron trigger.
- `test/rendezvous.test.ts` — 12 tests over an in-memory fake D1.
- `tsconfig.json` — own config; the Worker code is outside the root
  tsconfig scope (`npx tsc --noEmit -p rendezvous/tsconfig.json`).
