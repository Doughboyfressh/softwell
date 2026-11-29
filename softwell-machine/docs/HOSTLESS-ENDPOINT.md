# Softwell hostless endpoint: the phone joins the mesh

**Status:** design + steps 1–4 built, 2026-11-23. Steps 1–3 were built
before this document was updated (bind + auth, rendezvous Worker +
D1, donor-side WebRTC); step 4 (phone light client) is built as of
2026-11-29: `src/transport/phone-client.ts`,
`scripts/phone-client.ts`, `test/phone-client.test.ts` (11/11 pass),
and the two-process live proof streams 8 tokens from demo-100m over
the data channel, byte-identical to HTTP (Rule 1). What step 4 did
*not* prove: a real phone — the client runs on Node + werift, and
werift ↔ iOS Safari data-channel interop is still claimed, not
proven (§8). Steps 5–7 are not built.

**The question it answers.** The user asked why his computer is needed
at all if softwell is a virtual machine, and said it should be usable
from any device, like his phone. He then rejected both conventional
host routes — his computer as host over Tailscale, and a free Oracle
ARM VM — with "there has to be another way, think novel". This is
that way.

**The idea in one paragraph.** Eliminate the host entirely. There is
no machine that "runs softwell" for the phone to call. Instead the
phone joins the donor mesh directly as a light client: donors announce
themselves to a free public rendezvous, the phone looks the mesh up,
opens a direct encrypted channel to a donor, and tokens stream back.
The endpoint is the mesh itself, not an address. The phone holds no
weights and hosts nothing; no computer, no cloud VM, nothing
always-on that the user owns.

**Hard limits.** Free only — no paid hosting, no paid service at any
tier. No computer as host. No cloud VM as host. The machine stays
100% virtual. The rendezvous is a public record with a compute edge,
not a host: it runs no inference, holds no weights, and never sees a
prompt. Projections are labeled as projections; conjectures as
conjectures. Theorems are numbered H1–H5.

**Notation.** $N$ = donors in the rendezvous. $h$ = donor heartbeat
interval. $T$ = record time-to-live. $p$ = rendezvous read
propagation delay. $B_{\mathrm{agg}}$ = aggregate usable read
bandwidth of the pooled donors. $W_{\mathrm{tok}}$ = working-set
bytes per token (DeepSeek-V4.1: 31.35 GiB BF16-native, 13.33 GiB
mixed-precision — docs/DEEPSEEK-V41.md, Theorem D1, Corollary D1.1).
$K_{\mathrm{tok}}(S)$ = per-token KV + index-key read (24.00 MiB BF16
at $S \ge 1024$ — D2). $S$ = context length in tokens.

---

## 0. Ground truth: the machine as it is today

Everything in this section was read from the tree on 2026-11-23.
The design starts here, not from a wished-for architecture.

**The mesh is loopback-only.** `bootCluster` binds the mesh
orchestrator to `127.0.0.1` (`src/cli.ts:372`):
`meshServer.listen(opts.port, "127.0.0.1", ...)`. A remote worker
cannot register. This is blocker 1 in `docs/DONOR.md`, and it is the
one hard code fact the endpoint must change. The worker side already
accepts an external orchestrator (`--orchestrator http://<ip>:<port>`,
`--host <ip>`, `src/mesh/worker.ts:588-590`) and boots diskless —
no model directory, stage loads from staged vRAM weights
(`docs/DONOR.md`, proven in `test/donor-boot.test.ts`).

**The API is not loopback-bound, but it has no auth.** `ApiServer.start()`
calls `server.listen(this.port, ...)` with no host argument
(`src/api/server.ts:274`) — Node's default is all interfaces. The CLI
only *prints* `http://127.0.0.1:<port>` (`src/cli.ts:772`). So the
accurate statement is: the mesh is unreachable from outside this
host, while the API socket already accepts external connections and
has **no authentication at all** — a grep of `src/api/server.ts` for
auth/bearer/apiKey/middleware finds only tokenizer/token matches
(`GeneratedToken`, `promptTokens`, `completionTokens`). The API
surface is OpenAI-compatible (`src/api/server.ts:17-26`): `GET
/v1/models`, `POST /v1/models/load|unload|activate`, `POST
/v1/chat/completions` (JSON or SSE stream), `POST /v1/completions`,
`GET /v1/cluster`, `GET /healthz`, `GET /readyz`. Admission control
already exists (`VirtualServer` implements `AdmissionControl`,
`src/server/server.ts:131,202`; `DEFAULT_MAX_QUEUE = 32`,
`src/server/server.ts:51`), and requests have a timeout
(`requestTimeoutMs`, `src/api/server.ts`). The bind fix and the auth
fix are therefore different jobs: the mesh needs a bind change; the
API needs auth, and an explicit bind-host option so loopback-only
can be chosen deliberately. Auth lands **before** any external
reachability is relied on (§7, step 1).

**Tailscale cannot be the inbound path.** The Tailscale connector doc
(`/opt/hatch/connectors/tailscale/CONNECTOR.md`) states the client on
this VM "makes outgoing TCP connections, accepts none, hosts nothing
and routes no traffic for other machines", and that "the upstream
`ping`, `ssh`, `serve` and `funnel` commands are unavailable".
Joining this VM to a tailnet does not expose its API to the phone.
Tailscale remains useful for one thing only: donors connecting *out*
to a mesh (the `docs/DONOR.md` direction), never for the phone
connecting *in*.

**The mesh already heals.** Heartbeat timing is `HEARTBEAT_TIMEOUT_MS
= 6000` (suspect) and `HEARTBEAT_DEAD_MS = 15000` (dead)
(`src/contracts.ts:30-31`). Worker death is a resubmit, not a
handover, by proven contract (`docs/KV-DESIGN.md` §7b): flushed KV
chunk bytes survive a worker death (readable directly from vRAM),
but the chunk table dies with the worker, so a fresh cache cannot
read the dead worker's sequence and re-prefilling the same tokens
reproduces the KV bit-for-bit. The orphaned-chunk reaper frees the
dead worker's chunks. Activation transport is binary
(`[u32 LE header length][header JSON bytes][float32 LE payload]`,
`src/mesh/protocol.ts:132-134`). Mesh routes: `POST
/mesh/register`, `POST /mesh/heartbeat`, `GET /mesh/assignment`,
`POST /mesh/free-sequence` (`src/mesh/protocol.ts:398-402`).

**The execution model the endpoint must serve.** DeepSeek-V4.1
(`docs/DEEPSEEK-V41.md`, Theorem D1): per token at batch size 1 the
forward pass touches 16.79B parameters — 2.22% of the model's
754.64B. The always-hot set is 8.30B params (15.53 GiB BF16-native,
7.00 GiB mixed-precision) and must be pinned in pooled vRAM
(Corollary D1.3); the routed part is 6 experts in each of 40 layers.
Engram contributes lookups, not reads: 24 rows per Engram layer (D3).
The hot set spans 41 of the repo's 83 shards, so whole-shard download
cannot isolate it (DEEPSEEK-V41.md §0.7) — the fetch mechanism is
per-tensor range fetch from Hugging Face on demand. The endpoint
must therefore never assume the full model sits anywhere: the model
is a stream, not a file, and the phone's link carries tokens, not
weights (Theorem H3).

---

## 1. The three roles, and what is not a host

The design has exactly three roles. No fourth role exists; in
particular there is no server, no proxy, no gateway, and no tunnel.

| Role | What it is | What it holds | What it never does |
|---|---|---|---|
| **Rendezvous** | A free public record with a compute edge (Cloudflare Worker + D1, §2) | Signed donor records, expiring | Runs inference, holds weights, sees a prompt, routes tokens |
| **Donor** | A machine running `softwell` worker code (diskless, §0) | A stage of the model, a slice of pooled vRAM, a WebRTC stack | Serves an unsigned request, stores the owner's key |
| **Light client** (the phone) | The user's device, running native WebRTC | The owner's private key, the prompt, the tokens received so far | Holds weights, hosts a port, accepts inbound connections |

The phone is a client in the strict sense: it initiates every
connection, it listens on nothing, and it can be switched off at any
time without the mesh noticing. A donor is a peer in the strict
sense: it serves requests and relays for others, but it is not
"the host" — no donor is special, no donor is required, and the
mesh survives any one donor leaving (Theorem H4). The rendezvous is
a phone book, not a host: if it vanished, the mesh would keep
serving every session already connected, and only new sessions
would need the fallback (§2.4, §6).

Two consequences follow from the roles and are treated as design
rules throughout. **Rule 1 — no new API.** The phone speaks the
existing OpenAI-compatible API over the data channel: the same
routes, the same request shapes, the same SSE token frames as
`POST /v1/chat/completions` (§0). The data channel carries the
exact HTTP-shaped message (method, path, headers, body) as a byte
stream, and the donor's `ApiServer` handles it. The transport
changes; the API does not. **Rule 2 — auth before reachability.**
No donor accepts an external connection of any kind until the auth
of §4 is implemented and proven on loopback (§7, step 1). The
current no-auth state is the reason the API must never be exposed
as a public HTTP endpoint, and this design never does.

---

## 2. Discovery — the rendezvous

### 2.1 The mechanism: a Cloudflare Worker over D1

The rendezvous is a Cloudflare Worker (free tier) backed by a D1
database (free tier). Donors `PUT` their record; the phone `GET`s
the list. The Worker is ~50 lines: verify the record's signature
(§2.3), upsert the row, return live rows on read. The choice is
forced by one number — the write budget — and the alternatives were
rejected on it:

| Mechanism | Free write budget | Donors supported at $h = 30$ s heartbeats | Verdict |
|---|---|---|---|
| Workers KV | 1,000 writes/day | 0 (one donor at 60 s heartbeats already needs 1,440/day) | Rejected: the heartbeat alone exceeds the budget |
| Workers + **D1** | 100,000 rows written/day | $\lfloor 100{,}000 / (86{,}400/30) \rfloor = 34$ | **Chosen** |
| Public GitHub repo file | GitHub API rate limits; minutes of latency | Unbounded in principle, minutes stale | Fallback only (§2.4) |

The free-tier limits are Cloudflare's published numbers, checked
2026-11-23 (docs/research/hostless-numbers.md): Workers Free —
100,000 requests/day, 10 ms CPU per invocation, no card required;
D1 Free — 5,000,000 rows read/day, 100,000 rows written/day, 5 GB
stored; daily limits reset 00:00 UTC, and exceeding any one of them
fails that operation with an error. A phone polling every 30 s
makes 2,880 reads/day — negligible against 5M. The binding
constraint is writes, and D1 is the only free mechanism whose write
budget fits a heartbeat at all. That is the whole justification:
the rendezvous is D1 because the heartbeat arithmetic says so.

### 2.2 The donor record

One row per donor, keyed by donor id, with a server-set expiry:

```
donorId        string   // stable id, e.g. "donor-<ed25519-pubkey-prefix>"
pubkey         string   // donor's Ed25519 public key (base64)
endpoints      {        // ICE candidates the donor gathered itself
  srflx: string[],      // server-reflexive (public IP:port) via STUN
  relay: string[],      // TURN allocations this donor offers (§3.3)
  host: string[]        // LAN addresses (useful when the phone is on the same network)
}
caps           {
  model: string,        // model id served, e.g. "deepseek-v4.1-flash-1017-obliterated"
  hotResident: bool,    // is the always-hot set (D1.3) pinned in this donor's vRAM?
  vramGiB: number,      // pooled vRAM this donor contributes
  load: number,         // 0..1, current admitted-queue fraction (admission control, §0)
  maxSessions: number   // concurrent light-client sessions this donor accepts
}
relay          { offered: bool, maxAllocations: number, inUse: number }
allowlisted    bool     // the owner's signature over this donor key is on file (§2.3)
expiresAt      number   // now + T; the Worker filters expired rows on read
signature      string   // donor's Ed25519 signature over the record above
```

A record is ~1 KB. At 34 donors the whole registry is ~34 KB —
three orders of magnitude inside D1's 5 GB. The phone reads the
whole list in one query; there is no pagination, no search, no
ranking server-side. The phone ranks locally: allowlisted first,
`hotResident` first, lowest `load` first, relay-offering donors
last as *entry* points (they are preferred as *relays*, §3.3).
Ranking on the phone keeps the Worker dumb and the 10 ms CPU
budget unthreatened.

### 2.3 Trust: the Worker verifies, the phone re-verifies

The rendezvous is untrusted. It can lie about liveness (omit a
live donor, list a dead one) — that is a denial of service, bounded
by Theorem H1 — but it cannot forge a donor, because every record
is signed and both the Worker and the phone verify:

- **Donor authentication.** Each donor holds an Ed25519 keypair.
  It signs its record with its private key. The Worker verifies
  the signature and verifies the donor key against the
  owner-signed allowlist (a second D1 table holding donor public
  keys, each row signed by the owner's key) before writing the
  row. Junk records are rejected at the edge, inside the 10 ms
  CPU budget — Ed25519 verification is microseconds.
- **Owner approval.** A new donor joins the mesh only when the
  owner adds its public key to the allowlist — a one-time approval,
  exactly like approving a device on a tailnet. The owner signs the
  allowlist entry with the owner key (§4). The phone trusts a donor
  record only if the donor key is in the allowlist it fetched (the
  phone fetches the allowlist with the donor list, and verifies the
  owner's signature on it). A donor the owner never approved is
  invisible to the phone, however loudly it announces itself.
- **What the rendezvous learns.** IP addresses (of phone and
  donors) and signaling blobs (§3.2). It never sees a prompt, a
  token, or the owner's private key. Signaling blobs contain ICE
  candidates — public IPs — so the rendezvous learns who is
  talking to whom, but not what they say: everything after the
  handshake runs inside the DTLS-encrypted data channel (§3.1).
- **Open-mesh variant (documented, not chosen).** The allowlist
  could be dropped and any donor accepted. The consequence is
  stated plainly: any donor can then see the phone's prompts,
  because whoever computes must read the prompt tokens. For a
  personal machine the allowlist is the right default; the
  open variant is a later decision, not a silent default.

### 2.4 Freshness, and Theorem H1

Donors renew their record every $h = 30$ s. The Worker sets
$T = 120$ s of life on each write and filters expired rows on
read; a 1-minute cron trigger (Workers Free allows 5 cron triggers)
sweeps expired rows. D1 reads are not instantaneous — D1 is a
SQLite database read through the edge, and read propagation after
a write is a small delay $p$, assumed on the order of seconds and
**unmeasured** (see §8). The phone additionally treats any record
whose `expiresAt` is in the past as dead, without trusting the
Worker's filtering.

**Theorem H1 (rendezvous freshness).** Let donors renew every $h$,
let records live $T$, and let rendezvous read propagation be $p$.
Then a phone that reads the rendezvous never attempts a donor that
has been dead longer than $h + T + p$, and the cost of attempting
a stale entry is bounded by one ICE timeout ($\le 10$ s, §3.2).

*Proof.* A donor that dies at time $t_d$ last renewed at some time
in $(t_d - h, t_d]$, so its record expires no later than
$t_d + h + T$ in the writer's clock, and a read issued after that
plus the propagation $p$ cannot return it. Hence any record the
phone sees belongs to a donor alive at some point within
$h + T + p$ of the read. If the donor died inside that window, the
phone's connection attempt fails at the ICE timeout, which the
client caps at 10 s, and the phone moves to the next donor. ∎

With $h = 30$ s, $T = 120$ s, $p \approx 5$ s, the worst case is a
donor dead for $\approx 155$ s being attempted once, at a cost of
$\le 10$ s. The bound is loose by design: liveness is the phone's
job (try the next donor), not the registry's — the registry only
promises the window, and the phone's retry order (§2.2) makes a
stale entry cheap. The failure mode this does *not* cover is a
rendezvous that is itself down; that is §6, row 1.

**Corollary H1.1 (donor ceiling of the free tier).** With a D1
write budget of 100,000 rows/day and heartbeat interval $h$,
the mesh supports at most

$$N_{\max} = \left\lfloor \frac{100{,}000}{86{,}400 / h} \right\rfloor$$

donors. At $h = 30$ s, $N_{\max} = 34$; at $h = 60$ s,
$N_{\max} = 69$; at $h = 15$ s, $N_{\max} = 17$. Faster liveness
detection costs donor slots, linearly. A mesh larger than
$N_{\max}$ needs longer heartbeats (and accepts a looser H1
bound) or a different registry — the free tier caps the mesh at
a few dozen donors, and the design says so rather than
pretending otherwise. Note the asymmetry that makes this livable:
reads are 5M/day, so the phone side is effectively unbounded;
only donor heartbeats consume the scarce writes.

### 2.5 Fallbacks

- **Rendezvous unreachable** (Worker down, free-tier cap hit,
  phone offline): the phone uses its locally cached donor list
  (kept from the last successful read, TTL 24 h) and tries those
  donors in the usual order. If the cache is empty, the phone
  reports "mesh unreachable — check connection" (§6, row 1).
- **Cold-start fallback registry:** a public GitHub repo file
  holding the same signed records, updated by donors via the
  GitHub API when the Worker is unreachable. The phone reads it
  unauthenticated from `raw.githubusercontent.com`. It is minutes
  stale by construction and exists only so a Cloudflare outage
  does not end the world. Donors write to it at most once per
  15 minutes (GitHub API rate limits make faster writes
  pointless), and the phone prefers the Worker whenever it
  answers.
- **No silent fallback.** If every source fails, the phone says
  so. There is no path in this design where the phone waits
  indefinitely or pretends to be connected.

### 2.6 Re-keying the rendezvous to the real owner key

The deployed Worker is still keyed to a throwaway test owner
public key (base64
`gDPQvUh7lX3iVQEMuEHTPlo8cN1cWaG5HppDA+Lp4iQ=`; its private key
was never written anywhere and died with the deploy-test process
— see `rendezvous/README.md`). Until it is re-keyed, nobody can
add to the allowlist, by design, and no real donor can be
approved. Re-keying is a deliberate, owner-only act — it touches
a live service and needs the user's real key, so no builder does
it unprompted. The procedure, in order:

1. **Generate the real owner keypair on the phone.** The private
   key is generated on the phone and lives in the phone keychain,
   biometric-gated (§4.3), and nowhere else. For a local run the
   same generation is `node scripts/phone-client.ts --keygen`,
   which prints the public key (base64) and the private key as a
   JWK and writes nothing to disk — the printed JWK must be
   copied into the keychain and the terminal cleared. The public
   key is not a secret; the private JWK is, like a password.
2. **Set the Worker's owner key.** Update the `OWNER_PUBKEY` var
   on the deployed Worker `softwell-rendezvous` to the real owner
   public key (base64 of the raw 32-byte key) and redeploy the
   Worker from `rendezvous/` (the deploy path used in step 2:
   esbuild bundle upload through the Cloudflare API, D1 binding
   unchanged — see `rendezvous/README.md`). Verify with
   `GET /healthz` (200) and a bad-owner-signature
   `POST /allowlist` (401 against the old test key, which must
   now fail).
3. **Approve each donor key under the real owner key.** For every
   donor, the owner signs its public key:
   `node scripts/phone-client.ts --approve <donor-pubkey-base64>
   --private-key-jwk '<jwk-json>'` prints the allowlist entry
   (`{ pubkey, signature }` over
   `softwell-allowlist:v1:<pubkey>`); POST it to
   `https://softwell-rendezvous.softwell.workers.dev/allowlist`.
   Expect 200. The donor then announces with
   `PUT /donors` and appears in `GET /donors`.
4. **Re-key the donors.** Every donor's `--owner-pubkey` (or
   `SOFTWELL_OWNER_PUBKEY`) must be the same real owner public
   key, or its Step 1 auth gate rejects the phone's envelopes
   with 401. There is no grace period across the re-key: the
   rendezvous and the donors switch to the real key together,
   and the throwaway test key stops working everywhere at once.
   Old sessions end; the phone resumes by transcript (Theorem
   H4, step 6) if any were in flight.
5. **Verify end to end.** From the phone client
   (`scripts/phone-client.ts --rendezvous
   https://softwell-rendezvous.softwell.workers.dev --owner-pubkey
   <real-owner-pubkey-base64> --list-only`) the donor list shows
   the approved donors as verified, and a generation over the
   channel streams tokens (step 4's proof, with the real key).

Key rotation after the first real key (§4.3) is the same
procedure with a new keypair plus the 24-hour grace period for
the old key; the first re-key has no grace period because the
throwaway key was never real.

---

## 3. Connection — the phone as WebRTC light client

### 3.1 The stack

The connection is a WebRTC data channel: ICE for NAT traversal,
DTLS for encryption, SCTP for the reliable ordered channel. The
two sides use different implementations of the same standard,
which is the point — WebRTC is an interop standard, not a product:

- **Phone side: native platform WebRTC.** iOS Safari/WebKit
  exposes `RTCPeerConnection` with data-channel support. The
  light client is a thin client in the browser (or a thin
  in-app web view): it creates the peer connection, generates
  the offer, and speaks the API over one ordered reliable data
  channel. Nothing is installed; nothing listens.
- **Donor side: pure-TypeScript WebRTC.** Node has no built-in
  `RTCPeerConnection`, so the donor runs a pure-TypeScript WebRTC
  stack. The concrete candidate is **werift** (MIT, actively
  maintained — latest release 2026-11-01): a complete WebRTC
  implementation in TypeScript (ICE, DTLS, SCTP, RTP/SRTP) with a
  browser-compatible `RTCPeerConnection` API, STUN and TURN
  support, and tested interop with Chrome, Firefox, Safari, and
  Pion (docs/research/hostless-numbers.md). It has no native
  dependencies — no C++ addon, no native build — which is what
  makes it acceptable here: softwell currently has zero runtime
  dependencies, and werift would be the first. That is a real
  cost, stated plainly. The alternative — an in-tree minimal
  ICE/DTLS/SCTP implementation — is rejected for the first build
  as too large a surface to write and to prove. If werift proves
  unsuitable, the fallback is vendoring its protocol packages,
  not writing a stack from scratch.

Signaling — the exchange of offers, answers, and ICE candidates —
goes through the rendezvous Worker over HTTPS (`POST
/rendezvous/signal`, JSON blobs). **Status 2026-11-29: this route
is not built.** The Worker exposes only `/healthz`, `/donors`,
and `/allowlist` (`rendezvous/src/index.ts`); step 4's client
takes a pluggable `SignalTransport` and ships
`directSignalTransport`, which talks to a donor's own signaling
endpoint (`scripts/webrtc-donor.ts`: `POST /signal/offer`) — the
local-verification and same-LAN path. A rendezvous signal
transport is a follow-up once the Worker route exists; until
then the phone cannot signal through the rendezvous, only
discover through it. The Worker is a dumb relay for these blobs:
it verifies that the sender's message is signed by an allowlisted
key (§4), stores the blob for the intended recipient for 60 s,
and returns it on fetch. It cannot read the
signaling content in any way that matters — SDP and ICE
candidates are public network facts — and it never sees media,
because media never exists: there is no audio or video, only the
data channel, and the data channel is DTLS-encrypted end to end
between phone and donor. The signaling path is the one place the
design leans on the rendezvous for something other than a phone
book; §6, row 5 covers its failure.

### 3.2 NAT traversal, and Theorem H2

ICE gathers three kinds of candidates on each side and tries
them in priority order: host (LAN), server-reflexive (srflx, via
STUN), relay (via TURN). STUN is free and unauthenticated: the
design uses Google's public STUN servers
(`stun.l.google.com:19302`), the standard public default. No
STUN server is operated by anyone in this design.

The published numbers, from several independent secondary
sources (docs/research/hostless-numbers.md), agree on the shape:
STUN hole-punching succeeds for roughly 80–85% of pairs (cone
NATs, home routers); symmetric NAT and carrier-grade NAT
(CGNAT) — the kind used by corporate routers, VPNs, and 4G/5G
carriers — defeat hole-punching, and 15–20% of pairs need a TURN
relay; with a relay available, overall connection success rises
into the high 90s (above 95%). Pairs where *both* sides are
behind symmetric NAT have ~0% direct success. These are
published figures, not measurements on this mesh — the design
treats them as parameters, not facts, and §7 step 5 measures the
real ones.

One consequence matters more than the numbers: **for a phone on
cellular, the relay path is probably the common case, not the
exception.** Mobile carriers overwhelmingly use CGNAT and
symmetric NAT. On home Wi-Fi the direct path is the common case.
The design therefore treats the relay as a first-class path that
must always work, never as a rare fallback that may rot. The
phone's ICE timeout is capped at 10 s per attempt, and the phone
tries candidates in the order the donor list gives it (§2.2).

**Theorem H2 (reachability).** Let $p_d$ be the probability that
a phone–donor pair connects directly or via STUN, let at least
one allowlisted donor offer relay capacity (§3.3), and let
$p_r$ be the probability that a relayed connection succeeds.
Then the phone's probability of connecting to the mesh satisfies

$$P(\mathrm{connect}) \;\ge\; 1 - (1 - p_d)(1 - p_r),$$

and with $p_d \approx 0.80$–$0.85$ and $p_r \gtrsim 0.95$ (the
published figures), $P(\mathrm{connect}) \gtrsim 0.99$.

*Proof.* The phone attempts the direct/STUN path and the relay
path; the two attempts fail independently conditional on the
network types, which are fixed before the attempt — the direct
attempt fails exactly when hole-punching is impossible, and the
relay attempt fails only on relay unavailability or relay
failure, a disjoint cause. The probability that both fail is at
most $(1 - p_d)(1 - p_r)$. ∎

The theorem's load-bearing assumption is the existence of at
least one relay-offering donor at connection time. If no donor
offers relay, $p_r = 0$ and the bound collapses to $p_d$ — the
phone connects on Wi-Fi and fails on cellular. Relay capacity is
therefore a first-class capability in the donor record (§2.2),
not an afterthought, and the mesh is unhealthy when zero donors
offer it. The phone reports the path it took (direct or relayed)
so the user can see it (§6, row 3).

### 3.3 Self-relay: donors as TURN servers

When hole-punching fails, both sides connect outbound to a TURN
relay, which forwards their encrypted packets to each other.
In this design the relay **is a donor** — specifically, a donor
with a public address. No TURN service is operated by the user,
no TURN service is bought, and no third party ever sees the
traffic in the clear:

- **Who relays.** Any donor whose rendezvous record sets
  `relay.offered: true` and whose address is publicly reachable.
  The donor runs a minimal TURN allocation server (UDP 3478, and
  TCP/TLS 5349 for networks that block UDP — the same ports
  every TURN deployment uses). The implementation is part of the
  donor's WebRTC stack (werift includes TURN support).
- **Allocation auth.** TURN allocations are issued only to
  phones presenting a short-lived token signed by the owner key
  (§4): the token covers one session, expires in 60 s, and the
  relay verifies it before allocating. A stranger cannot use the
  mesh's relays, because the relay cannot verify them. This is
  what stops the relay from becoming a free public proxy.
- **What the relay sees.** DTLS-encrypted SCTP packets and IP
  addresses. It cannot read prompts or tokens — it forwards
  ciphertext. It can observe traffic volume and timing (who is
  generating, roughly how much), which is inherent to relaying
  and stated here rather than hidden.
- **Capacity bound.** Each relay caps concurrent allocations
  (design value: 8; the number is a configuration choice, not a
  theorem). When a relay is full, the phone tries the next
  relay-offering donor. The relay's `inUse` count is in its
  record, so the phone prefers emptier relays. A relay's
  bandwidth is bounded by the token stream, not by weights
  (Theorem H3): a relay forwarding 8 sessions at even 100 tok/s
  each moves kilobytes per second, not gigabytes. The relay is
  therefore cheap to offer, which is why the design expects
  most public donors to offer it.
- **Latency cost.** Published figures put the relay penalty at
  roughly 20–40 ms of one-way latency (10–100 ms across
  sources), depending on relay placement. The design treats
  this as an additive constant (Theorem H3), not a per-token
  multiplier.

---

## 4. Auth — signed requests

### 4.1 The model

The API today has no auth (§0). The hostless endpoint is
auth-first: **no donor serves a request it cannot verify, and
no request is served on the strength of a network address.**
The model is Ed25519 signatures (Node's built-in `node:crypto`,
no new dependency), and it has three keys:

- **Owner keypair.** Generated once, on the phone. The private
  key lives in the phone's keychain and nowhere else — never in
  the rendezvous, never on a donor, never in this repo. The
  public key is published in the rendezvous allowlist (§2.3).
- **Donor keypairs.** Each donor generates its own keypair at
  first boot and announces its public key in its record (§2.2).
  The owner approves a donor key once (§2.3); approval is the
  signature of the owner key over the donor's public key.
- **Session keys.** Each data-channel session negotiates its
  own DTLS keys (WebRTC does this by construction). The
  owner's signature authenticates the *request*; DTLS
  encrypts the *session*. The two layers are independent on
  purpose: even a relay that forwards the packets (§3.3)
  cannot read them, and even a donor that reads them cannot
  forge the next request.

### 4.2 What is signed, and replay protection

Every request the phone sends is an envelope:

```
{
  method, path,             // e.g. POST /v1/chat/completions
  bodyHash,                 // SHA-256 of the request body
  timestamp,                // unix ms; donor accepts |now - ts| <= 60 s
  nonce,                    // 128-bit random, unique per request
  sessionId,                // the data-channel session
  seq,                      // per-session monotonic sequence number
  signature                 // Ed25519(ownerPriv, canonical(envelope without signature))
}
```

The donor verifies, in order: the signature against the owner
public key from the allowlist; the timestamp window; the nonce
against a bounded seen-nonce cache (LRU, 10,000 entries —
replay of a request more than 10,000 requests ago is caught by
the timestamp window instead); and the per-session sequence
number, which must be exactly one more than the last accepted
for that session (a replayed or reordered request fails the
sequence check even inside the timestamp window). A failed check
is answered with a 401-equivalent frame and the session is *not*
retried with the same envelope — the phone must re-sign a fresh
envelope (§6, row 6). Signing is per request, not per session:
a stolen session cannot mint new requests, and a recorded
request cannot be replayed.

### 4.3 Rotation, and what a donor can and cannot learn

- **Owner key rotation.** The owner generates a new keypair,
  publishes the new public key to the allowlist, and re-signs
  donor approvals under it. The old public key stays valid for
  a 24-hour grace period so in-flight sessions finish; after
  that, signatures under the old key are rejected. Rotation is
  a manual, deliberate act — there is no automatic rotation,
  because automatic rotation of the one key that guards the
  mesh would be a footgun.
- **Donor key rotation.** A donor that restarts generates a new
  keypair and must be re-approved by the owner. This is
  intentional: a donor's identity is its key, and a fresh key
  is a new donor until the owner says otherwise.
- **What a donor learns.** The prompt tokens and the generated
  tokens of the sessions it serves — it must, to compute. It
  learns nothing about other donors' sessions, nothing about
  the owner's private key, and nothing about the phone beyond
  its public IP and the requests it serves.
- **What the rendezvous learns.** IP addresses and signaling
  blobs (§2.3). Never prompts, never tokens, never keys.
- **What a network eavesdropper learns.** Ciphertext and
  packet timing. The data channel is DTLS-encrypted; the
  signaling blobs are public network facts.

**Theorem H5 (auth soundness).** Assuming Ed25519 signatures
are unforgeable and nonces are unique per request, a donor
serves a request **if and only if** it carries a valid owner
signature, inside the timestamp window, with a fresh nonce and
the next sequence number for its session.

*Proof.* ($\Rightarrow$) The donor serves only after all four
checks pass (§4.2); the signature check passes only for a
signature under the owner public key, which by unforgeability
only the owner can produce. ($\Leftarrow$) A request with a
valid signature, fresh timestamp, fresh nonce, and correct
sequence passes all four checks by construction. Replay is
excluded twice: the nonce cache rejects a repeated nonce, and
the sequence check rejects a repeated or reordered envelope
even if the nonce cache has evicted it. ∎

The theorem's assumptions are the standard ones for a
signature scheme, and the design does not pretend otherwise:
if the owner's private key leaves the phone, the mesh is open
to whoever holds it, and rotation (§4.3) is the only remedy.
Key storage on the phone — keychain, biometric-gated — is
assumed, not designed here (§8).

---

## 5. Execution path — a prompt's full journey

### 5.1 The journey, step by step

1. **Discover.** The phone `GET`s the donor list from the
   rendezvous Worker (one query, ~34 KB), verifies the owner's
   signature on the allowlist and each donor's signature on its
   record (§2.3), and ranks locally: allowlisted, `hotResident`,
   lowest load.
2. **Signal.** The phone `POST`s a signed SDP offer to the
   Worker for the chosen donor, with its ICE candidates; the
   donor answers the same way (§3.2). The Worker verifies both
   messages are signed by allowlisted keys and holds each blob
   for 60 s.
3. **Connect.** ICE runs: host, then srflx via public STUN,
   then relay via a donor TURN server if needed (§3.2, §3.3).
   The DTLS handshake completes and one ordered reliable data
   channel opens. Setup budget: one ICE exchange, capped at
   10 s per attempt (Theorem H1's stale-entry cost, §2.4).
4. **Request.** The phone sends the signed envelope (§4.2)
   carrying `POST /v1/chat/completions` with the prompt. The
   donor's `ApiServer` handles it exactly as it handles the
   same request over HTTP (Rule 1, §1) — including admission
   control (`DEFAULT_MAX_QUEUE = 32`, §0). An unsigned or
   over-queue request is rejected before any model work.
5. **Compute.** The donor's scheduler runs the request against
   the pooled vRAM hot set (15.53 GiB BF16-native, 7.00 GiB
   mixed-precision — D1.3) and fetches cold experts from
   Hugging Face by per-tensor range on first touch (§0). The
   phone's link is not involved in any of this: weights move
   donor↔HF and donor↔vRAM only.
6. **Stream.** Tokens stream back over the data channel as
   the same SSE frames the HTTP API emits, each carrying a
   per-session token index. The phone renders them as they
   arrive and records the confirmed prefix (§5.3).

### 5.2 Per-token work and the latency budget

The per-token work is DeepSeek's Theorem D1, unchanged by the
endpoint: 16.79B params/token, 31.35 GiB BF16-native (13.33 GiB
mixed-precision) of working set per token, plus 24.00 MiB of
KV + index-key read at $S \ge 1024$ (D2). The endpoint adds
exactly one term to D1's bound (Corollary D1.2): the phone
link. Theorem H3 says what that term is.

**Theorem H3 (the phone link carries tokens, not weights).**
The phone↔donor link carries $O(S + T)$ bytes for a session
with $S$ prompt tokens and $T$ generated tokens — kilobytes
to megabytes — and no weight bytes at all. Therefore relay
latency and phone-link bandwidth are an additive constant on
time-to-first-token and on stream lag, never a per-token
multiplier.

*Proof.* The phone sends the prompt ($S$ tokens, a few KB of
text) and one signed envelope per request, and receives $T$
tokens as SSE frames. All weight movement in the system is
donor↔Hugging Face (cold-expert fetch) and donor↔pooled-vRAM
(hot-set reads), neither of which crosses the phone link — the
phone holds no weights (§1) and the donor never sends a weight
to the phone. Hence the phone link's contribution to the
session is $O(S + T)$ bytes, and a relay delay of $r$ adds
$r$ once to time-to-first-token and $r$ to the delivery lag of
every token — a constant shift of the stream, not a cost per
token. The per-token wall time remains the D1.2 bound:
$W_{\mathrm{tok}} / B_{\mathrm{agg}} + K_{\mathrm{tok}} /
B_{\mathrm{agg}}$ plus compute. ∎

The practical consequence is the one that makes the relay
design viable: a relay that would be fatal for weight
streaming (gigabytes per token through a stranger's machine)
is harmless for token streaming (kilobytes per session). The
relay path costs a constant ~20–100 ms of lag (§3.3) and
nothing else.

**Worked projection (labeled as a projection).** Take the
D1.2 bound with the mixed-precision working set
($W_{\mathrm{tok}} = 13.33$ GiB, $K_{\mathrm{tok}} = 24$ MiB,
so $W + K \approx 13.36$ GiB $\approx 14.34$ GB per token).
At pooled bandwidth $B_{\mathrm{agg}} = 10$ GB/s (assumed: 10
donors at 1 GB/s each), the bound gives $\approx 0.70$ tok/s.
At $B_{\mathrm{agg}} = 100$ GB/s it gives $\approx 7.0$ tok/s;
at $B_{\mathrm{agg}} = 1$ TB/s, $\approx 70$ tok/s. So reaching
frontier speeds (~50–150 tok/s per user, the bar set in
2026-11-22) needs on the order of a terabyte per second of
pooled read bandwidth under this working set — that is the
honest scale of the problem, and the endpoint does not change
it. **The hostless endpoint buys reachability, not speed.**
Speed still comes from donors (D6 placement physics). Any
claim that the endpoint itself makes generation faster would
be false, and this design makes no such claim.

### 5.3 Donor death mid-generation, and Theorem H4

The session is owned by the **phone**, not the donor. The
phone holds the prompt and the confirmed generated prefix;
the donor holds only the in-flight computation. When the
donor dies — detected by the mesh as suspect after 6 s and
dead after 15 s (§0), or by the phone as a stalled data
channel — the stream stops, and the phone resumes by
**resubmit with the transcript**:

1. The phone keeps the confirmed prefix: every SSE frame
   carries a per-session token index, and the phone records
   the highest contiguous index received.
2. On failure the phone re-reads the rendezvous, picks the
   next donor (§2.2), and re-issues the request with the
   full transcript — prompt plus confirmed generated tokens —
   as the new prompt.
3. The new donor re-prefills the transcript (chunked prefill,
   16-row chunks, as built) and continues generation from the
   last confirmed token.
4. The phone dedupes by token index: any token it already
   holds is dropped, so the transcript never contains a
   duplicate.

The KV subtlety is inherited from the mesh, not invented
here: flushed KV chunks survive a worker death in vRAM, but
the chunk table dies with the worker, so the new donor cannot
read the dead worker's sequence (KV-DESIGN.md §7b) — resume
is by re-prefill, not by KV handover, exactly as the mesh's
resubmit contract already requires. Re-prefill reproduces the
KV bit-for-bit (§0), so the resumed generation is identical
to an uninterrupted one, given the same sampling.

**Theorem H4 (resume bound).** A donor death mid-generation
costs the phone at most one rendezvous round-trip, one ICE
setup ($\le 10$ s), and one re-prefill of the transcript.
No generated token is lost and none is duplicated.

*Proof.* The phone holds the confirmed prefix by construction
(step 1 above), so no received token is lost; the new request
carries exactly the prompt plus that prefix, so generation
continues from the last confirmed token; dedupe by token index
(step 4) removes any token received twice across the failure
boundary. The costs are the three steps named: rendezvous
re-read, ICE setup, re-prefill — each bounded as stated. ∎

The same protocol covers the degenerate case: if the donor
dies before the first token, the transcript is just the
prompt, and resume is a fresh request. It also covers the
phone's own network change (Wi-Fi to cellular mid-stream):
ICE restart re-establishes the channel, and if the channel
cannot restart, the transcript resume runs instead. The
phone never has to explain to the user *why* the stream
paused — it reports what it is doing (§6).

---

## 6. Failure modes and fallbacks

No silent failure. Every row states what the phone observes
and what it does next.

| # | Failure | Phone observes | Phone does next |
|---|---|---|---|
| 1 | Rendezvous unreachable (Worker down, free-tier cap hit, phone offline) | Read fails; last good list age shown | Uses cached donor list (24 h TTL); if empty, reports "mesh unreachable — check connection" and stops. No infinite retry. |
| 2 | No donor reachable (empty list, or every attempt fails) | "No donor online", with last-seen donor count and time | Retries with backoff 1 s, 2 s, 5 s, 15 s, 60 s cap, then reports and stops. |
| 3 | Relay-only path | Stream works; a relay indicator is shown | Continues. The added lag is the constant of Theorem H3; the user sees the path, it is not hidden. |
| 4 | Donor death mid-generation | Stream stalls | Transcript resume (Theorem H4) to the next donor. |
| 5 | Signaling failure (Worker drops an SDP blob) | Offer/answer never arrives (timeout 10 s) | Retries signaling 3 times, then tries the next donor. |
| 6 | Auth failure (bad signature, expired owner key, unknown donor key) | 401-equivalent frame with the reason | Reports "key not recognized — re-approve" (owner key) or "donor not approved" (donor key). Never retries the same envelope in a loop. |
| 7 | Expert fetch stall (Hugging Face slow, shard missing) | Stall frame from the donor naming the layer/expert, not silence | Waits while the donor retries with backoff; if the expert is unavailable, the request fails explicitly with which expert stalled. |
| 8 | Phone network change (Wi-Fi → cellular) | Channel drops | ICE restart; if it fails, transcript resume (Theorem H4). |

Row 1's free-tier cap deserves its arithmetic, since it is the
one failure the design's own choices create: the Worker cap is
100,000 requests/day and D1's is 100,000 writes/day (§2.1). A
single phone polling every 30 s uses 2,880 reads/day; the cap
binds only if many phones share one account's Worker, or if
donors exceed $N_{\max}$ (Corollary H1.1). At the cap the Worker
returns an error (Cloudflare's documented behavior), the phone
falls back to its cache, and the failure is visible — the phone
says the registry is over its free limit. The fix at that point
is fewer heartbeats or a second registry, not a paid tier.

---

## 7. Build order

Each step proves one thing and deliberately does not do the
next thing. The first step is small and verifiable on this
host; the last step is the only one that needs a real donor.

**Step 0 — Preconditions (already true).** DeepSeek modules
and the small CED demo model exist; mesh healing and the
resubmit contract exist; binary activation transport exists;
the API and admission control exist. Nothing in this design
assumes work that is not already in the tree, except the items
named in the steps below.

**Step 1 — Bind + auth on the existing API.** Add an explicit
bind-host option to the mesh (default stays `127.0.0.1`;
opt-in to an external address) and to the API (today it
listens on all interfaces by default — make the choice
explicit so loopback-only can be selected deliberately), and
add Ed25519 request verification to the API (§4.2) behind the
existing admission control. *Proves:* auth works and nothing
regresses (existing tests pass). *Does not:* expose anything —
everything is still proven on loopback with a test client.

**Step 2 — Rendezvous Worker + D1.** Deploy the Worker:
donor announce (signature + allowlist verification, §2.3),
phone read (live rows only), 1-minute expiry sweep. Test with
a fake donor record and a forced clock skew; measure the real
read propagation $p$ (assumed seconds, §8). *Proves:*
discovery works and the H1 bound holds with measured $p$.
*Does not:* connect anything.

**Step 3 — Donor-side WebRTC.** A donor process opens a
`RTCPeerConnection` (werift), accepts a data channel, and
answers a signed `/v1/chat/completions` request over it.
Loopback test first: two Node processes on this host connect
over the channel and stream tokens from the demo model.
*Proves:* the donor stack works and Rule 1 holds (same API,
different transport). *Does not:* cross a NAT.

**Step 4 — Phone light client.** DONE 2026-11-29
(`src/transport/phone-client.ts`, `scripts/phone-client.ts`,
`test/phone-client.test.ts`, 11/11 pass): the client generates
and uses the owner's Ed25519 keypair (keygen + JWK export/import,
donor approval signing), fetches the rendezvous donor list and
verifies every record and allowlist entry locally, ranks
(allowlisted, `hotResident`, lowest load), opens a werift data
channel via a pluggable signaling transport (direct donor
signaling for local verification; rendezvous-mediated signaling
is unbuilt — see §8), and streams signed generations. The
two-process live proof ran 2026-11-29 against a live donor
(`scripts/webrtc-donor.ts` + demo-100m): donor signaling ready
in 77,633 ms (serve boot under host load), data channel open in
10,651 ms, 8 tokens in 5,295 ms (TTFT 3,474 ms, 1.51 tok/s),
token texts `"CCCCCCCC"` byte-identical to the same request over
HTTP (Rule 1 PASS). *Proves:* the phone-side protocol works end
to end with the real client code. *Does not:* run on a real
phone (the client ran on Node + werift; iOS Safari interop is
still unproven), cross a NAT, or use the rendezvous for
signaling.

**Step 5 — Relay.** A donor offers TURN (§3.3); force the
relay-only path (`iceTransportPolicy: 'relay'`) and measure
the added latency and the real direct-vs-relay split across
Wi-Fi and cellular. *Proves:* the hard-NAT path works and
Theorem H2's parameters are measured, not assumed. *Does
not:* handle donor death.

**Step 6 — Resume and failure modes.** Kill the donor
mid-generation; the phone resumes by transcript (Theorem H4).
Exercise every row of §6, including the rendezvous-down
fallback and the auth-failure path. *Proves:* the stream
survives everything in the table. *Does not:* claim
full-scale speed.

**Step 7 — End-to-end proof.** Phone on cellular → relay →
donor → DeepSeek demo model → tokens; then the same path
against the real-weights spot check. *Proves:* the whole
thing, over the real networks, with the real model shape.
*Deliberately does not:* claim full-scale tok/s — the
projection of §5.2 stays a projection until a donor pool
exists to measure it on.

**Deliberately not in this design.** No public HTTP endpoint
(no tunnel, no reverse proxy, no ngrok-style service). No
Tailscale inbound (it cannot do it, §0). No cloud VM. No
TURN service operated by the user (relays are donors, §3.3).
No weights on the phone. No multi-user support — one owner,
one allowlist; multi-user is a later design, not a silent
extension of this one.

---

## 8. Honest limits — what the design assumes but does not prove

- **The NAT numbers are published figures, not measurements.**
  The 80–85% STUN / 15–20% TURN split and the >95% with-relay
  success come from secondary sources (docs/research/hostless-numbers.md).
  The claim that a phone on cellular mostly needs the relay is a
  **conjecture** (reasoned from CGNAT/symmetric NAT on carriers,
  unmeasured). Step 5 measures both.
- **D1 read propagation $p$ is assumed small and unmeasured.**
  Theorem H1 carries $p$ as a parameter for exactly this reason.
  If $p$ turned out to be minutes rather than seconds, the H1
  bound loosens and the heartbeat/TTL values in §2.4 would need
  revisiting. Step 2 measures it.
- **werift ↔ iOS Safari data-channel interop is claimed by
  the project, not proven here.** Werift lists Safari among its
  tested interop targets, but this stack, this signaling path,
  and the data-channel-only (no media) shape are unproven until
  step 4 runs them. Step 4 (2026-11-29) proved the protocol with
  the real client code on Node + werift against a live donor —
  the donor side is exercised end to end — but the browser side
  is still unproven: no Safari client has opened this channel.
- **Rendezvous-mediated signaling is unbuilt.** The design's
  `POST /rendezvous/signal` route does not exist in the Worker
  (§3.1); step 4 signals directly to the donor. Until the route
  exists, discovery goes through the rendezvous but signaling
  does not — a phone that only knows a donor from the list has
  no signaling address for it (the donor record carries ICE
  candidates, not a signaling URL).
- **The rendezvous is still keyed to the throwaway test owner
  key** (§2.6). No real donor can be approved until it is
  re-keyed to the user's real owner key, by the procedure in
  §2.6. Nothing in step 4 re-keyed it.
- **The free tier caps the mesh at a few dozen donors**
  (Corollary H1.1: 34 at 30 s heartbeats). The design accepts
  this; a larger mesh needs longer heartbeats or a second
  registry, and the H1 bound loosens accordingly.
- **The relay's trust assumption.** A relay sees ciphertext
  and timing (§3.3, §4.3). The design assumes that is
  acceptable for a personal machine; it does not claim the
  relay learns nothing.
- **Key storage and the approval UX are assumed, not designed.**
  The owner key lives in the phone keychain, biometric-gated,
  and donor approval is a deliberate tap — both are stated as
  requirements, not designed in this document.
- **No donor means no service.** The mesh is only as available
  as its donors. The design does not invent availability: with
  zero live donors the phone correctly reports "no donor
  online" (§6, row 2). The first real donor is still the
  gating event for any live test — this host alone can prove
  steps 1–3, but steps 4–7 need a donor on another network.
- **The endpoint buys reachability, not speed** (§5.2). The
  per-token physics is D1's, and the projection to frontier
  speeds needs ~1 TB/s of pooled bandwidth under the
  mixed-precision working set — a donor-pool result, not an
  endpoint result.

---

## References

- `docs/DEEPSEEK-V41.md` — Theorems D1–D6: per-token working
  set (16.79B params, 31.35 GiB BF16 / 13.33 GiB mixed), hot-set
  floor 15.53 GiB BF16 (D1.3), CSA2 (D2), Engram (D3), DSpark
  (D5), placement physics (D6).
- `docs/RESEARCH.md` — the governing principle (win by doing
  less work per token), theorems P1–P3, S1 (speculative decoding).
- `docs/KV-DESIGN.md` §7b — worker death is resubmit, not
  handover; re-prefill reproduces KV bit-for-bit.
- `docs/DONOR.md` — diskless donor boot; the three blockers
  (loopback bind, Tailscale not connected, inbound unverified).
- `docs/research/hostless-numbers.md` — the sourced numbers
  this design relies on: Cloudflare free-tier limits, werift,
  NAT-traversal figures, public STUN.
- Code: `src/cli.ts:372` (mesh loopback bind),
  `src/api/server.ts:274` (API listen, no host) and `:17-26`
  (routes), `src/contracts.ts:30-31` (heartbeat 6 s / 15 s),
  `src/mesh/protocol.ts:132-134,398-402` (binary frames, mesh
  routes), `src/server/server.ts:51,131,202` (admission control).
- `/opt/hatch/connectors/tailscale/CONNECTOR.md` — the Tailscale
  client makes outgoing TCP connections, accepts none, hosts
  nothing; `serve`/`funnel` unavailable.
