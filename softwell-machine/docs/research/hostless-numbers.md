# Hostless endpoint: sourced numbers

Checked 2026-11-23. These are the external numbers
`docs/HOSTLESS-ENDPOINT.md` relies on. Vendor limits are from the
vendor's own pricing pages; NAT figures are published secondary
figures from several independent sources and are **not** measurements
on this mesh — the design treats them as parameters (Theorem H2)
and step 5 of the build order measures the real ones.

## Cloudflare Workers + D1 free tier (primary rendezvous)

Source: Cloudflare's own pricing pages, checked 2026-11-23.

- Workers Free: 100,000 requests/day (resets 00:00 UTC), 10 ms CPU
  per invocation, no card required. Exceeding the request limit
  returns Error 1027 (or fails open, per route setting).
  - https://developers.cloudflare.com/workers/platform/pricing/
- Workers KV Free: 100,000 keys read/day, 1,000 writes/day,
  1,000 deletes/day, 1,000 list requests/day, 1 GB stored.
  KV is eventually consistent; writes propagate globally on the
  order of a minute.
  - https://developers.cloudflare.com/kv/platform/pricing/
- D1 Free: 5,000,000 rows read/day, 100,000 rows written/day,
  5 GB stored.
  - (Cloudflare Workers pricing page, D1 section — same URL as
    Workers pricing above.)
- Workers Free allows 5 cron triggers.

Why D1 and not KV: the heartbeat arithmetic. One donor
heartbeating every 60 s writes 1,440 rows/day — already over KV's
1,000 writes/day. D1's 100,000 writes/day supports 34 donors at
30 s heartbeats (Corollary H1.1). KV's write budget is the reason
it was rejected; D1's is the reason it was chosen.

## werift — pure-TypeScript WebRTC (donor side)

- What it is: a complete WebRTC implementation in TypeScript for
  Node.js — ICE, DTLS, SCTP, RTP/SRTP — with a browser-compatible
  `RTCPeerConnection` API, STUN and TURN support.
- No native dependencies: pure TypeScript, no C++ addon, no native
  build. That is what makes it acceptable for a repo with zero
  runtime dependencies (it would still be the first runtime
  dependency — the design says so).
- Interop: tested against Chrome, Firefox, Safari, Pion, aiortc.
- License: MIT. Status: actively maintained (latest release
  2026-11-01, last push 2026-11-17 at check time).
- Sources: https://socket.dev/npm/package/werift,
  https://deepwiki.com/shinyoshiaki/werift-webrtc,
  https://shinyoshiaki.github.io/werift-webrtc/website/build/docs/api/

## NAT traversal — published figures (not measured here)

Several independent secondary sources agree on the shape; the
design uses the range, not any one source's exact number.

- STUN hole-punching succeeds for roughly 80–85% of pairs (cone
  NATs, home routers).
- Symmetric NAT / carrier-grade NAT (CGNAT) defeats hole-punching;
  15–20% of pairs need a TURN relay. Pairs where *both* sides are
  behind symmetric NAT have ~0% direct success.
- With a TURN relay available, overall connection success rises
  into the high 90s (above 95%).
- Relay latency penalty: roughly 20–40 ms one-way (10–100 ms
  across sources), depending on relay placement.
- Public STUN: Google's `stun.l.google.com:19302`, free, no auth
  — the standard public default.

Sources:
- https://pkg.go.dev/github.com/opd-ai/venture/pkg/network/federation/webrtc
  (>95% success; STUN 75–85%, TURN 10–15%)
- https://github.com/zjunaidz/vibe-learning-dump/blob/HEAD/WebRTC/03-ice-stun-turn.md
  (STUN ~70–85%, TURN 10–20%)
- https://celloip.com/blog/webrtc-turn-server-production-guide/
  (direct 45–55%, STUN 25–30%, TURN 20–30%; consumer TURN 15–20%)
- https://rtc.wtoolskit.com/blog/stun-vs-turn/
  (STUN ~80%, TURN ~20%)
- https://www.sharepopa.com/blog/webrtc-nat-traversal-stun-turn-datachannels
  (STUN 80–85%, TURN 15–20%)
- https://www.real-time-media-architecture.com/webrtc-protocol-stack-signaling-servers/ice-candidate-gathering-filtering/traversing-symmetric-nat-with-turn-relays/
  (8–20% need a relay; relay adds ~20–40 ms one-way)

## Numbers from the tree (verified from files, not external)

- DeepSeek-V4.1 per-token working set: 16.79B params (2.22% of
  754.64B); 31.35 GiB BF16-native / 13.33 GiB mixed-precision per
  token; always-hot set 15.53 GiB BF16 (7.00 GiB mixed); KV +
  index-key read 24.00 MiB/token at S ≥ 1024; Engram 24 rows per
  layer. Source: `docs/DEEPSEEK-V41.md` Theorem D1, Corollaries
  D1.1–D1.3.
- Heartbeat: suspect after 6 s, dead after 15 s.
  Source: `src/contracts.ts:30-31`.
- Mesh timeout: 30 s per step (chunked prefill fixed the 997-token
  prefill timing out on it). Source: `docs/KV-DESIGN.md`.
- API: no auth middleware; routes listed in `src/api/server.ts:17-26`;
  admission `DEFAULT_MAX_QUEUE = 32` (`src/server/server.ts:51`).
- Mesh binds loopback: `src/cli.ts:372`. API listens on all
  interfaces by default (no host argument, `src/api/server.ts:274`).
- Tailscale client on this VM: outgoing TCP only, accepts none,
  hosts nothing; serve/funnel unavailable. Source:
  `/opt/hatch/connectors/tailscale/CONNECTOR.md`.
