/**
 * softwell-machine — phone light client for the hostless endpoint
 * (docs/HOSTLESS-ENDPOINT.md §1, §2, §3, §4; build step 4).
 *
 * The phone joins the donor mesh directly as a light client: it
 * discovers donors (rendezvous list, verified locally), opens a
 * WebRTC data channel to one, sends a signed generation request
 * using the Step 1 auth envelope, and streams the SSE token stream
 * back. The phone holds no weights and hosts nothing; it initiates
 * every connection and listens on nothing.
 *
 * What this module is:
 *   - Owner keypair: generate / export / import (Ed25519, node:crypto).
 *     The private key lives on the phone — in the keychain,
 *     biometric-gated (§4.3) — and never in this repo. Export here
 *     is a JWK the user copies into their own storage; this module
 *     never writes a key to disk.
 *   - Donor approval: sign an allowlist entry for a donor key
 *     (the signature the rendezvous POST /allowlist expects).
 *   - Discovery: fetch the rendezvous donor list, verify every
 *     record's signature and the owner's signature on the allowlist
 *     entry, drop expired / unsigned / unapproved donors, rank
 *     locally (allowlisted, hotResident, lowest load — §2.2).
 *   - Connection: a werift RTCPeerConnection + one ordered reliable
 *     data channel carrying the Step 3 HTTP-over-channel protocol
 *     (Rule 1: same API, different transport).
 *
 * What this module is NOT (honest gaps, see docs §8):
 *   - Rendezvous-mediated signaling (POST /rendezvous/signal, §3.1)
 *     is not built in the Worker yet, so the client takes a
 *     pluggable SignalTransport. `directSignalTransport` talks to a
 *     donor's own signaling endpoint (the local-verification path,
 *     and the same-LAN path); a rendezvous signal transport is a
 *     follow-up once the Worker route exists.
 *   - The real phone side (iOS Safari RTCPeerConnection) is not
 *     proven here: this client runs on Node + werift, and werift ↔
 *     Safari data-channel interop is claimed by werift, not proven
 *     by this step. The protocol this client speaks is exactly the
 *     protocol a browser client must speak, so the donor side is
 *     already exercised end to end.
 *   - Transcript resume after donor death (Theorem H4) is step 6,
 *     not this module: `generate` is one request on one channel.
 *
 * Node built-ins + werift only. No new dependency.
 */

import {
  createPrivateKey,
  createPublicKey,
  generateKeyPairSync,
  randomUUID,
  sign,
  verify,
  type KeyObject,
} from "node:crypto";
import {
  AUTH_HEADER,
  encodeEnvelopeHeader,
  newNonce,
  parseOwnerPublicKey,
  publicKeyToBase64,
  signEnvelope,
} from "../api/auth.ts";
import {
  applyAnswer,
  createCompleteOffer,
  createPeerConnection,
  loopbackIceConfig,
  SOFTWELL_CHANNEL_LABEL,
  waitForChannelOpen,
  WeriftChannelTransport,
  type IceConfig,
  type SessionDescriptionJson,
} from "./webrtc.ts";
import { ChannelClient } from "./http-over-channel.ts";

/** Default rendezvous URL (the live Step 2 Worker). */
export const RENDEZVOUS_URL =
  "https://softwell-rendezvous.softwell.workers.dev";

/** Public STUN server from the design (§3.2). */
export const PUBLIC_STUN_URL = "stun:stun.l.google.com:19302";

// --- owner keypair ------------------------------------------------------------

/**
 * The owner's Ed25519 keypair. `publicKeyBase64` is base64 of the raw
 * 32-byte public key — the format the rendezvous OWNER_PUBKEY var and
 * the Step 1 --owner-pubkey flag both take.
 */
export interface OwnerKeypair {
  publicKey: KeyObject;
  privateKey: KeyObject;
  publicKeyBase64: string;
}

/** Generate a fresh owner keypair (in memory only — nothing is written). */
export function generateOwnerKeypair(): OwnerKeypair {
  const { publicKey, privateKey } = generateKeyPairSync("ed25519");
  return { publicKey, privateKey, publicKeyBase64: publicKeyToBase64(publicKey) };
}

/**
 * Export the private key as a JWK JSON string, so the owner can copy
 * it into their own storage (on a real phone: the keychain,
 * biometric-gated — §4.3). This is the only supported export: the
 * private key must never be written to a file in this tree, committed,
 * or sent anywhere. Treat the output like a password.
 */
export function exportOwnerPrivateKeyJwk(privateKey: KeyObject): string {
  const jwk = privateKey.export({ format: "jwk" }) as Record<string, unknown>;
  return JSON.stringify(jwk);
}

/** Import a private key previously exported by exportOwnerPrivateKeyJwk. */
export function importOwnerPrivateKeyJwk(jwkJson: string): KeyObject {
  let jwk: unknown;
  try {
    jwk = JSON.parse(jwkJson) as unknown;
  } catch {
    throw new Error("owner private key is not valid JWK JSON");
  }
  if (
    typeof jwk !== "object" ||
    jwk === null ||
    (jwk as { kty?: unknown }).kty !== "OKP" ||
    (jwk as { crv?: unknown }).crv !== "Ed25519" ||
    typeof (jwk as { d?: unknown }).d !== "string"
  ) {
    throw new Error("owner private key JWK must be an Ed25519 key with a private component");
  }
  return createPrivateKey({
    key: jwk,
    format: "jwk",
  } as Parameters<typeof createPrivateKey>[0]);
}

/**
 * Build an OwnerKeypair from an exported private-key JWK. The public
 * key is derived from the private key (never supplied separately, so
 * the pair cannot mismatch).
 */
export function ownerKeypairFromPrivateJwk(jwkJson: string): OwnerKeypair {
  const privateKey = importOwnerPrivateKeyJwk(jwkJson);
  // Derive the public key from the private key's JWK (x only) — the
  // pair can never mismatch, because the public half is not supplied.
  const jwk = privateKey.export({ format: "jwk" }) as { x?: string };
  if (typeof jwk.x !== "string") {
    throw new Error("owner private key JWK has no public component");
  }
  const publicKey = createPublicKey({
    key: { kty: "OKP", crv: "Ed25519", x: jwk.x },
    format: "jwk",
  });
  return { publicKey, privateKey, publicKeyBase64: publicKeyToBase64(publicKey) };
}

/**
 * Approve a donor key: the owner's signature over
 * `softwell-allowlist:v1:<donorPubkeyBase64>` — exactly the body the
 * rendezvous POST /allowlist expects (§2.3). Returns the entry to
 * POST; it carries no secret.
 */
export function approveDonorKey(
  ownerPrivateKey: KeyObject,
  donorPubkeyBase64: string,
): { pubkey: string; signature: string } {
  const message = `softwell-allowlist:v1:${donorPubkeyBase64}`;
  const signature = sign(null, Buffer.from(message, "utf8"), ownerPrivateKey).toString("base64");
  return { pubkey: donorPubkeyBase64, signature };
}

// --- donor records: verification (phone side, §2.3) --------------------------

/**
 * Donor record shapes, mirroring rendezvous/src/record.ts (the source
 * of truth for the canonical string). Kept as a small local copy
 * rather than an import because the rendezvous module targets workerd
 * and lives outside the root tsconfig scope; the tests prove the two
 * sides agree by signing with Web Crypto (the Worker/donor path) and
 * verifying here with node:crypto.
 */
export interface DonorEndpoints {
  srflx: string[];
  relay: string[];
  host: string[];
}

export interface DonorCaps {
  model: string;
  hotResident: boolean;
  vramGiB: number;
  load: number;
  maxSessions: number;
}

export interface DonorRelay {
  offered: boolean;
  maxAllocations: number;
  inUse: number;
}

export interface DonorRecordFields {
  donorId: string;
  pubkey: string;
  endpoints: DonorEndpoints;
  caps: DonorCaps;
  relay: DonorRelay;
}

export interface DonorRecord extends DonorRecordFields {
  allowlisted: boolean;
  expiresAt: number;
  signature: string;
}

export interface AllowlistEntry {
  pubkey: string;
  signature: string;
}

/** The canonical string the owner signs when approving a donor key. */
export function allowlistString(pubkey: string): string {
  return `softwell-allowlist:v1:${pubkey}`;
}

/** Donor id is derived from the donor key: one row per donor key. */
export function donorIdFor(pubkeyBase64: string): string {
  const raw = Buffer.from(pubkeyBase64, "base64");
  return `donor-${raw.toString("base64url").slice(0, 12)}`;
}

/**
 * The canonical serialization of the signed record fields: JSON with
 * the keys in the fixed order of DonorRecordFields. This is the exact
 * byte string the donor's signature covers — it must match
 * rendezvous/src/record.ts canonicalRecordString byte for byte.
 */
export function canonicalRecordString(fields: DonorRecordFields): string {
  return JSON.stringify({
    donorId: fields.donorId,
    pubkey: fields.pubkey,
    endpoints: {
      srflx: fields.endpoints.srflx,
      relay: fields.endpoints.relay,
      host: fields.endpoints.host,
    },
    caps: {
      model: fields.caps.model,
      hotResident: fields.caps.hotResident,
      vramGiB: fields.caps.vramGiB,
      load: fields.caps.load,
      maxSessions: fields.caps.maxSessions,
    },
    relay: {
      offered: fields.relay.offered,
      maxAllocations: fields.relay.maxAllocations,
      inUse: fields.relay.inUse,
    },
  });
}

function isStringArray(value: unknown): value is string[] {
  return Array.isArray(value) && value.every((entry) => typeof entry === "string");
}

function isFiniteNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

/** Structural check of an unknown value as signed donor-record fields. */
export function validateDonorRecordFields(
  value: unknown,
): { ok: true; fields: DonorRecordFields } | { ok: false; reason: string } {
  if (typeof value !== "object" || value === null || Array.isArray(value)) {
    return { ok: false, reason: "record must be a JSON object" };
  }
  const { donorId, pubkey, endpoints, caps, relay } = value as Record<string, unknown>;
  if (typeof donorId !== "string" || donorId.length === 0) {
    return { ok: false, reason: "record donorId must be a non-empty string" };
  }
  if (typeof pubkey !== "string" || pubkey.length === 0) {
    return { ok: false, reason: "record pubkey must be a non-empty string" };
  }
  let pubkeyBytes: Buffer;
  try {
    pubkeyBytes = Buffer.from(pubkey, "base64");
  } catch {
    return { ok: false, reason: "record pubkey is not valid base64" };
  }
  if (pubkeyBytes.length !== 32) {
    return { ok: false, reason: "record pubkey must be 32 bytes" };
  }
  if (donorId !== donorIdFor(pubkey)) {
    return {
      ok: false,
      reason: `record donorId ${JSON.stringify(donorId)} does not match the donor key`,
    };
  }
  if (
    typeof endpoints !== "object" ||
    endpoints === null ||
    !isStringArray((endpoints as Record<string, unknown>).srflx) ||
    !isStringArray((endpoints as Record<string, unknown>).relay) ||
    !isStringArray((endpoints as Record<string, unknown>).host)
  ) {
    return { ok: false, reason: "record endpoints srflx/relay/host must be string arrays" };
  }
  if (
    typeof caps !== "object" ||
    caps === null ||
    typeof (caps as Record<string, unknown>).model !== "string" ||
    typeof (caps as Record<string, unknown>).hotResident !== "boolean" ||
    !isFiniteNumber((caps as Record<string, unknown>).vramGiB) ||
    !isFiniteNumber((caps as Record<string, unknown>).load) ||
    !isFiniteNumber((caps as Record<string, unknown>).maxSessions)
  ) {
    return { ok: false, reason: "record caps are malformed" };
  }
  if (
    typeof relay !== "object" ||
    relay === null ||
    typeof (relay as Record<string, unknown>).offered !== "boolean" ||
    !isFiniteNumber((relay as Record<string, unknown>).maxAllocations) ||
    !isFiniteNumber((relay as Record<string, unknown>).inUse)
  ) {
    return { ok: false, reason: "record relay is malformed" };
  }
  const ep = endpoints as DonorEndpoints;
  const cp = caps as DonorCaps;
  const rl = relay as DonorRelay;
  return {
    ok: true,
    fields: {
      donorId,
      pubkey,
      endpoints: { srflx: ep.srflx, relay: ep.relay, host: ep.host },
      caps: {
        model: cp.model,
        hotResident: cp.hotResident,
        vramGiB: cp.vramGiB,
        load: cp.load,
        maxSessions: cp.maxSessions,
      },
      relay: { offered: rl.offered, maxAllocations: rl.maxAllocations, inUse: rl.inUse },
    },
  };
}

/**
 * Verify a donor's Ed25519 signature over its record fields
 * (node:crypto side of the §2.3 check; the donor signs with Web
 * Crypto, the Worker verifies with Web Crypto, the phone verifies
 * here — all three must agree on the canonical string).
 */
export function verifyDonorRecord(record: DonorRecord): boolean {
  const validated = validateDonorRecordFields(record);
  if (!validated.ok) return false;
  if (typeof record.signature !== "string" || record.signature.length === 0) {
    return false;
  }
  let signature: Buffer;
  try {
    signature = Buffer.from(record.signature, "base64");
  } catch {
    return false;
  }
  if (signature.length !== 64) return false;
  try {
    const publicKey = parseOwnerPublicKey(validated.fields.pubkey);
    return verify(
      null,
      Buffer.from(canonicalRecordString(validated.fields), "utf8"),
      publicKey,
      signature,
    );
  } catch {
    return false;
  }
}

/**
 * Verify the owner's signature on an allowlist entry (§2.3): the
 * phone trusts a donor key only if the owner signed it, and the
 * signature must verify against the owner's public key.
 */
export function verifyAllowlistEntry(
  entry: AllowlistEntry,
  ownerPublicKeyBase64: string,
): boolean {
  let signature: Buffer;
  try {
    signature = Buffer.from(entry.signature, "base64");
  } catch {
    return false;
  }
  if (signature.length !== 64) return false;
  try {
    const ownerPublicKey = parseOwnerPublicKey(ownerPublicKeyBase64);
    return verify(
      null,
      Buffer.from(allowlistString(entry.pubkey), "utf8"),
      ownerPublicKey,
      signature,
    );
  } catch {
    return false;
  }
}

// --- discovery: fetch, verify, rank (§2.2, §2.3) ------------------------------

/** One donor that passed every phone-side check, in ranked order. */
export interface VerifiedDonor {
  record: DonorRecord;
}

/** Why a listed donor was dropped by the phone (diagnostics, §6). */
export interface RejectedDonor {
  donorId: string;
  reason: string;
}

export interface DonorListResult {
  /** Verified, unexpired, allowlisted donors, ranked (§2.2). */
  donors: VerifiedDonor[];
  /** The allowlist rows as fetched (for display/diagnostics). */
  allowlist: AllowlistEntry[];
  /** Donors the rendezvous listed but the phone rejected, with reasons. */
  rejected: RejectedDonor[];
  /** Total rows the rendezvous returned. */
  listed: number;
}

/**
 * Rank verified donors the way the design prescribes (§2.2):
 * allowlisted first (all entries here are allowlisted by
 * construction), hotResident first, lowest load first.
 */
export function rankDonors(donors: VerifiedDonor[]): VerifiedDonor[] {
  return [...donors].sort((a, b) => {
    if (a.record.caps.hotResident !== b.record.caps.hotResident) {
      return a.record.caps.hotResident ? -1 : 1;
    }
    return a.record.caps.load - b.record.caps.load;
  });
}

/**
 * Fetch GET /donors from the rendezvous, verify every record and
 * allowlist entry against `ownerPublicKeyBase64`, drop expired rows
 * by the phone's own clock (§2.4 — the phone does not trust the
 * Worker's filtering), and return the ranked live list. A fetch
 * failure throws; the caller decides the fallback (§6 row 1: cached
 * list, then "mesh unreachable").
 */
export async function fetchDonorList(
  rendezvousUrl: string,
  ownerPublicKeyBase64: string,
  nowMs: number = Date.now(),
): Promise<DonorListResult> {
  const url = rendezvousUrl.replace(/\/+$/, "") + "/donors";
  const res = await fetch(url, { signal: AbortSignal.timeout(10_000) });
  if (!res.ok) {
    throw new Error(`rendezvous GET /donors failed: HTTP ${res.status}`);
  }
  const body = (await res.json()) as {
    donors?: unknown;
    allowlist?: unknown;
  };
  const allowlist: AllowlistEntry[] = Array.isArray(body.allowlist)
    ? (body.allowlist as AllowlistEntry[]).filter(
        (entry) =>
          typeof entry === "object" &&
          entry !== null &&
          typeof (entry as { pubkey?: unknown }).pubkey === "string" &&
          typeof (entry as { signature?: unknown }).signature === "string",
      )
    : [];
  const approvedKeys = new Set<string>();
  for (const entry of allowlist) {
    if (verifyAllowlistEntry(entry, ownerPublicKeyBase64)) {
      approvedKeys.add(entry.pubkey);
    }
  }
  const rows: unknown[] = Array.isArray(body.donors) ? body.donors : [];
  const donors: VerifiedDonor[] = [];
  const rejected: RejectedDonor[] = [];
  for (const row of rows) {
    const donorId =
      typeof row === "object" && row !== null && typeof (row as { donorId?: unknown }).donorId === "string"
        ? (row as { donorId: string }).donorId
        : "(unknown)";
    const record = row as DonorRecord;
    if (typeof record.expiresAt !== "number" || record.expiresAt <= nowMs) {
      rejected.push({ donorId, reason: "record expired" });
      continue;
    }
    if (!verifyDonorRecord(record)) {
      rejected.push({ donorId, reason: "donor signature verification failed" });
      continue;
    }
    if (!approvedKeys.has(record.pubkey)) {
      rejected.push({ donorId, reason: "donor key is not in the owner-signed allowlist" });
      continue;
    }
    donors.push({ record });
  }
  return { donors: rankDonors(donors), allowlist, rejected, listed: rows.length };
}

// --- signaling ----------------------------------------------------------------

/**
 * One SDP offer/answer exchange. The rendezvous-mediated transport
 * (POST /rendezvous/signal, §3.1) is not built in the Worker yet, so
 * this interface is what a future rendezvous transport will
 * implement; today the local-verification path uses
 * directSignalTransport.
 */
export interface SignalTransport {
  exchangeOffer(offer: SessionDescriptionJson): Promise<SessionDescriptionJson>;
}

/**
 * Direct signaling against a donor's own signaling endpoint
 * (scripts/webrtc-donor.ts: POST /signal/offer). Used for the
 * loopback proof and for a donor on the same LAN; the rendezvous is
 * not involved in this path.
 */
export function directSignalTransport(signalUrl: string): SignalTransport {
  const url = signalUrl.replace(/\/+$/, "") + "/signal/offer";
  return {
    async exchangeOffer(offer: SessionDescriptionJson): Promise<SessionDescriptionJson> {
      const res = await fetch(url, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify(offer),
        signal: AbortSignal.timeout(30_000),
      });
      if (!res.ok) {
        throw new Error(`signaling failed: HTTP ${res.status}`);
      }
      const answer = (await res.json()) as SessionDescriptionJson;
      if (answer.type !== "answer" || typeof answer.sdp !== "string") {
        throw new Error("signaling returned a malformed answer");
      }
      return answer;
    },
  };
}

/**
 * ICE config for a real phone client (§3.2): host candidates plus the
 * public STUN server. No loopback, no TURN here — TURN is step 5,
 * and relay-only forcing is a step-5 measurement, not a default.
 */
export function phoneIceConfig(): IceConfig {
  return {
    iceServers: [{ urls: PUBLIC_STUN_URL }],
    iceUseTcp: false,
  };
}

// --- the light client -----------------------------------------------------------

/** Options for PhoneClient.connect. */
export interface PhoneClientConnectOptions {
  ownerKeypair: OwnerKeypair;
  /** How the offer/answer exchange reaches the donor. */
  signal: SignalTransport;
  /**
   * ICE config. Defaults to the loopback config (local verification
   * on this host, where UDP is blocked). A real phone uses
   * phoneIceConfig().
   */
  iceConfig?: IceConfig;
  /** Session id for the Step 1 auth envelope (default: random UUID). */
  sessionId?: string;
  /** Data-channel open timeout (default 30 s; design caps an ICE attempt at 10 s, §2.4). */
  channelOpenTimeoutMs?: number;
}

/** Options for one generation request. */
export interface GenerateOptions {
  maxTokens?: number;
  temperature?: number;
  model?: string;
}

/** The ordered token texts of one SSE data stream. */
export function sseDataToTokenTexts(sseData: string[]): string[] {
  const texts: string[] = [];
  for (const data of sseData) {
    let parsed: unknown;
    try {
      parsed = JSON.parse(data) as unknown;
    } catch {
      continue;
    }
    const content = (parsed as { choices?: { delta?: { content?: string } }[] })
      .choices?.[0]?.delta?.content;
    if (typeof content === "string") texts.push(content);
  }
  return texts;
}

/** The token text of one SSE data payload, or null (finish chunk etc.). */
export function sseDataToTokenText(data: string): string | null {
  let parsed: unknown;
  try {
    parsed = JSON.parse(data) as unknown;
  } catch {
    return null;
  }
  const content = (parsed as { choices?: { delta?: { content?: string } }[] })
    .choices?.[0]?.delta?.content;
  return typeof content === "string" ? content : null;
}

/**
 * The phone light client: one owner keypair, one data-channel
 * session, one signed request at a time (§4.2 — the envelope is
 * per request, with the per-session sequence advancing by one each
 * request; a failed envelope is never retried, the caller signs a
 * fresh one).
 */
export class PhoneClient {
  private readonly ownerKeypair: OwnerKeypair;
  private readonly sessionId: string;
  private readonly pc: ReturnType<typeof createPeerConnection>;
  private readonly channelClient: ChannelClient;
  private seq = 0;
  private closed = false;

  private constructor(
    ownerKeypair: OwnerKeypair,
    sessionId: string,
    pc: ReturnType<typeof createPeerConnection>,
    channelClient: ChannelClient,
  ) {
    this.ownerKeypair = ownerKeypair;
    this.sessionId = sessionId;
    this.pc = pc;
    this.channelClient = channelClient;
  }

  /** The session id this client's envelopes carry. */
  getSessionId(): string {
    return this.sessionId;
  }

  /** The owner's public key (base64), for display / approval flows. */
  getOwnerPublicKeyBase64(): string {
    return this.ownerKeypair.publicKeyBase64;
  }

  /**
   * Discover nothing here — discovery is fetchDonorList; this
   * connects to one donor via the given signaling transport:
   * create the channel, exchange complete SDPs (non-trickle),
   * wait for the channel to open.
   */
  static async connect(options: PhoneClientConnectOptions): Promise<PhoneClient> {
    const iceConfig = options.iceConfig ?? loopbackIceConfig();
    const sessionId = options.sessionId ?? randomUUID();
    const pc = createPeerConnection(iceConfig);
    try {
      const channel = pc.createDataChannel(SOFTWELL_CHANNEL_LABEL, { ordered: true });
      const offer = await createCompleteOffer(pc);
      const answer = await options.signal.exchangeOffer(offer);
      await applyAnswer(pc, answer);
      await waitForChannelOpen(
        channel,
        options.channelOpenTimeoutMs ?? 30_000,
      );
      const channelClient = new ChannelClient(new WeriftChannelTransport(channel));
      return new PhoneClient(options.ownerKeypair, sessionId, pc, channelClient);
    } catch (err) {
      try {
        pc.close();
      } catch {
        // Already closed.
      }
      throw err;
    }
  }

  /**
   * Stream one generation: signs the envelope (next per-session
   * seq), sends POST /v1/chat/completions over the channel, and
   * yields each token text as it arrives. Throws on an HTTP-level
   * failure (401, 404, 503) with the status in the message — the
   * caller must not retry the same envelope (§4.2, §6 row 6).
   */
  async *generate(
    prompt: string,
    opts: GenerateOptions = {},
  ): AsyncGenerator<string> {
    if (this.closed) throw new Error("phone client is closed");
    const body = JSON.stringify({
      ...(opts.model !== undefined ? { model: opts.model } : {}),
      messages: [{ role: "user", content: prompt }],
      max_tokens: opts.maxTokens ?? 8,
      temperature: opts.temperature ?? 0,
      stream: true,
    });
    const envelope = signEnvelope(
      {
        method: "POST",
        path: "/v1/chat/completions",
        body,
        timestamp: Date.now(),
        nonce: newNonce(),
        sessionId: this.sessionId,
        seq: this.seq,
      },
      this.ownerKeypair.privateKey,
    );
    this.seq += 1;
    for await (const data of this.channelClient.requestStream({
      method: "POST",
      path: "/v1/chat/completions",
      headers: { [AUTH_HEADER]: encodeEnvelopeHeader(envelope) },
      body,
    })) {
      const text = sseDataToTokenText(data);
      if (text !== null) yield text;
    }
  }

  /** Convenience: collect one generation into a single string. */
  async generateText(prompt: string, opts: GenerateOptions = {}): Promise<string> {
    let out = "";
    for await (const text of this.generate(prompt, opts)) out += text;
    return out;
  }

  /** Close the peer connection (and with it the data channel). */
  close(): void {
    if (this.closed) return;
    this.closed = true;
    try {
      this.pc.close();
    } catch {
      // Already closed.
    }
  }
}
