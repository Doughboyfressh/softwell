/**
 * softwell-machine — Ed25519 signed-request auth for the API
 * (docs/HOSTLESS-ENDPOINT.md §4, build step 1).
 *
 * Every request the phone sends is an envelope:
 *
 *   {
 *     method, path,             // e.g. POST /v1/chat/completions
 *     bodyHash,                 // SHA-256 hex of the request body bytes
 *     timestamp,                // unix ms; server accepts |now - ts| <= 60 s
 *     nonce,                    // 128-bit random (base64), unique per request
 *     sessionId,                // the session this request belongs to
 *     seq,                      // per-session monotonic sequence number
 *     signature                 // Ed25519(ownerPriv, canonical(envelope without signature))
 *   }
 *
 * The canonical form is JSON.stringify of the seven signed fields in
 * the fixed order above (JSON.stringify preserves insertion order for
 * string keys). The signature covers exactly that string; a signature
 * computed over any other serialization is invalid.
 *
 * Verification order (§4.2, plus the claims-match that binds the
 * envelope to the actual request): envelope shape, method/path/
 * bodyHash match the request, signature against the owner public key,
 * timestamp window, nonce freshness (bounded LRU cache, 10,000
 * entries — a replay older than the cache is caught by the timestamp
 * window instead), per-session sequence number exactly one more than
 * the last accepted for that session (a new session's first request
 * must have seq 0). A failed check is a 401 and the envelope is never
 * retried — the client must sign a fresh one.
 *
 * Keys: the owner public key reaches the server as configuration
 * (CLI --owner-pubkey or SOFTWELL_OWNER_PUBKEY), base64 of the raw
 * 32-byte Ed25519 public key. No private key ever enters this repo,
 * this tree, or any committed file — the private key lives on the
 * phone. Auth is off unless a public key is configured; later steps
 * make it mandatory.
 *
 * Node built-ins only (node:crypto). No new dependency.
 */

import {
  createHash,
  createPublicKey,
  randomBytes,
  sign,
  verify,
  type KeyObject,
} from "node:crypto";

/** Header carrying the base64-encoded envelope JSON. */
export const AUTH_HEADER = "x-softwell-auth";

/** Timestamp window in ms (doc §4.2: |now - ts| <= 60 s). */
export const AUTH_TIMESTAMP_WINDOW_MS = 60_000;

/** Seen-nonce cache size (doc §4.2: LRU, 10,000 entries). */
export const AUTH_NONCE_CACHE_SIZE = 10_000;

/** Per-session sequence-state cache size (sessions evicted oldest-first). */
export const AUTH_SESSION_CACHE_SIZE = 10_000;

/** Sequence number a new session's first request must carry. */
export const AUTH_FIRST_SEQ = 0;

/** The seven fields covered by the signature, in canonical order. */
export interface SignedEnvelopeFields {
  method: string;
  path: string;
  /** SHA-256 hex of the request body bytes ("" for a bodyless request). */
  bodyHash: string;
  /** Unix epoch milliseconds. */
  timestamp: number;
  /** 128-bit random, base64. Unique per request. */
  nonce: string;
  /** The session this request belongs to. */
  sessionId: string;
  /** Per-session monotonic sequence number. */
  seq: number;
}

/** A signed envelope: the signed fields plus their Ed25519 signature (base64). */
export interface SignedEnvelope extends SignedEnvelopeFields {
  signature: string;
}

/** SHA-256 of a string, hex-encoded. */
export function sha256Hex(data: string): string {
  return createHash("sha256").update(data, "utf8").digest("hex");
}

/**
 * The canonical serialization of the signed fields: JSON with the
 * keys in the fixed order of SignedEnvelopeFields. This is the exact
 * byte string the signature covers — both sides must produce it.
 */
export function canonicalEnvelopeString(fields: SignedEnvelopeFields): string {
  return JSON.stringify({
    method: fields.method,
    path: fields.path,
    bodyHash: fields.bodyHash,
    timestamp: fields.timestamp,
    nonce: fields.nonce,
    sessionId: fields.sessionId,
    seq: fields.seq,
  });
}

/**
 * Sign a request. `body` is the exact request body string ("" for a
 * bodyless request); the body hash is computed here so the signer
 * cannot forget it. Returns the full envelope including the signature.
 * Client-side helper: the server never signs.
 */
export function signEnvelope(
  args: {
    method: string;
    path: string;
    body: string;
    timestamp: number;
    nonce: string;
    sessionId: string;
    seq: number;
  },
  privateKey: KeyObject,
): SignedEnvelope {
  const fields: SignedEnvelopeFields = {
    method: args.method,
    path: args.path,
    bodyHash: sha256Hex(args.body),
    timestamp: args.timestamp,
    nonce: args.nonce,
    sessionId: args.sessionId,
    seq: args.seq,
  };
  const signature = sign(
    null,
    Buffer.from(canonicalEnvelopeString(fields), "utf8"),
    privateKey,
  ).toString("base64");
  return { ...fields, signature };
}

/** A fresh 128-bit random nonce, base64. */
export function newNonce(): string {
  return randomBytes(16).toString("base64");
}

/**
 * Parse an owner public key from configuration: base64 of the raw
 * 32-byte Ed25519 public key. Throws on malformed input so a bad key
 * fails startup loudly instead of on the first request.
 */
export function parseOwnerPublicKey(base64: string): KeyObject {
  let raw: Buffer;
  try {
    raw = Buffer.from(base64, "base64");
  } catch {
    throw new Error("owner public key is not valid base64");
  }
  if (raw.length !== 32) {
    throw new Error(
      `owner public key must be 32 bytes (base64 of the raw Ed25519 public key), got ${raw.length}`,
    );
  }
  return createPublicKey({
    key: { kty: "OKP", crv: "Ed25519", x: raw.toString("base64url") },
    format: "jwk",
  });
}

/** Encode a public KeyObject as base64 of the raw 32-byte key (test helper). */
export function publicKeyToBase64(publicKey: KeyObject): string {
  const jwk = publicKey.export({ format: "jwk" }) as { x?: string };
  if (typeof jwk.x !== "string") {
    throw new Error("public key has no JWK x coordinate");
  }
  return Buffer.from(jwk.x, "base64url").toString("base64");
}

/**
 * Decode the auth header: base64 of the envelope JSON. Returns null
 * on any failure (missing header, bad base64, bad JSON) — the caller
 * answers 401.
 */
export function parseEnvelopeHeader(value: string | undefined): unknown {
  if (typeof value !== "string" || value.length === 0) return null;
  try {
    return JSON.parse(Buffer.from(value, "base64").toString("utf8")) as unknown;
  } catch {
    return null;
  }
}

/** Encode an envelope for the auth header. */
export function encodeEnvelopeHeader(envelope: SignedEnvelope): string {
  return Buffer.from(JSON.stringify(envelope), "utf8").toString("base64");
}

/** Result of one verification: ok, or not-ok with the reason for the 401. */
export type AuthVerifyResult =
  | { ok: true }
  | { ok: false; reason: string };

/** Small insertion-ordered bounded map (oldest entry evicted first). */
class BoundedMap<V> {
  private map = new Map<string, V>();
  private readonly cap: number;
  constructor(cap: number) {
    this.cap = cap;
  }

  has(key: string): boolean {
    return this.map.has(key);
  }

  get(key: string): V | undefined {
    const value = this.map.get(key);
    if (value !== undefined) {
      // Refresh: a live session stays live.
      this.map.delete(key);
      this.map.set(key, value);
    }
    return value;
  }

  set(key: string, value: V): void {
    if (this.map.has(key)) this.map.delete(key);
    this.map.set(key, value);
    while (this.map.size > this.cap) {
      const oldest = this.map.keys().next().value as string | undefined;
      if (oldest === undefined) break;
      this.map.delete(oldest);
    }
  }
}

/**
 * Stateful verifier for one owner public key. One instance per server.
 * Holds the seen-nonce cache and the per-session last-accepted
 * sequence numbers; both are bounded, so long-running servers do not
 * grow them without limit.
 */
export interface AuthVerifier {
  verify(
    envelope: unknown,
    method: string,
    path: string,
    bodyHash: string,
  ): AuthVerifyResult;
}

export function createAuthVerifier(ownerPublicKeyBase64: string): AuthVerifier {
  const ownerPublicKey = parseOwnerPublicKey(ownerPublicKeyBase64);
  const seenNonces = new BoundedMap<true>(AUTH_NONCE_CACHE_SIZE);
  const lastSeqBySession = new BoundedMap<number>(AUTH_SESSION_CACHE_SIZE);

  function fail(reason: string): AuthVerifyResult {
    return { ok: false, reason };
  }

  return {
    verify(
      envelope: unknown,
      method: string,
      path: string,
      bodyHash: string,
    ): AuthVerifyResult {
      // 1. Envelope shape.
      if (typeof envelope !== "object" || envelope === null) {
        return fail("auth envelope must be a JSON object");
      }
      const env = envelope as Record<string, unknown>;
      const fields: SignedEnvelopeFields | null =
        typeof env.method === "string" &&
        typeof env.path === "string" &&
        typeof env.bodyHash === "string" &&
        typeof env.timestamp === "number" &&
        Number.isFinite(env.timestamp) &&
        typeof env.nonce === "string" &&
        env.nonce.length > 0 &&
        typeof env.sessionId === "string" &&
        env.sessionId.length > 0 &&
        typeof env.seq === "number" &&
        Number.isInteger(env.seq) &&
        env.seq >= 0
          ? {
              method: env.method,
              path: env.path,
              bodyHash: env.bodyHash,
              timestamp: env.timestamp,
              nonce: env.nonce,
              sessionId: env.sessionId,
              seq: env.seq,
            }
          : null;
      if (fields === null) {
        return fail(
          "auth envelope is missing a field (method, path, bodyHash, timestamp, nonce, sessionId, seq)",
        );
      }
      if (typeof env.signature !== "string" || env.signature.length === 0) {
        return fail("auth envelope is missing its signature");
      }

      // 2. The envelope's claims must match this request — otherwise an
      // envelope signed for one route could be replayed on another.
      if (fields.method !== method) {
        return fail(
          `auth envelope method ${JSON.stringify(fields.method)} does not match request ${method}`,
        );
      }
      if (fields.path !== path) {
        return fail(
          `auth envelope path ${JSON.stringify(fields.path)} does not match request ${path}`,
        );
      }
      if (fields.bodyHash !== bodyHash) {
        return fail("auth envelope bodyHash does not match the request body");
      }

      // 3. Signature against the owner public key.
      let signature: Buffer;
      try {
        signature = Buffer.from(env.signature, "base64");
      } catch {
        return fail("auth signature is not valid base64");
      }
      let signatureOk = false;
      try {
        signatureOk = verify(
          null,
          Buffer.from(canonicalEnvelopeString(fields), "utf8"),
          ownerPublicKey,
          signature,
        );
      } catch {
        signatureOk = false;
      }
      if (!signatureOk) return fail("auth signature verification failed");

      // 4. Timestamp window.
      if (Math.abs(Date.now() - fields.timestamp) > AUTH_TIMESTAMP_WINDOW_MS) {
        return fail("auth timestamp outside the 60 s window");
      }

      // 5. Nonce freshness: a repeated nonce is a replay.
      if (seenNonces.has(fields.nonce)) {
        return fail("auth nonce already seen (replayed request)");
      }

      // 6. Per-session sequence: exactly one more than the last accepted
      // (a new session starts at AUTH_FIRST_SEQ).
      const lastSeq = lastSeqBySession.get(fields.sessionId);
      const expectedSeq =
        lastSeq === undefined ? AUTH_FIRST_SEQ : lastSeq + 1;
      if (fields.seq !== expectedSeq) {
        return fail(
          `auth seq ${fields.seq} for session ${fields.sessionId} is not the expected ${expectedSeq}`,
        );
      }

      // All checks passed: record the nonce and the sequence number.
      seenNonces.set(fields.nonce, true);
      lastSeqBySession.set(fields.sessionId, fields.seq);
      return { ok: true };
    },
  };
}
