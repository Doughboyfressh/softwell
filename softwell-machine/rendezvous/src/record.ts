/**
 * softwell-machine — rendezvous record types, canonical signing,
 * and Ed25519 verification (docs/HOSTLESS-ENDPOINT.md §2).
 *
 * The rendezvous is untrusted: it can lie about liveness, but it
 * cannot forge a donor, because every record is signed and both the
 * Worker and the phone verify. Signing uses Web Crypto
 * (globalThis.crypto.subtle), which exists in Cloudflare Workers
 * and in Node >= 18 — the same code path runs in production and in
 * the local tests, so the tests exercise the real verification.
 *
 * No Buffer, no node:crypto here: this file must run in workerd.
 * Base64 helpers use atob/btoa, which exist in both runtimes.
 */

/** Server-reflexive / relay / host ICE candidates the donor gathered itself. */
export interface DonorEndpoints {
  srflx: string[];
  relay: string[];
  host: string[];
}

/** What the donor serves and how loaded it is. */
export interface DonorCaps {
  /** Model id served, e.g. "deepseek-v4.1-flash-1017-obliterated". */
  model: string;
  /** Is the always-hot set pinned in this donor's vRAM? */
  hotResident: boolean;
  /** Pooled vRAM this donor contributes, GiB. */
  vramGiB: number;
  /** 0..1, current admitted-queue fraction (admission control). */
  load: number;
  /** Concurrent light-client sessions this donor accepts. */
  maxSessions: number;
}

/** Relay capacity — a first-class field: Theorem H2 depends on it. */
export interface DonorRelay {
  offered: boolean;
  maxAllocations: number;
  inUse: number;
}

/** The five fields the donor signs, in canonical order. */
export interface DonorRecordFields {
  donorId: string;
  /** Donor's Ed25519 public key, base64 of the raw 32 bytes. */
  pubkey: string;
  endpoints: DonorEndpoints;
  caps: DonorCaps;
  relay: DonorRelay;
}

/** A full stored record: signed fields + Worker-set fields + signature. */
export interface DonorRecord extends DonorRecordFields {
  /** The owner's signature over this donor key is on file (§2.3). */
  allowlisted: boolean;
  /** Server-set expiry: now + T at write time. */
  expiresAt: number;
  /** Donor's Ed25519 signature over canonicalRecordString(fields). */
  signature: string;
}

/** One allowlist row: donor pubkey + owner's signature over it. */
export interface AllowlistEntry {
  pubkey: string;
  /** Owner's Ed25519 signature over allowlistString(pubkey). */
  signature: string;
}

/** Canonical string the owner signs when approving a donor key. */
export function allowlistString(pubkey: string): string {
  return `softwell-allowlist:v1:${pubkey}`;
}

/** Donor id is derived from the donor key: one row per donor key. */
export function donorIdFor(pubkeyBase64: string): string {
  const raw = base64Decode(pubkeyBase64);
  return `donor-${base64UrlEncode(raw).slice(0, 12)}`;
}

/** Base64 (standard alphabet) of bytes. */
export function base64Encode(bytes: Uint8Array): string {
  let binary = "";
  for (let i = 0; i < bytes.length; i += 0x8000) {
    binary += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  }
  return btoa(binary);
}

/** Base64url (no padding) of bytes. */
export function base64UrlEncode(bytes: Uint8Array): string {
  return base64Encode(bytes).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

/** Decode standard base64 (or base64url) to bytes. Throws on bad input. */
export function base64Decode(input: string): Uint8Array {
  const normalized = input.replace(/-/g, "+").replace(/_/g, "/");
  const padded = normalized + "=".repeat((4 - (normalized.length % 4)) % 4);
  const binary = atob(padded);
  const out = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) {
    out[i] = binary.charCodeAt(i);
  }
  return out;
}

/**
 * The canonical serialization of the signed fields: JSON with the
 * keys in the fixed order of DonorRecordFields, rebuilt from the
 * parsed fields (never re-serialized from raw request bytes, so the
 * request's key order cannot matter). This is the exact byte string
 * the donor's signature covers.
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

function utf8(input: string): Uint8Array<ArrayBuffer> {
  return new TextEncoder().encode(input);
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isStringArray(value: unknown): value is string[] {
  return (
    Array.isArray(value) &&
    value.every((entry) => typeof entry === "string")
  );
}

function isFiniteNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

/**
 * Strictly validate an unknown value as the signed donor-record
 * fields. Returns the fields, or the reason the record is malformed.
 * The signature itself is checked separately (it is not one of the
 * signed fields).
 */
export function validateRecordFields(
  value: unknown,
): { ok: true; fields: DonorRecordFields } | { ok: false; reason: string } {
  if (!isRecord(value)) return { ok: false, reason: "record must be a JSON object" };
  const { donorId, pubkey, endpoints, caps, relay } = value;
  if (typeof donorId !== "string" || donorId.length === 0) {
    return { ok: false, reason: "record donorId must be a non-empty string" };
  }
  if (typeof pubkey !== "string" || pubkey.length === 0) {
    return { ok: false, reason: "record pubkey must be a non-empty string" };
  }
  let pubkeyBytes: Uint8Array;
  try {
    pubkeyBytes = base64Decode(pubkey);
  } catch {
    return { ok: false, reason: "record pubkey is not valid base64" };
  }
  if (pubkeyBytes.length !== 32) {
    return { ok: false, reason: "record pubkey must be 32 bytes" };
  }
  if (donorId !== donorIdFor(pubkey)) {
    return {
      ok: false,
      reason: `record donorId ${JSON.stringify(donorId)} does not match the donor key (expected ${donorIdFor(pubkey)})`,
    };
  }
  if (!isRecord(endpoints)) {
    return { ok: false, reason: "record endpoints must be an object" };
  }
  if (
    !isStringArray(endpoints.srflx) ||
    !isStringArray(endpoints.relay) ||
    !isStringArray(endpoints.host)
  ) {
    return {
      ok: false,
      reason: "record endpoints srflx/relay/host must be string arrays",
    };
  }
  if (!isRecord(caps)) {
    return { ok: false, reason: "record caps must be an object" };
  }
  if (typeof caps.model !== "string" || caps.model.length === 0) {
    return { ok: false, reason: "record caps.model must be a non-empty string" };
  }
  if (typeof caps.hotResident !== "boolean") {
    return { ok: false, reason: "record caps.hotResident must be a boolean" };
  }
  if (!isFiniteNumber(caps.vramGiB) || caps.vramGiB < 0) {
    return { ok: false, reason: "record caps.vramGiB must be a non-negative number" };
  }
  if (!isFiniteNumber(caps.load) || caps.load < 0 || caps.load > 1) {
    return { ok: false, reason: "record caps.load must be a number in 0..1" };
  }
  if (!isFiniteNumber(caps.maxSessions) || !Number.isInteger(caps.maxSessions) || caps.maxSessions < 0) {
    return { ok: false, reason: "record caps.maxSessions must be a non-negative integer" };
  }
  if (!isRecord(relay)) {
    return { ok: false, reason: "record relay must be an object" };
  }
  if (typeof relay.offered !== "boolean") {
    return { ok: false, reason: "record relay.offered must be a boolean" };
  }
  if (
    !isFiniteNumber(relay.maxAllocations) ||
    !Number.isInteger(relay.maxAllocations) ||
    relay.maxAllocations < 0
  ) {
    return { ok: false, reason: "record relay.maxAllocations must be a non-negative integer" };
  }
  if (
    !isFiniteNumber(relay.inUse) ||
    !Number.isInteger(relay.inUse) ||
    relay.inUse < 0
  ) {
    return { ok: false, reason: "record relay.inUse must be a non-negative integer" };
  }
  return {
    ok: true,
    fields: {
      donorId,
      pubkey,
      endpoints: {
        srflx: endpoints.srflx,
        relay: endpoints.relay,
        host: endpoints.host,
      },
      caps: {
        model: caps.model,
        hotResident: caps.hotResident,
        vramGiB: caps.vramGiB,
        load: caps.load,
        maxSessions: caps.maxSessions,
      },
      relay: {
        offered: relay.offered,
        maxAllocations: relay.maxAllocations,
        inUse: relay.inUse,
      },
    },
  };
}

/** Import a base64 Ed25519 public key (raw 32 bytes) for verification. */
export async function importPublicKey(base64: string): Promise<CryptoKey> {
  const raw = base64Decode(base64);
  if (raw.length !== 32) {
    throw new Error("public key must be 32 bytes");
  }
  return globalThis.crypto.subtle.importKey("raw", raw.buffer as ArrayBuffer, "Ed25519", true, [
    "verify",
  ]);
}

/** Sign the canonical record string with a donor private key. */
export async function signRecord(
  fields: DonorRecordFields,
  privateKey: CryptoKey,
): Promise<string> {
  const signature = await globalThis.crypto.subtle.sign(
    "Ed25519",
    privateKey,
    utf8(canonicalRecordString(fields)),
  );
  return base64Encode(new Uint8Array(signature));
}

/** Verify a donor's signature over its record fields. */
export async function verifyRecordSignature(
  fields: DonorRecordFields,
  signatureBase64: string,
): Promise<boolean> {
  let signature: Uint8Array;
  try {
    signature = base64Decode(signatureBase64);
  } catch {
    return false;
  }
  if (signature.length !== 64) return false;
  try {
    const publicKey = await importPublicKey(fields.pubkey);
    return await globalThis.crypto.subtle.verify(
      "Ed25519",
      publicKey,
      signature.buffer as ArrayBuffer,
      utf8(canonicalRecordString(fields)),
    );
  } catch {
    return false;
  }
}

/** Sign an allowlist entry with the owner private key. */
export async function signAllowlistEntry(
  pubkey: string,
  ownerPrivateKey: CryptoKey,
): Promise<string> {
  const signature = await globalThis.crypto.subtle.sign(
    "Ed25519",
    ownerPrivateKey,
    utf8(allowlistString(pubkey)),
  );
  return base64Encode(new Uint8Array(signature));
}

/** Verify the owner's signature on an allowlist entry. */
export async function verifyAllowlistEntry(
  pubkey: string,
  signatureBase64: string,
  ownerPublicKey: CryptoKey,
): Promise<boolean> {
  let signature: Uint8Array;
  try {
    signature = base64Decode(signatureBase64);
  } catch {
    return false;
  }
  if (signature.length !== 64) return false;
  try {
    return await globalThis.crypto.subtle.verify(
      "Ed25519",
      ownerPublicKey,
      signature.buffer as ArrayBuffer,
      utf8(allowlistString(pubkey)),
    );
  } catch {
    return false;
  }
}
