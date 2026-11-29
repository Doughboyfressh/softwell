/**
 * softwell-machine — rendezvous handler logic
 * (docs/HOSTLESS-ENDPOINT.md §2, build step 2).
 *
 * The handler is pure logic over a minimal D1 interface, so the
 * same code runs in the Worker (real D1) and in the local tests
 * (an in-memory fake implementing exactly the queries used here).
 * Nothing in this file touches the network, the filesystem, or
 * Node APIs — it must run in workerd.
 *
 * Time is injected (`nowMs`) so tests can force clock skew: the
 * Worker sets expiry by its own clock (§2.4), and the read filters
 * by the same clock. A phone whose clock is skewed sees the same
 * rows with its own expiry check; that is the client's job, and
 * the H1 window bounds the cost.
 */

import {
  allowlistString,
  donorIdFor,
  importPublicKey,
  validateRecordFields,
  verifyAllowlistEntry,
  verifyRecordSignature,
  type AllowlistEntry,
  type DonorRecord,
} from "./record.ts";

/** Donor record lifetime: T = 120 s (doc §2.4). */
export const DONOR_TTL_MS = 120_000;

/** Heartbeat interval donors renew at: h = 30 s (doc §2.4). */
export const HEARTBEAT_MS = 30_000;

/**
 * The only D1 surface the handler uses. The real D1Database
 * satisfies this structurally (prepare/bind/run/all/first); the
 * local test fake implements exactly these queries.
 */
export interface D1StmtLike {
  bind(...args: unknown[]): D1StmtLike;
  run(): Promise<{ success: boolean; meta: { changes: number } }>;
  all<T = Record<string, unknown>>(): Promise<{ results: T[] }>;
  first<T = Record<string, unknown>>(): Promise<T | null>;
}

export interface D1Like {
  prepare(query: string): D1StmtLike;
}

/** What the Worker needs from its environment. */
export interface RendezvousEnv {
  db: D1Like;
  /** Owner public key, base64 of the raw 32-byte Ed25519 key (§4). */
  ownerPublicKey: string;
}

/** One handler result: an HTTP status and a JSON body. */
export interface HandlerResult {
  status: number;
  body: Record<string, unknown>;
}

function ok(body: Record<string, unknown>, status = 200): HandlerResult {
  return { status, body };
}

function fail(status: number, error: string): HandlerResult {
  return { status, body: { ok: false, error } };
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/**
 * Announce a donor record (PUT /donors).
 *
 * Verifies, in order: the record's shape, the donor's signature
 * over the canonical record (§2.2), and the donor key against the
 * owner-signed allowlist (§2.3). On success the row is upserted
 * with a server-set expiry (now + T) — the donor never sets its
 * own expiry, so a skewed donor clock cannot extend its listing.
 *
 * Known limitation, flagged for a later step (not fixed here):
 * the signed record carries no timestamp or nonce, so a replayed
 * announce re-upserts the same record with a fresh expiry. An
 * attacker replaying a captured record could keep a dead donor
 * listed past the H1 window. The cost per attempt is still
 * bounded (one ICE timeout, §2.4), but H1's proof assumes donors
 * renew and die — a replay breaks that premise. The fix is an
 * `announcedAt` field in the signed record plus a staleness
 * window; that is a schema change for the parent to approve,
 * not a silent addition here.
 */
export async function handleAnnounce(
  env: RendezvousEnv,
  body: unknown,
  nowMs: number,
): Promise<HandlerResult> {
  if (!isRecord(body)) {
    return fail(400, "announce body must be a JSON object");
  }
  if (typeof body.signature !== "string" || body.signature.length === 0) {
    return fail(400, "announce record is missing its signature");
  }
  const validated = validateRecordFields(body);
  if (!validated.ok) {
    return fail(400, validated.reason);
  }
  const fields = validated.fields;

  const signatureOk = await verifyRecordSignature(fields, body.signature);
  if (!signatureOk) {
    return fail(401, "donor signature verification failed");
  }

  const allowlistRow = await env.db
    .prepare("SELECT signature FROM allowlist WHERE pubkey = ?")
    .bind(fields.pubkey)
    .first<{ signature: string }>();
  if (allowlistRow === null) {
    return fail(403, "donor key is not in the owner allowlist");
  }

  const expiresAt = nowMs + DONOR_TTL_MS;
  const record: DonorRecord = {
    ...fields,
    allowlisted: true,
    expiresAt,
    signature: body.signature,
  };
  await env.db
    .prepare(
      "INSERT INTO donors (donor_id, pubkey, record_json, expires_at) VALUES (?, ?, ?, ?) " +
        "ON CONFLICT(donor_id) DO UPDATE SET pubkey = excluded.pubkey, record_json = excluded.record_json, expires_at = excluded.expires_at",
    )
    .bind(fields.donorId, fields.pubkey, JSON.stringify(record), expiresAt)
    .run();
  return ok({ ok: true, donorId: fields.donorId, expiresAt });
}

/**
 * Read the donor list (GET /donors). Returns live rows only —
 * expired rows are filtered here even if the sweep has not run
 * yet — plus the allowlist, so the phone can re-verify the
 * owner's signature on each donor key (§2.3) without a second
 * request.
 */
export async function handleRead(
  env: RendezvousEnv,
  nowMs: number,
): Promise<HandlerResult> {
  const rows = await env.db
    .prepare(
      "SELECT record_json FROM donors WHERE expires_at > ? ORDER BY donor_id",
    )
    .bind(nowMs)
    .all<{ record_json: string }>();
  const donors: DonorRecord[] = [];
  for (const row of rows.results) {
    try {
      donors.push(JSON.parse(row.record_json) as DonorRecord);
    } catch {
      // A corrupt stored row is skipped, never served.
    }
  }
  const allowlistRows = await env.db
    .prepare("SELECT pubkey, signature FROM allowlist ORDER BY pubkey")
    .bind()
    .all<{ pubkey: string; signature: string }>();
  const allowlist: AllowlistEntry[] = allowlistRows.results.map((row) => ({
    pubkey: row.pubkey,
    signature: row.signature,
  }));
  return ok({ ok: true, donors, allowlist });
}

/**
 * Approve a donor key (POST /allowlist). The owner signs
 * `softwell-allowlist:v1:<pubkey>` with the owner key; the
 * Worker verifies against the configured owner public key.
 * One row per donor key; re-approval replaces the signature.
 */
export async function handleAllowlistAdd(
  env: RendezvousEnv,
  body: unknown,
  nowMs: number,
): Promise<HandlerResult> {
  if (!isRecord(body)) {
    return fail(400, "allowlist body must be a JSON object");
  }
  const { pubkey, signature } = body;
  if (typeof pubkey !== "string" || pubkey.length === 0) {
    return fail(400, "allowlist entry pubkey must be a non-empty string");
  }
  if (typeof signature !== "string" || signature.length === 0) {
    return fail(400, "allowlist entry is missing its signature");
  }
  let ownerPublicKey: CryptoKey;
  try {
    ownerPublicKey = await importPublicKey(env.ownerPublicKey);
  } catch {
    return fail(500, "rendezvous owner public key is not configured correctly");
  }
  const okSignature = await verifyAllowlistEntry(pubkey, signature, ownerPublicKey);
  if (!okSignature) {
    return fail(401, "owner signature verification failed");
  }
  await env.db
    .prepare(
      "INSERT INTO allowlist (pubkey, signature, added_at) VALUES (?, ?, ?) " +
        "ON CONFLICT(pubkey) DO UPDATE SET signature = excluded.signature, added_at = excluded.added_at",
    )
    .bind(pubkey, signature, nowMs)
    .run();
  return ok({ ok: true, pubkey });
}

/**
 * Expiry sweep (1-minute cron trigger, §2.4). Deletes rows past
 * their TTL. Read filtering makes the sweep an optimization, not
 * a correctness requirement — a row the sweep missed is still
 * never served.
 */
export async function handleSweep(
  env: RendezvousEnv,
  nowMs: number,
): Promise<HandlerResult> {
  const result = await env.db
    .prepare("DELETE FROM donors WHERE expires_at <= ?")
    .bind(nowMs)
    .run();
  return ok({ ok: true, deleted: result.meta.changes });
}

/** Re-exported for callers that need the derived donor id. */
export { donorIdFor };
export { allowlistString };
