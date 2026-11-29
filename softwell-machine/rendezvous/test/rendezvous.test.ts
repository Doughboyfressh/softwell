/**
 * softwell-machine — rendezvous Worker tests (build step 2).
 *
 * The handler is pure logic over a minimal D1 interface, so these
 * tests run it against an in-memory fake implementing exactly the
 * queries the handler issues — no wrangler, no miniflare, no
 * Cloudflare account needed. The fake is a test double for those
 * queries only, not a SQL engine.
 *
 * All keys are ephemeral in-test keypairs (Web Crypto subtle —
 * the same code path the Worker uses in production). No private
 * key ever touches a file.
 *
 * Run: node --test rendezvous/test/rendezvous.test.ts
 * Typecheck: npx tsc -p rendezvous/tsconfig.json --noEmit
 */

import test from "node:test";
import assert from "node:assert/strict";
import {
  handleAllowlistAdd,
  handleAnnounce,
  handleRead,
  handleSweep,
  DONOR_TTL_MS,
  type D1Like,
  type D1StmtLike,
  type RendezvousEnv,
} from "../src/handler.ts";
import {
  base64Encode,
  donorIdFor,
  signAllowlistEntry,
  signRecord,
  type DonorRecordFields,
} from "../src/record.ts";
import worker from "../src/index.ts";

/* ------------------------------------------------------------------ */
/* Fake D1: in-memory tables, only the handler's six queries.          */
/* ------------------------------------------------------------------ */

interface DonorRow {
  donor_id: string;
  pubkey: string;
  record_json: string;
  expires_at: number;
}

interface AllowlistRow {
  pubkey: string;
  signature: string;
  added_at: number;
}

class FakeStmt implements D1StmtLike {
  private readonly db: FakeD1;
  private readonly query: string;
  private args: unknown[] = [];

  constructor(db: FakeD1, query: string) {
    this.db = db;
    this.query = query;
  }

  bind(...args: unknown[]): D1StmtLike {
    this.args = args;
    return this;
  }

  async run(): Promise<{ success: boolean; meta: { changes: number } }> {
    return { success: true, meta: { changes: this.db.runQuery(this.query, this.args) } };
  }

  async all<T = Record<string, unknown>>(): Promise<{ results: T[] }> {
    return { results: this.db.allQuery(this.query, this.args) as T[] };
  }

  async first<T = Record<string, unknown>>(): Promise<T | null> {
    const results = this.db.allQuery(this.query, this.args) as T[];
    return results.length > 0 ? (results[0] as T) : null;
  }
}

class FakeD1 implements D1Like {
  donors = new Map<string, DonorRow>();
  allowlist = new Map<string, AllowlistRow>();

  prepare(query: string): D1StmtLike {
    return new FakeStmt(this, query);
  }

  /** Executes a write query; returns the number of rows changed. */
  runQuery(query: string, args: unknown[]): number {
    if (query.startsWith("INSERT INTO donors")) {
      const [donorId, pubkey, recordJson, expiresAt] = args as [
        string,
        string,
        string,
        number,
      ];
      this.donors.set(donorId, {
        donor_id: donorId,
        pubkey,
        record_json: recordJson,
        expires_at: expiresAt,
      });
      return 1;
    }
    if (query.startsWith("INSERT INTO allowlist")) {
      const [pubkey, signature, addedAt] = args as [string, string, number];
      this.allowlist.set(pubkey, { pubkey, signature, added_at: addedAt });
      return 1;
    }
    if (query.startsWith("DELETE FROM donors")) {
      const [nowMs] = args as [number];
      let deleted = 0;
      for (const [id, row] of this.donors) {
        if (row.expires_at <= nowMs) {
          this.donors.delete(id);
          deleted++;
        }
      }
      return deleted;
    }
    throw new Error(`fake D1: unsupported write query: ${query}`);
  }

  /** Executes a read query; returns rows in the handler's order. */
  allQuery(query: string, args: unknown[]): Record<string, unknown>[] {
    if (query.startsWith("SELECT signature FROM allowlist")) {
      const [pubkey] = args as [string];
      const row = this.allowlist.get(pubkey);
      return row === undefined ? [] : [{ signature: row.signature }];
    }
    if (query.startsWith("SELECT record_json FROM donors")) {
      const [nowMs] = args as [number];
      return [...this.donors.values()]
        .filter((row) => row.expires_at > nowMs)
        .sort((a, b) => (a.donor_id < b.donor_id ? -1 : 1))
        .map((row) => ({ record_json: row.record_json }));
    }
    if (query.startsWith("SELECT pubkey, signature FROM allowlist")) {
      return [...this.allowlist.values()]
        .sort((a, b) => (a.pubkey < b.pubkey ? -1 : 1))
        .map((row) => ({ pubkey: row.pubkey, signature: row.signature }));
    }
    throw new Error(`fake D1: unsupported read query: ${query}`);
  }
}

/* ------------------------------------------------------------------ */
/* Helpers: ephemeral keypairs and signed records.                     */
/* ------------------------------------------------------------------ */

async function makeKeypair(): Promise<{
  privateKey: CryptoKey;
  publicKeyBase64: string;
}> {
  const pair = await globalThis.crypto.subtle.generateKey(
    { name: "Ed25519" },
    true,
    ["sign", "verify"],
  );
  const raw = await globalThis.crypto.subtle.exportKey("raw", pair.publicKey);
  return {
    privateKey: pair.privateKey,
    publicKeyBase64: base64Encode(new Uint8Array(raw)),
  };
}

function makeFields(pubkey: string): DonorRecordFields {
  return {
    donorId: donorIdFor(pubkey),
    pubkey,
    endpoints: {
      srflx: ["203.0.113.7:50001"],
      relay: ["203.0.113.7:50002"],
      host: ["192.168.1.10:8420"],
    },
    caps: {
      model: "deepseek-v4.1-flash-1017-obliterated",
      hotResident: true,
      vramGiB: 19.5,
      load: 0.1,
      maxSessions: 4,
    },
    relay: { offered: true, maxAllocations: 8, inUse: 0 },
  };
}

async function setup(): Promise<{
  env: RendezvousEnv;
  db: FakeD1;
  owner: { privateKey: CryptoKey; publicKeyBase64: string };
  donor: { privateKey: CryptoKey; publicKeyBase64: string };
}> {
  const db = new FakeD1();
  const owner = await makeKeypair();
  const donor = await makeKeypair();
  const env: RendezvousEnv = { db, ownerPublicKey: owner.publicKeyBase64 };
  return { env, db, owner, donor };
}

async function approve(env: RendezvousEnv, ownerPrivateKey: CryptoKey, donorPubkey: string, nowMs: number) {
  const signature = await signAllowlistEntry(donorPubkey, ownerPrivateKey);
  const result = await handleAllowlistAdd(env, { pubkey: donorPubkey, signature }, nowMs);
  assert.equal(result.status, 200, `allowlist add should succeed: ${JSON.stringify(result.body)}`);
}

async function announceSigned(
  env: RendezvousEnv,
  fields: DonorRecordFields,
  privateKey: CryptoKey,
  nowMs: number,
) {
  const signature = await signRecord(fields, privateKey);
  return handleAnnounce(env, { ...fields, signature }, nowMs);
}

/* ------------------------------------------------------------------ */
/* Tests.                                                              */
/* ------------------------------------------------------------------ */

const T0 = 1_793_000_000_000; // fixed clock: tests force skew by moving it

test("announce accepted for an allowlisted donor; read returns it with the allowlist", async () => {
  const { env, owner, donor } = await setup();
  await approve(env, owner.privateKey, donor.publicKeyBase64, T0);
  const fields = makeFields(donor.publicKeyBase64);
  const announced = await announceSigned(env, fields, donor.privateKey, T0);
  assert.equal(announced.status, 200);
  assert.equal(announced.body.donorId, fields.donorId);
  assert.equal(announced.body.expiresAt, T0 + DONOR_TTL_MS);

  const read = await handleRead(env, T0);
  assert.equal(read.status, 200);
  const donors = read.body.donors as unknown[];
  assert.equal(donors.length, 1);
  const record = donors[0] as Record<string, unknown>;
  assert.equal(record.donorId, fields.donorId);
  assert.equal(record.allowlisted, true);
  assert.equal(record.expiresAt, T0 + DONOR_TTL_MS);
  const allowlist = read.body.allowlist as unknown[];
  assert.equal(allowlist.length, 1);
  assert.equal((allowlist[0] as Record<string, unknown>).pubkey, donor.publicKeyBase64);
});

test("announce with a bad signature is rejected 401 and stores nothing", async () => {
  const { env, owner, donor } = await setup();
  await approve(env, owner.privateKey, donor.publicKeyBase64, T0);
  const fields = makeFields(donor.publicKeyBase64);
  const signature = await signRecord(fields, donor.privateKey);
  // Tamper after signing: the load the donor signed is no longer the load sent.
  const tampered = { ...fields, caps: { ...fields.caps, load: 0.9 }, signature };
  const result = await handleAnnounce(env, tampered, T0);
  assert.equal(result.status, 401);
  const read = await handleRead(env, T0);
  assert.equal((read.body.donors as unknown[]).length, 0);
});

test("announce from a donor not in the allowlist is rejected 403 and stores nothing", async () => {
  const { env, donor } = await setup();
  const fields = makeFields(donor.publicKeyBase64);
  const result = await announceSigned(env, fields, donor.privateKey, T0);
  assert.equal(result.status, 403);
  const read = await handleRead(env, T0);
  assert.equal((read.body.donors as unknown[]).length, 0);
});

test("announce with a malformed record is rejected 400", async () => {
  const { env, owner, donor } = await setup();
  await approve(env, owner.privateKey, donor.publicKeyBase64, T0);
  const fields = makeFields(donor.publicKeyBase64);
  const signature = await signRecord(fields, donor.privateKey);

  const missingSignature = await handleAnnounce(env, { ...fields }, T0);
  assert.equal(missingSignature.status, 400);

  const wrongId = await handleAnnounce(
    env,
    { ...fields, donorId: "donor-someone-else", signature },
    T0,
  );
  assert.equal(wrongId.status, 400);

  const badLoad = await handleAnnounce(
    env,
    { ...fields, caps: { ...fields.caps, load: 1.5 }, signature },
    T0,
  );
  assert.equal(badLoad.status, 400);

  const read = await handleRead(env, T0);
  assert.equal((read.body.donors as unknown[]).length, 0);
});

test("re-announce renews the expiry (heartbeat)", async () => {
  const { env, owner, donor } = await setup();
  await approve(env, owner.privateKey, donor.publicKeyBase64, T0);
  const fields = makeFields(donor.publicKeyBase64);
  const first = await announceSigned(env, fields, donor.privateKey, T0);
  assert.equal(first.body.expiresAt, T0 + DONOR_TTL_MS);
  const second = await announceSigned(env, fields, donor.privateKey, T0 + 30_000);
  assert.equal(second.status, 200);
  assert.equal(second.body.expiresAt, T0 + 30_000 + DONOR_TTL_MS);
  const read = await handleRead(env, T0 + 30_000);
  assert.equal((read.body.donors as unknown[]).length, 1);
});

test("expired rows are not returned by read, and the sweep deletes them", async () => {
  const { env, db, owner, donor } = await setup();
  await approve(env, owner.privateKey, donor.publicKeyBase64, T0);
  const fields = makeFields(donor.publicKeyBase64);
  await announceSigned(env, fields, donor.privateKey, T0);
  assert.equal(db.donors.size, 1);

  // Still live 60 s later; gone 121 s later (TTL is 120 s).
  const live = await handleRead(env, T0 + 60_000);
  assert.equal((live.body.donors as unknown[]).length, 1);
  const dead = await handleRead(env, T0 + 121_000);
  assert.equal((dead.body.donors as unknown[]).length, 0);

  // The row is still in the table until the sweep runs.
  assert.equal(db.donors.size, 1);
  const swept = await handleSweep(env, T0 + 121_000);
  assert.equal(swept.status, 200);
  assert.equal(swept.body.deleted, 1);
  assert.equal(db.donors.size, 0);
});

test("forced clock skew: a record written at T0 is dead to a reader at T0 + TTL + 1 s", async () => {
  const { env, owner, donor } = await setup();
  await approve(env, owner.privateKey, donor.publicKeyBase64, T0);
  const fields = makeFields(donor.publicKeyBase64);
  await announceSigned(env, fields, donor.privateKey, T0);

  // Reader clock skewed +121 s past the write: the record's server-set
  // expiry (T0 + 120 s) is in the reader's past, so it is excluded —
  // exactly the H1 boundary. A reader skewed the other way (-121 s)
  // would still see it, and the ICE timeout bounds that attempt.
  const skewedRead = await handleRead(env, T0 + DONOR_TTL_MS + 1);
  assert.equal((skewedRead.body.donors as unknown[]).length, 0);
  const onTimeRead = await handleRead(env, T0 + DONOR_TTL_MS - 1);
  assert.equal((onTimeRead.body.donors as unknown[]).length, 1);
});

test("allowlist add requires the owner's signature", async () => {
  const { env, owner, donor } = await setup();
  const stranger = await makeKeypair();

  // Signed by a stranger, not the owner: rejected.
  const badSig = await signAllowlistEntry(donor.publicKeyBase64, stranger.privateKey);
  const rejected = await handleAllowlistAdd(
    env,
    { pubkey: donor.publicKeyBase64, signature: badSig },
    T0,
  );
  assert.equal(rejected.status, 401);

  // Owner-signed: accepted, and the donor can then announce.
  await approve(env, owner.privateKey, donor.publicKeyBase64, T0);
  const fields = makeFields(donor.publicKeyBase64);
  const announced = await announceSigned(env, fields, donor.privateKey, T0);
  assert.equal(announced.status, 200);
});

test("allowlist add fails loudly when the Worker owner key is misconfigured", async () => {
  const { env, owner, donor } = await setup();
  env.ownerPublicKey = "not-a-key";
  const signature = await signAllowlistEntry(donor.publicKeyBase64, owner.privateKey);
  const result = await handleAllowlistAdd(
    env,
    { pubkey: donor.publicKeyBase64, signature },
    T0,
  );
  assert.equal(result.status, 500);
});

test("read returns live rows only when live and expired rows are mixed", async () => {
  const { env, owner } = await setup();
  const donorA = await makeKeypair();
  const donorB = await makeKeypair();
  await approve(env, owner.privateKey, donorA.publicKeyBase64, T0);
  await approve(env, owner.privateKey, donorB.publicKeyBase64, T0);
  await announceSigned(env, makeFields(donorA.publicKeyBase64), donorA.privateKey, T0);
  // B announces 100 s later, so at T0 + 121 s A is expired and B is live.
  await announceSigned(env, makeFields(donorB.publicKeyBase64), donorB.privateKey, T0 + 100_000);
  const read = await handleRead(env, T0 + 121_000);
  const donors = read.body.donors as Record<string, unknown>[];
  assert.equal(donors.length, 1);
  assert.equal(donors[0]?.donorId, donorIdFor(donorB.publicKeyBase64));
});

/* ------------------------------------------------------------------ */
/* Worker entrypoint routing (fetch boundary, fake env).               */
/* ------------------------------------------------------------------ */

test("Worker fetch routes: PUT/GET /donors, POST /allowlist, 404, bad JSON", async () => {
  const { db, owner, donor } = await setup();
  const fakeEnv = { DB: db, OWNER_PUBKEY: owner.publicKeyBase64 };

  const health = await worker.fetch(
    new Request("https://rendezvous/healthz"),
    fakeEnv,
    { waitUntil: () => undefined },
  );
  assert.equal(health.status, 200);

  const unknown = await worker.fetch(
    new Request("https://rendezvous/nope"),
    fakeEnv,
    { waitUntil: () => undefined },
  );
  assert.equal(unknown.status, 404);

  const badJson = await worker.fetch(
    new Request("https://rendezvous/donors", {
      method: "PUT",
      headers: { "content-type": "application/json" },
      body: "{not json",
    }),
    fakeEnv,
    { waitUntil: () => undefined },
  );
  assert.equal(badJson.status, 400);

  // Approve + announce through the real fetch boundary.
  const allowSig = await signAllowlistEntry(donor.publicKeyBase64, owner.privateKey);
  const approved = await worker.fetch(
    new Request("https://rendezvous/allowlist", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ pubkey: donor.publicKeyBase64, signature: allowSig }),
    }),
    fakeEnv,
    { waitUntil: () => undefined },
  );
  assert.equal(approved.status, 200);

  const fields = makeFields(donor.publicKeyBase64);
  const signature = await signRecord(fields, donor.privateKey);
  const announced = await worker.fetch(
    new Request("https://rendezvous/donors", {
      method: "PUT",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ ...fields, signature }),
    }),
    fakeEnv,
    { waitUntil: () => undefined },
  );
  assert.equal(announced.status, 200);

  const listed = await worker.fetch(
    new Request("https://rendezvous/donors"),
    fakeEnv,
    { waitUntil: () => undefined },
  );
  assert.equal(listed.status, 200);
  const listedBody = (await listed.json()) as { donors: unknown[]; allowlist: unknown[] };
  assert.equal(listedBody.donors.length, 1);
  assert.equal(listedBody.allowlist.length, 1);
});

/* ------------------------------------------------------------------ */
/* Local latency measurement — NOT read propagation p.                 */
/* ------------------------------------------------------------------ */

test("local announce+read round-trip latency (fake D1; this is NOT p)", async () => {
  const { env, owner, donor } = await setup();
  await approve(env, owner.privateKey, donor.publicKeyBase64, T0);
  const fields = makeFields(donor.publicKeyBase64);
  const signature = await signRecord(fields, donor.privateKey);
  const start = performance.now();
  await handleAnnounce(env, { ...fields, signature }, T0);
  await handleRead(env, T0);
  const elapsedMs = performance.now() - start;
  // The real p is D1 edge propagation after a write — unmeasured
  // without a live deploy. This number is only the local handler +
  // fake-D1 cost, i.e. a lower bound on nothing; it is reported so
  // the deploy can be compared against it, not mistaken for p.
  console.log(`local announce+read round trip: ${elapsedMs.toFixed(2)} ms (fake D1, NOT p)`);
  assert.ok(elapsedMs < 1_000, `local round trip unexpectedly slow: ${elapsedMs} ms`);
});
