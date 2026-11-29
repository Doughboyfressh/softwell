/**
 * Step 1 auth + bind coverage (test/api-auth.test.ts).
 *
 * Ed25519 signed-request auth on the API (docs/HOSTLESS-ENDPOINT.md
 * §4.2, src/api/auth.ts) and the explicit bind-host options
 * (--mesh-host / --api-host, docs/HOSTLESS-ENDPOINT.md §7 step 1).
 *
 * Each test starts its own SoftwellServer on an ephemeral loopback
 * port with a fresh auth verifier (fresh nonce/sequence state), so
 * tests are independent. The test client generates an ephemeral
 * owner keypair inside the test only — no private key ever touches
 * the repo or the tree.
 *
 * Run: node --test test/api-auth.test.ts
 */

import test from "node:test";
import assert from "node:assert/strict";
import {
  generateKeyPairSync,
  randomUUID,
  sign,
  type KeyObject,
} from "node:crypto";
import type {
  ClusterSnapshot,
  GeneratedToken,
  GenerateRequest,
  Scheduler,
  SequenceState,
  Tokenizer,
} from "../src/contracts.ts";
import { SoftwellServer } from "../src/api/server.ts";
import {
  AUTH_HEADER,
  encodeEnvelopeHeader,
  newNonce,
  publicKeyToBase64,
  sha256Hex,
  signEnvelope,
  type SignedEnvelope,
} from "../src/api/auth.ts";
import { parseArgs } from "../src/cli.ts";

// --- fakes (same shape as test/api.test.ts) ---------------------------------

const fakeTokenizer: Tokenizer = {
  vocabSize: 256,
  bosTokenId: 0,
  eosTokenId: 1,
  encode(text: string): number[] {
    return [0, ...Buffer.from(text, "utf8")];
  },
  decode(tokenIds: number[]): string {
    return Buffer.from(tokenIds).toString("utf8");
  },
};

class FakeScheduler implements Scheduler {
  private seqs = new Map<string, SequenceState>();
  private counter = 0;

  submit(req: GenerateRequest): string {
    const id = `seq-${++this.counter}`;
    this.seqs.set(id, {
      id,
      promptTokenIds: req.tokenIds,
      generatedTokenIds: [],
      status: "waiting",
      createdAt: Date.now(),
      finishReason: null,
    });
    return id;
  }

  async step(): Promise<GeneratedToken[]> {
    const out: GeneratedToken[] = [];
    for (const seq of this.seqs.values()) {
      if (seq.status === "done" || seq.status === "error") continue;
      seq.status = "decoding";
      seq.generatedTokenIds.push(72); // "H"
      const done = seq.generatedTokenIds.length >= 3;
      if (done) {
        seq.status = "done";
        seq.finishReason = "stop";
      }
      out.push({ seqId: seq.id, tokenId: 72, text: "H", finishReason: done ? "stop" : null });
    }
    return out;
  }

  pendingCount(): number {
    return 0;
  }

  runningCount(): number {
    return 0;
  }

  getSequence(id: string): SequenceState | undefined {
    return this.seqs.get(id);
  }

  cancel(id: string): boolean {
    const seq = this.seqs.get(id);
    if (seq === undefined || seq.status === "done" || seq.status === "error") {
      return false;
    }
    seq.status = "done";
    seq.finishReason = "cancelled";
    return true;
  }
}

const snapshot: ClusterSnapshot = {
  modelId: "test-model",
  plan: null,
  workers: [],
  sequences: { waiting: 0, running: 0, done: 0 },
  tokensPerSec: 0,
  avgLatencyMs: 0,
  uptimeSec: 0,
};

// --- signing test client ----------------------------------------------------

type KeyPair = { publicKey: KeyObject; privateKey: KeyObject };

/** Fresh ephemeral owner keypair (in-test only; never leaves the test). */
function newKeypair(): KeyPair {
  return generateKeyPairSync("ed25519");
}

interface SignOptions {
  timestamp?: number;
  nonce?: string;
  sessionId?: string;
  seq?: number;
}

/**
 * Signs requests for one session. seq auto-advances from 0 unless
 * the caller overrides it (for crafting wrong-seq envelopes).
 */
class TestClient {
  private nextSeq = 0;
  readonly sessionId: string = randomUUID();
  private readonly keypair: KeyPair;

  constructor(keypair: KeyPair) {
    this.keypair = keypair;
  }

  headers(
    method: string,
    path: string,
    body: string,
    opts: SignOptions = {},
  ): Record<string, string> {
    const seq = opts.seq ?? this.nextSeq++;
    const envelope = signEnvelope(
      {
        method,
        path,
        body,
        timestamp: opts.timestamp ?? Date.now(),
        nonce: opts.nonce ?? newNonce(),
        sessionId: opts.sessionId ?? this.sessionId,
        seq,
      },
      this.keypair.privateKey,
    );
    return {
      [AUTH_HEADER]: encodeEnvelopeHeader(envelope),
      "content-type": "application/json",
    };
  }

  /** The exact header bytes of one signed envelope, for replay tests. */
  signedHeader(
    method: string,
    path: string,
    body: string,
    opts: SignOptions = {},
  ): Record<string, string> {
    return this.headers(method, path, body, opts);
  }
}

/** Start an auth-enabled server (legacy form) on an ephemeral port. */
async function startAuthedServer(keypair: KeyPair): Promise<{
  server: SoftwellServer;
  base: string;
}> {
  const server = new SoftwellServer({
    scheduler: new FakeScheduler(),
    tokenizer: fakeTokenizer,
    modelId: "test-model",
    getCluster: () => snapshot,
    ownerPublicKey: publicKeyToBase64(keypair.publicKey),
  });
  const port = await server.start();
  return { server, base: `http://127.0.0.1:${port}` };
}

async function errorBody(res: Response): Promise<{ message: string; type: string }> {
  const body = (await res.json()) as { error: { message: string; type: string } };
  return body.error;
}

// --- auth: happy path -------------------------------------------------------

test("auth: valid envelope on GET /v1/models is accepted", async () => {
  const owner = newKeypair();
  const { server, base } = await startAuthedServer(owner);
  try {
    const client = new TestClient(owner);
    const res = await fetch(`${base}/v1/models`, {
      headers: client.headers("GET", "/v1/models", ""),
    });
    assert.equal(res.status, 200);
    const body = (await res.json()) as { data: { id: string }[] };
    assert.equal(body.data[0]?.id, "test-model");
  } finally {
    await server.close();
  }
});

test("auth: valid envelope on POST /v1/chat/completions is accepted", async () => {
  const owner = newKeypair();
  const { server, base } = await startAuthedServer(owner);
  try {
    const client = new TestClient(owner);
    const body = JSON.stringify({
      model: "test-model",
      messages: [{ role: "user", content: "hi" }],
      stream: false,
    });
    const res = await fetch(`${base}/v1/chat/completions`, {
      method: "POST",
      headers: client.headers("POST", "/v1/chat/completions", body),
      body,
    });
    assert.equal(res.status, 200);
    const parsed = (await res.json()) as {
      choices: { message: { content: string } }[];
    };
    assert.equal(parsed.choices[0]?.message.content, "HHH");
  } finally {
    await server.close();
  }
});

test("auth: /healthz stays open without an envelope", async () => {
  const owner = newKeypair();
  const { server, base } = await startAuthedServer(owner);
  try {
    const res = await fetch(`${base}/healthz`);
    assert.equal(res.status, 200);
  } finally {
    await server.close();
  }
});

// --- auth: rejections ------------------------------------------------------

test("auth: missing envelope is 401", async () => {
  const owner = newKeypair();
  const { server, base } = await startAuthedServer(owner);
  try {
    const res = await fetch(`${base}/v1/models`);
    assert.equal(res.status, 401);
    assert.equal((await errorBody(res)).type, "authentication_error");
  } finally {
    await server.close();
  }
});

test("auth: bad signature is 401", async () => {
  const owner = newKeypair();
  const stranger = newKeypair();
  const { server, base } = await startAuthedServer(owner);
  try {
    const impostor = new TestClient(stranger);
    const res = await fetch(`${base}/v1/models`, {
      headers: impostor.headers("GET", "/v1/models", ""),
    });
    assert.equal(res.status, 401);
    assert.match((await errorBody(res)).message, /signature/);
  } finally {
    await server.close();
  }
});

test("auth: stale timestamp is 401", async () => {
  const owner = newKeypair();
  const { server, base } = await startAuthedServer(owner);
  try {
    const client = new TestClient(owner);
    const res = await fetch(`${base}/v1/models`, {
      headers: client.headers("GET", "/v1/models", "", {
        timestamp: Date.now() - 120_000,
      }),
    });
    assert.equal(res.status, 401);
    assert.match((await errorBody(res)).message, /timestamp/);
  } finally {
    await server.close();
  }
});

test("auth: replayed nonce is 401 on the second use", async () => {
  const owner = newKeypair();
  const { server, base } = await startAuthedServer(owner);
  try {
    const client = new TestClient(owner);
    const headers = client.signedHeader("GET", "/v1/models", "");
    const first = await fetch(`${base}/v1/models`, { headers });
    assert.equal(first.status, 200);
    await first.text();
    const second = await fetch(`${base}/v1/models`, { headers });
    assert.equal(second.status, 401);
    assert.match((await errorBody(second)).message, /nonce/);
  } finally {
    await server.close();
  }
});

test("auth: wrong seq is 401, and the failed attempt consumes nothing", async () => {
  const owner = newKeypair();
  const { server, base } = await startAuthedServer(owner);
  try {
    const client = new TestClient(owner);
    const skipped = await fetch(`${base}/v1/models`, {
      headers: client.headers("GET", "/v1/models", "", { seq: 5 }),
    });
    assert.equal(skipped.status, 401);
    assert.match((await errorBody(skipped)).message, /seq/);
    // The failed attempt did not advance the session: seq 0 still works.
    const first = await fetch(`${base}/v1/models`, {
      headers: client.headers("GET", "/v1/models", "", { seq: 0 }),
    });
    assert.equal(first.status, 200);
    await first.text();
    // And seq 1 follows it.
    const second = await fetch(`${base}/v1/models`, {
      headers: client.headers("GET", "/v1/models", "", { seq: 1 }),
    });
    assert.equal(second.status, 200);
  } finally {
    await server.close();
  }
});

test("auth: tampered body is 401", async () => {
  const owner = newKeypair();
  const { server, base } = await startAuthedServer(owner);
  try {
    const client = new TestClient(owner);
    const signedBody = JSON.stringify({
      model: "test-model",
      messages: [{ role: "user", content: "hi" }],
      stream: false,
    });
    const sentBody = JSON.stringify({
      model: "test-model",
      messages: [{ role: "user", content: "pwned" }],
      stream: false,
    });
    const res = await fetch(`${base}/v1/chat/completions`, {
      method: "POST",
      headers: client.headers("POST", "/v1/chat/completions", signedBody),
      body: sentBody,
    });
    assert.equal(res.status, 401);
    assert.match((await errorBody(res)).message, /bodyHash/);
  } finally {
    await server.close();
  }
});

test("auth: envelope signed for another path is 401", async () => {
  const owner = newKeypair();
  const { server, base } = await startAuthedServer(owner);
  try {
    const client = new TestClient(owner);
    const res = await fetch(`${base}/v1/cluster`, {
      headers: client.headers("GET", "/v1/models", ""),
    });
    assert.equal(res.status, 401);
    assert.match((await errorBody(res)).message, /path/);
  } finally {
    await server.close();
  }
});

test("auth: signature over a non-canonical serialization is 401", async () => {
  const owner = newKeypair();
  const { server, base } = await startAuthedServer(owner);
  try {
    const client = new TestClient(owner);
    const fields = {
      method: "GET",
      path: "/v1/models",
      bodyHash: sha256Hex(""),
      timestamp: Date.now(),
      nonce: newNonce(),
      sessionId: client.sessionId,
      seq: 0,
    };
    // Sign the same fields serialized in alphabetical key order —
    // not the canonical order — so the server's canonical bytes differ.
    const alternate = JSON.stringify({
      bodyHash: fields.bodyHash,
      method: fields.method,
      nonce: fields.nonce,
      path: fields.path,
      seq: fields.seq,
      sessionId: fields.sessionId,
      timestamp: fields.timestamp,
    });
    const signature = sign(
      null,
      Buffer.from(alternate, "utf8"),
      owner.privateKey,
    ).toString("base64");
    const envelope: SignedEnvelope = { ...fields, signature };
    const res = await fetch(`${base}/v1/models`, {
      headers: { [AUTH_HEADER]: encodeEnvelopeHeader(envelope) },
    });
    assert.equal(res.status, 401);
    assert.match((await errorBody(res)).message, /signature/);
  } finally {
    await server.close();
  }
});

// --- auth: off by default ---------------------------------------------------

test("auth: without an owner key, requests work with no envelope", async () => {
  const server = new SoftwellServer({
    scheduler: new FakeScheduler(),
    tokenizer: fakeTokenizer,
    modelId: "test-model",
    getCluster: () => snapshot,
  });
  const port = await server.start();
  try {
    const res = await fetch(`http://127.0.0.1:${port}/v1/models`);
    assert.equal(res.status, 200);
  } finally {
    await server.close();
  }
});

test("auth: malformed owner key fails fast at construction", () => {
  assert.throws(
    () =>
      new SoftwellServer({
        scheduler: new FakeScheduler(),
        tokenizer: fakeTokenizer,
        modelId: "test-model",
        getCluster: () => snapshot,
        ownerPublicKey: "not-a-key",
      }),
    /32 bytes/,
  );
});

// --- bind -------------------------------------------------------------------

test("bind: API defaults to loopback", async () => {
  const server = new SoftwellServer({
    scheduler: new FakeScheduler(),
    tokenizer: fakeTokenizer,
    modelId: "test-model",
    getCluster: () => snapshot,
  });
  const port = await server.start();
  try {
    const addr = server.getListenAddress();
    assert.ok(addr !== null);
    assert.equal(addr.host, "127.0.0.1");
    assert.equal(addr.port, port);
    const res = await fetch(`http://127.0.0.1:${port}/v1/models`);
    assert.equal(res.status, 200);
  } finally {
    await server.close();
  }
});

test("bind: explicit host is honored", async () => {
  const server = new SoftwellServer({
    scheduler: new FakeScheduler(),
    tokenizer: fakeTokenizer,
    modelId: "test-model",
    getCluster: () => snapshot,
    host: "0.0.0.0",
  });
  const port = await server.start();
  try {
    const addr = server.getListenAddress();
    assert.ok(addr !== null);
    assert.equal(addr.host, "0.0.0.0");
    const res = await fetch(`http://127.0.0.1:${port}/v1/models`);
    assert.equal(res.status, 200);
  } finally {
    await server.close();
  }
});

test("bind: --mesh-host / --api-host / --owner-pubkey are parsed", () => {
  const opts = parseArgs([
    "up",
    "--mesh-host",
    "10.0.0.5",
    "--api-host",
    "0.0.0.0",
    "--owner-pubkey",
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=",
  ]);
  assert.equal(opts.meshHost, "10.0.0.5");
  assert.equal(opts.apiHost, "0.0.0.0");
  assert.equal(
    opts.ownerPubkey,
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=",
  );
  assert.equal(parseArgs(["up"]).meshHost, undefined);
  assert.equal(parseArgs(["up"]).apiHost, undefined);
  assert.equal(parseArgs(["up"]).ownerPubkey, undefined);
});

test("bind: SOFTWELL_OWNER_PUBKEY env is the fallback, flag wins", () => {
  const prev = process.env.SOFTWELL_OWNER_PUBKEY;
  try {
    process.env.SOFTWELL_OWNER_PUBKEY = "env-key-base64";
    assert.equal(parseArgs(["up"]).ownerPubkey, "env-key-base64");
    assert.equal(
      parseArgs(["up", "--owner-pubkey", "flag-key-base64"]).ownerPubkey,
      "flag-key-base64",
    );
  } finally {
    if (prev === undefined) delete process.env.SOFTWELL_OWNER_PUBKEY;
    else process.env.SOFTWELL_OWNER_PUBKEY = prev;
  }
});
