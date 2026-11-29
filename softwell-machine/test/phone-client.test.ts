/**
 * Tests for the Step 4 phone light client (src/transport/phone-client.ts).
 *
 * Four layers, cheapest first:
 *   1. Owner keypair: generation, JWK export/import round-trip,
 *      signing round-trip against the Step 1 verifier.
 *   2. Approval + record verification across runtimes: the owner
 *      signs with node:crypto and the signature must verify with
 *      Web Crypto (the Worker/donor path), and a donor record signed
 *      with Web Crypto must verify here with node:crypto. The
 *      canonical record string is pinned byte-for-byte against a
 *      hardcoded fixture, so the two sides cannot drift silently.
 *   3. Discovery: fetchDonorList against a local HTTP server
 *      serving a canned /donors payload — bad signature, unapproved
 *      key, expired row dropped; ranking is hotResident first,
 *      lowest load first.
 *   4. End-to-end over a real werift data channel (one process, two
 *      peer connections, in-process signaling): the phone client
 *      streams HHH from the fake authed server and the token stream
 *      is identical to the same request over plain HTTP (Rule 1).
 *      The two-process live proof is scripts/phone-client.ts.
 *
 * Run: node --test test/phone-client.test.ts
 */

import { generateKeyPairSync, sign, verify } from "node:crypto";
import test from "node:test";
import assert from "node:assert/strict";
import * as http from "node:http";
import type {
  AdmissionControl,
  ClusterSnapshot,
  GeneratedToken,
  GenerateRequest,
  Scheduler,
  SequenceState,
  ServingResolver,
  Tokenizer,
} from "../src/contracts.ts";
import { SoftwellServer } from "../src/api/server.ts";
import {
  createAuthVerifier,
  encodeEnvelopeHeader,
  newNonce,
  publicKeyToBase64,
  sha256Hex,
  signEnvelope,
} from "../src/api/auth.ts";
import {
  PhoneClient,
  allowlistString,
  approveDonorKey,
  canonicalRecordString,
  directSignalTransport,
  donorIdFor,
  exportOwnerPrivateKeyJwk,
  fetchDonorList,
  generateOwnerKeypair,
  importOwnerPrivateKeyJwk,
  ownerKeypairFromPrivateJwk,
  rankDonors,
  sseDataToTokenTexts,
  verifyAllowlistEntry,
  verifyDonorRecord,
  type DonorRecord,
  type DonorRecordFields,
} from "../src/transport/phone-client.ts";
import {
  acceptOffer,
  createPeerConnection,
  loopbackIceConfig,
  WeriftChannelTransport,
} from "../src/transport/webrtc.ts";
import { serveChannel } from "../src/transport/http-over-channel.ts";

// --- keypair ---------------------------------------------------------------

test("keypair: generate, JWK export/import round-trip, envelope verifies", () => {
  const kp = generateOwnerKeypair();
  assert.equal(kp.publicKeyBase64.length, 44); // base64 of 32 bytes
  assert.equal(Buffer.from(kp.publicKeyBase64, "base64").length, 32);

  const jwkJson = exportOwnerPrivateKeyJwk(kp.privateKey);
  const parsed = JSON.parse(jwkJson) as Record<string, unknown>;
  assert.equal(parsed.kty, "OKP");
  assert.equal(parsed.crv, "Ed25519");
  assert.equal(typeof parsed.d, "string");
  assert.equal(typeof parsed.x, "string");

  const imported = importOwnerPrivateKeyJwk(jwkJson);
  const restored = ownerKeypairFromPrivateJwk(jwkJson);
  assert.equal(restored.publicKeyBase64, kp.publicKeyBase64);

  // Signing round-trip: an envelope signed with the imported key
  // verifies against the generated public key (Step 1 verifier).
  const verifier = createAuthVerifier(kp.publicKeyBase64);
  const body = JSON.stringify({ hello: "world" });
  const envelope = signEnvelope(
    {
      method: "POST",
      path: "/v1/chat/completions",
      body,
      timestamp: Date.now(),
      nonce: newNonce(),
      sessionId: "keypair-test",
      seq: 0,
    },
    imported,
  );
  const result = verifier.verify(
    envelope,
    "POST",
    "/v1/chat/completions",
    sha256Hex(body),
  );
  assert.deepEqual(result, { ok: true });
});

test("keypair: malformed JWK import fails loudly", () => {
  assert.throws(() => importOwnerPrivateKeyJwk("not json"), /not valid JWK JSON/);
  assert.throws(
    () =>
      importOwnerPrivateKeyJwk(
        JSON.stringify({ kty: "OKP", crv: "Ed25519", x: "AAAA" }),
      ),
    /private component/,
  );
  // A public-only JWK (no d) is not a private key.
  const { publicKey } = generateKeyPairSync("ed25519");
  const pubJwk = JSON.stringify(publicKey.export({ format: "jwk" }));
  assert.throws(() => importOwnerPrivateKeyJwk(pubJwk), /private component/);
});

// --- approval + record verification across runtimes -------------------------

// A Buffer's .buffer is the whole Node pool, not the 32-byte view —
// Web Crypto's importKey/verify need the exact bytes.
function exactArrayBuffer(buf: Buffer): ArrayBuffer {
  return buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength) as ArrayBuffer;
}

// The donor's Web Crypto keypair (the Worker/donor signing path).
type WebCryptoKeyPair = { publicKey: CryptoKey; privateKey: CryptoKey };

async function webCryptoKeypair(): Promise<WebCryptoKeyPair> {
  // generateKey's return type is CryptoKeyPair | CryptoKey (single-key
  // algorithms return one key); Ed25519 always returns the pair.
  const keys = await globalThis.crypto.subtle.generateKey("Ed25519", true, ["sign", "verify"]);
  return keys as WebCryptoKeyPair;
}

async function webCryptoPublicBase64(keypair: WebCryptoKeyPair): Promise<string> {
  const raw = await globalThis.crypto.subtle.exportKey("raw", keypair.publicKey);
  return Buffer.from(raw).toString("base64");
}

test("approval: node:crypto owner signature verifies with Web Crypto (the Worker path)", async () => {
  const owner = generateOwnerKeypair();
  const donor = generateOwnerKeypair();
  const entry = approveDonorKey(owner.privateKey, donor.publicKeyBase64);
  assert.equal(entry.pubkey, donor.publicKeyBase64);

  // Phone-side check first.
  assert.equal(verifyAllowlistEntry(entry, owner.publicKeyBase64), true);
  // And the Worker's check: Web Crypto verify of the same bytes.
  const ownerRaw = Buffer.from(owner.publicKeyBase64, "base64");
  const ownerCryptoKey = await globalThis.crypto.subtle.importKey(
    "raw",
    exactArrayBuffer(ownerRaw),
    "Ed25519",
    true,
    ["verify"],
  );
  const ok = await globalThis.crypto.subtle.verify(
    "Ed25519",
    ownerCryptoKey,
    exactArrayBuffer(Buffer.from(entry.signature, "base64")),
    new TextEncoder().encode(allowlistString(entry.pubkey)),
  );
  assert.equal(ok, true);

  // A signature over a different donor key does not verify.
  const other = generateOwnerKeypair();
  const wrongEntry = approveDonorKey(owner.privateKey, other.publicKeyBase64);
  assert.equal(verifyAllowlistEntry(wrongEntry, owner.publicKeyBase64), true);
  assert.equal(
    verifyAllowlistEntry({ pubkey: donor.publicKeyBase64, signature: wrongEntry.signature }, owner.publicKeyBase64),
    false,
  );
});

test("canonical record string is pinned byte-for-byte", () => {
  const fields: DonorRecordFields = {
    donorId: "donor-AAAAAAAAAAAA",
    pubkey: "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=",
    endpoints: { srflx: ["1.2.3.4:5000"], relay: [], host: ["192.168.1.2:5000"] },
    caps: { model: "demo-100m", hotResident: true, vramGiB: 64, load: 0.25, maxSessions: 4 },
    relay: { offered: false, maxAllocations: 0, inUse: 0 },
  };
  const expected =
    '{"donorId":"donor-AAAAAAAAAAAA","pubkey":"AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=",' +
    '"endpoints":{"srflx":["1.2.3.4:5000"],"relay":[],"host":["192.168.1.2:5000"]},' +
    '"caps":{"model":"demo-100m","hotResident":true,"vramGiB":64,"load":0.25,"maxSessions":4},' +
    '"relay":{"offered":false,"maxAllocations":0,"inUse":0}}';
  assert.equal(canonicalRecordString(fields), expected);
  assert.equal(donorIdFor(fields.pubkey), "donor-AAAAAAAAAAAA");
});

test("record: Web Crypto donor signature verifies here; tampering fails", async () => {
  const donorKeys = await webCryptoKeypair();
  const donorPub = await webCryptoPublicBase64(donorKeys);
  const fields: DonorRecordFields = {
    donorId: donorIdFor(donorPub),
    pubkey: donorPub,
    endpoints: { srflx: [], relay: [], host: [] },
    caps: { model: "demo-100m", hotResident: false, vramGiB: 16, load: 0.5, maxSessions: 2 },
    relay: { offered: true, maxAllocations: 8, inUse: 0 },
  };
  const signature = Buffer.from(
    await globalThis.crypto.subtle.sign(
      "Ed25519",
      donorKeys.privateKey,
      new TextEncoder().encode(canonicalRecordString(fields)),
    ),
  ).toString("base64");
  const record: DonorRecord = {
    ...fields,
    allowlisted: true,
    expiresAt: Date.now() + 120_000,
    signature,
  };
  assert.equal(verifyDonorRecord(record), true);

  // Tamper with the load: the signature no longer covers the record.
  const tampered: DonorRecord = {
    ...record,
    caps: { ...record.caps, load: 0.0 },
  };
  assert.equal(verifyDonorRecord(tampered), false);

  // And the reverse direction: a node:crypto donor signature verifies
  // with Web Crypto (the donor could sign either way).
  const nodeDonor = generateOwnerKeypair();
  const nodeFields: DonorRecordFields = {
    donorId: donorIdFor(nodeDonor.publicKeyBase64),
    pubkey: nodeDonor.publicKeyBase64,
    endpoints: { srflx: [], relay: [], host: [] },
    caps: { model: "demo-100m", hotResident: true, vramGiB: 32, load: 0.1, maxSessions: 1 },
    relay: { offered: false, maxAllocations: 0, inUse: 0 },
  };
  const nodeSig = sign(
    null,
    Buffer.from(canonicalRecordString(nodeFields), "utf8"),
    nodeDonor.privateKey,
  );
  const nodePubRaw = Buffer.from(nodeDonor.publicKeyBase64, "base64");
  const nodePubCrypto = await globalThis.crypto.subtle.importKey(
    "raw",
    exactArrayBuffer(nodePubRaw),
    "Ed25519",
    true,
    ["verify"],
  );
  assert.equal(
    await globalThis.crypto.subtle.verify(
      "Ed25519",
      nodePubCrypto,
      exactArrayBuffer(nodeSig),
      new TextEncoder().encode(canonicalRecordString(nodeFields)),
    ),
    true,
  );
  void verify;
});

// --- discovery ---------------------------------------------------------------

/** Sign a donor record's fields with node:crypto (test donor). */
function signRecord(
  keypair: ReturnType<typeof generateOwnerKeypair>,
  fields: DonorRecordFields,
  expiresAt: number = Date.now() + 120_000,
): DonorRecord {
  return {
    ...fields,
    allowlisted: true,
    expiresAt,
    signature: sign(
      null,
      Buffer.from(canonicalRecordString(fields), "utf8"),
      keypair.privateKey,
    ).toString("base64"),
  };
}

function recordFields(
  keypair: ReturnType<typeof generateOwnerKeypair>,
  caps: DonorRecord["caps"],
): DonorRecordFields {
  return {
    donorId: donorIdFor(keypair.publicKeyBase64),
    pubkey: keypair.publicKeyBase64,
    endpoints: { srflx: [], relay: [], host: [] },
    caps,
    relay: { offered: false, maxAllocations: 0, inUse: 0 },
  };
}

test("discovery: fetch verifies, drops bad/expired/unapproved, ranks hot then load", async () => {
  const owner = generateOwnerKeypair();
  const hot = generateOwnerKeypair();
  const coldBusy = generateOwnerKeypair();
  const coldIdle = generateOwnerKeypair();
  const badSig = generateOwnerKeypair();
  const unapproved = generateOwnerKeypair();
  const expired = generateOwnerKeypair();

  const hotSigned = signRecord(
    hot,
    recordFields(hot, { model: "demo-100m", hotResident: true, vramGiB: 64, load: 0.9, maxSessions: 4 }),
  );
  const busySigned = signRecord(
    coldBusy,
    recordFields(coldBusy, { model: "demo-100m", hotResident: false, vramGiB: 16, load: 0.8, maxSessions: 2 }),
  );
  const idleSigned = signRecord(
    coldIdle,
    recordFields(coldIdle, { model: "demo-100m", hotResident: false, vramGiB: 16, load: 0.1, maxSessions: 2 }),
  );
  const badSigRecord = signRecord(
    badSig,
    recordFields(badSig, { model: "demo-100m", hotResident: false, vramGiB: 16, load: 0.0, maxSessions: 2 }),
  );
  badSigRecord.signature = Buffer.alloc(64, 7).toString("base64");
  const unapprovedRecord = signRecord(
    unapproved,
    recordFields(unapproved, { model: "demo-100m", hotResident: false, vramGiB: 16, load: 0.0, maxSessions: 2 }),
  );
  const expiredRecord = signRecord(
    expired,
    recordFields(expired, { model: "demo-100m", hotResident: false, vramGiB: 16, load: 0.0, maxSessions: 2 }),
    Date.now() - 1000,
  );

  const allowlist = [
    approveDonorKey(owner.privateKey, hot.publicKeyBase64),
    approveDonorKey(owner.privateKey, coldBusy.publicKeyBase64),
    approveDonorKey(owner.privateKey, coldIdle.publicKeyBase64),
    approveDonorKey(owner.privateKey, badSig.publicKeyBase64),
    approveDonorKey(owner.privateKey, expired.publicKeyBase64),
    // unapproved is deliberately absent.
  ];

  const payload = {
    ok: true,
    donors: [busySigned, hotSigned, idleSigned, badSigRecord, unapprovedRecord, expiredRecord],
    allowlist,
  };
  const server = http.createServer((_req, res) => {
    res.writeHead(200, { "content-type": "application/json" });
    res.end(JSON.stringify(payload));
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", () => resolve()));
  const address = server.address();
  if (address === null || typeof address === "string") throw new Error("server did not listen");
  try {
    const result = await fetchDonorList(
      `http://127.0.0.1:${address.port}`,
      owner.publicKeyBase64,
    );
    assert.equal(result.listed, 6);
    // Ranked: hot first (even at load 0.9), then cold by load.
    assert.deepEqual(
      result.donors.map((d) => d.record.donorId),
      [hotSigned.donorId, idleSigned.donorId, busySigned.donorId],
    );
    assert.deepEqual(
      result.rejected.map((r) => r.donorId).sort(),
      [badSigRecord.donorId, unapprovedRecord.donorId, expiredRecord.donorId].sort(),
    );
    const reasons = Object.fromEntries(result.rejected.map((r) => [r.donorId, r.reason]));
    assert.match(reasons[badSigRecord.donorId] as string, /signature/);
    assert.match(reasons[unapprovedRecord.donorId] as string, /allowlist/);
    assert.match(reasons[expiredRecord.donorId] as string, /expired/);
  } finally {
    server.close();
  }
});

test("discovery: rendezvous failure throws (caller owns the fallback)", async () => {
  await assert.rejects(
    fetchDonorList("http://127.0.0.1:1", generateOwnerKeypair().publicKeyBase64),
    /rendezvous|fetch|ECONNREFUSED/,
  );
});

test("ranking: hotResident beats load, load breaks ties", () => {
  const mk = (hot: boolean, load: number): { record: DonorRecord } => ({
    record: {
      donorId: `donor-${hot}-${load}`,
      pubkey: "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=",
      endpoints: { srflx: [], relay: [], host: [] },
      caps: { model: "demo-100m", hotResident: hot, vramGiB: 16, load, maxSessions: 2 },
      relay: { offered: false, maxAllocations: 0, inUse: 0 },
      allowlisted: true,
      expiresAt: Date.now() + 120_000,
      signature: "",
    },
  });
  const ranked = rankDonors([mk(false, 0.0), mk(true, 0.9), mk(false, 0.5)]);
  assert.deepEqual(
    ranked.map((d) => d.record.donorId),
    ["donor-true-0.9", "donor-false-0", "donor-false-0.5"],
  );
});

// --- end-to-end over a real data channel ---------------------------------------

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

  getSequence(id: string): SequenceState | undefined {
    return this.seqs.get(id);
  }

  cancel(id: string): boolean {
    const seq = this.seqs.get(id);
    if (seq === undefined || seq.status === "done" || seq.status === "error") return false;
    seq.status = "done";
    seq.finishReason = "cancelled";
    return true;
  }

  pendingCount(): number {
    let n = 0;
    for (const s of this.seqs.values()) if (s.status === "waiting") n += 1;
    return n;
  }

  runningCount(): number {
    let n = 0;
    for (const s of this.seqs.values()) {
      if (s.status === "prefill" || s.status === "decoding") n += 1;
    }
    return n;
  }
}

async function startAuthedServer(): Promise<{
  baseUrl: string;
  close: () => Promise<void>;
  ownerKeypair: ReturnType<typeof generateOwnerKeypair>;
}> {
  const ownerKeypair = generateOwnerKeypair();
  const getCluster = (): ClusterSnapshot => ({
    modelId: "demo-fake",
    plan: null,
    workers: [],
    sequences: { waiting: 0, running: 0, done: 0 },
    tokensPerSec: 0,
    avgLatencyMs: 0,
    uptimeSec: 0,
  });
  const server = new SoftwellServer({
    scheduler: new FakeScheduler(),
    tokenizer: fakeTokenizer,
    modelId: "demo-fake",
    getCluster,
    port: 0,
    host: "127.0.0.1",
    ownerPublicKey: ownerKeypair.publicKeyBase64,
  });
  const port = await server.start();
  return {
    baseUrl: `http://127.0.0.1:${port}`,
    close: () => server.close(),
    ownerKeypair,
  };
}

test(
  "phone client: signed generation over a real data channel streams HHH, identical to HTTP",
  { timeout: 90_000 },
  async () => {
    const srv = await startAuthedServer();
    const donorPc = createPeerConnection(loopbackIceConfig());
    // A holder object, not a narrowed `let`: the assignment happens
    // inside the ondatachannel callback, which TS cannot track.
    const serving: { stop: (() => void) | null } = { stop: null };
    donorPc.ondatachannel = (e: { channel: import("werift").RTCDataChannel }) => {
      serving.stop = serveChannel(new WeriftChannelTransport(e.channel), srv.baseUrl);
    };
    // In-process signaling: the donor answers offers directly.
    const signal = {
      exchangeOffer: async (offer: Parameters<typeof acceptOffer>[1]) =>
        acceptOffer(donorPc, offer),
    };
    const client = await PhoneClient.connect({
      ownerKeypair: srv.ownerKeypair,
      signal,
      iceConfig: loopbackIceConfig(),
      sessionId: "phone-client-test",
    });
    try {
      const texts: string[] = [];
      for await (const text of client.generate("Hello", { maxTokens: 8, temperature: 0 })) {
        texts.push(text);
      }
      assert.deepEqual(texts, ["H", "H", "H"]);

      // A second request on the same session advances the sequence
      // (seq 1) and still verifies.
      const second = await client.generateText("Hello", { maxTokens: 8, temperature: 0 });
      assert.equal(second, "HHH");

      // Same request over plain HTTP, its own session: token identity.
      const body = JSON.stringify({
        messages: [{ role: "user", content: "Hello" }],
        max_tokens: 8,
        temperature: 0,
        stream: true,
      });
      const envelope = signEnvelope(
        {
          method: "POST",
          path: "/v1/chat/completions",
          body,
          timestamp: Date.now(),
          nonce: newNonce(),
          sessionId: "phone-client-http",
          seq: 0,
        },
        srv.ownerKeypair.privateKey,
      );
      const httpRes = await fetch(`${srv.baseUrl}/v1/chat/completions`, {
        method: "POST",
        headers: {
          "content-type": "application/json",
          "x-softwell-auth": encodeEnvelopeHeader(envelope),
        },
        body,
      });
      assert.equal(httpRes.status, 200);
      const httpText = await httpRes.text();
      const httpData = httpText
        .split("\n")
        .filter((line) => line.startsWith("data: "))
        .map((line) => line.slice("data: ".length))
        .filter((data) => data !== "[DONE]");
      assert.deepEqual(sseDataToTokenTexts(httpData), ["H", "H", "H"]);
      assert.deepEqual(texts, sseDataToTokenTexts(httpData));
    } finally {
      client.close();
      donorPc.close();
      serving.stop?.();
      await srv.close();
    }
  },
);

test("phone client: direct signal transport rejects a bad answer", async () => {
  const server = http.createServer((_req, res) => {
    res.writeHead(200, { "content-type": "application/json" });
    res.end(JSON.stringify({ type: "offer", sdp: "not-an-answer" }));
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", () => resolve()));
  const address = server.address();
  if (address === null || typeof address === "string") throw new Error("server did not listen");
  try {
    const transport = directSignalTransport(`http://127.0.0.1:${address.port}`);
    await assert.rejects(
      transport.exchangeOffer({ type: "offer", sdp: "v=0\r\n" }),
      /malformed answer/,
    );
  } finally {
    server.close();
  }
});

test(
  "phone client: a client with the wrong owner key gets a 401, not tokens",
  { timeout: 90_000 },
  async () => {
    const srv = await startAuthedServer();
    const donorPc = createPeerConnection(loopbackIceConfig());
    const serving: { stop: (() => void) | null } = { stop: null };
    donorPc.ondatachannel = (e: { channel: import("werift").RTCDataChannel }) => {
      serving.stop = serveChannel(new WeriftChannelTransport(e.channel), srv.baseUrl);
    };
    const signal = {
      exchangeOffer: async (offer: Parameters<typeof acceptOffer>[1]) =>
        acceptOffer(donorPc, offer),
    };
    const wrongOwner = generateOwnerKeypair();
    const client = await PhoneClient.connect({
      ownerKeypair: wrongOwner,
      signal,
      iceConfig: loopbackIceConfig(),
      sessionId: "wrong-owner",
    });
    try {
      await assert.rejects(
        client.generateText("Hello", { maxTokens: 8, temperature: 0 }),
        /donor answered HTTP 401/,
      );
    } finally {
      client.close();
      donorPc.close();
      serving.stop?.();
      await srv.close();
    }
  },
);
