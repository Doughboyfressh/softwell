/**
 * Tests for the Step 3 WebRTC transport (src/transport/).
 *
 * Three layers, cheapest first:
 *   1. Framing (no WebRTC): round-trips, >64 KiB chunking, partial
 *      delivery, multiple messages per push, oversized prefix.
 *   2. HTTP-over-channel over an in-memory channel pair (no WebRTC):
 *      the donor adapter against a real SoftwellServer with the fake
 *      scheduler (3 "H" tokens) and Step 1 auth on — signed request
 *      accepted, bad signature / replayed nonce rejected with 401,
 *      non-streaming response, and the token stream identical to the
 *      same request over plain HTTP (compared on the ordered token
 *      texts: the raw SSE frames differ only in the per-request id and
 *      created timestamp, which are random per request by design).
 *   3. Real werift loopback (one process, two peer connections):
 *      the same adapter over a real data channel — proves the ICE /
 *      DTLS / SCTP stack carries the protocol.
 *
 * Run: node --test test/webrtc.test.ts
 */

import { generateKeyPairSync } from "node:crypto";
import test from "node:test";
import assert from "node:assert/strict";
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
  encodeEnvelopeHeader,
  newNonce,
  publicKeyToBase64,
  signEnvelope,
} from "../src/api/auth.ts";
import {
  encodeFramedMessage,
  FRAME_CHUNK_BYTES,
  FrameReassembler,
} from "../src/transport/frame.ts";
import {
  connectLocalPeerPair,
  loopbackIceConfig,
  WeriftChannelTransport,
  type ChannelTransport,
} from "../src/transport/webrtc.ts";
import {
  ChannelClient,
  serveChannel,
} from "../src/transport/http-over-channel.ts";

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
      const finishReason = done ? "stop" : null;
      if (done) {
        seq.status = "done";
        seq.finishReason = "stop";
      }
      out.push({ seqId: seq.id, tokenId: 72, text: "H", finishReason });
    }
    return out;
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

/** In-memory channel pair: same framing, no WebRTC. */
function createInMemoryChannelPair(): [ChannelTransport, ChannelTransport] {
  const ends: {
    onMessage: ((data: Buffer | string) => void) | null;
    onClose: (() => void) | null;
    closed: boolean;
  }[] = [
    { onMessage: null, onClose: null, closed: false },
    { onMessage: null, onClose: null, closed: false },
  ];
  const make = (i: number): ChannelTransport => ({
    get readyState(): string {
      return ends[i]?.closed === true ? "closed" : "open";
    },
    label: "softwell",
    send(data: Buffer): void {
      const other = ends[1 - i];
      if (other === undefined || other.closed || other.onMessage === null) return;
      queueMicrotask(() => {
        if (!other.closed && other.onMessage !== null) other.onMessage(data);
      });
    },
    onMessage(cb: (data: Buffer | string) => void): void {
      const end = ends[i];
      if (end !== undefined) end.onMessage = cb;
    },
    onClose(cb: () => void): void {
      const end = ends[i];
      if (end !== undefined) end.onClose = cb;
    },
    close(): void {
      const end = ends[i];
      if (end === undefined || end.closed) return;
      end.closed = true;
      if (end.onClose !== null) end.onClose();
    },
  });
  return [make(0), make(1)];
}

// --- framing -----------------------------------------------------------------

test("framing: small message round-trips in one chunk", () => {
  const json = JSON.stringify({ kind: "request", id: "1" });
  const chunks = encodeFramedMessage(json);
  assert.equal(chunks.length, 1);
  assert.equal(chunks[0]?.length, 4 + Buffer.byteLength(json));
  assert.deepEqual(new FrameReassembler().push(chunks[0] as Buffer), [json]);
});

test("framing: 200 KB message splits at 64 KiB and reassembles byte-identical", () => {
  const json = JSON.stringify({ kind: "request", id: "big", body: "x".repeat(200_000) });
  const chunks = encodeFramedMessage(json);
  assert.ok(chunks.length > 3);
  for (const chunk of chunks) {
    assert.ok(chunk.length <= FRAME_CHUNK_BYTES);
  }
  const reassembler = new FrameReassembler();
  const out: string[] = [];
  for (const chunk of chunks) out.push(...reassembler.push(chunk));
  assert.deepEqual(out, [json]);
});

test("framing: byte-at-a-time delivery and two messages in one push", () => {
  const a = JSON.stringify({ kind: "request", id: "a" });
  const b = JSON.stringify({ kind: "request", id: "b" });
  const reassembler = new FrameReassembler();
  const framed = Buffer.concat(encodeFramedMessage(a).concat(encodeFramedMessage(b)));
  const out: string[] = [];
  // Feed 7 bytes at a time (splits the length prefix and the payload).
  for (let i = 0; i < framed.length; i += 7) {
    out.push(...reassembler.push(framed.subarray(i, i + 7)));
  }
  assert.deepEqual(out, [a, b]);
  // Both messages in a single push.
  const reassembler2 = new FrameReassembler();
  assert.deepEqual(reassembler2.push(framed), [a, b]);
});

test("framing: oversized length prefix throws instead of allocating", () => {
  const bad = Buffer.alloc(4);
  bad.writeUInt32BE(11 * 1024 * 1024, 0);
  assert.throws(
    () => new FrameReassembler().push(bad),
    /exceeds the .* byte cap/,
  );
  assert.throws(
    () => encodeFramedMessage("x".repeat(11 * 1024 * 1024)),
    /exceeds the .* byte cap/,
  );
});

// --- adapter over the in-memory pair ------------------------------------------

interface TestServer {
  baseUrl: string;
  close: () => Promise<void>;
  sign: (overrides?: { sessionId?: string; seq?: number; body?: string; path?: string; nonce?: string }) => {
    headers: Record<string, string>;
    body: string;
  };
}

async function startAuthedServer(): Promise<TestServer> {
  const { publicKey, privateKey } = generateKeyPairSync("ed25519");
  const ownerPublicKey = publicKeyToBase64(publicKey);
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
    ownerPublicKey,
  });
  const port = await server.start();
  const baseUrl = `http://127.0.0.1:${port}`;
  let seqCounter = 0;
  const sessions = new Map<string, number>();
  return {
    baseUrl,
    close: () => server.close(),
    sign: (overrides = {}) => {
      const sessionId = overrides.sessionId ?? "test-session";
      const seq =
        overrides.seq ?? (sessions.get(sessionId) ?? 0);
      sessions.set(sessionId, seq + 1);
      const body =
        overrides.body ??
        JSON.stringify({
          model: "demo-fake",
          messages: [{ role: "user", content: "Hello" }],
          max_tokens: 8,
          temperature: 0,
          stream: true,
        });
      const path = overrides.path ?? "/v1/chat/completions";
      const envelope = signEnvelope(
        {
          method: "POST",
          path,
          body,
          timestamp: Date.now(),
          nonce: overrides.nonce ?? newNonce(),
          sessionId,
          seq,
        },
        privateKey,
      );
      return { headers: { "x-softwell-auth": encodeEnvelopeHeader(envelope) }, body };
    },
  };
}

/** The ordered token texts of one SSE data stream. */
function tokenTexts(sseData: string[]): string[] {
  const texts: string[] = [];
  for (const data of sseData) {
    const parsed = JSON.parse(data) as {
      choices?: { delta?: { content?: string }; finish_reason?: string | null }[];
    };
    const choice = parsed.choices?.[0];
    if (typeof choice?.delta?.content === "string") {
      texts.push(choice.delta.content);
    }
  }
  return texts;
}

test("adapter: signed streaming request over the channel streams HHH", async () => {
  const srv = await startAuthedServer();
  try {
    const [donorEnd, clientEnd] = createInMemoryChannelPair();
    const stop = serveChannel(donorEnd, srv.baseUrl);
    const client = new ChannelClient(clientEnd);
    const signed = srv.sign();
    const chunks: string[] = [];
    for await (const data of client.requestStream({
      method: "POST",
      path: "/v1/chat/completions",
      headers: signed.headers,
      body: signed.body,
    })) {
      chunks.push(data);
    }
    assert.deepEqual(tokenTexts(chunks), ["H", "H", "H"]);
    stop();
  } finally {
    await srv.close();
  }
});

test("adapter: bad signature and replayed nonce are 401s, same as HTTP", async () => {
  const srv = await startAuthedServer();
  try {
    const [donorEnd, clientEnd] = createInMemoryChannelPair();
    const stop = serveChannel(donorEnd, srv.baseUrl);
    const client = new ChannelClient(clientEnd);

    // Bad signature: sign with a different key.
    const { privateKey: otherKey } = generateKeyPairSync("ed25519");
    const body = JSON.stringify({
      model: "demo-fake",
      messages: [{ role: "user", content: "Hello" }],
      max_tokens: 8,
      temperature: 0,
      stream: true,
    });
    const badEnvelope = signEnvelope(
      {
        method: "POST",
        path: "/v1/chat/completions",
        body,
        timestamp: Date.now(),
        nonce: newNonce(),
        sessionId: "bad-sig",
        seq: 0,
      },
      otherKey,
    );
    const badRes = await client.request({
      method: "POST",
      path: "/v1/chat/completions",
      headers: { "x-softwell-auth": encodeEnvelopeHeader(badEnvelope) },
      body,
    });
    // A 401 is a response frame, not a transport error — exactly as
    // fetch() resolves with the 401 over HTTP.
    assert.equal(badRes.status, 401);

    // Replayed nonce: sign twice with the same nonce and session/seq.
    const nonce = newNonce();
    const first = srv.sign({
      nonce,
      sessionId: "replay",
      seq: 0,
      body: JSON.stringify({
        model: "demo-fake",
        messages: [{ role: "user", content: "Hello" }],
        max_tokens: 8,
        temperature: 0,
        stream: false,
      }),
    });
    const res = await client.request({
      method: "POST",
      path: "/v1/chat/completions",
      headers: first.headers,
      body: first.body,
    });
    assert.equal(res.status, 200);
    const replay = srv.sign({ nonce, sessionId: "replay", seq: 0 });
    const replayRes = await client.request({
      method: "POST",
      path: "/v1/chat/completions",
      headers: replay.headers,
      body: replay.body,
    });
    assert.equal(replayRes.status, 401);
    stop();
  } finally {
    await srv.close();
  }
});

test("adapter: non-streaming request returns the full JSON response", async () => {
  const srv = await startAuthedServer();
  try {
    const [donorEnd, clientEnd] = createInMemoryChannelPair();
    const stop = serveChannel(donorEnd, srv.baseUrl);
    const client = new ChannelClient(clientEnd);
    const signed = srv.sign({
      body: JSON.stringify({
        model: "demo-fake",
        messages: [{ role: "user", content: "Hello" }],
        max_tokens: 8,
        temperature: 0,
        stream: false,
      }),
    });
    const res = await client.request({
      method: "POST",
      path: "/v1/chat/completions",
      headers: signed.headers,
      body: signed.body,
    });
    assert.equal(res.status, 200);
    const parsed = JSON.parse(res.body) as {
      choices?: { message?: { content?: string }; finish_reason?: string | null }[];
    };
    assert.equal(parsed.choices?.[0]?.message?.content, "HHH");
    assert.equal(parsed.choices?.[0]?.finish_reason, "stop");
    stop();
  } finally {
    await srv.close();
  }
});

test("adapter: token stream over the channel is identical to the same request over HTTP", async () => {
  const srv = await startAuthedServer();
  try {
    const [donorEnd, clientEnd] = createInMemoryChannelPair();
    const stop = serveChannel(donorEnd, srv.baseUrl);
    const client = new ChannelClient(clientEnd);

    // HTTP path first (its own session, so the sequence numbers do not collide).
    const httpSigned = srv.sign({ sessionId: "http-path" });
    const httpRes = await fetch(`${srv.baseUrl}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json", ...httpSigned.headers },
      body: httpSigned.body,
    });
    assert.equal(httpRes.status, 200);
    const httpText = await httpRes.text();
    const httpData = httpText
      .split("\n")
      .filter((line) => line.startsWith("data: "))
      .map((line) => line.slice("data: ".length))
      .filter((data) => data !== "[DONE]");
    const httpTokens = tokenTexts(httpData);

    // Channel path: same prompt, same shape, its own session.
    const chSigned = srv.sign({ sessionId: "channel-path" });
    const chData: string[] = [];
    for await (const data of client.requestStream({
      method: "POST",
      path: "/v1/chat/completions",
      headers: chSigned.headers,
      body: chSigned.body,
    })) {
      chData.push(data);
    }
    // The raw SSE frames differ only in the per-request id and created
    // timestamp; the token stream — the content that matters — must match.
    assert.deepEqual(tokenTexts(chData), httpTokens);
    assert.deepEqual(tokenTexts(chData), ["H", "H", "H"]);
    stop();
  } finally {
    await srv.close();
  }
});

test("adapter: a 200 KB prompt crosses the channel (chunking end to end)", async () => {
  const srv = await startAuthedServer();
  try {
    const [donorEnd, clientEnd] = createInMemoryChannelPair();
    const stop = serveChannel(donorEnd, srv.baseUrl);
    const client = new ChannelClient(clientEnd);
    const bigPrompt = "x".repeat(200_000);
    const signed = srv.sign({
      body: JSON.stringify({
        model: "demo-fake",
        messages: [{ role: "user", content: bigPrompt }],
        max_tokens: 8,
        temperature: 0,
        stream: false,
      }),
    });
    const res = await client.request({
      method: "POST",
      path: "/v1/chat/completions",
      headers: signed.headers,
      body: signed.body,
    });
    assert.equal(res.status, 200);
    const parsed = JSON.parse(res.body) as {
      choices?: { message?: { content?: string } }[];
    };
    assert.equal(parsed.choices?.[0]?.message?.content, "HHH");
    stop();
  } finally {
    await srv.close();
  }
});

// --- real werift loopback -----------------------------------------------------

test(
  "webrtc: signed streaming request over a real data channel streams HHH",
  { timeout: 90_000 },
  async () => {
    const srv = await startAuthedServer();
    const { pcA, pcB, channelA, channelB } = await connectLocalPeerPair(
      loopbackIceConfig(),
    );
    try {
      const stop = serveChannel(
        new WeriftChannelTransport(channelB),
        srv.baseUrl,
      );
      const client = new ChannelClient(
        new WeriftChannelTransport(channelA),
      );
      const signed = srv.sign({ sessionId: "webrtc-loopback" });
      const chunks: string[] = [];
      for await (const data of client.requestStream({
        method: "POST",
        path: "/v1/chat/completions",
        headers: signed.headers,
        body: signed.body,
      })) {
        chunks.push(data);
      }
      assert.deepEqual(tokenTexts(chunks), ["H", "H", "H"]);
      stop();
    } finally {
      pcA.close();
      pcB.close();
      await srv.close();
    }
  },
);
