/**
 * Two-process loopback proof for Step 3 (docs/HOSTLESS-ENDPOINT.md §7).
 *
 * This process is the client; the donor is a child process
 * (scripts/webrtc-donor.ts, which itself spawns `softwell serve` for
 * demo/models/demo-100m). The client:
 *   1. generates an ephemeral owner keypair in memory (the donor gets
 *      only the public key — no private key leaves this process),
 *   2. exchanges complete SDPs with the donor's loopback signaling
 *      endpoint and opens the data channel,
 *   3. sends a signed POST /v1/chat/completions (stream, "Hello world",
 *      8 tokens, temp 0) over the channel and records the tokens,
 *   4. makes the same request over plain HTTP to the donor's API and
 *      compares the token streams — Rule 1: same API, different
 *      transport. The token texts must match byte-for-byte (the raw
 *      SSE frames differ only in the per-request id and created
 *      timestamp, which are random per request by design).
 *
 * Prints the measured timings and exits 0 only when the channel
 * proof and the byte-identity check both pass. The donor child is
 * always cleaned up (SIGTERM, then SIGKILL).
 *
 * Run: node scripts/webrtc-loopback.ts [--prompt <text>] [--max-tokens N]
 *      [--mesh-port N] [--api-port N] [--signal-port N]
 */

import { spawn, type ChildProcess } from "node:child_process";
import { generateKeyPairSync } from "node:crypto";
import * as path from "node:path";
import { fileURLToPath } from "node:url";
import {
  encodeEnvelopeHeader,
  newNonce,
  publicKeyToBase64,
  signEnvelope,
} from "../src/api/auth.ts";
import {
  applyAnswer,
  createCompleteOffer,
  createPeerConnection,
  loopbackIceConfig,
  SOFTWELL_CHANNEL_LABEL,
  waitForChannelOpen,
  WeriftChannelTransport,
} from "../src/transport/webrtc.ts";
import { ChannelClient } from "../src/transport/http-over-channel.ts";

const ROOT = fileURLToPath(new URL("..", import.meta.url));
const DONOR = path.join(ROOT, "scripts", "webrtc-donor.ts");
const MODEL = path.join(ROOT, "demo", "models", "demo-100m");

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function arg(name: string, fallback: string): string {
  const i = process.argv.indexOf(name);
  return i >= 0 && i + 1 < process.argv.length
    ? (process.argv[i + 1] as string)
    : fallback;
}

async function waitForHealthz(signalPort: number, timeoutMs: number): Promise<void> {
  const started = Date.now();
  for (;;) {
    try {
      const res = await fetch(`http://127.0.0.1:${signalPort}/healthz`);
      if (res.ok) return;
    } catch {
      // Not up yet.
    }
    if (Date.now() - started > timeoutMs) {
      throw new Error(`donor signaling did not become ready within ${timeoutMs / 1000}s`);
    }
    await sleep(500);
  }
}

/** The ordered token texts of one SSE data stream. */
function tokenTexts(sseData: string[]): string[] {
  const texts: string[] = [];
  for (const data of sseData) {
    const parsed = JSON.parse(data) as {
      choices?: { delta?: { content?: string } }[];
    };
    const content = parsed.choices?.[0]?.delta?.content;
    if (typeof content === "string") texts.push(content);
  }
  return texts;
}

async function main(): Promise<void> {
  const prompt = arg("--prompt", "Hello world");
  const maxTokens = Number(arg("--max-tokens", "8"));
  const meshPort = Number(arg("--mesh-port", "18510"));
  const apiPort = Number(arg("--api-port", "18520"));
  const signalPort = Number(arg("--signal-port", "18531"));

  // Ephemeral owner keypair: the private key never leaves this process.
  const { publicKey, privateKey } = generateKeyPairSync("ed25519");
  const ownerPubkey = publicKeyToBase64(publicKey);

  const donor: ChildProcess = spawn(
    process.execPath,
    [
      DONOR,
      "--model",
      MODEL,
      "--mesh-port",
      String(meshPort),
      "--api-port",
      String(apiPort),
      "--signal-port",
      String(signalPort),
      "--owner-pubkey",
      ownerPubkey,
    ],
    { cwd: ROOT, stdio: ["ignore", "pipe", "pipe"] },
  );
  donor.stdout?.on("data", (d: Buffer) => {
    for (const line of d.toString("utf8").split("\n")) {
      if (line.trim().length > 0) console.log(line);
    }
  });
  donor.stderr?.on("data", (d: Buffer) => {
    for (const line of d.toString("utf8").split("\n")) {
      if (line.trim().length > 0) console.log(`[donor:err] ${line}`);
    }
  });
  const donorExited = new Promise<number | null>((resolve) => {
    donor.once("exit", (code) => resolve(code));
  });

  const cleanup = async (): Promise<void> => {
    donor.kill("SIGTERM");
    const exited = await Promise.race([
      donorExited,
      sleep(10_000).then(() => null),
    ]);
    if (exited === null) donor.kill("SIGKILL");
  };

  try {
    const t0 = Date.now();
    await waitForHealthz(signalPort, 120_000);
    console.log(`[proof] donor signaling ready in ${Date.now() - t0} ms`);

    // Client peer connection: create the channel, exchange complete SDPs.
    const pc = createPeerConnection(loopbackIceConfig());
    const channel = pc.createDataChannel(SOFTWELL_CHANNEL_LABEL, { ordered: true });
    const connectStarted = Date.now();
    const offer = await createCompleteOffer(pc);
    const answerRes = await fetch(`http://127.0.0.1:${signalPort}/signal/offer`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(offer),
    });
    if (!answerRes.ok) {
      throw new Error(`signaling failed: HTTP ${answerRes.status}`);
    }
    const answer = (await answerRes.json()) as { type: "answer"; sdp: string };
    await applyAnswer(pc, answer);
    await waitForChannelOpen(channel, 60_000);
    const connectMs = Date.now() - connectStarted;
    console.log(`[proof] data channel open in ${connectMs} ms`);

    const client = new ChannelClient(new WeriftChannelTransport(channel));
    const body = JSON.stringify({
      messages: [{ role: "user", content: prompt }],
      max_tokens: maxTokens,
      temperature: 0,
      stream: true,
    });

    // Channel path.
    const chSession = "loopback-channel";
    const chEnvelope = signEnvelope(
      {
        method: "POST",
        path: "/v1/chat/completions",
        body,
        timestamp: Date.now(),
        nonce: newNonce(),
        sessionId: chSession,
        seq: 0,
      },
      privateKey,
    );
    const chStarted = Date.now();
    let chFirstTokenAt: number | null = null;
    const chData: string[] = [];
    for await (const data of client.requestStream({
      method: "POST",
      path: "/v1/chat/completions",
      headers: { "x-softwell-auth": encodeEnvelopeHeader(chEnvelope) },
      body,
    })) {
      if (chFirstTokenAt === null) chFirstTokenAt = Date.now();
      chData.push(data);
    }
    const chMs = Date.now() - chStarted;
    const chTokens = tokenTexts(chData);
    const chTtftMs = chFirstTokenAt === null ? null : chFirstTokenAt - chStarted;
    console.log(
      `[proof] channel: ${chTokens.length} tokens in ${chMs} ms ` +
        `(TTFT ${chTtftMs ?? "?"} ms, ${chTokens.length > 0 ? (chTokens.length / (chMs / 1000)).toFixed(2) : "0.00"} tok/s)`,
    );
    console.log(`[proof] channel tokens: ${JSON.stringify(chTokens.join(""))}`);

    // HTTP path: same prompt, its own session (fresh sequence numbers).
    const httpSession = "loopback-http";
    const httpEnvelope = signEnvelope(
      {
        method: "POST",
        path: "/v1/chat/completions",
        body,
        timestamp: Date.now(),
        nonce: newNonce(),
        sessionId: httpSession,
        seq: 0,
      },
      privateKey,
    );
    const httpRes = await fetch(`http://127.0.0.1:${apiPort}/v1/chat/completions`, {
      method: "POST",
      headers: {
        "content-type": "application/json",
        "x-softwell-auth": encodeEnvelopeHeader(httpEnvelope),
      },
      body,
    });
    if (!httpRes.ok) {
      throw new Error(`HTTP comparison request failed: HTTP ${httpRes.status}`);
    }
    const httpText = await httpRes.text();
    const httpData = httpText
      .split("\n")
      .filter((line) => line.startsWith("data: "))
      .map((line) => line.slice("data: ".length))
      .filter((data) => data !== "[DONE]");
    const httpTokens = tokenTexts(httpData);
    console.log(`[proof] http tokens:    ${JSON.stringify(httpTokens.join(""))}`);

    const identical =
      chTokens.length === httpTokens.length &&
      chTokens.every((t, i) => t === httpTokens[i]);
    console.log(
      `[proof] Rule 1 byte-identity (token texts): ${identical ? "PASS" : "FAIL"}`,
    );
    if (!identical) {
      throw new Error(
        `token streams differ: channel ${JSON.stringify(chTokens)} vs http ${JSON.stringify(httpTokens)}`,
      );
    }
    if (chTokens.length === 0) {
      throw new Error("channel streamed zero tokens");
    }
    console.log("[proof] LOOPBACK PROOF OK");
    pc.close();
  } finally {
    await cleanup();
  }
}

main().catch((err: unknown) => {
  console.error(`[proof] FAIL: ${err instanceof Error ? err.message : String(err)}`);
  process.exit(1);
});
