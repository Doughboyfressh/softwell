/**
 * Phone light client runner for Step 4 (docs/HOSTLESS-ENDPOINT.md §7).
 *
 * Three modes:
 *
 *   --keygen
 *     Generate a fresh owner Ed25519 keypair and print it: the public
 *     key (base64, the value the rendezvous OWNER_PUBKEY var and the
 *     donor --owner-pubkey flag take) and the private key as a JWK.
 *     Nothing is written to disk. The private JWK must go into the
 *     phone's keychain (biometric-gated, §4.3) and nowhere else —
 *     never into this repo, never into the rendezvous, never onto a
 *     donor. Treat the printed JWK like a password and clear the
 *     terminal after copying it.
 *
 *   --approve <donor-pubkey-base64> --private-key-jwk <jwk-json>
 *     Print the allowlist entry (pubkey + owner signature) to POST
 *     to the rendezvous /allowlist endpoint. This is the client-side
 *     half of approving a donor (§2.3) and of the re-key procedure
 *     (docs §2.6): after the Worker is re-keyed to the real owner
 *     key, every donor key is approved this way.
 *
 *   (default) live two-process proof
 *     Plays the phone side against a live donor process
 *     (scripts/webrtc-donor.ts, which itself spawns `softwell serve`
 *     for demo/models/demo-100m): discovers nothing (direct signal
 *     transport — rendezvous-mediated signaling is unbuilt, see the
 *     module doc), opens the data channel, sends a signed
 *     POST /v1/chat/completions (stream, 8 tokens, temp 0) over the
 *     channel, then makes the same request over plain HTTP and
 *     compares the token streams — Rule 1: same API, different
 *     transport. Token texts must match byte-for-byte. Prints the
 *     measured timings and exits 0 only when the channel proof and
 *     the byte-identity check both pass.
 *
 *   --rendezvous <url> [--owner-pubkey <base64>]
 *     Additionally (or on its own, with --list-only): fetch GET
 *     /donors, verify every record and allowlist entry, and print
 *     the ranked live list with rejections. With --list-only no
 *     donor is spawned and no generation runs. The owner public key
 *     defaults to the run's keypair (ephemeral, unless
 *     --private-key-jwk is given), so against the live rendezvous —
 *     still keyed to the throwaway test owner key — verification
 *     against the real owner key is a re-key-time check, not a
 *     local one; the output says so.
 *
 * Run: node scripts/phone-client.ts [--prompt <text>] [--max-tokens N]
 *      [--mesh-port N] [--api-port N] [--signal-port N]
 *      [--donor-signal <url>] [--rendezvous <url>] [--list-only]
 *      [--owner-pubkey <base64>] [--private-key-jwk <jwk-json>]
 *      [--keygen] [--approve <donor-pubkey-base64>]
 */

import { spawn, type ChildProcess } from "node:child_process";
import * as path from "node:path";
import { fileURLToPath } from "node:url";
import {
  PhoneClient,
  RENDEZVOUS_URL,
  approveDonorKey,
  directSignalTransport,
  exportOwnerPrivateKeyJwk,
  fetchDonorList,
  generateOwnerKeypair,
  ownerKeypairFromPrivateJwk,
  sseDataToTokenTexts,
  type OwnerKeypair,
} from "../src/transport/phone-client.ts";
import {
  encodeEnvelopeHeader,
  newNonce,
  signEnvelope,
} from "../src/api/auth.ts";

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

function hasArg(name: string): boolean {
  return process.argv.includes(name);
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

async function listDonors(
  rendezvousUrl: string,
  ownerPublicKeyBase64: string,
): Promise<void> {
  console.log(`[phone] rendezvous GET /donors ${rendezvousUrl}`);
  const result = await fetchDonorList(rendezvousUrl, ownerPublicKeyBase64);
  console.log(
    `[phone] listed ${result.listed}, verified ${result.donors.length}, rejected ${result.rejected.length}`,
  );
  for (const donor of result.donors) {
    const r = donor.record;
    console.log(
      `[phone]   live: ${r.donorId} model=${r.caps.model} hot=${r.caps.hotResident} load=${r.caps.load} vramGiB=${r.caps.vramGiB}`,
    );
  }
  for (const rejected of result.rejected) {
    console.log(`[phone]   rejected: ${rejected.donorId} — ${rejected.reason}`);
  }
  if (result.donors.length === 0) {
    console.log("[phone] no verified live donor in the list");
  }
}

async function main(): Promise<void> {
  // --keygen: print a fresh owner keypair, write nothing.
  if (hasArg("--keygen")) {
    const kp = generateOwnerKeypair();
    console.log("[phone] fresh owner keypair (generated in memory, nothing written):");
    console.log(`[phone] owner public key (base64): ${kp.publicKeyBase64}`);
    console.log(`[phone] owner private key (JWK): ${exportOwnerPrivateKeyJwk(kp.privateKey)}`);
    console.log("[phone] STORAGE: put the private JWK in the phone keychain, biometric-gated.");
    console.log("[phone] It must never go into this repo, the rendezvous, or a donor.");
    console.log("[phone] Clear this terminal after copying it. The public key is the value");
    console.log("[phone] the rendezvous OWNER_PUBKEY var and donor --owner-pubkey take.");
    return;
  }

  // Owner keypair for this run: loaded, or ephemeral in memory.
  let ownerKeypair: OwnerKeypair;
  if (hasArg("--private-key-jwk")) {
    ownerKeypair = ownerKeypairFromPrivateJwk(arg("--private-key-jwk", ""));
    console.log("[phone] owner key loaded from --private-key-jwk");
  } else {
    ownerKeypair = generateOwnerKeypair();
    console.log("[phone] ephemeral owner keypair (private key never leaves this process)");
  }
  console.log(`[phone] owner public key: ${ownerKeypair.publicKeyBase64}`);

  // --approve: print the allowlist entry for a donor key, nothing else.
  if (hasArg("--approve")) {
    const donorPubkey = arg("--approve", "");
    const entry = approveDonorKey(ownerKeypair.privateKey, donorPubkey);
    console.log("[phone] allowlist entry (POST this JSON to the rendezvous /allowlist):");
    console.log(JSON.stringify(entry));
    return;
  }

  // Discovery (optional): list + verify + rank from the rendezvous.
  const rendezvousUrl = hasArg("--rendezvous")
    ? arg("--rendezvous", RENDEZVOUS_URL)
    : null;
  const listOwnerPubkey = hasArg("--owner-pubkey")
    ? arg("--owner-pubkey", "")
    : ownerKeypair.publicKeyBase64;
  if (rendezvousUrl !== null) {
    if (!hasArg("--owner-pubkey")) {
      console.log(
        "[phone] note: verifying the list against this run's keypair — against the live",
      );
      console.log(
        "[phone] rendezvous (still keyed to the throwaway test owner key) that verifies",
      );
      console.log(
        "[phone] nothing real. Pass --owner-pubkey <base64> to verify against the real key.",
      );
    }
    await listDonors(rendezvousUrl, listOwnerPubkey);
    if (hasArg("--list-only")) return;
  }

  const prompt = arg("--prompt", "Hello world");
  const maxTokens = Number(arg("--max-tokens", "8"));
  const meshPort = Number(arg("--mesh-port", "18610"));
  const apiPort = Number(arg("--api-port", "18620"));
  const signalPort = Number(arg("--signal-port", "18631"));
  const directSignalUrl = hasArg("--donor-signal")
    ? arg("--donor-signal", "")
    : null;

  let donor: ChildProcess | null = null;
  let donorExited: Promise<number | null> | null = null;
  let apiBase = "";
  let signalBase = "";
  if (directSignalUrl !== null) {
    signalBase = directSignalUrl.replace(/\/+$/, "");
    // The HTTP comparison needs the donor's API port: derive it from
    // --api-port (the caller runs the donor and knows both ports).
    apiBase = `http://127.0.0.1:${apiPort}`;
    console.log(`[phone] using existing donor signal endpoint ${signalBase}`);
  } else {
    donor = spawn(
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
        ownerKeypair.publicKeyBase64,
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
    donorExited = new Promise<number | null>((resolve) => {
      donor?.once("exit", (code) => resolve(code));
    });
    signalBase = `http://127.0.0.1:${signalPort}`;
    apiBase = `http://127.0.0.1:${apiPort}`;
  }

  const cleanup = async (): Promise<void> => {
    if (donor === null || donorExited === null) return;
    donor.kill("SIGTERM");
    const exited = await Promise.race([
      donorExited,
      sleep(10_000).then(() => null),
    ]);
    if (exited === null) donor.kill("SIGKILL");
  };

  try {
    const t0 = Date.now();
    if (donor !== null) {
      await waitForHealthz(signalPort, 120_000);
      console.log(`[phone] donor signaling ready in ${Date.now() - t0} ms`);
    }

    const connectStarted = Date.now();
    const client = await PhoneClient.connect({
      ownerKeypair,
      signal: directSignalTransport(signalBase),
      sessionId: "phone-client-proof",
    });
    const connectMs = Date.now() - connectStarted;
    console.log(`[phone] data channel open in ${connectMs} ms`);
    try {
      // Channel path.
      const chStarted = Date.now();
      let chFirstTokenAt: number | null = null;
      const chTexts: string[] = [];
      for await (const text of client.generate(prompt, {
        maxTokens,
        temperature: 0,
      })) {
        if (chFirstTokenAt === null) chFirstTokenAt = Date.now();
        chTexts.push(text);
      }
      const chMs = Date.now() - chStarted;
      const chTtftMs = chFirstTokenAt === null ? null : chFirstTokenAt - chStarted;
      console.log(
        `[phone] channel: ${chTexts.length} tokens in ${chMs} ms ` +
          `(TTFT ${chTtftMs ?? "?"} ms, ${chTexts.length > 0 ? (chTexts.length / (chMs / 1000)).toFixed(2) : "0.00"} tok/s)`,
      );
      console.log(`[phone] channel tokens: ${JSON.stringify(chTexts.join(""))}`);

      // HTTP path: same prompt, its own session (fresh sequence numbers).
      const body = JSON.stringify({
        messages: [{ role: "user", content: prompt }],
        max_tokens: maxTokens,
        temperature: 0,
        stream: true,
      });
      const httpEnvelope = signEnvelope(
        {
          method: "POST",
          path: "/v1/chat/completions",
          body,
          timestamp: Date.now(),
          nonce: newNonce(),
          sessionId: "phone-client-proof-http",
          seq: 0,
        },
        ownerKeypair.privateKey,
      );
      const httpRes = await fetch(`${apiBase}/v1/chat/completions`, {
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
      const httpTokens = sseDataToTokenTexts(httpData);
      console.log(`[phone] http tokens:    ${JSON.stringify(httpTokens.join(""))}`);

      const identical =
        chTexts.length === httpTokens.length &&
        chTexts.every((t, i) => t === httpTokens[i]);
      console.log(
        `[phone] Rule 1 byte-identity (token texts): ${identical ? "PASS" : "FAIL"}`,
      );
      if (!identical) {
        throw new Error(
          `token streams differ: channel ${JSON.stringify(chTexts)} vs http ${JSON.stringify(httpTokens)}`,
        );
      }
      if (chTexts.length === 0) {
        throw new Error("channel streamed zero tokens");
      }
      console.log("[phone] PHONE CLIENT PROOF OK");
    } finally {
      client.close();
    }
  } finally {
    await cleanup();
  }
}

main().catch((err: unknown) => {
  console.error(`[phone] FAIL: ${err instanceof Error ? err.message : String(err)}`);
  process.exit(1);
});
