/**
 * WebRTC donor process (docs/HOSTLESS-ENDPOINT.md §7 step 3).
 *
 * Boots the real serving stack as a child (`softwell serve <model>`,
 * exactly as test/server-e2e.test.ts does), then opens a werift
 * RTCPeerConnection and serves the loopback ApiServer over a data
 * channel — the same HTTP API, a different transport (Rule 1).
 *
 * Signaling is a minimal loopback HTTP endpoint in this process:
 *   GET  /healthz       -> { ok: true, apiPort, model }
 *   POST /signal/offer  -> { type: "offer", sdp } in, { type: "answer", sdp } out
 * The rendezvous is NOT the signaling path for this step. SDPs are
 * complete (non-trickle): both sides wait for ICE gathering before
 * exchanging, so one round trip suffices.
 *
 * The donor verifies nothing itself: the signed envelope in the
 * request frame's headers is verified by the loopback server's Step 1
 * auth gate, exactly as over HTTP (src/transport/http-over-channel.ts).
 *
 * Run: node scripts/webrtc-donor.ts [--model <dir>] [--mesh-port N]
 *      [--api-port N] [--signal-port N] [--owner-pubkey <base64>]
 * The process stays up until SIGINT/SIGTERM; it kills the serve child
 * on the way out. Nothing is exposed beyond loopback.
 */

import { spawn, type ChildProcess } from "node:child_process";
import * as fs from "node:fs";
import * as http from "node:http";
import * as path from "node:path";
import { fileURLToPath } from "node:url";
import {
  acceptOffer,
  createPeerConnection,
  loopbackIceConfig,
  waitForChannelOpen,
  WeriftChannelTransport,
  type SessionDescriptionJson,
} from "../src/transport/webrtc.ts";
import { serveChannel } from "../src/transport/http-over-channel.ts";

const ROOT = fileURLToPath(new URL("..", import.meta.url));
const CLI = path.join(ROOT, "src", "cli.ts");
const PIDFILE = path.join(ROOT, "data", "softwell.pid");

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

/** Fail clearly when a port the donor needs is already in use. */
async function assertPortFree(port: number): Promise<void> {
  const { createServer } = await import("node:net");
  await new Promise<void>((resolve, reject) => {
    const probe = createServer();
    probe.once("error", (err: Error) => {
      reject(new Error(`port ${port} is not free (${err.message})`));
    });
    probe.listen(port, "127.0.0.1", () => {
      probe.close(() => resolve());
    });
  });
}

async function waitForReady(apiPort: number, timeoutMs: number): Promise<void> {
  const started = Date.now();
  for (;;) {
    try {
      const res = await fetch(`http://127.0.0.1:${apiPort}/readyz`);
      if (res.ok) return;
    } catch {
      // Not up yet.
    }
    if (Date.now() - started > timeoutMs) {
      throw new Error(`serve child did not become ready within ${timeoutMs / 1000}s`);
    }
    await sleep(500);
  }
}

function readJsonBody(req: http.IncomingMessage): Promise<unknown> {
  return new Promise((resolve, reject) => {
    const chunks: Buffer[] = [];
    req.on("data", (chunk: Buffer | string) => {
      chunks.push(Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk));
    });
    req.on("end", () => {
      try {
        resolve(JSON.parse(Buffer.concat(chunks).toString("utf8")) as unknown);
      } catch (err) {
        reject(err);
      }
    });
    req.on("error", reject);
  });
}

async function main(): Promise<void> {
  const model = arg("--model", path.join(ROOT, "demo", "models", "demo-100m"));
  const meshPort = Number(arg("--mesh-port", "18510"));
  const apiPort = Number(arg("--api-port", "18520"));
  const signalPort = Number(arg("--signal-port", "18531"));
  const ownerPubkey = hasArg("--owner-pubkey")
    ? arg("--owner-pubkey", "")
    : undefined;

  await assertPortFree(meshPort);
  await assertPortFree(apiPort);
  await assertPortFree(signalPort);
  if (!fs.existsSync(path.join(model, "model.safetensors"))) {
    throw new Error(`demo model not built: ${model} — run \`npm run make-demo-model-100m\``);
  }

  // A stale pidfile from a crashed run would make the CLI refuse to
  // start; the ports are free, so no server is running and it is stale.
  try {
    fs.unlinkSync(PIDFILE);
  } catch {
    // No pidfile; nothing to do.
  }

  const serveArgs = [
    CLI,
    "serve",
    model,
    "--port",
    String(meshPort),
    "--api-port",
    String(apiPort),
  ];
  if (ownerPubkey !== undefined) {
    serveArgs.push("--owner-pubkey", ownerPubkey);
  }
  console.log(`[donor] spawning serve child: node ${serveArgs.join(" ")}`);
  const serveChild: ChildProcess = spawn(process.execPath, serveArgs, {
    cwd: ROOT,
    stdio: ["ignore", "pipe", "pipe"],
  });
  serveChild.stdout?.on("data", (d: Buffer) => {
    for (const line of d.toString("utf8").split("\n")) {
      if (line.trim().length > 0) console.log(`[serve] ${line}`);
    }
  });
  serveChild.stderr?.on("data", (d: Buffer) => {
    for (const line of d.toString("utf8").split("\n")) {
      if (line.trim().length > 0) console.log(`[serve:err] ${line}`);
    }
  });
  const serveExited = new Promise<number | null>((resolve) => {
    serveChild.once("exit", (code) => resolve(code));
  });

  let pc: ReturnType<typeof createPeerConnection> | null = null;
  let stopServing: (() => void) | null = null;
  let channelOpenedAt: number | null = null;

  const baseUrl = `http://127.0.0.1:${apiPort}`;
  const signalServer = http.createServer((req, res) => {
    void (async () => {
      const url = new URL(req.url ?? "/", "http://localhost");
      if (req.method === "GET" && url.pathname === "/healthz") {
        res.writeHead(200, { "content-type": "application/json" });
        res.end(JSON.stringify({ ok: true, apiPort, model }));
        return;
      }
      if (req.method === "POST" && url.pathname === "/signal/offer") {
        let body: unknown;
        try {
          body = await readJsonBody(req);
        } catch {
          res.writeHead(400, { "content-type": "application/json" });
          res.end(JSON.stringify({ error: "request body is not valid JSON" }));
          return;
        }
        const offer = body as SessionDescriptionJson | null;
        if (
          offer === null ||
          typeof offer !== "object" ||
          offer.type !== "offer" ||
          typeof offer.sdp !== "string"
        ) {
          res.writeHead(400, { "content-type": "application/json" });
          res.end(JSON.stringify({ error: "body must be { type: \"offer\", sdp }" }));
          return;
        }
        // One peer connection at a time: a second offer replaces the first.
        if (pc !== null) {
          try {
            pc.close();
          } catch {
            // Already closed.
          }
          pc = null;
          stopServing?.();
          stopServing = null;
        }
        const started = Date.now();
        const donorPc = createPeerConnection(loopbackIceConfig());
        pc = donorPc;
        donorPc.ondatachannel = (e: { channel: import("werift").RTCDataChannel }) => {
          const transport = new WeriftChannelTransport(e.channel);
          console.log(`[donor] data channel "${e.channel.label}" accepted`);
          stopServing = serveChannel(transport, baseUrl);
          void waitForChannelOpen(e.channel)
            .then(() => {
              channelOpenedAt = Date.now();
              console.log(
                `[donor] channel open ${channelOpenedAt - started} ms after offer`,
              );
            })
            .catch((err: unknown) => {
              console.log(
                `[donor] channel failed to open: ${err instanceof Error ? err.message : String(err)}`,
              );
            });
          e.channel.onclose = () => {
            console.log("[donor] channel closed");
            stopServing?.();
            stopServing = null;
          };
        };
        const answer = await acceptOffer(donorPc, offer);
        res.writeHead(200, { "content-type": "application/json" });
        res.end(JSON.stringify(answer));
        console.log(`[donor] offer answered in ${Date.now() - started} ms`);
        return;
      }
      res.writeHead(404, { "content-type": "application/json" });
      res.end(JSON.stringify({ error: "not found" }));
    })().catch((err: unknown) => {
      console.error(
        `[donor] signaling error: ${err instanceof Error ? err.message : String(err)}`,
      );
      if (!res.headersSent) {
        res.writeHead(500, { "content-type": "application/json" });
        res.end(JSON.stringify({ error: "internal error" }));
      }
    });
  });

  const cleanup = async (signal: string): Promise<void> => {
    console.log(`[donor] ${signal}: shutting down`);
    signalServer.close();
    if (pc !== null) {
      try {
        pc.close();
      } catch {
        // Already closed.
      }
    }
    stopServing?.();
    serveChild.kill("SIGTERM");
    const exited = await Promise.race([
      serveExited,
      sleep(10_000).then(() => null),
    ]);
    if (exited === null) {
      console.log("[donor] serve child did not exit; SIGKILL");
      serveChild.kill("SIGKILL");
    }
    process.exit(0);
  };
  process.on("SIGINT", () => void cleanup("SIGINT"));
  process.on("SIGTERM", () => void cleanup("SIGTERM"));

  await waitForReady(apiPort, 90_000);
  console.log(`[donor] serve child ready (api http://127.0.0.1:${apiPort})`);
  await new Promise<void>((resolve) => {
    signalServer.listen(signalPort, "127.0.0.1", () => resolve());
  });
  console.log(
    `[donor] ready: signal http://127.0.0.1:${signalPort} (POST /signal/offer)`,
  );
  console.log(`[donor] auth ${ownerPubkey !== undefined ? "on (owner pubkey configured)" : "off"}`);
}

main().catch((err: unknown) => {
  console.error(`[donor] fatal: ${err instanceof Error ? err.message : String(err)}`);
  process.exit(1);
});
