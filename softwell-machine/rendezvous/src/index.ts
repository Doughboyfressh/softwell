/**
 * softwell-machine — rendezvous Worker entrypoint
 * (docs/HOSTLESS-ENDPOINT.md §2, build step 2).
 *
 * Routes (all JSON):
 *   PUT  /donors     — donor announce (signature + allowlist verified, §2.3)
 *   GET  /donors     — phone read: live rows only + the allowlist (§2.3)
 *   POST /allowlist  — owner approves a donor key (owner-signed, §2.3)
 *   GET  /healthz    — liveness, no auth
 *   scheduled        — 1-minute expiry sweep (§2.4)
 *
 * Nothing else. The Worker is dumb by design (§2.2): no ranking,
 * no pagination, no search — the phone ranks locally.
 */

import {
  handleAllowlistAdd,
  handleAnnounce,
  handleRead,
  handleSweep,
  type D1Like,
  type RendezvousEnv,
} from "./handler.ts";

/** Worker bindings: D1 database + owner public key (base64, raw 32 bytes). */
export interface Env {
  DB: D1Like;
  OWNER_PUBKEY: string;
}

function jsonResponse(
  status: number,
  body: Record<string, unknown>,
): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "content-type": "application/json" },
  });
}

async function readJsonBody(request: Request): Promise<unknown> {
  try {
    return (await request.json()) as unknown;
  } catch {
    return null;
  }
}

async function handleFetch(
  request: Request,
  env: Env,
  _ctx?: { waitUntil(promise: Promise<unknown>): void },
): Promise<Response> {
  const url = new URL(request.url);
  const rendezvousEnv: RendezvousEnv = {
    db: env.DB,
    ownerPublicKey: env.OWNER_PUBKEY,
  };
  const nowMs = Date.now();

  if (request.method === "GET" && url.pathname === "/healthz") {
    return jsonResponse(200, { ok: true });
  }
  if (request.method === "PUT" && url.pathname === "/donors") {
    const body = await readJsonBody(request);
    if (body === null) {
      return jsonResponse(400, { ok: false, error: "request body must be JSON" });
    }
    const result = await handleAnnounce(rendezvousEnv, body, nowMs);
    return jsonResponse(result.status, result.body);
  }
  if (request.method === "GET" && url.pathname === "/donors") {
    const result = await handleRead(rendezvousEnv, nowMs);
    return jsonResponse(result.status, result.body);
  }
  if (request.method === "POST" && url.pathname === "/allowlist") {
    const body = await readJsonBody(request);
    if (body === null) {
      return jsonResponse(400, { ok: false, error: "request body must be JSON" });
    }
    const result = await handleAllowlistAdd(rendezvousEnv, body, nowMs);
    return jsonResponse(result.status, result.body);
  }
  return jsonResponse(404, { ok: false, error: "not found" });
}

async function handleScheduled(env: Env): Promise<void> {
  const rendezvousEnv: RendezvousEnv = {
    db: env.DB,
    ownerPublicKey: env.OWNER_PUBKEY,
  };
  await handleSweep(rendezvousEnv, Date.now());
}

export default {
  fetch: handleFetch,
  scheduled: async (
    _event: { cron: string },
    env: Env,
    _ctx: { waitUntil(promise: Promise<unknown>): void },
  ): Promise<void> => {
    await handleScheduled(env);
  },
};
