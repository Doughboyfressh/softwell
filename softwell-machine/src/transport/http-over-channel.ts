/**
 * softwell-machine — the OpenAI-compatible API over a WebRTC data channel
 * (docs/HOSTLESS-ENDPOINT.md §1 Rule 1; build step 3).
 *
 * The donor side of this module is a transport adapter, not a second
 * server: a request frame is forwarded unchanged to the donor's
 * loopback ApiServer with fetch(), and the response comes back as
 * frames. The same routes, the same request shapes, the same SSE token
 * frames as POST /v1/chat/completions — the transport changes, the API
 * does not. Auth is verified exactly once, by the loopback server's
 * Step 1 gate (src/api/auth.ts): the adapter forwards the
 * "x-softwell-auth" header untouched and never verifies the envelope
 * itself — the verifier is stateful, and a second verification would
 * reject the request as a replay (used nonce, advanced sequence).
 *
 * One in-flight request per channel is the steady state (the phone
 * sends one request at a time), but the client tracks requests by id
 * so sequential requests on one channel are safe: a late frame for a
 * finished id is ignored.
 *
 * Node built-ins only (fetch, TextDecoder). The only new dependency
 * in the whole step is werift, one layer down (src/transport/webrtc.ts).
 */

import { randomUUID } from "node:crypto";
import {
  encodeFramedMessage,
  FrameReassembler,
  type ChannelMessage,
  type ChannelRequest,
} from "./frame.ts";
import type { ChannelTransport } from "./webrtc.ts";

/** A completed non-streaming response over the channel. */
export interface ChannelHttpResponse {
  status: number;
  headers: Record<string, string>;
  body: string;
}

/** What the client sends: method, path, headers, body. */
export interface ChannelHttpRequest {
  method: string;
  path: string;
  headers: Record<string, string>;
  body: string;
}

/** Send one framed message on a transport (chunked at 64 KiB by the framer). */
function sendMessage(transport: ChannelTransport, message: ChannelMessage): void {
  for (const chunk of encodeFramedMessage(JSON.stringify(message))) {
    transport.send(chunk);
  }
}

/**
 * Donor side: serve HTTP-shaped requests arriving on a data channel by
 * forwarding them to the loopback ApiServer at `baseUrl` (e.g.
 * "http://127.0.0.1:18420"). Returns a stop function. Streaming
 * responses are forwarded as one "sse" frame per `data:` line plus a
 * final "end" frame; non-streaming responses come back as one
 * "response" frame. HTTP-level failures (401, 404, 503) are "response"
 * frames carrying the status — the client sees the same status it
 * would over HTTP. Only transport-level failures (unreachable loopback
 * server, malformed frame) become "error" frames.
 */
export function serveChannel(
  transport: ChannelTransport,
  baseUrl: string,
): () => void {
  const reassembler = new FrameReassembler();
  const aborters = new Map<string, AbortController>();
  let stopped = false;

  function stop(): void {
    stopped = true;
    for (const aborter of aborters.values()) aborter.abort();
    aborters.clear();
  }

  transport.onClose(() => stop());

  transport.onMessage((data) => {
    if (stopped) return;
    let messages: string[];
    try {
      messages = reassembler.push(
        typeof data === "string" ? Buffer.from(data, "utf8") : data,
      );
    } catch (err) {
      // A corrupt frame fails loudly for this channel: the client must
      // reconnect rather than continue on a desynchronised stream.
      console.error(`[webrtc] frame error: ${err instanceof Error ? err.message : String(err)}`);
      return;
    }
    for (const text of messages) {
      void handleRequestText(text);
    }
  });

  async function handleRequestText(text: string): Promise<void> {
    let parsed: unknown;
    try {
      parsed = JSON.parse(text) as unknown;
    } catch {
      return;
    }
    if (
      typeof parsed !== "object" ||
      parsed === null ||
      (parsed as { kind?: unknown }).kind !== "request"
    ) {
      return;
    }
    const req = parsed as ChannelRequest;
    const aborter = new AbortController();
    aborters.set(req.id, aborter);
    try {
      const res = await fetch(`${baseUrl}${req.path}`, {
        method: req.method,
        headers: req.headers,
        body: req.method === "POST" ? req.body : undefined,
        signal: aborter.signal,
      });
      if (stopped) return;
      const contentType = res.headers.get("content-type") ?? "";
      if (contentType.startsWith("text/event-stream")) {
        await forwardStream(req.id, res, aborter.signal);
      } else {
        const body = await res.text();
        if (stopped) return;
        sendMessage(transport, {
          kind: "response",
          id: req.id,
          status: res.status,
          headers: Object.fromEntries(res.headers.entries()),
          body,
        });
      }
    } catch (err) {
      if (stopped) return;
      if (err instanceof Error && err.name === "AbortError") return;
      sendMessage(transport, {
        kind: "error",
        id: req.id,
        status: 502,
        message: `loopback API unreachable: ${err instanceof Error ? err.message : String(err)}`,
      });
    } finally {
      aborters.delete(req.id);
    }
  }

  async function forwardStream(
    id: string,
    res: Response,
    signal: AbortSignal,
  ): Promise<void> {
    if (res.body === null) {
      sendMessage(transport, { kind: "end", id });
      return;
    }
    const reader = res.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let pending = "";
    try {
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        if (signal.aborted || stopped) return;
        pending += decoder.decode(value, { stream: true });
        let newline = pending.indexOf("\n");
        while (newline >= 0) {
          const line = pending.slice(0, newline).trim();
          pending = pending.slice(newline + 1);
          if (line.startsWith("data: ")) {
            const data = line.slice("data: ".length);
            if (data === "[DONE]") {
              sendMessage(transport, { kind: "end", id });
              return;
            }
            sendMessage(transport, { kind: "sse", id, data });
          }
          newline = pending.indexOf("\n");
        }
      }
      const tail = (pending + decoder.decode()).trim();
      if (tail.startsWith("data: ")) {
        const data = tail.slice("data: ".length);
        if (data !== "[DONE]") {
          sendMessage(transport, { kind: "sse", id, data });
        }
      }
      sendMessage(transport, { kind: "end", id });
    } finally {
      try {
        reader.releaseLock();
      } catch {
        // Already released; the stream is done either way.
      }
    }
  }

  return stop;
}

/**
 * Client side: one request at a time over a channel (sequential
 * requests on one channel are supported; concurrent requests are
 * rejected — the phone sends one request at a time). request() signs
 * nothing itself: the caller builds the headers (including the Step 1
 * auth envelope) and passes them in.
 */
export class ChannelClient {
  private readonly transport: ChannelTransport;
  private readonly reassembler = new FrameReassembler();
  private readonly pending = new Map<
    string,
    {
      onResponse: (res: ChannelHttpResponse) => void;
      onSse: (data: string) => void;
      onEnd: () => void;
      onError: (err: Error) => void;
    }
  >();

  constructor(transport: ChannelTransport) {
    this.transport = transport;
    transport.onMessage((data) => this.handleMessage(data));
    transport.onClose(() => {
      const err = new Error("data channel closed mid-request");
      for (const [, entry] of this.pending) entry.onError(err);
      this.pending.clear();
    });
  }

  private handleMessage(data: Buffer | string): void {
    let texts: string[];
    try {
      texts = this.reassembler.push(
        typeof data === "string" ? Buffer.from(data, "utf8") : data,
      );
    } catch (err) {
      const error = new Error(
        `channel frame error: ${err instanceof Error ? err.message : String(err)}`,
      );
      for (const [, entry] of this.pending) entry.onError(error);
      this.pending.clear();
      return;
    }
    for (const text of texts) {
      let parsed: unknown;
      try {
        parsed = JSON.parse(text) as unknown;
      } catch {
        continue;
      }
      if (typeof parsed !== "object" || parsed === null) continue;
      const msg = parsed as ChannelMessage;
      const entry = this.pending.get(msg.id);
      if (entry === undefined) continue; // late frame for a finished request
      if (msg.kind === "response") {
        this.pending.delete(msg.id);
        entry.onResponse({ status: msg.status, headers: msg.headers, body: msg.body });
      } else if (msg.kind === "sse") {
        entry.onSse(msg.data);
      } else if (msg.kind === "end") {
        this.pending.delete(msg.id);
        entry.onEnd();
      } else if (msg.kind === "error") {
        this.pending.delete(msg.id);
        entry.onError(new Error(`donor error ${msg.status}: ${msg.message}`));
      }
    }
  }

  /** One non-streaming request; resolves with the full response. */
  request(req: ChannelHttpRequest): Promise<ChannelHttpResponse> {
    const id = randomUUID();
    return new Promise<ChannelHttpResponse>((resolve, reject) => {
      this.pending.set(id, {
        onResponse: resolve,
        onSse: () => undefined,
        onEnd: () => reject(new Error("unexpected end frame for a non-streaming request")),
        onError: reject,
      });
      sendMessage(this.transport, { kind: "request", id, ...req });
    });
  }

  /**
   * One streaming request; yields each SSE `data:` payload in order.
   * The generator ends when the donor sends the "end" frame.
   */
  async *requestStream(req: ChannelHttpRequest): AsyncGenerator<string> {
    const id = randomUUID();
    const queue: string[] = [];
    let done = false;
    let error: Error | null = null;
    let wake: (() => void) | null = null;
    const notify = (): void => {
      if (wake !== null) {
        const w = wake;
        wake = null;
        w();
      }
    };
    this.pending.set(id, {
      onResponse: (res) => {
        // A streaming request that comes back as a whole response is an
        // HTTP-level failure (401, 404, 503) — surface its status.
        error = new Error(
          `donor answered HTTP ${res.status}: ${res.body.slice(0, 200)}`,
        );
        done = true;
        notify();
      },
      onSse: (data) => {
        queue.push(data);
        notify();
      },
      onEnd: () => {
        done = true;
        notify();
      },
      onError: (err) => {
        error = err;
        done = true;
        notify();
      },
    });
    sendMessage(this.transport, { kind: "request", id, ...req });
    try {
      for (;;) {
        while (queue.length > 0) {
          yield queue.shift() as string;
        }
        if (error !== null) throw error;
        if (done) return;
        await new Promise<void>((resolve) => {
          wake = resolve;
        });
      }
    } finally {
      this.pending.delete(id);
    }
  }
}
