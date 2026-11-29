/**
 * softwell-machine — data-channel framing + the channel message protocol
 * (docs/HOSTLESS-ENDPOINT.md §1 Rule 1, §3; build step 3).
 *
 * The data channel carries the exact HTTP-shaped message (method, path,
 * headers, body) as a byte stream, and the donor's ApiServer handles it —
 * the transport changes, the API does not. This module is the byte layer
 * under that rule:
 *
 * Framing: every logical message is one UTF-8 JSON string, sent as a
 * 4-byte big-endian length prefix followed by the payload, split into
 * chunks of at most FRAME_CHUNK_BYTES. The chunk cap is load-bearing:
 * werift's SCTP transport rejects a single send larger than
 * DEFAULT_MAX_MESSAGE_SIZE (65,536 bytes) with "max-message-size
 * exceeded" — a 200 KB prompt sent whole throws. The reassembler
 * accepts chunks in any split (a chunk may hold half a length prefix,
 * several messages, or a message plus the start of the next) and emits
 * complete JSON strings.
 *
 * Protocol (one JSON object per logical message):
 *   client -> donor
 *     { kind: "request", id, method, path, headers, body }
 *       The HTTP-shaped request. headers carries the Step 1 auth
 *       envelope ("x-softwell-auth") unchanged; the loopback server's
 *       auth gate verifies it exactly as over HTTP. The adapter never
 *       verifies the envelope itself: the verifier is stateful, and a
 *       second verification would reject the request as a replay.
 *   donor -> client
 *     { kind: "response", id, status, headers, body }
 *       A complete non-streaming response.
 *     { kind: "sse", id, data }
 *       One SSE `data:` line payload from a streaming response (the
 *       "data: " prefix stripped; "[DONE]" is not forwarded as an sse
 *       frame — the "end" frame closes the stream instead).
 *     { kind: "end", id }
 *       The streaming response finished (the donor already forwarded
 *       the finish chunk as an sse frame).
 *     { kind: "error", id, status, message }
 *       The donor could not serve the request at the transport level
 *       (unreachable loopback server, malformed frame). HTTP-level
 *       failures (401, 404, 503) are "response" frames, not errors —
 *       the client sees the same status it would over HTTP.
 *
 * No new API: these frames are the HTTP request/response shapes, moved
 * onto the channel. Node built-ins only.
 */

export const FRAME_CHUNK_BYTES = 64 * 1024;

export const FRAME_HEADER_BYTES = 4;

/** Maximum logical message size the reassembler accepts (10 MiB, the API's MAX_BODY_BYTES). */
export const FRAME_MAX_MESSAGE_BYTES = 10 * 1024 * 1024;

/** One client -> donor request frame (the HTTP-shaped request). */
export interface ChannelRequest {
  kind: "request";
  /** Client-chosen id; responses carry it back. */
  id: string;
  method: string;
  path: string;
  /** Header names as sent (lowercase); includes x-softwell-auth when auth is on. */
  headers: Record<string, string>;
  body: string;
}

/** One donor -> client complete (non-streaming) response frame. */
export interface ChannelResponse {
  kind: "response";
  id: string;
  status: number;
  headers: Record<string, string>;
  body: string;
}

/** One donor -> client SSE data line of a streaming response. */
export interface ChannelSse {
  kind: "sse";
  id: string;
  /** The payload after the "data: " prefix. */
  data: string;
}

/** A streaming response finished. */
export interface ChannelEnd {
  kind: "end";
  id: string;
}

/** The donor could not serve the request at the transport level. */
export interface ChannelError {
  kind: "error";
  id: string;
  /** Best-effort HTTP-style status (502 when the loopback server is unreachable). */
  status: number;
  message: string;
}

export type ChannelMessage =
  | ChannelRequest
  | ChannelResponse
  | ChannelSse
  | ChannelEnd
  | ChannelError;

/**
 * Encode one logical message (a JSON string) into length-prefixed
 * chunks of at most FRAME_CHUNK_BYTES. Throws when the message exceeds
 * FRAME_MAX_MESSAGE_BYTES.
 */
export function encodeFramedMessage(json: string): Buffer[] {
  const payload = Buffer.from(json, "utf8");
  if (payload.length > FRAME_MAX_MESSAGE_BYTES) {
    throw new Error(
      `channel message of ${payload.length} bytes exceeds the ${FRAME_MAX_MESSAGE_BYTES} byte cap`,
    );
  }
  const framed = Buffer.alloc(FRAME_HEADER_BYTES + payload.length);
  framed.writeUInt32BE(payload.length, 0);
  payload.copy(framed, FRAME_HEADER_BYTES);
  const chunks: Buffer[] = [];
  for (let offset = 0; offset < framed.length; offset += FRAME_CHUNK_BYTES) {
    chunks.push(framed.subarray(offset, offset + FRAME_CHUNK_BYTES));
  }
  return chunks;
}

/**
 * Reassembles length-prefixed messages from arbitrary chunk splits.
 * push() returns every complete JSON string finished by that chunk, in
 * order. A chunk may hold a partial message, several messages, or a
 * message plus the start of the next. Throws on a length prefix above
 * FRAME_MAX_MESSAGE_BYTES (a corrupt or hostile stream fails loudly
 * instead of allocating unbounded memory).
 */
export class FrameReassembler {
  private buffer = Buffer.alloc(0);

  push(chunk: Buffer | string): string[] {
    const bytes = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk, "utf8");
    this.buffer = Buffer.concat([this.buffer, bytes]);
    const out: string[] = [];
    for (;;) {
      if (this.buffer.length < FRAME_HEADER_BYTES) return out;
      const length = this.buffer.readUInt32BE(0);
      if (length > FRAME_MAX_MESSAGE_BYTES) {
        throw new Error(
          `channel frame length ${length} exceeds the ${FRAME_MAX_MESSAGE_BYTES} byte cap`,
        );
      }
      if (this.buffer.length < FRAME_HEADER_BYTES + length) return out;
      out.push(
        this.buffer
          .subarray(FRAME_HEADER_BYTES, FRAME_HEADER_BYTES + length)
          .toString("utf8"),
      );
      this.buffer = this.buffer.subarray(FRAME_HEADER_BYTES + length);
    }
  }
}
