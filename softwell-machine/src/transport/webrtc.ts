/**
 * softwell-machine — werift WebRTC peer connections for the donor mesh
 * (docs/HOSTLESS-ENDPOINT.md §3; build step 3).
 *
 * The donor and the phone are both RTCPeerConnections; the data channel
 * is the only media — no audio, no video. This module is the thin
 * wrapper over werift (0.28.0, MIT, the repo's first runtime
 * dependency) that the transport adapter uses: peer-connection
 * construction, non-trickle offer/answer exchange (complete SDP after
 * ICE gathering), channel-open waits, and the ChannelTransport
 * abstraction the adapter is written against.
 *
 * ICE config — why loopback TCP is the default here: this sandbox
 * blocks UDP entirely (send returns EPERM, even on 127.0.0.1) and its
 * egress policy intercepts TCP to non-loopback addresses, so the
 * default host candidates (the sandbox's external interface) can never
 * complete ICE — two peers stay in "checking" forever. Loopback TCP
 * works, and werift gathers TCP host candidates on 127.0.0.1 when
 * asked (`iceUseTcp: true` + `iceAdditionalHostAddresses:
 * ["127.0.0.1"]`); with those, two peers on this host connect and
 * the channel opens (measured in the loopback proof). On a real host
 * the same config still works — loopback candidates are extra — but
 * production should use the normal host candidates plus the public
 * STUN server from §3.2; the config is an option on every entry
 * point here, not a hardcoded default of the module.
 *
 * Signaling is NOT in this module: the loopback test exchanges
 * complete SDPs over a small loopback HTTP endpoint in the donor
 * script (scripts/webrtc-donor.ts); the rendezvous is the signaling
 * path for later steps, not this one.
 */

import {
  RTCPeerConnection,
  type RTCDataChannel,
  type RTCSessionDescription,
} from "werift";

/** The label of the one ordered reliable data channel. */
export const SOFTWELL_CHANNEL_LABEL = "softwell";

/** ICE configuration for one peer connection. */
export interface IceConfig {
  /** STUN/TURN server URLs (werift RTCIceServer shape). Empty = host candidates only. */
  iceServers: { urls: string | string[]; username?: string; credential?: string }[];
  /** Gather TCP host candidates (ICE-TCP). Required on this host: UDP is blocked. */
  iceUseTcp?: boolean;
  /** Extra host addresses to gather candidates for — notably loopback. */
  iceAdditionalHostAddresses?: string[];
}

/** The loopback ICE config: host candidates on 127.0.0.1 over TCP. See the module doc. */
export function loopbackIceConfig(): IceConfig {
  return {
    iceServers: [],
    iceUseTcp: true,
    iceAdditionalHostAddresses: ["127.0.0.1"],
  };
}

/** Minimal SDP object exchanged during signaling (non-trickle: complete SDP). */
export interface SessionDescriptionJson {
  type: "offer" | "answer";
  sdp: string;
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

/** Wait until ICE gathering is complete (or the timeout elapses). */
export async function waitForGatheringComplete(
  pc: RTCPeerConnection,
  timeoutMs = 15_000,
): Promise<void> {
  const started = Date.now();
  for (;;) {
    if (pc.iceGatheringState === "complete") return;
    if (Date.now() - started > timeoutMs) {
      throw new Error(
        `ICE gathering stuck in ${pc.iceGatheringState} after ${timeoutMs} ms`,
      );
    }
    await sleep(50);
  }
}

/**
 * Create an offer and wait for gathering, so the returned SDP is
 * complete (all candidates inline) and no trickle is needed.
 */
export async function createCompleteOffer(
  pc: RTCPeerConnection,
): Promise<SessionDescriptionJson> {
  const offer = (await pc.createOffer()) as RTCSessionDescription;
  await pc.setLocalDescription(offer);
  await waitForGatheringComplete(pc);
  const local = pc.localDescription as RTCSessionDescription | null;
  if (local === null || typeof local.sdp !== "string") {
    throw new Error("offer created but no local description is set");
  }
  return { type: "offer", sdp: local.sdp };
}

/**
 * Accept a remote offer and return a complete answer SDP (gathering
 * waited, same as the offer side).
 */
export async function acceptOffer(
  pc: RTCPeerConnection,
  offer: SessionDescriptionJson,
): Promise<SessionDescriptionJson> {
  await pc.setRemoteDescription({
    type: offer.type,
    sdp: offer.sdp,
  } as RTCSessionDescription);
  const answer = (await pc.createAnswer()) as RTCSessionDescription;
  await pc.setLocalDescription(answer);
  await waitForGatheringComplete(pc);
  const local = pc.localDescription as RTCSessionDescription | null;
  if (local === null || typeof local.sdp !== "string") {
    throw new Error("answer created but no local description is set");
  }
  return { type: "answer", sdp: local.sdp };
}

/** Apply a remote answer to the offering peer. */
export async function applyAnswer(
  pc: RTCPeerConnection,
  answer: SessionDescriptionJson,
): Promise<void> {
  await pc.setRemoteDescription({
    type: answer.type,
    sdp: answer.sdp,
  } as RTCSessionDescription);
}

/** Wait until a data channel is open (or the timeout elapses). */
export async function waitForChannelOpen(
  channel: RTCDataChannel,
  timeoutMs = 30_000,
): Promise<void> {
  if (channel.readyState === "open") return;
  await new Promise<void>((resolve, reject) => {
    const timer = setTimeout(() => {
      reject(
        new Error(
          `data channel "${channel.label}" did not open within ${timeoutMs} ms (state: ${channel.readyState})`,
        ),
      );
    }, timeoutMs);
    channel.onopen = () => {
      clearTimeout(timer);
      resolve();
    };
    channel.onclose = () => {
      clearTimeout(timer);
      reject(
        new Error(`data channel "${channel.label}" closed before opening`),
      );
    };
  });
}

/**
 * The transport the HTTP-over-channel adapter is written against: send
 * bytes, receive bytes, close. Implemented by werift data channels and
 * by the in-memory pair used in unit tests (same framing, no WebRTC).
 */
export interface ChannelTransport {
  send(data: Buffer): void;
  onMessage(cb: (data: Buffer | string) => void): void;
  onClose(cb: () => void): void;
  close(): void;
  readonly readyState: string;
  readonly label: string;
}

/** A ChannelTransport over a werift RTCDataChannel. */
export class WeriftChannelTransport implements ChannelTransport {
  private readonly channel: RTCDataChannel;

  constructor(channel: RTCDataChannel) {
    this.channel = channel;
  }

  get readyState(): string {
    return this.channel.readyState;
  }

  get label(): string {
    return this.channel.label;
  }

  send(data: Buffer): void {
    this.channel.send(data);
  }

  onMessage(cb: (data: Buffer | string) => void): void {
    this.channel.onmessage = (ev: { data: string | Buffer }) => cb(ev.data);
  }

  onClose(cb: () => void): void {
    const prev = this.channel.onclose;
    this.channel.onclose = () => {
      if (typeof prev === "function") prev();
      cb();
    };
  }

  close(): void {
    this.channel.close();
  }
}

/**
 * Create one peer connection with the given ICE config. The caller
 * owns closing it (pc.close()).
 */
export function createPeerConnection(config: IceConfig): RTCPeerConnection {
  return new RTCPeerConnection({
    iceServers: config.iceServers,
    iceUseTcp: config.iceUseTcp ?? false,
    iceAdditionalHostAddresses: config.iceAdditionalHostAddresses,
  });
}

/**
 * Two peer connections in one process, connected over complete SDPs,
 * returning both ends of the data channel. Test helper — the same
 * exchange the two-process loopback proof performs across processes.
 * The caller owns closing both peer connections.
 */
export async function connectLocalPeerPair(
  config: IceConfig = loopbackIceConfig(),
): Promise<{
  pcA: RTCPeerConnection;
  pcB: RTCPeerConnection;
  channelA: RTCDataChannel;
  channelB: RTCDataChannel;
}> {
  const pcA = createPeerConnection(config);
  const pcB = createPeerConnection(config);
  const channelA = pcA.createDataChannel(SOFTWELL_CHANNEL_LABEL, {
    ordered: true,
  });
  const channelBPromise = new Promise<RTCDataChannel>((resolve) => {
    pcB.ondatachannel = (e: { channel: RTCDataChannel }) => resolve(e.channel);
  });
  const offer = await createCompleteOffer(pcA);
  const answer = await acceptOffer(pcB, offer);
  await applyAnswer(pcA, answer);
  const channelB = await channelBPromise;
  await Promise.all([
    waitForChannelOpen(channelA),
    waitForChannelOpen(channelB),
  ]);
  return { pcA, pcB, channelA, channelB };
}
