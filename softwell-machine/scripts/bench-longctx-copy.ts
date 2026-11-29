/**
 * bench-longctx-copy.ts — measure the per-decode-token KV prefix copy
 * (Program D: long-context fix) before/after the zero-copy change.
 *
 * Method (honest, stated plainly):
 * - A CountingCache wraps the real BlockPagedKVCache and sums the bytes
 *   returned by read() — every byte read() returns was freshly allocated
 *   and copied into by read() (see src/scheduler/kvcache.ts: read
 *   allocates `new Float32Array` and .set()s each row). So
 *   readBytes / decodeTokens IS the prefix bytes copied per decode token.
 * - readAppend() (the fix) returns views into block storage, so it copies
 *   0 prefix bytes; the wrapper counts the view bytes separately as
 *   "bytes read in place, not copied".
 * - Two regimes:
 *   (a) real: prefill a real fox-sentence prompt (221 / 997 tokens) with
 *       the real SmolLM-135M weights, then greedy-decode 16 tokens.
 *   (b) synthetic: fill the cache directly with deterministic
 *       pseudo-random K/V (seeded, identical before/after) at kvLen
 *       1024 / 2048 / 4096, then decode 16 tokens. The decode cost
 *       depends only on kvLen, not on how the cache was filled, so this
 *       measures decode tok/s and bytes copied at 2k/4k without paying
 *       the O(n^2) per-row prefill at those lengths (~15 min at 2k,
 *       ~1 h at 4k — a separate prefill problem, not this program).
 * - Token identity: the real runs record the decoded token ids, so a
 *   before run and an after run can be diffed exactly.
 *
 * Usage: node scripts/bench-longctx-copy.ts <out.json>
 * Run once before the fix and once after; compare the two JSON files.
 */
import { loadManifest, openWeightLoader } from "../src/model/loader.ts";
import { loadTokenizer } from "../src/model/tokenizer.ts";
import { createReferenceBackend } from "../src/engine/backend.ts";
import { forwardTokenRows } from "../src/engine/novel-decoding.ts";
import { BlockPagedKVCache } from "../src/scheduler/kvcache.ts";
import type { PagedKVCache, ShardAssignment } from "../src/contracts.ts";
import { loadavg } from "node:os";
import { writeFileSync } from "node:fs";

function median(xs: number[]): number {
  const s = [...xs].sort((a, b) => a - b);
  return s[Math.floor(s.length / 2)];
}

/** Deterministic pseudo-random generator (mulberry32). */
function mulberry32(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296 - 0.5;
  };
}

type Phase = "prefill" | "decode";

/**
 * Counting wrapper: delegates everything to the inner cache and counts
 * bytes. read() bytes are prefix bytes COPIED (fresh allocation per
 * call); readAppend() view bytes are prefix bytes read IN PLACE.
 * readAppend is only exposed when the inner cache implements it, so this
 * wrapper measures the old path and the new path with the same code.
 */
class CountingCache implements PagedKVCache {
  readonly blockSize: number;
  readBytes: Record<Phase, number> = { prefill: 0, decode: 0 };
  readCalls: Record<Phase, number> = { prefill: 0, decode: 0 };
  readAppendCalls: Record<Phase, number> = { prefill: 0, decode: 0 };
  readAppendViewBytes: Record<Phase, number> = { prefill: 0, decode: 0 };
  appendBytes: Record<Phase, number> = { prefill: 0, decode: 0 };
  phase: Phase = "prefill";
  readAppend?: PagedKVCache["readAppend"];

  private readonly inner: PagedKVCache;
  constructor(inner: PagedKVCache) {
    this.inner = inner;
    this.blockSize = inner.blockSize;
    if (typeof inner.readAppend === "function") {
      this.readAppend = async (seqId, layer, position, key, value) => {
        const segs = await inner.readAppend!(seqId, layer, position, key, value);
        this.readAppendCalls[this.phase]++;
        for (const s of segs) this.readAppendViewBytes[this.phase] += s.keys.byteLength + s.values.byteLength;
        return segs;
      };
    }
  }
  allocate(seqId: string, layer: number, numTokens: number): Promise<number[]> {
    return this.inner.allocate(seqId, layer, numTokens);
  }
  async append(seqId: string, layer: number, position: number, key: Float32Array, value: Float32Array): Promise<void> {
    this.appendBytes[this.phase] += key.byteLength + value.byteLength;
    return this.inner.append(seqId, layer, position, key, value);
  }
  async read(seqId: string, layer: number, positions: number[]): Promise<{ keys: Float32Array; values: Float32Array }> {
    const out = await this.inner.read(seqId, layer, positions);
    this.readBytes[this.phase] += out.keys.byteLength + out.values.byteLength;
    this.readCalls[this.phase]++;
    return out;
  }
  free(seqId: string): Promise<void> {
    return this.inner.free(seqId);
  }
  close(): Promise<void> {
    return this.inner.close();
  }
  usedBlocks(): number {
    return this.inner.usedBlocks();
  }
  totalBlocks(): number {
    return this.inner.totalBlocks();
  }
}

const backend = createReferenceBackend();
const manifest = loadManifest("./models/smollm-135m", "smollm-135m");
const tokenizer = loadTokenizer("./models/smollm-135m");
const loader = openWeightLoader("./models/smollm-135m", "smollm-135m");
const cfg = manifest.config;
const assignment: ShardAssignment = {
  workerId: "longctx",
  stage: 0,
  layerStart: 0,
  layerEnd: cfg.numHiddenLayers,
  hasEmbedding: true,
  hasLmHead: true,
  tensorParallelRank: 0,
  tensorParallelSize: 1,
  experts: [],
  estimatedMemoryBytes: 0,
};
const executor = backend.createStageExecutor(manifest, assignment);
await executor.load(loader);
const kvDim = cfg.numKeyValueHeads * cfg.headDim;
const numLayers = cfg.numHiddenLayers;
console.log(`longctx: model smollm-135m layers=${numLayers} kvDim=${kvDim} loadavg=${JSON.stringify(loadavg())}`);

const DECODE_TOKENS = 16;

interface RunResult {
  regime: "real" | "synthetic";
  promptTokens: number;
  kvLenAtDecodeStart: number;
  prefillMs: number | null;
  prefillReadBytes: number;
  prefillReadCalls: number;
  decodeMsPerTokenMedian: number;
  decodeTokPerSec: number;
  copiedBytesPerDecodeToken: number;
  readCallsPerDecodeToken: number;
  readAppendCallsPerDecodeToken: number;
  readAppendViewBytesPerDecodeToken: number;
  appendBytesPerDecodeToken: number;
  decodedTokens: number[];
  decodedText: string;
}

async function greedyDecode(
  cache: CountingCache,
  seqId: string,
  startTok: number,
  startPos: number,
  n: number,
): Promise<{ tokens: number[]; ms: number[] }> {
  cache.phase = "decode";
  let tok = startTok;
  const tokens: number[] = [];
  const ms: number[] = [];
  for (let i = 0; i < n; i++) {
    const t1 = performance.now();
    const out = await forwardTokenRows(executor, cache, seqId, [tok], [startPos + i], false);
    ms.push(performance.now() - t1);
    const logits = out.data.subarray(0, cfg.vocabSize);
    let best = 0;
    for (let j = 1; j < logits.length; j++) if (logits[j] > logits[best]) best = j;
    tok = best;
    tokens.push(tok);
  }
  return { tokens, ms };
}

function summarize(
  regime: "real" | "synthetic",
  promptTokens: number,
  kvLen: number,
  prefillMs: number | null,
  cache: CountingCache,
  decoded: { tokens: number[]; ms: number[] },
): RunResult {
  const medMs = median(decoded.ms);
  return {
    regime,
    promptTokens,
    kvLenAtDecodeStart: kvLen,
    prefillMs,
    prefillReadBytes: cache.readBytes.prefill,
    prefillReadCalls: cache.readCalls.prefill,
    decodeMsPerTokenMedian: medMs,
    decodeTokPerSec: 1000 / medMs,
    copiedBytesPerDecodeToken: cache.readBytes.decode / decoded.tokens.length,
    readCallsPerDecodeToken: cache.readCalls.decode / decoded.tokens.length,
    readAppendCallsPerDecodeToken: cache.readAppendCalls.decode / decoded.tokens.length,
    readAppendViewBytesPerDecodeToken: cache.readAppendViewBytes.decode / decoded.tokens.length,
    appendBytesPerDecodeToken: cache.appendBytes.decode / decoded.tokens.length,
    decodedTokens: decoded.tokens,
    decodedText: tokenizer.decode(decoded.tokens),
  };
}

const results: RunResult[] = [];

// --- (a) real prefill+decode at ~221 and ~997 tokens -----------------------
for (const repeats of [22, 100]) {
  const text = "The quick brown fox jumps over the lazy dog. ".repeat(repeats);
  const ids = tokenizer.encode(text);
  const seqId = `real-${ids.length}`;
  const cache = new CountingCache(new BlockPagedKVCache(16, 8192, cfg.numKeyValueHeads, cfg.headDim));
  cache.phase = "prefill";
  const t0 = performance.now();
  await forwardTokenRows(executor, cache, seqId, ids, ids.map((_, i) => i), true);
  const prefillMs = performance.now() - t0;
  const decoded = await greedyDecode(cache, seqId, ids[ids.length - 1] as number, ids.length, DECODE_TOKENS);
  await cache.close();
  const r = summarize("real", ids.length, ids.length, prefillMs, cache, decoded);
  results.push(r);
  console.log(
    `real prompt=${ids.length} prefill=${prefillMs.toFixed(0)}ms ` +
      `decode=${r.decodeTokPerSec.toFixed(2)} tok/s ` +
      `copied=${(r.copiedBytesPerDecodeToken / 1048576).toFixed(2)} MiB/token ` +
      `readCalls=${r.readCallsPerDecodeToken}/token readAppendCalls=${r.readAppendCallsPerDecodeToken}/token ` +
      `tokens=${JSON.stringify(decoded.tokens)}`,
  );
}

// --- (b) synthetic fill decode at 1024 / 2048 / 4096 -----------------------
for (const kvLen of [1024, 2048, 4096]) {
  const seqId = `synth-${kvLen}`;
  const totalBlocks = Math.ceil(kvLen / 16) * numLayers + 64;
  const cache = new CountingCache(new BlockPagedKVCache(16, totalBlocks, cfg.numKeyValueHeads, cfg.headDim));
  const rng = mulberry32(0xC0FFEE ^ kvLen);
  const kRow = new Float32Array(kvDim);
  const vRow = new Float32Array(kvDim);
  cache.phase = "prefill"; // fills count as setup, not decode; reset counters after
  for (let layer = 0; layer < numLayers; layer++) {
    for (let pos = 0; pos < kvLen; pos++) {
      for (let i = 0; i < kvDim; i++) {
        kRow[i] = rng();
        vRow[i] = rng();
      }
      await cache.append(seqId, layer, pos, kRow, vRow);
    }
  }
  // Reset counters so only the decode phase is measured.
  cache.readBytes = { prefill: 0, decode: 0 };
  cache.readCalls = { prefill: 0, decode: 0 };
  cache.readAppendCalls = { prefill: 0, decode: 0 };
  cache.readAppendViewBytes = { prefill: 0, decode: 0 };
  cache.appendBytes = { prefill: 0, decode: 0 };
  const decoded = await greedyDecode(cache, seqId, 1, kvLen, DECODE_TOKENS);
  await cache.close();
  const r = summarize("synthetic", kvLen, kvLen, null, cache, decoded);
  results.push(r);
  console.log(
    `synthetic kvLen=${kvLen} decode=${r.decodeTokPerSec.toFixed(2)} tok/s ` +
      `copied=${(r.copiedBytesPerDecodeToken / 1048576).toFixed(2)} MiB/token ` +
      `readCalls=${r.readCallsPerDecodeToken}/token readAppendCalls=${r.readAppendCallsPerDecodeToken}/token`,
  );
}

const outPath = process.argv[2] ?? "bench-longctx-copy.json";
writeFileSync(outPath, JSON.stringify({ loadavg: loadavg(), results }, null, 2));
console.log(`wrote ${outPath}`);
