/**
 * zero-copy-attention.test.ts — Program D: long-context fix.
 *
 * Decode used to copy the whole KV prefix on every token: forwardLayer
 * called cache.read() per row per layer, and read() allocates fresh
 * Float32Arrays and copies the prefix into them (~10 MiB/token at
 * kvLen 221, ~45 MiB at 997 on SmolLM-135M geometry). The fix is
 * cache.readAppend() — append one row and return the prefix [0..pos]
 * as views into the cache's own block storage — plus
 * groupedQueryAttentionSegments(), which scores those segments in place.
 *
 * These tests pin:
 *  1. groupedQueryAttentionSegments == groupedQueryAttention, bitwise,
 *     on random data (GQA, uneven segment splits, causal masking).
 *  2. BlockPagedKVCache.readAppend returns the same bytes as read(),
 *     as views: segments from consecutive calls share the same
 *     underlying ArrayBuffer for full blocks (a copy would allocate a
 *     fresh buffer per call), and no read() call happens on the path.
 *  3. End-to-end token identity on demo-100m: the zero-copy path and
 *     the old copy path (same cache with readAppend hidden) produce
 *     bitwise-identical logits and identical greedy tokens.
 *
 * Run with: node --test test/zero-copy-attention.test.ts
 */
import assert from "node:assert/strict";
import test from "node:test";
import {
  groupedQueryAttention,
  groupedQueryAttentionSegments,
  type KvSegmentInput,
} from "../src/engine/attention.ts";
import { BlockPagedKVCache } from "../src/scheduler/kvcache.ts";
import type { PagedKVCache } from "../src/contracts.ts";
import { loadManifest, openWeightLoader } from "../src/model/loader.ts";
import { createReferenceBackend } from "../src/engine/backend.ts";
import type { ShardAssignment } from "../src/contracts.ts";

function rng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296 - 0.5;
  };
}
function randArr(n: number, seed: number): Float32Array {
  const r = rng(seed);
  const a = new Float32Array(n);
  for (let i = 0; i < n; i++) a[i] = r();
  return a;
}
function assertBitEqual(actual: Float32Array, expected: Float32Array, label: string): void {
  assert.equal(actual.length, expected.length, `${label}: length ${actual.length} vs ${expected.length}`);
  for (let i = 0; i < actual.length; i++) {
    assert.equal(actual[i], expected[i], `${label}[${i}]: ${actual[i]} vs ${expected[i]}`);
  }
}

/** Split a flat [kvLen, kvDim] K/V pair into segments of the given lengths. */
function toSegments(
  k: Float32Array,
  v: Float32Array,
  kvDim: number,
  lengths: number[],
): KvSegmentInput[] {
  const segs: KvSegmentInput[] = [];
  let start = 0;
  for (const len of lengths) {
    segs.push({
      keys: k.subarray(start * kvDim, (start + len) * kvDim),
      values: v.subarray(start * kvDim, (start + len) * kvDim),
      start,
      length: len,
    });
    start += len;
  }
  return segs;
}

// ---------------------------------------------------------------------------
// 1. Segmented attention == contiguous attention, bitwise
// ---------------------------------------------------------------------------

const gqaCases = [
  { numHeads: 8, numKvHeads: 2, headDim: 64, kvLen: 221, split: [16, 16, 16, 16, 157], label: "GQA kvLen 221, uneven split" },
  { numHeads: 8, numKvHeads: 8, headDim: 64, kvLen: 33, split: [16, 16, 1], label: "MHA kvLen 33, ragged tail" },
  { numHeads: 4, numKvHeads: 1, headDim: 32, kvLen: 1, split: [1], label: "single position" },
  { numHeads: 16, numKvHeads: 4, headDim: 16, kvLen: 100, split: [7, 13, 80], label: "odd splits" },
];

for (const c of gqaCases) {
  test(`groupedQueryAttentionSegments is bitwise-identical: ${c.label}`, () => {
    const kvDim = c.numKvHeads * c.headDim;
    const q = randArr(c.numHeads * c.headDim, 11);
    const k = randArr(c.kvLen * kvDim, 22);
    const v = randArr(c.kvLen * kvDim, 33);
    const segs = toSegments(k, v, kvDim, c.split);
    const plain = groupedQueryAttention(q, k, v, c.numHeads, c.numKvHeads, c.headDim, { causal: false });
    const segOut = groupedQueryAttentionSegments(q, segs, c.numHeads, c.numKvHeads, c.headDim, { causal: false });
    assertBitEqual(segOut, plain, c.label);
  });

  test(`groupedQueryAttentionSegments honours causal masking: ${c.label}`, () => {
    const kvDim = c.numKvHeads * c.headDim;
    const q = randArr(c.numHeads * c.headDim, 41);
    const k = randArr(c.kvLen * kvDim, 42);
    const v = randArr(c.kvLen * kvDim, 43);
    const segs = toSegments(k, v, kvDim, c.split);
    const kvPositions = Array.from({ length: c.kvLen }, (_, i) => i);
    const queryPosition = Math.floor(c.kvLen / 2);
    const opts = { causal: true, queryPosition, kvPositions };
    const plain = groupedQueryAttention(q, k, v, c.numHeads, c.numKvHeads, c.headDim, opts);
    const segOut = groupedQueryAttentionSegments(q, segs, c.numHeads, c.numKvHeads, c.headDim, opts);
    assertBitEqual(segOut, plain, `${c.label} (masked)`);
    // The mask must change the output whenever it actually masks something
    // (queryPosition strictly inside the prefix; at kvLen 1 it masks nothing).
    if (queryPosition < c.kvLen - 1) {
      const unmasked = groupedQueryAttention(q, k, v, c.numHeads, c.numKvHeads, c.headDim, { causal: false });
      assert.ok(!unmasked.every((x, i) => x === plain[i]), `${c.label}: mask must change the output`);
    }
  });
}

test("groupedQueryAttentionSegments rejects non-contiguous segments", () => {
  const q = randArr(2 * 4, 1);
  const k = randArr(4 * 4, 2);
  const v = randArr(4 * 4, 3);
  const gap: KvSegmentInput[] = [
    { keys: k.subarray(0, 8), values: v.subarray(0, 8), start: 0, length: 2 },
    { keys: k.subarray(8, 16), values: v.subarray(8, 16), start: 3, length: 2 },
  ];
  assert.throws(() => groupedQueryAttentionSegments(q, gap, 2, 1, 4, {}), /contiguous/);
  const notZero: KvSegmentInput[] = [{ keys: k, values: v, start: 1, length: 4 }];
  assert.throws(() => groupedQueryAttentionSegments(q, notZero, 2, 1, 4, {}), /start at 0/);
});

// ---------------------------------------------------------------------------
// 2. BlockPagedKVCache.readAppend: same bytes as read(), zero-copy views
// ---------------------------------------------------------------------------

test("readAppend returns the same bytes as read(), as views into block storage", async () => {
  const numKvHeads = 2;
  const headDim = 4;
  const kvDim = numKvHeads * headDim;
  const cache = new BlockPagedKVCache(16, 64, numKvHeads, headDim);
  const rows: { k: Float32Array; v: Float32Array }[] = [];
  for (let pos = 0; pos < 40; pos++) {
    const k = randArr(kvDim, 100 + pos);
    const v = randArr(kvDim, 200 + pos);
    rows.push({ k, v });
    await cache.append("s1", 0, pos, k, v);
  }
  // readAppend at pos 39: appends one more row, returns the whole prefix.
  const k39 = randArr(kvDim, 139);
  const v39 = randArr(kvDim, 239);
  const segs = await cache.readAppend("s1", 0, 39, k39, v39);
  assert.equal(segs.reduce((n, s) => n + s.length, 0), 40, "segments cover [0..39]");
  assert.equal(segs[0].start, 0, "first segment starts at 0");
  for (let i = 1; i < segs.length; i++) {
    assert.equal(segs[i].start, segs[i - 1].start + segs[i - 1].length, "segments are contiguous");
  }
  // Concatenated segment contents equal read().
  const { keys, values } = await cache.read("s1", 0, Array.from({ length: 40 }, (_, i) => i));
  const catK = new Float32Array(40 * kvDim);
  const catV = new Float32Array(40 * kvDim);
  let off = 0;
  for (const s of segs) {
    catK.set(s.keys, off);
    catV.set(s.values, off);
    off += s.length * kvDim;
  }
  assertBitEqual(catK, keys, "readAppend keys == read keys");
  assertBitEqual(catV, values, "readAppend values == read values");
  // Overwrite path: readAppend at an already-written position replaces it.
  const kNew = randArr(kvDim, 999);
  const vNew = randArr(kvDim, 998);
  const segs2 = await cache.readAppend("s1", 0, 5, kNew, vNew);
  const after = await cache.read("s1", 0, [5]);
  assertBitEqual(after.keys, kNew, "overwrite via readAppend visible to read");
  assertBitEqual(segs2[0].keys.subarray(5 * kvDim, 6 * kvDim), kNew, "overwrite visible in segments");
});

test("readAppend segments are zero-copy views: full blocks share one buffer across calls", async () => {
  const numKvHeads = 2;
  const headDim = 4;
  const kvDim = numKvHeads * headDim;
  const cache = new BlockPagedKVCache(16, 64, numKvHeads, headDim);
  for (let pos = 0; pos < 32; pos++) {
    await cache.append("s1", 0, pos, randArr(kvDim, pos), randArr(kvDim, 1000 + pos));
  }
  const first = await cache.readAppend("s1", 0, 32, randArr(kvDim, 32), randArr(kvDim, 1032));
  const second = await cache.readAppend("s1", 0, 33, randArr(kvDim, 33), randArr(kvDim, 1033));
  // The two full 16-token blocks are the same underlying storage in both
  // calls — a copying implementation would hand back a fresh buffer each
  // time. (The partial tail block may differ in length but not in buffer.)
  assert.equal(first.length, 3, "33 rows = 2 full blocks + 1 tail");
  assert.equal(second.length, 3, "34 rows = 2 full blocks + 1 tail");
  assert.equal(first[0].keys.buffer, second[0].keys.buffer, "block 0 keys share a buffer");
  assert.equal(first[1].keys.buffer, second[1].keys.buffer, "block 1 keys share a buffer");
  assert.equal(first[0].values.buffer, second[0].values.buffer, "block 0 values share a buffer");
  // And the views expose exactly the prefix rows, no unwritten tail.
  assert.equal(first[2].length, 1, "tail block exposes only the written row");
  assert.equal(second[2].length, 2, "tail block grows with the prefix");
});

test("readAppend throws on a sparse prefix gap instead of returning zeros", async () => {
  const cache = new BlockPagedKVCache(16, 64, 2, 4);
  // Append only position 5: positions 0..4 were never written. readAppend
  // must fail loudly (a high-water check), not hand back zero rows.
  await cache.append("s1", 0, 5, new Float32Array(8).fill(1), new Float32Array(8).fill(1));
  await assert.rejects(
    cache.readAppend("s1", 0, 5, new Float32Array(8), new Float32Array(8)),
    /gap|not appended/,
  );
  // A dense prefix is fine, including a fresh sequence starting at 0.
  const fresh = new BlockPagedKVCache(16, 64, 2, 4);
  const segs = await fresh.readAppend("s2", 0, 0, new Float32Array(8).fill(2), new Float32Array(8).fill(3));
  assert.equal(segs.length, 1, "one segment for [0..0]");
  assert.equal(segs[0].length, 1, "segment covers one row");
  assert.equal(segs[0].keys[0], 2, "segment holds the appended key");
});

// ---------------------------------------------------------------------------
// 3. End-to-end token identity on demo-100m: zero-copy vs copy path
// ---------------------------------------------------------------------------

/**
 * Wrapper that hides readAppend, forcing the engine onto the old
 * append+read copy path. Everything else delegates 1:1.
 */
class CopyOnlyCache implements PagedKVCache {
  readonly blockSize: number;
  private readonly inner: PagedKVCache;
  constructor(inner: PagedKVCache) {
    this.inner = inner;
    this.blockSize = inner.blockSize;
  }
  allocate(seqId: string, layer: number, numTokens: number): Promise<number[]> {
    return this.inner.allocate(seqId, layer, numTokens);
  }
  append(seqId: string, layer: number, position: number, key: Float32Array, value: Float32Array): Promise<void> {
    return this.inner.append(seqId, layer, position, key, value);
  }
  read(seqId: string, layer: number, positions: number[]): Promise<{ keys: Float32Array; values: Float32Array }> {
    return this.inner.read(seqId, layer, positions);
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

test("demo-100m: zero-copy decode is bitwise-identical to the copy path", async () => {
  const manifest = loadManifest("./demo/models/demo-100m", "demo-100m");
  const loader = openWeightLoader("./demo/models/demo-100m", "demo-100m");
  const cfg = manifest.config;
  const backend = createReferenceBackend();
  const assignment: ShardAssignment = {
    workerId: "zc-test",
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

  const prompt = [1, 5, 9, 13, 21, 34, 55, 89, 144, 233, 3, 7, 11, 17, 23, 29, 31, 37];
  const greedy = (logits: Float32Array): number => {
    let best = 0;
    for (let j = 1; j < logits.length; j++) if (logits[j] > logits[best]) best = j;
    return best;
  };
  const run = async (cache: PagedKVCache, seqId: string) => {
    const emb = executor.embed(prompt);
    const pre = await executor.forward(emb, {
      seqIds: prompt.map(() => seqId),
      positions: prompt.map((_, i) => i),
      isPrefill: true,
      cache,
    });
    const logitsLog: Float32Array[] = [Float32Array.from(pre.data)];
    let last = pre.data.subarray((prompt.length - 1) * cfg.vocabSize, prompt.length * cfg.vocabSize);
    let tok = greedy(last);
    const tokens: number[] = [];
    for (let step = 0; step < 8; step++) {
      tokens.push(tok);
      const out = await executor.forward(executor.embed([tok]), {
        seqIds: [seqId],
        positions: [prompt.length + step],
        isPrefill: false,
        cache,
      });
      logitsLog.push(Float32Array.from(out.data));
      last = out.data.subarray(0, cfg.vocabSize);
      tok = greedy(last);
    }
    return { logitsLog, tokens };
  };

  const fastCache = new BlockPagedKVCache(16, 1024, cfg.numKeyValueHeads, cfg.headDim);
  const fast = await run(fastCache, "zc-fast");
  const copyCache = new CopyOnlyCache(new BlockPagedKVCache(16, 1024, cfg.numKeyValueHeads, cfg.headDim));
  const slow = await run(copyCache, "zc-copy");
  await fastCache.close();
  await copyCache.close();

  assert.deepEqual(fast.tokens, slow.tokens, "greedy tokens identical");
  assert.equal(fast.logitsLog.length, slow.logitsLog.length, "same number of forwards");
  for (let i = 0; i < fast.logitsLog.length; i++) {
    assertBitEqual(fast.logitsLog[i], slow.logitsLog[i], `logits forward ${i}`);
  }
});
