/**
 * Virtual-bandwidth baseline tests — run with:
 *   node --test test/virtual-bandwidth-baseline.test.ts
 *
 * Proves the byte-counting harness counts what it claims:
 * - On a known tiny generation, the trace's working-set bytes equal
 *   working-set-bytes-per-token x tokens (reconciliation with the
 *   engine's own accounting, not just the classifier).
 * - The cold-cache baseline is f = routed / working-set per phase.
 * - The LRU behaves: a repeated expert is a hit, an evicted expert
 *   re-fetches, an overweight hot set is reported, not silently cached.
 * - The DeepSeek demo classification agrees with the spec count and
 *   the runtime accounting (three independent counts).
 *
 * Requires models/deepseek41-demo/ and demo/models/demo-100m/ on disk.
 */
import * as fs from "node:fs";
import * as path from "node:path";
import { fileURLToPath } from "node:url";
import test from "node:test";
import assert from "node:assert/strict";
import {
  classifyDeepseekDemo,
  classifyDense,
  summarizeTrace,
  VramCacheSimulator,
  type TensorInventory,
  type WeightReadEvent,
} from "../src/bench/virtual-bandwidth.ts";
import { countDemoParams, DEEPSEEK41_DEMO_CONFIG } from "../src/engine/deepseek41-demo.ts";
import { loadDeepseek41DemoModel } from "../src/engine/deepseek41-harness.ts";

const ROOT = fileURLToPath(new URL("..", import.meta.url));
const DS_DEMO_DIR = path.join(ROOT, "models", "deepseek41-demo");
const M100_DIR = path.join(ROOT, "demo", "models", "demo-100m");
const PROMPT = "Hello";
const MAX_TOKENS = 8;

function readInventory(dir: string): TensorInventory {
  const file = path.join(dir, "model.safetensors");
  const fd = fs.openSync(file, "r");
  const lenBuf = Buffer.alloc(8);
  fs.readSync(fd, lenBuf, 0, 8, 0);
  const n = Number(lenBuf.readBigUInt64LE(0));
  const hdrBuf = Buffer.alloc(n);
  fs.readSync(fd, hdrBuf, 0, n, 8);
  fs.closeSync(fd);
  const header = JSON.parse(hdrBuf.toString("utf8")) as Record<
    string,
    { dtype: string; shape: number[]; data_offsets: [number, number] }
  >;
  const inv: TensorInventory = new Map();
  for (const [name, meta] of Object.entries(header)) {
    if (name === "__metadata__") continue;
    const params = meta.shape.reduce((a, b) => a * b, 1);
    inv.set(name, { name, dtype: meta.dtype, shape: meta.shape, params, bytes: meta.data_offsets[1] - meta.data_offsets[0] });
  }
  return inv;
}

function dsShape() {
  const cfg = DEEPSEEK41_DEMO_CONFIG;
  return {
    hiddenSize: cfg.hiddenSize,
    numEncoderLayers: cfg.numEncoderLayers,
    numDecoderLayers: cfg.numDecoderLayers,
    numRoutedExperts: cfg.numRoutedExperts,
    numExpertsPerTok: cfg.numExpertsPerTok,
    kvSourceLayerIds: cfg.kvSourceLayerIds,
    indexSourceLayerIds: cfg.indexSourceLayerIds,
    engramLayerIds: cfg.engramLayerIds,
    compressRatios: cfg.compressRatios,
    engramMaxNgramSize: cfg.engramMaxNgramSize,
    engramNHeads: cfg.engramNHeads,
    engramHeadDim: cfg.engramHeadDim,
    headDim: cfg.headDim,
    indexTopk: cfg.indexTopk,
    slidingWindow: cfg.slidingWindow,
    bytesPerParam: 4,
  };
}

test("simulator: cold cache fetches every routed byte, serves every hot byte", () => {
  const pinned = new Map([
    ["hot-a", 100],
    ["hot-b", 200],
  ]);
  const sim = new VramCacheSimulator(300, pinned); // capacity = hot set only
  const events: WeightReadEvent[] = [
    { token: 0, phase: "decode", key: "hot-a", bytes: 100, kind: "hot" },
    { token: 0, phase: "decode", key: "hot-b", bytes: 200, kind: "hot" },
    { token: 0, phase: "decode", key: "layer0:expert3", bytes: 50, kind: "routed" },
    { token: 1, phase: "decode", key: "hot-a", bytes: 100, kind: "hot" },
    { token: 1, phase: "decode", key: "hot-b", bytes: 200, kind: "hot" },
    { token: 1, phase: "decode", key: "layer0:expert5", bytes: 50, kind: "routed" },
  ];
  const s = summarizeTrace("synthetic", events, sim);
  assert.equal(s.decode.workingSetBytes, 700);
  assert.equal(s.decode.linkBytes, 100); // both routed reads fetched
  assert.equal(s.decode.cacheBytes, 600); // all hot reads served
  assert.equal(s.decode.f, 100 / 700);
  assert.equal(s.f, 100 / 700);
  assert.equal(s.routedHitRate, 0);
});

test("simulator: LRU reuses a repeated expert and re-fetches after eviction", () => {
  const pinned = new Map<string, number>();
  const expertBytes = 10;
  const sim = new VramCacheSimulator(expertBytes, pinned); // room for exactly 1 expert
  const ev = (token: number, key: string): WeightReadEvent => ({ token, phase: "decode", key, bytes: expertBytes, kind: "routed" });
  const events = [
    ev(0, "e0"), // miss, cached
    ev(1, "e0"), // hit
    ev(2, "e1"), // miss, evicts e0
    ev(3, "e0"), // miss again (evicted), evicts e1
    ev(4, "e0"), // hit
  ];
  const s = summarizeTrace("synthetic", events, sim);
  assert.equal(s.decode.linkBytes, 30); // e0, e1, e0 fetched
  assert.equal(s.decode.cacheBytes, 20); // two hits
  assert.equal(s.routedHitRate, 2 / 5);
  assert.equal(s.evictions, 2);
});

test("simulator: an expert bigger than the routed cache never caches", () => {
  const sim = new VramCacheSimulator(5, new Map());
  const events: WeightReadEvent[] = [
    { token: 0, phase: "decode", key: "big", bytes: 10, kind: "routed" },
    { token: 1, phase: "decode", key: "big", bytes: 10, kind: "routed" },
  ];
  const s = summarizeTrace("synthetic", events, sim);
  assert.equal(s.decode.linkBytes, 20);
  assert.equal(s.decode.cacheBytes, 0);
  assert.deepEqual(s.neverCachedKeys, ["big"]);
});

test("simulator: an overweight hot set is reported and its reads fetch", () => {
  const pinned = new Map([["hot", 100]]);
  const sim = new VramCacheSimulator(50, pinned); // hot set does not fit
  assert.equal(sim.hotSetFits, false);
  const events: WeightReadEvent[] = [{ token: 0, phase: "decode", key: "hot", bytes: 100, kind: "hot" }];
  const s = summarizeTrace("synthetic", events, sim);
  assert.equal(s.decode.linkBytes, 100);
  assert.equal(s.decode.cacheBytes, 0);
  assert.equal(s.f, 1);
});

test("simulator: lookups are excluded from f and reported separately", () => {
  const sim = new VramCacheSimulator(0, new Map());
  const events: WeightReadEvent[] = [
    { token: 0, phase: "prefill", key: "hot", bytes: 100, kind: "hot" },
    { token: 0, phase: "prefill", key: "table", bytes: 8, kind: "lookup" },
  ];
  const s = summarizeTrace("synthetic", events, sim);
  assert.equal(s.prefill.workingSetBytes, 100); // lookup excluded from W_tok
  assert.equal(s.prefill.lookupBytes, 8);
  assert.equal(s.prefill.lookupLinkBytes, 8);
});

test("deepseek41-demo: header classification agrees with spec count and runtime accounting", async () => {
  const inv = readInventory(DS_DEMO_DIR);
  const split = classifyDeepseekDemo(inv, dsShape(), 6);
  const spec = countDemoParams(DEEPSEEK41_DEMO_CONFIG);
  assert.equal(split.totalParams, 3593290);
  assert.equal(split.totalParams, spec.totalParams);
  // Prefill: the spec count charges the once-per-chunk weights
  // (compressor 32,832 + indexer key 1,040 = 33,872 params) in full
  // per token; the engine charges them once per prefill. The
  // amortised figure is the actual per-token average for a 6-token
  // prefill: (628,436 * 6 - 33,872 * 5) / 6 = 600,209.33 params.
  // Decode has no once-per-chunk weights, so spec == runtime there.
  assert.equal(split.decodeBytesPerToken, spec.decodeParamsPerToken * 4);
  assert.equal(split.decodeBytesPerToken, 813956 * 4);
  assert.ok(Math.abs(split.prefillBytesPerToken * 6 - 3601256 * 4) < 0.001);
  assert.ok(Math.abs(split.prefillBytesPerToken / 4 - 600209.3333333334) < 1e-6);
  assert.ok(Math.abs(spec.prefillParamsPerToken * 6 - split.prefillBytesPerToken / 4 * 6 - 33872 * 5) < 0.001);
  // Hot/routed split: decode runs 2 layers x top-2 x one expert.
  const oneExpert = (262144 / 8 + 131072 / 8) * 4; // gate_up + down per expert, FP32
  assert.equal(split.decodeRoutedBytesPerToken, 2 * 2 * oneExpert);
  assert.equal(split.prefillRoutedBytesPerToken, 2 * 2 * oneExpert);
  assert.equal(split.decodeHotBytesPerToken + split.decodeRoutedBytesPerToken, split.decodeBytesPerToken);

  const { model, tokenizer } = await loadDeepseek41DemoModel(DS_DEMO_DIR);
  const promptIds = tokenizer.encode(PROMPT);
  assert.equal(promptIds.length, 6);
  const tokens = model.generate(promptIds, MAX_TOKENS, 1022);
  assert.equal(tokens.length, MAX_TOKENS);
  const acc = model.accounting();
  assert.ok(Math.abs(acc.prefillParamsPerToken - split.prefillBytesPerToken / 4) < 1e-6);
  assert.equal(acc.decodeParamsPerToken, split.decodeBytesPerToken / 4);
  // Expected bytes on a known tiny generation: working set x tokens.
  assert.ok(Math.abs(acc.prefillParamsPerToken * 4 * promptIds.length - split.prefillBytesPerToken * 6) < 0.001);
  assert.equal(acc.decodeParamsPerToken * 4 * MAX_TOKENS, split.decodeBytesPerToken * 8);
});

test("deepseek41-demo: cold-cache baseline f equals routed / working-set per phase", () => {
  const inv = readInventory(DS_DEMO_DIR);
  const split = classifyDeepseekDemo(inv, dsShape(), 6);
  assert.equal(split.prefillColdF, split.prefillRoutedBytesPerToken / split.prefillBytesPerToken);
  assert.equal(split.decodeColdF, split.decodeRoutedBytesPerToken / split.decodeBytesPerToken);
  assert.ok(split.prefillColdF > 0 && split.prefillColdF < 1);
  assert.ok(split.decodeColdF > 0 && split.decodeColdF < 1);
  // Prefill runs the same routed bytes but less hot weight than decode
  // (no lm_head), so its cold f is higher.
  assert.ok(split.prefillColdF > split.decodeColdF);
});

test("demo-100m: header count is the whole model per token, all hot", () => {
  const inv = readInventory(M100_DIR);
  const split = classifyDense(inv, { hiddenSize: 1024, numLayers: 12, numKvHeads: 8, headDim: 64, bytesPerParam: 4 });
  assert.equal(split.totalParams, 104365056);
  assert.equal(split.totalBytes, 417460224);
  assert.equal(split.routedBytesPerToken, 0);
  // Per token: whole model minus the unread embedding rows (vocab-1 rows).
  assert.equal(split.bytesPerToken, split.totalBytes - (259 - 1) * 1024 * 4);
  // Cold f = 1, resident f = 0 (placement, not mechanism).
  const oneToken: WeightReadEvent[] = split.hot.map((h) => ({ token: 0, phase: "decode", key: h.key, bytes: h.bytes, kind: "hot" }));
  const cold = summarizeTrace("demo-100m", oneToken, new VramCacheSimulator(0, new Map()));
  assert.equal(cold.f, 1);
  const resident = summarizeTrace("demo-100m", oneToken, new VramCacheSimulator(split.pinned.size > 0 ? [...split.pinned.values()].reduce((a, b) => a + b, 0) : 0, split.pinned));
  assert.equal(resident.f, 0);
});
