/**
 * scripts/bench-expert-cache.ts — reuse protocol (Step 1) + expert-cache
 * before/after (Step 3) on the DeepSeek-V4.1 demo model.
 *
 * Usage: node scripts/bench-expert-cache.ts [prompt] [decodeTokens]
 *
 * Step 1 (reuse protocol, VIRTUAL-BANDWIDTH §0.3 / DEEPSEEK-V41 §0.7b):
 * runs a real-text prompt through the demo tokenizer, records the
 * router's per-layer expert sets, and reports h(C) — the fraction of
 * each token's routed experts already resident — for C in
 * {0,1,2,3,4,6,8} (the demo has 8 experts/layer), plus top-C coverage
 * κ(C), persistence π, and reuse distances. The cache is simulated
 * with the real ExpertCache (dummy values), not a second LRU.
 *
 * Step 3 (before/after): the same generation re-run with the
 * ExpertCache in the loop (cache on, warmed by prefill; and a
 * cold-decode variant) vs cache off. Reports bytes fetched per
 * decode token, tok/s, and f, with token identity checked across
 * every run. Bytes/token is the mechanism's win on this host: the
 * host is compute-bound, so tok/s is expected to be noise (V2) and
 * is reported as such, not dressed up.
 *
 * Honest labels (read before quoting any number):
 * - The demo model has RANDOM weights, so h(C) here is a mechanism
 *   measurement (does reuse exist and is it measurable?), NOT a
 *   prediction for the real 384-expert model. The real h(C) needs
 *   the same protocol on real weights / real traffic.
 * - "Fetched bytes" are simulated link bytes: on this host the
 *   weights sit in RAM after one load, so no bytes cross a real link
 *   during generation. The cache counts what WOULD cross the slow
 *   boundary in a distributed deployment (same footing as
 *   src/bench/virtual-bandwidth.ts). Cross-checked against that
 *   file's VramCacheSimulator (per-layer, routed-only) below.
 * - f here is the DEMO's f (decode working set from the engine's
 *   own accounting, cross-checked against classifyDeepseekDemo),
 *   not the real model's 0.5046 baseline.
 */
import * as fs from "node:fs";
import * as path from "node:path";
import { fileURLToPath } from "node:url";
import { Deepseek41Model } from "../src/engine/deepseek41.ts";
import { DEEPSEEK41_DEMO_CONFIG } from "../src/engine/deepseek41-demo.ts";
import { loadDeepseek41DemoModel } from "../src/engine/deepseek41-harness.ts";
import { ExpertCache } from "../src/engine/expert-cache.ts";
import {
  demoExpertBytes,
  generateTraced,
  type RoutingEvent,
} from "../src/bench/deepseek41-trace.ts";
import {
  VramCacheSimulator,
  classifyDeepseekDemo,
  type DeepseekDemoShape,
  type TensorInventory,
  type WeightReadEvent,
} from "../src/bench/virtual-bandwidth.ts";
import {
  dtypeByteSize,
  numElements,
  parseSafetensorsHeader,
} from "../src/model/manifest.ts";

const ROOT = fileURLToPath(new URL("..", import.meta.url));

const CS = [0, 1, 2, 3, 4, 6, 8];

function loadAvg(): string {
  try {
    return fs.readFileSync("/proc/loadavg", "utf-8").trim().split(" ").slice(0, 3).join(" ");
  } catch {
    return "n/a";
  }
}

/** Per-layer LRU hit rate over a sequence of expert sets, via the real cache. */
function hitRateForSets(
  sets: number[][],
  capacity: number,
  expertBytes: number,
  warmSets: number[][] = [],
): { hits: number; accesses: number; h: number; fetchBytes: number; evictions: number } {
  const cache = new ExpertCache({ capacityPerLayer: capacity, expertBytes: () => expertBytes });
  for (const s of warmSets) cache.accessMany(0, s, (e) => e);
  let hits = 0;
  let accesses = 0;
  for (const s of sets) {
    const r = cache.accessMany(0, s, (e) => e);
    hits += r.hits.length;
    accesses += s.length;
  }
  const st = cache.stats();
  return { hits, accesses, h: accesses > 0 ? hits / accesses : Number.NaN, fetchBytes: st.fetchBytes, evictions: st.evictions };
}

function reuseDistances(sets: number[][]): number[] {
  const lastSeen = new Map<number, number>();
  const dists: number[] = [];
  for (let t = 0; t < sets.length; t++) {
    for (const e of sets[t] as number[]) {
      if (!lastSeen.has(e)) continue;
      const prev = lastSeen.get(e) as number;
      const between = new Set<number>();
      for (let u = prev + 1; u < t; u++) {
        for (const x of sets[u] as number[]) between.add(x);
      }
      dists.push(between.size);
    }
    for (const e of sets[t] as number[]) lastSeen.set(e, t);
  }
  return dists;
}

function median(xs: number[]): number {
  if (xs.length === 0) return Number.NaN;
  const s = [...xs].sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 === 1 ? (s[m] as number) : ((s[m - 1] as number) + (s[m] as number)) / 2;
}

function p90(xs: number[]): number {
  if (xs.length === 0) return Number.NaN;
  const s = [...xs].sort((a, b) => a - b);
  return s[Math.min(s.length - 1, Math.floor(0.9 * s.length))] as number;
}

function buildInventory(modelDir: string): TensorInventory {
  const buf = fs.readFileSync(path.join(modelDir, "model.safetensors"));
  const header = parseSafetensorsHeader(buf);
  const inv: TensorInventory = new Map();
  for (const [name, meta] of Object.entries(header.tensors)) {
    const params = numElements(meta.shape);
    const bytes = params * dtypeByteSize(meta.dtype);
    inv.set(name, { name, dtype: meta.dtype, shape: meta.shape, params, bytes });
  }
  return inv;
}

async function main(): Promise<void> {
  const prompt = process.argv[2] ?? "The capital of France is Paris. The city is known for its art, its food, and its history.";
  const maxTokens = Number(process.argv[3] ?? 128);
  const modelDir = path.join(ROOT, "models", "deepseek41-demo");
  const tLoad0 = performance.now();
  const { model: first, tokenizer } = await loadDeepseek41DemoModel(modelDir);
  const loadMs = performance.now() - tLoad0;
  const weights = first.weights;
  const cfg = DEEPSEEK41_DEMO_CONFIG;
  const expertBytes = demoExpertBytes(weights);
  const promptIds = tokenizer.encode(prompt);
  console.log(`prompt "${prompt}" -> ${promptIds.length} ids [${promptIds.join(", ")}]`);
  console.log(`load ${loadMs.toFixed(1)} ms; loadavg ${loadAvg()}; expert bytes ${expertBytes}`);

  // --- Classifier cross-check (read-only use of the baseline harness) ---
  const inventory = buildInventory(modelDir);
  const shape: DeepseekDemoShape = {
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
  const split = classifyDeepseekDemo(inventory, shape, promptIds.length);
  console.log(
    `classifier: prefill ${split.prefillBytesPerToken.toFixed(0)} B/tok (hot ${split.prefillHotBytesPerToken.toFixed(0)}, routed ${split.prefillRoutedBytesPerToken}), ` +
      `decode ${split.decodeBytesPerToken.toFixed(0)} B/tok (hot ${split.decodeHotBytesPerToken}, routed ${split.decodeRoutedBytesPerToken}), ` +
      `decode cold f ${split.decodeColdF.toFixed(4)}, expert ${[...split.expertBytesByLayer.values()][0]} B`,
  );

  // --- Baseline: plain engine generate (no trace, no cache) ---
  const plainModel = new Deepseek41Model(cfg, weights);
  const tPlain0 = performance.now();
  const plainTokens = plainModel.generate(promptIds, maxTokens, 1022);
  const plainMs = performance.now() - tPlain0;
  const plainAcc = plainModel.accounting();
  console.log(
    `plain: ${plainTokens.length} tokens in ${plainMs.toFixed(1)} ms = ${(plainTokens.length / (plainMs / 1000)).toFixed(2)} tok/s; ` +
      `accounting prefill ${plainAcc.prefillParamsPerToken.toFixed(0)} params/tok, decode ${plainAcc.decodeParamsPerToken.toFixed(0)} params/tok`,
  );
  console.log(
    `accounting-vs-classifier: decode ${(plainAcc.decodeParamsPerToken * 4).toFixed(0)} B/tok vs classifier ${split.decodeBytesPerToken.toFixed(0)} B/tok; ` +
      `prefill ${(plainAcc.prefillParamsPerToken * 4).toFixed(0)} vs ${split.prefillBytesPerToken.toFixed(0)}`,
  );

  // --- Traced run, cache off (Step 1 raw material + mirror validation) ---
  const tracedModel = new Deepseek41Model(cfg, weights);
  const tTrace0 = performance.now();
  const traced = generateTraced(tracedModel, promptIds, maxTokens, 1022, {});
  const traceMs = performance.now() - tTrace0;
  const tracedAcc = tracedModel.accounting();
  const tokensIdentical = JSON.stringify(traced.tokens) === JSON.stringify(plainTokens);
  const accIdentical =
    tracedAcc.prefillParamsPerToken === plainAcc.prefillParamsPerToken &&
    tracedAcc.decodeParamsPerToken === plainAcc.decodeParamsPerToken;
  console.log(
    `traced (cache off): ${traced.tokens.length} tokens in ${traceMs.toFixed(1)} ms = ${(traced.tokens.length / (traceMs / 1000)).toFixed(2)} tok/s; ` +
      `token identity vs plain: ${tokensIdentical}; accounting identical: ${accIdentical}`,
  );
  if (!tokensIdentical || !accIdentical) {
    console.error("MIRROR DRIFT: traced run differs from plain engine run — aborting measurement");
    process.exit(1);
  }
  console.log(`decoded text: ${JSON.stringify(tokenizer.decode(traced.tokens))}`);

  const decodeWorkingSetBytes = plainAcc.decodeParamsPerToken * 4;
  const prefillWorkingSetBytesPerToken = plainAcc.prefillParamsPerToken * 4;

  // --- Step 1: reuse protocol on the trace ---
  const layers = [cfg.numEncoderLayers, cfg.numEncoderLayers + 1]; // decoder layers 2,3
  const encLayers = [0, 1];
  const byLayer = new Map<number, RoutingEvent[]>();
  for (const ev of traced.routing) {
    const arr = byLayer.get(ev.layer) ?? [];
    arr.push(ev);
    byLayer.set(ev.layer, arr);
  }
  const decodeSets = (layer: number): number[][] =>
    (byLayer.get(layer) ?? []).filter((e) => e.phase === "decode").map((e) => e.experts);
  const prefillSets = (layer: number): number[][] =>
    (byLayer.get(layer) ?? []).filter((e) => e.phase === "prefill").map((e) => e.experts);

  console.log("\n--- Step 1: reuse protocol (decode tokens, random weights — MECHANISM measurement, not a real-model prediction) ---");
  const protocol: Record<string, unknown> = {};
  for (const layer of layers) {
    const dsets = decodeSets(layer);
    // Warm sets: prefill runs the ENCODER layers, not this decoder
    // layer — so a decoder layer's cache starts cold at decode in
    // the demo's CED schedule. Cold-decode h(C) is the honest
    // number here; prefill warming is measured on the encoder
    // layers below, over prefill rows.
    const marginal = new Map<number, number>();
    for (const s of dsets) for (const e of s) marginal.set(e, (marginal.get(e) ?? 0) + 1);
    const total = dsets.length * cfg.numExpertsPerTok;
    const sortedMarginal = [...marginal.entries()].sort((a, b) => b[1] - a[1]);
    const kappa: Record<number, number> = {};
    for (const c of CS) {
      kappa[c] = sortedMarginal.slice(0, c).reduce((a, [, n]) => a + n, 0) / total;
    }
    // Persistence: |S_t ∩ S_{t-1}| / k between consecutive decode tokens.
    let persistSum = 0;
    for (let t = 1; t < dsets.length; t++) {
      const prev = new Set(dsets[t - 1] as number[]);
      persistSum += (dsets[t] as number[]).filter((e) => prev.has(e)).length / cfg.numExpertsPerTok;
    }
    const pi = dsets.length > 1 ? persistSum / (dsets.length - 1) : Number.NaN;
    const dists = reuseDistances(dsets);
    const cold: Record<number, number> = {};
    for (const c of CS) cold[c] = hitRateForSets(dsets, c, expertBytes).h;
    console.log(
      `layer ${layer}: decode tokens ${dsets.length}, marginal top experts ${JSON.stringify(sortedMarginal.slice(0, 3))}, ` +
        `κ(C) ${JSON.stringify(kappa)}, π ${pi.toFixed(3)}, reuse distance median ${median(dists)} p90 ${p90(dists)} (n=${dists.length})`,
    );
    console.log(`  h(C) cold decode: ${JSON.stringify(cold)}`);
    protocol[`layer${layer}`] = { kappa, pi, reuseDistanceMedian: median(dists), reuseDistanceP90: p90(dists), hCold: cold };
  }
  // Encoder layers: prefill-warmed h(C) — the cache survives prefill into
  // decode only if the same layer runs in both phases; in the demo CED
  // schedule it does not, so encoder h(C) is measured over prefill rows
  // (the within-prefill reuse the cache would serve).
  for (const layer of encLayers) {
    const psets = prefillSets(layer);
    const warm: Record<number, number> = {};
    for (const c of CS) warm[c] = hitRateForSets(psets, c, expertBytes).h;
    console.log(`layer ${layer} (encoder, prefill rows ${psets.length}): h(C) within prefill ${JSON.stringify(warm)}`);
    protocol[`layer${layer}`] = { hPrefill: warm, rows: psets.length };
  }
  // Pooled decode h(C) across both decoder layers (cold).
  const pooledCold: Record<number, number> = {};
  for (const c of CS) {
    let hits = 0;
    let acc = 0;
    for (const layer of layers) {
      const r = hitRateForSets(decodeSets(layer), c, expertBytes);
      hits += r.hits;
      acc += r.accesses;
    }
    pooledCold[c] = acc > 0 ? hits / acc : Number.NaN;
  }
  console.log(`pooled decode h(C) cold: ${JSON.stringify(pooledCold)} (uniform worst case would be C/8: ${JSON.stringify(Object.fromEntries(CS.map((c) => [c, c / 8])))}))`);
  protocol["pooledDecodeHCold"] = pooledCold;

  // --- VramCacheSimulator cross-check (per layer, routed-only) ---
  console.log("\n--- cross-check: VramCacheSimulator (per-layer, routed-only) vs ExpertCache ---");
  for (const layer of layers) {
    const events: WeightReadEvent[] = decodeSets(layer).flatMap((s, t) =>
      s.map((e) => ({ token: t, phase: "decode" as const, key: `layer${layer}:expert${e}`, bytes: expertBytes, kind: "routed" as const })),
    );
    for (const c of [2, 4, 8]) {
      const sim = new VramCacheSimulator(c * expertBytes, new Map());
      let simHits = 0;
      let simReads = 0;
      for (const ev of events) {
        if (sim.read(ev)) simHits++;
        simReads++;
      }
      const mine = hitRateForSets(decodeSets(layer), c, expertBytes);
      console.log(
        `layer ${layer} C=${c}: simulator hit rate ${(simHits / simReads).toFixed(4)} vs ExpertCache ${mine.h.toFixed(4)} — ${Math.abs(simHits / simReads - mine.h) < 1e-9 ? "MATCH" : "MISMATCH"}`,
      );
    }
  }

  // --- Step 3: before/after with the real cache in the loop ---
  console.log("\n--- Step 3: before/after (cache in the loop; prefill warms encoder layers, decoder layers start cold) ---");
  const results: Record<string, unknown> = {};
  for (const c of [0, 1, 2, 3, 4, 6, 8]) {
    const cache = new ExpertCache({ capacityPerLayer: c, expertBytes: () => expertBytes });
    const m = new Deepseek41Model(cfg, weights);
    let prefillFetch = 0;
    let prefillEvict = 0;
    const t0 = performance.now();
    const res = generateTraced(m, promptIds, maxTokens, 1022, {
      cache,
      betweenPhases: () => {
        const s = cache.stats();
        prefillFetch = s.fetchBytes;
        prefillEvict = s.evictions;
      },
    });
    const ms = performance.now() - t0;
    const st = cache.stats();
    const decodeFetch = st.fetchBytes - prefillFetch;
    const decodeTokens = res.tokens.length;
    const decodeBytesPerToken = decodeFetch / decodeTokens;
    const fDecode = decodeBytesPerToken / decodeWorkingSetBytes;
    const identical = JSON.stringify(res.tokens) === JSON.stringify(plainTokens);
    const decLayerStats = layers.map((l) => {
      const s = st.perLayer.get(l);
      return s === undefined ? null : { layer: l, hits: s.hits, misses: s.misses, h: s.accesses > 0 ? s.hits / s.accesses : NaN, evictions: s.evictions };
    });
    console.log(
      `C=${c}: ${decodeTokens} tokens in ${ms.toFixed(1)} ms = ${(decodeTokens / (ms / 1000)).toFixed(2)} tok/s; ` +
        `fetch ${decodeFetch} B decode (${decodeBytesPerToken.toFixed(0)} B/tok), f_decode ${fDecode.toFixed(4)} ` +
        `(baseline cold f ${split.decodeColdF.toFixed(4)}); prefill fetch ${prefillFetch} B; evictions ${st.evictions - prefillEvict} decode; ` +
        `token identity ${identical}; per-layer ${JSON.stringify(decLayerStats)}`,
    );
    results[`C${c}`] = {
      tokPerSec: decodeTokens / (ms / 1000),
      decodeFetchBytes: decodeFetch,
      decodeBytesPerToken,
      fDecode,
      prefillFetchBytes: prefillFetch,
      evictionsDecode: st.evictions - prefillEvict,
      tokenIdentity: identical,
      perLayer: decLayerStats,
    };
    if (!identical) {
      console.error(`TOKEN IDENTITY FAILED at C=${c} — cache changed the computation`);
      process.exit(1);
    }
  }

  const out = {
    program: "virtual-bandwidth rank-1 (V4+V7 set-difference LRU expert cache)",
    model: "deepseek41-demo (3,593,290 params, random weights — MECHANISM measurement, NOT a real-model prediction)",
    prompt,
    promptLen: promptIds.length,
    decodeTokens: maxTokens,
    loadMs,
    loadAvg: loadAvg(),
    expertBytes,
    classifier: {
      prefillBytesPerToken: split.prefillBytesPerToken,
      decodeBytesPerToken: split.decodeBytesPerToken,
      decodeColdF: split.decodeColdF,
    },
    accounting: {
      prefillParamsPerToken: plainAcc.prefillParamsPerToken,
      decodeParamsPerToken: plainAcc.decodeParamsPerToken,
      decodeWorkingSetBytes,
      prefillWorkingSetBytesPerToken,
    },
    plainTokPerSec: plainTokens.length / (plainMs / 1000),
    tracedTokPerSec: traced.tokens.length / (traceMs / 1000),
    tokenIdentityMirror: tokensIdentical,
    accountingIdentical: accIdentical,
    protocol,
    beforeAfter: results,
  };
  const outPath = path.join(ROOT, "expert-cache-bench-2026-11-23.json");
  fs.writeFileSync(outPath, JSON.stringify(out, null, 2));
  console.log(`\nwrote ${outPath}`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
