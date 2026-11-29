/**
 * scripts/bench-virtual-bandwidth.ts — BEFORE baseline for the
 * virtual-bandwidth program. Run with:
 *   node scripts/bench-virtual-bandwidth.ts [--out <file>]
 *
 * Measures, per demo model:
 *   1. Per-token working set in BYTES, counted three independent ways
 *      and required to agree: (a) from the raw safetensors header
 *      (src/bench/virtual-bandwidth.ts classify*), (b) from the spec
 *      (countDemoParams for the DeepSeek demo), (c) from the engine's
 *      own runtime accounting (model.accounting()).
 *   2. tokens/sec: DeepSeek demo in-process, fresh model load per rep,
 *      median of 3 (decode only; prefill timed separately); demo-100m
 *      read from bench-vram-weights-vb-baseline.json (the existing
 *      server bench — this script does NOT re-run the server).
 *   3. The byte-counting harness: the real per-token weight-read
 *      trace of a generation run is fed through a VramCacheSimulator
 *      (pinned hot set + LRU routed cache) at several routed-cache
 *      capacities. Baseline = cold routed cache (capacity = hot set
 *      only): every routed byte is a fetch. f = link bytes / W_tok.
 *
 * The DeepSeek demo trace comes from a SHADOW run: prefill/decode
 * are mirrored with the engine's own exported row functions, and
 * the routed expert indices are recovered by re-running the
 * attention half-block per row (snapshot/restore around it, so the
 * shadow state is untouched) and calling routeExperts on the MoE
 * input. The shadow run is validated by requiring byte-identical
 * tokens and identical accounting to a real model.generate() on an
 * identical fresh model. Nothing in src/engine/deepseek41*.ts is
 * edited; this script only imports from it.
 *
 * Writes virtual-bandwidth-baseline.json in the repo root.
 */
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { fileURLToPath } from "node:url";
import { countDemoParams, DEEPSEEK41_DEMO_CONFIG } from "../src/engine/deepseek41-demo.ts";
import { loadDeepseek41DemoModel } from "../src/engine/deepseek41-harness.ts";
import {
  compressorForward,
  csa2AttentionRowForward,
  Deepseek41Model,
  engramForward,
  engramHashIds,
  forwardBlockRow,
  hcMixes,
  hcPost,
  hcPre,
  identityPreMix,
  newCompressorState,
  newPhaseCounters,
  routeExperts,
  snapshotModelState,
  type Deepseek41LayerWeights,
} from "../src/engine/deepseek41.ts";
import { rmsNorm } from "../src/engine/attention.ts";
import { openWeightLoader } from "../src/model/loader.ts";
import {
  classifyDeepseekDemo,
  classifyDense,
  summarizeTrace,
  VramCacheSimulator,
  type TensorInventory,
  type WeightReadEvent,
} from "../src/bench/virtual-bandwidth.ts";

const ROOT = fileURLToPath(new URL("..", import.meta.url));
const DS_DEMO_DIR = path.join(ROOT, "models", "deepseek41-demo");
const M100_DIR = path.join(ROOT, "demo", "models", "demo-100m");
const OUT = path.join(ROOT, "virtual-bandwidth-baseline.json");
const M100_BENCH = path.join(ROOT, "bench-vram-weights-vb-baseline.json");
const PROMPT = "Hello";
const MAX_TOKENS = 8;

function arg(name: string, fallback: string): string {
  const i = process.argv.indexOf(name);
  return i >= 0 && i + 1 < process.argv.length ? (process.argv[i + 1] as string) : fallback;
}

function loadavg(): number[] {
  return os.loadavg();
}

function median(xs: number[]): number {
  const s = [...xs].sort((a, b) => a - b);
  return s[Math.floor(s.length / 2)] as number;
}

/** Parse a safetensors header straight from the file (no engine). */
function readInventory(dir: string): TensorInventory {
  const file = path.join(dir, "model.safetensors");
  const fd = fs.openSync(file, "r");
  const lenBuf = Buffer.alloc(8);
  fs.readSync(fd, lenBuf, 0, 8, 0);
  const n = Number(lenBuf.readBigUInt64LE(0));
  const hdrBuf = Buffer.alloc(n);
  fs.readSync(fd, hdrBuf, 0, n, 8);
  fs.closeSync(fd);
  const header = JSON.parse(hdrBuf.toString("utf8")) as Record<string, { dtype: string; shape: number[]; data_offsets: [number, number] }>;
  const inv: TensorInventory = new Map();
  for (const [name, meta] of Object.entries(header)) {
    if (name === "__metadata__") continue;
    const params = meta.shape.reduce((a, b) => a * b, 1);
    const bytes = meta.data_offsets[1] - meta.data_offsets[0];
    inv.set(name, { name, dtype: meta.dtype, shape: meta.shape, params, bytes });
  }
  return inv;
}

/**
 * Probe the routed experts for one block row WITHOUT disturbing the
 * model state: snapshot, re-run the attention half-block to recover
 * the MoE input, route, restore. Returns the chosen expert indices.
 */
function probeRouting(
  model: Deepseek41Model,
  xHc: Float32Array,
  preMix: Float32Array,
  layerId: number,
  position: number,
  layer: Deepseek41LayerWeights,
  compressLatent: Float32Array | null,
): number[] {
  const cfg = model.cfg;
  const snap = snapshotModelState(model.state);
  try {
    const attnMix = hcMixes(xHc, layer.hcAttnFn, layer.hcAttnScale, layer.hcAttnBase, cfg);
    const attnIn = hcPre(xHc, preMix, cfg);
    const normedAttn = rmsNorm(attnIn, layer.inputNorm, cfg.rmsNormEps);
    const attnOut = csa2AttentionRowForward(
      normedAttn,
      layerId,
      position,
      layer.attn,
      model.state.csa2,
      cfg,
      compressLatent,
      newPhaseCounters(),
    );
    const x = hcPost(attnOut.out, xHc, attnMix.post, attnMix.comb, cfg);
    const ffnMix = hcMixes(x, layer.hcFfnFn, layer.hcFfnScale, layer.hcFfnBase, cfg);
    const ffnIn = hcPre(x, attnMix.pre, cfg);
    const normedFfn = rmsNorm(ffnIn, layer.postNorm, cfg.rmsNormEps);
    return [...routeExperts(normedFfn, layer.moe, cfg).indices];
  } finally {
    model.state = snap;
  }
}

interface ExpertChoice {
  phase: "prefill" | "decode";
  token: number;
  layer: number;
  experts: number[];
}

/**
 * Shadow prefill: mirrors Deepseek41Model.prefill exactly (same calls,
 * same order, same counters) but records the routed experts per row
 * via probeRouting. Returns the last prompt token id.
 */
function tracedPrefill(
  model: Deepseek41Model,
  promptIds: number[],
  choices: ExpertChoice[],
): number {
  const cfg = model.cfg;
  // NOTE: probeRouting restores model.state by assignment, so the local
  // `st` goes stale across a probe — re-read model.state after every
  // probe call (see below). Never hold `st` across a probe.
  let st = model.state;
  st.promptLen = promptIds.length;
  st.prefill.tokens += promptIds.length;
  st.prefill.params += promptIds.length * cfg.hiddenSize;
  let streams: Float32Array[] = promptIds.map((t) => model.embedTokenHc(t));
  let preMixes: Float32Array[] = promptIds.map(() => identityPreMix(cfg));
  st.tokenHistory.push(...promptIds);
  for (let li = 0; li < cfg.numEncoderLayers; li++) {
    const layer = model.weights.encoderLayers[li] as Deepseek41LayerWeights;
    const ratio = cfg.compressRatios[li] as number;
    const isKvSource = cfg.kvSourceLayerIds.includes(li);
    let latents: Float32Array | null = null;
    if (ratio > 0 && isKvSource && layer.attn.compressor !== undefined) {
      const compState = st.csa2.compressorState.get(li) ?? newCompressorState(ratio, cfg.headDim);
      st.csa2.compressorState.set(li, compState);
      const normedRows = new Float32Array(promptIds.length * cfg.hiddenSize);
      for (let p = 0; p < promptIds.length; p++) {
        const collapsed = hcPre(streams[p] as Float32Array, preMixes[p] as Float32Array, cfg);
        normedRows.set(rmsNorm(collapsed, layer.inputNorm, cfg.rmsNormEps), p * cfg.hiddenSize);
      }
      latents = compressorForward(normedRows, promptIds.length, 0, ratio, layer.attn.compressor, compState, cfg);
      st.prefill.params +=
        layer.attn.compressor.kvProj.length + layer.attn.compressor.kvNorm.length + (layer.attn.compressor.wgate?.length ?? 0);
    }
    const nextStreams: Float32Array[] = [];
    const nextPreMixes: Float32Array[] = [];
    for (let p = 0; p < promptIds.length; p++) {
      let xHc = streams[p] as Float32Array;
      if (layer.engram !== undefined && cfg.engramLayerIds.includes(li)) {
        const table = model.weights.engramTables.get(li);
        if (table === undefined) throw new Error(`tracedPrefill: engram table missing for layer ${li}`);
        const hashIds = engramHashIds(st.tokenHistory, p, st.engramLayout, cfg);
        const li2 = st.engramLayout.layerIds.indexOf(li);
        const cols = (cfg.engramMaxNgramSize - 1) * cfg.engramNHeads;
        const layerHashes = hashIds.subarray(li2 * cols, (li2 + 1) * cols);
        xHc = engramForward(xHc, layerHashes, table, layer.engram, cfg);
        st.prefill.params += layer.engram.wkv.length + layer.engram.qWeight.length + layer.engram.kWeight.length;
      }
      const experts = probeRouting(model, xHc, preMixes[p] as Float32Array, li, p, layer, p === 0 ? latents : null);
      choices.push({ phase: "prefill", token: p, layer: li, experts });
      st = model.state; // probeRouting restored model.state; re-read it
      const out = forwardBlockRow(xHc, preMixes[p] as Float32Array, li, p, layer, st.csa2, cfg, p === 0 ? latents : null, st.prefill);
      st.prefill.encoderRows++;
      nextStreams.push(out.xHc);
      nextPreMixes.push(out.ffnPre);
    }
    streams = nextStreams;
    preMixes = nextPreMixes;
  }
  st.position = promptIds.length;
  return promptIds[promptIds.length - 1] as number;
}

/** Shadow decode step: mirrors Deepseek41Model.decodeStep, recording experts. */
function tracedDecodeStep(model: Deepseek41Model, tokenId: number, decodeIndex: number, choices: ExpertChoice[]): number {
  const cfg = model.cfg;
  // NOTE: probeRouting restores model.state by assignment — re-read
  // model.state (and its decode counter) after every probe call.
  let st = model.state;
  let ctr = st.decode;
  const pos = st.position;
  ctr.tokens++;
  ctr.params += cfg.hiddenSize;
  st.tokenHistory.push(tokenId);
  let xHc = model.embedTokenHc(tokenId);
  let preMix = identityPreMix(cfg);
  for (let di = 0; di < cfg.numDecoderLayers; di++) {
    const li = cfg.numEncoderLayers + di;
    const layer = model.weights.decoderLayers[di] as Deepseek41LayerWeights;
    const experts = probeRouting(model, xHc, preMix, li, pos, layer, null);
    choices.push({ phase: "decode", token: decodeIndex, layer: li, experts });
    st = model.state; // probeRouting restored model.state; re-read it
    ctr = st.decode;
    const out = forwardBlockRow(xHc, preMix, li, pos, layer, st.csa2, cfg, null, ctr);
    ctr.decoderRows++;
    if (di === cfg.numDecoderLayers - 1) st.lastAttnInputMean = out.attnInputMean;
    xHc = out.xHc;
    preMix = out.ffnPre;
  }
  ctr.params += model.weights.lmHead.length + model.weights.finalNorm.length;
  const logits = model.logitsFromDecoder(xHc, preMix);
  st.position = pos + 1;
  return Deepseek41Model.argmax(logits);
}

/** Exact KV bytes read by the measured DeepSeek decode run (window still filling). */
function measuredDecodeKvBytes(promptLen: number, maxTokens: number, cfg: typeof DEEPSEEK41_DEMO_CONFIG): number {
  const bpp = 4;
  // Compressed groups built in prefill: promptLen / ratio(layer 1) groups.
  const ratio = cfg.compressRatios[1] as number;
  const groups = Math.floor(promptLen / ratio);
  const selected = Math.min(cfg.indexTopk, groups);
  const compressedPerLayer = selected * cfg.headDim * bpp;
  let total = 0;
  for (let t = 0; t < maxTokens; t++) {
    const windowRows = t + 1; // current row appended before the gather
    const windowPerLayer = windowRows * cfg.headDim * bpp;
    total += cfg.numDecoderLayers * (windowPerLayer + compressedPerLayer);
  }
  return total;
}

async function main(): Promise<void> {
  const outFile = arg("--out", OUT);
  const cfg = DEEPSEEK41_DEMO_CONFIG;
  const loadavgStart = loadavg();
  console.log(`loadavg at start: [${loadavgStart.map((x) => x.toFixed(2)).join(", ")}]`);

  // --- 1. Independent header counts -------------------------------------
  const dsInv = readInventory(DS_DEMO_DIR);
  const m100Inv = readInventory(M100_DIR);
  const dsShape = {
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
  const promptLen = 6; // tokenizer.encode("Hello") — verified below
  const dsSplit = classifyDeepseekDemo(dsInv, dsShape, promptLen);
  const specCounts = countDemoParams(cfg);
  console.log(
    `deepseek41-demo header: totalParams=${dsSplit.totalParams} totalBytes=${dsSplit.totalBytes} ` +
      `(spec count ${specCounts.totalParams} — match: ${dsSplit.totalParams === specCounts.totalParams})`,
  );
  // Prefill: the spec count charges the once-per-chunk weights
  // (compressor + indexer key, 33,872 params) in full per token,
  // while the engine charges them once per prefill — the same gap
  // the demo test encodes (test/deepseek41-demo.test.ts). The
  // amortised figure below is the actual per-token average for
  // this 6-token prefill; the spec figure is the per-token figure
  // only in the limit where the once-per-chunk part is negligible.
  // Decode has no once-per-chunk weights, so spec == runtime there.
  const oncePerChunkParams = 33872;
  const specPrefillGap = (specCounts.prefillParamsPerToken - dsSplit.prefillBytesPerToken / 4) * promptLen;
  console.log(
    `  header working set: prefill ${dsSplit.prefillBytesPerToken.toFixed(2)} B/token ` +
      `(spec ${specCounts.prefillParamsPerToken * 4} B/token; gap x prompt = ${specPrefillGap.toFixed(2)} params ` +
      `vs once-per-chunk ${oncePerChunkParams} x (T-1) = ${oncePerChunkParams * (promptLen - 1)}), ` +
      `decode ${dsSplit.decodeBytesPerToken} B/token (spec ${specCounts.decodeParamsPerToken * 4})`,
  );
  if (Math.abs(specPrefillGap - oncePerChunkParams * (promptLen - 1)) > 0.01) {
    throw new Error("prefill working set: header-vs-spec gap does not match the once-per-chunk explanation");
  }
  if (dsSplit.decodeBytesPerToken !== specCounts.decodeParamsPerToken * 4) {
    throw new Error("decode working set: header count disagrees with spec count");
  }

  const m100Split = classifyDense(m100Inv, {
    hiddenSize: 1024,
    numLayers: 12,
    numKvHeads: 8,
    headDim: 64,
    bytesPerParam: 4,
  });
  console.log(
    `demo-100m header: totalParams=${m100Split.totalParams} totalBytes=${m100Split.totalBytes} ` +
      `bytes/token=${m100Split.bytesPerToken}`,
  );

  // --- 2. Loader disk bytes (what the physical link moves at load) ------
  const dsLoader = openWeightLoader(DS_DEMO_DIR, "deepseek41-demo");
  await dsLoader.loadTensor("model.embed_tokens.weight");
  const dsDiskBytes = dsLoader.bytesReadFromDisk;
  const m100Loader = openWeightLoader(M100_DIR, "demo-100m");
  await m100Loader.loadTensor("model.embed_tokens.weight");
  const m100DiskBytes = m100Loader.bytesReadFromDisk;
  console.log(
    `loader disk bytes after first loadTensor: deepseek41-demo ${dsDiskBytes} ` +
      `(shard file ${fs.statSync(path.join(DS_DEMO_DIR, "model.safetensors")).size}), ` +
      `demo-100m ${m100DiskBytes} (shard file ${fs.statSync(path.join(M100_DIR, "model.safetensors")).size})`,
  );

  // --- 3. DeepSeek demo: real run + shadow traced run + tok/s ------------
  const { model: probeModel, tokenizer } = await loadDeepseek41DemoModel(DS_DEMO_DIR);
  const promptIds = tokenizer.encode(PROMPT);
  if (promptIds.length !== promptLen) throw new Error(`prompt "${PROMPT}" encodes to ${promptIds.length} tokens, expected ${promptLen}`);
  const realTokens = probeModel.generate(promptIds, MAX_TOKENS, 1022);
  const realAcc = probeModel.accounting();
  console.log(`real generate tokens: [${realTokens.join(", ")}]`);
  console.log(
    `runtime accounting: prefill ${realAcc.prefillParamsPerToken} params/token ` +
      `(header ${dsSplit.prefillBytesPerToken / 4}), decode ${realAcc.decodeParamsPerToken} params/token ` +
      `(header ${dsSplit.decodeBytesPerToken / 4})`,
  );
  if (Math.abs(realAcc.prefillParamsPerToken - dsSplit.prefillBytesPerToken / 4) > 1e-6) {
    throw new Error("prefill working set: runtime accounting disagrees with header count");
  }
  if (realAcc.decodeParamsPerToken !== dsSplit.decodeBytesPerToken / 4) {
    throw new Error("decode working set: runtime accounting disagrees with header count");
  }

  // Shadow traced run on a fresh model; must reproduce the real tokens.
  const { model: shadow } = await loadDeepseek41DemoModel(DS_DEMO_DIR);
  const choices: ExpertChoice[] = [];
  const lastPrompt = tracedPrefill(shadow, promptIds, choices);
  if (lastPrompt !== promptIds[promptIds.length - 1]) throw new Error("shadow prefill returned the wrong last token");
  const shadowTokens: number[] = [];
  let input = lastPrompt;
  for (let i = 0; i < MAX_TOKENS; i++) {
    const next = tracedDecodeStep(shadow, input, i, choices);
    shadowTokens.push(next);
    if (next === 1022) break;
    input = next;
  }
  const shadowAcc = shadow.accounting();
  const tokensMatch = JSON.stringify(shadowTokens) === JSON.stringify(realTokens);
  const accMatch =
    shadowAcc.prefillParamsPerToken === realAcc.prefillParamsPerToken &&
    shadowAcc.decodeParamsPerToken === realAcc.decodeParamsPerToken;
  console.log(`shadow tokens match real: ${tokensMatch} ([${shadowTokens.join(", ")}]); accounting match: ${accMatch}`);
  if (!tokensMatch || !accMatch) throw new Error("shadow run diverged from the real run — trace is not faithful");
  const prefillChoices = choices.filter((c) => c.phase === "prefill");
  const decodeChoices = choices.filter((c) => c.phase === "decode");
  const prefillExpertUnion = new Set<string>();
  for (const c of prefillChoices) for (const e of c.experts) prefillExpertUnion.add(`${c.layer}:${e}`);
  console.log(
    `expert trace: prefill ${prefillChoices.length} (layer,row) routings, ` +
      `union ${prefillExpertUnion.size} of ${cfg.numEncoderLayers * cfg.numRoutedExperts} experts; ` +
      `decode ${decodeChoices.length} routings`,
  );

  // tok/s: 3 fresh-load reps, decode only (prefill timed separately).
  const decodeMs: number[] = [];
  const prefillMs: number[] = [];
  const loadMs: number[] = [];
  for (let r = 0; r < 3; r++) {
    const t0 = performance.now();
    const { model } = await loadDeepseek41DemoModel(DS_DEMO_DIR);
    loadMs.push(performance.now() - t0);
    const p0 = performance.now();
    const last = model.prefill(promptIds);
    prefillMs.push(performance.now() - p0);
    const g0 = performance.now();
    let inp = last;
    let n = 0;
    for (let i = 0; i < MAX_TOKENS; i++) {
      const s = model.decodeStep(inp);
      n++;
      if (s.nextToken === 1022) break;
      inp = s.nextToken;
    }
    decodeMs.push(performance.now() - g0);
    console.log(`rep ${r + 1}: load ${loadMs[r]!.toFixed(1)} ms, prefill ${prefillMs[r]!.toFixed(2)} ms, decode ${n} tokens ${(decodeMs[r]!).toFixed(2)} ms = ${(n / ((decodeMs[r] as number) / 1000)).toFixed(1)} tok/s`);
  }
  const dsTokPerSec = MAX_TOKENS / (median(decodeMs) / 1000);
  const loadavgMid = loadavg();

  // --- 4. Build the DeepSeek trace + simulate the link -------------------
  const events: WeightReadEvent[] = [];
  // Hot reads: every hot tensor, every token of its phase.
  for (let p = 0; p < promptLen; p++) {
    for (const h of dsSplit.prefillHot) events.push({ token: p, phase: "prefill", key: h.key, bytes: h.bytes, kind: "hot" });
    // Engram table lookup rows (layer 1): 2 rows x 16 params x 4 B.
    events.push({ token: p, phase: "prefill", key: "model.engram_tables.1.weight", bytes: dsSplit.prefillLookupBytesPerToken, kind: "lookup" });
  }
  for (let t = 0; t < MAX_TOKENS; t++) {
    for (const h of dsSplit.decodeHot) events.push({ token: t, phase: "decode", key: h.key, bytes: h.bytes, kind: "hot" });
  }
  // Routed reads: from the shadow trace (exact expert indices).
  for (const c of choices) {
    const perExpert = dsSplit.expertBytesByLayer.get(c.layer) ?? 0;
    for (const e of c.experts) {
      events.push({ token: c.token, phase: c.phase, key: `layer${c.layer}:expert${e}`, bytes: perExpert, kind: "routed" });
    }
  }
  // The compressor + indexer-key weights are read once per prefill, not
  // per token: the classifier amortises them over the prompt in
  // prefillHotBytesPerToken, but the trace records the one-time read
  // once (on token 0), so the trace total reconciles exactly:
  // 6 * sum(prefillHot) + prefillOnceBytes == 6 * prefillBytesPerToken
  // (modulo the routed part, added below from the shadow trace).
  // The one-time key is hot, so it joins the pinned set below.
  let prefillOnceBytes = 0;
  for (const t of dsInv.values()) {
    const m = /^model\.layers\.(\d+)\./.exec(t.name);
    const li = m === null ? null : Number(m[1]);
    if (li === null || li >= cfg.numEncoderLayers) continue; // prefill runs encoder layers only
    if (t.name.includes(".self_attn.compressor.") || t.name.includes(".self_attn.indexer.k_proj") || t.name.includes(".self_attn.indexer.k_norm")) {
      prefillOnceBytes += t.bytes;
    }
  }
  events.push({ token: 0, phase: "prefill", key: "__prefill-once:compressor+indexer-keys", bytes: prefillOnceBytes, kind: "hot" });

  // Pinned set for the simulation: the classifier's hot set plus the
  // one-time prefill weights (they are hot weights, resident with the
  // rest of the hot set — not routed, not fetched per token).
  const dsPinned = new Map(dsSplit.pinned);
  dsPinned.set("__prefill-once:compressor+indexer-keys", prefillOnceBytes);
  const pinnedBytes = [...dsPinned.values()].reduce((a, b) => a + b, 0);
  const expertBytes = dsSplit.expertBytesByLayer.get(0) ?? 0; // same for every layer in this demo
  // Sweep over TOTAL routed-cache capacity (the simulator is one pooled
  // LRU over all layers, as pooled vRAM is one pool — not one LRU per
  // layer). D1's per-layer C maps to ~2C total here (2 layers live per
  // phase); a partitioned per-layer cache would do slightly better
  // than the global LRU because prefill experts cannot evict decode
  // experts. The short 14-token trace also means cold-start misses
  // dominate the higher capacities — see the JSON note.
  const capacities = [0, 1, 2, 4, 8].map((n) => ({
    routedExpertsCachedTotal: n,
    routedCapacityBytes: n * expertBytes,
    capacityBytes: pinnedBytes + n * expertBytes,
  }));
  const dsSims = capacities.map((c) => {
    const sim = new VramCacheSimulator(c.capacityBytes, dsPinned);
    const summary = summarizeTrace("deepseek41-demo", events, sim);
    return { ...c, summary };
  });
  for (const s of dsSims) {
    console.log(
      `deepseek41-demo routed cache ${s.routedExpertsCachedTotal} experts total (routed cap ${s.routedCapacityBytes} B): ` +
        `f prefill ${s.summary.prefill.f.toFixed(4)}, decode ${s.summary.decode.f.toFixed(4)}, overall ${s.summary.f.toFixed(4)}; ` +
        `routed hit rate ${Number.isNaN(s.summary.routedHitRate) ? "n/a" : (s.summary.routedHitRate * 100).toFixed(1) + "%"}`,
    );
  }
  const dsBaseline = dsSims[0] as (typeof dsSims)[number];
  const dsKvMeasured = measuredDecodeKvBytes(promptLen, MAX_TOKENS, cfg);

  // --- 5. demo-100m -------------------------------------------------------
  const m100Bench = JSON.parse(fs.readFileSync(M100_BENCH, "utf8")) as {
    summary: { median_decode_tok_per_s: number; median_ttft_ms: number };
    runs: { decode_tok_per_s: number; ttft_ms: number }[];
  };
  // Server-bench prompt: chatRequestToGenerate builds "user: Hello world"
  // (17 chars, byte-level = 17 tokens) + BOS = 18 prefill tokens.
  const m100PrefillTokens = 18;
  const m100Events: WeightReadEvent[] = [];
  for (let p = 0; p < m100PrefillTokens; p++) {
    for (const h of m100Split.hot) m100Events.push({ token: p, phase: "prefill", key: h.key, bytes: h.bytes, kind: "hot" });
  }
  for (let t = 0; t < MAX_TOKENS; t++) {
    for (const h of m100Split.hot) m100Events.push({ token: t, phase: "decode", key: h.key, bytes: h.bytes, kind: "hot" });
  }
  const m100PinnedBytes = [...m100Split.pinned.values()].reduce((a, b) => a + b, 0);
  const m100Cold = summarizeTrace("demo-100m", m100Events, new VramCacheSimulator(0, new Map()));
  const m100Resident = summarizeTrace(
    "demo-100m",
    m100Events,
    new VramCacheSimulator(m100PinnedBytes, m100Split.pinned),
  );
  console.log(
    `demo-100m: server median decode ${m100Bench.summary.median_decode_tok_per_s} tok/s ` +
      `(runs ${m100Bench.runs.map((r) => r.decode_tok_per_s).join(", ")}), ` +
      `median TTFT ${m100Bench.summary.median_ttft_ms} ms; ` +
      `f cold ${m100Cold.f}, f resident ${m100Resident.f}`,
  );
  const loadavgEnd = loadavg();

  // --- 6. Write the baseline ----------------------------------------------
  const result = {
    program: "virtual-bandwidth",
    kind: "BEFORE baseline",
    date: new Date().toISOString(),
    host: {
      loadavg_start: loadavgStart,
      loadavg_mid: loadavgMid,
      loadavg_end: loadavgEnd,
      node: process.version,
      platform: os.platform(),
      arch: os.arch(),
      cpus: os.cpus().length,
      cpu_model: os.cpus()[0]?.model ?? "unknown",
    },
    definitions: {
      fetch: "A weight read the pooled vRAM cache cannot serve: bytes that must cross the bandwidth-limited link (donor/disk -> compute) to satisfy that read in that token. A byte served from vRAM cache moves 0 bytes across the link.",
      f: "link bytes per token / working-set bytes per token (W_tok). Baseline = cold routed cache (capacity = hot set only).",
      link_on_this_host:
        "No donor link exists on this host. The in-process engines hold weights in host RAM after one load (loader reads each shard once; bytesReadFromDisk below), so physical link traffic during generation is 0. Per-token link bytes are SIMULATED: the real weight-read trace through VramCacheSimulator.",
    },
    models: {
      "deepseek41-demo": {
        dir: "models/deepseek41-demo",
        prompt: PROMPT,
        promptTokens: promptLen,
        maxTokens: MAX_TOKENS,
        dtype: "float32",
        totalParams: dsSplit.totalParams,
        totalBytes: dsSplit.totalBytes,
        loaderBytesReadFromDisk: dsDiskBytes,
        workingSet: {
          prefillBytesPerToken: dsSplit.prefillBytesPerToken,
          decodeBytesPerToken: dsSplit.decodeBytesPerToken,
          prefillParamsPerToken: dsSplit.prefillBytesPerToken / 4,
          decodeParamsPerToken: dsSplit.decodeBytesPerToken / 4,
          prefillBytesPerTokenPerRow: (dsSplit.prefillBytesPerToken * promptLen - prefillOnceBytes) / promptLen,
          prefillBytesPerTokenSpecCount: specCounts.prefillParamsPerToken * 4,
          prefillSpecCountNote:
            "countDemoParams charges the once-per-chunk weights (compressor + indexer key, 33,872 params) in full per token; the engine charges them once per prefill. Amortised (actual, T=6) prefill is 600,209.33 params/token; per-row (T->inf) is 594,564 params/token; the spec figure 628,436 is the per-token figure only if the once-per-chunk weights were re-read per token, which they are not.",
          prefillHotBytesPerToken: dsSplit.prefillHotBytesPerToken,
          prefillRoutedBytesPerToken: dsSplit.prefillRoutedBytesPerToken,
          decodeHotBytesPerToken: dsSplit.decodeHotBytesPerToken,
          decodeRoutedBytesPerToken: dsSplit.decodeRoutedBytesPerToken,
          countedFrom: "safetensors header inventory, cross-checked vs countDemoParams (spec) and model.accounting() (runtime) — header == runtime exactly; spec differs on prefill by exactly the once-per-chunk gap, explained above",
          prefillLookupBytesPerToken: dsSplit.prefillLookupBytesPerToken,
          decodeKvBytesPerTokenMeasuredRunAvg: dsKvMeasured / MAX_TOKENS,
          decodeKvBytesPerTokenSteadyState: dsSplit.decodeKvBytesPerTokenSteady,
        },
        tokensPerSecond: {
          decodeMedian: dsTokPerSec,
          decodeReps: decodeMs.map((ms, i) => ({ rep: i + 1, ms, tokPerSec: MAX_TOKENS / (ms / 1000) })),
          prefillMsMedian: median(prefillMs),
          loadMsMedian: median(loadMs),
          conditions: "in-process, fresh model load per rep, decode only (prefill excluded), FP32 reference path, shared host",
        },
        expertTrace: {
          shadowTokensMatchReal: tokensMatch,
          shadowAccountingMatchReal: accMatch,
          prefillRoutedExpertUnionSize: prefillExpertUnion.size,
          prefillRoutedExpertUniverse: cfg.numEncoderLayers * cfg.numRoutedExperts,
          decodeRoutings: decodeChoices.length,
        },
        cacheVsFetch: dsSims.map((s) => ({
          routedExpertsCachedTotal: s.routedExpertsCachedTotal,
          routedExpertsCachedNote:
            "Total experts in the one pooled LRU (all layers share it). D1's per-layer C is ~2C total here (2 layers live per phase); a partitioned per-layer cache would do slightly better. The 14-token trace is short, so cold-start misses dominate at high capacity.",
          routedCapacityBytes: s.routedCapacityBytes,
          totalCapacityBytes: s.capacityBytes,
          f_prefill: s.summary.prefill.f,
          f_decode: s.summary.decode.f,
          f_overall: s.summary.f,
          routedHitRate: s.summary.routedHitRate,
          linkBytesPerToken_decode: s.summary.decode.linkBytesPerToken,
          cacheBytesPerToken_decode: s.summary.decode.cacheBytesPerToken,
          evictions: s.summary.evictions,
          hotSetFits: s.summary.hotSetFits,
        })),
        baseline: {
          routedCache: "cold (0 routed experts cached; capacity = hot set only)",
          f_prefill: dsBaseline.summary.prefill.f,
          f_decode: dsBaseline.summary.decode.f,
          f_overall: dsBaseline.summary.f,
          linkBytesPerToken_decode: dsBaseline.summary.decode.linkBytesPerToken,
          cacheBytesPerToken_decode: dsBaseline.summary.decode.cacheBytesPerToken,
        },
      },
      "demo-100m": {
        dir: "demo/models/demo-100m",
        prompt: "Hello world",
        promptTokensAssumed: m100PrefillTokens,
        promptTokensNote: "Server bench prompt is 'user: Hello world' (chat role prefix) = 17 byte-level tokens + BOS = 18 prefill tokens.",
        maxTokens: MAX_TOKENS,
        dtype: "float32",
        totalParams: m100Split.totalParams,
        totalBytes: m100Split.totalBytes,
        loaderBytesReadFromDisk: m100DiskBytes,
        workingSet: {
          bytesPerToken: m100Split.bytesPerToken,
          paramsPerToken: m100Split.bytesPerToken / 4,
          hotBytesPerToken: m100Split.hotBytesPerToken,
          routedBytesPerToken: 0,
          countedFrom: "safetensors header inventory (dense model: whole model per token)",
          kvBytesPerTokenFormula: "K_tok(S) = 2 * 8 kvHeads * 64 headDim * 4 B * 12 layers * S = 49152 * S bytes",
          kvBytesPerTokenAtS18: m100Split.kvBytesPerTokenAt(18),
          kvBytesPerTokenAtS26: m100Split.kvBytesPerTokenAt(26),
        },
        tokensPerSecond: {
          decodeMedian: m100Bench.summary.median_decode_tok_per_s,
          decodeReps: m100Bench.runs.map((r) => r.decode_tok_per_s),
          ttftMsMedian: m100Bench.summary.median_ttft_ms,
          source: "bench-vram-weights-vb-baseline.json (existing server bench, 1 worker, HTTP streaming)",
        },
        cacheVsFetch: {
          note: "Dense model: no routed part, so f is a placement question, not a mechanism question.",
          f_cold_capacity0: m100Cold.f,
          f_resident_capacityPinned: m100Resident.f,
          pinnedBytes: m100PinnedBytes,
        },
        baseline: {
          routedCache: "n/a (dense); cold f = 1, resident f = 0",
          f_cold: m100Cold.f,
          linkBytesPerToken_cold: m100Cold.decode.linkBytesPerToken,
        },
      },
    },
    limits: [
      "Per-token link bytes are simulated through VramCacheSimulator, not measured on a network: this host has no donor link, and the in-process engines read weights from host RAM after one load (0 link bytes during generation).",
      "The simulator is a single pooled vRAM with one LRU; it does not model donor placement, latency, prefetch, or admission. A real deployment's f can only beat the simulated f via prefetch; placement can make it worse.",
      "tok/s is compute-bound JS on a shared host (loadavg varied; see host.loadavg_*), not a bandwidth-bound number — do not compare it against B_agg / W_tok as if the host were link-bound.",
      "DeepSeek demo numbers are for the 2+2 CED demo model (FP32), not the shipped 40-layer stack; the demo's prefill runs encoder layers only and decode runs decoder layers only (D1's shipped-model figure is 16.79B params/token in both phases).",
      "demo-100m tok/s is single-worker HTTP streaming through the real server (includes SSE + scheduling overhead), while the DeepSeek number is in-process — the two are not directly comparable.",
      "demo-100m prompt token count (18) is derived from the chat prompt construction + byte-level tokenizer + BOS, not recorded by the server bench; f is independent of it (dense model).",
      "DSpark is not in the baseline: plain greedy generation only (DSpark acceptance on random weights is ~0).",
    ],
  };
  fs.writeFileSync(outFile, JSON.stringify(result, null, 2) + "\n");
  console.log(`wrote ${outFile}`);
  console.log(`loadavg at end: [${loadavgEnd.map((x) => x.toFixed(2)).join(", ")}]`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
