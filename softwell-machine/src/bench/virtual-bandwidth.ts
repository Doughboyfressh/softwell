/**
 * src/bench/virtual-bandwidth.ts — byte-counting harness for the
 * virtual-bandwidth program.
 *
 * What this measures, and what it does not.
 * ------------------------------------------
 * The program's bound is tok/s <= B_agg / (W_tok + K_tok) (D1/D6):
 * W_tok is the working-set WEIGHT bytes the compute path reads per
 * token, K_tok the KV bytes read per token. A mechanism "invents
 * virtual bandwidth" when it lowers the bytes that must cross the
 * bandwidth-limited link per token — the fetched fraction
 *
 *   f = (link bytes per token) / (working-set bytes per token).
 *
 * Definitions (these are the whole point; get them wrong and f is
 * meaningless):
 * - A "fetch" is a weight read the pooled vRAM cache cannot serve:
 *   bytes that must cross the bandwidth-limited link (donor/disk ->
 *   compute node's vRAM) to satisfy that read in that token. A byte
 *   served from the vRAM cache moves 0 bytes across the link.
 * - The working set W_tok is what the compute path READS per token
 *   (matmul weight reads), whether served from cache or fetched.
 *   f = linkBytes / W_tok, so f = 1 means every working-set byte was
 *   fetched that token, f = 0 means the cache served everything.
 * - KV bytes (K_tok) are NOT weights: they are reported on their own
 *   line, never folded into f. Engram table lookups are likewise
 *   reported separately (they are row lookups, not matmul reads, and
 *   the engine's own accounting excludes them — D1 does the same).
 *
 * What "the link" is on this host.
 * -------------------------------
 * This host has no donor link. The in-process engines hold all
 * weights in host RAM after one load, so during generation the
 * physical link traffic is ZERO — the loader reads each shard file
 * exactly once at load (SafetensorsWeightLoader.bytesReadFromDisk)
 * and nothing during generation. The per-token link bytes this
 * harness reports are therefore SIMULATED link bytes: the real
 * per-token weight-read trace of a generation run is fed through a
 * VramCacheSimulator (pinned always-hot set + LRU routed cache of
 * configurable capacity), and the simulator counts which reads
 * would have crossed the link in a distributed deployment. The
 * baseline configuration is a cold routed cache (capacity = hot
 * set only): every routed byte is a fetch. That is the f the
 * implementation workstream is judged against. The simulator is
 * the reusable part: feed it a trace from the new mechanism and
 * it reports the AFTER f on the same footing.
 *
 * Limits (honest).
 * --------------
 * - The simulator models a single pooled vRAM with one LRU; it
 *   does not model donor placement, network latency, prefetch, or
 *   the reuse protocol's admission rule — only capacity vs the
 *   trace's reuse. A real deployment's f can only be better than
 *   the simulated f if it prefetches, worse if placement forces
 *   re-fetch.
 * - The trace is exact for the DeepSeek demo (shadow run, validated
 *   by byte-identical tokens — see scripts/bench-virtual-bandwidth.ts)
 *   and exact by construction for dense models (every weight, every
 *   token). It is NOT a network measurement: no bytes cross a real
 *   link during generation on this host.
 * - tok/s here is in-process (DeepSeek demo) or single-worker HTTP
 *   streaming (demo-100m, scripts/bench-vram-weights.mjs). It is a
 *   compute-bound JS number, not a bandwidth-bound one: do not
 *   compare it against B_agg / W_tok as if the host were link-bound.
 */

export interface TensorInfo {
  name: string;
  dtype: string;
  shape: number[];
  params: number;
  bytes: number;
}

/** Tensor name -> inventory entry (from a safetensors header). */
export type TensorInventory = Map<string, TensorInfo>;

export type Phase = "prefill" | "decode";

/** One weight read by the compute path, for one token. */
export interface WeightReadEvent {
  /** Token index within the run (prefill rows 0..P-1, decode 0..T-1). */
  token: number;
  phase: Phase;
  /** Cache identity: a tensor name for hot weights, `layer{L}:expert{E}` for routed experts. */
  key: string;
  /** Bytes of this weight read for this token. */
  bytes: number;
  /** "hot" = read every token; "routed" = router-selected; "lookup" = table-row lookup, not a matmul read. */
  kind: "hot" | "routed" | "lookup";
}

/**
 * Pooled-vRAM cache simulator: a pinned always-hot set plus an LRU
 * for the rest. `capacityBytes` is the whole pooled vRAM available
 * to this model; the pinned set occupies `pinnedBytes` of it and
 * the remainder is the routed cache.
 *
 * If the pinned set does not fit (`hotSetFits === false`), pinned
 * reads cannot be resident and count as fetches — the simulator
 * never silently pretends an overweight hot set is cached.
 */
export class VramCacheSimulator {
  readonly capacityBytes: number;
  readonly pinnedBytes: number;
  readonly hotSetFits: boolean;
  /** Routed-cache capacity: what is left after the pinned set. */
  readonly routedCapacityBytes: number;
  /** Keys too big to ever fit in the routed cache (every read fetches). */
  readonly neverCached = new Set<string>();

  linkBytes = 0;
  cacheBytes = 0;
  reads = 0;
  hits = 0;
  misses = 0;
  evictions = 0;

  private readonly pinned: ReadonlySet<string>;
  private readonly lru = new Map<string, number>(); // key -> bytes, oldest first
  private lruBytes = 0;

  constructor(capacityBytes: number, pinned: ReadonlyMap<string, number>) {
    if (!Number.isInteger(capacityBytes) || capacityBytes < 0) {
      throw new Error(`VramCacheSimulator: capacityBytes must be a non-negative integer, got ${capacityBytes}`);
    }
    this.capacityBytes = capacityBytes;
    this.pinned = new Set(pinned.keys());
    let pinnedBytes = 0;
    for (const b of pinned.values()) pinnedBytes += b;
    this.pinnedBytes = pinnedBytes;
    this.hotSetFits = pinnedBytes <= capacityBytes;
    this.routedCapacityBytes = Math.max(0, capacityBytes - pinnedBytes);
  }

  get occupancyBytes(): number {
    return this.pinnedBytes + this.lruBytes;
  }

  /** Serve one weight read. Returns true on a cache hit. */
  read(ev: WeightReadEvent): boolean {
    this.reads++;
    // Pinned: resident iff the hot set fits; otherwise every read fetches.
    if (this.pinned.has(ev.key)) {
      if (this.hotSetFits) {
        this.cacheBytes += ev.bytes;
        this.hits++;
        return true;
      }
      this.linkBytes += ev.bytes;
      this.misses++;
      return false;
    }
    // LRU: hit refreshes recency; miss fetches and inserts if it fits.
    const cached = this.lru.get(ev.key);
    if (cached !== undefined) {
      this.lru.delete(ev.key);
      this.lru.set(ev.key, cached);
      this.cacheBytes += ev.bytes;
      this.hits++;
      return true;
    }
    this.linkBytes += ev.bytes;
    this.misses++;
    if (ev.bytes > this.routedCapacityBytes) {
      this.neverCached.add(ev.key);
      return false;
    }
    while (this.lruBytes + ev.bytes > this.routedCapacityBytes) {
      const oldest = this.lru.keys().next();
      if (oldest.done) break;
      const oldestKey = oldest.value as string;
      this.lruBytes -= this.lru.get(oldestKey) as number;
      this.lru.delete(oldestKey);
      this.evictions++;
    }
    this.lru.set(ev.key, ev.bytes);
    this.lruBytes += ev.bytes;
    return false;
  }
}

export interface PhaseSummary {
  tokens: number;
  /** Weight bytes the compute path read (hot + routed; lookups excluded). */
  workingSetBytes: number;
  workingSetBytesPerToken: number;
  hotBytes: number;
  routedBytes: number;
  linkBytes: number;
  cacheBytes: number;
  linkBytesPerToken: number;
  cacheBytesPerToken: number;
  /** f for this phase. NaN when the phase read no weights. */
  f: number;
  /** Routed-read hit rate. NaN when the phase read no routed bytes. */
  routedHitRate: number;
  /** Lookup bytes (Engram rows etc.), split by source. */
  lookupBytes: number;
  lookupLinkBytes: number;
  lookupCacheBytes: number;
}

export interface TraceSummary {
  model: string;
  events: number;
  prefill: PhaseSummary;
  decode: PhaseSummary;
  /** Whole run (prefill + decode), f weighted by bytes. */
  totalWorkingSetBytes: number;
  totalLinkBytes: number;
  totalCacheBytes: number;
  /** f over the whole run. NaN when nothing was read. */
  f: number;
  routedHitRate: number;
  hotSetFits: boolean;
  routedCapacityBytes: number;
  neverCachedKeys: string[];
  evictions: number;
}

function emptyPhase(): PhaseSummary {
  return {
    tokens: 0,
    workingSetBytes: 0,
    workingSetBytesPerToken: 0,
    hotBytes: 0,
    routedBytes: 0,
    linkBytes: 0,
    cacheBytes: 0,
    linkBytesPerToken: 0,
    cacheBytesPerToken: 0,
    f: Number.NaN,
    routedHitRate: Number.NaN,
    lookupBytes: 0,
    lookupLinkBytes: 0,
    lookupCacheBytes: 0,
  };
}

function finishPhase(p: PhaseSummary, routedHits: number, routedReads: number): void {
  p.workingSetBytesPerToken = p.tokens > 0 ? p.workingSetBytes / p.tokens : 0;
  p.linkBytesPerToken = p.tokens > 0 ? p.linkBytes / p.tokens : 0;
  p.cacheBytesPerToken = p.tokens > 0 ? p.cacheBytes / p.tokens : 0;
  p.f = p.workingSetBytes > 0 ? p.linkBytes / p.workingSetBytes : Number.NaN;
  p.routedHitRate = routedReads > 0 ? routedHits / routedReads : Number.NaN;
}

/**
 * Run a per-token weight-read trace through a cache simulator and
 * summarise it. `events` must be in run order. The cache is used
 * as-is (pass a fresh simulator per run).
 */
export function summarizeTrace(model: string, events: WeightReadEvent[], cache: VramCacheSimulator): TraceSummary {
  const prefill = emptyPhase();
  const decode = emptyPhase();
  const prefillTokens = new Set<number>();
  const decodeTokens = new Set<number>();
  let routedHits = 0;
  let routedReads = 0;
  let prefillRoutedHits = 0;
  let prefillRoutedReads = 0;
  let decodeRoutedHits = 0;
  let decodeRoutedReads = 0;
  for (const ev of events) {
    const hit = cache.read(ev);
    const p = ev.phase === "prefill" ? prefill : decode;
    if (ev.phase === "prefill") prefillTokens.add(ev.token);
    else decodeTokens.add(ev.token);
    if (ev.kind === "lookup") {
      p.lookupBytes += ev.bytes;
      if (hit) p.lookupCacheBytes += ev.bytes;
      else p.lookupLinkBytes += ev.bytes;
      continue;
    }
    p.workingSetBytes += ev.bytes;
    if (ev.kind === "hot") p.hotBytes += ev.bytes;
    else p.routedBytes += ev.bytes;
    if (hit) p.cacheBytes += ev.bytes;
    else p.linkBytes += ev.bytes;
    if (ev.kind === "routed") {
      routedReads++;
      if (hit) routedHits++;
      if (ev.phase === "prefill") {
        prefillRoutedReads++;
        if (hit) prefillRoutedHits++;
      } else {
        decodeRoutedReads++;
        if (hit) decodeRoutedHits++;
      }
    }
  }
  prefill.tokens = prefillTokens.size;
  decode.tokens = decodeTokens.size;
  finishPhase(prefill, prefillRoutedHits, prefillRoutedReads);
  finishPhase(decode, decodeRoutedHits, decodeRoutedReads);
  const totalWorkingSetBytes = prefill.workingSetBytes + decode.workingSetBytes;
  const totalLinkBytes = prefill.linkBytes + decode.linkBytes;
  const totalCacheBytes = prefill.cacheBytes + decode.cacheBytes;
  return {
    model,
    events: events.length,
    prefill,
    decode,
    totalWorkingSetBytes,
    totalLinkBytes,
    totalCacheBytes,
    f: totalWorkingSetBytes > 0 ? totalLinkBytes / totalWorkingSetBytes : Number.NaN,
    routedHitRate: routedReads > 0 ? routedHits / routedReads : Number.NaN,
    hotSetFits: cache.hotSetFits,
    routedCapacityBytes: cache.routedCapacityBytes,
    neverCachedKeys: [...cache.neverCached].sort(),
    evictions: cache.evictions,
  };
}

// ---------------------------------------------------------------------------
// Working-set classification from a safetensors inventory
// ---------------------------------------------------------------------------

export interface DeepseekDemoShape {
  hiddenSize: number;
  numEncoderLayers: number;
  numDecoderLayers: number;
  numRoutedExperts: number;
  numExpertsPerTok: number;
  kvSourceLayerIds: number[];
  indexSourceLayerIds: number[];
  engramLayerIds: number[];
  /** compressRatios[layerId], 0 = no compression. */
  compressRatios: number[];
  engramMaxNgramSize: number;
  engramNHeads: number;
  engramHeadDim: number;
  headDim: number;
  indexTopk: number;
  slidingWindow: number;
  bytesPerParam: number;
}

export interface WorkingSetSplit {
  totalParams: number;
  totalBytes: number;
  /** Weight bytes read per token, by phase (hot + routed; lookups excluded). */
  prefillBytesPerToken: number;
  decodeBytesPerToken: number;
  prefillHotBytesPerToken: number;
  prefillRoutedBytesPerToken: number;
  decodeHotBytesPerToken: number;
  decodeRoutedBytesPerToken: number;
  /** f with a cold routed cache (hot pinned, every routed byte fetched). */
  prefillColdF: number;
  decodeColdF: number;
  /** Engram table-row lookup bytes per token (reported separately). */
  prefillLookupBytesPerToken: number;
  decodeLookupBytesPerToken: number;
  /** KV bytes read per decode token at steady state (window full, topk full). */
  decodeKvBytesPerTokenSteady: number;
  /** Bytes of one routed expert (gate+up+down), by backbone layer id. */
  expertBytesByLayer: Map<number, number>;
  /** Hot tensor keys + bytes read per token, by phase (cache keys). */
  prefillHot: { key: string; bytes: number }[];
  decodeHot: { key: string; bytes: number }[];
  /** Pinned set: every hot key with its bytes (for the simulator). */
  pinned: Map<string, number>;
}

function layerIdOf(name: string): number | null {
  const m = /^model\.layers\.(\d+)\./.exec(name);
  return m === null ? null : Number(m[1]);
}

function isExpertTensor(name: string): boolean {
  return name.includes(".mlp.experts.gate_up_proj") || name.includes(".mlp.experts.down_proj");
}

function isDsparkTensor(name: string): boolean {
  return name.includes(".dspark.");
}

/**
 * Classify the DeepSeek-V4.1 demo's working set from its file
 * inventory, per phase. Rules (each checked against the engine's
 * own accounting in the driver — see scripts/bench-virtual-bandwidth.ts):
 * - embed: 1 row per token, both phases.
 * - lm_head + final norm: full, decode only.
 * - per backbone layer: every tensor is hot except the fused
 *   expert tensors, of which only top-k experts run per token.
 * - compressor weights + indexer key weights (k_proj/k_norm):
 *   read once per prefill chunk, amortised over the prompt length;
 *   never in decode. (This is the one place the spec count and the
 *   runtime accounting differ: countDemoParams charges them per
 *   token, the engine charges them once — see the driver. The
 *   amortised figure is the actual per-token average for the run.)
 *   A decoder layer's indexer keys are never read in plain generate
 *   and are excluded from every phase. Indexer query weights
 *   (q_b_proj/weights_proj): per row, in the layer's own phase only.
 * - Engram module weights (wkv/q/k): per prefill row (encoder
 *   layers only); the table itself is a lookup (rows, not weights).
 * - DSpark stage tensors: not run in plain generate — excluded.
 */
export function classifyDeepseekDemo(
  inventory: TensorInventory,
  shape: DeepseekDemoShape,
  promptLen: number,
): WorkingSetSplit {
  if (!Number.isInteger(promptLen) || promptLen < 1) {
    throw new Error(`classifyDeepseekDemo: promptLen must be a positive integer, got ${promptLen}`);
  }
  const H = shape.hiddenSize;
  const bpp = shape.bytesPerParam;
  const nBackbone = shape.numEncoderLayers + shape.numDecoderLayers;
  let totalParams = 0;
  let totalBytes = 0;
  for (const t of inventory.values()) {
    totalParams += t.params;
    totalBytes += t.bytes;
  }
  const expertBytesByLayer = new Map<number, number>();
  const prefillHot: { key: string; bytes: number }[] = [];
  const decodeHot: { key: string; bytes: number }[] = [];
  const pinned = new Map<string, number>();
  // One-time-per-prefill weights, amortised over the prompt.
  let prefillOnceHotBytes = 0;
  let prefillLookupBytesPerToken = 0;

  for (const t of inventory.values()) {
    const li = layerIdOf(t.name);
    if (li !== null && li >= nBackbone) continue; // DSpark stage layer: not run in plain generate
    if (li !== null && isDsparkTensor(t.name)) continue;
    if (li === null) {
      if (t.name === "model.embed_tokens.weight") {
        // One row read per token; the cache unit is the whole table,
        // which is pinned (residency = full tensor bytes, reads = row bytes).
        const row = H * bpp;
        prefillHot.push({ key: t.name, bytes: row });
        decodeHot.push({ key: t.name, bytes: row });
        pinned.set(t.name, t.bytes);
      } else if (t.name === "lm_head.weight" || t.name === "model.norm.weight") {
        decodeHot.push({ key: t.name, bytes: t.bytes });
        pinned.set(t.name, t.bytes);
      } else if (t.name.startsWith("model.engram_tables.")) {
        // Lookup structure, not weights: handled per row below.
      } else {
        throw new Error(`classifyDeepseekDemo: unclassified top-level tensor ${t.name}`);
      }
      continue;
    }
    // Backbone layer tensor.
    if (isExpertTensor(t.name)) {
      const perExpert = t.bytes / shape.numRoutedExperts;
      expertBytesByLayer.set(li, (expertBytesByLayer.get(li) ?? 0) + perExpert);
      continue;
    }
    const isCompressor = t.name.includes(".self_attn.compressor.");
    const isIndexerKey = t.name.includes(".self_attn.indexer.k_proj") || t.name.includes(".self_attn.indexer.k_norm");
    const isIndexerQuery =
      t.name.includes(".self_attn.indexer.q_b_proj") || t.name.includes(".self_attn.indexer.weights_proj");
    const isEngramModule = t.name.includes(".engram.");
    const isEncoder = li < shape.numEncoderLayers;
    if (isCompressor || isIndexerKey) {
      // Once per prefill chunk, and only for layers that run in prefill
      // (encoder layers): the compressor runs once per chunk and the
      // indexer keys are built once per chunk, both inside the
      // compressLatent !== null branch. A decoder layer's indexer keys
      // are NEVER read in plain generate (decode passes no latents) —
      // dead weight in the file, excluded from every phase. In this
      // demo the only encoder layer with these tensors is layer 1,
      // which is the kv_source layer, so the rule is exact here.
      if (isEncoder) prefillOnceHotBytes += t.bytes;
      continue;
    }
    if (isEngramModule) {
      if (!isEncoder) throw new Error(`classifyDeepseekDemo: engram module on decoder layer ${li}`);
      prefillHot.push({ key: t.name, bytes: t.bytes });
      pinned.set(t.name, t.bytes);
      continue;
    }
    if (isIndexerQuery) {
      // Per row, in the layer's own phase only (layer 1 is encoder-only,
      // layer 2 decoder-only — the other phase never runs this layer).
      if (isEncoder) prefillHot.push({ key: t.name, bytes: t.bytes });
      else decodeHot.push({ key: t.name, bytes: t.bytes });
      pinned.set(t.name, t.bytes);
      continue;
    }
    // Ordinary hot weight: per row in its own phase.
    if (isEncoder) {
      prefillHot.push({ key: t.name, bytes: t.bytes });
      pinned.set(t.name, t.bytes);
    } else {
      decodeHot.push({ key: t.name, bytes: t.bytes });
      pinned.set(t.name, t.bytes);
    }
  }

  for (const li of shape.engramLayerIds) {
    if (li >= shape.numEncoderLayers) continue; // decode has no engram layers in this demo
    const nHashCols = (shape.engramMaxNgramSize - 1) * shape.engramNHeads;
    prefillLookupBytesPerToken += nHashCols * shape.engramHeadDim * bpp;
  }

  const sum = (xs: { bytes: number }[]): number => xs.reduce((a, x) => a + x.bytes, 0);
  const prefillHotPerToken = sum(prefillHot) + prefillOnceHotBytes / promptLen;
  const decodeHotPerToken = sum(decodeHot);
  let prefillRoutedPerToken = 0;
  for (let li = 0; li < shape.numEncoderLayers; li++) {
    prefillRoutedPerToken += shape.numExpertsPerTok * (expertBytesByLayer.get(li) ?? 0);
  }
  let decodeRoutedPerToken = 0;
  for (let li = shape.numEncoderLayers; li < nBackbone; li++) {
    decodeRoutedPerToken += shape.numExpertsPerTok * (expertBytesByLayer.get(li) ?? 0);
  }
  const prefillBytesPerToken = prefillHotPerToken + prefillRoutedPerToken;
  const decodeBytesPerToken = decodeHotPerToken + decodeRoutedPerToken;
  // Steady-state KV per decode token: full sliding window + top-k
  // compressed groups, for every decoder layer (Reuse layers read the
  // same top-k groups the index source selected).
  const windowBytes = shape.slidingWindow * shape.headDim * bpp;
  const compressedBytes = shape.indexTopk * shape.headDim * bpp;
  const decodeKvBytesPerTokenSteady = shape.numDecoderLayers * (windowBytes + compressedBytes);

  return {
    totalParams,
    totalBytes,
    prefillBytesPerToken,
    decodeBytesPerToken,
    prefillHotBytesPerToken: prefillHotPerToken,
    prefillRoutedBytesPerToken: prefillRoutedPerToken,
    decodeHotBytesPerToken: decodeHotPerToken,
    decodeRoutedBytesPerToken: decodeRoutedPerToken,
    prefillColdF: prefillBytesPerToken > 0 ? prefillRoutedPerToken / prefillBytesPerToken : Number.NaN,
    decodeColdF: decodeBytesPerToken > 0 ? decodeRoutedPerToken / decodeBytesPerToken : Number.NaN,
    prefillLookupBytesPerToken,
    decodeLookupBytesPerToken: 0,
    decodeKvBytesPerTokenSteady,
    expertBytesByLayer,
    prefillHot,
    decodeHot,
    pinned,
  };
}

export interface DenseShape {
  hiddenSize: number;
  numLayers: number;
  numKvHeads: number;
  headDim: number;
  bytesPerParam: number;
}

/**
 * Classify a dense decoder-only model (demo-100m): the working set
 * is the whole model per token — embed row + every layer + lm_head
 * + final norm. Everything is hot; there is no routed part, so f
 * is a placement question (resident: 0, cold: 1), not a mechanism
 * question. KV bytes per decode token grow with context length S:
 * K_tok(S) = 2 * kvHeads * headDim * bytesPerParam * layers * S.
 */
export function classifyDense(
  inventory: TensorInventory,
  shape: DenseShape,
): {
  totalParams: number;
  totalBytes: number;
  bytesPerToken: number;
  hotBytesPerToken: number;
  routedBytesPerToken: number;
  hot: { key: string; bytes: number }[];
  pinned: Map<string, number>;
  kvBytesPerTokenAt: (contextLen: number) => number;
} {
  const H = shape.hiddenSize;
  const bpp = shape.bytesPerParam;
  let totalParams = 0;
  let totalBytes = 0;
  const hot: { key: string; bytes: number }[] = [];
  const pinned = new Map<string, number>();
  for (const t of inventory.values()) {
    totalParams += t.params;
    totalBytes += t.bytes;
    if (t.name === "model.embed_tokens.weight") {
      // One row read per token; the cache unit is the whole table,
      // which is pinned (residency = full tensor bytes, reads = row bytes).
      const row = H * bpp;
      hot.push({ key: t.name, bytes: row });
      pinned.set(t.name, t.bytes);
    } else {
      hot.push({ key: t.name, bytes: t.bytes });
      pinned.set(t.name, t.bytes);
    }
  }
  const bytesPerToken = hot.reduce((a, x) => a + x.bytes, 0);
  return {
    totalParams,
    totalBytes,
    bytesPerToken,
    hotBytesPerToken: bytesPerToken,
    routedBytesPerToken: 0,
    hot,
    pinned,
    kvBytesPerTokenAt: (contextLen: number) =>
      2 * shape.numKvHeads * shape.headDim * bpp * shape.numLayers * contextLen,
  };
}
