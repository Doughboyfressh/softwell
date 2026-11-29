/**
 * src/bench/deepseek41-trace.ts — instrumented DeepSeek-V4.1 demo
 * generation: records the router's per-layer expert choice per token
 * and optionally serves expert weights through an ExpertCache.
 *
 * Why a mirror instead of a hook: `src/engine/deepseek41.ts` exposes
 * no routing callback — `forwardBlockRow` calls `deepseekMoeForward`
 * internally and returns only the hidden stream. This module therefore
 * re-implements `forwardBlockRow` / `prefill` / `decodeStep` /
 * `generate` line-for-line from the engine (same exported primitives,
 * same argument order, same state mutations on the model's own
 * `state`), with exactly two differences:
 *   1. the MoE step calls the exported `routeExperts` + per-expert
 *      `deepseekExpertForward` instead of `deepseekMoeForward`, and
 *      records the chosen indices;
 *   2. when an `ExpertCache` is supplied, expert weights are read
 *      through it (miss = fetch from the backing store, hit =
 *      resident) instead of straight from `layer.moe.experts`.
 *
 * The mirror is validated, not trusted: `test/expert-cache.test.ts`
 * asserts byte-identical generated tokens AND identical
 * `model.accounting()` between this module (cache off) and the plain
 * `Deepseek41Model.generate`. Any drift between this file and the
 * engine fails that test. `deepseek41.ts` itself is NOT edited.
 *
 * The trace is the reuse protocol's raw material (VIRTUAL-BANDWIDTH
 * §0.3 / DEEPSEEK-V41 §0.7b): per-layer expert sets per token, from
 * which h(C), κ(C), persistence π, and reuse distances are computed.
 * The cache-driven run is the Step-3 before/after measurement: same
 * tokens, different bytes moved.
 */

import { rmsNorm } from "../engine/attention.ts";
import {
  compressorForward,
  csa2AttentionRowForward,
  Deepseek41Model,
  deepseekExpertForward,
  engramForward,
  engramHashIds,
  hcMixes,
  hcPost,
  hcPre,
  identityPreMix,
  newCompressorState,
  routeExperts,
  type Deepseek41ExpertWeights,
  type Deepseek41LayerWeights,
  type Deepseek41ModelWeights,
  type PhaseCounters,
} from "../engine/deepseek41.ts";
import { ExpertCache } from "../engine/expert-cache.ts";

export interface RoutingEvent {
  phase: "prefill" | "decode";
  /** Row index within the phase (prefill row, or decode step). */
  token: number;
  /** Absolute backbone layer id. */
  layer: number;
  /** Chosen expert ids, in the order `routeExperts` returned them. */
  experts: number[];
}

export interface TracedGenerateOptions {
  /** Per-layer LRU expert cache. Undefined = cache off (plain run). */
  cache?: ExpertCache;
  /** Called with every routing event, in run order. */
  onRouting?: (ev: RoutingEvent) => void;
  /** Called after prefill, before the first decode step (e.g. to reset the cache for a cold-decode run). */
  betweenPhases?: (model: Deepseek41Model) => void;
}

export interface TracedGenerateResult {
  tokens: number[];
  routing: RoutingEvent[];
}

/** Bytes of one expert's weights (gate + up + down, float32 in the demo). */
export function expertBytesOf(expert: Deepseek41ExpertWeights): number {
  return (expert.gate.length + expert.up.length + expert.down.length) * 4;
}

interface TracedBlockRowOut {
  xHc: Float32Array;
  ffnPre: Float32Array;
  attnInputMean: Float32Array;
}

/**
 * `forwardBlockRow` (deepseek41.ts) with the MoE step opened up:
 * routing is recorded and expert weights go through the cache.
 * Every other line is the engine's, in the same order.
 */
function forwardBlockRowTraced(
  xHc: Float32Array,
  preMix: Float32Array,
  layerId: number,
  position: number,
  layer: Deepseek41LayerWeights,
  state: Deepseek41Model["state"]["csa2"],
  cfg: Deepseek41Model["cfg"],
  compressLatent: Float32Array | null,
  counters: PhaseCounters,
  phase: "prefill" | "decode",
  token: number,
  cache: ExpertCache | undefined,
  onRouting: ((ev: RoutingEvent) => void) | undefined,
): TracedBlockRowOut {
  const dim = cfg.hiddenSize;
  const hc = cfg.hcMult;
  // Attention sub-block.
  const attnMix = hcMixes(xHc, layer.hcAttnFn, layer.hcAttnScale, layer.hcAttnBase, cfg);
  counters.params += layer.hcAttnFn.length + layer.hcAttnBase.length + layer.hcAttnScale.length;
  counters.params += layer.inputNorm.length + layer.postNorm.length;
  const attnIn = hcPre(xHc, preMix, cfg);
  const attnInputMean = new Float32Array(dim);
  for (let c = 0; c < hc; c++) {
    for (let i = 0; i < dim; i++) attnInputMean[i] += (xHc[c * dim + i] as number) / hc;
  }
  const normedAttn = rmsNorm(attnIn, layer.inputNorm, cfg.rmsNormEps);
  const attnOut = csa2AttentionRowForward(normedAttn, layerId, position, layer.attn, state, cfg, compressLatent, counters);
  let x = hcPost(attnOut.out, xHc, attnMix.post, attnMix.comb, cfg);
  // FFN sub-block (uses attn_pre for its input collapse).
  const ffnMix = hcMixes(x, layer.hcFfnFn, layer.hcFfnScale, layer.hcFfnBase, cfg);
  counters.params += layer.hcFfnFn.length + layer.hcFfnBase.length + layer.hcFfnScale.length;
  const ffnIn = hcPre(x, attnMix.pre, cfg);
  const normedFfn = rmsNorm(ffnIn, layer.postNorm, cfg.rmsNormEps);
  // MoE, opened up: route, record, serve experts through the cache.
  // This is `deepseekMoeForward` with the expert reads intercepted.
  const routing = routeExperts(normedFfn, layer.moe, cfg);
  onRouting?.({ phase, token, layer: layerId, experts: [...routing.indices] });
  const moeOut = new Float32Array(dim);
  const expertWeights: Deepseek41ExpertWeights[] =
    cache === undefined
      ? routing.indices.map((e) => layer.moe.experts[e] as Deepseek41ExpertWeights)
      : cache.accessMany(layerId, routing.indices, (e) => layer.moe.experts[e] as Deepseek41ExpertWeights)
          .values;
  for (let t = 0; t < routing.indices.length; t++) {
    const expertOut = deepseekExpertForward(normedFfn, expertWeights[t] as Deepseek41ExpertWeights, cfg.swigluLimit);
    const w = routing.weights[t] as number;
    for (let i = 0; i < dim; i++) moeOut[i] += w * (expertOut[i] as number);
  }
  const shared: Deepseek41ExpertWeights = {
    gate: layer.moe.sharedGate,
    up: layer.moe.sharedUp,
    down: layer.moe.sharedDown,
  };
  const sharedOut = deepseekExpertForward(normedFfn, shared, cfg.swigluLimit);
  for (let i = 0; i < dim; i++) moeOut[i] += sharedOut[i] as number;
  counters.params +=
    layer.moe.router.length +
    layer.moe.routerBias.length +
    routing.indices.reduce(
      (n, e) =>
        n +
        (layer.moe.experts[e] as Deepseek41ExpertWeights).gate.length +
        (layer.moe.experts[e] as Deepseek41ExpertWeights).up.length +
        (layer.moe.experts[e] as Deepseek41ExpertWeights).down.length,
      0,
    ) +
    layer.moe.sharedGate.length +
    layer.moe.sharedUp.length +
    layer.moe.sharedDown.length;
  x = hcPost(moeOut, x, ffnMix.post, ffnMix.comb, cfg);
  return { xHc: x, ffnPre: ffnMix.pre, attnInputMean };
}

/** `Deepseek41Model.prefill`, traced (same state mutations). */
export function prefillTraced(
  model: Deepseek41Model,
  promptIds: number[],
  opts: TracedGenerateOptions,
): number {
  const cfg = model.cfg;
  const st = model.state;
  if (promptIds.length === 0) throw new Error("prefill: empty prompt");
  st.promptLen = promptIds.length;
  st.prefill.tokens += promptIds.length;
  st.prefill.params += promptIds.length * cfg.hiddenSize; // embed rows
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
        layer.attn.compressor.kvProj.length +
        layer.attn.compressor.kvNorm.length +
        (layer.attn.compressor.wgate?.length ?? 0);
    }
    const nextStreams: Float32Array[] = [];
    const nextPreMixes: Float32Array[] = [];
    for (let p = 0; p < promptIds.length; p++) {
      let xHc = streams[p] as Float32Array;
      if (layer.engram !== undefined && cfg.engramLayerIds.includes(li)) {
        const table = model.weights.engramTables.get(li);
        if (table === undefined) throw new Error(`prefill: engram table missing for layer ${li}`);
        const hashIds = engramHashIds(st.tokenHistory, p, st.engramLayout, cfg);
        const li2 = st.engramLayout.layerIds.indexOf(li);
        const cols = (cfg.engramMaxNgramSize - 1) * cfg.engramNHeads;
        const layerHashes = hashIds.subarray(li2 * cols, (li2 + 1) * cols);
        xHc = engramForward(xHc, layerHashes, table, layer.engram, cfg);
        st.prefill.params += layer.engram.wkv.length + layer.engram.qWeight.length + layer.engram.kWeight.length;
      }
      const out = forwardBlockRowTraced(
        xHc,
        preMixes[p] as Float32Array,
        li,
        p,
        layer,
        st.csa2,
        cfg,
        p === 0 ? latents : null,
        st.prefill,
        "prefill",
        p,
        opts.cache,
        opts.onRouting,
      );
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

/** `Deepseek41Model.decodeStep`, traced (same state mutations). */
export function decodeStepTraced(
  model: Deepseek41Model,
  tokenId: number,
  step: number,
  opts: TracedGenerateOptions,
  counters?: PhaseCounters,
): { nextToken: number; logits: Float32Array } {
  const cfg = model.cfg;
  const st = model.state;
  const ctr = counters ?? st.decode;
  const pos = st.position;
  ctr.tokens++;
  ctr.params += cfg.hiddenSize; // embed row
  st.tokenHistory.push(tokenId);
  let xHc = model.embedTokenHc(tokenId);
  let preMix = identityPreMix(cfg);
  for (let di = 0; di < cfg.numDecoderLayers; di++) {
    const li = cfg.numEncoderLayers + di;
    const layer = model.weights.decoderLayers[di] as Deepseek41LayerWeights;
    const out = forwardBlockRowTraced(xHc, preMix, li, pos, layer, st.csa2, cfg, null, ctr, "decode", step, opts.cache, opts.onRouting);
    ctr.decoderRows++;
    if (di === cfg.numDecoderLayers - 1) st.lastAttnInputMean = out.attnInputMean;
    xHc = out.xHc;
    preMix = out.ffnPre;
  }
  ctr.params += model.weights.lmHead.length + model.weights.finalNorm.length;
  const logits = model.logitsFromDecoder(xHc, preMix);
  st.position = pos + 1;
  return { nextToken: Deepseek41Model.argmax(logits), logits };
}

/**
 * `Deepseek41Model.generate`, traced. Returns generated ids (excluding
 * the prompt) plus the full routing trace. The model must be fresh
 * (new state); a used model keeps its state and the trace continues
 * from wherever the state is.
 */
export function generateTraced(
  model: Deepseek41Model,
  promptIds: number[],
  maxTokens: number,
  eosId: number | undefined,
  opts: TracedGenerateOptions = {},
): TracedGenerateResult {
  const routing: RoutingEvent[] = [];
  const onRouting = (ev: RoutingEvent): void => {
    routing.push(ev);
    opts.onRouting?.(ev);
  };
  const inner: TracedGenerateOptions = { ...opts, onRouting };
  const lastPrompt = prefillTraced(model, promptIds, inner);
  opts.betweenPhases?.(model);
  const out: number[] = [];
  let input = lastPrompt;
  for (let i = 0; i < maxTokens; i++) {
    const { nextToken } = decodeStepTraced(model, input, i, inner);
    out.push(nextToken);
    if (eosId !== undefined && nextToken === eosId) break;
    input = nextToken;
  }
  return { tokens: out, routing };
}

/** Per-expert fetch bytes for a demo model, from its loaded weights. */
export function demoExpertBytes(weights: Deepseek41ModelWeights): number {
  const expert = weights.encoderLayers[0]?.moe.experts[0];
  if (expert === undefined) throw new Error("demoExpertBytes: no experts in encoder layer 0");
  return expertBytesOf(expert);
}
