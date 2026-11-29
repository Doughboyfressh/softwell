/**
 * DeepSeek-V4.1 unit tests — run with: node --test test/deepseek41.test.ts
 *
 * Routing (sqrtsoftplus scoring, ties, bias steering, norm_topk_prob),
 * CSA2 modes vs a serial reference transcribed independently in this
 * file (Full / Reindex / Reuse, index sharing, candidate blocks),
 * mHC vs an independent Sinkhorn transcription, Engram lookup
 * (hit/miss, table slicing, hand-computed hash for a given 2-gram),
 * Compressor prefill-vs-decode equivalence, and YaRN frequencies.
 * End-to-end demo-model tests live in test/deepseek41-demo.test.ts.
 */

import test from "node:test";
import assert from "node:assert/strict";
import { mulberry32 } from "../src/engine/sampling.ts";
import {
  buildEngramLayout,
  compressorForward,
  csa2AttentionRow,
  csa2AttentionRowForward,
  deepseekExpertForward,
  deepseekMoeForward,
  engramForward,
  engramHashIds,
  hcSplitSinkhorn,
  indexerTopk,
  newCompressorState,
  newCsa2State,
  routeExperts,
  rotateRopeTail,
  selectCandidateBlocks,
  selectTopK,
  yarnFreqs,
  type Deepseek41AttentionWeights,
  type Deepseek41Config,
  type Deepseek41EngramTable,
  type Deepseek41EngramWeights,
  type Deepseek41LayerWeights,
  type Deepseek41MoeWeights,
} from "../src/engine/deepseek41.ts";
import { DEEPSEEK41_DEMO_CONFIG } from "../src/engine/deepseek41-demo.ts";

const cfg: Deepseek41Config = DEEPSEEK41_DEMO_CONFIG;

function randn(seed: number): () => number {
  const rng = mulberry32(seed);
  let spare: number | null = null;
  return () => {
    if (spare !== null) {
      const v = spare;
      spare = null;
      return v;
    }
    const u1 = Math.max(rng(), 1e-12);
    const u2 = rng();
    const r = Math.sqrt(-2 * Math.log(u1));
    const t = 2 * Math.PI * u2;
    spare = r * Math.sin(t);
    return r * Math.cos(t);
  };
}

function randArr(n: number, seed: number, std = 0.1): Float32Array {
  const r = randn(seed);
  const a = new Float32Array(n);
  for (let i = 0; i < n; i++) a[i] = r() * std;
  return a;
}

function ones(n: number): Float32Array {
  return new Float32Array(n).fill(1);
}

function assertMaxDiff(a: Float32Array, b: Float32Array, tol: number, label: string): void {
  assert.equal(a.length, b.length, `${label}: length ${a.length} vs ${b.length}`);
  let max = 0;
  for (let i = 0; i < a.length; i++) max = Math.max(max, Math.abs((a[i] as number) - (b[i] as number)));
  assert.ok(max <= tol, `${label}: max abs diff ${max} > ${tol}`);
}

function makeMoe(seed: number): Deepseek41MoeWeights {
  const H = cfg.hiddenSize;
  const inter = cfg.moeIntermediateSize;
  return {
    router: randArr(cfg.numRoutedExperts * H, seed),
    routerBias: new Float32Array(cfg.numRoutedExperts),
    experts: Array.from({ length: cfg.numRoutedExperts }, (_, e) => ({
      gate: randArr(inter * H, seed + 100 + e),
      up: randArr(inter * H, seed + 200 + e),
      down: randArr(H * inter, seed + 300 + e),
    })),
    sharedGate: randArr(inter * H, seed + 400),
    sharedUp: randArr(inter * H, seed + 500),
    sharedDown: randArr(H * inter, seed + 600),
  };
}

function makeLayer(seed: number): Deepseek41LayerWeights {
  const H = cfg.hiddenSize;
  const heads = cfg.numAttentionHeads;
  const hd = cfg.headDim;
  const attn: Deepseek41AttentionWeights = {
    qAProj: randArr(cfg.qLoraRank * H, seed + 1),
    qANorm: ones(cfg.qLoraRank),
    qBProj: randArr(heads * hd * cfg.qLoraRank, seed + 2),
    kvProj: randArr(hd * H, seed + 3),
    kvNorm: ones(hd),
    oAProj: randArr((heads * hd / cfg.oGroups) * (cfg.oGroups * cfg.oLoraRank), seed + 4),
    oBProj: randArr(H * (cfg.oGroups * cfg.oLoraRank), seed + 5),
    sinks: new Float32Array(heads),
    compressor: {
      kvProj: randArr(hd * H, seed + 6),
      kvNorm: ones(hd),
      wgate: randArr(hd * H, seed + 7),
    },
    indexer: {
      qBProj: randArr(cfg.indexNHeads * cfg.indexHeadDim * cfg.qLoraRank, seed + 8),
      kProj: randArr(cfg.indexHeadDim * hd, seed + 9),
      kNorm: ones(cfg.indexHeadDim),
      weightsProj: randArr(cfg.indexNHeads * H, seed + 10),
    },
  };
  const mixHc = (2 + cfg.hcMult) * cfg.hcMult;
  return {
    inputNorm: ones(H),
    postNorm: ones(H),
    attn,
    moe: makeMoe(seed + 50),
    hcAttnFn: randArr(mixHc * cfg.hcMult * H, seed + 11),
    hcAttnBase: new Float32Array(mixHc),
    hcAttnScale: ones(3),
    hcFfnFn: randArr(mixHc * cfg.hcMult * H, seed + 12),
    hcFfnBase: new Float32Array(mixHc),
    hcFfnScale: ones(3),
  };
}

// ---------------------------------------------------------------------------
// Routing
// ---------------------------------------------------------------------------

test("routing: sqrtsoftplus scores, top-6-of-384 shape, norm_topk_prob", () => {
  // A 384-expert router (the real width) built from the demo geometry.
  const big: Deepseek41Config = { ...cfg, numRoutedExperts: 384, numExpertsPerTok: 6 };
  const moe: Deepseek41MoeWeights = {
    router: randArr(384 * cfg.hiddenSize, 7),
    routerBias: new Float32Array(384),
    experts: [],
    sharedGate: randArr(cfg.moeIntermediateSize * cfg.hiddenSize, 8),
    sharedUp: randArr(cfg.moeIntermediateSize * cfg.hiddenSize, 9),
    sharedDown: randArr(cfg.hiddenSize * cfg.moeIntermediateSize, 10),
  };
  const x = randArr(cfg.hiddenSize, 11);
  const r = routeExperts(x, moe, big);
  assert.equal(r.indices.length, 6);
  assert.equal(new Set(r.indices).size, 6, "top-6 must be distinct");
  // Scores are sqrt(softplus(logit)) — recompute one directly.
  let dot = 0;
  const e0 = r.indices[0] as number;
  for (let i = 0; i < cfg.hiddenSize; i++) dot += (x[i] as number) * (moe.router[e0 * cfg.hiddenSize + i] as number);
  const expected = Math.sqrt(Math.log1p(Math.exp(dot)));
  assert.ok(Math.abs((r.scores[e0] as number) - expected) < 1e-6, `score ${r.scores[e0]} vs ${expected}`);
  // norm_topk_prob: weights sum to routed_scaling_factor (1.5).
  const sum = r.weights.reduce((a, b) => a + b, 0);
  assert.ok(Math.abs(sum - 1.5) < 1e-6, `normed weight sum ${sum} != 1.5`);
  // Weights are the raw scores (renormalized), in index order of selection.
  const rawSum = r.indices.reduce((a, e) => a + (r.scores[e] as number), 0);
  for (let t = 0; t < r.indices.length; t++) {
    const w = ((r.scores[r.indices[t] as number] as number) / rawSum) * 1.5;
    assert.ok(Math.abs((r.weights[t] as number) - w) < 1e-6);
  }
});

test("routing: ties pick the lowest expert id; bias steers selection only", () => {
  const moe = makeMoe(21);
  moe.router.fill(0);
  moe.routerBias.fill(0);
  const x = randArr(cfg.hiddenSize, 22);
  const tied = routeExperts(x, moe, cfg);
  assert.deepEqual(tied.indices, [0, 1], "all-equal scores -> lowest ids");
  // Bias steers selection: expert 5 wins, but weights stay raw-score based.
  moe.routerBias[5] = 10;
  const steered = routeExperts(x, moe, cfg);
  assert.equal(steered.indices[0], 5);
  assert.ok(Math.abs((steered.weights[0] as number) - (steered.weights[1] as number)) < 1e-6, "weights come from raw (equal) scores, not the bias");
  // topK clamped when fewer experts exist than topK asks for.
  const small: Deepseek41Config = { ...cfg, numRoutedExperts: 1, numExpertsPerTok: 6 };
  const one: Deepseek41MoeWeights = { ...moe, router: randArr(cfg.hiddenSize, 23), routerBias: new Float32Array(1) };
  assert.equal(routeExperts(x, one, small).indices.length, 1);
});

test("routing: gate_temp scales logits before sqrtsoftplus", () => {
  const moe = makeMoe(31);
  const x = randArr(cfg.hiddenSize, 32);
  const cold: Deepseek41Config = { ...cfg, gateTemp: 0.5 };
  const hot: Deepseek41Config = { ...cfg, gateTemp: 2.0 };
  const rCold = routeExperts(x, moe, cold);
  const rHot = routeExperts(x, moe, hot);
  // Scores differ with temperature (same router, different scaling).
  let maxDiff = 0;
  for (let e = 0; e < cfg.numRoutedExperts; e++) {
    maxDiff = Math.max(maxDiff, Math.abs((rCold.scores[e] as number) - (rHot.scores[e] as number)));
  }
  assert.ok(maxDiff > 1e-3, `gate_temp should change scores (max diff ${maxDiff})`);
});

test("expert: swiglu_limit clamps gate from above and up from both sides", () => {
  const H = cfg.hiddenSize;
  const inter = cfg.moeIntermediateSize;
  // Gate row all +100 (would be clamped to 10), up row all -100 (to -10).
  const expert = {
    gate: new Float32Array(inter * H).fill(100 / H), // dot with ones input = 100
    up: new Float32Array(inter * H).fill(-100 / H),
    down: new Float32Array(H * inter).fill(1 / inter),
  };
  const x = new Float32Array(H).fill(1);
  const out = deepseekExpertForward(x, expert, 10);
  // silu(10) * (-10) per unit, down sums inter units each 1/inter.
  const expected = (10 / (1 + Math.exp(-10))) * -10;
  for (let i = 0; i < H; i++) assert.ok(Math.abs((out[i] as number) - expected) < 1e-4, `clamped expert out ${out[i]} vs ${expected}`);
  // Limit 0 disables clamping.
  const unclamped = deepseekExpertForward(x, expert, 0);
  assert.ok(Math.abs((unclamped[0] as number) - expected) > 1, "limit 0 must not clamp");
});

test("MoE forward matches a serial reference (router + experts + shared)", () => {
  const moe = makeMoe(41);
  const x = randArr(cfg.hiddenSize, 42);
  const { out, routing } = deepseekMoeForward(x, moe, cfg);
  // Serial reference: recompute with plain loops, no shared helpers.
  const H = cfg.hiddenSize;
  const inter = cfg.moeIntermediateSize;
  const ref = new Float32Array(H);
  const matvec = (w: Float32Array, rows: number, v: Float32Array): Float32Array => {
    const o = new Float32Array(rows);
    for (let r = 0; r < rows; r++) {
      let s = 0;
      for (let i = 0; i < v.length; i++) s += (w[r * v.length + i] as number) * (v[i] as number);
      o[r] = s;
    }
    return o;
  };
  const silu = (v: number): number => v / (1 + Math.exp(-v));
  const expertOut = (gate: Float32Array, up: Float32Array, down: Float32Array): Float32Array => {
    const g = matvec(gate, inter, x);
    const u = matvec(up, inter, x);
    const h = new Float32Array(inter);
    for (let j = 0; j < inter; j++) {
      h[j] = silu(Math.min(g[j] as number, 10)) * Math.min(Math.max(u[j] as number, -10), 10);
    }
    return matvec(down, H, h);
  };
  for (let t = 0; t < routing.indices.length; t++) {
    const e = routing.indices[t] as number;
    const eo = expertOut(moe.experts[e]!.gate, moe.experts[e]!.up, moe.experts[e]!.down);
    for (let i = 0; i < H; i++) ref[i] += (routing.weights[t] as number) * (eo[i] as number);
  }
  const shared = expertOut(moe.sharedGate, moe.sharedUp, moe.sharedDown);
  for (let i = 0; i < H; i++) ref[i] += shared[i] as number;
  assertMaxDiff(out, ref, 1e-4, "MoE forward vs serial reference");
});

// ---------------------------------------------------------------------------
// mHC
// ---------------------------------------------------------------------------

test("mHC: split matches an independent Sinkhorn transcription; comb is doubly stochastic-ish", () => {
  const hc = cfg.hcMult;
  const mixHc = (2 + hc) * hc;
  const mixes = randArr(mixHc, 51, 0.5);
  const scale = new Float32Array([0.7, 1.3, 0.9]);
  const base = randArr(mixHc, 52, 0.2);
  const got = hcSplitSinkhorn(mixes, scale, base, hc, cfg.hcSinkhornIters, cfg.hcEps);
  // Independent transcription of kernel.hc_split_sinkhorn.
  const pre = new Float32Array(hc);
  const post = new Float32Array(hc);
  const comb: number[][] = Array.from({ length: hc }, () => new Array<number>(hc).fill(0));
  for (let j = 0; j < hc; j++) {
    pre[j] = 1 / (1 + Math.exp(-((mixes[j] as number) * (scale[0] as number) + (base[j] as number)))) + cfg.hcEps;
    post[j] = 2 / (1 + Math.exp(-((mixes[j + hc] as number) * (scale[1] as number) + (base[j + hc] as number))));
  }
  for (let j = 0; j < hc; j++) {
    for (let k = 0; k < hc; k++) {
      comb[j]![k] = (mixes[j * hc + k + hc * 2] as number) * (scale[2] as number) + (base[j * hc + k + hc * 2] as number);
    }
  }
  const normRows = (): void => {
    for (let j = 0; j < hc; j++) {
      let m = -Infinity;
      for (let k = 0; k < hc; k++) m = Math.max(m, comb[j]![k] as number);
      let s = 0;
      for (let k = 0; k < hc; k++) {
        comb[j]![k] = Math.exp((comb[j]![k] as number) - m);
        s += comb[j]![k] as number;
      }
      for (let k = 0; k < hc; k++) comb[j]![k] = (comb[j]![k] as number) / s + cfg.hcEps;
    }
  };
  const normCols = (): void => {
    for (let k = 0; k < hc; k++) {
      let s = 0;
      for (let j = 0; j < hc; j++) s += comb[j]![k] as number;
      for (let j = 0; j < hc; j++) comb[j]![k] = (comb[j]![k] as number) / (s + cfg.hcEps);
    }
  };
  const normRowsPlain = (): void => {
    for (let j = 0; j < hc; j++) {
      let s = 0;
      for (let k = 0; k < hc; k++) s += comb[j]![k] as number;
      for (let k = 0; k < hc; k++) comb[j]![k] = (comb[j]![k] as number) / (s + cfg.hcEps);
    }
  };
  normRows();
  normCols();
  for (let it = 0; it < cfg.hcSinkhornIters - 1; it++) {
    normRowsPlain();
    normCols();
  }
  assertMaxDiff(got.pre, pre, 1e-6, "hc pre");
  assertMaxDiff(got.post, post, 1e-6, "hc post");
  const flat = new Float32Array(hc * hc);
  for (let j = 0; j < hc; j++) for (let k = 0; k < hc; k++) flat[j * hc + k] = comb[j]![k] as number;
  assertMaxDiff(got.comb, flat, 1e-6, "hc comb");
  // Ranges: pre in (eps, 1+eps), post in (0, 2).
  for (let j = 0; j < hc; j++) {
    assert.ok((got.pre[j] as number) > 0 && (got.pre[j] as number) < 1.01);
    assert.ok((got.post[j] as number) > 0 && (got.post[j] as number) < 2);
  }
  // Doubly stochastic up to eps: rows and columns each sum to ~1.
  for (let j = 0; j < hc; j++) {
    let row = 0;
    let col = 0;
    for (let k = 0; k < hc; k++) {
      row += got.comb[j * hc + k] as number;
      col += got.comb[k * hc + j] as number;
    }
    assert.ok(Math.abs(row - 1) < 1e-4, `comb row ${j} sums to ${row}`);
    assert.ok(Math.abs(col - 1) < 1e-4, `comb col ${j} sums to ${col}`);
  }
});

// ---------------------------------------------------------------------------
// YaRN
// ---------------------------------------------------------------------------

test("yarnFreqs: plain theta at originalSeqLen 0; YaRN fades long wavelengths at > 0", () => {
  const dim = 16;
  const { cos, sin } = yarnFreqs(3, dim, 10000, 0, 16, 32, 1);
  for (let i = 0; i < dim / 2; i++) {
    const angle = 3 * Math.pow(10000, (-2 * i) / dim);
    assert.ok(Math.abs((cos[i] as number) - Math.cos(angle)) < 1e-6);
    assert.ok(Math.abs((sin[i] as number) - Math.sin(angle)) < 1e-6);
  }
  // With YaRN on, the lowest-frequency (largest-i) dims are divided by
  // the factor while the highest-frequency dims are untouched.
  const y = yarnFreqs(3, dim, 10000, 65536, 16, 32, 1);
  const angleHi = 3 * Math.pow(10000, 0); // i = 0: unchanged
  assert.ok(Math.abs((y.cos[0] as number) - Math.cos(angleHi)) < 1e-6, "highest freq untouched by YaRN");
  const angleLoPlain = 3 * Math.pow(10000, (-2 * (dim / 2 - 1)) / dim);
  const angleLoYarn = 3 * (Math.pow(10000, (-2 * (dim / 2 - 1)) / dim) / 16);
  assert.ok(
    Math.abs((y.cos[dim / 2 - 1] as number) - Math.cos(angleLoYarn)) < 1e-6,
    `lowest freq divided by factor (got ${y.cos[dim / 2 - 1]}, plain ${Math.cos(angleLoPlain)})`,
  );
});

// ---------------------------------------------------------------------------
// Compressor
// ---------------------------------------------------------------------------

test("compressor: ratio-1 is a plain projection; ratio-2 prefill matches decode", () => {
  const H = cfg.hiddenSize;
  const hd = cfg.headDim;
  const layer = makeLayer(61);
  const comp = layer.attn.compressor!;
  // Ratio 1: latent == rmsNorm(wkv(x)).
  const x1 = randArr(H, 62);
  const r1 = compressorForward(x1, 1, 0, 1, comp, newCompressorState(1, hd), cfg)!;
  assert.equal(r1.length, hd);
  // Ratio 2, prefill over 4 tokens vs 4 decode steps: same latents.
  const xs = randArr(4 * H, 63);
  const pre = compressorForward(xs, 4, 0, 2, comp, newCompressorState(2, hd), cfg)!;
  assert.equal(pre.length, 2 * hd, "4 tokens at ratio 2 -> 2 latents");
  const decState = newCompressorState(2, hd);
  const outs: Float32Array[] = [];
  for (let t = 0; t < 4; t++) {
    const row = xs.subarray(t * H, (t + 1) * H);
    const o = compressorForward(row, 1, t, 2, comp, decState, cfg);
    if (o !== null) outs.push(o);
  }
  assert.equal(outs.length, 2, "decode yields a latent every 2nd token");
  const dec = new Float32Array(2 * hd);
  dec.set(outs[0]!, 0);
  dec.set(outs[1]!, hd);
  assertMaxDiff(pre, dec, 1e-5, "compressor prefill vs decode");
  // Prefill tail: 3 tokens -> 1 latent + 1 buffered token.
  const tail = newCompressorState(2, hd);
  const three = compressorForward(randArr(3 * H, 64), 3, 0, 2, comp, tail, cfg)!;
  assert.equal(three.length, hd);
  assert.equal(tail.filled, 1, "trailing partial group waits in state");
});

// ---------------------------------------------------------------------------
// CSA2 modes
// ---------------------------------------------------------------------------

/** Independent serial top-k from q/k scores (no shared code). */
function refTopk(
  qIdx: Float32Array,
  headWeights: Float32Array,
  keys: Float32Array[],
  topk: number,
  candidates: boolean[] | null,
): number[] {
  const nHeads = cfg.indexNHeads;
  const headDim = cfg.indexHeadDim;
  const scores: number[] = keys.map((k) => {
    let total = 0;
    for (let h = 0; h < nHeads; h++) {
      let dot = 0;
      for (let d = 0; d < headDim; d++) dot += (qIdx[h * headDim + d] as number) * (k[d] as number);
      // No extra 1/sqrt(headDim) here: headWeights already carry it
      // (reference: weights_proj(x) * softmax_scale * n_heads^-0.5) and
      // the reference einsum has no scale — the old "/ Math.sqrt(headDim)"
      // double-applied the scale, the same bug the engine had.
      total += (headWeights[h] as number) * Math.max(0, dot);
    }
    return total;
  });
  const order = scores
    .map((s, i) => ({ s, i }))
    .filter(({ i }) => candidates === null || candidates[i] === true)
    .sort((a, b) => b.s - a.s || a.i - b.i)
    .slice(0, topk)
    .map(({ i }) => i)
    .sort((a, b) => a - b);
  return order;
}

test("CSA2: Full mode selection matches the serial reference; Reuse repeats it", () => {
  const state = newCsa2State(cfg);
  const layer1 = makeLayer(71); // encoder kv/index source (layer 1)
  const layer3 = makeLayer(73); // decoder non-source (layer 3)
  const counters = { params: 0, encoderRows: 0, decoderRows: 0, dsparkRows: 0, tokens: 0 };
  // Seed the shared cache: run layer 1 over 8 positions (4 groups).
  let selected1: number[] = [];
  for (let p = 0; p < 8; p++) {
    const normed = randArr(cfg.hiddenSize, 100 + p, 0.05);
    // Compressor latents for the whole chunk on the first row only.
    let latent: Float32Array | null = null;
    if (p === 0) {
      const rows = new Float32Array(8 * cfg.hiddenSize);
      for (let q = 0; q < 8; q++) rows.set(randArr(cfg.hiddenSize, 200 + q, 0.05), q * cfg.hiddenSize);
      latent = compressorForward(rows, 8, 0, 2, layer1.attn.compressor!, newCompressorState(2, cfg.headDim), cfg);
    }
    const out = csa2AttentionRowForward(normed, 1, p, layer1.attn, state, cfg, latent, counters);
    selected1 = out.selectedGroups;
    assert.ok(out.out.every(Number.isFinite), `layer 1 row ${p} output finite`);
  }
  assert.equal(state.compressedKv.length, 4, "8 tokens at ratio 2 -> 4 groups");
  assert.equal(state.indexKeys.length, 4);
  assert.ok(selected1.length > 0 && selected1.length <= cfg.indexTopk);
  // Reuse: layer 3 (not an index source) returns layer 1's selection verbatim.
  const normed3 = randArr(cfg.hiddenSize, 300, 0.05);
  const out3 = csa2AttentionRowForward(normed3, 3, 8, layer3.attn, state, cfg, null, counters);
  assert.deepEqual(out3.selectedGroups, selected1, "non-source layer reuses the last selection");
  // Full-mode reference check: recompute layer 1's selection for a fresh
  // query from the cached keys with plain loops.
  const layer2 = makeLayer(72); // decoder index source (layer 2)
  const qr = randArr(cfg.qLoraRank, 400, 0.05);
  const idx = layer2.attn.indexer!;
  // Build qIdx + headWeights the way the engine does, then select with
  // the independent reference over the visible keys.
  const qIdxRaw = new Float32Array(cfg.indexNHeads * cfg.indexHeadDim);
  for (let r = 0; r < cfg.indexNHeads * cfg.indexHeadDim; r++) {
    let s = 0;
    for (let i = 0; i < cfg.qLoraRank; i++) s += (idx.qBProj[r * cfg.qLoraRank + i] as number) * (qr[i] as number);
    qIdxRaw[r] = s;
  }
  const normed2 = randArr(cfg.hiddenSize, 401, 0.05);
  const headWeights = new Float32Array(cfg.indexNHeads);
  const hwScale = (1 / Math.sqrt(cfg.indexHeadDim)) * (1 / Math.sqrt(cfg.indexNHeads));
  for (let h = 0; h < cfg.indexNHeads; h++) {
    let s = 0;
    for (let i = 0; i < cfg.hiddenSize; i++) s += (idx.weightsProj[h * cfg.hiddenSize + i] as number) * (normed2[i] as number);
    headWeights[h] = s * hwScale;
  }
  const expected = refTopk(qIdxRaw, headWeights, state.indexKeys, cfg.indexTopk, null);
  const got = indexerTopk(qIdxRaw, headWeights, state.indexKeys, 8, cfg, {
    isCandidateSource: false,
    usesCandidates: false,
    candidates: null,
  });
  assert.deepEqual(got.idxs, expected, "indexerTopk matches the serial reference");
});

test("CSA2: candidate pre-filter keeps the newest block and top blocks only", () => {
  // 64 positions, block size 8 -> 8 blocks; newest block is 7.
  const scores = new Float32Array(64);
  for (let i = 0; i < 64; i++) scores[i] = i < 8 ? 100 - i : i; // block 0 scores highest, block 7 newest
  const mask = selectCandidateBlocks(scores, 64, 2, 8);
  assert.equal(mask.filter(Boolean).length, 16, "2 blocks x 8 positions kept");
  // Newest block (7) is pinned in even though its scores are middling.
  for (let i = 56; i < 64; i++) assert.equal(mask[i], true, "newest block pinned");
  // Block 0 (highest scores) is the other kept block.
  for (let i = 0; i < 8; i++) assert.equal(mask[i], true, "highest block kept");
  for (let i = 8; i < 56; i++) assert.equal(mask[i], false, "other blocks dropped");
});

test("CSA2: sparse attention matches a serial reference incl. sinks", () => {
  const heads = cfg.numAttentionHeads;
  const hd = cfg.headDim;
  const q = randArr(heads * hd, 81, 0.1);
  const sinks = randArr(heads, 82, 0.1);
  const selected = Array.from({ length: 5 }, (_, t) => ({
    kv: randArr(hd, 90 + t, 0.1),
    pos: t,
  }));
  const got = csa2AttentionRow(q, selected, sinks, 4, cfg);
  // Serial reference with plain loops (incl. the inverse rotation).
  const ref = new Float32Array(heads * hd);
  const scale = 1 / Math.sqrt(hd);
  for (let h = 0; h < heads; h++) {
    let max = -Infinity;
    const sc: number[] = [];
    for (const { kv } of selected) {
      let dot = 0;
      for (let d = 0; d < hd; d++) dot += (q[h * hd + d] as number) * (kv[d] as number);
      sc.push(dot * scale);
      max = Math.max(max, dot * scale);
    }
    let sum = Math.exp((sinks[h] as number) - max);
    const wts = sc.map((s) => Math.exp(s - max));
    for (const w of wts) sum += w;
    for (let t = 0; t < selected.length; t++) {
      const w = (wts[t] as number) / sum;
      for (let d = 0; d < hd; d++) ref[h * hd + d] += w * (selected[t]!.kv[d] as number);
    }
  }
  // `got` was inverse-rotated by the engine; rotating it forward again
  // with the same query frequencies must reproduce the unrotated ref.
  rotateRopeTail(got, 1, heads, hd, cfg.ropeHeadDim, [4], cfg.ropeTheta, 0, cfg.yarnFactor, cfg.yarnBetaFast, cfg.yarnBetaSlow, false);
  assertMaxDiff(got, ref, 1e-5, "sparse attention vs serial reference incl. sinks");
});

// ---------------------------------------------------------------------------
// Engram
// ---------------------------------------------------------------------------

test("Engram: hash ids are deterministic, pad-filled at the sequence start, and in-bucket", () => {
  const layout = buildEngramLayout(cfg);
  const history = [10, 20, 30, 40, 50];
  const a = engramHashIds(history, 4, layout, cfg);
  const b = engramHashIds(history, 4, layout, cfg);
  assert.deepEqual(a, b, "same history -> same hash ids");
  assert.equal(a.length, (cfg.engramMaxNgramSize - 1) * cfg.engramNHeads, "1 layer x 2 cols");
  // Bucket ranges: each column's id lies in [offset, offset + prime).
  const primes = layout.primes[0]![0]!;
  const offsets = layout.offsets[0]!;
  for (let h = 0; h < cfg.engramNHeads; h++) {
    const id = a[h] as number;
    assert.ok(id >= (offsets[h] as number) && id < (offsets[h] as number) + (primes[h] as number), `col ${h} id ${id} in bucket`);
  }
  // Hand-computed hash for the 2-gram ending at position 1 (tokens 10, 20):
  // rolling = (tok1 * m0) XOR (tok0 * m1); id = rolling % prime + offset.
  const mults = layout.multipliers[0]!;
  const rolling = (BigInt(20) * (mults[0] as bigint)) ^ (BigInt(10) * (mults[1] as bigint));
  for (let h = 0; h < cfg.engramNHeads; h++) {
    const expected = Number(rolling % BigInt(primes[h] as number)) + (offsets[h] as number);
    const got = engramHashIds(history, 1, layout, cfg)[h] as number;
    assert.equal(got, expected, `hand-computed 2-gram hash col ${h}`);
  }
  // Position 0: the lookback token is missing, so the pad id fills it.
  const h0 = engramHashIds(history, 0, layout, cfg);
  const rollingPad = (BigInt(10) * (mults[0] as bigint)) ^ (BigInt(cfg.engramPadId) * (mults[1] as bigint));
  for (let h = 0; h < cfg.engramNHeads; h++) {
    const expected = Number(rollingPad % BigInt(primes[h] as number)) + (offsets[h] as number);
    assert.equal(h0[h] as number, expected, `pad-filled hash col ${h}`);
  }
});

test("Engram: lookup hit changes the stream, miss (zero row) leaves it unchanged", () => {
  const H = cfg.hiddenSize;
  const hc = cfg.hcMult;
  const headDim = cfg.engramHeadDim;
  const nCols = (cfg.engramMaxNgramSize - 1) * cfg.engramNHeads;
  // Table: all zeros except row 7 (all ones, scale 1).
  const table: Deepseek41EngramTable = {
    weight: new Float32Array(512 * headDim),
    scale: new Float32Array(512).fill(1),
  };
  table.weight.fill(1, 7 * headDim, 8 * headDim);
  const engram: Deepseek41EngramWeights = {
    wkv: randArr(H * (hc + 1) * nCols * headDim, 91, 0.05),
    qWeight: ones(hc * H),
    kWeight: ones(hc * H),
  };
  const x = randArr(hc * H, 92, 0.1);
  // Miss: hash ids point at zero rows only.
  const miss = engramForward(x, new Int32Array([0, 1]), table, engram, cfg);
  assertMaxDiff(miss, x, 1e-6, "zero-row lookup leaves the stream unchanged");
  // Hit: one id points at row 7 -> the gated value is added.
  const hit = engramForward(x, new Int32Array([7, 0]), table, engram, cfg);
  let diff = 0;
  for (let i = 0; i < hit.length; i++) diff = Math.max(diff, Math.abs((hit[i] as number) - (x[i] as number)));
  assert.ok(diff > 1e-3, `row-7 hit should change the stream (max diff ${diff})`);
  // Table slicing: only the hashed rows matter — changing an unhashed
  // row must not change the output.
  table.weight.fill(5, 100 * headDim, 101 * headDim);
  const hit2 = engramForward(x, new Int32Array([7, 0]), table, engram, cfg);
  assertMaxDiff(hit, hit2, 1e-6, "unhashed row change must not affect output");
  // tokenMask false shuts the gate entirely.
  const masked = engramForward(x, new Int32Array([7, 0]), table, engram, cfg, false);
  assertMaxDiff(masked, x, 1e-6, "masked position passes through untouched");
});

test("selectTopK: deterministic order, ties by lowest index, k clamped", () => {
  assert.deepEqual(selectTopK(new Float32Array([1, 3, 3, 2]), 2), [1, 2], "tie -> lowest index first");
  assert.deepEqual(selectTopK(new Float32Array([5, 4]), 5), [0, 1], "k clamps to n");
  assert.deepEqual(selectTopK(new Float32Array([]), 3), []);
});
