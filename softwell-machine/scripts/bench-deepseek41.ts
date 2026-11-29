/**
 * DeepSeek-V4.1 bench — run with: node scripts/bench-deepseek41.ts
 *
 * Per-module microbench on the demo model (models/deepseek41-demo),
 * interleaved medians like scripts/profile-forward.ts (host load drift
 * cancels in the ratios), plus end-to-end greedy generation tok/s.
 * Writes deepseek41-bench.json in the repo root.
 *
 * Modules: CED encoder layer row, decoder layer row, CSA2 per mode
 * (Full / Reindex / Reuse), mHC mixes, Engram lookup (hash + table),
 * MoE routing + one expert. Conditions are stated in the output file:
 * single run, shared host, FP32 reference path — treat the numbers as
 * a smoke signal for the module cost split, not a benchmark.
 */
import * as fs from "node:fs";
import * as path from "node:path";
import { fileURLToPath } from "node:url";
import { mulberry32 } from "../src/engine/sampling.ts";
import {
  compressorForward,
  csa2AttentionRowForward,
  deepseekExpertForward,
  engramForward,
  engramHashIds,
  forwardBlockRow,
  generateWithDspark,
  hcMixes,
  identityPreMix,
  newCompressorState,
  newCsa2State,
  newPhaseCounters,
  routeExperts,
  type Csa2State,
} from "../src/engine/deepseek41.ts";
import { DEEPSEEK41_DEMO_CONFIG } from "../src/engine/deepseek41-demo.ts";
import { loadDeepseek41DemoModel } from "../src/engine/deepseek41-harness.ts";

const ROOT = fileURLToPath(new URL("..", import.meta.url));
const DEMO_DIR = path.join(ROOT, "models", "deepseek41-demo");
const OUT = path.join(ROOT, "deepseek41-bench.json");

function median(xs: number[]): number {
  const s = [...xs].sort((a, b) => a - b);
  return s[Math.floor(s.length / 2)] as number;
}

/** Interleaved rounds: run each fn in rotation, return median ms per fn. */
function timeInterleaved(fns: Record<string, () => unknown>, rounds: number): Record<string, number> {
  const acc: Record<string, number[]> = {};
  for (const k of Object.keys(fns)) acc[k] = [];
  for (const k of Object.keys(fns)) fns[k]!(); // warmup each once
  for (let r = 0; r < rounds; r++) {
    for (const [k, fn] of Object.entries(fns)) {
      const t0 = performance.now();
      fn();
      acc[k]!.push(performance.now() - t0);
    }
  }
  const out: Record<string, number> = {};
  for (const k of Object.keys(fns)) out[k] = median(acc[k]!);
  return out;
}

function randArr(n: number, seed: number, std = 0.1): Float32Array {
  const rng = mulberry32(seed);
  const a = new Float32Array(n);
  for (let i = 0; i < n; i++) a[i] = (rng() - 0.5) * 2 * std;
  return a;
}

async function main(): Promise<void> {
  const cfg = DEEPSEEK41_DEMO_CONFIG;
  const { model, tokenizer } = await loadDeepseek41DemoModel(DEMO_DIR);
  const H = cfg.hiddenSize;
  const promptIds = tokenizer.encode("Hello");
  const rounds = 15;

  // Warm the CSA2 state: prefill the prompt so the shared compressed
  // KV + index keys exist (Full/Reindex/Reuse all need them).
  model.prefill(promptIds);
  const state: Csa2State = model.state.csa2;
  const encLayer0 = model.weights.encoderLayers[0]!;
  const encLayer1 = model.weights.encoderLayers[1]!;
  const decLayer0 = model.weights.decoderLayers[0]!;
  const decLayer1 = model.weights.decoderLayers[1]!;
  const counters = newPhaseCounters();
  const pos = model.state.position;
  const normed = randArr(H, 5);
  const xHc = randArr(cfg.hcMult * H, 6);
  const preMix = identityPreMix(cfg);

  // Compressor latents for one 2-token chunk (timed separately below);
  // the block rows pass null so no new groups are appended per round.
  const compRows = randArr(2 * H, 7);

  const micro = timeInterleaved(
    {
      "encoder layer row (layer 0, sliding only)": () =>
        forwardBlockRow(xHc, preMix, 0, pos, encLayer0, state, cfg, null, counters),
      "encoder layer row (layer 1, Full CSA2 + Engram)": () => {
        // Engram runs before the block in the real path; time it inline
        // here via the hash + forward on the layer's table.
        const table = model.weights.engramTables.get(1)!;
        const hashes = engramHashIds(model.state.tokenHistory, pos - 1, model.state.engramLayout, cfg);
        const x = engramForward(xHc, hashes.subarray(0, 2), table, encLayer1.engram!, cfg);
        return forwardBlockRow(x, preMix, 1, pos, encLayer1, state, cfg, null, counters);
      },
      "decoder layer row (layer 2, Reindex CSA2)": () =>
        forwardBlockRow(xHc, preMix, 2, pos, decLayer0, state, cfg, null, counters),
      "decoder layer row (layer 3, Reuse CSA2)": () =>
        forwardBlockRow(xHc, preMix, 3, pos, decLayer1, state, cfg, null, counters),
      "CSA2 attention only (Full, layer 1)": () =>
        csa2AttentionRowForward(normed, 1, pos, encLayer1.attn, state, cfg, null, counters),
      "CSA2 attention only (Reindex, layer 2)": () =>
        csa2AttentionRowForward(normed, 2, pos, decLayer0.attn, state, cfg, null, counters),
      "CSA2 attention only (Reuse, layer 3)": () =>
        csa2AttentionRowForward(normed, 3, pos, decLayer1.attn, state, cfg, null, counters),
      "compressor (2-token chunk, ratio 2)": () =>
        compressorForward(compRows, 2, 0, 2, encLayer1.attn.compressor!, newCompressorState(2, cfg.headDim), cfg),
      "mHC mixes (one row)": () => hcMixes(xHc, encLayer0.hcAttnFn, encLayer0.hcAttnScale, encLayer0.hcAttnBase, cfg),
      "Engram lookup (hash + table)": () => {
        const table = model.weights.engramTables.get(1)!;
        const hashes = engramHashIds(model.state.tokenHistory, pos - 1, model.state.engramLayout, cfg);
        return engramForward(xHc, hashes.subarray(0, 2), table, encLayer1.engram!, cfg);
      },
      "MoE routing + one expert": () => {
        const r = routeExperts(normed, decLayer0.moe, cfg);
        return deepseekExpertForward(normed, decLayer0.moe.experts[r.indices[0] as number]!, cfg.swigluLimit);
      },
    },
    rounds,
  );

  // End-to-end: fresh models, short prompt, greedy generation.
  const e2eTimes: number[] = [];
  const e2ePrefillMs: number[] = [];
  let e2eTokens: number[] = [];
  for (let r = 0; r < 3; r++) {
    const fresh = await loadDeepseek41DemoModel(DEMO_DIR);
    const p0 = performance.now();
    const last = fresh.model.prefill(promptIds);
    e2ePrefillMs.push(performance.now() - p0);
    const g0 = performance.now();
    const toks: number[] = [];
    let input = last;
    for (let i = 0; i < 8; i++) {
      const s = fresh.model.decodeStep(input);
      toks.push(s.nextToken);
      input = s.nextToken;
    }
    e2eTimes.push(performance.now() - g0);
    e2eTokens = toks;
  }
  const decodeMs = median(e2eTimes);
  const tokPerSec = 8 / (decodeMs / 1000);

  // DSpark round on a fresh model (draft + verify cost, acceptance).
  const dspark = await loadDeepseek41DemoModel(DEMO_DIR);
  const d0 = performance.now();
  const dsRes = generateWithDspark(dspark.model, promptIds, 8, 1022);
  const dsparkMs = performance.now() - d0;

  const result = {
    model: "deepseek41-demo",
    conditions: {
      prompt: "Hello",
      promptTokens: promptIds.length,
      maxTokens: 8,
      rounds,
      e2eReps: 3,
      path: "FP32 reference, batch 1, single run on a shared host — smoke signal, not a benchmark",
      host: "this VM (shared with other agents; load varies)",
    },
    microbenchMsMedian: micro,
    e2e: {
      prefillMsMedian: median(e2ePrefillMs),
      decode8MsMedian: decodeMs,
      tokensPerSecond: tokPerSec,
      tokens: e2eTokens,
    },
    dspark: {
      generate8Ms: dsparkMs,
      drafted: dsRes.drafted,
      accepted: dsRes.accepted,
      tokens: dsRes.tokens,
    },
    accounting: {
      prefillParamsPerToken: 628436,
      decodeParamsPerToken: 813956,
      totalParams: 3593290,
    },
  };
  fs.writeFileSync(OUT, JSON.stringify(result, null, 2));
  console.log("per-module medians (ms):");
  for (const [k, v] of Object.entries(micro)) console.log(`  ${v.toFixed(3)}  ${k}`);
  console.log(`e2e: prefill ${median(e2ePrefillMs).toFixed(2)} ms, decode 8 tokens ${decodeMs.toFixed(2)} ms = ${tokPerSec.toFixed(1)} tok/s`);
  console.log(`DSpark: 8 tokens in ${dsparkMs.toFixed(2)} ms, drafted ${dsRes.drafted}, accepted ${dsRes.accepted}`);
  console.log(`wrote ${OUT}`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
