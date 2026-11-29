/**
 * scripts/bench-expert-cache-serve.ts — Program C before/after on the
 * SERVED path (the §7 single-stack schedule through Deepseek41Scheduler).
 *
 * Usage: node scripts/bench-expert-cache-serve.ts [prompt] [decodeTokens]
 *
 * For each capacity in {off, 0, 1, 2, 4, 8} (per-layer, in experts):
 * a fresh scheduler serves the same prompt for the same token count,
 * and the run reports decode fetch bytes/token, total bytes/token,
 * tok/s (median of 3 reps), and token identity vs the plain stack
 * engine. Decode bytes are the cache stats minus a prefill-only run
 * (maxTokens=0, same prompt, fresh scheduler, same capacity — the
 * prefill is deterministic from a cold cache, so the subtraction is
 * exact).
 *
 * What is measured, and where (read before quoting any number):
 * - The fetch is measured at the ExpertCache seam inside the engine's
 *   MoE step, driven by the scheduler — the same seam the API steps.
 *   The scheduler IS the serving fetch path (the API handler submits
 *   to it and steps it); the HTTP transport adds no fetch of its own.
 *   The test file (test/expert-cache-serve.test.ts) separately proves
 *   the same tokens come back through the live HTTP API with the
 *   cache on.
 * - "Fetched bytes" are the V4 set-difference bytes: misses x expert
 *   bytes (196,608 B FP32 per expert in the demo). On this host the
 *   weights sit in RAM after the one-time activation load, so no
 *   bytes cross a real link during generation — the cache counts what
 *   WOULD cross the slow boundary in a distributed deployment (same
 *   footing as scripts/bench-expert-cache.ts and
 *   src/bench/virtual-bandwidth.ts). The loader's bytesFetched only
 *   counts the one-time activation load and is not the per-token
 *   number.
 * - The served decode step is NOT the CED decode step: the stack
 *   schedule runs all 4 backbone layers per token, and DSpark (on by
 *   default for greedy requests) adds verify feeds (full backbone
 *   steps on already-emitted tokens) plus the draft block's own MoE
 *   (layer id 4). All of those reads go through the cache, so the
 *   C=0 baseline is higher than the CED bench's 786,432 B/token —
 *   the baseline is the served path's real fetch, verify + draft
 *   included, and the cache's win is measured against it.
 * - The demo model has RANDOM weights, so h(C) here is a mechanism
 *   measurement (does the served path reuse experts, and does the
 *   cache cut its fetch?), NOT a prediction for the real 384-expert
 *   model. The real h(C) needs the same protocol on real weights /
 *   real traffic.
 * - tok/s on this host is compute-bound JS on a shared host (V2):
 *   the cache changes which bytes move, not the arithmetic, so tok/s
 *   is expected to be noise and is reported as such, not dressed up.
 */
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { fileURLToPath } from "node:url";
import { Deepseek41Model } from "../src/engine/deepseek41.ts";
import { DEEPSEEK41_DEMO_CONFIG } from "../src/engine/deepseek41-demo.ts";
import { loadDeepseek41DemoModel } from "../src/engine/deepseek41-harness.ts";
import {
  Deepseek41Scheduler,
  expertBytesForModel,
  type ExpertCacheCapacity,
} from "../src/server/deepseek41-serve.ts";
import type { GenerateRequest, Scheduler } from "../src/contracts.ts";

const ROOT = fileURLToPath(new URL("..", import.meta.url));
const DEMO_DIR = path.join(ROOT, "models", "deepseek41-demo");
const EOS_ID = 1022;

/** Drive a scheduler until a sequence finishes; returns its token ids. */
async function driveToDone(scheduler: Scheduler, seqId: string): Promise<number[]> {
  const ids: number[] = [];
  for (let i = 0; i < 10000; i++) {
    const seq = scheduler.getSequence(seqId);
    if (seq === undefined || seq.status === "done") break;
    if (seq.status === "error") throw new Error(`sequence errored: ${seq.error ?? "unknown"}`);
    const tokens = await scheduler.step();
    for (const t of tokens) if (t.seqId === seqId) ids.push(t.tokenId);
  }
  return ids;
}

function median(xs: number[]): number {
  const s = [...xs].sort((a, b) => a - b);
  return s[Math.floor(s.length / 2)] as number;
}

async function main(): Promise<void> {
  const prompt = process.argv[2] ?? "The capital of France is Paris.";
  const maxTokens = Number(process.argv[3] ?? 64);
  const tLoad0 = performance.now();
  const { model: first, tokenizer } = await loadDeepseek41DemoModel(DEMO_DIR);
  const loadMs = performance.now() - tLoad0;
  const weights = first.weights;
  const cfg = DEEPSEEK41_DEMO_CONFIG;
  const expertBytes = expertBytesForModel(first)(0, 0);
  const promptIds = tokenizer.encode(prompt);
  console.log(`prompt "${prompt}" -> ${promptIds.length} ids [${promptIds.join(", ")}]`);
  console.log(`load ${loadMs.toFixed(1)} ms; loadavg ${os.loadavg().map((x) => x.toFixed(2)).join(" ")}; expert bytes ${expertBytes}`);

  // Reference: plain stack greedy, no cache, no scheduler.
  const refModel = new Deepseek41Model(cfg, weights);
  const refTokens = refModel.generateStack(promptIds, maxTokens, EOS_ID);
  const refDecodeWorkingSetBytes = refModel.accounting().decodeParamsPerToken * 4;
  console.log(
    `reference generateStack: ${refTokens.length} tokens; ` +
      `one backbone decode step working set ${refDecodeWorkingSetBytes.toFixed(0)} B ` +
      `(${refModel.accounting().decodeParamsPerToken.toFixed(0)} params/tok)`,
  );
  console.log(`decoded text: ${JSON.stringify(tokenizer.decode(refTokens))}`);

  const mkReq = (id: string, n: number): GenerateRequest => ({
    id,
    prompt,
    tokenIds: [...promptIds],
    sampling: { temperature: 0, topP: 1, topK: 0, maxTokens: n },
    role: "mixed",
  });

  // Prefill-only fetch bytes at a capacity: fresh scheduler, maxTokens 0.
  async function prefillFetchBytes(capacity: ExpertCacheCapacity | undefined): Promise<number> {
    const model = new Deepseek41Model(cfg, weights);
    const scheduler = new Deepseek41Scheduler({
      model,
      tokenizer,
      eosTokenId: EOS_ID,
      expertCacheCapacity: capacity,
    });
    const id = scheduler.submit(mkReq("prefill-only", 0));
    await driveToDone(scheduler, id);
    return scheduler.expertCacheStats()?.fetchBytes ?? 0;
  }

  const capacities: { label: string; capacity: ExpertCacheCapacity | undefined }[] = [
    { label: "off", capacity: undefined },
    { label: "0", capacity: 0 },
    { label: "1", capacity: 1 },
    { label: "2", capacity: 2 },
    { label: "4", capacity: 4 },
    { label: "8", capacity: 8 },
  ];
  const results: Record<string, unknown> = {};
  for (const { label, capacity } of capacities) {
    const prefillBytes = capacity === undefined ? 0 : await prefillFetchBytes(capacity);
    const repTokPerSec: number[] = [];
    let tokens: number[] = [];
    let totalFetch = 0;
    let hits = 0;
    let misses = 0;
    let evictions = 0;
    let residentExperts = 0;
    for (let rep = 0; rep < 3; rep++) {
      const model = new Deepseek41Model(cfg, weights);
      const scheduler = new Deepseek41Scheduler({
        model,
        tokenizer,
        eosTokenId: EOS_ID,
        expertCacheCapacity: capacity,
      });
      const t0 = performance.now();
      const id = scheduler.submit(mkReq(`run-${label}-${rep}`, maxTokens));
      const ids = await driveToDone(scheduler, id);
      const ms = performance.now() - t0;
      repTokPerSec.push(ids.length / (ms / 1000));
      if (rep === 0) {
        tokens = ids;
        const st = scheduler.expertCacheStats();
        totalFetch = st?.fetchBytes ?? 0;
        hits = st?.hits ?? 0;
        misses = st?.misses ?? 0;
        evictions = st?.evictions ?? 0;
        residentExperts = st?.residentExperts ?? 0;
      }
    }
    const identical = JSON.stringify(tokens) === JSON.stringify(refTokens);
    // No cache (C=off) means no accounting exists: the fetch fields
    // are null, not zero — zero would claim nothing was fetched.
    const decodeFetch = capacity === undefined ? null : totalFetch - prefillBytes;
    const decodeBytesPerToken =
      decodeFetch === null || tokens.length === 0 ? null : decodeFetch / tokens.length;
    const totalBytesPerToken = capacity === undefined || tokens.length === 0 ? null : totalFetch / tokens.length;
    const tokPerSec = median(repTokPerSec);
    // f against one backbone decode step's working set (hot + routed).
    // The numerator is routed-only fetch, so at C=0 f is the routed
    // share of one step (1,572,864 / 5,766,464 = 0.2728) PLUS the
    // verify-feed and draft-block overhead per token (measured
    // 0.3388 here) — the served path fetches more than one step's
    // routed set per token because DSpark re-runs the backbone on
    // verify and runs its own MoE to draft.
    const fVsSingleStep = decodeBytesPerToken === null ? null : decodeBytesPerToken / refDecodeWorkingSetBytes;
    const fmt = (n: number | null): string => (n === null ? "n/a (no cache)" : `${n.toFixed(0)} B`);
    console.log(
      `C=${label}: ${tokens.length} tokens, ${tokPerSec.toFixed(2)} tok/s ` +
        `(reps ${repTokPerSec.map((x) => x.toFixed(2)).join(", ")}); ` +
        `fetch total ${capacity === undefined ? "n/a (no cache)" : `${totalFetch} B (${(totalBytesPerToken as number).toFixed(0)} B/tok)`}, ` +
        `decode ${fmt(decodeFetch)} (${decodeBytesPerToken === null ? "n/a" : `${decodeBytesPerToken.toFixed(0)} B/tok`}, f vs one step ${fVsSingleStep === null ? "n/a" : fVsSingleStep.toFixed(4)}), ` +
        `prefill ${capacity === undefined ? "n/a" : `${prefillBytes} B`}; hits ${hits}, misses ${misses}, evictions ${evictions}, resident ${residentExperts}; ` +
        `token identity ${identical}`,
    );
    results[`C${label}`] = {
      tokPerSec,
      tokPerSecReps: repTokPerSec,
      tokens: tokens.length,
      // Null when no cache was attached (C=off): no accounting exists.
      totalFetchBytes: capacity === undefined ? null : totalFetch,
      totalBytesPerToken,
      prefillFetchBytes: capacity === undefined ? null : prefillBytes,
      decodeFetchBytes: decodeFetch,
      decodeBytesPerToken,
      fVsSingleStep,
      hits,
      misses,
      evictions,
      residentExperts,
      tokenIdentity: identical,
    };
    if (!identical) {
      console.error(`TOKEN IDENTITY FAILED at C=${label} — the cache changed the computation`);
      process.exit(1);
    }
  }

  const out = {
    program: "Program C: expert cache in the DeepSeek serving fetch path (V4+V7)",
    model: "deepseek41-demo (3,593,290 params, random weights — MECHANISM measurement, NOT a real-model prediction)",
    schedule: "§7 single-stack (all 4 backbone layers per token) + DSpark drafting, via Deepseek41Scheduler",
    prompt,
    promptLen: promptIds.length,
    decodeTokens: maxTokens,
    loadMs,
    loadAvg: os.loadavg(),
    expertBytes,
    decodeWorkingSetBytesPerBackboneStep: refDecodeWorkingSetBytes,
    beforeAfter: results,
  };
  const outPath = path.join(ROOT, "expert-cache-serve-bench-2026-11-29.json");
  fs.writeFileSync(outPath, JSON.stringify(out, null, 2));
  console.log(`\nwrote ${outPath}`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
