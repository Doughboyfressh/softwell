/**
 * softwell-machine — DeepSeek-V4.1 serving adapter.
 *
 * Wires the DeepSeek-V4.1 engine into the server's model-serving path
 * (the OpenAI-compatible API) WITHOUT touching the shared forward pass:
 * the engine is a separate backend with its own state (CSA2 caches,
 * hyper-connection streams, DSpark draft state), so it is served by a
 * Scheduler implementation over that engine, not by a StageExecutor.
 * No change to src/engine/transformer.ts, src/server/server.ts,
 * src/api/server.ts, or src/server/registry.ts was needed — the
 * Scheduler / ServingContext / ServingContextFactory seam already
 * existed; this module is the DeepSeek side of it.
 *
 * Schedule: the §7 shipped single-stack schedule
 * (docs/DEEPSEEK-V41.md §7) — `prefillStack` / `decodeStepStack` run
 * ALL backbone layers on every token in both phases, with incremental
 * compression in decode and the DSpark stage drafting. NOT the CED
 * schedule of the standalone demo engine (`prefill` / `decodeStep`),
 * which runs the encoder layers at prefill and the decoder layers at
 * decode. The two schedules produce different tokens on the same
 * weights (see deepseek41.ts §0.6(c)); token identity is always stated
 * per schedule — served tokens are compared against `generateStack` /
 * `generateStackWithDspark`, never against the CED `generate`.
 *
 * Weights come from staged vRAM, never from disk at activation: the
 * factory takes the manifest from the registry's staged copy, the
 * tokenizer from the staged vSSD copy, and the weights through a
 * VramWeightLoader over the registry's weight map (the same path the
 * CLI factory uses for workers). A model with no staged manifest, or
 * whose architectures do not include DeepseekV41ForCausalLM, throws
 * here instead of falling back to disk.
 *
 * Limits (honest, not hidden):
 * - Serial: the engine holds one batch-1 state, so sequences run one
 *   at a time in submission order; a second sequence waits (pending)
 *   until the running one finishes. No continuous batching.
 * - Greedy + DSpark when sampling.temperature is 0 (the S1a path:
 *   DSpark-verified tokens are byte-identical to plain greedy). When
 *   temperature > 0 the scheduler samples from the stack step's logits
 *   with sampleLogits and does NOT draft (S1b sampled verification is
 *   not implemented) — the tokens are then sampled, not DSpark.
 * - One model instance per serving context (built at activation);
 *   activating another model disposes this one via the factory.
 * - The CLI does not know this factory yet (src/cli.ts is outside this
 *   program's scope): `softwell serve` still builds the mesh scheduler
 *   for every model. Wiring this factory into the CLI's buildFactory
 *   (branch on the DeepSeek architecture) is the follow-up; the
 *   VirtualServer + registry + API path is fully exercised by the
 *   serving test (test/deepseek41-serve.test.ts).
 */

import type {
  GeneratedToken,
  GenerateRequest,
  ModelEntry,
  ModelManifest,
  Scheduler,
  SequenceState,
  ServingContext,
  Tokenizer,
} from "../contracts.ts";
import type { ModelRegistry } from "./registry.ts";
import type { ServingContextFactory } from "./server.ts";
import { sampleLogits } from "../engine/sampling.ts";
import {
  Deepseek41Model,
  allBackboneLayers,
  dsparkRound,
  newModelState,
  numBackboneLayers,
  type Deepseek41ExpertWeights,
  type PhaseCounters,
} from "../engine/deepseek41.ts";
import { ExpertCache, type ExpertCacheStats } from "../engine/expert-cache.ts";
import { loadDeepseek41DemoWeights } from "../engine/deepseek41-harness.ts";
import { VramWeightLoader } from "../model/vram-loader.ts";

/** The architecture string a DeepSeek-V4.1 model directory carries. */
export const DEEPSEEK41_ARCHITECTURE = "DeepseekV41ForCausalLM";

/**
 * Per-expert fetch bytes for a loaded DeepSeek model, from its weights
 * (gate + up + down, float32 in the demo: 196,608 B per expert).
 *
 * This is the byte size the serving expert cache charges on a miss
 * (V4: the fetched set is the set difference, and each missed expert
 * costs its weight bytes). The demo's weights are FP32 in worker
 * memory after the one-time activation load, so the counted bytes are
 * FP32 expert bytes — the same V4 quantity the real model's BF16
 * expert bytes (67.50 MiB) would be on a distributed fetch path; the
 * unit (one expert) and the counting (misses × expert bytes) are the
 * same in both cases. The DSpark draft stage (layer id =
 * numBackboneLayers) has the same MoE shape, so it charges the same.
 * Throws on an unknown layer id rather than silently charging 0.
 */
export function expertBytesForModel(model: Deepseek41Model): (layerId: number, expertId: number) => number {
  const layers = allBackboneLayers(model.weights);
  const dsparkLayer = model.weights.dspark[0]?.layer;
  return (layerId: number, _expertId: number): number => {
    let expert: Deepseek41ExpertWeights | undefined;
    if (layerId >= 0 && layerId < layers.length) {
      expert = (layers[layerId] as { moe: { experts: Deepseek41ExpertWeights[] } }).moe.experts[0];
    } else if (dsparkLayer !== undefined && layerId === numBackboneLayers(model.cfg)) {
      expert = dsparkLayer.moe.experts[0];
    }
    if (expert === undefined) {
      throw new Error(`expertBytesForModel: no MoE experts at layer ${layerId}`);
    }
    return (expert.gate.length + expert.up.length + expert.down.length) * 4;
  };
}

/** Per-layer expert-cache capacity, as the serving options take it. */
export type ExpertCacheCapacity = number | ((layerId: number) => number);

/**
 * Build a serving context for an already-loaded DeepSeek model entry:
 * manifest + tokenizer from the registry's staged copies, weights from
 * staged vRAM. Throws when the entry has no staged manifest, when the
 * model is not a DeepSeek-V4.1 architecture, or when the weights are
 * not staged in vRAM.
 *
 * `opts.expertCacheCapacity` (Program C) attaches a set-difference
 * LRU expert cache to the served model (V4+V7): per decode step only
 * the router-selected experts not already resident are fetched, and
 * the cache evicts by LRU. Capacity is per layer, in experts; 0 means
 * the cache is attached but holds nothing (every access fetches — the
 * C=0 accounting baseline); undefined (the default) means no cache at
 * all, i.e. the pre-Program-C behaviour. The cache is visible, not a
 * hidden global: it lives on the scheduler (`expertCacheStats()`),
 * and the factory takes the same option (see Deepseek41ServingFactory).
 */
export async function buildDeepseek41ServingContext(
  entry: ModelEntry,
  registry: ModelRegistry,
  opts?: { expertCacheCapacity?: ExpertCacheCapacity },
): Promise<ServingContext> {
  const manifest: ModelManifest | undefined = registry.getManifest(entry.id);
  if (manifest === undefined) {
    throw new Error(
      `model "${entry.id}" has no staged manifest in vRAM/vSSD — load it first; activation never reads the model directory from disk`,
    );
  }
  if (!manifest.config.architectures.includes(DEEPSEEK41_ARCHITECTURE)) {
    throw new Error(
      `model "${entry.id}" is not a DeepSeek-V4.1 model ` +
        `(architectures: ${manifest.config.architectures.join(", ") || "(none)"}) — ` +
        `the DeepSeek serving factory only builds ${DEEPSEEK41_ARCHITECTURE}`,
    );
  }
  const weightMap = registry.getWeightMap(entry.id);
  if (weightMap === undefined) {
    throw new Error(`model "${entry.id}" has no weights staged in vRAM`);
  }
  const tokenizer: Tokenizer = await registry.getTokenizer(entry.id);
  // The VramWeightLoader reads each tensor's raw bytes through the
  // registry's vRAM reader (registry.readWeightTensor serves the
  // tensor's dataOffsets span from its staged allocation).
  const loader = new VramWeightLoader(
    manifest,
    weightMap,
    async (tensorName: string): Promise<Uint8Array> => registry.readWeightTensor(entry.id, tensorName),
  );
  const model = await loadDeepseek41DemoWeights(loader);
  const scheduler = new Deepseek41Scheduler({
    model,
    tokenizer,
    eosTokenId: manifest.config.eosTokenId,
    expertCacheCapacity: opts?.expertCacheCapacity,
  });
  return { modelId: entry.id, scheduler, tokenizer, manifest };
}

// ---------------------------------------------------------------------------
// Scheduler
// ---------------------------------------------------------------------------

export interface Deepseek41SchedulerOptions {
  model: Deepseek41Model;
  tokenizer: Tokenizer;
  /** Token id that ends a sequence (finish_reason "stop"). */
  eosTokenId: number;
  /**
   * Draft with the DSpark stage on greedy requests (temperature 0).
   * Default true. Sampled requests never draft (see the module doc).
   */
  useDspark?: boolean;
  /**
   * Per-layer expert-cache capacity, in experts (Program C, V4+V7).
   * When set — including 0 — a set-difference LRU ExpertCache is
   * attached to the model: per decode step only the router-selected
   * experts not already resident are fetched, with LRU eviction.
   * 0 = attached but holds nothing (every access fetches; the C=0
   * accounting baseline). A per-layer function is the V7
   * water-filling allocation (unequal C_l per layer). When undefined
   * (the default) there is no cache and the scheduler behaves exactly
   * as before Program C. The cache persists across sequences on this
   * scheduler (a fresh model state per sequence does not flush it),
   * and its stats are visible via `expertCacheStats()`.
   */
  expertCacheCapacity?: ExpertCacheCapacity;
}

interface SequenceRecord {
  state: SequenceState;
  req: GenerateRequest;
  /** Decoded text of generated tokens so far (for stop-string checks). */
  generatedText: string;
  /** Token to feed next (the last emitted token). */
  nextInput: number;
  /** True once prefillStack has run for this sequence. */
  started: boolean;
}

/**
 * Serial single-sequence scheduler over one Deepseek41Model.
 *
 * The engine holds one batch-1 state (CSA2 caches, position, token
 * history, DSpark draft state), so at most one sequence runs at a time;
 * further submissions wait in order and start when the running one
 * reaches a terminal state. Each sequence gets a FRESH model state
 * (reset at prefill): sequences never share KV.
 *
 * One step() call runs one DSpark round for the active sequence (greedy)
 * or one sampled stack step (temperature > 0), and returns every token
 * the round emitted, each with the finish reason of the sequence if
 * that token ended it. A step that only prefilled (never: prefill and
 * the first round happen in the same step, so the first step already
 * yields tokens).
 */
export class Deepseek41Scheduler implements Scheduler {
  private readonly model: Deepseek41Model;
  private readonly tokenizer: Tokenizer;
  private readonly eosTokenId: number;
  private readonly useDspark: boolean;
  /** The serving expert cache, when a capacity was configured. */
  private readonly expertCache: ExpertCache | undefined;
  /** Sequences in submission order (Map preserves insertion order). */
  private readonly records = new Map<string, SequenceRecord>();

  constructor(opts: Deepseek41SchedulerOptions) {
    this.model = opts.model;
    this.tokenizer = opts.tokenizer;
    this.eosTokenId = opts.eosTokenId;
    this.useDspark = opts.useDspark ?? true;
    if (opts.expertCacheCapacity !== undefined) {
      this.expertCache = new ExpertCache({
        capacityPerLayer: opts.expertCacheCapacity,
        expertBytes: expertBytesForModel(opts.model),
      });
      this.model.expertCache = this.expertCache;
    }
  }

  /**
   * Serving fetch accounting for the attached expert cache (Program C):
   * hits, misses, fetch bytes, evictions, residency, per layer.
   * Undefined when no cache capacity was configured. The counts are
   * cumulative over every sequence this scheduler has served; the
   * fetch bytes are the V4 set-difference bytes (misses × expert
   * bytes), i.e. the bytes that would cross the slow boundary per
   * token in a distributed deployment — see expertBytesForModel.
   */
  expertCacheStats(): ExpertCacheStats | undefined {
    return this.expertCache?.stats();
  }

  submit(req: GenerateRequest): string {
    const state: SequenceState = {
      id: req.id,
      promptTokenIds: [...req.tokenIds],
      generatedTokenIds: [],
      status: "waiting",
      createdAt: Date.now(),
      finishReason: null,
    };
    this.records.set(req.id, {
      state,
      req,
      generatedText: "",
      nextInput: req.tokenIds[req.tokenIds.length - 1] as number,
      started: false,
    });
    return req.id;
  }

  async step(): Promise<GeneratedToken[]> {
    const record = this.activeRecord();
    if (record === undefined) return [];
    const { state, req } = record;
    try {
      if (!record.started) {
        // Fresh model state per sequence: no KV, position, history, or
        // DSpark draft state leaks across sequences.
        this.model.state = newModelState(this.model.cfg);
        const lastPrompt = this.model.prefillStack(req.tokenIds);
        record.nextInput = lastPrompt;
        record.started = true;
        state.status = "decoding";
        state.prefillDoneAt = Date.now();
      }
      const remaining = req.sampling.maxTokens - state.generatedTokenIds.length;
      if (remaining <= 0) {
        this.finish(record, "length");
        return [];
      }
      const greedy = !(req.sampling.temperature > 0);
      let emitted: number[];
      if (greedy && this.useDspark) {
        const stepFn = (
          tokenId: number,
          counters?: PhaseCounters,
        ): { nextToken: number; logits: Float32Array } =>
          this.model.decodeStepStack(tokenId, counters);
        const round = dsparkRound(
          this.model,
          record.nextInput,
          remaining,
          this.eosTokenId,
          stepFn,
        );
        emitted = round.tokens;
      } else {
        // Sampled (or DSpark disabled): one plain stack step, sampled
        // from its logits. No drafting on this path (S1b is not
        // implemented — see the module doc).
        const { logits } = this.model.decodeStepStack(record.nextInput);
        emitted = [sampleLogits(logits, req.sampling)];
      }
      const produced: GeneratedToken[] = [];
      for (const tokenId of emitted) {
        const text = this.tokenizer.decode([tokenId]);
        state.generatedTokenIds.push(tokenId);
        record.generatedText += text;
        record.nextInput = tokenId;
        let finishReason: string | null = null;
        if (tokenId === this.eosTokenId) {
          finishReason = "stop";
        } else if (state.generatedTokenIds.length >= req.sampling.maxTokens) {
          finishReason = "length";
        } else {
          // Stop strings: same rule as the reference scheduler
          // (src/scheduler/batch.ts) — the accumulated text ends with
          // one of the requested stops.
          const stops = req.sampling.stop ?? [];
          if (stops.some((s) => s !== "" && record.generatedText.endsWith(s))) {
            finishReason = "stop";
          }
        }
        produced.push({ seqId: state.id, tokenId, text, finishReason });
        if (finishReason !== null) {
          // The round may have emitted more tokens after this one;
          // they are dropped (already fed to the model, but the
          // sequence is done and the next sequence resets the state).
          this.finish(record, finishReason);
          break;
        }
      }
      return produced;
    } catch (err) {
      state.status = "error";
      state.error = err instanceof Error ? err.message : String(err);
      return [];
    }
  }

  getSequence(id: string): SequenceState | undefined {
    return this.records.get(id)?.state;
  }

  pendingCount(): number {
    let n = 0;
    for (const r of this.records.values()) if (r.state.status === "waiting") n++;
    return n;
  }

  runningCount(): number {
    let n = 0;
    for (const r of this.records.values()) if (r.state.status === "decoding") n++;
    return n;
  }

  cancel(id: string): boolean {
    const record = this.records.get(id);
    if (record === undefined) return false;
    if (record.state.status !== "waiting" && record.state.status !== "decoding") return false;
    this.finish(record, "cancelled");
    return true;
  }

  /** The earliest waiting/decoding sequence (serial: at most one runs). */
  private activeRecord(): SequenceRecord | undefined {
    for (const record of this.records.values()) {
      if (record.state.status === "waiting" || record.state.status === "decoding") {
        return record;
      }
    }
    return undefined;
  }

  private finish(record: SequenceRecord, reason: string): void {
    record.state.status = "done";
    record.state.finishReason = reason;
  }
}

// ---------------------------------------------------------------------------
// Factory
// ---------------------------------------------------------------------------

/**
 * ServingContextFactory for DeepSeek-V4.1 models, for VirtualServer.
 * Builds only DeepSeek architectures (anything else throws a clear
 * error — a delegating factory, e.g. in the CLI, can catch that and
 * fall through to the mesh factory). Dispose drops the reference; the
 * in-process model is garbage-collected with the context.
 *
 * `opts.expertCacheCapacity` (Program C) is passed through to every
 * context this factory builds: per-layer expert-cache capacity, in
 * experts; 0 = cache attached but holds nothing; undefined (the
 * default) = no cache. One cache per built context (per activation),
 * visible on the context's scheduler via `expertCacheStats()`.
 */
export class Deepseek41ServingFactory implements ServingContextFactory {
  private readonly registry: ModelRegistry;
  private readonly expertCacheCapacity: ExpertCacheCapacity | undefined;

  constructor(registry: ModelRegistry, opts?: { expertCacheCapacity?: ExpertCacheCapacity }) {
    this.registry = registry;
    this.expertCacheCapacity = opts?.expertCacheCapacity;
  }

  async build(entry: ModelEntry): Promise<ServingContext> {
    return buildDeepseek41ServingContext(entry, this.registry, {
      expertCacheCapacity: this.expertCacheCapacity,
    });
  }

  async dispose(_ctx: ServingContext): Promise<void> {
    // Nothing to tear down: the scheduler and model are in-process and
    // die with the context. The registry keeps the staged weights.
  }
}
