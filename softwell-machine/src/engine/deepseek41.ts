/**
 * softwell-machine — DeepSeek-V4.1 engine math (CED + CSA2 + mHC + Engram + DSpark).
 *
 * Pure math, no I/O. Everything operates on Float32Array, row-major, batch 1.
 * Standalone: it does NOT touch the shared forward pass (transformer.ts),
 * the CLI, or the server. The integration wiring for those lives in the
 * workstream report (follow-up), not here.
 *
 * Reference: models/deepseek41/reference/model.py, engram.py, kernel.py
 * (DeepSeek's own reference implementation) and models/deepseek41/config.json.
 * Where the brief disagreed with the files, the files win; corrections are
 * listed in §0.5 below. A parallel design workstream owns docs/DEEPSEEK-V41.md;
 * semantic resolutions found while implementing are recorded here (§0.6) so
 * they can be folded in.
 *
 * ---------------------------------------------------------------------------
 * 0.1  Architecture (config.json, verified)
 * ---------------------------------------------------------------------------
 * - DeepseekV41ForCausalLM, model_type deepseek_v41_text, BF16, vocab 129280.
 * - num_hidden_layers 40 (layers 0-39) + num_nextn_predict_layers 3 (DSpark
 *   stages 40-42, dspark_target_layer_ids [37, 38, 39]).
 * - hidden 5120, 64 heads, head_dim 512, qk_rope_head_dim 64 (rope tail),
 *   q_lora_rank 1280, o_groups 8, o_lora_rank 1024, rms_norm_eps 1e-20.
 * - MoE every layer: 384 routed experts top-6 + 1 shared, moe_intermediate
 *   2304, scoring_func sqrtsoftplus, routed_scaling_factor 1.5,
 *   norm_topk_prob true, gate_temp 1.0, swiglu_limit 10.0, topk noaux_tc.
 * - CSA2: sliding_window 128; compress_ratios (41 entries, layers 0-40):
 *   [0, 0, 2x18, 1x20, 0, 0, 0]; kv_source_layer_ids [2, 8, 14, 20];
 *   index_source_layer_ids [2, 8, 14, 20, 24, 28, 32, 36];
 *   candidate_source_layer_id 20, candidate_topk_blocks 2048,
 *   candidate_block_size 8, index_topk 512, index_n_heads 32,
 *   index_head_dim 128.
 * - mHC: hc_mult 4, hc_eps 1e-6, hc_sinkhorn_iters 20.
 * - Engram: layers [1, 14], max_ngram_size 4, n_heads 8, head_dim 256,
 *   vocab_size 16,000,000, compressed_vocab_size 99,092, pad_id 2,
 *   tables 384,006,168 / 384,016,682 rows (FP8 + per-row scales).
 * - DSpark: block_size 5, markov_rank 256, noise_token_id 128799,
 *   128 routed experts top-3 per draft stage.
 * - Index: 1008 tensors, total_parameters 754,638,836,864,
 *   total_size 1,509,356,449,248 bytes (1,509 GB BF16).
 *
 * ---------------------------------------------------------------------------
 * 0.2  Semantics resolved from the reference (for the design doc)
 * ---------------------------------------------------------------------------
 * (a) compress_ratios: 0 = sliding window only (no compressed KV at all);
 *     1 = one compressed latent per token — the Compressor is a plain
 *     projection (norm(wkv(x))), no gate, BF16 weights; 2 = two tokens
 *     pooled into one latent with a learned softmax gate (fp32 wkv/wgate,
 *     softmax over the group per latent element). A layer with ratio > 0
 *     does NOT necessarily compress its own KV: only kv_source_layers own
 *     a Compressor; every other ratio>0 layer READS the shared cache
 *     (model.py Attention: "compress_ratio > 0 does not mean the layer
 *     compresses its own KV"). Likewise only index_source_layers own an
 *     Indexer; the rest reuse shared_attn.topk_idxs from the nearest
 *     preceding index source, and only kv_source layers own index keys
 *     (Indexer.owns_k).
 * (b) Encoder -> decoder KV projection: there is NO separate projection
 *     matrix. The decoder reads the SAME compressed-KV cache the encoder's
 *     kv_source layers built (shared_attn.compress_kv, one slot, written
 *     by the source, read by every ratio>0 layer after it), and the same
 *     shared index keys (shared_attn.index_k). "Projected KV" = the
 *     encoder's compressor output, already in the head_dim latent space
 *     the decoder's attention consumes. The encoder/decoder boundary is
 *     the config boundary at layer 20: compress 2 -> 1, candidate source
 *     at 20, and kv_source 20 is the first decoder-side source.
 * (c) Engram lookup indexing: hash ids are computed by NgramHashState
 *     (engram.py): compressed token ids (identity in the demo; the real
 *     map collapses case/accent variants, size 99,092), rolling XOR of
 *     token*multiplier over lookbacks 0..max_ngram_size-1, bucketed by
 *     per-(n-gram size, head) primes drawn in order from
 *     engram_vocab_size-1 upward, never reused, with cumsum offsets.
 *     A position's hash ids are [n_hash_cols] = (max_ngram_size-1) *
 *     n_heads rows of the layer's table. The Engram module then splits
 *     wkv(table rows) into hc_mult keys + one shared value and gates the
 *     value into the residual stream by a signed-sqrt sigmoid of the
 *     normalized dot product (see engramForward).
 * (d) compress_rope_theta 160000 with YaRN: model.py applies YaRN
 *     whenever original_seq_len > 0, and the shipped inference config
 *     (deepseek-ai/DeepSeek-V4.1-Flash-1017, inference/config.json —
 *     the config generate.py actually runs with) sets
 *     original_seq_len 65536 (rope_factor 16), so the reference DOES
 *     apply YaRN for compressed-KV positions (theta 160000 + YaRN for
 *     every ratio>0 layer's q, window KV, and output un-rotation;
 *     ratio-0 layers use plain theta 10000). The obliterated repo's
 *     config.json carries no top-level original_seq_len, but
 *     rope_parameters.compress.original_max_position_embeddings is
 *     65536 with factor 16 — consistent. This engine applies YaRN
 *     when originalSeqLen > 0 (yarnFreqs) and the demo config sets
 *     65536, matching the shipped reference. (Corrected 2026-11-23 by
 *     the real-weights spot-check; the earlier claim that the shipped
 *     reference uses plain theta was wrong.)
 *     NOTE on the demo config.json: DEMO_DEEPSEEK41_CONFIG_JSON in
 *     deepseek41-demo.ts already carried original_max_position_embeddings
 *     65536 in rope_parameters/rope_scaling; only the engine-side
 *     originalSeqLen was 0.
 * (e) DSpark / MTP weights are NOT in the checkpoint index: the 1008
 *     tensors cover layers 0-39 only — no mtp.*, dspark.*, markov.* or
 *     confidence.* names, even though num_nextn_predict_layers is 3.
 *     The DSpark stage weights must come from a separate artifact (or
 *     the full checkpoint's remaining shards); the spot-check workstream
 *     must confirm where they live before wiring DSpark to real weights.
 * (f) Checkpoint MoE experts are FUSED: one tensor
 *     mlp.experts.gate_up_proj per layer (gate+up concatenated) plus
 *     mlp.experts.down_proj — no per-expert gate_proj/up_proj tensors.
 *     The demo generator writes the fused form; the loader splits it
 *     (first moe_intermediate rows = gate, next = up).
 * (g) layer_types: "shared_compressed_attention" marks exactly the
 *     kv_source layers ([2, 8, 14, 20]); every other layer is
 *     "sliding_attention" even when its compress_ratio is 1 or 2.
 * (h) The reference ships NO separate encoder/decoder wiring: model.py
 *     Transformer runs one 40-layer stack every forward. The CED split
 *     is a placement/schedule reading of the config (see (b)): in this
 *     engine's standalone harness the encoder layers run once at prefill
 *     and the decoder layers run per decode token, reading the encoder's
 *     shared compressed KV. That schedule is this workstream's ORIGINAL
 *     demo definition, retained for the traced mirror and its tests.
 *     The SERVING schedule is the single-stack one (prefillStack /
 *     decodeStepStack: all backbone layers every token, incremental
 *     compression in decode) — the shipped schedule per
 *     docs/DEEPSEEK-V41.md §7. The two schedules produce different
 *     tokens on the same weights; see §0.6(c).
 *
 * ---------------------------------------------------------------------------
 * 0.3  Demo model spec (FIXED — exactness is the contract; do not change
 *      unilaterally; any change is a joint decision recorded here)
 * ---------------------------------------------------------------------------
 * hidden 256; CED 2 encoder layers (0-1) + 2 decoder layers (2-3);
 * 8 routed experts per MoE layer (top-2) + 1 shared expert;
 * moe_intermediate_size 64; intermediate_size 512 (dense size, unused —
 * every demo layer is MoE, as in the real model); 4 attention heads;
 * head_dim 64; qk_rope_head_dim 16 (rope tail); q_lora_rank 64;
 * o_groups 2; o_lora_rank 32; index_n_heads 4; index_head_dim 16;
 * index_topk 8; candidate_topk_blocks 16; candidate_block_size 8;
 * sliding window 16; vocab 1024; rms_norm_eps 1e-20 (the real value);
 * rope_theta 10000; compress_rope_theta 160000; YaRN on
 * (original_seq_len 65536, per §0.2(d) — the shipped inference config
 * applies YaRN for compressed-KV positions); compress_ratios [0, 2, 1, 1, 0]
 * (entry 4 is the DSpark stage, ratio 0 like the real trailing 0s);
 * kv_source_layer_ids [1]; index_source_layer_ids [1, 2];
 * candidate_source_layer_id 2; layer_types [sliding,
 * shared_compressed, sliding, sliding] (per §0.2(g) the
 * shared_compressed entries are exactly the kv sources — layer 1 only;
 * layers 2-3 read the shared compressed KV with compress_ratio 1); hc_mult 4, hc_sinkhorn_iters 20, hc_eps 1e-6;
 * scoring_func sqrtsoftplus, routed_scaling_factor 1.5, gate_temp 1.0,
 * norm_topk_prob true, swiglu_limit 10.0; Engram on layer 1 only:
 * max_ngram_size 2, n_heads 2, head_dim 16, engram_vocab_size 128
 * (prime-search start; the real 16,000,000 would need ~8k-row buckets
 * and cannot fit a 512-row demo table), engram_compressed_vocab_size
 * 4096, pad_id 2, table 512 entries x 16 dim + per-row scale [512, 1]
 * (one scale per row: the real per-32 block scale does not divide a
 * 16-wide row); DSpark 1 draft layer (id 4) targeting decoder layer 3,
 * block_size 2 (real 5; 2 keeps the demo harness fast), markov_rank 32,
 * noise_token_id 1023 (pad), 8 routed experts top-2 (same MoE shape as
 * the backbone). Random weights, seeded deterministically.
 * Param / working-set counts are computed by countDemoParams() in
 * src/engine/deepseek41-demo.ts and printed by the generator; the
 * harness reports the measured per-phase active counts.
 *
 * ---------------------------------------------------------------------------
 * 0.4  Deliberate divergences from the reference (FP32 demo path)
 * ---------------------------------------------------------------------------
 * 1. No FP8/FP4 quantization: weights are FP32 throughout, and the
 *    indexer q/k and window/compressed KV are NOT passed through
 *    act_quant / fp4_act_quant. The math (scores, selection, pooling)
 *    is the reference math on unquantized values.
 * 2. Engram hash multipliers use numpy's default_rng(10007*layer_id)
 *    (SeedSequence + PCG64, Lemire bounded ints) exactly as the
 *    reference's compute_hash_multipliers (engram.py): the bound is
 *    ((2^63-1) // engram_compressed_vocab_size) // 2 and each value is
 *    *2+1 (hence odd). Verified bit-exact against numpy 1.26.4
 *    (2026-11-23, real-weights spot-check fixes). The multipliers were
 *    previously drawn with mulberry32, which read different table rows
 *    than the reference for the same tokens.
 * 3. The compressed token map is the identity (demo vocab 1024 <
 *    compressed vocab 4096); the real map collapses case/accent
 *    variants via NFKC/NFD/Lowercase normalisation.
 * 4. Single rank (world_size 1): no tensor-parallel sharding, no
 *    all_reduce; ColumnParallel/RowParallel linears are plain linears.
 * 5. DSpark verification in the harness is greedy (temperature 0),
 *    matching the S1 greedy exactness path (RESEARCH.md §7.1).
 *
 * ---------------------------------------------------------------------------
 * 0.5  Corrections to the parent brief (files win)
 * ---------------------------------------------------------------------------
 * - router scoring_func is sqrtsoftplus (config.json), not sigmoid.
 * - routed_scaling_factor is 1.5 (config.json).
 * - num_nextn_predict_layers is 3; dspark_target_layer_ids [37, 38, 39].
 * - index_topk is 512; candidate_topk_blocks is 2048.
 * - num_hidden_layers is 40.
 * - BF16 repo total is 1,509 GB (index metadata total_size
 *   1,509,356,449,248 bytes; total_parameters 754,638,836,864), not
 *   ~650.9 GB.
 *
 * ---------------------------------------------------------------------------
 * 0.6  Semantic resolutions found while implementing (for the design doc)
 * ---------------------------------------------------------------------------
 * (a) CED prefill compressor input (known deviation, NOT fixed — the
 *     traced mirror in src/bench/deepseek41-trace.ts reproduces the CED
 *     prefill line-for-line, and the real-weights spot-check did not
 *     cover layer-1 compressor latents): the CED `prefill` computes a
 *     kv_source layer's compressor latents from the layer's input
 *     streams BEFORE the Engram update, while the attention in the same
 *     layer reads the POST-Engram stream. The reference
 *     (Block.forward) runs Engram first and the compressor inside
 *     Attention.forward on the post-Engram normed input, so the two
 *     differ whenever a kv_source layer also has an Engram (layer 1 in
 *     the demo). The single-stack `prefillStack` / `decodeStepStack`
 *     use the reference order (Engram, then norm, then compressor) —
 *     which is also why the stack prefill and the stack decode agree
 *     with each other across the prefill/decode split, where the
 *     compressor's partial group carries over.
 * (b) CED decode never compresses: `decodeStep` passes null latents, so
 *     no decode token's KV ever enters the shared compressed cache —
 *     the compressed KV freezes at prefill and the model can only reach
 *     its own generated tokens through the sliding window. The reference
 *     compresses incrementally in decode (compressor with startPos > 0).
 *     `decodeStepStack` implements the incremental path; the CED method
 *     is left as-is for the trace mirror.
 * (c) Single-stack vs CED tokens differ on the same weights by
 *     construction (different layers run in each phase). Token identity
 *     is therefore always stated per schedule: served (stack) tokens
 *     are compared against `generateStack` / `generateStackWithDspark`,
 *     never against the CED `generate`.
 */

import {
  matmulTransposeB,
  rmsNorm,
  silu,
} from "./attention.ts";
import type { ExpertCache } from "./expert-cache.ts";

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------

export interface Deepseek41Config {
  hiddenSize: number;
  numEncoderLayers: number;
  numDecoderLayers: number;
  numAttentionHeads: number;
  /** Full per-head width (512 real, 64 demo). KV latents are this wide. */
  headDim: number;
  /** Rotary tail width per head (64 real, 16 demo). */
  ropeHeadDim: number;
  qLoraRank: number;
  oGroups: number;
  oLoraRank: number;
  vocabSize: number;
  rmsNormEps: number;
  ropeTheta: number;
  compressRopeTheta: number;
  /** YaRN original context; 0 disables YaRN. The shipped inference
   * config sets 65536, so the reference applies YaRN for
   * compressed-KV positions (see §0.2(d)). */
  originalSeqLen: number;
  yarnFactor: number;
  yarnBetaFast: number;
  yarnBetaSlow: number;
  slidingWindow: number;
  /** One entry per backbone layer, plus one per DSpark stage. */
  compressRatios: number[];
  kvSourceLayerIds: number[];
  indexSourceLayerIds: number[];
  candidateSourceLayerId: number;
  candidateTopkBlocks: number;
  candidateBlockSize: number;
  indexTopk: number;
  indexNHeads: number;
  indexHeadDim: number;
  hcMult: number;
  hcSinkhornIters: number;
  hcEps: number;
  numRoutedExperts: number;
  numExpertsPerTok: number;
  moeIntermediateSize: number;
  routedScalingFactor: number;
  gateTemp: number;
  normTopkProb: boolean;
  swigluLimit: number;
  engramLayerIds: number[];
  engramMaxNgramSize: number;
  engramNHeads: number;
  engramHeadDim: number;
  /** Prime-search start for hash buckets (16,000,000 real). */
  engramVocabSize: number;
  /** Compressed token-id space size (99,092 real). */
  engramCompressedVocabSize: number;
  engramPadId: number;
  dsparkBlockSize: number;
  dsparkTargetLayerIds: number[];
  dsparkMarkovRank: number;
  dsparkNoiseTokenId: number;
  numDsparkLayers: number;
}

/** Total backbone layers (encoder + decoder). */
export function numBackboneLayers(cfg: Deepseek41Config): number {
  return cfg.numEncoderLayers + cfg.numDecoderLayers;
}

/** Global layer id of the first decoder layer (the CED boundary). */
export function decoderStartLayer(cfg: Deepseek41Config): number {
  return cfg.numEncoderLayers;
}

// ---------------------------------------------------------------------------
// Weights
// ---------------------------------------------------------------------------

export interface Deepseek41CompressorWeights {
  /** [head_dim, hidden_size] */
  kvProj: Float32Array;
  /** [head_dim] RMSNorm weight. */
  kvNorm: Float32Array;
  /** [head_dim, hidden_size]; present only when compress_ratio > 1. */
  wgate?: Float32Array;
}

export interface Deepseek41IndexerWeights {
  /** [index_n_heads * index_head_dim, q_lora_rank] */
  qBProj: Float32Array;
  /** [index_head_dim, head_dim] */
  kProj: Float32Array;
  /** [index_head_dim] RMSNorm weight. */
  kNorm: Float32Array;
  /** [index_n_heads, hidden_size] */
  weightsProj: Float32Array;
}

export interface Deepseek41AttentionWeights {
  /** [q_lora_rank, hidden_size] */
  qAProj: Float32Array;
  /** [q_lora_rank] */
  qANorm: Float32Array;
  /** [num_heads * head_dim, q_lora_rank] */
  qBProj: Float32Array;
  /** [head_dim, hidden_size] — the sliding-window KV projection. */
  kvProj: Float32Array;
  /** [head_dim] */
  kvNorm: Float32Array;
  /** [num_heads*head_dim/o_groups, o_groups*o_lora_rank], block-diagonal over groups. */
  oAProj: Float32Array;
  /** [hidden_size, o_groups*o_lora_rank] */
  oBProj: Float32Array;
  /** [num_heads] attention sinks, fp32. */
  sinks: Float32Array;
  /** Present only on kv_source layers. */
  compressor?: Deepseek41CompressorWeights;
  /** Present only on index_source layers. */
  indexer?: Deepseek41IndexerWeights;
}

export interface Deepseek41ExpertWeights {
  /** [moe_intermediate_size, hidden_size] (gate branch, w1). */
  gate: Float32Array;
  /** [moe_intermediate_size, hidden_size] (up branch, w3). */
  up: Float32Array;
  /** [hidden_size, moe_intermediate_size] (down, w2). */
  down: Float32Array;
}

export interface Deepseek41MoeWeights {
  /** [num_routed_experts, hidden_size] */
  router: Float32Array;
  /** [num_routed_experts] e_score_correction_bias (selection only). */
  routerBias: Float32Array;
  experts: Deepseek41ExpertWeights[];
  sharedGate: Float32Array;
  sharedUp: Float32Array;
  sharedDown: Float32Array;
}

export interface Deepseek41EngramWeights {
  /** [dim * (hc_mult + 1), n_hash_cols * engram_head_dim] */
  wkv: Float32Array;
  /** [hc_mult, hidden_size] */
  qWeight: Float32Array;
  /** [hc_mult, hidden_size] */
  kWeight: Float32Array;
}

export interface Deepseek41LayerWeights {
  inputNorm: Float32Array;
  postNorm: Float32Array;
  attn: Deepseek41AttentionWeights;
  moe: Deepseek41MoeWeights;
  /** [(2 + hc_mult) * hc_mult, hc_mult * hidden_size] */
  hcAttnFn: Float32Array;
  /** [(2 + hc_mult) * hc_mult] */
  hcAttnBase: Float32Array;
  /** [3] */
  hcAttnScale: Float32Array;
  hcFfnFn: Float32Array;
  hcFfnBase: Float32Array;
  hcFfnScale: Float32Array;
  /** Present only on engram layers. */
  engram?: Deepseek41EngramWeights;
}

export interface Deepseek41EngramTable {
  /** [num_embeddings, engram_head_dim] (dequantized values). */
  weight: Float32Array;
  /** [num_embeddings, 1] per-row scales (demo form; see §0.3). */
  scale: Float32Array;
}

export interface Deepseek41DsparkWeights {
  layer: Deepseek41LayerWeights;
  /** [hidden_size, hidden_size * len(target_layer_ids)] */
  mainProj: Float32Array;
  /** [hidden_size] */
  mainNorm: Float32Array;
  /** [hidden_size] final norm before the shared head. */
  norm: Float32Array;
  /** [vocab_size, markov_rank] */
  markovEmbed: Float32Array;
  /** [vocab_size, markov_rank] */
  markovHead: Float32Array;
  /** [1, hidden_size + markov_rank] confidence projection. */
  confidenceProj: Float32Array;
}

export interface Deepseek41ModelWeights {
  /** [vocab_size, hidden_size] */
  embed: Float32Array;
  /** [vocab_size, hidden_size] */
  lmHead: Float32Array;
  /** [hidden_size] */
  finalNorm: Float32Array;
  encoderLayers: Deepseek41LayerWeights[];
  decoderLayers: Deepseek41LayerWeights[];
  /** Engram tables by layer id. */
  engramTables: Map<number, Deepseek41EngramTable>;
  /** DSpark draft stages (length numDsparkLayers). */
  dspark: Deepseek41DsparkWeights[];
}

/** All backbone layers in order (encoder then decoder). */
export function allBackboneLayers(
  w: Deepseek41ModelWeights,
): Deepseek41LayerWeights[] {
  return [...w.encoderLayers, ...w.decoderLayers];
}

// ---------------------------------------------------------------------------
// Top-k selection (deterministic: score desc, index asc on ties)
// ---------------------------------------------------------------------------

/** Indices of the k largest entries of `scores` (k clamped to n). */
export function selectTopK(scores: Float32Array, k: number): number[] {
  const n = scores.length;
  const kk = Math.min(Math.max(k, 0), n);
  const out: number[] = [];
  const used = new Array<boolean>(n).fill(false);
  for (let t = 0; t < kk; t++) {
    let best = -1;
    let bestScore = -Infinity;
    for (let j = 0; j < n; j++) {
      if (used[j]) continue;
      const s = scores[j] as number;
      if (s > bestScore) {
        bestScore = s;
        best = j;
      }
    }
    used[best] = true;
    out.push(best);
  }
  return out;
}

// ---------------------------------------------------------------------------
// RoPE with optional YaRN (reference precompute_freqs_cis)
// ---------------------------------------------------------------------------

/**
 * cos/sin for one position, adjacent-pair convention (view_as_complex on
 * adjacent pairs — the same convention as applyRope in attention.ts).
 * With originalSeqLen > 0 this applies YaRN: dimensions whose wavelength
 * already fits inside the training context keep their frequency, those
 * far beyond it are divided by `factor`, and the beta_fast..beta_slow
 * band in between is faded with a linear ramp. At originalSeqLen 0 this
 * is plain theta^(-2i/dim) (ratio-0 layers, §0.2(d)).
 */
export function yarnFreqs(
  pos: number,
  dim: number,
  theta: number,
  originalSeqLen: number,
  factor: number,
  betaFast: number,
  betaSlow: number,
): { cos: Float32Array; sin: Float32Array } {
  const half = dim / 2;
  const cos = new Float32Array(half);
  const sin = new Float32Array(half);
  for (let i = 0; i < half; i++) {
    let freq = Math.pow(theta, (-2 * i) / dim);
    if (originalSeqLen > 0) {
      const correctedDim = (rotations: number): number =>
        (dim * Math.log(originalSeqLen / (rotations * 2 * Math.PI))) / (2 * Math.log(theta));
      const low = Math.max(Math.floor(correctedDim(betaFast)), 0);
      const high = Math.min(Math.ceil(correctedDim(betaSlow)), dim - 1);
      const ramp = Math.min(Math.max((i - low) / Math.max(high - low, 1e-3), 0), 1);
      const smooth = 1 - ramp;
      freq = (freq / factor) * (1 - smooth) + freq * smooth;
    }
    const angle = pos * freq;
    cos[i] = Math.cos(angle);
    sin[i] = Math.sin(angle);
  }
  return { cos, sin };
}

/**
 * Rotate the last `ropeDim` elements of each head in `x` ([rows, heads,
 * headDim] flattened, rope tail at the end of each head's slice).
 * Adjacent-pair rotation, matching the reference's apply_rotary_emb.
 * `inverse` conjugates (used to un-rotate the attention output).
 */
export function rotateRopeTail(
  x: Float32Array,
  rows: number,
  numHeads: number,
  headDim: number,
  ropeDim: number,
  positions: number[],
  theta: number,
  originalSeqLen: number,
  factor: number,
  betaFast: number,
  betaSlow: number,
  inverse: boolean,
): void {
  const half = ropeDim / 2;
  const tmp = new Float32Array(ropeDim);
  for (let r = 0; r < rows; r++) {
    const pos = positions[r] as number;
    const { cos, sin } = yarnFreqs(pos, ropeDim, theta, originalSeqLen, factor, betaFast, betaSlow);
    for (let h = 0; h < numHeads; h++) {
      const base = (r * numHeads + h) * headDim + (headDim - ropeDim);
      tmp.set(x.subarray(base, base + ropeDim));
      for (let i = 0; i < half; i++) {
        const c = cos[i] as number;
        const s = (inverse ? -1 : 1) * (sin[i] as number);
        const x0 = tmp[2 * i] as number;
        const x1 = tmp[2 * i + 1] as number;
        x[base + 2 * i] = x0 * c - x1 * s;
        x[base + 2 * i + 1] = x0 * s + x1 * c;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// MoE routing (sqrtsoftplus + noaux_tc) — reference Gate.forward
// ---------------------------------------------------------------------------

export interface RoutingResult {
  /** Per-token routing weights [topK] (already normed + scaled). */
  weights: number[];
  /** Per-token expert ids [topK]. */
  indices: number[];
  /** Raw sqrtsoftplus scores for all experts (for tests / accounting). */
  scores: Float32Array;
}

/**
 * Router for one row. scores = sqrt(softplus(logits / gate_temp));
 * selection by scores + bias (bias steers selection only); weights are
 * the RAW scores of the selected experts, renormalized (sum + 1e-20)
 * when norm_topk_prob, times routed_scaling_factor.
 * Deterministic tie order: lowest expert id wins (selectTopK).
 */
export function routeExperts(
  x: Float32Array,
  moe: Deepseek41MoeWeights,
  cfg: Deepseek41Config,
): RoutingResult {
  const hiddenSize = x.length;
  const numExperts = cfg.numRoutedExperts;
  const logits = matmulTransposeB(x, 1, hiddenSize, moe.router, numExperts, hiddenSize);
  const scores = new Float32Array(numExperts);
  for (let e = 0; e < numExperts; e++) {
    const z = (logits[e] as number) / cfg.gateTemp;
    // sqrt(softplus(z)) = sqrt(log1p(exp(z))), computed stably.
    const sp = z > 20 ? z : Math.log1p(Math.exp(z));
    scores[e] = Math.sqrt(sp);
  }
  const choice = Float32Array.from(scores);
  for (let e = 0; e < numExperts; e++) choice[e] += moe.routerBias[e] as number;
  const topK = Math.min(cfg.numExpertsPerTok, numExperts);
  const indices = selectTopK(choice, topK);
  let weightSum = 0;
  for (const e of indices) weightSum += scores[e] as number;
  const weights: number[] = [];
  for (const e of indices) {
    let w = scores[e] as number;
    if (cfg.normTopkProb && topK > 1) w /= weightSum + 1e-20;
    w *= cfg.routedScalingFactor;
    weights.push(w);
  }
  return { weights, indices, scores };
}

/**
 * One SwiGLU expert with the reference clamps (Expert.forward):
 * up clamped to [-limit, limit], gate clamped to (-inf, limit].
 * limit <= 0 disables clamping.
 */
export function deepseekExpertForward(
  x: Float32Array,
  expert: Deepseek41ExpertWeights,
  swigluLimit: number,
): Float32Array {
  const hiddenSize = x.length;
  const inter = expert.gate.length / hiddenSize;
  const gate = matmulTransposeB(x, 1, hiddenSize, expert.gate, inter, hiddenSize);
  const up = matmulTransposeB(x, 1, hiddenSize, expert.up, inter, hiddenSize);
  const hidden = new Float32Array(inter);
  for (let j = 0; j < inter; j++) {
    let g = gate[j] as number;
    let u = up[j] as number;
    if (swigluLimit > 0) {
      u = Math.min(Math.max(u, -swigluLimit), swigluLimit);
      g = Math.min(g, swigluLimit);
    }
    hidden[j] = silu(g) * u;
  }
  return matmulTransposeB(hidden, 1, inter, expert.down, hiddenSize, inter);
}

/**
 * Full MoE block for one row: top-k routed experts + 1 shared expert.
 *
 * `cacheAccess` is the serving fetch seam (Program C): when present,
 * the router-selected experts are read through the set-difference LRU
 * expert cache (V4+V7, src/engine/expert-cache.ts) instead of
 * straight from `moe.experts` — a miss fetches the expert from the
 * backing store (the load callback, i.e. the in-memory weights here)
 * and a hit serves the resident copy. The cache changes which bytes
 * move, never the numbers: the returned arrays are the same weights,
 * so the computation — and the tokens — are identical with the cache
 * on or off. When absent (the default) the reads go straight to
 * `moe.experts`, exactly as before.
 */
export function deepseekMoeForward(
  x: Float32Array,
  moe: Deepseek41MoeWeights,
  cfg: Deepseek41Config,
  cacheAccess?: { layerId: number; cache: ExpertCache },
): { out: Float32Array; routing: RoutingResult } {
  const hiddenSize = x.length;
  const routing = routeExperts(x, moe, cfg);
  const out = new Float32Array(hiddenSize);
  const expertWeights: Deepseek41ExpertWeights[] =
    cacheAccess === undefined
      ? routing.indices.map((e) => moe.experts[e] as Deepseek41ExpertWeights)
      : cacheAccess.cache.accessMany(cacheAccess.layerId, routing.indices, (e) => moe.experts[e] as Deepseek41ExpertWeights)
          .values;
  for (let t = 0; t < routing.indices.length; t++) {
    const expert = expertWeights[t] as Deepseek41ExpertWeights;
    const expertOut = deepseekExpertForward(x, expert, cfg.swigluLimit);
    const w = routing.weights[t] as number;
    for (let i = 0; i < hiddenSize; i++) out[i] += w * (expertOut[i] as number);
  }
  const shared: Deepseek41ExpertWeights = {
    gate: moe.sharedGate,
    up: moe.sharedUp,
    down: moe.sharedDown,
  };
  const sharedOut = deepseekExpertForward(x, shared, cfg.swigluLimit);
  for (let i = 0; i < hiddenSize; i++) out[i] += sharedOut[i] as number;
  return { out, routing };
}

// ---------------------------------------------------------------------------
// Hyper-connections (reference Block.hc_mixes + kernel hc_split_sinkhorn)
// ---------------------------------------------------------------------------

export interface HcMixes {
  /** [hc_mult] collapse weights for the sublayer input. */
  pre: Float32Array;
  /** [hc_mult] expansion weights for the sublayer output. */
  post: Float32Array;
  /** [hc_mult, hc_mult] residual mixing matrix (doubly stochastic-ish). */
  comb: Float32Array;
}

/**
 * Split one projection of the flattened hc stream into pre/post/comb.
 * Exact transcription of kernel.hc_split_sinkhorn:
 * pre = sigmoid(mix*scale0 + base) + eps; post = 2*sigmoid(...);
 * comb = softmax_rows(raw) + eps, then column-normalize, then
 * (sinkhorn_iters - 1) alternating row/column normalizations.
 * `mixes` is [mix_hc] with mix_hc = (2 + hc_mult) * hc_mult, laid out
 * [pre (hc) | post (hc) | comb (hc*hc, row-major)].
 */
export function hcSplitSinkhorn(
  mixes: Float32Array,
  scale: Float32Array,
  base: Float32Array,
  hcMult: number,
  sinkhornIters: number,
  eps: number,
): HcMixes {
  const hc = hcMult;
  const pre = new Float32Array(hc);
  const post = new Float32Array(hc);
  const comb = new Float32Array(hc * hc);
  for (let j = 0; j < hc; j++) {
    pre[j] = 1 / (1 + Math.exp(-((mixes[j] as number) * (scale[0] as number) + (base[j] as number)))) + eps;
    post[j] = 2 / (1 + Math.exp(-((mixes[j + hc] as number) * (scale[1] as number) + (base[j + hc] as number))));
  }
  for (let j = 0; j < hc; j++) {
    for (let k = 0; k < hc; k++) {
      comb[j * hc + k] = (mixes[j * hc + k + hc * 2] as number) * (scale[2] as number) + (base[j * hc + k + hc * 2] as number);
    }
  }
  // comb = softmax(-1) + eps (row-wise).
  for (let j = 0; j < hc; j++) {
    let max = -Infinity;
    for (let k = 0; k < hc; k++) max = Math.max(max, comb[j * hc + k] as number);
    let sum = 0;
    for (let k = 0; k < hc; k++) {
      comb[j * hc + k] = Math.exp((comb[j * hc + k] as number) - max);
      sum += comb[j * hc + k] as number;
    }
    for (let k = 0; k < hc; k++) comb[j * hc + k] = (comb[j * hc + k] as number) / sum + eps;
  }
  // comb = comb / (comb.sum(-2) + eps) (column-wise).
  for (let k = 0; k < hc; k++) {
    let col = 0;
    for (let j = 0; j < hc; j++) col += comb[j * hc + k] as number;
    for (let j = 0; j < hc; j++) comb[j * hc + k] = (comb[j * hc + k] as number) / (col + eps);
  }
  for (let it = 0; it < sinkhornIters - 1; it++) {
    for (let j = 0; j < hc; j++) {
      let row = 0;
      for (let k = 0; k < hc; k++) row += comb[j * hc + k] as number;
      for (let k = 0; k < hc; k++) comb[j * hc + k] = (comb[j * hc + k] as number) / (row + eps);
    }
    for (let k = 0; k < hc; k++) {
      let col = 0;
      for (let j = 0; j < hc; j++) col += comb[j * hc + k] as number;
      for (let j = 0; j < hc; j++) comb[j * hc + k] = (comb[j * hc + k] as number) / (col + eps);
    }
  }
  return { pre, post, comb };
}

/**
 * hc_mixes for one row: RMS-normalize the flattened hc stream (one
 * statistic per token over hc*dim), project with hc_fn, then split.
 */
export function hcMixes(
  xHc: Float32Array,
  hcFn: Float32Array,
  hcScale: Float32Array,
  hcBase: Float32Array,
  cfg: Deepseek41Config,
): HcMixes {
  const n = xHc.length;
  let sumSq = 0;
  for (let i = 0; i < n; i++) sumSq += (xHc[i] as number) * (xHc[i] as number);
  const rsqrt = 1 / Math.sqrt(sumSq / n + cfg.rmsNormEps);
  const mixes = matmulTransposeB(xHc, 1, n, hcFn, hcBase.length, n);
  for (let i = 0; i < mixes.length; i++) mixes[i] = (mixes[i] as number) * rsqrt;
  return hcSplitSinkhorn(mixes, hcScale, hcBase, cfg.hcMult, cfg.hcSinkhornIters, cfg.hcEps);
}

/** Collapse hc copies into one input row, weighted by pre_mix. */
export function hcPre(xHc: Float32Array, preMix: Float32Array, cfg: Deepseek41Config): Float32Array {
  const dim = cfg.hiddenSize;
  const out = new Float32Array(dim);
  for (let c = 0; c < cfg.hcMult; c++) {
    const w = preMix[c] as number;
    for (let i = 0; i < dim; i++) out[i] += w * (xHc[c * dim + i] as number);
  }
  return out;
}

/** Expand one sublayer output back to hc copies, mixing residual via comb.
 * Reference Block.hc_post: output copy j takes sum_k comb[k,j] * residual[k]
 * (the comb's FIRST index is summed over — column semantics). */
export function hcPost(
  subOut: Float32Array,
  residualHc: Float32Array,
  post: Float32Array,
  comb: Float32Array,
  cfg: Deepseek41Config,
): Float32Array {
  const dim = cfg.hiddenSize;
  const hc = cfg.hcMult;
  const out = new Float32Array(hc * dim);
  for (let c = 0; c < hc; c++) {
    const pw = post[c] as number;
    for (let i = 0; i < dim; i++) {
      let v = pw * (subOut[i] as number);
      for (let r = 0; r < hc; r++) {
        v += (comb[r * hc + c] as number) * (residualHc[r * dim + i] as number);
      }
      out[c * dim + i] = v;
    }
  }
  return out;
}

/** Initial one-hot pre_mix: copy 0 carries the stream (make_identity_pre_mix). */
export function identityPreMix(cfg: Deepseek41Config): Float32Array {
  const pre = new Float32Array(cfg.hcMult);
  pre[0] = 1;
  return pre;
}

// ---------------------------------------------------------------------------
// Engram (reference engram.py: NgramHashState + Engram)
// ---------------------------------------------------------------------------

export interface EngramLayout {
  /** [layer][n-gram size - 1][head] bucket modulus (prime). */
  primes: number[][][];
  /** [layer][(max_ngram_size - 1) * n_heads] bucket offsets. */
  offsets: number[][];
  /** [layer][max_ngram_size] odd hash multipliers. */
  multipliers: bigint[][];
  layerIds: number[];
  maxNgramSize: number;
  nHeads: number;
  headDim: number;
}

function isPrime(n: number): boolean {
  if (n < 2) return false;
  if (n % 2 === 0) return n === 2;
  for (let d = 3; d * d <= n; d += 2) if (n % d === 0) return false;
  return true;
}

function findNextPrime(start: number, seen: Set<number>): number {
  let candidate = start + 1;
  while (!isPrime(candidate) || seen.has(candidate)) candidate++;
  return candidate;
}

// ---------------------------------------------------------------------------
// numpy default_rng (SeedSequence + PCG64) — reference engram.py
// compute_hash_multipliers seeds numpy default_rng(10007 * layer_id) and
// draws integers in [0, bound) with bound =
// ((2^63 - 1) // engram_compressed_vocab_size) // 2. The transcription
// below is bit-exact against numpy 1.26.4 (verified 2026-11-23: raw
// uint64 streams for seeds 0/7/42/10007/12345/140098, bounded ints
// across 13 seed/bound combinations incl. powers of two, the 2^32
// boundary, and 2^62, plus the final PCG64 state/inc after 4 draws).
//
// Sources: numpy/random/bit_generator.pyx (SeedSequence: INIT_A/MULT_A,
// INIT_B/MULT_B, MIX_MULT_L/R, hashmix/mix, mix_entropy,
// generate_state) and numpy's PCG64 (pcg_setseq_128_srandom_r seeding:
// state=0, step, state+=initstate, step; output advances the state and
// returns XSH-RR of the NEW state: rotr64(hi^lo, state>>122)).
// Generator.integers uses Lemire's method with rejection (threshold
// (-rng) % rng); rng <= 2^32 draws buffered uint32s (low half of each
// uint64 first, high half cached), larger rng draws uint64s. There is
// no masked path: powers of two go through Lemire too (threshold 0, so
// the rejection loop never fires).
// ---------------------------------------------------------------------------

const MASK32_BIG = 0xffffffffn;
const MASK64_BIG = 0xffffffffffffffffn;
const MASK128_BIG = (1n << 128n) - 1n;
const SEEDSEQ_INIT_A = 0x43b0d7e5n;
const SEEDSEQ_MULT_A = 0x931e8875n;
const SEEDSEQ_INIT_B = 0x8b51f9ddn;
const SEEDSEQ_MULT_B = 0x58f38dedn;
const SEEDSEQ_MIX_MULT_L = 0xca01f9ddn;
const SEEDSEQ_MIX_MULT_R = 0x4973f715n;
const SEEDSEQ_XSHIFT = 16n;
const PCG64_MULT = 0x2360ed051fc65da44385df649fccf645n;

function seedSeqHashmix(value: bigint, hashConst: { v: bigint }): bigint {
  let out = (value ^ hashConst.v) & MASK32_BIG;
  hashConst.v = (hashConst.v * SEEDSEQ_MULT_A) & MASK32_BIG;
  out = (out * hashConst.v) & MASK32_BIG;
  return (out ^ (out >> SEEDSEQ_XSHIFT)) & MASK32_BIG;
}

function seedSeqMix(x: bigint, y: bigint): bigint {
  const r = (((SEEDSEQ_MIX_MULT_L * x) & MASK32_BIG) - ((SEEDSEQ_MIX_MULT_R * y) & MASK32_BIG)) & MASK32_BIG;
  return (r ^ (r >> SEEDSEQ_XSHIFT)) & MASK32_BIG;
}

/**
 * SeedSequence(entropy).generate_state(4, dtype=uint64) for a
 * non-negative integer entropy: the entropy is split into uint32 words
 * (low words first), mixed into a 4-word pool, and read back out as
 * four uint64s (little-endian pairs of uint32 words).
 */
export function numpySeedSequenceState64(entropy: number): bigint[] {
  const entropyArr: bigint[] = [];
  let n = BigInt(entropy);
  if (n === 0n) entropyArr.push(0n);
  while (n > 0n) {
    entropyArr.push(n & MASK32_BIG);
    n >>= 32n;
  }
  const pool: bigint[] = [0n, 0n, 0n, 0n];
  const hashConst = { v: SEEDSEQ_INIT_A };
  for (let i = 0; i < 4; i++) {
    pool[i] = seedSeqHashmix(i < entropyArr.length ? (entropyArr[i] as bigint) : 0n, hashConst);
  }
  for (let iSrc = 0; iSrc < 4; iSrc++) {
    for (let iDst = 0; iDst < 4; iDst++) {
      if (iSrc !== iDst) pool[iDst] = seedSeqMix(pool[iDst] as bigint, seedSeqHashmix(pool[iSrc] as bigint, hashConst));
    }
  }
  for (let iSrc = 4; iSrc < entropyArr.length; iSrc++) {
    for (let iDst = 0; iDst < 4; iDst++) {
      pool[iDst] = seedSeqMix(pool[iDst] as bigint, seedSeqHashmix(entropyArr[iSrc] as bigint, hashConst));
    }
  }
  const state32: bigint[] = [];
  let hashConstB = SEEDSEQ_INIT_B;
  for (let i = 0; i < 8; i++) {
    let dataVal = ((pool[i % 4] as bigint) ^ hashConstB) & MASK32_BIG;
    hashConstB = (hashConstB * SEEDSEQ_MULT_B) & MASK32_BIG;
    dataVal = (dataVal * hashConstB) & MASK32_BIG;
    dataVal = (dataVal ^ (dataVal >> SEEDSEQ_XSHIFT)) & MASK32_BIG;
    state32.push(dataVal);
  }
  return [0, 1, 2, 3].map((k) => (state32[2 * k] as bigint) | ((state32[2 * k + 1] as bigint) << 32n));
}

/** numpy.random.PCG64, seeded exactly as default_rng(seed) seeds it. */
export class NumpyPcg64 {
  private state: bigint;
  private readonly inc: bigint;
  private buf: bigint | null = null;

  constructor(seed: number) {
    const s64 = numpySeedSequenceState64(seed);
    const initstate = (((s64[0] as bigint) << 64n) | (s64[1] as bigint)) & MASK128_BIG;
    const initseq = (((s64[2] as bigint) << 64n) | (s64[3] as bigint)) & MASK128_BIG;
    this.inc = ((initseq << 1n) | 1n) & MASK128_BIG;
    // pcg_setseq_128_srandom_r: state = 0; step; state += initstate; step.
    this.state = 0n;
    this.state = (this.state * PCG64_MULT + this.inc) & MASK128_BIG;
    this.state = (this.state + initstate) & MASK128_BIG;
    this.state = (this.state * PCG64_MULT + this.inc) & MASK128_BIG;
  }

  /** Next raw uint64 (numpy BitGenerator.random_raw). */
  nextUint64(): bigint {
    this.state = (this.state * PCG64_MULT + this.inc) & MASK128_BIG;
    const x = ((this.state >> 64n) ^ this.state) & MASK64_BIG;
    const rot = Number(this.state >> 122n);
    if (rot === 0) return x;
    return ((x >> BigInt(rot)) | (x << BigInt(64 - rot))) & MASK64_BIG;
  }

  /** Next uint32: low half of a uint64 first, high half cached. */
  nextUint32(): bigint {
    if (this.buf !== null) {
      const v = this.buf;
      this.buf = null;
      return v;
    }
    const v = this.nextUint64();
    this.buf = (v >> 32n) & MASK32_BIG;
    return v & MASK32_BIG;
  }

  /**
   * One draw of numpy Generator.integers(low=0, high=rng): Lemire's
   * method with rejection. rng <= 2^32 draws uint32s, larger rng draws
   * uint64s.
   */
  boundedUint64(rng: bigint): bigint {
    if (rng <= 0x100000000n) {
      let x = this.nextUint32();
      let m = x * rng;
      let l = m & MASK32_BIG;
      if (l < rng) {
        const t = ((-rng) & MASK32_BIG) % rng;
        while (l < t) {
          x = this.nextUint32();
          m = x * rng;
          l = m & MASK32_BIG;
        }
      }
      return (m >> 32n) & MASK32_BIG;
    }
    let x = this.nextUint64();
    let m = x * rng;
    let l = m & MASK64_BIG;
    if (l < rng) {
      const t = ((-rng) & MASK64_BIG) % rng;
      while (l < t) {
        x = this.nextUint64();
        m = x * rng;
        l = m & MASK64_BIG;
      }
    }
    return (m >> 64n) & MASK64_BIG;
  }
}

/**
 * The reference's compute_hash_multipliers for one layer:
 * default_rng(10007 * layer_id).integers(0, bound, size=maxNgramSize)
 * * 2 + 1, with bound = ((2^63 - 1) // compressedVocabSize) // 2.
 * The bound keeps token_id * multiplier inside int64.
 */
export function numpyHashMultipliers(layerId: number, maxNgramSize: number, compressedVocabSize: number): bigint[] {
  const bound = ((2n ** 63n - 1n) / BigInt(compressedVocabSize) / 2n);
  const effectiveBound = bound < 1n ? 1n : bound;
  const rng = new NumpyPcg64(10007 * layerId);
  const out: bigint[] = [];
  for (let i = 0; i < maxNgramSize; i++) {
    out.push(rng.boundedUint64(effectiveBound) * 2n + 1n);
  }
  return out;
}

/**
 * Build the hash layout for the engram layers. Primes are drawn in
 * order from engram_vocab_size - 1 upward, never reused, so every
 * (n-gram size, head) pair owns a disjoint bucket range. Multipliers
 * are numpy default_rng(10007 * layer_id) exactly as the reference
 * (see numpyHashMultipliers). Multipliers are BigInts: token ids
 * times multipliers overflow float64 at real vocab sizes.
 */
export function buildEngramLayout(cfg: Deepseek41Config): EngramLayout {
  const primes: number[][][] = [];
  const offsets: number[][] = [];
  const multipliers: bigint[][] = [];
  const seen = new Set<number>();
  for (const layerId of cfg.engramLayerIds) {
    const perNgram: number[][] = [];
    for (let g = 0; g < cfg.engramMaxNgramSize - 1; g++) {
      const sizes: number[] = [];
      let current = cfg.engramVocabSize - 1;
      for (let h = 0; h < cfg.engramNHeads; h++) {
        current = findNextPrime(current, seen);
        seen.add(current);
        sizes.push(current);
      }
      perNgram.push(sizes);
    }
    primes.push(perNgram);
    const flat = perNgram.flat();
    const off: number[] = [];
    let acc = 0;
    for (const s of flat) {
      off.push(acc);
      acc += s;
    }
    offsets.push(off);
    multipliers.push(numpyHashMultipliers(layerId, cfg.engramMaxNgramSize, cfg.engramCompressedVocabSize));
  }
  return {
    primes,
    offsets,
    multipliers,
    layerIds: cfg.engramLayerIds,
    maxNgramSize: cfg.engramMaxNgramSize,
    nHeads: cfg.engramNHeads,
    headDim: cfg.engramHeadDim,
  };
}

/**
 * Hash ids for one position, for every engram layer.
 * `history` is the compressed token ids [0..pos] (identity map in the
 * demo; the real map collapses case/accent variants). Look-back stops
 * at the sequence start; a missing history entry fills with the pad id.
 * Returns [n_engram_layers, n_hash_cols] row-major per layer, where
 * n_hash_cols = (max_ngram_size - 1) * n_heads.
 *
 * Exact transcription of NgramHashState.forward for one position:
 * tokens[shift] = history[pos - shift] (pad when pos < shift);
 * products = tokens * multipliers; rolling XOR accumulates lookbacks;
 * hash[i] = rolling_{i+1} % primes[i] + offsets[i].
 */
export function engramHashIds(
  history: number[],
  pos: number,
  layout: EngramLayout,
  cfg: Deepseek41Config,
): Int32Array {
  const nLayers = layout.layerIds.length;
  const nCols = (layout.maxNgramSize - 1) * layout.nHeads;
  const out = new Int32Array(nLayers * nCols);
  // tokens[shift] for shift 0..maxNgramSize-1 (shift 0 = current token).
  const tokens: number[] = [];
  for (let shift = 0; shift < layout.maxNgramSize; shift++) {
    const idx = pos - shift;
    tokens.push(idx < 0 ? cfg.engramPadId : (history[idx] as number));
  }
  for (let li = 0; li < nLayers; li++) {
    const mults = layout.multipliers[li] as bigint[];
    const primes = layout.primes[li] as number[][];
    const offs = layout.offsets[li] as number[];
    let rolling = BigInt(tokens[0] as number) * (mults[0] as bigint);
    let col = 0;
    for (let i = 1; i < layout.maxNgramSize; i++) {
      rolling = rolling ^ (BigInt(tokens[i] as number) * (mults[i] as bigint));
      const perNgram = primes[i - 1] as number[];
      for (let h = 0; h < layout.nHeads; h++) {
        const prime = perNgram[h] as number;
        const bucket = Number(rolling % BigInt(prime));
        out[li * nCols + col] = bucket + (offs[(i - 1) * layout.nHeads + h] as number);
        col++;
      }
    }
  }
  return out;
}

/**
 * Engram module forward (reference Engram.forward). x is [hc_mult, dim];
 * hashIds is [n_hash_cols] for this layer; the table lookup returns
 * [n_hash_cols, head_dim] rows (already dequantized: weight * scale).
 * kv = wkv(flatten(rows)) -> key [hc_mult, dim] + value [dim]; gate is
 * a signed-sqrt sigmoid of the normalized dot product, per (token,
 * hc copy), normalized over `dim` (NOT jointly over the copies);
 * output = x + gate * value (value shared across copies).
 * tokenMask false shuts the gate (those positions pass through).
 */
export function engramForward(
  xHc: Float32Array,
  hashIds: Int32Array,
  table: Deepseek41EngramTable,
  engram: Deepseek41EngramWeights,
  cfg: Deepseek41Config,
  tokenMask: boolean = true,
): Float32Array {
  const dim = cfg.hiddenSize;
  const hc = cfg.hcMult;
  const nCols = hashIds.length;
  const headDim = cfg.engramHeadDim;
  // Table lookup with per-row scales.
  const rows = new Float32Array(nCols * headDim);
  for (let c = 0; c < nCols; c++) {
    const id = hashIds[c] as number;
    const scale = table.scale[id] as number;
    for (let d = 0; d < headDim; d++) {
      rows[c * headDim + d] = (table.weight[id * headDim + d] as number) * scale;
    }
  }
  const kv = matmulTransposeB(rows, 1, nCols * headDim, engram.wkv, dim * (hc + 1), nCols * headDim);
  const key = kv.subarray(0, hc * dim);
  const value = kv.subarray(hc * dim, hc * dim + dim);
  const out = Float32Array.from(xHc);
  const eps = cfg.rmsNormEps;
  for (let c = 0; c < hc; c++) {
    let hSq = 0;
    let kSq = 0;
    for (let i = 0; i < dim; i++) {
      const hv = xHc[c * dim + i] as number;
      const kvv = key[c * dim + i] as number;
      hSq += hv * hv;
      kSq += kvv * kvv;
    }
    const rstd = (1 / Math.sqrt(hSq / dim + eps)) * (1 / Math.sqrt(kSq / dim + eps));
    let dot = 0;
    for (let i = 0; i < dim; i++) {
      dot += (xHc[c * dim + i] as number) * (engram.qWeight[c * dim + i] as number) * (engram.kWeight[c * dim + i] as number) * (key[c * dim + i] as number);
    }
    dot = dot * rstd * Math.pow(dim, -0.5);
    // Signed sqrt before the sigmoid, matching the training kernel.
    const mag = Math.max(Math.abs(dot), 1e-6);
    const signed = Math.sign(dot) * Math.sqrt(mag);
    let gate = 1 / (1 + Math.exp(-signed));
    if (!tokenMask) gate = 0;
    for (let i = 0; i < dim; i++) {
      out[c * dim + i] = (xHc[c * dim + i] as number) + gate * (value[i] as number);
    }
  }
  return out;
}

// ---------------------------------------------------------------------------
// CSA2: Compressor + Indexer + sparse attention
// ---------------------------------------------------------------------------

export interface CompressorState {
  /** Partial-group KV rows, [ratio, head_dim] (fp32). */
  kvState: Float32Array;
  /** Partial-group gate scores, [ratio, head_dim]. */
  scoreState: Float32Array;
  /** Tokens buffered in the partial group (0..ratio-1). */
  filled: number;
}

export function newCompressorState(ratio: number, headDim: number): CompressorState {
  return {
    kvState: new Float32Array(ratio * headDim),
    scoreState: new Float32Array(ratio * headDim),
    filled: 0,
  };
}

/**
 * Compressor forward (reference Compressor.forward).
 * Prefill (startPos 0): complete groups of `ratio` tokens are pooled
 * with a per-element softmax gate; a trailing partial group waits in
 * the state. Decode (startPos > 0): one token fills a slot; a latent
 * is yielded only when the group just completed. Ratio 1 is a plain
 * projection (norm(wkv(x))), no gate. Returns the new latents
 * [nGroups, head_dim] (pre-RoPE) or null when nothing completed.
 */
export function compressorForward(
  xRows: Float32Array,
  rows: number,
  startPos: number,
  ratio: number,
  weights: Deepseek41CompressorWeights,
  state: CompressorState,
  cfg: Deepseek41Config,
): Float32Array | null {
  const dim = cfg.hiddenSize;
  const headDim = cfg.headDim;
  if (ratio === 1) {
    const out = new Float32Array(rows * headDim);
    for (let r = 0; r < rows; r++) {
      const row = xRows.subarray(r * dim, (r + 1) * dim);
      const kv = matmulTransposeB(row, 1, dim, weights.kvProj, headDim, dim);
      out.set(rmsNorm(kv, weights.kvNorm, cfg.rmsNormEps), r * headDim);
    }
    return out;
  }
  const kvAll = matmulTransposeB(xRows, rows, dim, weights.kvProj, headDim, dim);
  const scoreAll = matmulTransposeB(xRows, rows, dim, weights.wgate as Float32Array, headDim, dim);
  const latents: number[][] = [];
  if (startPos === 0) {
    const remainder = rows % ratio;
    const cutoff = rows - remainder;
    // Buffer the trailing partial group.
    for (let r = 0; r < remainder; r++) {
      state.kvState.set(kvAll.subarray((cutoff + r) * headDim, (cutoff + r + 1) * headDim), r * headDim);
      state.scoreState.set(scoreAll.subarray((cutoff + r) * headDim, (cutoff + r + 1) * headDim), r * headDim);
    }
    state.filled = remainder;
    for (let g = 0; g < cutoff / ratio; g++) {
      const pooled = new Float32Array(headDim);
      for (let d = 0; d < headDim; d++) {
        let max = -Infinity;
        for (let i = 0; i < ratio; i++) max = Math.max(max, scoreAll[(g * ratio + i) * headDim + d] as number);
        let sum = 0;
        const wts: number[] = [];
        for (let i = 0; i < ratio; i++) {
          const w = Math.exp((scoreAll[(g * ratio + i) * headDim + d] as number) - max);
          wts.push(w);
          sum += w;
        }
        let v = 0;
        for (let i = 0; i < ratio; i++) v += (wts[i] as number) / sum * (kvAll[(g * ratio + i) * headDim + d] as number);
        pooled[d] = v;
      }
      latents.push([...rmsNorm(pooled, weights.kvNorm, cfg.rmsNormEps)]);
    }
  } else {
    // Decode: exactly one row.
    if (rows !== 1) throw new Error(`compressorForward decode needs 1 row, got ${rows}`);
    const slot = startPos % ratio;
    state.kvState.set(kvAll.subarray(0, headDim), slot * headDim);
    state.scoreState.set(scoreAll.subarray(0, headDim), slot * headDim);
    state.filled = slot + 1;
    if ((startPos + 1) % ratio === 0) {
      const pooled = new Float32Array(headDim);
      for (let d = 0; d < headDim; d++) {
        let max = -Infinity;
        for (let i = 0; i < ratio; i++) max = Math.max(max, state.scoreState[i * headDim + d] as number);
        let sum = 0;
        const wts: number[] = [];
        for (let i = 0; i < ratio; i++) {
          const w = Math.exp((state.scoreState[i * headDim + d] as number) - max);
          wts.push(w);
          sum += w;
        }
        let v = 0;
        for (let i = 0; i < ratio; i++) v += (wts[i] as number) / sum * (state.kvState[i * headDim + d] as number);
        pooled[d] = v;
      }
      state.filled = 0;
      latents.push([...rmsNorm(pooled, weights.kvNorm, cfg.rmsNormEps)]);
    }
  }
  if (latents.length === 0) return null;
  const out = new Float32Array(latents.length * headDim);
  for (let g = 0; g < latents.length; g++) out.set(latents[g] as number[], g * headDim);
  return out;
}

/** One compressed-group KV entry (shared cache). */
export interface CompressedEntry {
  /** Absolute position of the group's first token. */
  groupPos: number;
  /** Latent [head_dim] (post-RoPE on its rope tail). */
  kv: Float32Array;
}

/** Per-sequence CSA2 runtime state (batch 1). */
export interface Csa2State {
  /** Sliding-window KV per backbone layer: [{pos, kv}]. */
  windowKv: { pos: number; kv: Float32Array }[][];
  /** Shared compressed KV, in group order. */
  compressedKv: CompressedEntry[];
  /** Shared indexer keys, one per compressed group [index_head_dim]. */
  indexKeys: Float32Array[];
  /** Last indexer selection (compressed-group indices, ascending). */
  topkIdxs: number[];
  /** Candidate-block mask over compressed groups (null when no source ran). */
  candidates: boolean[] | null;
  /** Compressor partial-group state, per kv_source layer. */
  compressorState: Map<number, CompressorState>;
  /** Positions already compressed, per kv_source layer (group count). */
  compressedGroups: Map<number, number>;
}

export function newCsa2State(cfg: Deepseek41Config): Csa2State {
  const n = numBackboneLayers(cfg);
  return {
    windowKv: Array.from({ length: n }, () => []),
    compressedKv: [],
    indexKeys: [],
    topkIdxs: [],
    candidates: null,
    compressorState: new Map(),
    compressedGroups: new Map(),
  };
}

export function snapshotCsa2State(s: Csa2State): Csa2State {
  return {
    windowKv: s.windowKv.map((rows) => [...rows]),
    compressedKv: [...s.compressedKv],
    indexKeys: [...s.indexKeys],
    topkIdxs: [...s.topkIdxs],
    candidates: s.candidates === null ? null : [...s.candidates],
    compressorState: new Map(
      [...s.compressorState.entries()].map(([k, v]) => [
        k,
        {
          kvState: Float32Array.from(v.kvState),
          scoreState: Float32Array.from(v.scoreState),
          filled: v.filled,
        },
      ]),
    ),
    compressedGroups: new Map(s.compressedGroups),
  };
}

/**
 * Two-level candidate pre-filter (reference select_candidate_blocks):
 * score each block of `candidateBlockSize` compressed positions by its
 * best position; pin the block holding the newest position (it may be
 * partly filled but holds the most recent tokens); keep the top
 * `candidateTopkBlocks` blocks with a score above -inf. Returns a bool
 * mask over compressed positions.
 */
export function selectCandidateBlocks(
  indexScores: Float32Array,
  compressLen: number,
  topkBlocks: number,
  blockSize: number,
): boolean[] {
  const width = indexScores.length;
  const numBlocks = Math.ceil(width / blockSize);
  const blockScores: number[] = [];
  for (let b = 0; b < numBlocks; b++) {
    let best = -Infinity;
    for (let i = b * blockSize; i < Math.min((b + 1) * blockSize, width); i++) {
      best = Math.max(best, indexScores[i] as number);
    }
    blockScores.push(best);
  }
  // Pin the block holding the newest reachable position.
  const last = Math.floor((compressLen - 1) / blockSize);
  if (last >= 0 && last < numBlocks) blockScores[last] = Infinity;
  const keepBlocks = new Set(selectTopK(Float32Array.from(blockScores), Math.min(topkBlocks, numBlocks)));
  // Drop picks that came back -inf (fewer reachable blocks than topk).
  for (const b of [...keepBlocks]) {
    if (blockScores[b] === -Infinity) keepBlocks.delete(b);
  }
  const mask: boolean[] = new Array(width).fill(false);
  for (const b of keepBlocks) {
    for (let i = b * blockSize; i < Math.min((b + 1) * blockSize, width); i++) mask[i] = true;
  }
  return mask;
}

/**
 * Indexer top-k for one query row (reference Indexer.forward, tail).
 * q comes from wq_b(qr) (rotated on its rope tail with the COMPRESS
 * frequencies); k are the shared index keys; per-head scores are
 * relu(q.k), weighted by weights_proj(normed) * index_head_dim^-0.5 *
 * index_n_heads^-0.5 and summed over heads. The dot product itself is
 * NOT scaled: the reference applies the 1/sqrt(index_head_dim) factor
 * once, inside the weights (weights_proj(x) * softmax_scale *
 * n_heads^-0.5), and the einsum has no scale — so the caller folds the
 * scale into headWeights and this function must not apply it again.
 * With a candidate source this layer IS the source (candidates computed
 * from its scores); layers after the source mask to the source's
 * candidate blocks. Returns compressed-group indices in ascending
 * position order.
 */
export function indexerTopk(
  qIdx: Float32Array,
  headWeights: Float32Array,
  indexKeys: Float32Array[],
  position: number,
  cfg: Deepseek41Config,
  opts: { isCandidateSource: boolean; usesCandidates: boolean; candidates: boolean[] | null },
): { idxs: number[]; scores: Float32Array; candidates: boolean[] | null } {
  const nHeads = cfg.indexNHeads;
  const headDim = cfg.indexHeadDim;
  const nGroups = indexKeys.length;
  const scores = new Float32Array(nGroups);
  for (let t = 0; t < nGroups; t++) {
    const k = indexKeys[t] as Float32Array;
    // A group is visible once the query has passed its last token; the
    // caller only passes visible keys, so every key here is reachable.
    // headWeights already carry the 1/sqrt(headDim) * 1/sqrt(nHeads)
    // scale (reference: weights_proj(x) * softmax_scale * n_heads^-0.5);
    // the dot product itself is unscaled (the reference einsum has no
    // scale) — applying it here as well would double it.
    let total = 0;
    for (let h = 0; h < nHeads; h++) {
      let dot = 0;
      for (let d = 0; d < headDim; d++) {
        dot += (qIdx[h * headDim + d] as number) * (k[d] as number);
      }
      total += (headWeights[h] as number) * Math.max(0, dot);
    }
    scores[t] = total;
  }
  let candidates = opts.candidates;
  let masked = scores;
  if (opts.isCandidateSource) {
    const compressLen = nGroups;
    candidates = selectCandidateBlocks(scores, compressLen, cfg.candidateTopkBlocks, cfg.candidateBlockSize);
  } else if (opts.usesCandidates && candidates !== null) {
    masked = Float32Array.from(scores);
    for (let t = 0; t < nGroups; t++) {
      if (!candidates[t]) masked[t] = -Infinity;
    }
  }
  void position;
  const topk = Math.min(cfg.indexTopk, nGroups);
  const idxs = selectTopK(masked, topk).sort((a, b) => a - b);
  return { idxs, scores, candidates };
}

/**
 * One query row's sparse attention over [window KV | compressed KV]
 * (reference sparse_attn): scores q.k * head_dim^-0.5 per head against
 * the SHARED kv vector (one KV head), softmax with the per-head
 * attention sink in the denominator, weighted sum of the same kv
 * vectors as values. The output's rope tail is then un-rotated with
 * the inverse query frequencies. Returns [num_heads * head_dim].
 * `selected` lists {kv, pos} in the order they are attended; positions
 * are causal by construction (window is causal, compressed groups are
 * visible only up to the query position).
 * `theta` / `originalSeqLen` are the layer's frequencies: ratio>0 layers
 * use compress_rope_theta + YaRN (originalSeqLen), ratio-0 layers plain
 * rope_theta (originalSeqLen 0) — reference Attention.__init__ builds
 * one freqs_cis per layer and uses it for q, window KV, and the output
 * un-rotation alike. Defaults preserve the ratio-0 behaviour.
 */
export function csa2AttentionRow(
  q: Float32Array,
  selected: { kv: Float32Array; pos: number }[],
  sinks: Float32Array,
  queryPos: number,
  cfg: Deepseek41Config,
  theta: number = cfg.ropeTheta,
  originalSeqLen: number = 0,
): Float32Array {
  const numHeads = cfg.numAttentionHeads;
  const headDim = cfg.headDim;
  const ropeDim = cfg.ropeHeadDim;
  const scale = 1 / Math.sqrt(headDim);
  const out = new Float32Array(numHeads * headDim);
  if (selected.length === 0) return out;
  const scores = new Float32Array(selected.length);
  for (let h = 0; h < numHeads; h++) {
    const qOff = h * headDim;
    let max = -Infinity;
    for (let t = 0; t < selected.length; t++) {
      const kv = (selected[t] as { kv: Float32Array }).kv;
      let dot = 0;
      for (let d = 0; d < headDim; d++) dot += (q[qOff + d] as number) * (kv[d] as number);
      scores[t] = dot * scale;
      if ((scores[t] as number) > max) max = scores[t] as number;
    }
    let sum = 0;
    for (let t = 0; t < selected.length; t++) {
      scores[t] = Math.exp((scores[t] as number) - max);
      sum += scores[t] as number;
    }
    // Attention sink: exp(sink - max) joins the denominator.
    sum += Math.exp((sinks[h] as number) - max);
    const inv = 1 / sum;
    const oOff = h * headDim;
    for (let t = 0; t < selected.length; t++) {
      const w = (scores[t] as number) * inv;
      if (w === 0) continue;
      const kv = (selected[t] as { kv: Float32Array }).kv;
      for (let d = 0; d < headDim; d++) out[oOff + d] += w * (kv[d] as number);
    }
  }
  // Un-rotate the output's rope tail (reference: apply_rotary_emb inverse),
  // with the layer's frequencies (see the docstring).
  rotateRopeTail(
    out,
    1,
    numHeads,
    headDim,
    ropeDim,
    [queryPos],
    theta,
    originalSeqLen,
    cfg.yarnFactor,
    cfg.yarnBetaFast,
    cfg.yarnBetaSlow,
    true,
  );
  return out;
}

// ---------------------------------------------------------------------------
// One CSA2 attention row + one Block
// ---------------------------------------------------------------------------

export interface AttentionRowOut {
  /** [hidden_size] attention output (after o_b_proj). */
  out: Float32Array;
  /** [hidden_size] hc-collapsed input to this layer (DSpark target capture). */
  layerInput: Float32Array;
  /** Compressed groups selected by the indexer this row (global indices). */
  selectedGroups: number[];
}

/**
 * One row of CSA2 attention (reference Attention.forward, single row).
 *
 * Steps: qr = q_norm(q_a(normed)); q = q_b(qr), rope tail rotated with
 * the MAIN frequencies; window KV = kv_norm(wkv(normed)), rope tail
 * rotated, appended to this layer's ring (visible window = last
 * `slidingWindow` positions incl. this one); if compress_ratio > 0 and
 * this layer is a kv_source, the compressor yields latents (pre-RoPE)
 * which are rotated with the COMPRESS frequencies and appended to the
 * shared cache, and the indexer appends index keys from them; if this
 * layer is an index_source the indexer selects top-k compressed groups
 * (candidate filtering per §0.2), otherwise the previous index source's
 * selection is reused; attention runs over [window | selected
 * compressed] with sinks; the output is un-rotated, grouped through
 * o_a (block-diagonal per o_group) and o_b.
 *
 * `compressLatent` is supplied by the caller when this layer is a
 * kv_source and its compressor produced latents for this row's chunk
 * (prefill: one call per chunk, not per row — see forwardBlockRows);
 * for single-row calls it is the latent for this row or null. The
 * window KV is always computed here, per row.
 */
export function csa2AttentionRowForward(
  normed: Float32Array,
  layerId: number,
  position: number,
  attn: Deepseek41AttentionWeights,
  state: Csa2State,
  cfg: Deepseek41Config,
  compressLatent: Float32Array | null,
  counters: PhaseCounters,
): AttentionRowOut {
  const dim = cfg.hiddenSize;
  const numHeads = cfg.numAttentionHeads;
  const headDim = cfg.headDim;
  const ropeDim = cfg.ropeHeadDim;
  const ratio = cfg.compressRatios[layerId] as number;
  const isKvSource = cfg.kvSourceLayerIds.includes(layerId);
  const isIndexSource = cfg.indexSourceLayerIds.includes(layerId);
  // The layer's frequencies (reference Attention.__init__): ratio>0
  // layers rotate q, window KV, and the output with the COMPRESS
  // frequencies (theta 160000 + YaRN when originalSeqLen > 0);
  // ratio-0 layers use plain theta 10000 with YaRN off. The compressed
  // latents / index keys below already used the compress frequencies;
  // q, the window KV, and the output un-rotation did not (spot-check
  // §5.4a) until this fix.
  const layerTheta = ratio > 0 ? cfg.compressRopeTheta : cfg.ropeTheta;
  const layerOrigSeqLen = ratio > 0 ? cfg.originalSeqLen : 0;

  // q path.
  const qrRaw = matmulTransposeB(normed, 1, dim, attn.qAProj, cfg.qLoraRank, dim);
  counters.params += attn.qAProj.length + attn.qANorm.length;
  const qr = rmsNorm(qrRaw, attn.qANorm, cfg.rmsNormEps);
  const qFlat = matmulTransposeB(qr, 1, cfg.qLoraRank, attn.qBProj, numHeads * headDim, cfg.qLoraRank);
  counters.params += attn.qBProj.length;
  const q = Float32Array.from(qFlat);
  rotateRopeTail(q, 1, numHeads, headDim, ropeDim, [position], layerTheta, layerOrigSeqLen, cfg.yarnFactor, cfg.yarnBetaFast, cfg.yarnBetaSlow, false);

  // Window KV: kv_norm(wkv(normed)), rope tail rotated, ring-append.
  const kvRaw = matmulTransposeB(normed, 1, dim, attn.kvProj, headDim, dim);
  counters.params += attn.kvProj.length + attn.kvNorm.length + attn.sinks.length;
  const kv = rmsNorm(kvRaw, attn.kvNorm, cfg.rmsNormEps);
  rotateRopeTail(kv, 1, 1, headDim, ropeDim, [position], layerTheta, layerOrigSeqLen, cfg.yarnFactor, cfg.yarnBetaFast, cfg.yarnBetaSlow, false);
  const winRows = state.windowKv[layerId] as { pos: number; kv: Float32Array }[];
  winRows.push({ pos: position, kv });
  while (winRows.length > cfg.slidingWindow) winRows.shift();

  // Shared compressed KV + index keys (kv_source layers only).
  if (ratio > 0 && isKvSource && compressLatent !== null) {
    const nGroups = compressLatent.length / headDim;
    const groupBase = state.compressedGroups.get(layerId) ?? 0;
    const comp = attn.compressor as Deepseek41CompressorWeights;
    const idx = attn.indexer as Deepseek41IndexerWeights | undefined;
    // The key weights are read once per chunk (one batched projection
    // in the reference); the per-group loop below only slices rows.
    if (idx !== undefined) counters.params += idx.kProj.length + idx.kNorm.length;
    for (let g = 0; g < nGroups; g++) {
      const latent = Float32Array.from(compressLatent.subarray(g * headDim, (g + 1) * headDim));
      const groupPos = (groupBase + g) * ratio;
      // A latent stands for the first token of its group.
      rotateRopeTail(latent, 1, 1, headDim, ropeDim, [groupPos], cfg.compressRopeTheta, cfg.originalSeqLen, cfg.yarnFactor, cfg.yarnBetaFast, cfg.yarnBetaSlow, false);
      state.compressedKv.push({ groupPos, kv: latent });
      if (idx !== undefined) {
        // Index key from the PRE-RoPE latent (reference: indexer runs
        // before the cache write rotates the latent).
        const preRope = Float32Array.from(compressLatent.subarray(g * headDim, (g + 1) * headDim));
        const kRaw = matmulTransposeB(preRope, 1, headDim, idx.kProj, cfg.indexHeadDim, headDim);
        const kFull = rmsNorm(kRaw, idx.kNorm, cfg.rmsNormEps);
        rotateRopeTail(kFull, 1, 1, cfg.indexHeadDim, Math.min(ropeDim, cfg.indexHeadDim), [groupPos], cfg.compressRopeTheta, cfg.originalSeqLen, cfg.yarnFactor, cfg.yarnBetaFast, cfg.yarnBetaSlow, false);
        state.indexKeys.push(kFull);
      }
    }
    state.compressedGroups.set(layerId, groupBase + nGroups);
    void comp;
  }

  // Indexer selection (index_source layers compute; others reuse).
  let selectedGroups: number[] = [];
  if (ratio > 0 && state.compressedKv.length > 0) {
    if (isIndexSource && attn.indexer !== undefined) {
      const idx = attn.indexer;
      const qIdxRaw = matmulTransposeB(qr, 1, cfg.qLoraRank, idx.qBProj, cfg.indexNHeads * cfg.indexHeadDim, cfg.qLoraRank);
      counters.params += idx.qBProj.length;
      const qIdx = Float32Array.from(qIdxRaw);
      rotateRopeTail(qIdx, 1, cfg.indexNHeads, cfg.indexHeadDim, Math.min(ropeDim, cfg.indexHeadDim), [position], cfg.compressRopeTheta, cfg.originalSeqLen, cfg.yarnFactor, cfg.yarnBetaFast, cfg.yarnBetaSlow, false);
      const headWRaw = matmulTransposeB(normed, 1, dim, idx.weightsProj, cfg.indexNHeads, dim);
      counters.params += idx.weightsProj.length;
      const headWeights = new Float32Array(cfg.indexNHeads);
      const hwScale = (1 / Math.sqrt(cfg.indexHeadDim)) * (1 / Math.sqrt(cfg.indexNHeads));
      for (let h = 0; h < cfg.indexNHeads; h++) headWeights[h] = (headWRaw[h] as number) * hwScale;
      // Only groups visible to this query: a group becomes visible
      // once the query has passed its LAST token (reference Indexer:
      // compress_lens = (pos+1)//ratio groups), i.e. groupPos + ratio - 1
      // <= position. The old rule (groupPos <= position) made each group
      // visible one row early in prefill (spot-check §5.4b).
      const visible = state.indexKeys.filter((_, gi) => (state.compressedKv[gi] as CompressedEntry).groupPos + ratio - 1 <= position);
      const visibleIdx: number[] = [];
      state.compressedKv.forEach((entry, gi) => {
        if (entry.groupPos + ratio - 1 <= position) visibleIdx.push(gi);
      });
      const res = indexerTopk(qIdx, headWeights, visible, position, cfg, {
        isCandidateSource: layerId === cfg.candidateSourceLayerId,
        usesCandidates: cfg.candidateSourceLayerId >= 0 && layerId > cfg.candidateSourceLayerId,
        candidates:
          state.candidates !== null
            ? visibleIdx.map((gi) => (state.candidates as boolean[])[gi] as boolean)
            : null,
      });
      // Map the visible-subset selection back to global group indices.
      selectedGroups = res.idxs.map((vi) => visibleIdx[vi] as number);
      state.topkIdxs = selectedGroups;
      if (res.candidates !== null) {
        // Expand the visible-subset candidate mask to the full cache.
        const full: boolean[] = new Array(state.compressedKv.length).fill(false);
        res.candidates.forEach((keep, vi) => {
          full[visibleIdx[vi] as number] = keep;
        });
        state.candidates = full;
      }
    } else {
      selectedGroups = state.topkIdxs;
    }
  }

  // Gather [window | selected compressed] and attend.
  const selected: { kv: Float32Array; pos: number }[] = [];
  for (const row of winRows) selected.push({ kv: row.kv, pos: row.pos });
  for (const gi of selectedGroups) {
    const entry = state.compressedKv[gi] as CompressedEntry;
    selected.push({ kv: entry.kv, pos: entry.groupPos });
  }
  const o = csa2AttentionRow(q, selected, attn.sinks, position, cfg, layerTheta, layerOrigSeqLen);

  // o_a (block-diagonal per group) then o_b.
  const groups = cfg.oGroups;
  const headsPerGroup = numHeads / groups;
  const rank = cfg.oLoraRank;
  const oGrouped = new Float32Array(groups * rank);
  counters.params += attn.oAProj.length + attn.oBProj.length;
  for (let g = 0; g < groups; g++) {
    // o_a weight for group g: [rank, headsPerGroup * headDim].
    const inSlice = o.subarray(g * headsPerGroup * headDim, (g + 1) * headsPerGroup * headDim);
    const wSlice = attn.oAProj.subarray(g * rank * headsPerGroup * headDim, (g + 1) * rank * headsPerGroup * headDim);
    const out = matmulTransposeB(inSlice, 1, headsPerGroup * headDim, wSlice, rank, headsPerGroup * headDim);
    oGrouped.set(out, g * rank);
  }
  const out = matmulTransposeB(oGrouped, 1, groups * rank, attn.oBProj, dim, groups * rank);
  return { out, layerInput: Float32Array.from(normed), selectedGroups };
}

/** Active-parameter counters for one phase (prefill or decode). */
export interface PhaseCounters {
  /** Weight elements touched (matmul reads). */
  params: number;
  /** Rows executed, by module (for the accounting assertions). */
  encoderRows: number;
  decoderRows: number;
  dsparkRows: number;
  /** Tokens processed in this phase. */
  tokens: number;
}

export function newPhaseCounters(): PhaseCounters {
  return { params: 0, encoderRows: 0, decoderRows: 0, dsparkRows: 0, tokens: 0 };
}

export interface BlockRowOut {
  /** [hc_mult * hidden_size] updated stream. */
  xHc: Float32Array;
  /** ffn_pre mix for the NEXT sublayer (the block's own FFN mix). */
  ffnPre: Float32Array;
  /** This block's attention input, hc-meaned (DSpark target capture). */
  attnInputMean: Float32Array;
}

/**
 * One row of one Block (reference Block.forward, single row).
 * Attention uses the pre_mix from the PREVIOUS sublayer; the FFN uses
 * this block's attn_pre. Engram (if the layer has one) runs BEFORE the
 * block, on the hc stream, and is applied by the caller — see
 * forwardBlockRow (this function takes the stream post-engram).
 *
 * `expertCache` is the serving fetch seam (Program C): when set, the
 * MoE step reads the router-selected experts through it (see
 * deepseekMoeForward); when undefined the reads go straight to the
 * layer's weights, exactly as before. The model methods pass
 * `this.expertCache` here.
 */
export function forwardBlockRow(
  xHc: Float32Array,
  preMix: Float32Array,
  layerId: number,
  position: number,
  layer: Deepseek41LayerWeights,
  state: Csa2State,
  cfg: Deepseek41Config,
  compressLatent: Float32Array | null,
  counters: PhaseCounters,
  expertCache?: ExpertCache,
): BlockRowOut {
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
  const moe = deepseekMoeForward(
    normedFfn,
    layer.moe,
    cfg,
    expertCache === undefined ? undefined : { layerId, cache: expertCache },
  );
  counters.params +=
    layer.moe.router.length + layer.moe.routerBias.length +
    moe.routing.indices.reduce((n, e) => n + (layer.moe.experts[e] as Deepseek41ExpertWeights).gate.length + (layer.moe.experts[e] as Deepseek41ExpertWeights).up.length + (layer.moe.experts[e] as Deepseek41ExpertWeights).down.length, 0) +
    layer.moe.sharedGate.length + layer.moe.sharedUp.length + layer.moe.sharedDown.length;
  x = hcPost(moe.out, x, ffnMix.post, ffnMix.comb, cfg);
  return { xHc: x, ffnPre: ffnMix.pre, attnInputMean };
}

// ---------------------------------------------------------------------------
// Model: CED prefill + decode, DSpark drafting, accounting
// ---------------------------------------------------------------------------

export interface Deepseek41ModelState {
  csa2: Csa2State;
  /** Compressed token ids in order (engram history). */
  tokenHistory: number[];
  /** Next absolute position (tokens processed so far). */
  position: number;
  /** Prompt length (prefill token count). */
  promptLen: number;
  /** Last decoder layer's attention input, hc-meaned (DSpark target). */
  lastAttnInputMean: Float32Array | null;
  /** DSpark draft layer's own window KV (main_x KVs), oldest first. */
  dsparkWindowKv: { pos: number; kv: Float32Array }[];
  prefill: PhaseCounters;
  decode: PhaseCounters;
  verify: PhaseCounters;
  engramLayout: EngramLayout;
}

export function newModelState(cfg: Deepseek41Config): Deepseek41ModelState {
  return {
    csa2: newCsa2State(cfg),
    tokenHistory: [],
    position: 0,
    promptLen: 0,
    lastAttnInputMean: null,
    dsparkWindowKv: [],
    prefill: newPhaseCounters(),
    decode: newPhaseCounters(),
    verify: newPhaseCounters(),
    engramLayout: buildEngramLayout(cfg),
  };
}

export function snapshotModelState(s: Deepseek41ModelState): Deepseek41ModelState {
  return {
    csa2: snapshotCsa2State(s.csa2),
    tokenHistory: [...s.tokenHistory],
    position: s.position,
    promptLen: s.promptLen,
    lastAttnInputMean: s.lastAttnInputMean === null ? null : Float32Array.from(s.lastAttnInputMean),
    dsparkWindowKv: [...s.dsparkWindowKv],
    prefill: { ...s.prefill },
    decode: { ...s.decode },
    verify: { ...s.verify },
    engramLayout: s.engramLayout,
  };
}

/**
 * The standalone DeepSeek-V4.1 model.
 *
 * Two schedules share the same weights and primitives:
 *
 * - CED schedule (this workstream's ORIGINAL demo definition, §0.2(h)):
 *   `prefill` runs the ENCODER layers over the whole prompt; the
 *   encoder's kv_source layer builds the shared compressed KV + index
 *   keys, which the decoder reads. `decodeStep` runs the DECODER layers
 *   only. This schedule is RETAINED for the traced mirror
 *   (src/bench/deepseek41-trace.ts) and the tests built on it
 *   (test/deepseek41-demo.test.ts, test/expert-cache.test.ts) — do not
 *   change its behaviour.
 * - Single-stack schedule (the SHIPPED schedule, docs/DEEPSEEK-V41.md
 *   §7): `prefillStack` / `decodeStepStack` run ALL backbone layers on
 *   every token in both phases, with incremental compression in decode
 *   (kv_source layers compress each decode token; a latent is yielded
 *   only when its group completes) and Engram on every layer that has
 *   one, in both phases. This is the schedule the serving path
 *   (src/server/deepseek41-serve.ts) runs. `generateStack` is its plain
 *   greedy generation; `generateStackWithDspark` adds the DSpark stage.
 *   The CED and stack schedules produce DIFFERENT tokens on the same
 *   weights (different computation) — that is expected, not a bug: the
 *   stack schedule is the shipped one, the CED schedule is the demo's
 *   original mechanism proof.
 *
 * lm_head scores the final normed output (hc-collapsed with the last
 * pre_mix).
 */
export class Deepseek41Model {
  readonly cfg: Deepseek41Config;
  readonly weights: Deepseek41ModelWeights;
  state: Deepseek41ModelState;
  /**
   * Set-difference LRU expert cache (Program C, V4+V7), or undefined
   * for the plain path (no cache: every expert read goes straight to
   * the weights). Set by the serving scheduler/factory
   * (src/server/deepseek41-serve.ts) when a cache capacity is
   * configured; the CED traced mirror (src/bench/deepseek41-trace.ts)
   * keeps its own per-run cache and does not use this field. The
   * cache is attached to the MODEL, not the state: a fresh state per
   * sequence (reset at prefill) does not flush it, so reuse carries
   * across sequences on the same serving context — as it would across
   * sequences on one compute donor. Attaching a cache never changes
   * the tokens (the cache returns the same weight arrays); it only
   * changes which expert reads count as fetches.
   */
  expertCache: ExpertCache | undefined = undefined;

  constructor(cfg: Deepseek41Config, weights: Deepseek41ModelWeights) {
    this.cfg = cfg;
    this.weights = weights;
    this.state = newModelState(cfg);
  }

  /** Embed one token id -> [hc_mult, hidden_size] hc stream. */
  embedTokenHc(tokenId: number): Float32Array {
    const dim = this.cfg.hiddenSize;
    const row = this.weights.embed.subarray(tokenId * dim, (tokenId + 1) * dim);
    const out = new Float32Array(this.cfg.hcMult * dim);
    for (let c = 0; c < this.cfg.hcMult; c++) out.set(row, c * dim);
    return out;
  }

  /** Greedy next-token id from decoder output (final norm + lm_head). */
  logitsFromDecoder(xHc: Float32Array, preMix: Float32Array): Float32Array {
    const collapsed = hcPre(xHc, preMix, this.cfg);
    const normed = rmsNorm(collapsed, this.weights.finalNorm, this.cfg.rmsNormEps);
    return matmulTransposeB(normed, 1, this.cfg.hiddenSize, this.weights.lmHead, this.cfg.vocabSize, this.cfg.hiddenSize);
  }

  static argmax(logits: Float32Array): number {
    let best = 0;
    let bestV = -Infinity;
    for (let i = 0; i < logits.length; i++) {
      if ((logits[i] as number) > bestV) {
        bestV = logits[i] as number;
        best = i;
      }
    }
    return best;
  }

  /**
   * Prefill: run the encoder layers over the prompt. One layer at a
   * time, positions in order (so KV appends are ordered); the
   * kv_source layer's compressor runs per chunk (here: the whole
   * prompt at once, ratio groups pooled inside compressorForward).
   * Returns the last prompt token id (the first decode input).
   */
  prefill(promptIds: number[]): number {
    const cfg = this.cfg;
    const st = this.state;
    if (promptIds.length === 0) throw new Error("prefill: empty prompt");
    st.promptLen = promptIds.length;
    st.prefill.tokens += promptIds.length;
    st.prefill.params += promptIds.length * cfg.hiddenSize; // embed rows
    // hc streams per position, starting from embeddings.
    let streams: Float32Array[] = promptIds.map((t) => this.embedTokenHc(t));
    let preMixes: Float32Array[] = promptIds.map(() => identityPreMix(cfg));
    st.tokenHistory.push(...promptIds);
    for (let li = 0; li < cfg.numEncoderLayers; li++) {
      const layer = this.weights.encoderLayers[li] as Deepseek41LayerWeights;
      const ratio = cfg.compressRatios[li] as number;
      const isKvSource = cfg.kvSourceLayerIds.includes(li);
      // Compressor latents for the whole prompt (kv_source only).
      let latents: Float32Array | null = null;
      if (ratio > 0 && isKvSource && layer.attn.compressor !== undefined) {
        const compState =
          st.csa2.compressorState.get(li) ?? newCompressorState(ratio, cfg.headDim);
        st.csa2.compressorState.set(li, compState);
        const normedRows = new Float32Array(promptIds.length * cfg.hiddenSize);
        for (let p = 0; p < promptIds.length; p++) {
          const collapsed = hcPre(streams[p] as Float32Array, preMixes[p] as Float32Array, cfg);
          normedRows.set(rmsNorm(collapsed, layer.inputNorm, cfg.rmsNormEps), p * cfg.hiddenSize);
        }
        latents = compressorForward(normedRows, promptIds.length, 0, ratio, layer.attn.compressor, compState, cfg);
        st.prefill.params +=
          layer.attn.compressor.kvProj.length + layer.attn.compressor.kvNorm.length +
          (layer.attn.compressor.wgate?.length ?? 0);
      }
      const nextStreams: Float32Array[] = [];
      const nextPreMixes: Float32Array[] = [];
      for (let p = 0; p < promptIds.length; p++) {
        let xHc = streams[p] as Float32Array;
        // Engram writes into the residual stream before the block.
        if (layer.engram !== undefined && cfg.engramLayerIds.includes(li)) {
          const table = this.weights.engramTables.get(li);
          if (table === undefined) throw new Error(`prefill: engram table missing for layer ${li}`);
          const hashIds = engramHashIds(st.tokenHistory, p, st.engramLayout, cfg);
          const li2 = st.engramLayout.layerIds.indexOf(li);
          const cols = (cfg.engramMaxNgramSize - 1) * cfg.engramNHeads;
          const layerHashes = hashIds.subarray(li2 * cols, (li2 + 1) * cols);
          xHc = engramForward(xHc, layerHashes, table, layer.engram, cfg);
          st.prefill.params += layer.engram.wkv.length + layer.engram.qWeight.length + layer.engram.kWeight.length;
        }
        // Only the FIRST row of a chunk carries the latents (they were
        // computed for the whole chunk); later rows pass null so the
        // cache is appended exactly once.
        const out = forwardBlockRow(
          xHc,
          preMixes[p] as Float32Array,
          li,
          p,
          layer,
          st.csa2,
          cfg,
          p === 0 ? latents : null,
          st.prefill,
          this.expertCache,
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

  /**
   * One decode step: run the decoder layers on `tokenId` at the
   * current position and return the greedy next-token id + logits.
   * `counters` selects which phase the weight reads are charged to
   * (decode for real generation, verify for speculative checks).
   */
  decodeStep(tokenId: number, counters?: PhaseCounters): { nextToken: number; logits: Float32Array } {
    const cfg = this.cfg;
    const st = this.state;
    const ctr = counters ?? st.decode;
    const pos = st.position;
    ctr.tokens++;
    ctr.params += cfg.hiddenSize; // embed row
    st.tokenHistory.push(tokenId);
    let xHc = this.embedTokenHc(tokenId);
    let preMix = identityPreMix(cfg);
    for (let di = 0; di < cfg.numDecoderLayers; di++) {
      const li = cfg.numEncoderLayers + di;
      const layer = this.weights.decoderLayers[di] as Deepseek41LayerWeights;
      const out = forwardBlockRow(xHc, preMix, li, pos, layer, st.csa2, cfg, null, ctr, this.expertCache);
      ctr.decoderRows++;
      if (di === cfg.numDecoderLayers - 1) st.lastAttnInputMean = out.attnInputMean;
      xHc = out.xHc;
      preMix = out.ffnPre;
    }
    ctr.params += this.weights.lmHead.length + this.weights.finalNorm.length;
    const logits = this.logitsFromDecoder(xHc, preMix);
    st.position = pos + 1;
    return { nextToken: Deepseek41Model.argmax(logits), logits };
  }

  /**
   * Greedy generation without DSpark: prefill, then decode steps until
   * maxTokens or EOS. Returns generated ids (excluding the prompt).
   */
  generate(promptIds: number[], maxTokens: number, eosId?: number): number[] {
    const lastPrompt = this.prefill(promptIds);
    const out: number[] = [];
    let input = lastPrompt;
    for (let i = 0; i < maxTokens; i++) {
      const { nextToken } = this.decodeStep(input);
      out.push(nextToken);
      if (eosId !== undefined && nextToken === eosId) break;
      input = nextToken;
    }
    return out;
  }

  // -------------------------------------------------------------------------
  // Single-stack schedule (§7 shipped schedule — the serving path).
  // -------------------------------------------------------------------------

  /**
   * Single-stack prefill: run ALL backbone layers over the prompt, one
   * layer at a time, positions in order. Unlike the CED `prefill`
   * (encoder layers only), every layer runs here, so the compressed KV
   * and index keys are built by every kv_source layer in the stack and
   * every layer's window KV holds the prompt.
   *
   * Reference order per layer (unlike the CED prefill, whose compressor
   * reads the PRE-Engram stream — a known deviation, see §0.6):
   * Engram first (post-Engram streams for all rows), then the
   * compressor over the post-Engram normed rows for the whole chunk,
   * then the row loop over the post-Engram streams. The compressor's
   * partial-group state and the shared compressed KV are continuous
   * with `decodeStepStack` below: a group left partial by the prefill
   * completes on a later decode token.
   * Returns the last prompt token id (the first decode input).
   */
  prefillStack(promptIds: number[]): number {
    const cfg = this.cfg;
    const st = this.state;
    if (promptIds.length === 0) throw new Error("prefillStack: empty prompt");
    st.promptLen = promptIds.length;
    st.prefill.tokens += promptIds.length;
    st.prefill.params += promptIds.length * cfg.hiddenSize; // embed rows
    st.tokenHistory.push(...promptIds);
    const layers = allBackboneLayers(this.weights);
    let streams: Float32Array[] = promptIds.map((t) => this.embedTokenHc(t));
    let preMixes: Float32Array[] = promptIds.map(() => identityPreMix(cfg));
    for (let li = 0; li < layers.length; li++) {
      const layer = layers[li] as Deepseek41LayerWeights;
      const ratio = cfg.compressRatios[li] as number;
      const isKvSource = cfg.kvSourceLayerIds.includes(li);
      // Post-Engram streams for all rows (Engram runs before the block).
      const postStreams: Float32Array[] = [];
      for (let p = 0; p < promptIds.length; p++) {
        let xHc = streams[p] as Float32Array;
        if (layer.engram !== undefined && cfg.engramLayerIds.includes(li)) {
          const table = this.weights.engramTables.get(li);
          if (table === undefined) throw new Error(`prefillStack: engram table missing for layer ${li}`);
          const hashIds = engramHashIds(st.tokenHistory, p, st.engramLayout, cfg);
          const li2 = st.engramLayout.layerIds.indexOf(li);
          const cols = (cfg.engramMaxNgramSize - 1) * cfg.engramNHeads;
          const layerHashes = hashIds.subarray(li2 * cols, (li2 + 1) * cols);
          xHc = engramForward(xHc, layerHashes, table, layer.engram, cfg);
          st.prefill.params += layer.engram.wkv.length + layer.engram.qWeight.length + layer.engram.kWeight.length;
        }
        postStreams.push(xHc);
      }
      // Compressor latents for the whole prompt (kv_source only), from
      // the post-Engram normed rows.
      let latents: Float32Array | null = null;
      if (ratio > 0 && isKvSource && layer.attn.compressor !== undefined) {
        const compState =
          st.csa2.compressorState.get(li) ?? newCompressorState(ratio, cfg.headDim);
        st.csa2.compressorState.set(li, compState);
        const normedRows = new Float32Array(promptIds.length * cfg.hiddenSize);
        for (let p = 0; p < promptIds.length; p++) {
          const collapsed = hcPre(postStreams[p] as Float32Array, preMixes[p] as Float32Array, cfg);
          normedRows.set(rmsNorm(collapsed, layer.inputNorm, cfg.rmsNormEps), p * cfg.hiddenSize);
        }
        latents = compressorForward(normedRows, promptIds.length, 0, ratio, layer.attn.compressor, compState, cfg);
        st.prefill.params +=
          layer.attn.compressor.kvProj.length + layer.attn.compressor.kvNorm.length +
          (layer.attn.compressor.wgate?.length ?? 0);
      }
      const nextStreams: Float32Array[] = [];
      const nextPreMixes: Float32Array[] = [];
      for (let p = 0; p < promptIds.length; p++) {
        // Only the FIRST row of a chunk carries the latents (they were
        // computed for the whole chunk); later rows pass null so the
        // cache is appended exactly once.
        const out = forwardBlockRow(
          postStreams[p] as Float32Array,
          preMixes[p] as Float32Array,
          li,
          p,
          layer,
          st.csa2,
          cfg,
          p === 0 ? latents : null,
          st.prefill,
          this.expertCache,
        );
        if (li < cfg.numEncoderLayers) st.prefill.encoderRows++;
        else st.prefill.decoderRows++;
        nextStreams.push(out.xHc);
        nextPreMixes.push(out.ffnPre);
      }
      streams = nextStreams;
      preMixes = nextPreMixes;
    }
    st.position = promptIds.length;
    return promptIds[promptIds.length - 1] as number;
  }

  /**
   * One single-stack decode step: run ALL backbone layers on `tokenId`
   * at the current position and return the greedy next-token id +
   * logits. `counters` selects which phase the weight reads are
   * charged to (decode for real generation, verify for speculative
   * checks).
   *
   * Two things the CED `decodeStep` does not do, because its decoder
   * layers own no compressor or Engram: (a) Engram runs before the
   * block on every layer that has one (layer 1 in the demo), in the
   * reference order (Engram, then norm, then compressor, then
   * attention); (b) kv_source layers compress this token's normed
   * attention input incrementally — the compressor state carries the
   * partial group across the prefill/decode split, and a latent is
   * yielded (and its index key built) only when the group completes.
   * Without (b) the compressed KV would freeze at prefill and the
   * model could never attend to its own generated tokens through it.
   */
  decodeStepStack(tokenId: number, counters?: PhaseCounters): { nextToken: number; logits: Float32Array } {
    const cfg = this.cfg;
    const st = this.state;
    const ctr = counters ?? st.decode;
    const pos = st.position;
    ctr.tokens++;
    ctr.params += cfg.hiddenSize; // embed row
    st.tokenHistory.push(tokenId);
    let xHc = this.embedTokenHc(tokenId);
    let preMix = identityPreMix(cfg);
    const layers = allBackboneLayers(this.weights);
    for (let li = 0; li < layers.length; li++) {
      const layer = layers[li] as Deepseek41LayerWeights;
      const ratio = cfg.compressRatios[li] as number;
      // Engram writes into the residual stream before the block.
      if (layer.engram !== undefined && cfg.engramLayerIds.includes(li)) {
        const table = this.weights.engramTables.get(li);
        if (table === undefined) throw new Error(`decodeStepStack: engram table missing for layer ${li}`);
        const hashIds = engramHashIds(st.tokenHistory, pos, st.engramLayout, cfg);
        const li2 = st.engramLayout.layerIds.indexOf(li);
        const cols = (cfg.engramMaxNgramSize - 1) * cfg.engramNHeads;
        const layerHashes = hashIds.subarray(li2 * cols, (li2 + 1) * cols);
        xHc = engramForward(xHc, layerHashes, table, layer.engram, cfg);
        ctr.params += layer.engram.wkv.length + layer.engram.qWeight.length + layer.engram.kWeight.length;
      }
      // Incremental compression for this token (kv_source layers only).
      // The normed input is the same one forwardBlockRow will use
      // (post-Engram hc-collapsed input, input_layernorm) — computed
      // twice, identically, so the compressor and the attention agree.
      let latent: Float32Array | null = null;
      if (ratio > 0 && cfg.kvSourceLayerIds.includes(li) && layer.attn.compressor !== undefined) {
        const normed = rmsNorm(hcPre(xHc, preMix, cfg), layer.inputNorm, cfg.rmsNormEps);
        const compState =
          st.csa2.compressorState.get(li) ?? newCompressorState(ratio, cfg.headDim);
        st.csa2.compressorState.set(li, compState);
        latent = compressorForward(normed, 1, pos, ratio, layer.attn.compressor, compState, cfg);
        ctr.params +=
          layer.attn.compressor.kvProj.length + layer.attn.compressor.kvNorm.length +
          (layer.attn.compressor.wgate?.length ?? 0);
      }
      const out = forwardBlockRow(xHc, preMix, li, pos, layer, st.csa2, cfg, latent, ctr, this.expertCache);
      if (li < cfg.numEncoderLayers) ctr.encoderRows++;
      else ctr.decoderRows++;
      if (li === layers.length - 1) st.lastAttnInputMean = out.attnInputMean;
      xHc = out.xHc;
      preMix = out.ffnPre;
    }
    ctr.params += this.weights.lmHead.length + this.weights.finalNorm.length;
    const logits = this.logitsFromDecoder(xHc, preMix);
    st.position = pos + 1;
    return { nextToken: Deepseek41Model.argmax(logits), logits };
  }

  /**
   * Greedy generation on the single-stack schedule: prefillStack, then
   * decodeStepStack until maxTokens or EOS. Returns generated ids
   * (excluding the prompt).
   */
  generateStack(promptIds: number[], maxTokens: number, eosId?: number): number[] {
    const lastPrompt = this.prefillStack(promptIds);
    const out: number[] = [];
    let input = lastPrompt;
    for (let i = 0; i < maxTokens; i++) {
      const { nextToken } = this.decodeStepStack(input);
      out.push(nextToken);
      if (eosId !== undefined && nextToken === eosId) break;
      input = nextToken;
    }
    return out;
  }

  /**
   * Greedy generation on the single-stack schedule WITH DSpark
   * verification: prefillStack, then dsparkRound per round with the
   * stack decode step. Returns the generated ids plus the measured
   * draft/accept counts. Tokens are identical to `generateStack` (S1a
   * greedy exactness) — the DSpark test in test/deepseek41-demo.test.ts
   * asserts that for the CED schedule, and the serving test asserts it
   * for this one.
   */
  generateStackWithDspark(
    promptIds: number[],
    maxTokens: number,
    eosId?: number,
  ): { tokens: number[]; drafted: number; accepted: number } {
    const lastPrompt = this.prefillStack(promptIds);
    const tokens: number[] = [];
    let drafted = 0;
    let accepted = 0;
    let input = lastPrompt;
    const stepFn = (tokenId: number, counters?: PhaseCounters): { nextToken: number; logits: Float32Array } =>
      this.decodeStepStack(tokenId, counters);
    while (tokens.length < maxTokens) {
      const round = dsparkRound(this, input, maxTokens - tokens.length, eosId, stepFn);
      tokens.push(...round.tokens);
      drafted += round.drafted;
      accepted += round.accepted;
      if (round.hitEos) break;
      input = round.nextInput;
    }
    return { tokens, drafted, accepted };
  }

  /** Per-phase active-parameter accounting (weight elements touched). */
  accounting(): {
    prefillParamsPerToken: number;
    decodeParamsPerToken: number;
    prefillEncoderRows: number;
    prefillDecoderRows: number;
    decodeEncoderRows: number;
    decodeDecoderRows: number;
    /** Prefill rows across the whole backbone (encoder + decoder rows). */
    prefillBackboneRows: number;
    /** Decode rows across the whole backbone. */
    decodeBackboneRows: number;
  } {
    const st = this.state;
    return {
      prefillParamsPerToken: st.prefill.tokens > 0 ? st.prefill.params / st.prefill.tokens : 0,
      decodeParamsPerToken: st.decode.tokens > 0 ? st.decode.params / st.decode.tokens : 0,
      prefillEncoderRows: st.prefill.encoderRows,
      prefillDecoderRows: st.prefill.decoderRows,
      decodeEncoderRows: st.decode.encoderRows,
      decodeDecoderRows: st.decode.decoderRows,
      prefillBackboneRows: st.prefill.encoderRows + st.prefill.decoderRows,
      decodeBackboneRows: st.decode.encoderRows + st.decode.decoderRows,
    };
  }
}

// ---------------------------------------------------------------------------
// DSpark drafting (reference DSparkBlock + forward_spec)
// ---------------------------------------------------------------------------

export interface DsparkDraft {
  /** output_ids: [input token, draft_1 .. draft_blockSize]. */
  outputIds: number[];
  /** Per-draft-position logits [blockSize, vocab]. */
  logits: Float32Array[];
  /** Confidence scores [blockSize]. */
  confidence: Float32Array;
}

/**
 * DSpark draft for one decode position. mainHidden is the concat of
 * the target layers' attention inputs (hc-meaned, here just the last
 * decoder layer's); inputId is the token just fed to the main model.
 * Prefill (startPos 0) only seeds the draft layer's window KV from
 * main_x and returns null (reference DSparkBlock.forward).
 *
 * The draft layer's attention (DSparkAttention) reads main_x's window
 * KV plus the draft block's own KV; its MoE is the stage's own MoE.
 * Draft tokens are sampled greedily (temperature 0) with the Markov
 * head's logits bias added per position; confidence comes from the
 * confidence head over [hidden | markov embed].
 */
export function dsparkForwardSpec(
  model: Deepseek41Model,
  mainHidden: Float32Array,
  inputId: number,
  startPos: number,
): DsparkDraft | null {
  const cfg = model.cfg;
  const st = model.state;
  const stage = model.weights.dspark[0] as Deepseek41DsparkWeights | undefined;
  if (stage === undefined) throw new Error("dsparkForwardSpec: no DSpark stage loaded");
  const blockSize = cfg.dsparkBlockSize;
  const dim = cfg.hiddenSize;
  // main_x = main_norm(main_proj(main_hidden)).
  const mainXRaw = matmulTransposeB(mainHidden, 1, dim * cfg.dsparkTargetLayerIds.length, stage.mainProj, dim, dim * cfg.dsparkTargetLayerIds.length);
  const mainX = rmsNorm(mainXRaw, stage.mainNorm, cfg.rmsNormEps);
  const layer = stage.layer;
  if (startPos === 0) {
    // Prefill: seed the draft window KV from main_x, no draft output.
    const kvRaw = matmulTransposeB(mainX, 1, dim, layer.attn.kvProj, cfg.headDim, dim);
    const kv = rmsNorm(kvRaw, layer.attn.kvNorm, cfg.rmsNormEps);
    rotateRopeTail(kv, 1, 1, cfg.headDim, cfg.ropeHeadDim, [0], cfg.ropeTheta, 0, cfg.yarnFactor, cfg.yarnBetaFast, cfg.yarnBetaSlow, false);
    st.dsparkWindowKv.push({ pos: 0, kv });
    return null;
  }
  // Decode: the current main_x KV joins the draft layer's window ring
  // (reference DSparkAttention writes main_kv at start_pos % win).
  const mainKvRaw = matmulTransposeB(mainX, 1, dim, layer.attn.kvProj, cfg.headDim, dim);
  const mainKv = rmsNorm(mainKvRaw, layer.attn.kvNorm, cfg.rmsNormEps);
  rotateRopeTail(mainKv, 1, 1, cfg.headDim, cfg.ropeHeadDim, [startPos], cfg.ropeTheta, 0, cfg.yarnFactor, cfg.yarnBetaFast, cfg.yarnBetaSlow, false);
  st.dsparkWindowKv.push({ pos: startPos, kv: mainKv });
  while (st.dsparkWindowKv.length > cfg.slidingWindow) st.dsparkWindowKv.shift();
  // Draft input ids: [input, noise, noise, ...].
  const draftIds: number[] = [inputId];
  for (let i = 1; i < blockSize; i++) draftIds.push(cfg.dsparkNoiseTokenId);
  let xHc = new Float32Array(blockSize * cfg.hcMult * dim);
  for (let b = 0; b < blockSize; b++) {
    const row = model.weights.embed.subarray((draftIds[b] as number) * dim, ((draftIds[b] as number) + 1) * dim);
    for (let c = 0; c < cfg.hcMult; c++) xHc.set(row, (b * cfg.hcMult + c) * dim);
  }
  // Draft block: attention over [main window KV | block KV], then MoE.
  // The draft block runs as one chunk: each draft row attends the main
  // window (positions < startPos) plus earlier draft rows in the block.
  const draftKvRows: { pos: number; kv: Float32Array }[] = [];
  let preMix = identityPreMix(cfg);
  let blockOut: Float32Array[] = [];
  for (let b = 0; b < blockSize; b++) {
    const pos = startPos + b;
    const rowHc = xHc.subarray(b * cfg.hcMult * dim, (b + 1) * cfg.hcMult * dim);
    const attnMix = hcMixes(rowHc, layer.hcAttnFn, layer.hcAttnScale, layer.hcAttnBase, cfg);
    const attnIn = hcPre(rowHc, preMix, cfg);
    const normed = rmsNorm(attnIn, layer.inputNorm, cfg.rmsNormEps);
    // q from the draft row; KV from main_x (window) + draft rows so far.
    const qrRaw = matmulTransposeB(normed, 1, dim, layer.attn.qAProj, cfg.qLoraRank, dim);
    const qr = rmsNorm(qrRaw, layer.attn.qANorm, cfg.rmsNormEps);
    const qFlat = matmulTransposeB(qr, 1, cfg.qLoraRank, layer.attn.qBProj, cfg.numAttentionHeads * cfg.headDim, cfg.qLoraRank);
    const q = Float32Array.from(qFlat);
    rotateRopeTail(q, 1, cfg.numAttentionHeads, cfg.headDim, cfg.ropeHeadDim, [pos], cfg.ropeTheta, 0, cfg.yarnFactor, cfg.yarnBetaFast, cfg.yarnBetaSlow, false);
    const kvRaw = matmulTransposeB(normed, 1, dim, layer.attn.kvProj, cfg.headDim, dim);
    const kv = rmsNorm(kvRaw, layer.attn.kvNorm, cfg.rmsNormEps);
    rotateRopeTail(kv, 1, 1, cfg.headDim, cfg.ropeHeadDim, [pos], cfg.ropeTheta, 0, cfg.yarnFactor, cfg.yarnBetaFast, cfg.yarnBetaSlow, false);
    draftKvRows.push({ pos, kv });
    // Window = the draft layer's own ring (main_x KVs) + this block's
    // rows so far (reference get_dspark_topk_idxs).
    const selected: { kv: Float32Array; pos: number }[] = [];
    for (const row of st.dsparkWindowKv) selected.push({ kv: row.kv, pos: row.pos });
    for (const row of draftKvRows) selected.push({ kv: row.kv, pos: row.pos });
    const o = csa2AttentionRow(q, selected, layer.attn.sinks, pos, cfg);
    const groups = cfg.oGroups;
    const headsPerGroup = cfg.numAttentionHeads / groups;
    const rank = cfg.oLoraRank;
    const oGrouped = new Float32Array(groups * rank);
    for (let g = 0; g < groups; g++) {
      const inSlice = o.subarray(g * headsPerGroup * cfg.headDim, (g + 1) * headsPerGroup * cfg.headDim);
      const wSlice = layer.attn.oAProj.subarray(g * rank * headsPerGroup * cfg.headDim, (g + 1) * rank * headsPerGroup * cfg.headDim);
      oGrouped.set(matmulTransposeB(inSlice, 1, headsPerGroup * cfg.headDim, wSlice, rank, headsPerGroup * cfg.headDim), g * rank);
    }
    const attnOut = matmulTransposeB(oGrouped, 1, groups * rank, layer.attn.oBProj, dim, groups * rank);
    let x = hcPost(attnOut, rowHc, attnMix.post, attnMix.comb, cfg);
    const ffnMix = hcMixes(x, layer.hcFfnFn, layer.hcFfnScale, layer.hcFfnBase, cfg);
    const ffnIn = hcPre(x, attnMix.pre, cfg);
    const normedFfn = rmsNorm(ffnIn, layer.postNorm, cfg.rmsNormEps);
    // The draft stage is its own MoE layer (id = numBackboneLayers):
    // its per-token expert reads go through the same cache as the
    // backbone's, under that layer id, so the draft's fetches are
    // counted in the same serving fetch accounting.
    const moe = deepseekMoeForward(
      normedFfn,
      layer.moe,
      cfg,
      model.expertCache === undefined
        ? undefined
        : { layerId: numBackboneLayers(cfg), cache: model.expertCache },
    );
    x = hcPost(moe.out, x, ffnMix.post, ffnMix.comb, cfg);
    preMix = ffnMix.pre;
    blockOut.push(x);
  }
  // Head: logits per draft position, Markov bias, greedy sample.
  const outputIds: number[] = [inputId];
  const logitsOut: Float32Array[] = [];
  const markovEmbeds: Float32Array[] = [];
  for (let b = 0; b < blockSize; b++) {
    const collapsed = hcPre(blockOut[b] as Float32Array, preMix, cfg);
    const normed = rmsNorm(collapsed, stage.norm, cfg.rmsNormEps);
    const logits = matmulTransposeB(normed, 1, dim, model.weights.lmHead, cfg.vocabSize, dim);
    // Markov head: bias from the previous output token.
    const prevId = outputIds[b] as number;
    const markovEmbed = stage.markovEmbed.subarray(prevId * cfg.dsparkMarkovRank, (prevId + 1) * cfg.dsparkMarkovRank);
    markovEmbeds.push(Float32Array.from(markovEmbed));
    const bias = matmulTransposeB(markovEmbed, 1, cfg.dsparkMarkovRank, stage.markovHead, cfg.vocabSize, cfg.dsparkMarkovRank);
    for (let i = 0; i < logits.length; i++) logits[i] = (logits[i] as number) + (bias[i] as number);
    logitsOut.push(logits);
    outputIds.push(Deepseek41Model.argmax(logits));
  }
  // Confidence: proj([hidden | markov embed]) per draft position.
  const confidence = new Float32Array(blockSize);
  for (let b = 0; b < blockSize; b++) {
    const collapsed = hcPre(blockOut[b] as Float32Array, preMix, cfg);
    const joined = new Float32Array(dim + cfg.dsparkMarkovRank);
    joined.set(collapsed, 0);
    joined.set(markovEmbeds[b] as Float32Array, dim);
    const c = matmulTransposeB(joined, 1, dim + cfg.dsparkMarkovRank, stage.confidenceProj, 1, dim + cfg.dsparkMarkovRank);
    confidence[b] = c[0] as number;
  }
  return { outputIds, logits: logitsOut, confidence };
}

/**
 * One DSpark draft+verify round (the loop body of generateWithDspark,
 * shared by the CED and single-stack schedules).
 *
 * `input` is the last emitted token; the round feeds it to the main
 * model (one step via `stepFn`), which emits t; DSpark drafts d1..dK
 * (predictions for the positions after t); verification feeds t, then
 * each accepted draft, one token at a time, comparing the main model's
 * prediction after each feed with the next draft token. A match accepts
 * the draft; a mismatch emits the main model's prediction as the
 * correction token and ends the round. If all K drafts are accepted,
 * one extra feed of dK yields a bonus token. No state rollback is
 * needed: every feed is of an already-emitted token, so the KV stays
 * consistent in both the accept and reject paths (the single-token-feed
 * form of S1; a batched verifier would need the snapshot/restore
 * helpers above).
 *
 * `stepFn` is the schedule's decode step (`decodeStep` for CED,
 * `decodeStepStack` for the single-stack schedule); the verify feeds
 * charge the `verify` counters. `remaining` caps the round's output
 * (the main token always emits; drafts/bonus only while budget
 * remains). Returns the emitted ids (main token first), the draft /
 * accept counts, the token to feed next, and whether EOS was hit.
 */
export interface DsparkRoundResult {
  tokens: number[];
  drafted: number;
  accepted: number;
  nextInput: number;
  hitEos: boolean;
}

export function dsparkRound(
  model: Deepseek41Model,
  input: number,
  remaining: number,
  eosId: number | undefined,
  stepFn: (
    tokenId: number,
    counters?: PhaseCounters,
  ) => { nextToken: number; logits: Float32Array },
): DsparkRoundResult {
  const cfg = model.cfg;
  const step = stepFn(input);
  const tokens: number[] = [step.nextToken];
  if (eosId !== undefined && step.nextToken === eosId) {
    return { tokens, drafted: 0, accepted: 0, nextInput: step.nextToken, hitEos: true };
  }
  if (remaining <= 1) {
    return { tokens, drafted: 0, accepted: 0, nextInput: step.nextToken, hitEos: false };
  }
  const mainHidden = model.state.lastAttnInputMean;
  if (mainHidden === null) {
    return { tokens, drafted: 0, accepted: 0, nextInput: step.nextToken, hitEos: false };
  }
  const draft = dsparkForwardSpec(model, mainHidden, step.nextToken, model.state.position);
  if (draft === null) {
    return { tokens, drafted: 0, accepted: 0, nextInput: step.nextToken, hitEos: false };
  }
  const drafted = cfg.dsparkBlockSize;
  let accepted = 0;
  let prev = step.nextToken;
  let hitEos = false;
  for (let i = 1; i < draft.outputIds.length; i++) {
    if (tokens.length >= remaining) break;
    const draftTok = draft.outputIds[i] as number;
    const verify = stepFn(prev, model.state.verify);
    if (verify.nextToken === draftTok) {
      accepted++;
      tokens.push(draftTok);
      if (eosId !== undefined && draftTok === eosId) {
        prev = draftTok;
        hitEos = true;
        break;
      }
      prev = draftTok;
      if (tokens.length >= remaining) break;
      if (i === draft.outputIds.length - 1) {
        // All drafts accepted: one extra feed of the last draft
        // yields the S1 bonus token.
        const bonus = stepFn(prev, model.state.verify);
        tokens.push(bonus.nextToken);
        prev = bonus.nextToken;
        if (eosId !== undefined && bonus.nextToken === eosId) hitEos = true;
      }
    } else {
      // Mismatch: the main model's prediction is the correction.
      tokens.push(verify.nextToken);
      prev = verify.nextToken;
      if (eosId !== undefined && verify.nextToken === eosId) hitEos = true;
      break;
    }
  }
  return { tokens, drafted, accepted, nextInput: prev, hitEos };
}

/**
 * Greedy generation WITH DSpark verification (S1 greedy path).
 * Prefill, then one dsparkRound per round until maxTokens or EOS.
 * Returns the generated ids plus the measured draft/accept counts.
 */
export function generateWithDspark(
  model: Deepseek41Model,
  promptIds: number[],
  maxTokens: number,
  eosId?: number,
): { tokens: number[]; drafted: number; accepted: number } {
  const lastPrompt = model.prefill(promptIds);
  const tokens: number[] = [];
  let drafted = 0;
  let accepted = 0;
  let input = lastPrompt;
  const stepFn = (
    tokenId: number,
    counters?: PhaseCounters,
  ): { nextToken: number; logits: Float32Array } => model.decodeStep(tokenId, counters);
  while (tokens.length < maxTokens) {
    const round = dsparkRound(model, input, maxTokens - tokens.length, eosId, stepFn);
    tokens.push(...round.tokens);
    drafted += round.drafted;
    accepted += round.accepted;
    if (round.hitEos) break;
    input = round.nextInput;
  }
  return { tokens, drafted, accepted };
}
