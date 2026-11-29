/**
 * src/engine/deepseek41-demo.ts — generate the DeepSeek-V4.1-shaped demo model.
 *
 * Writes a DeepseekV41ForCausalLM model into models/deepseek41-demo/:
 *   config.json, tokenizer.json, model.safetensors (single shard, float32)
 *
 * Spec (the exact spec fixed in src/engine/deepseek41.ts §0.3 — do not
 * change without coordinating): hidden 256, CED 2 encoder + 2 decoder
 * layers, 8 routed experts per MoE layer (top-2) + 1 shared expert,
 * moe_intermediate_size 64, intermediate_size 512 (unused, all layers
 * MoE), 4 attention heads, head_dim 64, qk_rope_head_dim 16,
 * q_lora_rank 64, o_groups 2, o_lora_rank 32, index_n_heads 4,
 * index_head_dim 16, index_topk 8, candidate_topk_blocks 16,
 * candidate_block_size 8, sliding window 16, vocab 1024,
 * rms_norm_eps 1e-20, rope_theta 10000, compress_rope_theta 160000,
 * YaRN on (original_seq_len 65536, matching the shipped inference
 * config — see deepseek41.ts §0.2(d)), compress_ratios [0, 2, 1, 1, 0], kv_source [1],
 * index_source [1, 2], candidate_source 2, hc_mult 4, Engram on layer 1
 * only (max_ngram 2, 2 heads, head_dim 16, table 512x16), DSpark 1 draft
 * layer (id 4) targeting decoder layer 3, block_size 2.
 *
 * Weights are random (seeded, deterministic) — generated text will be
 * incoherent. That is expected: the demo proves the CED/CSA2/mHC/
 * Engram/DSpark pipeline end to end at small scale, not that random
 * weights know English. Tensor names follow the real DeepSeek-V4.1
 * checkpoint (models/deepseek41/model.safetensors.index.json): q_a_proj,
 * q_b_proj, kv_proj, o_a_proj/o_b_proj, sinks, compressor.{kv_proj,
 * kv_norm, wgate}, indexer.{q_b_proj, k_proj, k_norm, weights_proj},
 * attn_hc/ffn_hc.{fn, base, scale}, mlp.gate.weight (+
 * e_score_correction_bias), mlp.experts.{gate_up_proj, down_proj}
 * (FUSED gate+up, §0.2(f) of deepseek41.ts), mlp.shared_experts.*,
 * engram.{wkv, q_weight, k_weight}, model.engram_tables.1.{weight,
 * weight_scale_inv}. The DSpark stage (layer 4) has no counterpart in
 * the real index (§0.2(e)); its extra tensors use a `dspark.*`
 * namespace invented for the demo and documented as such.
 *
 * Usage: node src/engine/deepseek41-demo.ts [outDir]
 * (Run from the repo root; the harness and bench import DEEPSEEK41_DEMO_CONFIG.)
 */
import * as fs from "node:fs";
import * as path from "node:path";
import { pathToFileURL } from "node:url";
import { writeSafetensorsFile } from "../model/manifest.ts";
import type { TensorToWrite } from "../model/manifest.ts";
import { ByteLevelTokenizer, saveTokenizer } from "../model/tokenizer.ts";
import type { Deepseek41Config } from "./deepseek41.ts";

/** The fixed demo spec, as a Deepseek41Config (see deepseek41.ts §0.3). */
export const DEEPSEEK41_DEMO_CONFIG: Deepseek41Config = {
  hiddenSize: 256,
  numEncoderLayers: 2,
  numDecoderLayers: 2,
  numAttentionHeads: 4,
  headDim: 64,
  ropeHeadDim: 16,
  qLoraRank: 64,
  oGroups: 2,
  oLoraRank: 32,
  vocabSize: 1024,
  rmsNormEps: 1e-20,
  ropeTheta: 10000,
  compressRopeTheta: 160000,
  // YaRN on: the shipped inference config applies YaRN for
  // compressed-KV positions (original_seq_len 65536; see
  // deepseek41.ts §0.2(d)). Matches rope_parameters.compress.
  // original_max_position_embeddings (65536) in
  // DEMO_DEEPSEEK41_CONFIG_JSON below.
  originalSeqLen: 65536,
  yarnFactor: 16,
  yarnBetaFast: 32,
  yarnBetaSlow: 1,
  slidingWindow: 16,
  compressRatios: [0, 2, 1, 1, 0],
  kvSourceLayerIds: [1],
  indexSourceLayerIds: [1, 2],
  candidateSourceLayerId: 2,
  candidateTopkBlocks: 16,
  candidateBlockSize: 8,
  indexTopk: 8,
  indexNHeads: 4,
  indexHeadDim: 16,
  hcMult: 4,
  hcSinkhornIters: 20,
  hcEps: 1e-6,
  numRoutedExperts: 8,
  numExpertsPerTok: 2,
  moeIntermediateSize: 64,
  routedScalingFactor: 1.5,
  gateTemp: 1.0,
  normTopkProb: true,
  swigluLimit: 10.0,
  engramLayerIds: [1],
  engramMaxNgramSize: 2,
  engramNHeads: 2,
  engramHeadDim: 16,
  engramVocabSize: 128,
  engramCompressedVocabSize: 4096,
  engramPadId: 2,
  dsparkBlockSize: 2,
  dsparkTargetLayerIds: [3],
  dsparkMarkovRank: 32,
  dsparkNoiseTokenId: 1023,
  numDsparkLayers: 1,
};

/** config.json for the demo directory (mirrors the real config's keys). */
export const DEMO_DEEPSEEK41_CONFIG_JSON = {
  architectures: ["DeepseekV41ForCausalLM"],
  model_type: "deepseek_v41_text",
  attention_bias: false,
  attention_dropout: 0.0,
  bos_token_id: 1021,
  candidate_block_size: 8,
  candidate_source_layer_id: 2,
  candidate_topk_blocks: 16,
  compress_ratios: [0, 2, 1, 1, 0],
  compress_rope_theta: 160000,
  dspark_block_size: 2,
  dspark_markov_rank: 32,
  dspark_noise_token_id: 1023,
  dspark_n_routed_experts: 8,
  dspark_num_experts_per_tok: 2,
  dspark_target_layer_ids: [3],
  dtype: "float32",
  engram_compressed_vocab_size: 4096,
  engram_head_dim: 16,
  engram_layer_ids: [1],
  engram_max_ngram_size: 2,
  engram_n_heads: 2,
  engram_num_embeddings: [512],
  engram_pad_id: 2,
  engram_vocab_size: 128,
  eos_token_id: 1022,
  gate_temp: 1.0,
  hc_eps: 1e-6,
  hc_mult: 4,
  hc_sinkhorn_iters: 20,
  head_dim: 64,
  hidden_act: "silu",
  hidden_size: 256,
  index_head_dim: 16,
  index_n_heads: 4,
  index_source_layer_ids: [1, 2],
  index_topk: 8,
  intermediate_size: 512,
  kv_source_layer_ids: [1],
  layer_types: ["sliding_attention", "shared_compressed_attention", "sliding_attention", "sliding_attention"],
  max_position_embeddings: 4096,
  moe_intermediate_size: 64,
  n_routed_experts: 8,
  n_shared_experts: 1,
  norm_topk_prob: true,
  num_attention_heads: 4,
  num_experts_per_tok: 2,
  num_hidden_layers: 4,
  num_key_value_heads: 1,
  num_nextn_predict_layers: 1,
  o_groups: 2,
  o_lora_rank: 32,
  pad_token_id: 1023,
  q_lora_rank: 64,
  qk_rope_head_dim: 16,
  rms_norm_eps: 1e-20,
  rope_parameters: {
    compress: {
      attention_factor: 1.0,
      beta_fast: 32,
      beta_slow: 1,
      factor: 16,
      original_max_position_embeddings: 65536,
      partial_rotary_factor: 0.25,
      rope_theta: 160000,
      rope_type: "yarn",
    },
    main: { partial_rotary_factor: 0.25, rope_theta: 10000, rope_type: "default" },
  },
  rope_scaling: {
    beta_fast: 32,
    beta_slow: 1,
    factor: 16,
    original_max_position_embeddings: 65536,
    rope_type: "yarn",
  },
  rope_theta: 10000,
  routed_scaling_factor: 1.5,
  scoring_func: "sqrtsoftplus",
  sliding_window: 16,
  swiglu_limit: 10.0,
  tie_word_embeddings: false,
  topk_method: "noaux_tc",
  vocab_size: 1024,
};

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function makeRandn(seed: number): () => number {
  const rand = mulberry32(seed);
  let spare: number | null = null;
  return () => {
    if (spare !== null) {
      const v = spare;
      spare = null;
      return v;
    }
    const u1 = Math.max(rand(), 1e-12);
    const u2 = rand();
    const r = Math.sqrt(-2 * Math.log(u1));
    const t = 2 * Math.PI * u2;
    spare = r * Math.sin(t);
    return r * Math.cos(t);
  };
}

function randomTensor(name: string, shape: number[], std: number, randn: () => number): TensorToWrite {
  const count = shape.reduce((a, b) => a * b, 1);
  const data = new Float32Array(count);
  for (let i = 0; i < count; i++) data[i] = randn() * std;
  return { name, dtype: "float32", shape, data };
}

function onesTensor(name: string, shape: number[]): TensorToWrite {
  const count = shape.reduce((a, b) => a * b, 1);
  return { name, dtype: "float32", shape, data: new Float32Array(count).fill(1) };
}

function zerosTensor(name: string, shape: number[]): TensorToWrite {
  const count = shape.reduce((a, b) => a * b, 1);
  return { name, dtype: "float32", shape, data: new Float32Array(count).fill(0) };
}

/**
 * Parameter counts for the demo, from the spec (not from the file):
 * total params, and the per-token working set split into the prefill
 * (encoder-only) and decode (decoder + lm_head) phases. The runtime
 * accounting in Deepseek41Model.accounting() measures the same split
 * from actual weight reads; the two must agree (checked in tests).
 */
export function countDemoParams(cfg: Deepseek41Config): {
  totalParams: number;
  embedParams: number;
  lmHeadParams: number;
  perEncoderLayer: number;
  perDecoderLayer: number;
  engramTableParams: number;
  dsparkParams: number;
  prefillParamsPerToken: number;
  decodeParamsPerToken: number;
  /**
   * Single-stack (§7) schedule working sets — all backbone layers run
   * every token in both phases (deepseek41.ts prefillStack /
   * decodeStepStack). The indexer-key weights (k_proj + k_norm) are
   * NOT in the per-token figures: they are charged once per completed
   * compressed group, on kv_source layers only (see stackLayers).
   */
  stackPrefillPerToken: number;
  /** Compressor weights, charged once per prefill per kv_source layer. */
  stackPrefillOnce: number;
  /** Per decode token, excluding group completions (lm_head included). */
  stackDecodePerTokenBase: number;
  /**
   * Per-layer stack breakdown: perToken is the layer's per-token
   * working set (query parts of the indexer only — k_proj/k_norm
   * excluded); compressorOnce is the layer's compressor weights,
   * charged once per prefill (0 when the layer is not a kv_source);
   * keyPerGroup is the indexer-key weights charged per completed
   * compressed group (0 unless the layer is a kv_source AND an index
   * source); ratio is the layer's compress_ratio.
   */
  stackLayers: Array<{
    layer: number;
    perToken: number;
    compressorOnce: number;
    keyPerGroup: number;
    ratio: number;
  }>;
} {
  const H = cfg.hiddenSize;
  const V = cfg.vocabSize;
  const heads = cfg.numAttentionHeads;
  const hd = cfg.headDim;
  const inter = cfg.moeIntermediateSize;
  const nExp = cfg.numRoutedExperts;
  const topk = cfg.numExpertsPerTok;
  const hc = cfg.hcMult;
  const mixHc = (2 + hc) * hc;
  // Attention per layer: q_a + q_a_norm + q_b + kv + kv_norm + o_a + o_b
  // + sinks + 2 norms.
  const oA = (heads * hd / cfg.oGroups) * (cfg.oGroups * cfg.oLoraRank);
  const oB = H * (cfg.oGroups * cfg.oLoraRank);
  const attnBase =
    cfg.qLoraRank * H + cfg.qLoraRank + heads * hd * cfg.qLoraRank +
    hd * H + hd + oA + oB + heads + 2 * H;
  // MoE per layer: router + bias + experts + shared expert. The FILE
  // holds all experts; the per-token working set runs top-k only.
  const oneExpert = 2 * inter * H + H * inter;
  const moeTotal = nExp * H + nExp + nExp * oneExpert + oneExpert;
  const moeWorking = nExp * H + nExp + topk * oneExpert + oneExpert;
  // Hyper-connections per layer: 2 x (fn + base + scale).
  const hcParams = 2 * (mixHc * hc * H + mixHc + 3);
  const perLayerTotalBase = attnBase + moeTotal + hcParams;
  const perLayerWorkingBase = attnBase + moeWorking + hcParams;
  // Compressor (kv_source layers): kv_proj + kv_norm (+ wgate if ratio > 1).
  const compressor = (ratio: number): number =>
    hd * H + hd + (ratio > 1 ? hd * H : 0);
  // Indexer (index_source layers): q_b + k_proj + k_norm + weights_proj.
  // Split for the working set: the query part (q_b + weights_proj) runs
  // every token; the key part (k_proj + k_norm) runs once per chunk at
  // prefill, when the keys are built — decode never touches it.
  const indexer =
    cfg.indexNHeads * cfg.indexHeadDim * cfg.qLoraRank +
    cfg.indexHeadDim * hd + cfg.indexHeadDim + cfg.indexNHeads * H;
  const indexerKey = cfg.indexHeadDim * hd + cfg.indexHeadDim;
  // Engram module (layer 1): wkv + q/k weights.
  const nHashCols = (cfg.engramMaxNgramSize - 1) * cfg.engramNHeads;
  const engramModule = H * (hc + 1) * nHashCols * cfg.engramHeadDim + 2 * hc * H;
  const engramTable = 512 * cfg.engramHeadDim + 512;
  const perLayer = (li: number, base: number): number =>
    base +
    (cfg.kvSourceLayerIds.includes(li) ? compressor(cfg.compressRatios[li] as number) : 0) +
    (cfg.indexSourceLayerIds.includes(li) ? indexer : 0) +
    (cfg.engramLayerIds.includes(li) ? engramModule : 0);
  const perEncoderLayerTotal = (li: number): number => perLayer(li, perLayerTotalBase);
  const perDecoderLayerTotal = (li: number): number => perLayer(li, perLayerTotalBase);
  const perEncoderLayer = (li: number): number => perLayer(li, perLayerWorkingBase);
  const perDecoderLayer = (li: number): number =>
    perLayer(li, perLayerWorkingBase) - (cfg.indexSourceLayerIds.includes(li) ? indexerKey : 0);
  // Single-stack (§7) per-layer working set: the indexer contributes
  // only its query part (q_b + weights_proj) per token; the key part
  // (k_proj + k_norm) is charged once per completed group, on
  // kv_source layers only (a non-kv index source never reads it).
  const indexerQuery = indexer - indexerKey;
  const perLayerStack = (li: number): number =>
    perLayerWorkingBase +
    (cfg.kvSourceLayerIds.includes(li) ? compressor(cfg.compressRatios[li] as number) : 0) +
    (cfg.indexSourceLayerIds.includes(li) ? indexerQuery : 0) +
    (cfg.engramLayerIds.includes(li) ? engramModule : 0);
  const nBackbone = cfg.numEncoderLayers + cfg.numDecoderLayers;
  const stackLayers = Array.from({ length: nBackbone }, (_, li) => ({
    layer: li,
    perToken: perLayerStack(li),
    compressorOnce: cfg.kvSourceLayerIds.includes(li)
      ? compressor(cfg.compressRatios[li] as number)
      : 0,
    keyPerGroup:
      cfg.kvSourceLayerIds.includes(li) && cfg.indexSourceLayerIds.includes(li) ? indexerKey : 0,
    ratio: cfg.compressRatios[li] as number,
  }));
  const stackPrefillPerToken =
    H + stackLayers.reduce((a, l) => a + l.perToken, 0);
  const stackPrefillOnce = stackLayers.reduce((a, l) => a + l.compressorOnce, 0);
  const stackDecodePerTokenBase = stackPrefillPerToken + V * H + H; // + lm_head + final norm
  const embedParams = V * H;
  const lmHeadParams = V * H;
  // DSpark stage: a full layer (no compressor/indexer) + main_proj +
  // main_norm + norm + markov embed/head + confidence proj.
  const dsparkParams =
    perLayerTotalBase + H * H * cfg.dsparkTargetLayerIds.length + H + H +
    2 * V * cfg.dsparkMarkovRank + (H + cfg.dsparkMarkovRank);
  let total = embedParams + lmHeadParams + H + engramTable;
  for (let li = 0; li < cfg.numEncoderLayers; li++) total += perEncoderLayerTotal(li);
  for (let di = 0; di < cfg.numDecoderLayers; di++) total += perDecoderLayerTotal(cfg.numEncoderLayers + di);
  total += dsparkParams;
  // Per-token working set. Prefill touches, per prompt token, the
  // encoder layers' hot weights + the top-k experts actually run.
  // (Embed is a lookup: 1 row = H params. The lm_head does not run in
  // prefill.) Decode touches the decoder layers + lm_head + embed row.
  // Note the compressor/indexer weights are counted in their layers'
  // totals; the prefill number below is per prompt token, the decode
  // number per generated token.
  const encPerToken =
    H + // embed row
    Array.from({ length: cfg.numEncoderLayers }, (_, li) => perEncoderLayer(li)).reduce((a, b) => a + b, 0);
  const decPerToken =
    H + // embed row
    Array.from({ length: cfg.numDecoderLayers }, (_, di) => perDecoderLayer(cfg.numEncoderLayers + di)).reduce(
      (a, b) => a + b,
      0,
    ) +
    lmHeadParams + H; // lm_head + final norm
  return {
    totalParams: total,
    embedParams,
    lmHeadParams,
    perEncoderLayer: perEncoderLayer(0),
    perDecoderLayer: perDecoderLayer(cfg.numEncoderLayers),
    engramTableParams: engramTable,
    dsparkParams,
    prefillParamsPerToken: encPerToken,
    decodeParamsPerToken: decPerToken,
    stackPrefillPerToken,
    stackPrefillOnce,
    stackDecodePerTokenBase,
    stackLayers,
  };
}

/** Write one backbone layer's tensors (encoder or decoder). */
function layerTensors(
  l: number,
  randn: () => number,
  tensors: TensorToWrite[],
): void {
  const cfg = DEEPSEEK41_DEMO_CONFIG;
  const H = cfg.hiddenSize;
  const p = `model.layers.${l}`;
  const heads = cfg.numAttentionHeads;
  const hd = cfg.headDim;
  const ratio = cfg.compressRatios[l] as number;
  const hc = cfg.hcMult;
  const mixHc = (2 + hc) * hc;
  tensors.push(onesTensor(`${p}.input_layernorm.weight`, [H]));
  tensors.push(onesTensor(`${p}.post_attention_layernorm.weight`, [H]));
  tensors.push(randomTensor(`${p}.self_attn.q_a_proj.weight`, [cfg.qLoraRank, H], 0.02, randn));
  tensors.push(onesTensor(`${p}.self_attn.q_a_norm.weight`, [cfg.qLoraRank]));
  tensors.push(randomTensor(`${p}.self_attn.q_b_proj.weight`, [heads * hd, cfg.qLoraRank], 0.02, randn));
  tensors.push(randomTensor(`${p}.self_attn.kv_proj.weight`, [hd, H], 0.02, randn));
  tensors.push(onesTensor(`${p}.self_attn.kv_norm.weight`, [hd]));
  tensors.push(
    randomTensor(
      `${p}.self_attn.o_a_proj.weight`,
      [(heads * hd) / cfg.oGroups, cfg.oGroups * cfg.oLoraRank],
      0.02,
      randn,
    ),
  );
  tensors.push(randomTensor(`${p}.self_attn.o_b_proj.weight`, [H, cfg.oGroups * cfg.oLoraRank], 0.02, randn));
  tensors.push(zerosTensor(`${p}.self_attn.sinks`, [heads]));
  if (cfg.kvSourceLayerIds.includes(l) && ratio > 0) {
    tensors.push(randomTensor(`${p}.self_attn.compressor.kv_proj.weight`, [hd, H], 0.02, randn));
    tensors.push(onesTensor(`${p}.self_attn.compressor.kv_norm.weight`, [hd]));
    if (ratio > 1) {
      tensors.push(randomTensor(`${p}.self_attn.compressor.wgate.weight`, [hd, H], 0.02, randn));
    }
  }
  if (cfg.indexSourceLayerIds.includes(l)) {
    tensors.push(
      randomTensor(
        `${p}.self_attn.indexer.q_b_proj.weight`,
        [cfg.indexNHeads * cfg.indexHeadDim, cfg.qLoraRank],
        0.02,
        randn,
      ),
    );
    tensors.push(randomTensor(`${p}.self_attn.indexer.k_proj.weight`, [cfg.indexHeadDim, hd], 0.02, randn));
    tensors.push(onesTensor(`${p}.self_attn.indexer.k_norm.weight`, [cfg.indexHeadDim]));
    tensors.push(
      randomTensor(`${p}.self_attn.indexer.weights_proj.weight`, [cfg.indexNHeads, H], 0.02, randn),
    );
  }
  tensors.push(randomTensor(`${p}.attn_hc.fn`, [mixHc, hc * H], 0.02, randn));
  tensors.push(zerosTensor(`${p}.attn_hc.base`, [mixHc]));
  tensors.push(onesTensor(`${p}.attn_hc.scale`, [3]));
  tensors.push(randomTensor(`${p}.ffn_hc.fn`, [mixHc, hc * H], 0.02, randn));
  tensors.push(zerosTensor(`${p}.ffn_hc.base`, [mixHc]));
  tensors.push(onesTensor(`${p}.ffn_hc.scale`, [3]));
  // MoE (fused gate_up_proj, per the real checkpoint).
  tensors.push(randomTensor(`${p}.mlp.gate.weight`, [cfg.numRoutedExperts, H], 0.02, randn));
  tensors.push(zerosTensor(`${p}.mlp.gate.e_score_correction_bias`, [cfg.numRoutedExperts]));
  tensors.push(
    randomTensor(
      `${p}.mlp.experts.gate_up_proj`,
      [cfg.numRoutedExperts, 2 * cfg.moeIntermediateSize, H],
      0.02,
      randn,
    ),
  );
  tensors.push(
    randomTensor(
      `${p}.mlp.experts.down_proj`,
      [cfg.numRoutedExperts, H, cfg.moeIntermediateSize],
      0.02,
      randn,
    ),
  );
  tensors.push(randomTensor(`${p}.mlp.shared_experts.gate_proj.weight`, [cfg.moeIntermediateSize, H], 0.02, randn));
  tensors.push(randomTensor(`${p}.mlp.shared_experts.up_proj.weight`, [cfg.moeIntermediateSize, H], 0.02, randn));
  tensors.push(randomTensor(`${p}.mlp.shared_experts.down_proj.weight`, [H, cfg.moeIntermediateSize], 0.02, randn));
  // Engram module (layer 1 only).
  if (cfg.engramLayerIds.includes(l)) {
    const nHashCols = (cfg.engramMaxNgramSize - 1) * cfg.engramNHeads;
    tensors.push(
      randomTensor(
        `${p}.engram.wkv.weight`,
        [H * (hc + 1), nHashCols * cfg.engramHeadDim],
        0.02,
        randn,
      ),
    );
    tensors.push(onesTensor(`${p}.engram.q_weight`, [hc, H]));
    tensors.push(onesTensor(`${p}.engram.k_weight`, [hc, H]));
  }
}

export function main(): void {
  const outDir = path.resolve(process.argv[2] ?? "models/deepseek41-demo");
  fs.mkdirSync(outDir, { recursive: true });
  const randn = makeRandn(4107);
  const cfg = DEEPSEEK41_DEMO_CONFIG;
  const H = cfg.hiddenSize;
  const V = cfg.vocabSize;

  const tensors: TensorToWrite[] = [];
  tensors.push(randomTensor("model.embed_tokens.weight", [V, H], 0.02, randn));
  tensors.push(randomTensor("lm_head.weight", [V, H], 0.02, randn));

  for (let l = 0; l < cfg.numEncoderLayers + cfg.numDecoderLayers; l++) {
    layerTensors(l, randn, tensors);
  }

  // Engram table for layer 1 (+ per-row scale; see deepseek41.ts §0.3).
  tensors.push(randomTensor("model.engram_tables.1.weight", [512, cfg.engramHeadDim], 0.02, randn));
  tensors.push(onesTensor("model.engram_tables.1.weight_scale_inv", [512, 1]));

  // DSpark draft stage (layer 4): a full layer + the DSpark extras.
  const ds = cfg.numEncoderLayers + cfg.numDecoderLayers;
  layerTensors(ds, randn, tensors);
  const dp = `model.layers.${ds}`;
  tensors.push(
    randomTensor(`${dp}.dspark.main_proj.weight`, [H, H * cfg.dsparkTargetLayerIds.length], 0.02, randn),
  );
  tensors.push(onesTensor(`${dp}.dspark.main_norm.weight`, [H]));
  tensors.push(onesTensor(`${dp}.dspark.norm.weight`, [H]));
  tensors.push(randomTensor(`${dp}.dspark.markov_embed.weight`, [V, cfg.dsparkMarkovRank], 0.02, randn));
  tensors.push(randomTensor(`${dp}.dspark.markov_head.weight`, [V, cfg.dsparkMarkovRank], 0.02, randn));
  tensors.push(
    randomTensor(`${dp}.dspark.confidence_proj.weight`, [1, H + cfg.dsparkMarkovRank], 0.02, randn),
  );

  tensors.push(onesTensor("model.norm.weight", [H]));

  const totalParams = tensors.reduce((n, t) => n + t.data.length, 0);
  const counts = countDemoParams(cfg);
  fs.writeFileSync(path.join(outDir, "config.json"), JSON.stringify(DEMO_DEEPSEEK41_CONFIG_JSON, null, 2));
  saveTokenizer(
    outDir,
    new ByteLevelTokenizer({
      bosTokenId: DEMO_DEEPSEEK41_CONFIG_JSON.bos_token_id,
      eosTokenId: DEMO_DEEPSEEK41_CONFIG_JSON.eos_token_id,
      padTokenId: DEMO_DEEPSEEK41_CONFIG_JSON.pad_token_id,
    }),
  );
  writeSafetensorsFile(path.join(outDir, "model.safetensors"), tensors);
  const bytes = fs.statSync(path.join(outDir, "model.safetensors")).size;
  console.log(`demo model written to ${outDir}`);
  console.log(`  tensors: ${tensors.length}, params (file): ${(totalParams / 1e6).toFixed(3)}M, file: ${(bytes / 1024 / 1024).toFixed(2)} MB`);
  console.log(`  params (spec count): ${(counts.totalParams / 1e6).toFixed(3)}M — file/spec match: ${totalParams === counts.totalParams}`);
  console.log(`  prefill working set: ${(counts.prefillParamsPerToken / 1e6).toFixed(3)}M params/token (encoder only)`);
  console.log(`  decode working set: ${(counts.decodeParamsPerToken / 1e6).toFixed(3)}M params/token (decoder + lm_head)`);
}

if (process.argv[1] !== undefined && import.meta.url === pathToFileURL(process.argv[1]).href) {
  main();
}
