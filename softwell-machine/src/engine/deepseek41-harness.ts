/**
 * src/engine/deepseek41-harness.ts — standalone harness for the
 * DeepSeek-V4.1 demo model.
 *
 * Loads models/deepseek41-demo/ through the repo's own safetensors
 * loader (no shared forward pass, CLI, or server involved), builds a
 * Deepseek41Model, and runs encode -> prefill -> decode -> generate.
 * Deterministic greedy tokens are the expected behaviour (random
 * weights, like the other demo models).
 *
 * Usage:
 *   node src/engine/deepseek41-harness.ts [modelDir] [prompt] [maxTokens] [--dspark]
 *
 * The DSpark path (--dspark) runs generateWithDspark and prints the
 * measured draft acceptance; on random weights the acceptance is
 * expected to be ~0 (the draft is a random-weight layer).
 */
import * as path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import type { WeightLoader } from "../contracts.ts";
import { openWeightLoader } from "../model/loader.ts";
import { loadTokenizer } from "../model/tokenizer.ts";
import {
  Deepseek41Model,
  generateWithDspark,
  type Deepseek41AttentionWeights,
  type Deepseek41DsparkWeights,
  type Deepseek41EngramTable,
  type Deepseek41ExpertWeights,
  type Deepseek41LayerWeights,
  type Deepseek41ModelWeights,
} from "./deepseek41.ts";
import { DEEPSEEK41_DEMO_CONFIG } from "./deepseek41-demo.ts";

const ROOT = fileURLToPath(new URL("../..", import.meta.url));

/** Split the fused experts.gate_up_proj [E, 2*inter, H] + down_proj [E, H, inter]. */
function splitFusedExperts(
  gateUp: Float32Array,
  down: Float32Array,
  numExperts: number,
  inter: number,
  hidden: number,
): Deepseek41ExpertWeights[] {
  const experts: Deepseek41ExpertWeights[] = [];
  for (let e = 0; e < numExperts; e++) {
    const gate = gateUp.subarray(e * 2 * inter * hidden, (e * 2 * inter + inter) * hidden);
    const up = gateUp.subarray((e * 2 * inter + inter) * hidden, (e + 1) * 2 * inter * hidden);
    const dn = down.subarray(e * hidden * inter, (e + 1) * hidden * inter);
    experts.push({
      gate: Float32Array.from(gate),
      up: Float32Array.from(up),
      down: Float32Array.from(dn),
    });
  }
  return experts;
}

async function loadLayer(
  loader: WeightLoader,
  layerId: number,
): Promise<Deepseek41LayerWeights> {
  const cfg = DEEPSEEK41_DEMO_CONFIG;
  const p = `model.layers.${layerId}`;
  const ratio = cfg.compressRatios[layerId] as number;
  const attn: Deepseek41AttentionWeights = {
    qAProj: await loader.loadTensor(`${p}.self_attn.q_a_proj.weight`),
    qANorm: await loader.loadTensor(`${p}.self_attn.q_a_norm.weight`),
    qBProj: await loader.loadTensor(`${p}.self_attn.q_b_proj.weight`),
    kvProj: await loader.loadTensor(`${p}.self_attn.kv_proj.weight`),
    kvNorm: await loader.loadTensor(`${p}.self_attn.kv_norm.weight`),
    oAProj: await loader.loadTensor(`${p}.self_attn.o_a_proj.weight`),
    oBProj: await loader.loadTensor(`${p}.self_attn.o_b_proj.weight`),
    sinks: await loader.loadTensor(`${p}.self_attn.sinks`),
  };
  if (cfg.kvSourceLayerIds.includes(layerId) && ratio > 0) {
    attn.compressor = {
      kvProj: await loader.loadTensor(`${p}.self_attn.compressor.kv_proj.weight`),
      kvNorm: await loader.loadTensor(`${p}.self_attn.compressor.kv_norm.weight`),
    };
    if (ratio > 1) {
      attn.compressor.wgate = await loader.loadTensor(`${p}.self_attn.compressor.wgate.weight`);
    }
  }
  if (cfg.indexSourceLayerIds.includes(layerId)) {
    attn.indexer = {
      qBProj: await loader.loadTensor(`${p}.self_attn.indexer.q_b_proj.weight`),
      kProj: await loader.loadTensor(`${p}.self_attn.indexer.k_proj.weight`),
      kNorm: await loader.loadTensor(`${p}.self_attn.indexer.k_norm.weight`),
      weightsProj: await loader.loadTensor(`${p}.self_attn.indexer.weights_proj.weight`),
    };
  }
  const gateUp = await loader.loadTensor(`${p}.mlp.experts.gate_up_proj`);
  const down = await loader.loadTensor(`${p}.mlp.experts.down_proj`);
  const layer: Deepseek41LayerWeights = {
    inputNorm: await loader.loadTensor(`${p}.input_layernorm.weight`),
    postNorm: await loader.loadTensor(`${p}.post_attention_layernorm.weight`),
    attn,
    moe: {
      router: await loader.loadTensor(`${p}.mlp.gate.weight`),
      routerBias: await loader.loadTensor(`${p}.mlp.gate.e_score_correction_bias`),
      experts: splitFusedExperts(gateUp, down, cfg.numRoutedExperts, cfg.moeIntermediateSize, cfg.hiddenSize),
      sharedGate: await loader.loadTensor(`${p}.mlp.shared_experts.gate_proj.weight`),
      sharedUp: await loader.loadTensor(`${p}.mlp.shared_experts.up_proj.weight`),
      sharedDown: await loader.loadTensor(`${p}.mlp.shared_experts.down_proj.weight`),
    },
    hcAttnFn: await loader.loadTensor(`${p}.attn_hc.fn`),
    hcAttnBase: await loader.loadTensor(`${p}.attn_hc.base`),
    hcAttnScale: await loader.loadTensor(`${p}.attn_hc.scale`),
    hcFfnFn: await loader.loadTensor(`${p}.ffn_hc.fn`),
    hcFfnBase: await loader.loadTensor(`${p}.ffn_hc.base`),
    hcFfnScale: await loader.loadTensor(`${p}.ffn_hc.scale`),
  };
  if (cfg.engramLayerIds.includes(layerId)) {
    layer.engram = {
      wkv: await loader.loadTensor(`${p}.engram.wkv.weight`),
      qWeight: await loader.loadTensor(`${p}.engram.q_weight`),
      kWeight: await loader.loadTensor(`${p}.engram.k_weight`),
    };
  }
  return layer;
}

/**
 * Load the demo model weights through any WeightLoader (disk
 * SafetensorsWeightLoader, or a VramWeightLoader over staged vRAM —
 * the serving factory uses the latter so activation never reads the
 * model directory). The tokenizer is the caller's job: the disk
 * convenience below loads it from the directory, the serving factory
 * takes it from the registry's staged vSSD copy.
 */
export async function loadDeepseek41DemoWeights(
  loader: WeightLoader,
): Promise<Deepseek41Model> {
  const cfg = DEEPSEEK41_DEMO_CONFIG;
  const encoderLayers: Deepseek41LayerWeights[] = [];
  for (let l = 0; l < cfg.numEncoderLayers; l++) encoderLayers.push(await loadLayer(loader, l));
  const decoderLayers: Deepseek41LayerWeights[] = [];
  for (let l = cfg.numEncoderLayers; l < cfg.numEncoderLayers + cfg.numDecoderLayers; l++) {
    decoderLayers.push(await loadLayer(loader, l));
  }
  const dsLayerId = cfg.numEncoderLayers + cfg.numDecoderLayers;
  const dsLayer = await loadLayer(loader, dsLayerId);
  const dp = `model.layers.${dsLayerId}`;
  const dspark: Deepseek41DsparkWeights = {
    layer: dsLayer,
    mainProj: await loader.loadTensor(`${dp}.dspark.main_proj.weight`),
    mainNorm: await loader.loadTensor(`${dp}.dspark.main_norm.weight`),
    norm: await loader.loadTensor(`${dp}.dspark.norm.weight`),
    markovEmbed: await loader.loadTensor(`${dp}.dspark.markov_embed.weight`),
    markovHead: await loader.loadTensor(`${dp}.dspark.markov_head.weight`),
    confidenceProj: await loader.loadTensor(`${dp}.dspark.confidence_proj.weight`),
  };
  const engramTables = new Map<number, Deepseek41EngramTable>();
  for (const layerId of cfg.engramLayerIds) {
    engramTables.set(layerId, {
      weight: await loader.loadTensor(`model.engram_tables.${layerId}.weight`),
      scale: await loader.loadTensor(`model.engram_tables.${layerId}.weight_scale_inv`),
    });
  }
  const weights: Deepseek41ModelWeights = {
    embed: await loader.loadTensor("model.embed_tokens.weight"),
    lmHead: await loader.loadTensor("lm_head.weight"),
    finalNorm: await loader.loadTensor("model.norm.weight"),
    encoderLayers,
    decoderLayers,
    engramTables,
    dspark: [dspark],
  };
  return new Deepseek41Model(cfg, weights);
}

/** Load the demo model directory into engine weights. */
export async function loadDeepseek41DemoModel(
  dir: string,
): Promise<{ model: Deepseek41Model; tokenizer: ReturnType<typeof loadTokenizer> }> {
  const loader = openWeightLoader(dir, "deepseek41-demo");
  const tokenizer = loadTokenizer(dir);
  const model = await loadDeepseek41DemoWeights(loader);
  return { model, tokenizer };
}

async function main(): Promise<void> {
  const modelDir = path.resolve(process.argv[2] ?? path.join(ROOT, "models", "deepseek41-demo"));
  const prompt = process.argv[3] ?? "Hello";
  const maxTokens = Number(process.argv[4] ?? 8);
  const useDspark = process.argv.includes("--dspark");
  const t0 = performance.now();
  const { model, tokenizer } = await loadDeepseek41DemoModel(modelDir);
  const loadMs = performance.now() - t0;
  const promptIds = tokenizer.encode(prompt);
  console.log(`prompt "${prompt}" -> ids [${promptIds.join(", ")}]`);
  const g0 = performance.now();
  let tokens: number[];
  let drafted = 0;
  let accepted = 0;
  if (useDspark) {
    const res = generateWithDspark(model, promptIds, maxTokens, 1022);
    tokens = res.tokens;
    drafted = res.drafted;
    accepted = res.accepted;
  } else {
    tokens = model.generate(promptIds, maxTokens, 1022);
  }
  const genMs = performance.now() - g0;
  const text = tokenizer.decode(tokens);
  console.log(`generated [${tokens.join(", ")}] (decode: ${JSON.stringify(text)})`);
  console.log(`load ${loadMs.toFixed(1)} ms; generate ${tokens.length} tokens in ${genMs.toFixed(1)} ms = ${(tokens.length / (genMs / 1000)).toFixed(2)} tok/s`);
  if (useDspark) console.log(`DSpark: drafted ${drafted}, accepted ${accepted} (${drafted > 0 ? ((100 * accepted) / drafted).toFixed(1) : "0"}%)`);
  const acc = model.accounting();
  console.log(`accounting: prefill ${acc.prefillParamsPerToken.toFixed(0)} params/token (encoder rows ${acc.prefillEncoderRows}, decoder rows ${acc.prefillDecoderRows}); decode ${acc.decodeParamsPerToken.toFixed(0)} params/token (encoder rows ${acc.decodeEncoderRows}, decoder rows ${acc.decodeDecoderRows})`);
}

if (process.argv[1] !== undefined && import.meta.url === pathToFileURL(process.argv[1]).href) {
  main().catch((err) => {
    console.error(err);
    process.exit(1);
  });
}
