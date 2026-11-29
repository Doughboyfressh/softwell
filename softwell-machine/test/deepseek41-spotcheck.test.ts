// DeepSeek-V4.1 real-weights spot-check (workstream 3).
//
// Compares the engine in src/engine/deepseek41.ts against DeepSeek's own
// reference implementation (models/deepseek41/reference/model.py,
// engram.py, kernel.py) on REAL BF16 weights fetched from
// OBLITERATUS/DeepSeek-V4.1-Flash-1017-obliterated by per-tensor HTTP
// Range requests (no whole shard downloaded; see
// docs/research/deepseek41-spotcheck.md).
//
// Approach
// --------
// The reference is run live in Python (torch, CPU) with the REAL
// reference modules and quantization DISABLED: the reference runtime
// quantizes (FP8 weights, FP4 experts, tilelang kernels) while the
// engine is an FP32 path by design (deepseek41.ts §0.4.1), so the
// comparison target is the reference MATH. The kernel stub (embedded
// below) transcribes sparse_attn / hc_split_sinkhorn in pure torch and
// makes act_quant / fp4_act_quant identity; fp8/fp4 GEMMs raise if
// reached (all weights are assigned FP32, so they never are). The full
// Block/MoE/Engram modules are NOT instantiated (Block would allocate
// all 384 experts; Engram the full 384M-row table); the driver builds
// the real submodules (Attention, Compressor, Indexer, Gate, Expert,
// RMSNorm) and composes them with the real Block.hc_mixes/hc_pre/hc_post
// bound methods, following Block.forward line by line. The MoE sum
// mirrors MoE.forward using the real Gate/Expert modules.
//
// Thresholds (set BEFORE the run; a FAIL is a finding, never a reason to
// re-run): max abs diff < 1e-2 for BF16-weight paths, < 1e-4 for
// FP32-only paths; hash ids / top-k ids / candidate masks require exact
// equality. Thresholds are recorded with each result.
//
// Token sequence (fixed): "The capital of France is Paris." ->
// [671, 6102, 294, 8760, 344, 11111, 16] (7 tokens, S=7; compressor
// ratio 2 -> 3 complete groups + 1 remainder token, which exercises the
// partial-group path). Layer 20 runs on a fixed synthetic input
// (torch.manual_seed(1234), randn x 0.1, [1,20,5120]) since no chained
// state reaches layer 20 with only layers 0-2 local.
//
// Coverage limits (recorded, not hidden)
// --------------------------------------
// - Only experts 0-2 per layer (their gate_up rows from shards 4/6,
//   down rows from shards 5/7). No prompt token routes to experts 0-2
//   in layers 0/1/2, so the full MoE sum is only comparable as a
//   RESTRICTED sum (shared + experts 0-2) on both sides; per-expert
//   outputs are checked in isolation on the real FFN input rows.
// - Layer 2 runs the attention half + routing only (no routed-expert
//   weights fetched for it); its shared expert IS checked.
// - Layer 20 has no routed/shared experts fetched (attention /
//   compressor / indexer / routing / candidates / mHC only).
// - No layers 3-19 or 21-39, no layer-14 Engram table, no DSpark
//   weights (none exist in this BF16 repo — see the DSpark hunt in the
//   report), no perplexity / acceptance / skew measurements.
// - The model is a single 40-layer decoder-only stack as shipped
//   (Transformer.forward runs all 40 Block layers on every token);
//   results are NOT framed as CED prefill/decode accounting.
//
// The test skips cleanly when the spotcheck weights are absent
// (same idiom as test/vnpu-integration.test.ts).

import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import {
  existsSync,
  mkdtempSync,
  readFileSync,
  readdirSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import { matmulTransposeB, rmsNorm } from "../src/engine/attention.ts";
import {
  buildEngramLayout,
  compressorForward,
  csa2AttentionRowForward,
  deepseekExpertForward,
  engramForward,
  engramHashIds,
  hcMixes,
  hcPost,
  hcPre,
  identityPreMix,
  indexerTopk,
  newCompressorState,
  newCsa2State,
  newPhaseCounters,
  rotateRopeTail,
  routeExperts,
  selectCandidateBlocks,
  yarnFreqs,
  type Csa2State,
  type Deepseek41AttentionWeights,
  type Deepseek41Config,
  type Deepseek41EngramTable,
  type Deepseek41EngramWeights,
  type Deepseek41ExpertWeights,
  type Deepseek41LayerWeights,
  type Deepseek41MoeWeights,
} from "../src/engine/deepseek41.ts";
import { openWeightLoader, type SafetensorsWeightLoader } from "../src/model/loader.ts";
import { loadTokenizer } from "../src/model/tokenizer.ts";

// ---------------------------------------------------------------------------
// Fixed configuration (real model dims; 40-layer single stack)
// ---------------------------------------------------------------------------

export const REAL_CFG: Deepseek41Config = {
  hiddenSize: 5120,
  numEncoderLayers: 40,
  numDecoderLayers: 0,
  numAttentionHeads: 64,
  headDim: 512,
  ropeHeadDim: 64,
  qLoraRank: 1280,
  oGroups: 8,
  oLoraRank: 1024,
  vocabSize: 129280,
  rmsNormEps: 1e-20,
  ropeTheta: 10000,
  compressRopeTheta: 160000,
  // The shipped inference config sets original_seq_len 65536 (YaRN on
  // for compressed-KV positions); the engine supports YaRN when this
  // is > 0, so the config value — not code — is what differs from the
  // engine's §0.2(d) claim. See docs/research/deepseek41-spotcheck.md.
  originalSeqLen: 65536,
  yarnFactor: 16,
  yarnBetaFast: 32,
  yarnBetaSlow: 1,
  slidingWindow: 128,
  // [0,0, 2 x18 (layers 2-19), 1 x20 (layers 20-39), 0 x3 (DSpark stages 40-42)]
  // — verified against models/deepseek41/config.json; the design doc's
  // "1 x18" is short by two (layers 38, 39 are ratio 1, not 0).
  compressRatios: [
    0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    0, 0, 0,
  ],
  kvSourceLayerIds: [2, 8, 14, 20],
  indexSourceLayerIds: [2, 8, 14, 20, 24, 28, 32, 36],
  candidateSourceLayerId: 20,
  candidateTopkBlocks: 2048,
  candidateBlockSize: 8,
  indexTopk: 512,
  indexNHeads: 32,
  indexHeadDim: 128,
  hcMult: 4,
  hcSinkhornIters: 20,
  hcEps: 1e-6,
  numRoutedExperts: 384,
  numExpertsPerTok: 6,
  moeIntermediateSize: 2304,
  routedScalingFactor: 1.5,
  gateTemp: 1.0,
  normTopkProb: true,
  swigluLimit: 10.0,
  engramLayerIds: [1, 14],
  engramMaxNgramSize: 4,
  engramNHeads: 8,
  engramHeadDim: 256,
  engramVocabSize: 16000000,
  engramCompressedVocabSize: 99092,
  engramPadId: 2,
  dsparkBlockSize: 5,
  dsparkTargetLayerIds: [37, 38, 39],
  dsparkMarkovRank: 256,
  dsparkNoiseTokenId: 128799,
  numDsparkLayers: 3,
};

const PROMPT = "The capital of France is Paris.";
const TOKEN_IDS = [671, 6102, 294, 8760, 344, 11111, 16];
const S = TOKEN_IDS.length; // 7
const TOL_BF16 = 1e-2;
const TOL_FP32 = 1e-4;

const REPO_ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const SPOT_DIR = join(REPO_ROOT, "models", "deepseek41", "spotcheck");
const INDEX_PATH = join(REPO_ROOT, "models", "deepseek41", "model.safetensors.index.json");
const CONFIG_PATH = join(REPO_ROOT, "models", "deepseek41", "config.json");

// ---------------------------------------------------------------------------
// Embedded reference material (generated 2026-11-23; see the report for
// provenance). REF_DRIVER is the Python driver that runs the REAL
// reference modules; the stubs replace the tilelang/vision imports;
// REF_HASH_IDS holds the reference hash ids + compressed token map output
// (produced by running the real engram.py via a tokenizers shim, since
// `transformers` is not installed); REF_BASE_CFG is the base repo's
// inference/config.json, the config generate.py actually runs with.
// ---------------------------------------------------------------------------

const REF_DRIVER: string = "#!/usr/bin/env python3\n\"\"\"Reference driver for the DeepSeek-V4.1 real-weights spot-check.\n\nRuns the REAL reference implementation (models/deepseek41/reference/\nmodel.py, engram.py) in torch on CPU against real BF16 weights fetched\nby per-tensor HTTP Range requests into models/deepseek41/spotcheck/.\n\nQuantization is DISABLED (see /tmp/ref_stubs/kernel.py): all weights\nare assigned FP32, act_quant / fp4_act_quant are identity, and\nsparse_attn / hc_split_sinkhorn are pure-torch transcriptions of\nkernel.py. The engine is an FP32 path by design (deepseek41.ts \u00a70.4.1),\nso the comparison target is the reference MATH.\n\nThe full Block / MoE / Engram modules are NOT instantiated (Block\nwould allocate all 384 experts; Engram the full 384M-row table).\nInstead the driver builds the real submodules (Attention, Compressor,\nIndexer, Gate, Expert, RMSNorm) and composes them with the real\nBlock.hc_mixes / hc_pre / hc_post bound methods, following\nBlock.forward line by line; the MoE sum mirrors MoE.forward using the\nreal Gate / Expert modules. The Engram lookup uses a plain callable\nthat reads only the 168 fetched table rows (see the hash-ids file).\n\nUsage:\n  python3 ref_driver.py [repo_root] [spotcheck_dir] [out_json]\n                        [hash_ids_json] [base_inf_config_json]\nDefaults preserve the standalone invocation used during development.\n\nOutputs: a JSON of base64 float32 arrays + plain int lists.\n\"\"\"\nimport base64, json, sys\nfrom pathlib import Path\n\nimport numpy as np\nimport torch\nimport torch.nn.functional as F\n\n# Paths: argv[1]=repo root, argv[2]=spotcheck dir, argv[3]=out json,\n# argv[4]=hash-ids json, argv[5]=base inference config json. Defaults\n# preserve the standalone invocation used during development.\nREPO = sys.argv[1] if len(sys.argv) > 1 else \"/home/hatch/workspace/softwell-machine\"\nSPOT = sys.argv[2] if len(sys.argv) > 2 else REPO + \"/models/deepseek41/spotcheck\"\nOUT_PATH = sys.argv[3] if len(sys.argv) > 3 else \"/tmp/ref_out.json\"\nHASH_PATH = sys.argv[4] if len(sys.argv) > 4 else \"/tmp/ref_hash_ids.json\"\nBASE_CFG_PATH = sys.argv[5] if len(sys.argv) > 5 else \"/tmp/base-inf-config.json\"\nSTUB_DIR = str(Path(__file__).resolve().parent)  # kernel/image_processor/vision stubs live next to this file\nsys.path.insert(0, REPO + \"/models/deepseek41/reference\")\nsys.path.insert(0, STUB_DIR)  # stubs MUST be first: kernel stub shadows the real tilelang kernel\n\ntorch.set_default_dtype(torch.float32)\ntorch.manual_seed(0)\n\nTOKEN_IDS = [671, 6102, 294, 8760, 344, 11111, 16]\nS = len(TOKEN_IDS)\n\nfrom model import (  # noqa: E402\n    Attention, Block, Compressor, Engram, Expert, Gate, Indexer, Linear as RefLinear,\n    ModelArgs, RMSNorm, EngramLayout, apply_rotary_emb,\n    precompute_freqs_cis, shared_attn,\n)\nfrom safetensors.torch import load_file  # noqa: E402\n\n\ndef b64(a):\n    arr = np.ascontiguousarray(np.asarray(a, dtype=np.float32))\n    return {\"shape\": list(arr.shape),\n            \"b64\": base64.b64encode(arr.tobytes()).decode()}\n\n\ndef load(*files):\n    out = {}\n    for f in files:\n        out.update(load_file(f\"{SPOT}/{f}\"))\n    return out\n\n\ndef f32(t):\n    return t.float()\n\n\ndef assign(param, tensor):\n    assert tuple(param.shape) == tuple(tensor.shape), \\\n        f\"shape {tuple(param.shape)} vs {tuple(tensor.shape)}\"\n    param.data = tensor.contiguous()\n\n\ndef build_args():\n    with open(BASE_CFG_PATH) as f:\n        cfg = json.load(f)\n    cfg.update({\n        \"dtype\": \"bf16\",\n        \"expert_dtype\": None,\n        \"vision_n_layers\": 0,\n        \"max_batch_size\": 4,\n        \"max_seq_len\": 4096,\n        \"temperature\": 0,\n    })\n    return ModelArgs(**cfg)\n\n\ndef build_attention(args, layer_id, w):\n    p = f\"model.layers.{layer_id}\"\n    attn = Attention(layer_id, args)\n    assign(attn.wq_a.weight, f32(w[f\"{p}.self_attn.q_a_proj.weight\"]))\n    assign(attn.q_norm.weight, f32(w[f\"{p}.self_attn.q_a_norm.weight\"]))\n    assign(attn.wq_b.weight, f32(w[f\"{p}.self_attn.q_b_proj.weight\"]))\n    assign(attn.wkv.weight, f32(w[f\"{p}.self_attn.kv_proj.weight\"]))\n    assign(attn.kv_norm.weight, f32(w[f\"{p}.self_attn.kv_norm.weight\"]))\n    assign(attn.wo_a.weight, f32(w[f\"{p}.self_attn.o_a_proj.weight\"]))\n    assign(attn.wo_b.weight, f32(w[f\"{p}.self_attn.o_b_proj.weight\"]))\n    assign(attn.attn_sink, f32(w[f\"{p}.self_attn.sinks\"]))\n    if attn.compressor is not None:\n        assign(attn.compressor.wkv.weight, f32(w[f\"{p}.self_attn.compressor.kv_proj.weight\"]))\n        assign(attn.compressor.norm.weight, f32(w[f\"{p}.self_attn.compressor.kv_norm.weight\"]))\n        if getattr(attn.compressor, \"wgate\", None) is not None:\n            assign(attn.compressor.wgate.weight, f32(w[f\"{p}.self_attn.compressor.gate_proj.weight\"]))\n    if attn.indexer is not None:\n        assign(attn.indexer.wq_b.weight, f32(w[f\"{p}.self_attn.indexer.q_b_proj.weight\"]))\n        assign(attn.indexer.weights_proj.weight, f32(w[f\"{p}.self_attn.indexer.weights_proj.weight\"]))\n        if attn.indexer.owns_k:\n            assign(attn.indexer.wk.weight, f32(w[f\"{p}.self_attn.indexer.k_proj.weight\"]))\n            assign(attn.indexer.k_norm.weight, f32(w[f\"{p}.self_attn.indexer.k_norm.weight\"]))\n    return attn\n\n\ndef build_compressor(args, layer_id, w):\n    p = f\"model.layers.{layer_id}\"\n    comp = Compressor(args, layer_id)\n    assign(comp.wkv.weight, f32(w[f\"{p}.self_attn.compressor.kv_proj.weight\"]))\n    assign(comp.norm.weight, f32(w[f\"{p}.self_attn.compressor.kv_norm.weight\"]))\n    if getattr(comp, \"wgate\", None) is not None:\n        assign(comp.wgate.weight, f32(w[f\"{p}.self_attn.compressor.gate_proj.weight\"]))\n    return comp\n\n\ndef build_gate(args, layer_id, w):\n    p = f\"model.layers.{layer_id}\"\n    gate = Gate(layer_id, args)\n    assign(gate.weight, f32(w[f\"{p}.mlp.gate.weight\"]))\n    assign(gate.bias, f32(w[f\"{p}.mlp.gate.e_score_correction_bias\"]))\n    return gate\n\n\ndef routing_scores(x, gate):\n    \"\"\"Raw sqrtsoftplus scores for all experts (Gate.forward, pre-topk).\"\"\"\n    return F.softplus(F.linear(x.float(), gate.weight.float()) / gate.gate_temp).sqrt()\n\n\ndef build_experts(args, layer_id, w):\n    \"\"\"Experts 0-2 only (the fetched rows of the fused gate_up/down).\"\"\"\n    p = f\"model.layers.{layer_id}\"\n    gu = f32(w[f\"{p}.mlp.experts.gate_up_proj\"])  # [3, 4608, 5120]\n    down = f32(w[f\"{p}.mlp.experts.down_proj\"])   # [3, 5120, 2304]\n    experts = {}\n    for e in range(3):\n        ex = Expert(args.dim, args.moe_inter_dim, swiglu_limit=args.swiglu_limit)\n        assign(ex.w1.weight, gu[e, :2304].contiguous())\n        assign(ex.w3.weight, gu[e, 2304:].contiguous())\n        assign(ex.w2.weight, down[e].contiguous())\n        experts[e] = ex\n    return experts\n\n\ndef build_shared_expert(args, layer_id, w):\n    p = f\"model.layers.{layer_id}\"\n    ex = Expert(args.dim, args.moe_inter_dim, swiglu_limit=args.swiglu_limit)\n    assign(ex.w1.weight, f32(w[f\"{p}.mlp.shared_experts.gate_proj.weight\"]))\n    assign(ex.w3.weight, f32(w[f\"{p}.mlp.shared_experts.up_proj.weight\"]))\n    assign(ex.w2.weight, f32(w[f\"{p}.mlp.shared_experts.down_proj.weight\"]))\n    return ex\n\n\ndef build_block_shell(args, layer_id, w):\n    \"\"\"Block methods without the 384-expert MoE / giant Engram table.\"\"\"\n    p = f\"model.layers.{layer_id}\"\n    blk = Block.__new__(Block)\n    torch.nn.Module.__init__(blk)  # __init__ would allocate the full 384-expert MoE\n    blk.layer_id = layer_id\n    blk.norm_eps = args.norm_eps\n    blk.hc_mult = args.hc_mult\n    blk.hc_sinkhorn_iters = args.hc_sinkhorn_iters\n    blk.hc_eps = args.hc_eps\n    blk.attn_norm = RMSNorm(args.dim, args.norm_eps)\n    assign(blk.attn_norm.weight, f32(w[f\"{p}.input_layernorm.weight\"]))\n    blk.ffn_norm = RMSNorm(args.dim, args.norm_eps)\n    assign(blk.ffn_norm.weight, f32(w[f\"{p}.post_attention_layernorm.weight\"]))\n    blk.hc_attn_fn = torch.nn.Parameter(f32(w[f\"{p}.attn_hc.fn\"]))\n    blk.hc_attn_base = torch.nn.Parameter(f32(w[f\"{p}.attn_hc.base\"]))\n    blk.hc_attn_scale = torch.nn.Parameter(f32(w[f\"{p}.attn_hc.scale\"]))\n    blk.hc_ffn_fn = torch.nn.Parameter(f32(w[f\"{p}.ffn_hc.fn\"]))\n    blk.hc_ffn_base = torch.nn.Parameter(f32(w[f\"{p}.ffn_hc.base\"]))\n    blk.hc_ffn_scale = torch.nn.Parameter(f32(w[f\"{p}.ffn_hc.scale\"]))\n    return blk\n\n\ndef moe_restricted(x, gate, experts, shared):\n    \"\"\"Mirrors MoE.forward, restricted to shared + experts 0-2.\"\"\"\n    shape = x.size()\n    xf = x.view(-1, x.size(-1))\n    weights, indices = gate(xf)\n    y = torch.zeros_like(xf, dtype=torch.float32)\n    counts = torch.bincount(indices.flatten(), minlength=384).tolist()\n    for e, ex in experts.items():\n        if counts[e] == 0:\n            continue\n        idx, top = torch.where(indices == e)\n        y[idx] += ex(xf[idx], weights[idx, top, None])\n    y += shared(xf)\n    return y.type_as(x).view(shape), weights, indices\n\n\ndef indexer_scores(attn, normed, layer_id):\n    \"\"\"Raw indexer scores (before visibility masking), [1, S, T].\n\n    Replicates Indexer.forward's scoring (q from the attention's qr,\n    rotated with the compress frequencies; keys from shared_attn.index_k\n    as populated by the attn() call just run) without the masking/topk.\n    \"\"\"\n    idx = attn.indexer\n    ratio = attn.compress_ratio\n    seqlen = normed.size(1)\n    n_groups = seqlen // ratio\n    qr = attn.q_norm(attn.wq_a(normed))\n    q = idx.wq_b(qr).unflatten(-1, (idx.n_local_heads, idx.index_head_dim))\n    apply_rotary_emb(q[..., -idx.rope_head_dim:], attn.freqs_cis[:seqlen])\n    index_k = shared_attn.index_k[:, :n_groups]\n    weights = idx.weights_proj(normed) * (idx.softmax_scale * idx.n_heads ** -0.5)\n    scores = torch.einsum(\"bshd,btd->bsht\", q, index_k)\n    return (scores.relu() * weights.unsqueeze(-1)).sum(dim=2)\n\n\ndef block_forward(blk, attn, gate, experts, shared, x, pre_mix, engram_mod=None, hashes=None):\n    \"\"\"One block, following Block.forward line by line (engram first).\"\"\"\n    res = {}\n    res[\"stream_in\"] = x.clone()\n    res[\"pre_mix_in\"] = pre_mix.clone()\n    if engram_mod is not None:\n        x = engram_mod(x, hashes)\n        res[\"engram_out\"] = x.clone()\n    residual = x\n    attn_pre, attn_post, attn_comb = blk.hc_mixes(x, blk.hc_attn_fn, blk.hc_attn_scale, blk.hc_attn_base)\n    res[\"attn_pre\"], res[\"attn_post\"], res[\"attn_comb\"] = attn_pre, attn_post, attn_comb\n    xin = blk.hc_pre(x, pre_mix)\n    attn_in_normed = blk.attn_norm(xin)\n    res[\"attn_in_normed\"] = attn_in_normed\n    attn_out = attn(attn_in_normed, 0)\n    res[\"attn_out\"] = attn_out\n    x = blk.hc_post(attn_out, residual, attn_post, attn_comb)\n    res[\"post_attn_stream\"] = x.clone()\n    residual = x\n    ffn_pre, ffn_post, ffn_comb = blk.hc_mixes(x, blk.hc_ffn_fn, blk.hc_ffn_scale, blk.hc_ffn_base)\n    res[\"ffn_pre\"], res[\"ffn_post\"], res[\"ffn_comb\"] = ffn_pre, ffn_post, ffn_comb\n    ffn_in = blk.hc_pre(x, attn_pre)\n    ffn_in_normed = blk.ffn_norm(ffn_in)\n    res[\"ffn_in_normed\"] = ffn_in_normed\n    moe_out, rweights, rindices = moe_restricted(ffn_in_normed, gate, experts, shared)\n    res[\"moe_out\"] = moe_out\n    res[\"routing_weights\"], res[\"routing_indices\"] = rweights, rindices\n    x = blk.hc_post(moe_out, residual, ffn_post, ffn_comb)\n    res[\"stream_out\"] = x\n    return res, ffn_pre\n\n\ndef main():\n    torch.set_grad_enabled(False)\n    args = build_args()\n    layout = EngramLayout.from_args(args)\n    with open(HASH_PATH) as f:\n        href = json.load(f)\n    hashes = torch.tensor(href[\"hash_ids\"], dtype=torch.long).unsqueeze(0)  # [1,7,2,24]\n    out = {\"token_ids\": TOKEN_IDS, \"compressed_ids\": href[\"compressed_ids\"]}\n\n    w = load(\"embed.safetensors\", \"layer0-attn.safetensors\", \"layer0-rest.safetensors\",\n             \"layer0-gateup.safetensors\", \"layer1-attn.safetensors\",\n             \"layer1-rest.safetensors\", \"layer1-gateup.safetensors\",\n             \"layer2-csa2.safetensors\", \"layer2-rest.safetensors\", \"layer20-csa2.safetensors\",\n             \"layer20-attn.safetensors\", \"layer20-gate.safetensors\", \"head.safetensors\")\n\n    # ---- embedding ----\n    # embed_tokens in the spotcheck dir is already the 7 test-token rows, in prompt order.\n    embed_rows = f32(w[\"model.embed_tokens.weight\"])  # [7, 5120]\n    out[\"embed_rows\"] = b64(embed_rows)\n    h = embed_rows.unsqueeze(0).unsqueeze(2).repeat(1, 1, 4, 1)  # [1,7,4,5120]\n    pre_mix = torch.zeros(1, S, 4)\n    pre_mix[:, :, 0] = 1.0\n\n    # ---- Engram (layer 1): table rows only, dequantized per 32-block ----\n    eng_w = load(\"engram.safetensors\")\n    eng_rows = f32(eng_w[\"model.engram_tables.1.weight\"])        # [168, 256] in id order\n    eng_scales = f32(eng_w[\"model.engram_tables.1.weight_scale_inv\"])  # [168, 8]\n    row_ids = href[\"layer1_hash_ids\"]\n    id_to_pos = {hid: i for i, hid in enumerate(row_ids)}\n\n    def engram_embed_lookup(indices):\n        flat = indices.reshape(-1).tolist()\n        rows = torch.stack([eng_rows[id_to_pos[i]] for i in flat])\n        scales = torch.stack([eng_scales[id_to_pos[i]] for i in flat])\n        vals = rows.view(-1, 8, 32) * scales.unsqueeze(-1)\n        return vals.view(indices.shape[0], indices.shape[1], 24, 256)\n\n    engram1 = Engram.__new__(Engram)\n    torch.nn.Module.__init__(engram1)  # __init__ would allocate the full 384M-row table\n    engram1.layer_id = 1\n    engram1.layer_hash_index = 0\n    engram1.dim = args.dim\n    engram1.hc_mult = args.hc_mult\n    engram1.clamp_value = 1e-6\n    engram1.eps = args.norm_eps\n    engram1.wkv = RefLinear(24 * 256, args.dim * (args.hc_mult + 1))\n    assign(engram1.wkv.weight, f32(w[\"model.layers.1.engram.wkv.weight\"]))\n    engram1.q_weight = torch.nn.Parameter(f32(w[\"model.layers.1.engram.q_weight\"]))\n    engram1.k_weight = torch.nn.Parameter(f32(w[\"model.layers.1.engram.k_weight\"]))\n    engram1.embed = engram_embed_lookup  # plain callable, not a module\n\n    # ---- layers 0, 1, 2 ----\n    for layer_id in (0, 1, 2):\n        shared_attn.compress_kv = None\n        shared_attn.index_k = None\n        shared_attn.topk_idxs = None\n        shared_attn.candidates = None\n        attn = build_attention(args, layer_id, w)\n        blk = build_block_shell(args, layer_id, w)\n        gate = build_gate(args, layer_id, w)\n        shared = build_shared_expert(args, layer_id, w)\n        if layer_id == 2:\n            # Attention half + routing + shared expert only (no routed\n            # experts fetched for layer 2); the restricted MoE sum is\n            # the shared expert alone.\n            residual = h\n            attn_pre, attn_post, attn_comb = blk.hc_mixes(h, blk.hc_attn_fn, blk.hc_attn_scale, blk.hc_attn_base)\n            xin = blk.hc_pre(h, pre_mix)\n            attn_in_normed = blk.attn_norm(xin)\n            # Pre-RoPE latents from a separate compressor (same\n            # weights/input as attn's own); also buffers the remainder.\n            comp2 = build_compressor(args, 2, w)\n            lat_prefill = comp2(attn_in_normed, 0)  # [1,3,512]\n            attn_out = attn(attn_in_normed, 0)\n            x = blk.hc_post(attn_out, residual, attn_post, attn_comb)\n            ffn_pre, ffn_post, ffn_comb = blk.hc_mixes(x, blk.hc_ffn_fn, blk.hc_ffn_scale, blk.hc_ffn_base)\n            ffn_in = blk.hc_pre(x, attn_pre)\n            ffn_in_normed = blk.ffn_norm(ffn_in)\n            rw2, ri2 = gate(ffn_in_normed.view(-1, args.dim))\n            shared_out2 = shared(ffn_in_normed.view(-1, args.dim))\n            # Decode step: replay position 6's normed vector at pos 7.\n            lat_decode = comp2(attn_in_normed[:, 6:7], 7)  # [1,1,512]\n            out[\"layer2\"] = {\n                \"stream_in\": b64(h),\n                \"pre_mix_in\": b64(pre_mix),\n                \"attn_pre\": b64(attn_pre), \"attn_post\": b64(attn_post), \"attn_comb\": b64(attn_comb),\n                \"attn_in_normed\": b64(attn_in_normed),\n                \"attn_out\": b64(attn_out),\n                \"stream_out\": b64(x),\n                \"ffn_pre\": b64(ffn_pre),\n                \"ffn_in_normed\": b64(ffn_in_normed),\n                \"routing_weights\": b64(rw2), \"routing_indices\": ri2.tolist(),\n                \"routing_scores\": b64(routing_scores(ffn_in_normed.view(-1, args.dim), gate)),\n                \"compress_latents\": b64(lat_prefill),\n                \"compress_kv_post_rope\": b64(attn.compress_kv_cache[0, :3].clone()),\n                \"index_keys\": b64(attn.indexer.k_cache[0, :3].clone()),\n                \"index_scores\": b64(indexer_scores(attn, attn_in_normed, 2)),\n                \"index_topk\": shared_attn.topk_idxs.tolist(),\n                \"decode_latent\": b64(lat_decode),\n                \"decode_kv_state\": b64(comp2.kv_state[0].clone()),\n                \"decode_score_state\": b64(comp2.score_state[0].clone()),\n                \"expert_outputs\": {\"shared\": b64(shared_out2)},\n            }\n            h, pre_mix = x, ffn_pre\n            continue\n        experts = build_experts(args, layer_id, w)\n        res, ffn_pre = block_forward(\n            blk, attn, gate, experts, shared, h, pre_mix,\n            engram_mod=engram1 if layer_id == 1 else None,\n            hashes=hashes[:, :, 0] if layer_id == 1 else None,\n        )\n        d = {}\n        for k, v in res.items():\n            if v is None:\n                continue\n            d[k] = b64(v) if torch.is_tensor(v) else v\n        d[\"routing_indices\"] = res[\"routing_indices\"].tolist()\n        ffn_in = res[\"ffn_in_normed\"].view(-1, args.dim)\n        rw, ri = res[\"routing_weights\"], res[\"routing_indices\"]\n        ex_out, ex_rows = {}, {}\n        for e, ex in experts.items():\n            idx, top = torch.where(ri == e)\n            ex_rows[str(e)] = idx.tolist()\n            # Raw per-expert output on ALL rows (weight 1): the isolated\n            # expert check does not depend on any token routing to e.\n            ex_out[str(e) + \"_raw\"] = b64(ex(ffn_in, torch.ones(ffn_in.size(0), 1)))\n            if len(idx) == 0:\n                continue\n            ex_out[str(e)] = b64(ex(ffn_in[idx], rw[idx, top, None]))\n        ex_out[\"shared\"] = b64(shared(ffn_in))\n        d[\"expert_outputs\"] = ex_out\n        d[\"expert_rows\"] = ex_rows\n        d[\"routing_scores\"] = b64(routing_scores(ffn_in, gate))\n        out[f\"layer{layer_id}\"] = d\n        h, pre_mix = res[\"stream_out\"], res[\"ffn_pre\"]\n\n    # ---- YaRN frequencies (reference precompute_freqs_cis) ----\n    fy = precompute_freqs_cis(64, 8, 65536, 160000, 16, 32, 1)\n    fp = precompute_freqs_cis(64, 8, 0, 10000, 16, 32, 1)\n    out[\"freqs_yarn_real\"] = b64(fy.real)\n    out[\"freqs_yarn_imag\"] = b64(fy.imag)\n    out[\"freqs_plain_real\"] = b64(fp.real)\n    out[\"freqs_plain_imag\"] = b64(fp.imag)\n\n    # ---- lm_head on the layer-2 post-attention state ----\n    # hc-meaned (plain mean over the 4 copies), final-normed, then the\n    # 7 test-token rows of lm_head. Not a next-token prediction: the\n    # state is an intermediate, so only the 7x7 logit sub-matrix is\n    # comparable.\n    h2mean = h.mean(dim=2)  # [1,7,5120]\n    norm = RMSNorm(args.dim, args.norm_eps)\n    assign(norm.weight, f32(w[\"model.norm.weight\"]))\n    hn = norm(h2mean)\n    lm_rows = f32(w[\"lm_head.weight\"])  # [7,5120], prompt order\n    out[\"lm_normed_h\"] = b64(hn)\n    out[\"lm_logits_sub\"] = b64(F.linear(hn, lm_rows))\n\n    # ---- layer 20 (synthetic input, 20 rows -> 20 groups -> 3 blocks):\n    # compressor + indexer + attention. 20 rows exercises the multi-block\n    # candidate path; the config-faithful topk (2048) keeps everything,\n    # so the dropping logic is also checked with small topk (unit check).\n    torch.manual_seed(1234)\n    x20 = torch.randn(1, 20, args.dim) * 0.1\n    out[\"layer20_input\"] = b64(x20)\n    shared_attn.compress_kv = None\n    shared_attn.index_k = None\n    shared_attn.topk_idxs = None\n    shared_attn.candidates = None\n    attn20 = build_attention(args, 20, w)\n    blk20 = build_block_shell(args, 20, w)\n    residual = x20.unsqueeze(2).repeat(1, 1, 4, 1)  # hc stream [1,20,4,5120]\n    pre20 = torch.zeros(1, 20, 4)\n    pre20[:, :, 0] = 1.0\n    attn_pre20, attn_post20, attn_comb20 = blk20.hc_mixes(\n        residual, blk20.hc_attn_fn, blk20.hc_attn_scale, blk20.hc_attn_base)\n    xin20 = blk20.hc_pre(residual, pre20)\n    normed20 = blk20.attn_norm(xin20)\n    o20 = attn20(normed20, 0)\n    x20_out = blk20.hc_post(o20, residual, attn_post20, attn_comb20)\n    ffn_pre20, _, _ = blk20.hc_mixes(x20_out, blk20.hc_ffn_fn, blk20.hc_ffn_scale, blk20.hc_ffn_base)\n    ffn_in20 = blk20.hc_pre(x20_out, attn_pre20)\n    ffn_normed20 = blk20.ffn_norm(ffn_in20)\n    gate20 = build_gate(args, 20, w)\n    rw20, ri20 = gate20(ffn_normed20.view(-1, args.dim))\n    comp20 = build_compressor(args, 20, w)\n    lat20 = comp20(normed20, 0)  # ratio 1: [1,20,512] pre-RoPE\n    out[\"layer20_stream_in\"] = b64(residual)\n    out[\"layer20_post_attn_stream\"] = b64(x20_out)\n    out[\"layer20_attn_pre\"] = b64(attn_pre20)\n    out[\"layer20_attn_post\"] = b64(attn_post20)\n    out[\"layer20_attn_comb\"] = b64(attn_comb20)\n    out[\"layer20_ffn_pre\"] = b64(ffn_pre20)\n    out[\"layer20_attn_in_normed\"] = b64(normed20)\n    out[\"layer20_attn_out\"] = b64(o20)\n    out[\"layer20_ffn_in_normed\"] = b64(ffn_normed20)\n    out[\"layer20_routing_weights\"] = b64(rw20)\n    out[\"layer20_routing_indices\"] = ri20.tolist()\n    out[\"layer20_routing_scores\"] = b64(routing_scores(ffn_normed20.view(-1, args.dim), gate20))\n    out[\"layer20_compress_latents\"] = b64(lat20)\n    out[\"layer20_compress_kv_post_rope\"] = b64(attn20.compress_kv_cache[0, :20].clone())\n    out[\"layer20_index_keys\"] = b64(attn20.indexer.k_cache[0, :20].clone())\n    out[\"layer20_index_scores\"] = b64(indexer_scores(attn20, normed20, 20))\n    out[\"layer20_index_topk\"] = shared_attn.topk_idxs.tolist()\n    out[\"layer20_candidates\"] = (shared_attn.candidates.tolist()\n                                 if shared_attn.candidates is not None else None)\n    # Candidate unit check: the real select_candidate_blocks with small\n    # topk, on the last query row's scores (20 groups, 3 blocks).\n    from model import select_candidate_blocks as ref_select_candidates\n    sc19 = indexer_scores(attn20, normed20, 20)[0, 19]  # [20]\n    for tk in (1, 2):\n        m = ref_select_candidates(sc19, 20, tk, 8)\n        out[f\"layer20_candidates_topk{tk}\"] = m.tolist()\n\n    with open(OUT_PATH, \"w\") as f:\n        json.dump(out, f)\n    print(\"driver done\")\n    print(\"layer-2 index_topk:\", out[\"layer2\"][\"index_topk\"])\n    print(\"layer-20 index_topk:\", out[\"layer20_index_topk\"])\n    c = out[\"layer20_candidates\"][0][-1] if out[\"layer20_candidates\"] else None\n    print(\"layer-20 candidates set:\", sum(c) if c else None, \"of\", len(c) if c else 0)\n\n\nif __name__ == \"__main__\":\n    main()\n";
const REF_KERNEL_STUB: string = "#!/usr/bin/env python3\n\"\"\"Pure-torch stand-ins for kernel.py's tilelang kernels (quantization OFF).\n\nThe reference runtime quantizes activations/weights (FP8/FP4) and runs\nattention/Sinkhorn in tilelang kernels. The engine is an FP32 path by\ndesign (deepseek41.ts SS0.4.1), so the comparison target is the reference\nMATH with quantization disabled: act_quant / fp4_act_quant are identity,\nfp8/fp4 GEMMs are never reached (all weights are assigned FP32), and\nsparse_attn / hc_split_sinkhorn are transcribed in torch from kernel.py.\n\"\"\"\nimport torch\n\n\ndef act_quant(x, block_size=128, scale_fmt=None, scale_dtype=torch.float32, inplace=False):\n    # Identity: quantization disabled for the FP32 comparison.\n    if inplace:\n        return x\n    return x, None\n\n\ndef fp4_act_quant(x, block_size=32, inplace=False, scale_dtype=torch.float8_e8m0fnu):\n    if inplace:\n        return x\n    return x, None\n\n\ndef fp8_gemm(*a, **k):\n    raise RuntimeError(\"fp8_gemm reached: a weight was left in FP8 (driver bug)\")\n\n\ndef fp4_gemm(*a, **k):\n    raise RuntimeError(\"fp4_gemm reached: a weight was left in FP4 (driver bug)\")\n\n\ndef sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale):\n    \"\"\"Reference kernel semantics in torch: gather top-k KV, softmax with\n    the per-head sink in the denominator, weighted sum. Invalid (-1)\n    slots contribute nothing; an all-invalid row yields zeros.\"\"\"\n    b, s, h, d = q.shape\n    t = topk_idxs.shape[-1]\n    valid = topk_idxs != -1\n    idx = topk_idxs.clamp_min(0)\n    kv_g = kv.unsqueeze(1).expand(b, s, -1, d).gather(\n        2, idx.unsqueeze(-1).expand(b, s, t, d))\n    scores = torch.einsum(\"bshd,bstd->bsht\", q, kv_g) * softmax_scale\n    scores = scores.masked_fill(~valid.unsqueeze(2), float(\"-inf\"))\n    m = scores.amax(dim=-1, keepdim=True)\n    m = torch.where(torch.isfinite(m), m, torch.full_like(m, -1e30))\n    e = torch.exp(scores - m)\n    e = torch.where(valid.unsqueeze(2), e, torch.zeros_like(e))\n    denom = e.sum(dim=-1) + torch.exp(attn_sink.view(1, 1, h) - m.squeeze(-1))\n    o = torch.einsum(\"bsht,bstd->bshd\", e, kv_g) / denom.unsqueeze(-1)\n    return torch.where(torch.isfinite(o), o, torch.zeros_like(o))\n\n\ndef hc_split_sinkhorn(mixes, hc_scale, hc_base, hc_mult=4, sinkhorn_iters=20, eps=1e-6):\n    \"\"\"Exact transcription of kernel.py hc_split_sinkhorn_kernel.\"\"\"\n    b, s, _ = mixes.shape\n    hc = hc_mult\n    flat = mixes.view(-1, (2 + hc) * hc)\n    pre = torch.sigmoid(flat[:, :hc] * hc_scale[0] + hc_base[:hc]) + eps\n    post = 2 * torch.sigmoid(flat[:, hc:2 * hc] * hc_scale[1] + hc_base[hc:2 * hc])\n    comb = (flat[:, 2 * hc:] * hc_scale[2] + hc_base[2 * hc:]).view(-1, hc, hc)\n    comb = torch.softmax(comb, dim=-1) + eps\n    comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)\n    for _ in range(sinkhorn_iters - 1):\n        comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)\n        comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)\n    return (pre.view(b, s, hc), post.view(b, s, hc), comb.view(b, s, hc, hc))\n";
const REF_IMAGE_STUB: string = "\"\"\"Stubs for the vision/image imports of model.py (text-only run).\"\"\"\nIMAGE = 0\nIMAGE_END = 1\nIMAGE_NEW_LINE = 2\nIMAGE_START = 3\nTEXT = -1\n\n\ndef prepare_vl_inputs(*a, **k):\n    raise RuntimeError(\"vision path not available in the spot-check stubs\")\n";
const REF_VISION_STUB: string = "\"\"\"Stubs for the vision tower (vision_n_layers=0 disables the path).\"\"\"\n\n\nclass Aligner:\n    def __init__(self, *a, **k):\n        raise RuntimeError(\"vision tower not available in the spot-check stubs\")\n\n\nclass ViT:\n    def __init__(self, *a, **k):\n        raise RuntimeError(\"vision tower not available in the spot-check stubs\")\n";
const REF_HASH_IDS: any = {"compressed_ids":[237,5095,251,7208,242,9055,16],"compressed_pad_id":2,"hash_ids":[[[5184683,27616858,44205083,48930683,72087340,90491157,107696542,122953892,136968925,158352751,173777793,191876553,204617348,219018676,224658863,246855728,268680887,275960878,289515523,304300680,324827216,339620865,358763618,376990358],[13339213,20675680,42296486,51386953,79935979,90690191,107996150,124710742,133090590,146292057,160743024,187159630,199630184,222557561,228859268,246985836,270554257,284461199,297084136,307073277,322404972,350535572,359214730,370616412]],[[9883351,23228694,40515402,51248914,68817478,91065339,110262754,122358063,140188396,157754298,160014647,178703620,196377622,221875752,228948425,249357202,268596244,277291736,299053908,310100264,328192646,339422634,354436265,381448884],[12607348,17307529,45711512,59534057,74511599,88283962,103197344,127991414,130940470,156420664,175029118,178284551,198025471,221912982,226370766,244407533,259802771,282105767,294734774,318598807,321609318,341042720,354671950,374980423]],[[15949760,29985930,37081202,61849504,67022691,95419539,109619015,127169985,130625909,147852910,171238257,184810153,197160615,219342567,236623270,246514871,262009997,277141599,288331532,317928648,326993706,340592157,362738098,383022811],[2974204,17731666,32507571,63854029,79575818,95395258,98858656,117574142,135150544,156413552,172175741,182913703,204744695,221952762,225386752,253594287,269548292,273341337,289179145,312086150,322016599,350511614,353058692,381913521]],[[4463097,26184541,47172174,55695052,70554745,92061537,102918705,116469191,143421909,149612599,174227134,187473807,195051000,223465500,234868538,253275275,258599778,273463446,296927258,308814318,322129955,350189814,359633167,383377333],[1850933,19266144,47078936,55265518,75452832,92318512,109500827,127985925,128508451,156679644,175557796,184187983,206731389,222773667,235442008,250868611,271454662,286122107,289209103,315828468,328876567,348512908,363034292,371789926]],[[8434518,28335418,33056762,54845833,79590735,82522014,107990915,114522034,130425857,150965795,160866148,176873966,204352630,218104334,238747352,249482421,265625474,283863772,292296123,304668435,328974802,341520388,359388308,379106837],[15511642,19799350,44525188,61239392,69665586,94157954,98489139,126054713,139053356,149796646,167594211,189386395,202012761,221347336,228940866,253372258,257015096,287916013,294274728,315314213,323264185,338209388,366614273,380659356]],[[9312037,29972297,37799023,53194444,70893711,88155198,104916318,113758389,142621840,152183956,175896156,190440375,196460178,208715506,228655120,240121689,265397127,272380409,303717237,319704389,325147072,341488370,359248649,370118598],[4851293,18536154,42003206,63372335,66173922,95595378,103233265,117427289,138080811,158112787,160545904,185322107,200867393,211326126,238843464,249336060,266162117,282604947,304010603,315873498,334772552,336348481,367804213,381478182]],[[2015414,16004797,37648738,50850112,70820989,93523093,104882589,119349975,138752262,150776212,160571888,183699523,194854276,208493075,237028044,255729859,270488171,280295385,293682285,316616428,321327924,344529071,361853051,368543308],[2633602,23845995,36981965,51364586,66643694,86925592,107201012,119111416,130677380,158045471,167569071,190691599,192069218,217732323,236420603,248701476,258205924,278152303,300782709,308673200,334722942,346384737,355335513,368565205]]],"layer1_hash_ids":[2015414,4463097,5184683,8434518,9312037,9883351,15949760,16004797,23228694,26184541,27616858,28335418,29972297,29985930,33056762,37081202,37648738,37799023,40515402,44205083,47172174,48930683,50850112,51248914,53194444,54845833,55695052,61849504,67022691,68817478,70554745,70820989,70893711,72087340,79590735,82522014,88155198,90491157,91065339,92061537,93523093,95419539,102918705,104882589,104916318,107696542,107990915,109619015,110262754,113758389,114522034,116469191,119349975,122358063,122953892,127169985,130425857,130625909,136968925,138752262,140188396,142621840,143421909,147852910,149612599,150776212,150965795,152183956,157754298,158352751,160014647,160571888,160866148,171238257,173777793,174227134,175896156,176873966,178703620,183699523,184810153,187473807,190440375,191876553,194854276,195051000,196377622,196460178,197160615,204352630,204617348,208493075,208715506,218104334,219018676,219342567,221875752,223465500,224658863,228655120,228948425,234868538,236623270,237028044,238747352,240121689,246514871,246855728,249357202,249482421,253275275,255729859,258599778,262009997,265397127,265625474,268596244,268680887,270488171,272380409,273463446,275960878,277141599,277291736,280295385,283863772,288331532,289515523,292296123,293682285,296927258,299053908,303717237,304300680,304668435,308814318,310100264,316616428,317928648,319704389,321327924,322129955,324827216,325147072,326993706,328192646,328974802,339422634,339620865,340592157,341488370,341520388,344529071,350189814,354436265,358763618,359248649,359388308,359633167,361853051,362738098,368543308,370118598,376990358,379106837,381448884,383022811,383377333],"multipliers":[[76632096046245,4839876093313,35959672319349,73987337458391],[67716810739261,51510806800915,30921347202721,82619226485591]],"primes":[[[16000057,16000079,16000081,16000097,16000121,16000129,16000133,16000183],[16000189,16000207,16000211,16000253,16000277,16000289,16000307,16000321],[16000339,16000381,16000393,16000399,16000403,16000409,16000447,16000463]],[[16000477,16000487,16000499,16000507,16000511,16000573,16000609,16000627],[16000667,16000669,16000693,16000697,16000711,16000729,16000759,16000769],[16000781,16000799,16000813,16000819,16000841,16000877,16000879,16000889]]],"token_ids":[671,6102,294,8760,344,11111,16]};
const REF_BASE_CFG: any = {"beta_fast":32,"beta_slow":1,"candidate_block_size":8,"candidate_source_layer":20,"candidate_topk_blocks":2048,"compress_ratios":[0,0,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,0,0,0],"compress_rope_theta":160000,"dim":5120,"dspark_block_size":5,"dspark_markov_rank":256,"dspark_n_activated_experts":3,"dspark_n_routed_experts":128,"dspark_noise_token_id":128799,"dspark_target_layer_ids":[37,38,39],"dtype":"fp8","engram_compressed_vocab_size":99092,"engram_head_dim":256,"engram_layer_ids":[1,14],"engram_max_ngram_size":4,"engram_n_heads":8,"engram_num_embeddings":[384006168,384016682],"engram_pad_id":2,"engram_vocab_size":16000000,"expert_dtype":"fp4","hc_eps":1e-6,"hc_mult":4,"hc_sinkhorn_iters":20,"head_dim":512,"image_token_id":129264,"index_head_dim":128,"index_n_heads":32,"index_source_layers":[2,8,14,20,24,28,32,36],"index_topk":512,"kv_source_layers":[2,8,14,20],"moe_inter_dim":2304,"n_activated_experts":6,"n_heads":64,"n_layers":40,"n_mtp_layers":3,"n_routed_experts":384,"n_shared_experts":1,"norm_eps":1e-20,"o_groups":8,"o_lora_rank":1024,"original_seq_len":65536,"q_lora_rank":1280,"rope_factor":16,"rope_head_dim":64,"rope_theta":10000,"route_scale":1.5,"score_func":"sqrtsoftplus","swiglu_limit":10.0,"vision_dim":1024,"vision_downsample_ratio":3,"vision_inter_dim":2816,"vision_max_n_token":1024,"vision_max_wh_ratio":null,"vision_min_pixels":295936,"vision_n_heads":16,"vision_n_layers":32,"vision_patch_size":14,"vision_rope_theta":10000,"vocab_size":129280,"window_size":128};

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

function weightsPresent(): boolean {
  if (!existsSync(SPOT_DIR)) return false;
  return readdirSync(SPOT_DIR).some((f) => f.endsWith(".safetensors"));
}

type RefEntry = { shape: number[]; b64: string };

function refF32(entry: RefEntry): Float32Array {
  const buf = Buffer.from(entry.b64, "base64");
  const view = new Float32Array(buf.buffer, buf.byteOffset, buf.length / 4);
  return Float32Array.from(view);
}

/** Row r of a flat [rows, cols] array. */
function rowOf(data: Float32Array, cols: number, r: number): Float32Array {
  return data.subarray(r * cols, (r + 1) * cols);
}

function diffStats(a: Float32Array, b: Float32Array): { max: number; mean: number } {
  assert.equal(a.length, b.length, `length mismatch: ${a.length} vs ${b.length}`);
  let max = 0;
  let sum = 0;
  for (let i = 0; i < a.length; i++) {
    const d = Math.abs((a[i] as number) - (b[i] as number));
    if (d > max) max = d;
    sum += d;
  }
  return { max, mean: sum / a.length };
}

function report(name: string, s: { max: number; mean: number }, tol: number): void {
  const verdict = s.max <= tol ? "PASS" : "FAIL";
  console.log(
    `[spotcheck] ${verdict} ${name}: max=${s.max.toExponential(3)} mean=${s.mean.toExponential(3)} (tol ${tol})`,
  );
}

function checkClose(name: string, a: Float32Array, b: Float32Array, tol: number): void {
  const s = diffStats(a, b);
  report(name, s, tol);
  assert.ok(s.max <= tol, `${name}: max abs diff ${s.max} exceeds ${tol}`);
}

// ---------------------------------------------------------------------------
// Reference driver (runs once, lazily)
// ---------------------------------------------------------------------------

let refCache: any = null;

function runReference(): any {
  if (refCache !== null) return refCache;
  const dir = mkdtempSync(join(tmpdir(), "deepseek41-spotcheck-"));
  writeFileSync(join(dir, "ref_driver.py"), REF_DRIVER);
  writeFileSync(join(dir, "kernel.py"), REF_KERNEL_STUB);
  writeFileSync(join(dir, "image_processor.py"), REF_IMAGE_STUB);
  writeFileSync(join(dir, "vision.py"), REF_VISION_STUB);
  writeFileSync(join(dir, "ref_hash_ids.json"), JSON.stringify(REF_HASH_IDS));
  writeFileSync(join(dir, "base-inf-config.json"), JSON.stringify(REF_BASE_CFG));
  const outPath = join(dir, "ref_out.json");
  const started = Date.now();
  execFileSync(
    "python3",
    [
      join(dir, "ref_driver.py"),
      REPO_ROOT,
      SPOT_DIR,
      outPath,
      join(dir, "ref_hash_ids.json"),
      join(dir, "base-inf-config.json"),
    ],
    { timeout: 600_000, maxBuffer: 64 * 1024 * 1024 },
  );
  console.log(`[spotcheck] reference driver ran in ${((Date.now() - started) / 1000).toFixed(1)}s`);
  refCache = JSON.parse(readFileSync(outPath, "utf8"));
  return refCache;
}

// ---------------------------------------------------------------------------
// Weight assembly (per-test loader, closed after use to bound RAM: the
// loader caches whole mini files and the fused expert tensors decode to
// ~283 MB each)
// ---------------------------------------------------------------------------

function p(layer: number, name: string): string {
  return `model.layers.${layer}.${name}`;
}

async function loadHc(
  loader: SafetensorsWeightLoader,
  layer: number,
): Promise<{ fn: Float32Array; base: Float32Array; scale: Float32Array }> {
  return {
    fn: await loader.loadTensor(p(layer, "attn_hc.fn")),
    base: await loader.loadTensor(p(layer, "attn_hc.base")),
    scale: await loader.loadTensor(p(layer, "attn_hc.scale")),
  };
}

async function loadAttnWeights(
  loader: SafetensorsWeightLoader,
  layer: number,
): Promise<Deepseek41AttentionWeights> {
  const ratio = REAL_CFG.compressRatios[layer] as number;
  const attn: Deepseek41AttentionWeights = {
    qAProj: await loader.loadTensor(p(layer, "self_attn.q_a_proj.weight")),
    qANorm: await loader.loadTensor(p(layer, "self_attn.q_a_norm.weight")),
    qBProj: await loader.loadTensor(p(layer, "self_attn.q_b_proj.weight")),
    kvProj: await loader.loadTensor(p(layer, "self_attn.kv_proj.weight")),
    kvNorm: await loader.loadTensor(p(layer, "self_attn.kv_norm.weight")),
    oAProj: await loader.loadTensor(p(layer, "self_attn.o_a_proj.weight")),
    oBProj: await loader.loadTensor(p(layer, "self_attn.o_b_proj.weight")),
    sinks: await loader.loadTensor(p(layer, "self_attn.sinks")),
  };
  if (REAL_CFG.kvSourceLayerIds.includes(layer)) {
    const comp: Deepseek41AttentionWeights["compressor"] = {
      kvProj: await loader.loadTensor(p(layer, "self_attn.compressor.kv_proj.weight")),
      kvNorm: await loader.loadTensor(p(layer, "self_attn.compressor.kv_norm.weight")),
    };
    if (ratio > 1) {
      comp.wgate = await loader.loadTensor(p(layer, "self_attn.compressor.gate_proj.weight"));
    }
    attn.compressor = comp;
  }
  if (REAL_CFG.indexSourceLayerIds.includes(layer)) {
    attn.indexer = {
      qBProj: await loader.loadTensor(p(layer, "self_attn.indexer.q_b_proj.weight")),
      kProj: await loader.loadTensor(p(layer, "self_attn.indexer.k_proj.weight")),
      kNorm: await loader.loadTensor(p(layer, "self_attn.indexer.k_norm.weight")),
      weightsProj: await loader.loadTensor(p(layer, "self_attn.indexer.weights_proj.weight")),
    };
  }
  return attn;
}

/** Fused gate_up_proj is [experts, 4608, 5120]: first 2304 rows = gate (w1), next 2304 = up (w3). */
function splitExpert(
  gateUp: Float32Array,
  down: Float32Array,
  e: number,
): Deepseek41ExpertWeights {
  const gateRows = 2304 * 5120;
  const base = e * 4608 * 5120;
  return {
    gate: gateUp.subarray(base, base + gateRows),
    up: gateUp.subarray(base + gateRows, base + 2 * gateRows),
    down: down.subarray(e * 5120 * 2304, (e + 1) * 5120 * 2304),
  };
}

async function loadMoeWeights(
  loader: SafetensorsWeightLoader,
  layer: number,
  opts: { experts: boolean; shared: boolean },
): Promise<Deepseek41MoeWeights> {
  // Layer 20 has no shared/routed experts fetched (coverage limit), so
  // the shared loads are conditional: routing needs router+bias only.
  const moe: Deepseek41MoeWeights = {
    router: await loader.loadTensor(p(layer, "mlp.gate.weight")),
    routerBias: await loader.loadTensor(p(layer, "mlp.gate.e_score_correction_bias")),
    experts: [],
    sharedGate: new Float32Array(0),
    sharedUp: new Float32Array(0),
    sharedDown: new Float32Array(0),
  };
  if (opts.shared) {
    moe.sharedGate = await loader.loadTensor(p(layer, "mlp.shared_experts.gate_proj.weight"));
    moe.sharedUp = await loader.loadTensor(p(layer, "mlp.shared_experts.up_proj.weight"));
    moe.sharedDown = await loader.loadTensor(p(layer, "mlp.shared_experts.down_proj.weight"));
  }
  if (opts.experts) {
    const gateUp = await loader.loadTensor(p(layer, "mlp.experts.gate_up_proj"));
    const down = await loader.loadTensor(p(layer, "mlp.experts.down_proj"));
    for (let e = 0; e < 3; e++) moe.experts.push(splitExpert(gateUp, down, e));
  }
  return moe;
}

async function loadEngramWeights(
  loader: SafetensorsWeightLoader,
  layer: number,
): Promise<Deepseek41EngramWeights> {
  return {
    wkv: await loader.loadTensor(p(layer, "engram.wkv.weight")),
    qWeight: await loader.loadTensor(p(layer, "engram.q_weight")),
    kWeight: await loader.loadTensor(p(layer, "engram.k_weight")),
  };
}

/**
 * Engram table remap. The engine's engramForward indexes table rows by
 * hash id, but the checkpoint's weight_scale_inv is [N, 8] (one scale
 * per 32-element block) while the engine's Deepseek41EngramTable holds
 * one scalar scale per row (demo form). So the rows are pre-dequantized
 * here (row.reshape(8,32) * scale_inv, FP32) and scale is set to 1;
 * the reference's .to(bfloat16) rounding after dequant is skipped on
 * both sides (FP32 path). The 168 fetched rows are stored in ascending
 * hash-id order (see the spotcheck manifest's engram_row_ids), so the
 * test passes REMAPPED ids (positions 0..167) and the reference's hash
 * ids are mapped through idToPos.
 */
async function loadEngramTable(
  loader: SafetensorsWeightLoader,
): Promise<{ table: Deepseek41EngramTable; idToPos: Map<number, number> }> {
  const rows = await loader.loadTensor("model.engram_tables.1.weight"); // [168, 256]
  const scales = await loader.loadTensor("model.engram_tables.1.weight_scale_inv"); // [168, 8]
  const rowIds: number[] = REF_HASH_IDS.layer1_hash_ids;
  assert.equal(rows.length, 168 * 256);
  assert.equal(scales.length, 168 * 8);
  const weight = new Float32Array(168 * 256);
  for (let r = 0; r < 168; r++) {
    for (let d = 0; d < 256; d++) {
      weight[r * 256 + d] =
        (rows[r * 256 + d] as number) * (scales[r * 8 + (d >> 5)] as number);
    }
  }
  const scale = new Float32Array(168).fill(1);
  return { table: { weight, scale }, idToPos: new Map(rowIds.map((id, i) => [id, i])) };
}

async function loadLayerWeights(
  loader: SafetensorsWeightLoader,
  layer: number,
  opts: { experts: boolean; engram: boolean },
): Promise<Deepseek41LayerWeights> {
  const attnHc = await loadHc(loader, layer);
  const ffnHc = {
    fn: await loader.loadTensor(p(layer, "ffn_hc.fn")),
    base: await loader.loadTensor(p(layer, "ffn_hc.base")),
    scale: await loader.loadTensor(p(layer, "ffn_hc.scale")),
  };
  const w: Deepseek41LayerWeights = {
    inputNorm: await loader.loadTensor(p(layer, "input_layernorm.weight")),
    postNorm: await loader.loadTensor(p(layer, "post_attention_layernorm.weight")),
    attn: await loadAttnWeights(loader, layer),
    moe: await loadMoeWeights(loader, layer, { experts: opts.experts, shared: true }),
    hcAttnFn: attnHc.fn,
    hcAttnBase: attnHc.base,
    hcAttnScale: attnHc.scale,
    hcFfnFn: ffnHc.fn,
    hcFfnBase: ffnHc.base,
    hcFfnScale: ffnHc.scale,
  };
  if (opts.engram) w.engram = await loadEngramWeights(loader, layer);
  return w;
}

function skipIfAbsent(t: { skip: (msg: string) => void }): boolean {
  if (!weightsPresent()) {
    t.skip("DeepSeek-V4.1 spot-check weights not present — skipping");
    return true;
  }
  return false;
}

// ---------------------------------------------------------------------------
// Checks that need no weights (run always)
// ---------------------------------------------------------------------------

test("tokenizer ids + index semantics (§0.2a/b) + DSpark hunt (obliterated index)", () => {
  // The tokenizer-ids check needs the 10 MB tokenizer.json, which is
  // never pushed to the repo (push size limit); without it the loader
  // falls back to byte ids. The index checks below need only the
  // pushed index/config and always run.
  if (existsSync(join(REPO_ROOT, "models", "deepseek41", "tokenizer.json"))) {
    const tok = loadTokenizer(join(REPO_ROOT, "models", "deepseek41"));
    const ids = tok.encode(PROMPT);
    assert.deepEqual(ids, TOKEN_IDS, "tokenizer ids for the fixed prompt");
  } else {
    console.log("[spotcheck] SKIP tokenizer ids: models/deepseek41/tokenizer.json not present (10 MB tokenizer is never pushed to the repo)");
  }
  assert.deepEqual(REF_HASH_IDS.token_ids, TOKEN_IDS);
  assert.deepEqual(REF_HASH_IDS.compressed_ids, [237, 5095, 251, 7208, 242, 9055, 16]);
  assert.equal(REF_HASH_IDS.compressed_pad_id, 2);

  const index = JSON.parse(readFileSync(INDEX_PATH, "utf8"));
  const wm: Record<string, string> = index.weight_map;
  const cfg = JSON.parse(readFileSync(CONFIG_PATH, "utf8"));
  const ratios: number[] = cfg.compress_ratios;
  assert.equal(ratios.length, 43);
  assert.equal(REAL_CFG.compressRatios.length, 43);
  assert.deepEqual(REAL_CFG.compressRatios, ratios);
  // §0.2(a): only kv_source layers own a Compressor; only index_source
  // layers own an Indexer; ratio>0 non-source layers own neither.
  const compLayers = new Set<number>();
  const idxLayers = new Set<number>();
  for (const name of Object.keys(wm)) {
    const m = /^model\.layers\.(\d+)\.self_attn\.(compressor|indexer)\./.exec(name);
    if (m) (m[2] === "compressor" ? compLayers : idxLayers).add(Number(m[1]));
  }
  assert.deepEqual([...compLayers].sort((a, b) => a - b), cfg.kv_source_layer_ids);
  assert.deepEqual([...idxLayers].sort((a, b) => a - b), cfg.index_source_layer_ids);
  for (let L = 0; L < 40; L++) {
    if (ratios[L] === 0) {
      assert.ok(!compLayers.has(L) && !idxLayers.has(L), `ratio-0 layer ${L} must own no compressor/indexer`);
    }
  }
  // §0.2(b): no encoder/decoder split anywhere in the shipped
  // checkpoint — no *decoder*/*encoder*/*cross* tensors, one 40-layer
  // stack (layers 0-39 only).
  for (const pat of ["decoder", "encoder", "cross_attn", "cross"]) {
    assert.equal(
      Object.keys(wm).filter((k) => k.includes(pat)).length,
      0,
      `unexpected ${pat} tensors in the obliterated index`,
    );
  }
  // DSpark hunt (obliterated index): no mtp.*/dspark.*/markov.*/
  // confidence.*/vision.* tensors at all.
  for (const pat of ["mtp.", "dspark", "markov", "confidence", "vision"]) {
    const hits = Object.keys(wm).filter((k) => k.includes(pat));
    assert.equal(hits.length, 0, `unexpected ${pat} tensors: ${hits.slice(0, 3).join(", ")}`);
  }
  console.log(
    `[spotcheck] PASS index semantics: compressor on ${[...compLayers].sort((a, b) => a - b)}, indexer on ${[...idxLayers].sort((a, b) => a - b)}; 0 mtp/dspark/markov/confidence/vision tensors in the 1008-tensor obliterated index`,
  );
});

test("Engram hash ids: engine vs reference engram.py (exact)", () => {
  // No weights needed: layout + embedded reference ids only.
  const layout = buildEngramLayout(REAL_CFG);
  // Primes must match exactly (same prime search as the reference).
  assert.deepEqual(layout.primes, REF_HASH_IDS.primes, "engram bucket primes");
  const history: number[] = REF_HASH_IDS.compressed_ids;
  let matched = 0;
  let total = 0;
  for (let pos = 0; pos < S; pos++) {
    const ids = engramHashIds(history, pos, layout, REAL_CFG);
    assert.equal(ids.length, 48); // 2 engram layers x 24 cols
    for (let li = 0; li < 2; li++) {
      for (let c = 0; c < 24; c++) {
        total++;
        if (ids[li * 24 + c] === REF_HASH_IDS.hash_ids[pos][li][c]) matched++;
      }
    }
  }
  console.log(
    `[spotcheck] hash ids: ${matched}/${total} match; ` +
      `ref multipliers layer 1 ${JSON.stringify(REF_HASH_IDS.multipliers[0])} vs ` +
      `engine (numpy PCG64) ${JSON.stringify(layout.multipliers[0].map((m) => m.toString()))}`,
  );
  assert.equal(matched, total, `hash ids diverge: ${matched}/${total} match`);
});

// ---------------------------------------------------------------------------
// Checks against the live reference driver (skip when weights absent)
// ---------------------------------------------------------------------------

test("YaRN frequencies vs precompute_freqs_cis (plain + YaRN)", async (t) => {
  if (skipIfAbsent(t)) return;
  const ref = runReference();
  // dim 64 = rope_head_dim; positions 0..7.
  for (let pos = 0; pos < 8; pos++) {
    const yarn = yarnFreqs(pos, 64, 160000, 65536, 16, 32, 1);
    checkClose(
      `yarn cos pos ${pos}`,
      yarn.cos,
      Float32Array.from(refF32(ref.freqs_yarn_real).subarray(pos * 32, (pos + 1) * 32)),
      TOL_FP32,
    );
    checkClose(
      `yarn sin pos ${pos}`,
      yarn.sin,
      Float32Array.from(refF32(ref.freqs_yarn_imag).subarray(pos * 32, (pos + 1) * 32)),
      TOL_FP32,
    );
    const plain = yarnFreqs(pos, 64, 10000, 0, 16, 32, 1);
    checkClose(
      `plain cos pos ${pos}`,
      plain.cos,
      Float32Array.from(refF32(ref.freqs_plain_real).subarray(pos * 32, (pos + 1) * 32)),
      TOL_FP32,
    );
    checkClose(
      `plain sin pos ${pos}`,
      plain.sin,
      Float32Array.from(refF32(ref.freqs_plain_imag).subarray(pos * 32, (pos + 1) * 32)),
      TOL_FP32,
    );
  }
});

test("mHC mixes vs reference Block.hc_mixes (layers 0,1,2,20)", async (t) => {
  if (skipIfAbsent(t)) return;
  const ref = runReference();
  const loader = openWeightLoader(SPOT_DIR);
  try {
    for (const L of [0, 1, 2] as const) {
      const layer = ref[`layer${L}`];
      // The attn mixes run on the stream AFTER the Engram write at
      // layer 1 (engram_out), not on the pre-Engram stream_in.
      const streamIn = refF32(L === 1 ? layer.engram_out : layer.stream_in); // [1,7,4,5120]
      const attnHc = await loadHc(loader, L);
      const ffnHc = {
        fn: await loader.loadTensor(p(L, "ffn_hc.fn")),
        base: await loader.loadTensor(p(L, "ffn_hc.base")),
        scale: await loader.loadTensor(p(L, "ffn_hc.scale")),
      };
      const preRef = refF32(layer.attn_pre);
      const postRef = refF32(layer.attn_post);
      const combRef = refF32(layer.attn_comb);
      for (let r = 0; r < S; r++) {
        const mixes = hcMixes(rowOf(streamIn, 4 * 5120, r), attnHc.fn, attnHc.scale, attnHc.base, REAL_CFG);
        checkClose(`L${L} attn pre row ${r}`, mixes.pre, rowOf(preRef, 4, r), TOL_FP32);
        checkClose(`L${L} attn post row ${r}`, mixes.post, rowOf(postRef, 4, r), TOL_FP32);
        checkClose(`L${L} attn comb row ${r}`, mixes.comb, rowOf(combRef, 16, r), TOL_FP32);
      }
      // FFN mixes run on the REFERENCE's post-attention stream
      // (dumped by the driver), so hcMixes is isolated from hcPost
      // (checked separately).
      const ffnPreRef = refF32(layer.ffn_pre);
      // Layer 2 dumps ffn_pre only (no ffn_post/ffn_comb: its FFN half
      // is not run by the driver); its post-attention stream is
      // stream_out, which the driver does dump.
      const postStreamRef = refF32(L === 2 ? layer.stream_out : layer.post_attn_stream);
      const ffnPostRef = L === 2 ? null : refF32(layer.ffn_post);
      const ffnCombRef = L === 2 ? null : refF32(layer.ffn_comb);
      for (let r = 0; r < S; r++) {
        const mixes = hcMixes(rowOf(postStreamRef, 4 * 5120, r), ffnHc.fn, ffnHc.scale, ffnHc.base, REAL_CFG);
        checkClose(`L${L} ffn pre row ${r}`, mixes.pre, rowOf(ffnPreRef, 4, r), TOL_FP32);
        if (ffnPostRef !== null && ffnCombRef !== null) {
          checkClose(`L${L} ffn post row ${r}`, mixes.post, rowOf(ffnPostRef, 4, r), TOL_FP32);
          checkClose(`L${L} ffn comb row ${r}`, mixes.comb, rowOf(ffnCombRef, 16, r), TOL_FP32);
        }
      }
    }
    // Layer 20 (synthetic input, 20 rows).
    const stream20 = refF32(ref.layer20_stream_in);
    const attnHc20 = await loadHc(loader, 20);
    for (let r = 0; r < 20; r++) {
      const mixes = hcMixes(rowOf(stream20, 4 * 5120, r), attnHc20.fn, attnHc20.scale, attnHc20.base, REAL_CFG);
      checkClose(`L20 attn pre row ${r}`, mixes.pre, rowOf(refF32(ref.layer20_attn_pre), 4, r), TOL_FP32);
      checkClose(`L20 attn post row ${r}`, mixes.post, rowOf(refF32(ref.layer20_attn_post), 4, r), TOL_FP32);
      checkClose(`L20 attn comb row ${r}`, mixes.comb, rowOf(refF32(ref.layer20_attn_comb), 16, r), TOL_FP32);
    }
    const ffnHc20 = {
      fn: await loader.loadTensor(p(20, "ffn_hc.fn")),
      base: await loader.loadTensor(p(20, "ffn_hc.base")),
      scale: await loader.loadTensor(p(20, "ffn_hc.scale")),
    };
    const post20 = refF32(ref.layer20_post_attn_stream);
    for (let r = 0; r < 20; r++) {
      const mixes = hcMixes(rowOf(post20, 4 * 5120, r), ffnHc20.fn, ffnHc20.scale, ffnHc20.base, REAL_CFG);
      checkClose(`L20 ffn pre row ${r}`, mixes.pre, rowOf(refF32(ref.layer20_ffn_pre), 4, r), TOL_FP32);
    }
  } finally {
    loader.close();
  }
});

test("hcPost vs reference Block.hc_post (layers 0,1,2,20)", async (t) => {
  if (skipIfAbsent(t)) return;
  const ref = runReference();
  const hcPostFailures: string[] = [];
  // hcPost collapses one sublayer output back to hc copies, mixing
  // the residual through comb. The reference sums over the comb's
  // first index (output copy j takes sum_k comb[k,j] * residual[k]);
  // the engine previously summed over the second (output copy c takes
  // sum_r comb[c,r] * residual[r]) — i.e. the comb transposed — fixed
  // 2026-11-23 (see docs/research/deepseek41-spotcheck-fixes.md).
  for (const L of [0, 1, 2, 20] as const) {
    const layer = L === 20 ? null : ref[`layer${L}`];
    // The residual for hcPost is the stream the sub-block read: for
    // layer 1 that is the stream AFTER the Engram write (engram_out),
    // not the pre-Engram stream_in — the same distinction the mHC test
    // already makes. Feeding stream_in here left L1 failing at 9.25e-1
    // even after the transpose fix (the Engram write's own magnitude),
    // which is what exposed this test bug.
    const streamIn = refF32(
      L === 20 ? ref.layer20_stream_in : L === 1 ? (layer as any).engram_out : (layer as any).stream_in,
    );
    const attnOut = refF32(L === 20 ? ref.layer20_attn_out : (layer as any).attn_out);
    const postRef = refF32(L === 20 ? ref.layer20_attn_post : (layer as any).attn_post);
    const combRef = refF32(L === 20 ? ref.layer20_attn_comb : (layer as any).attn_comb);
    const postStreamRef = refF32(
      L === 20 ? ref.layer20_post_attn_stream : L === 2 ? (layer as any).stream_out : (layer as any).post_attn_stream,
    );
    const rows = L === 20 ? 20 : S;
    let worst = { max: 0, mean: 0 };
    for (let r = 0; r < rows; r++) {
      const out = hcPost(
        rowOf(attnOut, 5120, r),
        rowOf(streamIn, 4 * 5120, r),
        rowOf(postRef, 4, r),
        rowOf(combRef, 16, r),
        REAL_CFG,
      );
      const s = diffStats(out, rowOf(postStreamRef, 4 * 5120, r));
      if (s.max > worst.max) worst = s;
    }
    report(`L${L} hcPost (${rows} rows)`, worst, TOL_FP32);
    if (worst.max > TOL_FP32) {
      hcPostFailures.push(`L${L} hcPost: worst max ${worst.max} exceeds ${TOL_FP32}`);
    }
  }
  assert.deepEqual(hcPostFailures, [], `hcPost failures: ${hcPostFailures.join("; ")}`);
});

test("MoE routing on real weights (layers 0,1,2,20)", async (t) => {
  if (skipIfAbsent(t)) return;
  const ref = runReference();
  const loader = openWeightLoader(SPOT_DIR);
  try {
    for (const L of [0, 1, 2] as const) {
      const layer = ref[`layer${L}`];
      const moe = await loadMoeWeights(loader, L, { experts: false, shared: false });
      const ffnIn = refF32(layer.ffn_in_normed);
      const wRef = refF32(layer.routing_weights);
      const sRef = refF32(layer.routing_scores);
      for (let r = 0; r < S; r++) {
        const res = routeExperts(rowOf(ffnIn, 5120, r), moe, REAL_CFG);
        assert.deepEqual(res.indices, layer.routing_indices[r], `L${L} routing indices row ${r}`);
        checkClose(`L${L} routing weights row ${r}`, Float32Array.from(res.weights), rowOf(wRef, 6, r), TOL_BF16);
        checkClose(`L${L} routing scores row ${r}`, res.scores, rowOf(sRef, 384, r), TOL_BF16);
      }
      console.log(`[spotcheck] PASS L${L} routing: indices exact, weights/scores < ${TOL_BF16} (7 rows)`);
    }
    // Layer 20 (synthetic input, 20 rows).
    const moe20 = await loadMoeWeights(loader, 20, { experts: false, shared: false });
    const ffn20 = refF32(ref.layer20_ffn_in_normed);
    const w20 = refF32(ref.layer20_routing_weights);
    const s20 = refF32(ref.layer20_routing_scores);
    for (let r = 0; r < 20; r++) {
      const res = routeExperts(rowOf(ffn20, 5120, r), moe20, REAL_CFG);
      assert.deepEqual(res.indices, ref.layer20_routing_indices[r], `L20 routing indices row ${r}`);
      checkClose(`L20 routing weights row ${r}`, Float32Array.from(res.weights), rowOf(w20, 6, r), TOL_BF16);
      checkClose(`L20 routing scores row ${r}`, res.scores, rowOf(s20, 384, r), TOL_BF16);
    }
    console.log(`[spotcheck] PASS L20 routing: indices exact, weights/scores < ${TOL_BF16} (20 rows)`);
  } finally {
    loader.close();
  }
});

test("per-expert + shared outputs on real weights (layers 0,1; shared layer 2)", async (t) => {
  if (skipIfAbsent(t)) return;
  const ref = runReference();
  const loader = openWeightLoader(SPOT_DIR);
  try {
    for (const L of [0, 1] as const) {
      const layer = ref[`layer${L}`];
      const moe = await loadMoeWeights(loader, L, { experts: true, shared: true });
      const ffnIn = refF32(layer.ffn_in_normed);
      for (let e = 0; e < 3; e++) {
        const refOut = refF32(layer.expert_outputs[`${e}_raw`]);
        for (let r = 0; r < S; r++) {
          const out = deepseekExpertForward(rowOf(ffnIn, 5120, r), moe.experts[e] as Deepseek41ExpertWeights, REAL_CFG.swigluLimit);
          checkClose(`L${L} expert ${e} row ${r}`, out, rowOf(refOut, 5120, r), TOL_BF16);
        }
      }
      const sharedRef = refF32(layer.expert_outputs.shared);
      const shared: Deepseek41ExpertWeights = { gate: moe.sharedGate, up: moe.sharedUp, down: moe.sharedDown };
      for (let r = 0; r < S; r++) {
        const out = deepseekExpertForward(rowOf(ffnIn, 5120, r), shared, REAL_CFG.swigluLimit);
        checkClose(`L${L} shared expert row ${r}`, out, rowOf(sharedRef, 5120, r), TOL_BF16);
      }
    }
    // Layer 2: routed experts not fetched; the shared expert is.
    const moe2 = await loadMoeWeights(loader, 2, { experts: false, shared: true });
    const shared2: Deepseek41ExpertWeights = { gate: moe2.sharedGate, up: moe2.sharedUp, down: moe2.sharedDown };
    const ffn2 = refF32(ref.layer2.ffn_in_normed);
    const sharedRef2 = refF32(ref.layer2.expert_outputs.shared);
    for (let r = 0; r < S; r++) {
      const out = deepseekExpertForward(rowOf(ffn2, 5120, r), shared2, REAL_CFG.swigluLimit);
      checkClose(`L2 shared expert row ${r}`, out, rowOf(sharedRef2, 5120, r), TOL_BF16);
    }
  } finally {
    loader.close();
  }
});

test("compressor latents (layer 2 prefill + decode; layer 20 ratio 1)", async (t) => {
  if (skipIfAbsent(t)) return;
  const ref = runReference();
  const loader = openWeightLoader(SPOT_DIR);
  try {
    // Layer 2, ratio 2: prefill on the 7 reference normed rows.
    const attn2 = await loadAttnWeights(loader, 2);
    const comp2 = attn2.compressor as NonNullable<Deepseek41AttentionWeights["compressor"]>;
    const normed2 = refF32(ref.layer2.attn_in_normed);
    const state2 = newCompressorState(2, REAL_CFG.headDim);
    const lat = compressorForward(normed2, S, 0, 2, comp2, state2, REAL_CFG);
    assert.ok(lat !== null, "layer-2 prefill must yield 3 latents");
    checkClose("L2 compressor prefill latents", lat as Float32Array, refF32(ref.layer2.compress_latents), TOL_BF16);
    assert.equal(state2.filled, 1, "layer-2 prefill buffers the 1 remainder token (row 6)");
    // Decode step: replay position 6's normed vector at position 7.
    const latD = compressorForward(rowOf(normed2, 5120, 6), 1, 7, 2, comp2, state2, REAL_CFG);
    assert.ok(latD !== null, "layer-2 decode step must complete the group");
    checkClose("L2 compressor decode latent", latD as Float32Array, refF32(ref.layer2.decode_latent), TOL_BF16);
    assert.equal(state2.filled, 0, "decode step drains the partial group");
    // Layer 20, ratio 1: plain projection, 20 rows -> 20 latents.
    const attn20 = await loadAttnWeights(loader, 20);
    const comp20 = attn20.compressor as NonNullable<Deepseek41AttentionWeights["compressor"]>;
    const normed20 = refF32(ref.layer20_attn_in_normed);
    const state20 = newCompressorState(1, REAL_CFG.headDim);
    const lat20 = compressorForward(normed20, 20, 0, 1, comp20, state20, REAL_CFG);
    assert.ok(lat20 !== null, "layer-20 ratio-1 must yield 20 latents");
    checkClose("L20 compressor latents", lat20 as Float32Array, refF32(ref.layer20_compress_latents), TOL_BF16);
  } finally {
    loader.close();
  }
});

test("indexer scores / top-k + candidate blocks (layers 2, 20)", async (t) => {
  if (skipIfAbsent(t)) return;
  const ref = runReference();
  const loader = openWeightLoader(SPOT_DIR);
  // A score failure in one layer must not hide the other layer or the
  // candidate checks: collect and assert at the end.
  const scoreFailures: string[] = [];
  try {
    for (const L of [2, 20] as const) {
      const attn = await loadAttnWeights(loader, L);
      const idx = attn.indexer as NonNullable<Deepseek41AttentionWeights["indexer"]>;
      const ratio = REAL_CFG.compressRatios[L] as number;
      const rows = L === 2 ? S : 20;
      const groups = L === 2 ? 3 : 20;
      const offset = L === 2 ? S : 20; // reference topk values are cache positions: group + offset
      const normed = refF32(L === 2 ? ref.layer2.attn_in_normed : ref.layer20_attn_in_normed);
      const keysRef = refF32(L === 2 ? ref.layer2.index_keys : ref.layer20_index_keys);
      const scoresRef = refF32(L === 2 ? ref.layer2.index_scores : ref.layer20_index_scores);
      const topkRef: number[][] = (L === 2 ? ref.layer2.index_topk : ref.layer20_index_topk)[0];
      const allKeys: Float32Array[] = [];
      for (let g = 0; g < groups; g++) allKeys.push(rowOf(keysRef, REAL_CFG.indexHeadDim, g));
      let worstScores = { max: 0, mean: 0 };
      for (let r = 0; r < rows; r++) {
        // qIdx / headWeights built with the engine's own projections
        // (mirrors csa2AttentionRowForward's indexer path).
        const row = rowOf(normed, 5120, r);
        const qrRaw = matmulTransposeB(row, 1, 5120, attn.qAProj, REAL_CFG.qLoraRank, 5120);
        const qr = rmsNorm(qrRaw, attn.qANorm, REAL_CFG.rmsNormEps);
        const qIdxRaw = matmulTransposeB(qr, 1, REAL_CFG.qLoraRank, idx.qBProj, REAL_CFG.indexNHeads * REAL_CFG.indexHeadDim, REAL_CFG.qLoraRank);
        const qIdx = Float32Array.from(qIdxRaw);
        rotateRopeTail(qIdx, 1, REAL_CFG.indexNHeads, REAL_CFG.indexHeadDim, Math.min(REAL_CFG.ropeHeadDim, REAL_CFG.indexHeadDim), [r], REAL_CFG.compressRopeTheta, REAL_CFG.originalSeqLen, REAL_CFG.yarnFactor, REAL_CFG.yarnBetaFast, REAL_CFG.yarnBetaSlow, false);
        const headWRaw = matmulTransposeB(row, 1, 5120, idx.weightsProj, REAL_CFG.indexNHeads, 5120);
        const hwScale = (1 / Math.sqrt(REAL_CFG.indexHeadDim)) * (1 / Math.sqrt(REAL_CFG.indexNHeads));
        const headWeights = new Float32Array(REAL_CFG.indexNHeads);
        for (let hh = 0; hh < REAL_CFG.indexNHeads; hh++) headWeights[hh] = (headWRaw[hh] as number) * hwScale;
        // (a) scores over ALL keys vs the reference's raw scores.
        // Recorded, not asserted per row: a score failure must not
        // hide the top-k result below.
        const resAll = indexerTopk(qIdx, headWeights, allKeys, r, REAL_CFG, { isCandidateSource: L === 20, usesCandidates: false, candidates: null });
        const sRow = diffStats(resAll.scores, rowOf(scoresRef, groups, r));
        if (sRow.max > worstScores.max) worstScores = sRow;
        // (b) top-k over the VISIBLE keys only (a group is visible
        // once the query has passed its last token) vs the reference's
        // masked top-k (cache positions mapped back to group ids).
        const visible: number[] = [];
        for (let g = 0; g < groups; g++) {
          const lastToken = (g + 1) * ratio - 1;
          if (lastToken <= r) visible.push(g);
        }
        const resVis = indexerTopk(qIdx, headWeights, visible.map((g) => allKeys[g] as Float32Array), r, REAL_CFG, { isCandidateSource: false, usesCandidates: false, candidates: null });
        const engineTopk = resVis.idxs.map((vi) => visible[vi] as number).sort((a, b) => a - b);
        const refTopk = (topkRef[r] as number[]).filter((v) => v >= 0).map((v) => v - offset).sort((a, b) => a - b);
        assert.deepEqual(engineTopk, refTopk, `L${L} indexer top-k row ${r}`);
      }
      report(`L${L} indexer scores (${rows} rows)`, worstScores, TOL_BF16);
      if (worstScores.max > TOL_BF16) {
        scoreFailures.push(`L${L} indexer scores: worst max ${worstScores.max} exceeds ${TOL_BF16}`);
      }
      console.log(`[spotcheck] PASS L${L} indexer: top-k exact (${rows} rows)`);
    }
    // Candidate blocks (layer 20, last query row's scores, 20 groups).
    const scores19 = rowOf(refF32(ref.layer20_index_scores), 20, 19);
    const candRef: boolean[] = ref.layer20_candidates[0][19];
    const cand = selectCandidateBlocks(scores19, 20, REAL_CFG.candidateTopkBlocks, REAL_CFG.candidateBlockSize);
    assert.deepEqual(cand, candRef, "L20 candidates (config topk 2048)");
    const cand1 = selectCandidateBlocks(scores19, 20, 1, REAL_CFG.candidateBlockSize);
    assert.deepEqual(cand1, ref.layer20_candidates_topk1, "L20 candidates (unit topk 1)");
    const cand2 = selectCandidateBlocks(scores19, 20, 2, REAL_CFG.candidateBlockSize);
    assert.deepEqual(cand2, ref.layer20_candidates_topk2, "L20 candidates (unit topk 2)");
    console.log("[spotcheck] PASS L20 candidates: config mask + topk-1/topk-2 unit masks exact");
    assert.deepEqual(scoreFailures, [], `indexer score failures: ${scoreFailures.join("; ")}`);
  } finally {
    loader.close();
  }
});

test("CSA2 attention rows vs reference (layers 0,1,2,20)", async (t) => {
  if (skipIfAbsent(t)) return;
  const ref = runReference();
  const loader = openWeightLoader(SPOT_DIR);
  // A failure in one layer must not hide the later layers: collect
  // and assert at the end.
  const attnFailures: string[] = [];
  try {
    for (const L of [0, 1, 2, 20] as const) {
      const attn = await loadAttnWeights(loader, L);
      const rows = L === 20 ? 20 : S;
      const normed = refF32(L === 20 ? ref.layer20_attn_in_normed : ref[`layer${L}`].attn_in_normed);
      const attnOutRef = refF32(L === 20 ? ref.layer20_attn_out : ref[`layer${L}`].attn_out);
      const topkRef: number[][] | null = L === 2 ? ref.layer2.index_topk[0] : L === 20 ? ref.layer20_index_topk[0] : null;
      const offset = L === 2 ? S : 20;
      const state: Csa2State = newCsa2State(REAL_CFG);
      const counters = newPhaseCounters();
      let worst = { max: 0, mean: 0 };
      for (let r = 0; r < rows; r++) {
        let lat: Float32Array | null = null;
        if (r === 0 && L === 2) lat = refF32(ref.layer2.compress_latents);
        if (r === 0 && L === 20) lat = refF32(ref.layer20_compress_latents);
        const out = csa2AttentionRowForward(rowOf(normed, 5120, r), L, r, attn, state, REAL_CFG, lat, counters);
        const s = diffStats(out.out, rowOf(attnOutRef, 5120, r));
        if (s.max > worst.max) worst = s;
        if (topkRef !== null) {
          const refSel = (topkRef[r] as number[]).filter((v) => v >= 0).map((v) => v - offset).sort((a, b) => a - b);
          const engSel = [...out.selectedGroups].sort((a, b) => a - b);
          console.log(`[spotcheck] L${L} row ${r}: engine selected ${JSON.stringify(engSel)} vs ref ${JSON.stringify(refSel)} (max diff ${s.max.toExponential(3)})`);
        }
      }
      report(`L${L} attention rows (${rows} rows)`, worst, TOL_BF16);
      if (worst.max > TOL_BF16) {
        attnFailures.push(`L${L} attention rows: worst max ${worst.max} exceeds ${TOL_BF16}`);
      }
    }
    assert.deepEqual(attnFailures, [], `attention failures: ${attnFailures.join("; ")}`);
  } finally {
    loader.close();
  }
});

test("Engram forward on real rows (layer 1)", async (t) => {
  if (skipIfAbsent(t)) return;
  const ref = runReference();
  const loader = openWeightLoader(SPOT_DIR);
  try {
    const { table, idToPos } = await loadEngramTable(loader);
    const engramW = await loadEngramWeights(loader, 1);
    const layer1 = ref.layer1;
    const streamIn = refF32(layer1.stream_in);
    const engramOutRef = refF32(layer1.engram_out);
    for (let r = 0; r < S; r++) {
      // Reference hash ids for layer 1 (layout index 0), remapped to
      // positions in the 168-row fetched table.
      const ids = Int32Array.from(
        (REF_HASH_IDS.hash_ids[r][0] as number[]).map((id) => {
          const pos = idToPos.get(id);
          assert.ok(pos !== undefined, `hash id ${id} not in the fetched table`);
          return pos as number;
        }),
      );
      const out = engramForward(rowOf(streamIn, 4 * 5120, r), ids, table, engramW, REAL_CFG);
      checkClose(`L1 engram row ${r}`, out, rowOf(engramOutRef, 4 * 5120, r), TOL_BF16);
    }
  } finally {
    loader.close();
  }
});

test("lm_head logit rows (7x7 sub-matrix)", async (t) => {
  if (skipIfAbsent(t)) return;
  const ref = runReference();
  const loader = openWeightLoader(SPOT_DIR);
  try {
    const lmRows = await loader.loadTensor("lm_head.weight"); // [7,5120], prompt order
    const hn = refF32(ref.lm_normed_h);
    const logitsRef = refF32(ref.lm_logits_sub); // [1,7,7]
    for (let r = 0; r < S; r++) {
      const out = matmulTransposeB(rowOf(hn, 5120, r), 1, 5120, lmRows, S, 5120);
      checkClose(`lm_head row ${r}`, out, rowOf(logitsRef, S, r), TOL_BF16);
    }
  } finally {
    loader.close();
  }
});

test("restricted chained layer-out (layers 0,1 full; layer 2 attention half)", async (t) => {
  if (skipIfAbsent(t)) return;
  const ref = runReference();
  // Chained: each stage feeds the engine's own output to the next (the
  // isolated checks above use reference inputs instead). MoE is the
  // restricted sum (shared + experts 0-2) on the engine side; the
  // reference's moe_out is the same restricted sum. pre_mix is per row:
  // the next layer's pre_mix for row r is this layer's ffn_pre for row r.
  // The reference expands the embedding to ALL hc copies
  // (h.unsqueeze(2).repeat(1,1,4,1)); copy 0 alone is not enough —
  // hcMixes and hcPost read every copy.
  let hc = new Float32Array(S * 4 * 5120);
  const embedRows = refF32(ref.embed_rows);
  for (let r = 0; r < S; r++) {
    for (let c = 0; c < 4; c++) hc.set(rowOf(embedRows, 5120, r), (r * 4 + c) * 5120);
  }
  const chainFailures: string[] = [];
  let preMixRows = new Float32Array(S * 4);
  for (let r = 0; r < S; r++) preMixRows[r * 4] = 1; // identity: copy 0 carries the stream
  for (const L of [0, 1, 2] as const) {
    const loader = openWeightLoader(SPOT_DIR);
    try {
      const w = await loadLayerWeights(loader, L, { experts: L !== 2, engram: L === 1 });
      const layerRef = ref[`layer${L}`];
      const streamOutRef = refF32(layerRef.stream_out);
      let table: Deepseek41EngramTable | null = null;
      let idToPos: Map<number, number> | null = null;
      if (L === 1) {
        const loaded = await loadEngramTable(loader);
        table = loaded.table;
        idToPos = loaded.idToPos;
      }
      const state: Csa2State = newCsa2State(REAL_CFG);
      const counters = newPhaseCounters();
      const compState = newCompressorState(2, REAL_CFG.headDim);
      // Pass 1 (attention half) on the chain's own stream.
      const normedRows = new Float32Array(S * 5120);
      const attnMixes: { pre: Float32Array; post: Float32Array; comb: Float32Array }[] = [];
      for (let r = 0; r < S; r++) {
        let rowHc = rowOf(hc, 4 * 5120, r);
        if (L === 1 && table !== null && idToPos !== null) {
          const ids = Int32Array.from(
            (REF_HASH_IDS.hash_ids[r][0] as number[]).map((id) => idToPos?.get(id) as number),
          );
          rowHc = engramForward(rowHc, ids, table, w.engram as Deepseek41EngramWeights, REAL_CFG);
          hc.set(rowHc, r * 4 * 5120);
        }
        const mixes = hcMixes(rowHc, w.hcAttnFn, w.hcAttnScale, w.hcAttnBase, REAL_CFG);
        attnMixes.push(mixes);
        const xin = hcPre(rowHc, rowOf(preMixRows, 4, r), REAL_CFG);
        normedRows.set(rmsNorm(xin, w.inputNorm, REAL_CFG.rmsNormEps), r * 5120);
      }
      let lat: Float32Array | null = null;
      if (L === 2) {
        lat = compressorForward(normedRows, S, 0, 2, w.attn.compressor as NonNullable<Deepseek41AttentionWeights["compressor"]>, compState, REAL_CFG);
      }
      const attnOutRows = new Float32Array(S * 5120);
      for (let r = 0; r < S; r++) {
        const out = csa2AttentionRowForward(rowOf(normedRows, 5120, r), L, r, w.attn, state, REAL_CFG, r === 0 ? lat : null, counters);
        attnOutRows.set(out.out, r * 5120);
      }
      const postHc = new Float32Array(S * 4 * 5120);
      for (let r = 0; r < S; r++) {
        postHc.set(
          hcPost(rowOf(attnOutRows, 5120, r), rowOf(hc, 4 * 5120, r), (attnMixes[r] as { post: Float32Array }).post, (attnMixes[r] as { comb: Float32Array }).comb, REAL_CFG),
          r * 4 * 5120,
        );
      }
      if (L === 2) {
        let worst = { max: 0, mean: 0 };
        for (let r = 0; r < S; r++) {
          const s = diffStats(rowOf(postHc, 4 * 5120, r), rowOf(streamOutRef, 4 * 5120, r));
          if (s.max > worst.max) worst = s;
        }
        report("L2 chained attention-half stream", worst, TOL_BF16);
        if (worst.max > TOL_BF16) {
          chainFailures.push(`L2 chained stream: worst max ${worst.max} exceeds ${TOL_BF16}`);
        }
        break;
      }
      // Pass 2 (FFN half): restricted MoE on the chain's own stream.
      const ffnOutHc = new Float32Array(S * 4 * 5120);
      const nextPreMixRows = new Float32Array(S * 4);
      for (let r = 0; r < S; r++) {
        const mixes = hcMixes(rowOf(postHc, 4 * 5120, r), w.hcFfnFn, w.hcFfnScale, w.hcFfnBase, REAL_CFG);
        nextPreMixRows.set(mixes.pre, r * 4);
        const ffnIn = hcPre(rowOf(postHc, 4 * 5120, r), (attnMixes[r] as { pre: Float32Array }).pre, REAL_CFG);
        const normedFfn = rmsNorm(ffnIn, w.postNorm, REAL_CFG.rmsNormEps);
        const routing = routeExperts(normedFfn, w.moe, REAL_CFG);
        const moeOut = new Float32Array(5120);
        const shared: Deepseek41ExpertWeights = { gate: w.moe.sharedGate, up: w.moe.sharedUp, down: w.moe.sharedDown };
        moeOut.set(deepseekExpertForward(normedFfn, shared, REAL_CFG.swigluLimit));
        for (let k = 0; k < routing.indices.length; k++) {
          const e = routing.indices[k] as number;
          if (e > 2) continue; // experts 3-383 not fetched: restricted sum
          const exOut = deepseekExpertForward(normedFfn, w.moe.experts[e] as Deepseek41ExpertWeights, REAL_CFG.swigluLimit);
          const wk = routing.weights[k] as number;
          for (let i = 0; i < 5120; i++) moeOut[i] = (moeOut[i] as number) + wk * (exOut[i] as number);
        }
        ffnOutHc.set(hcPost(moeOut, rowOf(postHc, 4 * 5120, r), mixes.post, mixes.comb, REAL_CFG), r * 4 * 5120);
      }
      hc = ffnOutHc;
      preMixRows = nextPreMixRows;
      let worst = { max: 0, mean: 0 };
      for (let r = 0; r < S; r++) {
        const s = diffStats(rowOf(hc, 4 * 5120, r), rowOf(streamOutRef, 4 * 5120, r));
        if (s.max > worst.max) worst = s;
      }
      report(`L${L} chained layer-out`, worst, TOL_BF16);
      if (worst.max > TOL_BF16) {
        chainFailures.push(`L${L} chained layer-out: worst max ${worst.max} exceeds ${TOL_BF16}`);
      }
    } finally {
      loader.close();
    }
  }
  assert.deepEqual(chainFailures, [], `chained layer-out failures: ${chainFailures.join("; ")}`);
});

test("coverage limits (informational)", async (t) => {
  if (skipIfAbsent(t)) return;
  const manifest = JSON.parse(readFileSync(join(SPOT_DIR, "manifest.json"), "utf8"));
  console.log(
    `[spotcheck] coverage: ${Object.keys(manifest.tensors).length} tensors, ` +
      `${manifest.total_bytes} bytes downloaded in ranges (no whole shard); ` +
      "layers 0,1,2,20 only; experts 0-2 only; no layers 3-19/21-39; " +
      "no layer-14 Engram table; no DSpark weights (none in this repo); " +
      "layer 20 on synthetic input; no perplexity/acceptance/skew.",
  );
});
