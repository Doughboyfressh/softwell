/**
 * DeepSeek-V4.1 demo-model tests — run with: node --test test/deepseek41-demo.test.ts
 *
 * Demo model loads through the repo's own loader, greedy generation is
 * deterministic across fresh model instances, DSpark-verified generation
 * produces identical tokens to plain greedy generation (S1 greedy
 * exactness), CED prefill/decode accounting asserts the encoder-only /
 * decoder-only split in demo units, and the REAL tokenizer.json
 * (models/deepseek41) round-trips a short English string.
 *
 * Requires models/deepseek41-demo/ to be built:
 *   node src/engine/deepseek41-demo.ts
 */

import * as fs from "node:fs";
import * as path from "node:path";
import { fileURLToPath } from "node:url";
import test from "node:test";
import assert from "node:assert/strict";
import { loadManifest } from "../src/model/loader.ts";
import { loadTokenizer } from "../src/model/tokenizer.ts";
import { countDemoParams, DEEPSEEK41_DEMO_CONFIG } from "../src/engine/deepseek41-demo.ts";
import { loadDeepseek41DemoModel } from "../src/engine/deepseek41-harness.ts";
import { generateWithDspark, snapshotModelState } from "../src/engine/deepseek41.ts";

const ROOT = fileURLToPath(new URL("..", import.meta.url));
const DEMO_DIR = path.join(ROOT, "models", "deepseek41-demo");
const REAL_DIR = path.join(ROOT, "models", "deepseek41");
const PROMPT = "Hello";
const MAX_TOKENS = 8;

function assertDemoBuilt(): void {
  assert.ok(
    fs.existsSync(path.join(DEMO_DIR, "model.safetensors")),
    `demo model not built: ${DEMO_DIR} — run \`node src/engine/deepseek41-demo.ts\``,
  );
}

test("demo model: file/spec param counts agree; config matches the fixed spec", () => {
  assertDemoBuilt();
  const manifest = loadManifest(DEMO_DIR, "deepseek41-demo");
  const counts = countDemoParams(DEEPSEEK41_DEMO_CONFIG);
  assert.equal(
    manifest.totalParams,
    counts.totalParams,
    `manifest ${manifest.totalParams} vs spec count ${counts.totalParams}`,
  );
  assert.equal(counts.totalParams, 3593290, "demo total params (fixed spec)");
  assert.equal(counts.prefillParamsPerToken, 628436, "prefill working set / token");
  assert.equal(counts.decodeParamsPerToken, 813956, "decode working set / token");
  const raw = JSON.parse(fs.readFileSync(path.join(DEMO_DIR, "config.json"), "utf-8")) as Record<string, unknown>;
  assert.deepEqual(raw["architectures"], ["DeepseekV41ForCausalLM"]);
  assert.equal(raw["scoring_func"], "sqrtsoftplus");
  assert.equal(raw["routed_scaling_factor"], 1.5);
  assert.equal(raw["num_hidden_layers"], 4);
  assert.equal(raw["num_nextn_predict_layers"], 1);
  assert.deepEqual(raw["compress_ratios"], [0, 2, 1, 1, 0]);
  assert.deepEqual(raw["kv_source_layer_ids"], [1]);
  assert.deepEqual(raw["index_source_layer_ids"], [1, 2]);
});

test("demo model: greedy generation is deterministic across fresh instances", async () => {
  assertDemoBuilt();
  const first = await loadDeepseek41DemoModel(DEMO_DIR);
  const ids = first.tokenizer.encode(PROMPT);
  assert.deepEqual(ids, [1021, 72, 101, 108, 108, 111], "byte-level prompt ids (BOS + 'Hello')");
  const tokensA = first.model.generate(ids, MAX_TOKENS, 1022);
  assert.equal(tokensA.length, MAX_TOKENS, "no EOS hit in 8 tokens on random weights");
  assert.ok(tokensA.every((t) => Number.isInteger(t) && t >= 0 && t < 1024), "tokens in demo vocab");
  const second = await loadDeepseek41DemoModel(DEMO_DIR);
  const tokensB = second.model.generate(second.tokenizer.encode(PROMPT), MAX_TOKENS, 1022);
  assert.deepEqual(tokensB, tokensA, "same prompt -> same tokens on a fresh instance");
  // And a fresh model object with the same weights gives the same result.
  const third = await loadDeepseek41DemoModel(DEMO_DIR);
  const tokensC = third.model.generate(ids, MAX_TOKENS, 1022);
  assert.deepEqual(tokensC, tokensA);
});

test("CED accounting: prefill touches encoder only, decode touches decoder only", async () => {
  assertDemoBuilt();
  const { model, tokenizer } = await loadDeepseek41DemoModel(DEMO_DIR);
  const ids = tokenizer.encode(PROMPT); // 6 ids (BOS + 5 bytes)
  const T = ids.length;
  model.prefill(ids);
  const acc = model.accounting();
  assert.equal(acc.prefillDecoderRows, 0, "prefill runs zero decoder rows");
  assert.equal(acc.prefillEncoderRows, 2 * T, "prefill runs 2 encoder layers x T rows");
  assert.equal(acc.decodeEncoderRows, 0, "no encoder rows before any decode step");
  // Runtime prefill total = spec total - (compressor + indexer-key
  // weights) * (T - 1): those weights are read once per chunk, not
  // once per token (see deepseek41.ts accounting notes).
  const counts = countDemoParams(DEEPSEEK41_DEMO_CONFIG);
  const compressorOnce = 64 * 256 + 64 + 64 * 256; // kvProj + kvNorm + wgate
  const indexerKeyOnce = 16 * 64 + 16; // kProj + kNorm
  const expectedPrefillTotal = counts.prefillParamsPerToken * T - (compressorOnce + indexerKeyOnce) * (T - 1);
  assert.equal(
    model.state.prefill.params,
    expectedPrefillTotal,
    `prefill params ${model.state.prefill.params} vs expected ${expectedPrefillTotal}`,
  );
  // Compressed KV built at prefill: 6 tokens at ratio 2 -> 3 groups.
  assert.equal(model.state.csa2.compressedKv.length, 3, "3 compressed groups after 6-token prefill");
  assert.equal(model.state.csa2.indexKeys.length, 3, "3 index keys");
  assert.equal(model.state.csa2.compressedKv[0]?.groupPos, 0);
  assert.equal(model.state.csa2.compressedKv[2]?.groupPos, 4);
  // Decode: decoder only, exact per-token working set.
  const before = model.state.decode.params;
  model.decodeStep(ids[ids.length - 1] as number);
  assert.equal(model.state.decode.params - before, counts.decodeParamsPerToken, "decode params/token == spec");
  assert.equal(model.accounting().decodeEncoderRows, 0, "decode runs zero encoder rows");
  assert.equal(model.accounting().decodeDecoderRows, 2, "decode runs 2 decoder layers x 1 row");
  // The 8B/16B-style split in demo units: decode touches MORE params
  // per token than prefill (decoder + lm_head vs encoder only).
  assert.ok(
    counts.decodeParamsPerToken > counts.prefillParamsPerToken,
    `decode ${counts.decodeParamsPerToken} > prefill ${counts.prefillParamsPerToken}`,
  );
});

test("CED: odd-length prefill leaves a partial compressor group buffered", async () => {
  assertDemoBuilt();
  const { model } = await loadDeepseek41DemoModel(DEMO_DIR);
  model.prefill([10, 20, 30, 40, 50]); // 5 tokens, ratio 2
  assert.equal(model.state.csa2.compressedKv.length, 2, "2 complete groups");
  const compState = model.state.csa2.compressorState.get(1);
  assert.ok(compState !== undefined, "compressor state exists for layer 1");
  assert.equal(compState.filled, 1, "1 token buffered in the partial group");
});

test("DSpark: verified generation matches plain greedy tokens exactly", async () => {
  assertDemoBuilt();
  const plain = await loadDeepseek41DemoModel(DEMO_DIR);
  const ids = plain.tokenizer.encode(PROMPT);
  const plainTokens = plain.model.generate(ids, MAX_TOKENS, 1022);
  const drafted = await loadDeepseek41DemoModel(DEMO_DIR);
  const res = generateWithDspark(drafted.model, drafted.tokenizer.encode(PROMPT), MAX_TOKENS, 1022);
  assert.deepEqual(res.tokens, plainTokens, "DSpark verification must not change greedy tokens (S1a)");
  assert.ok(res.drafted > 0, "drafts were proposed");
  console.log(`    DSpark on random weights: drafted ${res.drafted}, accepted ${res.accepted}`);
});

test("DSpark: state snapshot/restore reproduces the same continuation", async () => {
  assertDemoBuilt();
  const { model, tokenizer } = await loadDeepseek41DemoModel(DEMO_DIR);
  const ids = tokenizer.encode(PROMPT);
  model.prefill(ids);
  model.decodeStep(ids[ids.length - 1] as number);
  const snap = snapshotModelState(model.state);
  const first = model.decodeStep(7);
  const winAfterFirst = model.state.csa2.windowKv.map((rows) => rows.map((r) => r.pos));
  model.state = snapshotModelState(snap);
  const second = model.decodeStep(7);
  assert.equal(second.nextToken, first.nextToken, "restored state gives the same next token");
  assert.deepEqual(
    model.state.csa2.windowKv.map((rows) => rows.map((r) => r.pos)),
    winAfterFirst,
    "restored state rebuilds the same window KV positions",
  );
});

test("demo model: sliding window caps decoder KV at 16 entries", async () => {
  assertDemoBuilt();
  const { model, tokenizer } = await loadDeepseek41DemoModel(DEMO_DIR);
  const ids = tokenizer.encode(PROMPT);
  model.generate(ids, 24, 1022);
  for (let l = 0; l < 4; l++) {
    const rows = model.state.csa2.windowKv[l] as { pos: number }[];
    assert.ok(rows.length <= 16, `layer ${l} window KV ${rows.length} <= 16`);
  }
  // Decoder layers saw all 24 decode steps (+1 prefill-adjacent step);
  // encoder layers only saw the 6 prefill positions.
  assert.equal(model.state.csa2.windowKv[0]?.length, 6, "encoder layer 0 window holds the prefill");
  assert.equal(model.state.csa2.windowKv[2]?.length, 16, "decoder layer 2 window is capped at 16");
});

test("real tokenizer: models/deepseek41/tokenizer.json round-trips English", (t) => {
  if (!fs.existsSync(path.join(REAL_DIR, "tokenizer.json"))) {
    t.skip("DeepSeek tokenizer.json not present — skipping (10 MB tokenizer is never pushed to the repo)");
    return;
  }
  const tok = loadTokenizer(REAL_DIR);
  // The file's BPE model vocab is 128,000; the loader reports that.
  // The full id space reaches 129,279 via 1,280 added tokens
  // (config vocab_size 129,280) — asserted from the file directly.
  assert.equal(tok.vocabSize, 128000, "BPE model vocab in tokenizer.json");
  const raw = JSON.parse(fs.readFileSync(path.join(REAL_DIR, "tokenizer.json"), "utf-8")) as {
    added_tokens: { id: number }[];
  };
  const maxAdded = Math.max(...raw.added_tokens.map((t) => t.id));
  assert.equal(maxAdded, 129279, "added tokens extend the id space to 129,279");
  assert.equal(tok.bosTokenId, 0, "bos id (generation_config)");
  assert.equal(tok.eosTokenId, 1, "eos id (config + generation_config)");
  const text = "Hello world";
  const ids = tok.encode(text);
  assert.ok(ids.length > 0, "encodes to ids");
  assert.ok(ids.every((id) => Number.isInteger(id) && id >= 0 && id < 129280), "ids in config vocab");
  const back = tok.decode(ids);
  assert.equal(back, text, `round-trip: ${JSON.stringify(back)} != ${JSON.stringify(text)}`);
  const longer = "The capital of France is Paris.";
  assert.equal(tok.decode(tok.encode(longer)), longer);
});
