/**
 * test/expert-cache.test.ts — run with: node --test test/expert-cache.test.ts
 *
 * Unit tests for the set-difference LRU expert cache (V4+V7,
 * src/engine/expert-cache.ts): hit/miss accounting, LRU eviction
 * order and recency refresh, per-layer independence, capacity 0 and
 * full capacity, duplicate ids in one set, fetch-byte accounting.
 *
 * Integration tests on the DeepSeek demo model (src/bench/
 * deepseek41-trace.ts): the traced mirror produces byte-identical
 * tokens and identical accounting to the plain engine; the cache
 * changes which bytes move, never the computation (token identity
 * cache-on vs cache-off at several capacities); h(C) is monotone in
 * C; at full capacity every expert is fetched exactly once.
 *
 * Also pins the scope claim: demo-100m's config has no MoE keys, so
 * the expert-cache mechanism is vacuous there (verified from the
 * config, not assumed).
 */
import * as fs from "node:fs";
import * as path from "node:path";
import { fileURLToPath } from "node:url";
import test from "node:test";
import assert from "node:assert/strict";
import { Deepseek41Model } from "../src/engine/deepseek41.ts";
import { DEEPSEEK41_DEMO_CONFIG, countDemoParams } from "../src/engine/deepseek41-demo.ts";
import { loadDeepseek41DemoModel } from "../src/engine/deepseek41-harness.ts";
import { ExpertCache } from "../src/engine/expert-cache.ts";
import {
  demoExpertBytes,
  generateTraced,
} from "../src/bench/deepseek41-trace.ts";

const ROOT = fileURLToPath(new URL("..", import.meta.url));
const DEMO_DIR = path.join(ROOT, "models", "deepseek41-demo");
const DEMO100M_CONFIG = path.join(ROOT, "demo", "models", "demo-100m", "config.json");

const EXPERT_BYTES = 196608; // demo: one expert, float32 gate_up + down

function cache(capacity: number): ExpertCache {
  return new ExpertCache({ capacityPerLayer: capacity, expertBytes: () => EXPERT_BYTES });
}

test("ExpertCache: capacity 0 fetches every time and holds nothing", () => {
  const c = cache(0);
  const a = c.accessMany(0, [1, 2], (e) => e * 10);
  assert.deepEqual(a.hits, []);
  assert.deepEqual(a.misses, [1, 2]);
  assert.deepEqual(a.values, [10, 20]);
  assert.deepEqual(c.resident(0), []);
  const b = c.accessMany(0, [1, 2], (e) => e * 10);
  assert.deepEqual(b.hits, []);
  assert.equal(c.stats().fetchBytes, 4 * EXPERT_BYTES);
  assert.equal(c.stats().evictions, 0);
});

test("ExpertCache: hit/miss accounting and set-difference fetch bytes", () => {
  const c = cache(4);
  const first = c.accessMany(0, [1, 2], (e) => `e${e}`);
  assert.deepEqual(first.hits, []);
  assert.deepEqual(first.misses, [1, 2]);
  const second = c.accessMany(0, [2, 3], (e) => `e${e}`);
  // S_t = {2,3}, R = {1,2}: hit {2}, fetch {3} — the set difference.
  assert.deepEqual(second.hits, [2]);
  assert.deepEqual(second.misses, [3]);
  assert.deepEqual(second.values, ["e2", "e3"]);
  const st = c.stats();
  assert.equal(st.hits, 1);
  assert.equal(st.misses, 3);
  assert.equal(st.fetchBytes, 3 * EXPERT_BYTES);
  assert.equal(st.residentExperts, 3);
  assert.equal(st.residentBytes, 3 * EXPERT_BYTES);
});

test("ExpertCache: LRU eviction order, recency refresh, duplicate ids", () => {
  const c = cache(2);
  c.accessMany(0, [0], (e) => e);
  c.accessMany(0, [1], (e) => e);
  assert.deepEqual(c.resident(0), [0, 1]); // LRU order, oldest first
  c.accessMany(0, [0], (e) => e); // hit refreshes recency
  assert.deepEqual(c.resident(0), [1, 0]);
  const r = c.accessMany(0, [2], (e) => e); // miss evicts LRU (1), not 0
  assert.deepEqual(r.misses, [2]);
  assert.deepEqual(c.resident(0), [0, 2]);
  assert.equal(c.stats().evictions, 1);
  // Duplicate ids in one set are served once, counted once.
  const dup = c.accessMany(0, [0, 0, 2], (e) => e);
  assert.deepEqual(dup.hits, [0, 2]);
  assert.deepEqual(dup.misses, []);
  assert.deepEqual(dup.values, [0, 0, 2]);
  assert.equal(c.stats().accesses, 6); // 1+1+1+1+2 unique in the dup set
});

test("ExpertCache: layers are independent; per-layer capacity function (V7 water-filling)", () => {
  const c = new ExpertCache({
    capacityPerLayer: (layerId) => (layerId === 0 ? 1 : 3),
    expertBytes: () => EXPERT_BYTES,
  });
  c.accessMany(0, [0, 1], (e) => e); // layer 0 keeps only the newest
  assert.deepEqual(c.resident(0), [1]);
  c.accessMany(1, [0, 1, 2], (e) => e);
  assert.deepEqual(c.resident(1), [0, 1, 2]);
  assert.equal(c.stats().evictions, 1);
  assert.equal(c.stats().perLayer.get(0)?.misses, 2);
  assert.equal(c.stats().perLayer.get(1)?.misses, 3);
  assert.equal(c.isResident(0, 0), false);
  assert.equal(c.isResident(1, 0), true);
});

test("ExpertCache: invalid capacities and byte sizes throw", () => {
  assert.throws(() => new ExpertCache({ capacityPerLayer: -1, expertBytes: () => 1 }), /non-negative integer/);
  assert.throws(
    () => new ExpertCache({ capacityPerLayer: () => 1.5, expertBytes: () => 1 }).capacityFor(0),
    /non-negative integer/,
  );
  const c = cache(1);
  assert.doesNotThrow(() => c.accessMany(0, [0], (e) => e), "valid bytes must not throw");
  const bad = new ExpertCache({ capacityPerLayer: 1, expertBytes: () => -5 });
  assert.throws(() => bad.accessMany(0, [0], (e) => e), /non-negative integer/);
});

test("demo-100m is dense: no MoE keys in its config, so the expert cache is vacuous there", () => {
  const raw = JSON.parse(fs.readFileSync(DEMO100M_CONFIG, "utf-8")) as Record<string, unknown>;
  assert.deepEqual(raw["architectures"], ["LlamaForCausalLM"]);
  assert.equal(raw["n_routed_experts"], undefined);
  assert.equal(raw["num_experts_per_tok"], undefined);
  assert.equal(raw["moe_intermediate_size"], undefined);
  assert.equal(raw["num_hidden_layers"], 12);
});

// --- Integration: traced mirror + cache on the demo model ---

const PROMPT = "Hello";
const MAX_TOKENS = 8;

test("traced generate matches the plain engine: tokens byte-identical, accounting identical", async () => {
  const { model, tokenizer } = await loadDeepseek41DemoModel(DEMO_DIR);
  const promptIds = tokenizer.encode(PROMPT);
  const plain = new Deepseek41Model(DEEPSEEK41_DEMO_CONFIG, model.weights);
  const plainTokens = plain.generate(promptIds, MAX_TOKENS, 1022);
  const plainAcc = plain.accounting();

  const traced = new Deepseek41Model(DEEPSEEK41_DEMO_CONFIG, model.weights);
  const res = generateTraced(traced, promptIds, MAX_TOKENS, 1022, {});
  assert.deepEqual(res.tokens, plainTokens, "traced mirror must not change tokens");
  const acc = traced.accounting();
  assert.equal(acc.prefillParamsPerToken, plainAcc.prefillParamsPerToken);
  assert.equal(acc.decodeParamsPerToken, plainAcc.decodeParamsPerToken);
  assert.equal(acc.decodeParamsPerToken, 813956, "decode working set / token (fixed spec)");
  // Prefill accounting differs from the spec count by exactly the
  // once-per-prefill weights (compressor + indexer-key, 33,872
  // params), amortised over the prompt length: the spec charges them
  // per token, the engine charges them once per prefill.
  const spec = countDemoParams(DEEPSEEK41_DEMO_CONFIG).prefillParamsPerToken;
  const oncePerPrefill = 33872;
  const expected = spec - oncePerPrefill + oncePerPrefill / promptIds.length;
  assert.ok(
    Math.abs(acc.prefillParamsPerToken - expected) < 1,
    `prefill ${acc.prefillParamsPerToken} vs amortised spec ${expected}`,
  );
  assert.equal(demoExpertBytes(model.weights), EXPERT_BYTES);
});

test("cache on vs off: token identity holds at every capacity; fetch bytes are the set difference", async () => {
  const { model, tokenizer } = await loadDeepseek41DemoModel(DEMO_DIR);
  const promptIds = tokenizer.encode(PROMPT);
  const baseline = new Deepseek41Model(DEEPSEEK41_DEMO_CONFIG, model.weights);
  const baselineTokens = baseline.generate(promptIds, MAX_TOKENS, 1022);

  for (const capacity of [0, 1, 2, 8]) {
    const c = cache(capacity);
    const m = new Deepseek41Model(DEEPSEEK41_DEMO_CONFIG, model.weights);
    const res = generateTraced(m, promptIds, MAX_TOKENS, 1022, { cache: c });
    assert.deepEqual(res.tokens, baselineTokens, `C=${capacity}: cache must not change tokens`);
    const st = c.stats();
    assert.equal(st.fetchBytes, st.misses * EXPERT_BYTES, "fetch bytes = misses × expert bytes");
    assert.equal(st.hits + st.misses, st.accesses);
    if (capacity === 0) assert.equal(st.hits, 0);
  }
});

test("h(C) is monotone in C and full capacity fetches each expert once", async () => {
  const { model, tokenizer } = await loadDeepseek41DemoModel(DEMO_DIR);
  const promptIds = tokenizer.encode("The capital of France is Paris.");
  const h: number[] = [];
  for (const capacity of [0, 1, 2, 4, 8]) {
    const c = cache(capacity);
    const m = new Deepseek41Model(DEEPSEEK41_DEMO_CONFIG, model.weights);
    generateTraced(m, promptIds, 64, 1022, { cache: c });
    const st = c.stats();
    // Decode layers only (2, 3): prefill warms encoder layers 0, 1.
    let hits = 0;
    let acc = 0;
    for (const layer of [2, 3]) {
      const s = st.perLayer.get(layer);
      if (s !== undefined) {
        hits += s.hits;
        acc += s.accesses;
      }
    }
    h.push(acc > 0 ? hits / acc : Number.NaN);
  }
  for (let i = 1; i < h.length; i++) {
    assert.ok(
      (h[i] as number) >= (h[i - 1] as number),
      `h(C) monotone: h[${i}]=${h[i]} < h[${i - 1}]=${h[i - 1]}`,
    );
  }
  assert.equal(h[0], 0, "C=0 never hits");
  assert.ok((h[4] as number) > 0.9, `C=8 (full) should hit almost always, got h=${h[4]}`);
  // Full capacity: each decoder-layer expert fetched exactly once
  // (8 experts × 2 layers), then every decode access hits.
  const full = cache(8);
  const m = new Deepseek41Model(DEEPSEEK41_DEMO_CONFIG, model.weights);
  generateTraced(m, promptIds, 64, 1022, { cache: full });
  for (const layer of [2, 3]) {
    const s = full.stats().perLayer.get(layer);
    assert.equal(s?.misses, 8, `layer ${layer}: every expert fetched once`);
    assert.equal(s?.evictions, 0, `layer ${layer}: no eviction at full capacity`);
  }
});
