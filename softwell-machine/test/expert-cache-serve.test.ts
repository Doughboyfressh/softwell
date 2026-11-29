/**
 * test/expert-cache-serve.test.ts — Program C: the set-difference LRU
 * expert cache integrated into the DeepSeek SERVING fetch path.
 * Run with: node --test test/expert-cache-serve.test.ts
 *
 * What is covered here (the CED trace bench in
 * test/expert-cache.test.ts is NOT re-done — it pins the CED schedule;
 * this file pins the §7 single-stack schedule as the scheduler serves
 * it, including the DSpark verify feeds and the draft stage's own MoE):
 *
 * - Scheduler level (disk-loaded model): cache hit/miss behaviour
 *   through the serving fetch path; token identity at every capacity
 *   vs the plain stack engine; decode bytes/token falling with
 *   capacity (prefill-subtracted, same method as the bench script);
 *   per-layer capacity function (V7 water-filling); no cache when no
 *   capacity is configured.
 * - Factory level (disk-backed fake registry — readWeightTensor slices
 *   real tensor bytes out of the safetensors file, so the
 *   VramWeightLoader fetch seam is exercised for real): the capacity
 *   option flows from buildDeepseek41ServingContext into the
 *   scheduler's cache, and the served tokens match the plain engine.
 * - API level (real registry + VirtualServer + HTTP, FakeVm harness):
 *   a streaming POST /v1/completions with the cache on returns text
 *   byte-identical to the standalone stack engine, and the active
 *   scheduler's cache stats show hits — the cache is visible on the
 *   live path, not a hidden global.
 *
 * The numbers pinned here are deterministic (fixed prompt, fixed
 * token count, deterministic routing on the demo's random weights):
 * the bench script (scripts/bench-expert-cache-serve.ts) reproduced
 * them bit-identically across runs. "Hello" is 6 prompt ids; the
 * long prompt is 32.
 *
 * Requires models/deepseek41-demo/ to be built:
 *   node src/engine/deepseek41-demo.ts
 */
import * as fs from "node:fs";
import * as path from "node:path";
import { fileURLToPath } from "node:url";
import test from "node:test";
import assert from "node:assert/strict";
import type {
  ClusterSnapshot,
  CpuStats,
  CpuTask,
  CpuTaskHandler,
  CpuTaskResult,
  GenerateRequest,
  GpuStats,
  IVirtualCpu,
  IVirtualGpu,
  IVirtualRam,
  IVirtualSsd,
  KernelLaunch,
  KernelResult,
  ModelEntry,
  Scheduler,
  SsdObjectMeta,
  SsdStats,
  Tokenizer,
  VirtualGpuDevice,
  VirtualMachine,
  VirtualMachineInfo,
  VramAllocation,
  VramStats,
  WorkerDevice,
} from "../src/contracts.ts";
import { ModelRegistry } from "../src/server/registry.ts";
import { VirtualServer } from "../src/server/server.ts";
import type { VirtualServerDeps } from "../src/server/server.ts";
import {
  Deepseek41Scheduler,
  Deepseek41ServingFactory,
  buildDeepseek41ServingContext,
  expertBytesForModel,
} from "../src/server/deepseek41-serve.ts";
import type { ExpertCacheStats } from "../src/engine/expert-cache.ts";
import { Deepseek41Model } from "../src/engine/deepseek41.ts";
import { DEEPSEEK41_DEMO_CONFIG } from "../src/engine/deepseek41-demo.ts";
import { loadDeepseek41DemoModel } from "../src/engine/deepseek41-harness.ts";
import { loadTokenizer } from "../src/model/tokenizer.ts";
import { openWeightLoader } from "../src/model/loader.ts";
import {
  parseSafetensorsHeader,
  safetensorsHeaderLength,
} from "../src/model/manifest.ts";

const ROOT = fileURLToPath(new URL("..", import.meta.url));
const DEMO_DIR = path.join(ROOT, "models", "deepseek41-demo");
const DEMO_ID = "deepseek41-demo";
const EOS_ID = 1022;
const EXPERT_BYTES = 196608; // demo: one expert, float32 gate_up + down
const PROMPT = "The capital of France is Paris.";
const MAX_TOKENS = 64;

function assertDemoBuilt(): void {
  assert.ok(
    fs.existsSync(path.join(DEMO_DIR, "model.safetensors")),
    `demo model not built: ${DEMO_DIR} — run \`node src/engine/deepseek41-demo.ts\``,
  );
}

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

function sampling(maxTokens: number): GenerateRequest["sampling"] {
  return { temperature: 0, topP: 1, topK: 0, maxTokens };
}

// ---------------------------------------------------------------------------
// Scheduler level: hit/miss, token identity, byte reduction
// ---------------------------------------------------------------------------

test("scheduler with cache: token identity holds at every capacity; fetch bytes are the set difference", async () => {
  assertDemoBuilt();
  const { model: first, tokenizer } = await loadDeepseek41DemoModel(DEMO_DIR);
  const weights = first.weights;
  const promptIds = tokenizer.encode(PROMPT);
  const ref = new Deepseek41Model(DEEPSEEK41_DEMO_CONFIG, weights);
  const refTokens = ref.generateStack(promptIds, MAX_TOKENS, EOS_ID);

  for (const capacity of [0, 1, 2, 4, 8]) {
    const model = new Deepseek41Model(DEEPSEEK41_DEMO_CONFIG, weights);
    const scheduler = new Deepseek41Scheduler({
      model,
      tokenizer,
      eosTokenId: EOS_ID,
      expertCacheCapacity: capacity,
    });
    const id = scheduler.submit({
      id: `seq-${capacity}`,
      prompt: PROMPT,
      tokenIds: [...promptIds],
      sampling: sampling(MAX_TOKENS),
      role: "mixed",
    });
    const tokens = await driveToDone(scheduler, id);
    assert.deepEqual(tokens, refTokens, `C=${capacity}: cached scheduler must not change tokens`);
    const st = scheduler.expertCacheStats();
    assert.ok(st !== undefined, `C=${capacity}: stats must exist when a capacity is configured`);
    assert.equal(st.fetchBytes, st.misses * EXPERT_BYTES, `C=${capacity}: fetch bytes = misses x expert bytes`);
    assert.equal(st.hits + st.misses, st.accesses);
    if (capacity === 0) {
      assert.equal(st.hits, 0, "C=0 never hits");
      assert.equal(st.residentExperts, 0, "C=0 holds nothing");
    }
    assert.equal(expertBytesForModel(model)(0, 0), EXPERT_BYTES, "expertBytesForModel matches the demo spec");
  }
});

test("scheduler: decode bytes/token fall with capacity; full cache fetches each expert once", async () => {
  assertDemoBuilt();
  const { model: first, tokenizer } = await loadDeepseek41DemoModel(DEMO_DIR);
  const weights = first.weights;
  const promptIds = tokenizer.encode(PROMPT);

  // Decode bytes/token at a capacity: total fetch minus a prefill-only
  // run (maxTokens=0, same prompt, fresh scheduler, same capacity).
  async function decodeBytesPerToken(
    capacity: number,
  ): Promise<{ bytesPerToken: number; stats: ExpertCacheStats | undefined }> {
    const prefillModel = new Deepseek41Model(DEEPSEEK41_DEMO_CONFIG, weights);
    const prefillScheduler = new Deepseek41Scheduler({
      model: prefillModel,
      tokenizer,
      eosTokenId: EOS_ID,
      expertCacheCapacity: capacity,
    });
    const preId = prefillScheduler.submit({
      id: "prefill-only",
      prompt: PROMPT,
      tokenIds: [...promptIds],
      sampling: sampling(0),
      role: "mixed",
    });
    await driveToDone(prefillScheduler, preId);
    const prefillBytes = prefillScheduler.expertCacheStats()?.fetchBytes ?? 0;

    const model = new Deepseek41Model(DEEPSEEK41_DEMO_CONFIG, weights);
    const scheduler = new Deepseek41Scheduler({
      model,
      tokenizer,
      eosTokenId: EOS_ID,
      expertCacheCapacity: capacity,
    });
    const id = scheduler.submit({
      id: "full",
      prompt: PROMPT,
      tokenIds: [...promptIds],
      sampling: sampling(MAX_TOKENS),
      role: "mixed",
    });
    const tokens = await driveToDone(scheduler, id);
    const totalBytes = scheduler.expertCacheStats()?.fetchBytes ?? 0;
    return { bytesPerToken: (totalBytes - prefillBytes) / tokens.length, stats: scheduler.expertCacheStats() };
  }

  const perToken: number[] = [];
  for (const capacity of [0, 1, 2, 4, 8]) {
    const { bytesPerToken } = await decodeBytesPerToken(capacity);
    perToken.push(bytesPerToken);
  }
  for (let i = 1; i < perToken.length; i++) {
    assert.ok(
      (perToken[i] as number) < (perToken[i - 1] as number),
      `decode bytes/token must fall with capacity: C=${i} ${perToken[i]} !< C=${i - 1} ${perToken[i - 1]}`,
    );
  }
  // Pinned values (deterministic routing; reproduced bit-identically
  // by scripts/bench-expert-cache-serve.ts across runs):
  // C=0 decodes 1,953,792 B/token; C=8 decodes 24,576 B/token — a
  // 79.5x cut. At C=8 the only decode misses are the DSpark stage's
  // 8 experts, fetched once each across 64 tokens.
  assert.equal(perToken[0], 1953792, "C=0 decode bytes/token");
  assert.equal(perToken[4], 24576, "C=8 decode bytes/token");
  assert.ok((perToken[0] as number) / (perToken[4] as number) > 79, "full cache cuts decode fetch by >79x");

  // Full capacity: every expert fetched exactly once, no evictions —
  // the 32 backbone experts in prefill (4 layers x 8), the 8 DSpark
  // experts on the first draft, then every decode access hits.
  const { stats } = await decodeBytesPerToken(8);
  assert.ok(stats !== undefined);
  for (const layer of [0, 1, 2, 3, 4]) {
    const s = stats.perLayer.get(layer);
    assert.equal(s?.misses, 8, `layer ${layer}: every expert fetched once`);
    assert.equal(s?.evictions, 0, `layer ${layer}: no eviction at full capacity`);
  }
  assert.equal(stats.residentExperts, 40, "5 MoE layers x 8 experts resident");
});

test("scheduler: no cache configured means no stats and plain behaviour", async () => {
  assertDemoBuilt();
  const { model, tokenizer } = await loadDeepseek41DemoModel(DEMO_DIR);
  const scheduler = new Deepseek41Scheduler({ model, tokenizer, eosTokenId: EOS_ID });
  assert.equal(scheduler.expertCacheStats(), undefined, "no capacity => no cache => no stats");
  assert.equal(model.expertCache, undefined, "no cache attached to the model");
  const promptIds = tokenizer.encode(PROMPT);
  const id = scheduler.submit({
    id: "plain",
    prompt: PROMPT,
    tokenIds: [...promptIds],
    sampling: sampling(8),
    role: "mixed",
  });
  const tokens = await driveToDone(scheduler, id);
  const ref = new Deepseek41Model(DEEPSEEK41_DEMO_CONFIG, model.weights);
  assert.deepEqual(tokens, ref.generateStack(promptIds, 8, EOS_ID));
});

test("scheduler: per-layer capacity function (V7 water-filling) — draft stage uncached, backbone cached", async () => {
  assertDemoBuilt();
  const { model, tokenizer } = await loadDeepseek41DemoModel(DEMO_DIR);
  const promptIds = tokenizer.encode(PROMPT);
  const scheduler = new Deepseek41Scheduler({
    model,
    tokenizer,
    eosTokenId: EOS_ID,
    // Backbone layers hold all 8 experts; the DSpark stage (layer 4)
    // holds none, so every draft access fetches.
    expertCacheCapacity: (layerId: number) => (layerId === 4 ? 0 : 8),
  });
  const id = scheduler.submit({
    id: "waterfill",
    prompt: PROMPT,
    tokenIds: [...promptIds],
    sampling: sampling(MAX_TOKENS),
    role: "mixed",
  });
  const tokens = await driveToDone(scheduler, id);
  const ref = new Deepseek41Model(DEEPSEEK41_DEMO_CONFIG, model.weights);
  assert.deepEqual(tokens, ref.generateStack(promptIds, MAX_TOKENS, EOS_ID), "water-filling must not change tokens");
  const st = scheduler.expertCacheStats();
  assert.ok(st !== undefined);
  for (const layer of [0, 1, 2, 3]) {
    const s = st.perLayer.get(layer);
    assert.equal(s?.misses, 8, `backbone layer ${layer}: every expert fetched once`);
    assert.equal(s?.evictions, 0);
  }
  const draft = st.perLayer.get(4);
  assert.ok(draft !== undefined && draft.hits === 0, "DSpark layer at capacity 0 never hits");
  assert.ok((draft?.misses ?? 0) > 8, "DSpark layer re-fetches its experts every draft");
  assert.equal(st.residentExperts, 32, "only the backbone experts are resident");
});

// ---------------------------------------------------------------------------
// Factory level: capacity option flows through a real fetch seam
// ---------------------------------------------------------------------------

/**
 * A ModelRegistry stand-in whose readWeightTensor slices real tensor
 * bytes out of the demo's safetensors file — the VramWeightLoader
 * fetch seam (registry.readWeightTensor) is exercised for real, with
 * no FakeVm and no staged vRAM.
 */
function diskBackedRegistry(): ModelRegistry {
  const loader = openWeightLoader(DEMO_DIR, "deepseek41-demo");
  const manifest = loader.manifest;
  const file = fs.readFileSync(path.join(DEMO_DIR, "model.safetensors"));
  const headerLen = safetensorsHeaderLength(file);
  const header = parseSafetensorsHeader(file);
  const weightMap: Record<string, { vaddr: number; headerLen: number; dataOffsets: [number, number]; dtype: string; shape: number[] }> = {};
  for (const [name, meta] of Object.entries(header.tensors)) {
    weightMap[name] = {
      vaddr: 0,
      headerLen,
      dataOffsets: meta.dataOffsets,
      dtype: meta.dtype,
      shape: meta.shape,
    };
  }
  const tokenizer = loadTokenizer(DEMO_DIR);
  return {
    getManifest: () => manifest,
    getWeightMap: () => weightMap,
    getTokenizer: async () => tokenizer,
    readWeightTensor: async (_id: string, name: string): Promise<Uint8Array> => {
      const meta = header.tensors[name];
      if (meta === undefined) throw new Error(`tensor not in demo file: ${name}`);
      const [start, end] = meta.dataOffsets;
      // safetensorsHeaderLength includes the 8-byte prefix, so the
      // tensor data starts at headerLen (not 8 + headerLen).
      return new Uint8Array(file.subarray(headerLen + start, headerLen + end));
    },
  } as unknown as ModelRegistry;
}

function demoEntry(): ModelEntry {
  return {
    id: DEMO_ID,
    source: { kind: "local", dir: DEMO_DIR },
    dir: DEMO_DIR,
    status: "ready",
    vramBytes: 0,
    requestsServed: 0,
    tokensGenerated: 0,
  };
}

test("factory: expertCacheCapacity flows into the built scheduler's cache", async () => {
  assertDemoBuilt();
  const registry = diskBackedRegistry();
  const ctx = await buildDeepseek41ServingContext(demoEntry(), registry, { expertCacheCapacity: 8 });
  const scheduler = ctx.scheduler as Deepseek41Scheduler;
  assert.ok(scheduler.expertCacheStats() !== undefined, "capacity 8 => cache attached");
  const promptIds = ctx.tokenizer.encode(PROMPT);
  const id = scheduler.submit({
    id: "factory-cached",
    prompt: PROMPT,
    tokenIds: [...promptIds],
    sampling: sampling(MAX_TOKENS),
    role: "mixed",
  });
  const tokens = await driveToDone(scheduler, id);
  const ref = await loadDeepseek41DemoModel(DEMO_DIR);
  assert.deepEqual(
    tokens,
    ref.model.generateStack(ref.tokenizer.encode(PROMPT), MAX_TOKENS, EOS_ID),
    "factory-built cached scheduler matches the plain stack engine",
  );
  const st = scheduler.expertCacheStats();
  assert.ok(st !== undefined && st.hits > 0, "the served run hit the cache");
  assert.equal(st.fetchBytes, st.misses * EXPERT_BYTES);

  // Without the option there is no cache at all.
  const plainCtx = await buildDeepseek41ServingContext(demoEntry(), registry);
  assert.equal(
    (plainCtx.scheduler as Deepseek41Scheduler).expertCacheStats(),
    undefined,
    "no capacity option => no cache",
  );
});

// ---------------------------------------------------------------------------
// API level: live HTTP with the cache on (FakeVm harness)
// ---------------------------------------------------------------------------

class FakeRam implements IVirtualRam {
  private allocs = new Map<string, { vaddr: number; data: Uint8Array }>();
  private nextVaddr = 0;
  private allocCalls = 0;
  private used = 0;

  async alloc(sizeBytes: number): Promise<VramAllocation> {
    this.allocCalls += 1;
    const alloc: VramAllocation = {
      id: `alloc-${this.allocCalls}`,
      vaddr: this.nextVaddr,
      sizeBytes,
      pages: [],
      replicas: 0,
    };
    this.nextVaddr += sizeBytes;
    this.allocs.set(alloc.id, { vaddr: alloc.vaddr, data: new Uint8Array(sizeBytes) });
    this.used += sizeBytes;
    return alloc;
  }

  async free(allocId: string): Promise<void> {
    const alloc = this.allocs.get(allocId);
    if (alloc !== undefined) {
      this.used -= alloc.data.length;
      this.allocs.delete(allocId);
    }
  }

  private locate(vaddr: number, length: number): { data: Uint8Array; offset: number } {
    for (const alloc of this.allocs.values()) {
      if (vaddr >= alloc.vaddr && vaddr + length <= alloc.vaddr + alloc.data.length) {
        return { data: alloc.data, offset: vaddr - alloc.vaddr };
      }
    }
    throw new Error(`fake RAM: no allocation covers [${vaddr}, ${vaddr + length})`);
  }

  async read(vaddr: number, length: number): Promise<Uint8Array> {
    const { data, offset } = this.locate(vaddr, length);
    return data.slice(offset, offset + length);
  }

  async write(vaddr: number, data: Uint8Array): Promise<void> {
    const loc = this.locate(vaddr, data.length);
    loc.data.set(data, loc.offset);
  }

  async replicate(_allocId: string, _targetNodeId: string): Promise<void> {}

  async handleNodeLoss(_nodeId: string): Promise<{ pagesRecovered: number; pagesLost: number }> {
    return { pagesRecovered: 0, pagesLost: 0 };
  }

  stats(): VramStats {
    return { totalBytes: 4 * 1024 ** 3, usedBytes: this.used, freeBytes: 4 * 1024 ** 3 - this.used, pages: 1024, nodes: 1 };
  }
}

class FakeGpu implements IVirtualGpu {
  private streams = 0;

  listDevices(): VirtualGpuDevice[] {
    return [{ id: "vgpu-0", computeUnits: 64, memoryBytes: 1 << 30, flopsPerSec: 1e12, backedBy: "cpu" }];
  }

  createStream(): string {
    this.streams += 1;
    return `stream-${this.streams}`;
  }

  async launch(_launch: KernelLaunch): Promise<KernelResult> {
    return { streamId: "stream-1", kernelId: "k-1", device: "cpu", nodeId: "node-1", elapsedMs: 1 };
  }

  async synchronize(_streamId: string): Promise<void> {}

  async transfer(_vaddr: number, _targetNodeId: string): Promise<void> {}

  async handleNodeLoss(_nodeId: string): Promise<{ streamsReassigned: number; devicesLost: number }> {
    return { streamsReassigned: 0, devicesLost: 0 };
  }

  stats(): GpuStats {
    return { devices: [], totalFlopsPerSec: 0, kernelsCompleted: 0, kernelsFailed: 0 };
  }
}

class FakeCpu implements IVirtualCpu {
  handlers = new Map<string, CpuTaskHandler>();

  registerHandler(kind: string, handler: CpuTaskHandler): void {
    this.handlers.set(kind, handler);
  }

  async submit(task: CpuTask): Promise<CpuTaskResult> {
    const started = Date.now();
    const handler = this.handlers.get(task.kind);
    if (handler === undefined) {
      return { taskId: task.id, ok: false, error: `unknown kind ${task.kind}`, nodeId: "local", elapsedMs: 0 };
    }
    try {
      const result = await handler(task);
      return { taskId: task.id, ok: true, result, nodeId: "local", elapsedMs: Date.now() - started };
    } catch (err) {
      return {
        taskId: task.id,
        ok: false,
        error: err instanceof Error ? err.message : String(err),
        nodeId: "local",
        elapsedMs: Date.now() - started,
      };
    }
  }

  async handleNodeLoss(_nodeId: string): Promise<{ tasksRequeued: number; tasksLost: number }> {
    return { tasksRequeued: 0, tasksLost: 0 };
  }

  stats(): CpuStats {
    return { nodes: 1, totalCores: 4, queued: 0, completed: 0, failed: 0 };
  }
}

class FakeSsd implements IVirtualSsd {
  private objects = new Map<string, Uint8Array>();

  async putObject(key: string, data: Uint8Array): Promise<SsdObjectMeta> {
    this.objects.set(key, Uint8Array.from(data));
    return { key, sizeBytes: data.length, chunks: 1, replicas: 1, createdAt: Date.now() };
  }

  async getObject(key: string): Promise<Uint8Array> {
    const data = this.objects.get(key);
    if (data === undefined) throw new Error(`fake SSD: no such object ${key}`);
    return Uint8Array.from(data);
  }

  async getRange(key: string, offset: number, length: number): Promise<Uint8Array> {
    const data = await this.getObject(key);
    return data.slice(offset, offset + length);
  }

  async list(prefix?: string): Promise<SsdObjectMeta[]> {
    const out: SsdObjectMeta[] = [];
    for (const [key, data] of this.objects) {
      if (prefix === undefined || key.startsWith(prefix)) {
        out.push({ key, sizeBytes: data.length, chunks: 1, replicas: 1, createdAt: Date.now() });
      }
    }
    return out;
  }

  async deleteObject(key: string): Promise<void> {
    this.objects.delete(key);
  }

  async handleNodeLoss(_nodeId: string): Promise<{ chunksRecovered: number; chunksLost: number }> {
    return { chunksRecovered: 0, chunksLost: 0 };
  }

  stats(): SsdStats {
    let totalBytes = 0;
    for (const data of this.objects.values()) totalBytes += data.length;
    return { objects: this.objects.size, totalBytes, nodes: 1 };
  }
}

class FakeVm implements VirtualMachine {
  ram = new FakeRam();
  gpu = new FakeGpu();
  cpu = new FakeCpu();
  ssd = new FakeSsd();

  info(): VirtualMachineInfo {
    return {
      vram: this.ram.stats(),
      gpu: this.gpu.stats(),
      cpu: this.cpu.stats(),
      ssd: this.ssd.stats(),
      nodes: [{ nodeId: "node-1", device: "cpu" as WorkerDevice, state: "healthy" }],
    };
  }
}

function healthyCluster(modelId: string | null): ClusterSnapshot {
  return {
    modelId,
    plan: null,
    workers: [
      {
        workerId: "worker-1",
        host: "127.0.0.1",
        port: 9001,
        device: "cpu",
        backend: "softwell-ts",
        memoryBytes: 8 * 1024 ** 3,
        freeMemoryBytes: 6 * 1024 ** 3,
        flopsPerSec: 1e12,
        bandwidthBytesPerSec: 1e9,
        roles: ["mixed"],
        maxBatchTokens: 512,
        state: "healthy",
        registeredAt: Date.now(),
        lastHeartbeatAt: Date.now(),
        usedMemoryBytes: 0,
        activeSequences: 0,
      },
    ],
    sequences: { waiting: 0, running: 0, done: 0 },
    tokensPerSec: 0,
    avgLatencyMs: 0,
    uptimeSec: 0,
  };
}

async function makeCachedServeHarness(): Promise<{ server: VirtualServer; port: number }> {
  assertDemoBuilt();
  const vm = new FakeVm();
  const registry = new ModelRegistry({
    vm: () => vm,
    stageToVram: async (key: string) => {
      const bytes = await vm.ssd.getObject(key);
      const alloc = await vm.ram.alloc(bytes.length);
      await vm.ram.write(alloc.vaddr, bytes);
      return alloc;
    },
    readVram: (vaddr: number, length: number) => vm.ram.read(vaddr, length),
    isActive: (id: string) => server?.getActive()?.modelId === id,
    modelsDir: path.join(ROOT, "models"),
  });
  // The factory carries the cache capacity: every context it builds
  // serves through a C=8 expert cache.
  const factory = new Deepseek41ServingFactory(registry, { expertCacheCapacity: 8 });
  let server: VirtualServer | null = null;
  server = new VirtualServer({
    registry,
    factory,
    options: { port: 0, host: "127.0.0.1" },
    getCluster: () => healthyCluster(server?.getActive()?.modelId ?? null),
  } as unknown as VirtualServerDeps);
  await server.boot(vm);
  const entry = await server.loadModel(DEMO_DIR);
  assert.equal(entry.status, "ready", `registry load failed: ${entry.error ?? "unknown"}`);
  await server.activateModel(DEMO_ID);
  const port = server.getApiPort() as number;
  return { server, port };
}

test("API with cache on: streamed text matches the standalone stack engine; the live scheduler's cache hit", async (t) => {
  const { server, port } = await makeCachedServeHarness();
  t.after(() => server.close());

  const { model, tokenizer } = await loadDeepseek41DemoModel(DEMO_DIR);
  const ids = tokenizer.encode("Hello");
  const expectedTokens = model.generateStack(ids, 8, EOS_ID);
  const expectedText = expectedTokens.map((id) => tokenizer.decode([id])).join("");

  const res = await fetch(`http://127.0.0.1:${port}/v1/completions`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ model: DEMO_ID, prompt: "Hello", stream: true, temperature: 0, max_tokens: 8 }),
  });
  assert.equal(res.status, 200, `API status ${res.status}`);
  assert.match(res.headers.get("content-type") ?? "", /text\/event-stream/);
  // Read the SSE stream the way the serving test does: split on blank
  // lines, parse each data: line as JSON, collect choice.text.
  const reader = res.body?.getReader();
  assert.ok(reader !== undefined, "response has a body");
  const decoder = new TextDecoder();
  let buf = "";
  const streamedParts: string[] = [];
  let sawDone = false;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    let idx: number;
    while ((idx = buf.indexOf("\n\n")) !== -1) {
      const event = buf.slice(0, idx);
      buf = buf.slice(idx + 2);
      for (const line of event.split("\n")) {
        if (!line.startsWith("data:")) continue;
        const data = line.slice(5).trim();
        if (data === "[DONE]") {
          sawDone = true;
          continue;
        }
        const parsed = JSON.parse(data) as { choices?: { text?: string }[] };
        streamedParts.push(parsed.choices?.[0]?.text ?? "");
      }
    }
  }
  assert.ok(sawDone, "stream ends with [DONE]");
  const streamed = streamedParts.join("");
  assert.equal(streamed, expectedText, "cached API stream must equal the standalone stack engine");

  // The cache is visible on the live path: the active scheduler's
  // stats show hits, and fetch bytes are the set-difference bytes.
  const active = server.getActive();
  assert.ok(active !== null, "a model is active");
  const stats = (active.scheduler as Deepseek41Scheduler).expertCacheStats();
  assert.ok(stats !== undefined, "the live scheduler has a cache");
  assert.ok(stats.hits > 0, `the live run hit the cache (hits ${stats.hits})`);
  assert.equal(stats.fetchBytes, stats.misses * EXPERT_BYTES);

  // A second sequence on the same server reuses the warm cache: same
  // tokens (fresh state), strictly more hits, no new backbone misses.
  const before = { ...stats };
  const res2 = await fetch(`http://127.0.0.1:${port}/v1/completions`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ model: DEMO_ID, prompt: "Hello", stream: false, temperature: 0, max_tokens: 8 }),
  });
  assert.equal(res2.status, 200);
  const body2 = (await res2.json()) as { choices?: { text?: string }[] };
  assert.equal(body2.choices?.[0]?.text, expectedText, "second run, same text");
  const after = (server.getActive()?.scheduler as Deepseek41Scheduler).expertCacheStats();
  assert.ok(after !== undefined);
  assert.ok(after.hits > before.hits, `warm cache hit more on the second run (${before.hits} -> ${after.hits})`);
});
