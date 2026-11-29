/**
 * DeepSeek-V4.1 serving tests — run with: node --test test/deepseek41-serve.test.ts
 *
 * The §7 single-stack schedule (prefillStack / decodeStepStack: all
 * backbone layers every token, incremental compression in decode,
 * DSpark stage drafting) served through the OpenAI-compatible API:
 *
 * - the stack schedule's structure + exact accounting (all 4 layers in
 *   prefill AND decode; compressed KV grows across decode steps);
 * - DSpark-verified stack tokens are byte-identical to plain stack
 *   greedy tokens (S1a), while CED tokens differ (different schedule —
 *   expected, see deepseek41.ts §0.6(c));
 * - the demo model loads through the real ModelRegistry and activates
 *   through the VirtualServer with the DeepSeek factory (manifest +
 *   tokenizer from the staged copies, weights from staged vRAM — the
 *   factory never reads the model directory);
 * - a streaming POST /v1/completions returns 8 tokens whose texts are
 *   byte-identical to the same prompt run through the standalone stack
 *   engine, with measured TTFT / tok/s logged (never asserted — the
 *   host is shared and slow);
 * - the scheduler runs sequences serially (one batch-1 engine state)
 *   and cancel works.
 *
 * The VM here is a small in-process fake with REAL byte storage (vRAM
 * allocations hold bytes, vSSD stores objects), so the registry's
 * vSSD -> vRAM staging and the factory's VramWeightLoader move real
 * weight bytes. The factory's stageToVram stub copies the staged vSSD
 * object into fake vRAM — the same shape as the hypervisor's
 * stageToVram, minus donors.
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
  GeneratedToken,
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
  SequenceState,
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
} from "../src/server/deepseek41-serve.ts";
import { Deepseek41Model } from "../src/engine/deepseek41.ts";
import { countDemoParams, DEEPSEEK41_DEMO_CONFIG } from "../src/engine/deepseek41-demo.ts";
import { loadDeepseek41DemoModel } from "../src/engine/deepseek41-harness.ts";

const ROOT = fileURLToPath(new URL("..", import.meta.url));
const DEMO_DIR = path.join(ROOT, "models", "deepseek41-demo");
const DEMO_ID = "deepseek41-demo";
const PROMPT = "Hello";
const MAX_TOKENS = 8;
const EOS_ID = 1022;

function assertDemoBuilt(): void {
  assert.ok(
    fs.existsSync(path.join(DEMO_DIR, "model.safetensors")),
    `demo model not built: ${DEMO_DIR} — run \`node src/engine/deepseek41-demo.ts\``,
  );
}

// ---------------------------------------------------------------------------
// Fake VM with real byte storage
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

// ---------------------------------------------------------------------------
// Server harness: real registry + DeepSeek factory + VirtualServer
// ---------------------------------------------------------------------------

interface ServeHarness {
  vm: FakeVm;
  registry: ModelRegistry;
  server: VirtualServer;
  port: number;
}

async function makeServeHarness(): Promise<ServeHarness> {
  assertDemoBuilt();
  const vm = new FakeVm();
  // stageToVram: copy the staged vSSD object into fake vRAM — the
  // hypervisor's shape, minus donors.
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
  const factory = new Deepseek41ServingFactory(registry);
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
  return { vm, registry, server, port };
}

/** Drive a scheduler until a sequence finishes; returns its token ids. */
async function driveToDone(scheduler: Scheduler, seqId: string): Promise<number[]> {
  const ids: number[] = [];
  for (let i = 0; i < 1000; i++) {
    const seq = scheduler.getSequence(seqId);
    if (seq === undefined) break;
    if (seq.status === "done") break;
    if (seq.status === "error") throw new Error(`sequence errored: ${seq.error ?? "unknown"}`);
    const tokens = await scheduler.step();
    for (const t of tokens) {
      if (t.seqId === seqId) ids.push(t.tokenId);
    }
  }
  return ids;
}

function sampling(maxTokens: number, temperature = 0): GenerateRequest["sampling"] {
  return { temperature, topP: 1, topK: 0, maxTokens };
}

// ---------------------------------------------------------------------------
// Stack schedule: structure + exact accounting
// ---------------------------------------------------------------------------

test("stack schedule: prefill and decode run all backbone layers; compressed KV grows in decode", async () => {
  assertDemoBuilt();
  const counts = countDemoParams(DEEPSEEK41_DEMO_CONFIG);
  const { model, tokenizer } = await loadDeepseek41DemoModel(DEMO_DIR);
  const ids = tokenizer.encode(PROMPT); // 6 ids (BOS + 5 bytes)
  const T = ids.length;

  model.prefillStack(ids);
  const acc = model.accounting();
  // All 4 backbone layers ran at prefill (2 "encoder" + 2 "decoder" by
  // container — the split is a weight-container label, not a schedule;
  // the schedule ran every layer).
  assert.equal(acc.prefillBackboneRows, 4 * T, "prefill runs 4 layers x T rows");
  assert.equal(acc.prefillEncoderRows, 2 * T);
  assert.equal(acc.prefillDecoderRows, 2 * T);
  // Compressed KV built at prefill: 6 tokens at ratio 2 -> 3 groups
  // (layer 1 is the only kv_source in this demo config).
  assert.equal(model.state.csa2.compressedKv.length, 3, "3 compressed groups after 6-token prefill");
  assert.equal(model.state.csa2.indexKeys.length, 3, "3 index keys");
  assert.equal(model.state.csa2.compressedKv[0]?.groupPos, 0);
  assert.equal(model.state.csa2.compressedKv[2]?.groupPos, 4);
  // Every layer's window holds the whole prompt (not just the encoder
  // layers, as in the CED schedule).
  for (let l = 0; l < 4; l++) {
    assert.equal(model.state.csa2.windowKv[l]?.length, T, `layer ${l} window holds the prefill`);
  }
  // Prefill accounting: spec per-token figure counts the compressor
  // per token, but the runtime reads it once per prefill; the index
  // keys are read once per chunk (one batched projection), not once
  // per group. Same convention as the CED prefill test.
  const keyOnce = counts.stackLayers.reduce((a, l) => a + l.keyPerGroup, 0);
  const expectedPrefillTotal =
    counts.stackPrefillPerToken * T - (T - 1) * counts.stackPrefillOnce + keyOnce;
  assert.equal(
    model.state.prefill.params,
    expectedPrefillTotal,
    `prefill params ${model.state.prefill.params} vs expected ${expectedPrefillTotal}`,
  );

  // Decode: all 4 layers per step, and the compressed KV GROWS —
  // decode tokens are compressed incrementally (the CED decode never
  // compresses; its compressed KV freezes at prefill).
  const before = model.state.decode.params;
  const steps = 8;
  for (let i = 0; i < steps; i++) model.decodeStepStack(ids[ids.length - 1] as number);
  assert.equal(model.accounting().decodeBackboneRows, 4 * steps, "decode runs 4 layers x steps rows");
  assert.equal(
    model.state.csa2.compressedKv.length,
    3 + 4,
    "4 more compressed groups after 8 decode steps (positions 7, 9, 11, 13 complete ratio-2 groups)",
  );
  assert.equal(model.state.csa2.indexKeys.length, 7, "index keys grow with the groups");
  // Decode accounting: base per token + one key charge per completed
  // group (layer 1, ratio 2: odd positions complete a group).
  let completions = 0;
  for (let p = T; p < T + steps; p++) if ((p + 1) % 2 === 0) completions++;
  const expectedDecodeTotal =
    steps * counts.stackDecodePerTokenBase + completions * counts.stackLayers[1]?.keyPerGroup;
  assert.equal(
    model.state.decode.params - before,
    expectedDecodeTotal,
    `decode params ${model.state.decode.params - before} vs expected ${expectedDecodeTotal}`,
  );
});

test("stack DSpark: verified generation matches plain stack greedy exactly", async () => {
  assertDemoBuilt();
  const plain = await loadDeepseek41DemoModel(DEMO_DIR);
  const ids = plain.tokenizer.encode(PROMPT);
  const plainTokens = plain.model.generateStack(ids, MAX_TOKENS, EOS_ID);
  assert.equal(plainTokens.length, MAX_TOKENS, "no EOS hit in 8 tokens on random weights");
  const drafted = await loadDeepseek41DemoModel(DEMO_DIR);
  const res = drafted.model.generateStackWithDspark(drafted.tokenizer.encode(PROMPT), MAX_TOKENS, EOS_ID);
  assert.deepEqual(res.tokens, plainTokens, "DSpark verification must not change greedy tokens (S1a)");
  assert.ok(res.drafted > 0, "drafts were proposed");
  console.log(`    stack DSpark on random weights: drafted ${res.drafted}, accepted ${res.accepted}`);
});

test("stack vs CED: the two schedules produce different tokens (expected, not a bug)", async () => {
  assertDemoBuilt();
  const a = await loadDeepseek41DemoModel(DEMO_DIR);
  const ids = a.tokenizer.encode(PROMPT);
  const stackTokens = a.model.generateStack(ids, MAX_TOKENS, EOS_ID);
  const b = await loadDeepseek41DemoModel(DEMO_DIR);
  const cedTokens = b.model.generate(b.tokenizer.encode(PROMPT), MAX_TOKENS, EOS_ID);
  assert.notDeepEqual(stackTokens, cedTokens, "schedules differ, so tokens differ (deepseek41.ts §0.6(c))");
});

// ---------------------------------------------------------------------------
// Registry + activation through the VirtualServer
// ---------------------------------------------------------------------------

test("registry + activation: deepseek41-demo loads and activates through the server", async (t) => {
  const { server, registry, port } = await makeServeHarness();
  t.after(() => server.close());

  const entry = registry.get(DEMO_ID);
  assert.ok(entry !== undefined, "registry knows the model");
  assert.equal(entry.status, "ready");
  assert.ok(entry.params === 3593290, `params ${entry.params} (fixed demo spec)`);
  assert.ok(registry.getManifest(DEMO_ID) !== undefined, "staged manifest present");
  assert.ok(registry.getWeightMap(DEMO_ID) !== undefined, "staged weight map present");

  // The staged tokenizer (vSSD copy) encodes identically to the disk one.
  const staged = await registry.getTokenizer(DEMO_ID);
  assert.deepEqual(staged.encode(PROMPT), [1021, 72, 101, 108, 108, 111], "staged tokenizer prompt ids");

  const statusRes = await fetch(`http://127.0.0.1:${port}/v1/server/status`);
  assert.equal(statusRes.status, 200);
  const statusBody = (await statusRes.json()) as { activeModelId: string | null; state: string };
  assert.equal(statusBody.activeModelId, DEMO_ID);
  assert.equal(statusBody.state, "ready");

  const modelsRes = await fetch(`http://127.0.0.1:${port}/v1/models`);
  assert.equal(modelsRes.status, 200);
  const modelsBody = (await modelsRes.json()) as { data: { id: string }[] };
  assert.ok(modelsBody.data.some((m) => m.id === DEMO_ID), "deepseek41-demo listed");

  const healthRes = await fetch(`http://127.0.0.1:${port}/healthz`);
  assert.equal(healthRes.status, 200);
  const healthBody = (await healthRes.json()) as { status: string };
  assert.equal(healthBody.status, "ok", "healthy worker + active model => ok");
});

test("factory refuses a non-DeepSeek model", async () => {
  const manifest = {
    format: "safetensors",
    modelId: "demo-100m",
    config: {
      architectures: ["LlamaForCausalLM"],
      vocabSize: 32000,
      hiddenSize: 512,
      intermediateSize: 1024,
      numHiddenLayers: 12,
      numAttentionHeads: 8,
      numKeyValueHeads: 8,
      headDim: 64,
      maxPositionEmbeddings: 1024,
      rmsNormEps: 1e-5,
      ropeTheta: 10000,
      tieWordEmbeddings: false,
      bosTokenId: 1,
      eosTokenId: 2,
      padTokenId: 0,
    },
    metadata: {},
    tensors: {},
    files: [],
    totalBytes: 0,
    totalParams: 0,
  };
  const fakeRegistry = {
    getManifest: () => manifest,
    getWeightMap: () => ({}),
    getTokenizer: async () => {
      throw new Error("must not be called");
    },
    readWeightTensor: async () => {
      throw new Error("must not be called");
    },
  };
  const entry: ModelEntry = {
    id: "demo-100m",
    source: { kind: "local", dir: "/models/demo-100m" },
    dir: "/models/demo-100m",
    status: "ready",
    vramBytes: 0,
    requestsServed: 0,
    tokensGenerated: 0,
  };
  await assert.rejects(
    () => buildDeepseek41ServingContext(entry, fakeRegistry as unknown as ModelRegistry),
    /not a DeepSeek-V4.1 model/,
  );
});

// ---------------------------------------------------------------------------
// API: streaming generation + token identity vs the standalone engine
// ---------------------------------------------------------------------------

test("API streaming: 8 tokens on 'Hello', texts byte-identical to the standalone stack engine", async (t) => {
  const { server, port } = await makeServeHarness();
  t.after(() => server.close());

  // Standalone reference: same prompt through the stack engine.
  const { model, tokenizer } = await loadDeepseek41DemoModel(DEMO_DIR);
  const ids = tokenizer.encode(PROMPT);
  const expectedTokens = model.generateStack(ids, MAX_TOKENS, EOS_ID);
  // The API streams one token's text per chunk; the byte-level
  // tokenizer decodes per token (ids >= 256 are skipped, partial UTF-8
  // bytes become replacement chars), so the streamed text is the
  // per-token decodes concatenated — compare exactly that.
  const expectedText = expectedTokens.map((id) => tokenizer.decode([id])).join("");

  const started = performance.now();
  const res = await fetch(`http://127.0.0.1:${port}/v1/completions`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({
      model: DEMO_ID,
      prompt: PROMPT,
      stream: true,
      temperature: 0,
      max_tokens: MAX_TOKENS,
    }),
  });
  assert.equal(res.status, 200, `API status ${res.status}`);
  assert.match(res.headers.get("content-type") ?? "", /text\/event-stream/);

  // Read the SSE stream, tracking time-to-first-token.
  const reader = res.body?.getReader();
  assert.ok(reader !== undefined, "response has a body");
  const decoder = new TextDecoder();
  let buf = "";
  let firstTokenAt: number | null = null;
  const chunks: { text: string; finishReason: string | null }[] = [];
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
        const parsed = JSON.parse(data) as {
          choices?: { text?: string; delta?: { text?: string }; finish_reason?: string | null }[];
        };
        const choice = parsed.choices?.[0];
        if (choice === undefined) continue;
        if (firstTokenAt === null) firstTokenAt = performance.now();
        chunks.push({
          text: choice.text ?? choice.delta?.text ?? "",
          finishReason: choice.finish_reason ?? null,
        });
      }
    }
  }
  const ended = performance.now();
  assert.ok(sawDone, "stream ends with [DONE]");
  // One chunk per generated token, then exactly one finish chunk.
  assert.equal(chunks.length, MAX_TOKENS + 1, `expected ${MAX_TOKENS} token chunks + 1 finish chunk`);
  const tokenChunks = chunks.slice(0, -1);
  const finishChunk = chunks[chunks.length - 1] as { text: string; finishReason: string | null };
  const streamedText = tokenChunks.map((c) => c.text).join("");
  assert.equal(streamedText, expectedText, "streamed text must equal the standalone stack engine's per-token decodes");
  assert.equal(finishChunk.finishReason, "length", "8 tokens, no EOS => finish_reason length");

  // Measured (logged, never asserted — the host is shared and slow).
  const ttftMs = firstTokenAt === null ? -1 : firstTokenAt - started;
  const totalSec = (ended - started) / 1000;
  console.log(
    `    API stream: 8 tokens, TTFT ${ttftMs.toFixed(0)} ms, ` +
      `${(MAX_TOKENS / totalSec).toFixed(2)} tok/s over ${totalSec.toFixed(2)} s (load: this host only, no other agents noted)`,
  );

  // Non-streaming returns the same text.
  const res2 = await fetch(`http://127.0.0.1:${port}/v1/completions`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ model: DEMO_ID, prompt: PROMPT, stream: false, temperature: 0, max_tokens: MAX_TOKENS }),
  });
  assert.equal(res2.status, 200);
  const body2 = (await res2.json()) as {
    choices?: { text?: string; finish_reason?: string | null }[];
    usage?: { prompt_tokens?: number; completion_tokens?: number };
  };
  assert.equal(body2.choices?.[0]?.text, expectedText, "non-streaming text matches the stream");
  assert.equal(body2.choices?.[0]?.finish_reason, "length");
  assert.equal(body2.usage?.completion_tokens, MAX_TOKENS);
  assert.equal(body2.usage?.prompt_tokens, ids.length);
});

test("API chat completions stream the same tokens", async (t) => {
  const { server, port } = await makeServeHarness();
  t.after(() => server.close());

  const { model, tokenizer } = await loadDeepseek41DemoModel(DEMO_DIR);
  // The chat endpoint formats messages as "role: content" lines, so
  // the standalone reference runs on that exact prompt string.
  const chatPrompt = "user: Hello";
  const expectedTokens = model.generateStack(tokenizer.encode(chatPrompt), MAX_TOKENS, EOS_ID);
  const expectedText = expectedTokens.map((id) => tokenizer.decode([id])).join("");

  const res = await fetch(`http://127.0.0.1:${port}/v1/chat/completions`, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({
      model: DEMO_ID,
      messages: [{ role: "user", content: PROMPT }],
      stream: true,
      temperature: 0,
      max_tokens: MAX_TOKENS,
    }),
  });
  assert.equal(res.status, 200, `API status ${res.status}`);
  const text = await res.text();
  const streamed = [...text.matchAll(/"content":\s*"((?:[^"\\]|\\.)*)"/g)]
    .map((m) => JSON.parse(`"${m[1] as string}"`) as string)
    .join("");
  assert.equal(streamed, expectedText, "chat stream text matches the standalone stack engine");
});

// ---------------------------------------------------------------------------
// Scheduler: serial execution + cancel
// ---------------------------------------------------------------------------

test("scheduler: sequences run serially (one batch-1 engine state); cancel works", async () => {
  assertDemoBuilt();
  const { model, tokenizer } = await loadDeepseek41DemoModel(DEMO_DIR);
  const scheduler = new Deepseek41Scheduler({ model, tokenizer, eosTokenId: EOS_ID });
  const mkReq = (id: string, prompt: string, maxTokens = 4): GenerateRequest => ({
    id,
    prompt,
    tokenIds: tokenizer.encode(prompt),
    sampling: sampling(maxTokens),
    role: "mixed",
  });

  const first = scheduler.submit(mkReq("seq-1", PROMPT));
  const second = scheduler.submit(mkReq("seq-2", "World"));
  assert.equal(scheduler.pendingCount(), 2);
  assert.equal(scheduler.runningCount(), 0);

  // The first step starts seq-1; seq-2 stays waiting.
  const produced = await scheduler.step();
  assert.ok(produced.length > 0, "first step yields tokens");
  assert.ok(produced.every((t) => t.seqId === first), "only seq-1 produces");
  assert.equal(scheduler.getSequence(second)?.status, "waiting", "seq-2 waits while seq-1 runs");
  assert.equal(scheduler.runningCount(), 1);
  const firstIds = produced.filter((t) => t.seqId === first).map((t) => t.tokenId);

  // Cancel the waiting sequence.
  assert.equal(scheduler.cancel(second), true);
  assert.equal(scheduler.getSequence(second)?.status, "done");
  assert.equal(scheduler.getSequence(second)?.finishReason, "cancelled");
  assert.equal(scheduler.cancel("no-such-seq"), false, "unknown id cancels nothing");

  // Drive seq-1 to completion; its tokens match a fresh standalone model.
  // (The first round's tokens were already emitted by the step() above.)
  const ids = [...firstIds, ...(await driveToDone(scheduler, first))];
  const fresh = await loadDeepseek41DemoModel(DEMO_DIR);
  const expectedFresh = fresh.model.generateStack(fresh.tokenizer.encode(PROMPT), 4, EOS_ID);
  assert.deepEqual(ids, expectedFresh, "scheduler tokens match the standalone stack engine");
  assert.equal(scheduler.getSequence(first)?.status, "done");
  assert.equal(scheduler.getSequence(first)?.finishReason, "length");
  assert.equal(scheduler.pendingCount(), 0);
  assert.equal(scheduler.runningCount(), 0);
});

test("scheduler: a second sequence starts from a fresh model state", async () => {
  assertDemoBuilt();
  const { model, tokenizer } = await loadDeepseek41DemoModel(DEMO_DIR);
  const scheduler = new Deepseek41Scheduler({ model, tokenizer, eosTokenId: EOS_ID });
  const mkReq = (id: string, prompt: string): GenerateRequest => ({
    id,
    prompt,
    tokenIds: tokenizer.encode(prompt),
    sampling: sampling(4),
    role: "mixed",
  });
  const a = scheduler.submit(mkReq("a", PROMPT));
  const idsA = await driveToDone(scheduler, a);
  const b = scheduler.submit(mkReq("b", PROMPT));
  const idsB = await driveToDone(scheduler, b);
  assert.deepEqual(idsB, idsA, "same prompt, fresh state per sequence => same tokens");
  // And both match a fresh standalone model.
  const fresh = await loadDeepseek41DemoModel(DEMO_DIR);
  assert.deepEqual(idsA, fresh.model.generateStack(fresh.tokenizer.encode(PROMPT), 4, EOS_ID));
});
