# softwell DeepSeek-V4.1: Running a 754B MoE on the Virtual Machine

**Status:** design, 2026-11-23. Theorems D1–D6 are stated and proved
to the same bar as `docs/RESEARCH.md`: proof
sketches with the actual counting, conjectures labelled as
conjectures, measured numbers kept in a separate section that is
currently empty. **Nothing in this document is measured yet** — the
small model does not exist, the spot-check has not run, and every
number below is either arithmetic from `models/deepseek41/config.json`
and `models/deepseek41/model.safetensors.index.json` (verified — see
§0) or a labelled projection.

**Scope.** The execution model for running
OBLITERATUS/DeepSeek-V4.1-Flash-1017-obliterated (the BF16
checkpoint of DeepSeek-V4.1-Flash) on softwell: the decoder-only
40-layer stack as it actually ships (D1 — including the correction
that there is no encoder/decoder split in the local files), CSA2
sparse attention as native ops (D2), Engram conditional memory as
the extreme case of fetch-only-what-you-touch (D3), single-pass
multi-hyper-connections (D4), DSpark as native speculative decoding
(D5), and placement physics for this stack (D6). The engine
workstream builds the small DeepSeek-V4.1-shaped demo model (§7) and
the real-weights spot-check (§8) from this document; the projection
methodology (§9) says exactly how full-scale tok/s is to be projected
from small-scale measurements, and what must never be quoted as
measured.

**Relation to the removed GLM-5.3 program.** The GLM-5.3 program
was cancelled on 2026-11-23 and its design doc (`docs/GLM53.md`)
removed. This document no longer cites it: the four foundations it
previously supplied — router-first execution, HF as backing store
with the fetch formula, the expert-reuse protocol, and the
placement-threshold basis — are restated in DeepSeek terms in
§0.7, and the speculative-decoding framework is cited directly
from RESEARCH.md §7.1 (S1). No GLM-5.3 number is used as a
dependency anywhere below; the one GLM-5.3 figure that appears
(repo size, §0.8) is a labelled reference value for scale only.
What is new here is everything DeepSeek-V4.1 adds or changes: no
CED split in the shipped reference (D1), the three CSA2 modes with
candidate-block pre-filtering (D2), the 196B-param Engram lookup
tables (D3), hyper-connections (D4), and the 3-stage DSpark drafter
with its Markov and confidence heads (D5).

**How to read the numbers.** Every parameter count and byte count in
§0–§6 is arithmetic from the config dims, the index file, and the
reference implementation (`models/deepseek41/reference/model.py`,
`engram.py`, `kernel.py`) — no measurement, no estimate. Where a
number depends on something not in the config (e.g. the precision
of a cached activation), it is stated parametrically and evaluated
at each candidate value. Where the brief's figures disagreed with
the files, the files win and the correction is recorded in §0.4.

**Notation.** As in RESEARCH.md: $P$ = parameter count,
$b$ = bits per parameter, $S$ = context length (tokens), $d$ = model
width, $L$ = layers, $B$ = batch size. "Bytes per token" means bytes
that must cross a memory boundary per generated token. Additionally:
$H = 5120$ (hidden size), $E = 384$ (routed experts per MoE layer),
$k = 6$ (experts per token), $L_m = 40$ (backbone layers 0–39),
$L_d = 3$ (DSpark stages 40–42). FLOPs count a multiply-add as 2
FLOPs; a matmul with $M$ weight parameters costs $2M$ FLOPs per
token at batch 1 (one multiply-add per weight). The embedding lookup
is not a matmul and costs 0 FLOPs.

---

## 0. Ground truth: the model as verified from the files

### 0.1 Sources

| Source | What was read | Status |
|---|---|---|
| `models/deepseek41/config.json` | Read in full (4,445 bytes) | Ground truth for dims |
| `models/deepseek41/model.safetensors.index.json` | Full weight map (1,008 tensors) + `metadata.total_parameters` / `total_size` | Ground truth for tensor inventory |
| `models/deepseek41/reference/model.py` | Read in full (61,669 bytes) | Ground truth for math/semantics |
| `models/deepseek41/reference/engram.py` | Read in full (8,138 bytes) | Ground truth for Engram hashing |
| `models/deepseek41/reference/kernel.py` | Read in full (23,790 bytes) | Ground truth for kernels (sparse attn, Sinkhorn, FP8/FP4 GEMM) |
| `models/deepseek41/reference/generate.py` | Read in full (8,722 bytes) | Ground truth for the generation loop |
| `models/deepseek41/generation_config.json` | Sampling defaults | Read |
| `models/deepseek41/tokenizer.json` | Present (10,071,774 bytes) | Not read in this pass |
| `docs/RESEARCH.md` §§3, 7, 10 | Theorems P1–P3, S1–S2, proof bar | Read |
| `docs/research/deepseek41-counts.md` | Full audit trail for every number below | Companion to this doc |

No shard was downloaded and no weight value was read. Every shape
below is derived from the config dims + the reference code, then
checked against the index.

### 0.2 Architecture (config.json, verified)

- **Model:** `DeepseekV41ForCausalLM`, `model_type:
  deepseek_v41_text`, `dtype: bfloat16`, `vocab_size: 129,280`,
  `tie_word_embeddings: false`, `max_position_embeddings:
  1,048,576`, `rope_theta: 10,000`, `rms_norm_eps: 1e-20`.
- **Stack:** `num_hidden_layers: 40` (layers 0–39) +
  `num_nextn_predict_layers: 3` (DSpark stages 40–42) = **43
  entries in `compress_ratios`**, 40 backbone layers with
  `layer_types` entries. Every backbone layer is MoE (there are
  no dense layers in this model).
- **MoE:** `n_routed_experts: 384`, `num_experts_per_tok: 6`,
  `moe_intermediate_size: 2304`, `n_shared_experts: 1`,
  `scoring_func: sqrtsoftplus`, `topk_method: noaux_tc`,
  `norm_topk_prob: true`, `routed_scaling_factor: 1.5`,
  `gate_temp: 1.0`, `swiglu_limit: 10.0`. Per-layer expert
  projections (shapes from the reference code): gate/up
  `[2304, 5120]`, down `[5120, 2304]`; the router is
  `[384, 5120]` with **two** FP32 biases per layer
  (`e_score_correction_bias`, `e_score_correction_bias_vl`).
- **Attention:** `num_attention_heads: 64`, `head_dim: 512`,
  `qk_rope_head_dim: 64`, `q_lora_rank: 1280`, `o_groups: 8`,
  `o_lora_rank: 1024`, `num_key_value_heads: 1`,
  `sliding_window: 128`. Per-layer projections (reference code):
  `q_a_proj [1280, 5120]`, `q_b_proj [32768, 1280]`, `wkv
  [512, 5120]`, `wo_a [8192, 4096]`, `wo_b [5120, 8192]`,
  `attn_sink [64]`.
- **CSA2:** `compress_ratios` (43 entries): 0 at layers 0, 1,
  40, 41, 42; 2 at layers 2–19; 1 at layers 20–39.
  `kv_source_layer_ids: [2, 8, 14, 20]`,
  `index_source_layer_ids: [2, 8, 14, 20, 24, 28, 32, 36]`,
  `candidate_source_layer_id: 20`, `candidate_topk_blocks:
  2048`, `candidate_block_size: 8`, `index_topk: 512`,
  `index_n_heads: 32`, `index_head_dim: 128`,
  `compress_rope_theta: 160,000` (YaRN for compressed positions;
  main RoPE `rope_theta: 10,000`). YaRN applies: the shipped
  inference config sets `original_seq_len: 65536` (`rope_factor:
  16`), so `precompute_freqs_cis` applies YaRN for compressed-KV
  positions; the obliterated repo's `config.json` carries the same
  65536 as `rope_parameters.compress.original_max_position_embeddings`.
- **Engram:** `engram_layer_ids: [1, 14]`,
  `engram_num_embeddings: [384,006,168, 384,016,682]`,
  `engram_head_dim: 256`, `engram_n_heads: 8`,
  `engram_max_ngram_size: 4`, `engram_vocab_size: 16,000,000`,
  `engram_compressed_vocab_size: 99,092`, `engram_pad_id: 2`.
- **Hyper-connections:** `hc_mult: 4`, `hc_eps: 1e-6`,
  `hc_sinkhorn_iters: 20`.
- **DSpark:** `dspark_block_size: 5`, `dspark_markov_rank: 256`,
  `dspark_n_routed_experts: 128`, `dspark_num_experts_per_tok:
  3`, `dspark_target_layer_ids: [37, 38, 39]`,
  `dspark_noise_token_id: 128,799`.
- **EP plan** (`base_model_ep_plan`): `engram_tables.*` →
  `colwise_gather_output`; `layers.*.mlp.experts` →
  `moe_tp_experts`; `experts.down_proj` / `gate_up_proj` (+
  `*_scale_inv`) → `grouped_gemm`; `layers.*.mlp.gate` →
  `ep_router`.
- **Sampling defaults** (`generation_config.json`): BOS 0, EOS 1,
  PAD 2.

### 0.3 The exact parameter count (counted, not quoted)

Counting every tensor from the config dims, with shapes derived
from the reference code and the tensor inventory counted from the
index (see `docs/research/deepseek41-counts.md` for the full audit
trail):

| Part | Parameters |
|---|---|
| `embed_tokens` + `lm_head` (untied, BF16) | 2 × 661,913,600 = 1,323,827,200 |
| Attention, 40 layers (5 projections + 2 norms + sinks) | 5,064,696,320 |
| Hyper-connections, 40 layers (2 × fn/base/scale) | 39,323,760 |
| Layer norms, 40 layers | 409,600 |
| MoE, 40 layers (router + 2 biases + shared + 384 experts) | 545,076,049,920 |
| Compressor, 4 kv-source layers | 18,352,128 |
| Indexer, 8 index-source layers | 43,516,416 |
| Engram small, layers 1, 14 (`wkv` + `q_weight` + `k_weight`) | 314,654,720 |
| Engram tables + scales | 196,613,849,600 + 6,144,182,800 = 202,758,032,400 |
| Final norm | 5,120 |
| **Total (inventory)** | **754,638,867,584 ≈ 754.64B** |

By dtype in the checkpoint (forced by the byte total below):
BF16 754,599,510,544 params; FP32 39,357,040 params (sinks,
hyper-connection `fn`/`base`/`scale`, both router biases).
Total bytes: 754,599,510,544 × 2 + 39,357,040 × 4 =
**1,509,356,449,248 bytes = 1,405.70 GiB (1,509.36 GB)** — which
reproduces the index file's `metadata.total_size` **exactly, to
the byte**. That exact match validates every shape and dtype
assumption in the count simultaneously — a single wrong shape
would break it.

Two qualifications, both recorded, neither hidden:

1. **The metadata `total_parameters` (754,638,836,864) is
   30,720 less than the inventory** — exactly both per-layer
   384-bias sets (2 × 384 × 40). The metadata omits those biases
   from its count while `total_size` includes their bytes (the
   byte match above uses the full inventory). The inventory —
   the index's own weight map of 1,008 tensors — is
   authoritative; the metadata count is short by 4×10⁻⁸ of the
   total, immaterial to every theorem below, but the discrepancy
   is real and is stated here rather than smoothed over.
2. **The byte match pins three dtypes that contradict the
   reference code's in-memory dtypes.** The compressor weights
   are BF16 in the checkpoint (the reference constructs them
   FP32 for ratio > 1 — so the reference promotes them at load);
   the Engram tables themselves are BF16 `[N, 256]` (verified
   from the checkpoint headers — the reference's in-memory
   `ParallelEngramEmbedding` assumes FP8 rows + E8M0 scales) and
   `engram weight_scale_inv` is stored at 2 bytes/param
   (BF16/FP16, not the reference's E8M0); the experts are BF16
   (not FP4 — FP4 is the reference's `expert_dtype`, applied at
   load). The checkpoint is BF16 throughout except the FP32 set
   above; FP8/FP4 are runtime precisions, not storage precisions,
   for this repo.

Per-expert size (the unit of D1/D6): one routed expert is
gate + up + down = 3 × 11,796,480 = **35,389,440 params**
(+ 1,105,920 FP4 scale params at load), **70,778,880 bytes
BF16-native (67.50 MiB)**, **70.78 MFLOP/token**.

Backbone (everything except Engram): 754,638,867,584 −
202,758,032,400 = **551,880,835,184 ≈ 551.88B** — the "552B
backbone" of the brief, verified.

### 0.4 Corrections to the brief (files win)

1. **The BF16 repo total is 1,509 GB, not ~650.9 GB.**
   The index `total_size` is 1,509,356,449,248 bytes,
   reproduced exactly from shapes and dtypes (§0.3). The
   brief's 650.9 GB figure matches neither this repo nor the
   FP8-dense + FP4-expert base checkpoint (510.3 GB, brief
   figure, not verified here) and is not reconciled — the
   index is authoritative for the checkpoint as listed.
2. **Router scoring is `sqrtsoftplus`, not sigmoid;**
   `routed_scaling_factor` is 1.5. The router computes
   scores as `sqrt(softplus(x))` in FP32 (`Gate.forward`,
   `model.py`), the bias picks experts, the weights come
   from the unbiased scores, and `norm_topk_prob` renormalises
   the top-6 weights.
3. **`num_nextn_predict_layers` is 3 (DSpark stages 40–42),
   not 1 MTP layer.** There is no single MTP layer; there
   are three DSpark stages, each a full Block (attention +
   MoE + hyper-connections) with its own 128 experts.
4. **`index_topk` is 512; `candidate_topk_blocks` (2048) is
   the CSA2 candidate-block count** (with
   `candidate_block_size` 8, i.e. 16,384 candidate positions).
   The two numbers are different quantities: 512 is how many
   compressed positions a query attends to; 2048 is how many
   8-position blocks the candidate source keeps for the
   reindex layers.
5. **The index `total_parameters` is 754,638,836,864, not
   763B** (763B includes vision + DSpark weights — see item
   7). The counted inventory is 754,638,867,584 (§0.3).
6. **There is no causal encoder-decoder split in the local
   files.** The words "encoder" and "decoder" do not appear
   in `model.py` at all. `Transformer.forward` runs all 40
   backbone layers on every token in both prefill and decode;
   no layer is skipped in either phase, and no KV is
   "projected from final encoder states" — each layer computes
   its own window KV from its own input, and the compressed KV
   is produced by the kv-source layers (D2). The 20+20 CED
   story in the brief is **not supported by the local files**;
   D1 is restated accordingly (see §2). The 8B/16B active
   figures are addressed there too.
7. **DSpark and vision weights are absent from this
   checkpoint.** The index contains zero `mtp.*`, `dspark.*`,
   or vision tensors, despite the config advertising
   `num_nextn_predict_layers: 3` and the model card's 763B
   total. 763B − 754.64B ≈ 8.36B is consistent with vision +
   DSpark weights (a reconciliation, not a verification — no
   local tensors exist to count). DSpark's δ in D5 is therefore
   computed from code + config, and its acceptance α is
   unmeasurable from this repo (§8 records the coverage limit).
8. **`compress_ratios` has 43 entries (40 backbone + 3 DSpark
   stages), not 40.** The three DSpark stages have ratio 0
   (window-only attention, asserted in `DSparkAttention`).
9. **Shard 1 is a single tensor** — `model.engram_tables.1.
   weight`, 196,611,158,016 bytes (183.11 GiB). The "spot-check
   from one shard" premise in the brief does not work as
   stated: the useful shards are 3, 5, 7, and 83, and the
   protocol in §8 is built around them plus HTTP Range
   requests (§0.5, §8).
10. **The experts are stored BF16, not FP4** (§0.3 item 2).
    The 510.3 GB base checkpoint (FP8 dense + FP4 experts) is
    a different artifact from this BF16 repo; nothing in D1–D6
    assumes FP4 storage — FP4 appears only as a load-time
    runtime precision, with its scale bytes counted wherever
    they matter.

### 0.5 What this host can and cannot hold

This host has 112 GB free disk and 7.7 GB RAM (program facts).
The full checkpoint (1,509.36 GB) can never be downloaded here.
No shard is local. Total DeepSeek-V4.1 downloads stay under
~15 GB for the whole program: **no whole shard is downloaded**
except possibly shard 5 (8.75 GiB, see §8); everything else is
fetched by HTTP Range request against shard headers, totalling
~1.2 GB of ranges in the base protocol. The two Engram tables
(shards 1–2, 183 GiB each) are never downloaded whole — the
spot-check touches a handful of rows by range (§8).

The shard layout (from the index weight map) is the reason the
protocol looks the way it does: odd shards hold one giant expert
tensor each (`gate_up_proj`, 18.12 GB; `down_proj`, 9.06 GB);
even shards hold the small tensors. Shard 3 (12.92 GiB) is
`embed_tokens` + **both** Engram `weight_scale_inv` tensors
(6.14 GB each) + layer-0 attention smalls. Shard 5 (8.75 GiB)
is layer-0 `down_proj` + layer-0/1 smalls. Shard 7 (9.06 GiB)
is layer-1 `down_proj` + layer-1 Engram smalls + layer-2
compressor/indexer smalls. Shard 83 (9.74 GiB) is `lm_head` +
layer-39 `down_proj` + smalls + `model.norm`. Full per-shard
contents and byte sizes are in `docs/research/deepseek41-counts.md`.
Fetch strategies, the bring-up order, and the donor-storage
requirement are in §0.8.

---

### 0.6 The governing principle (for this model)

RESEARCH.md §1 says the machine wins only by doing less work per
token. DeepSeek-V4.1 is a doing-less-work machine — it does less
work in different places from a dense model, and softwell's job is
to **not throw it away**: never fetch an unchosen expert
(D1, D6); never materialise a full KV — the model already
compresses it 2-to-1 and selects 512 of up to 1,048,576 positions
(D2); never read an Engram table whole when a token touches 24
rows of it (D3); never pay 20 sequential Sinkhorn steps as 20
kernel launches if they can be one fused op (D4); never build a
separate draft model when the checkpoint ships a 3-stage drafter
with its own confidence head (D5); and never place two things that
must run together on opposite sides of a slow link (D6).

The numbers that shape the design: a working set of 16.79B
params/token (D1); attention scores of 3.22 GFLOP per token and
an indexer cost of 22.18 GFLOP at 1M context (D2); 196.61B params
of Engram tables that are looked up, not read (D3); and a residual
stream that is 4 parallel copies with a 20-step Sinkhorn per
sublayer (D4). The design below is organised around those
differences, and the shared foundations it rests on — router-first
execution, the backing-store fetch formula, the reuse protocol,
the placement threshold — are stated in §0.7 in DeepSeek terms.

### 0.7 Foundations (inlined from the removed GLM-5.3 program)

The GLM-5.3 program was cancelled and its design doc removed, so
the four foundations this document previously cited from it are
restated here in DeepSeek terms. Nothing below depends on the
deleted file. The speculative-decoding framework is RESEARCH.md
§7.1 (S1), which still exists and is cited directly wherever D5
needs it.

**Router-first execution.** Decide which weights run before
fetching them. At each MoE layer the router selects 6 of 384
experts for the token; only those 6 are fetched, read, and
executed (D1). Everything else in the layer — attention, norms,
shared expert, router, hyper-connections — runs unconditionally
and is hot. Engram is the extreme case of the same rule: a token
touches 24 rows of a 384M-row table per Engram layer (D3), so the
fetch decision is a hash, not a router — but the rule is
identical: fetch only what the token touches, never the table,
never an unchosen expert, never a full KV.

**HF as backing store, and the fetch formula.** The checkpoint
lives in HF, or in pooled vSSD behind it. Pooled vRAM holds two
things: the always-hot set, pinned (15.53 GiB BF16-native,
D1.3), and a per-layer LRU cache of routed experts, fetched one
expert at a time (67.50 MiB BF16 each), never per layer — fetch
is per expert because the router chooses per expert, not per
layer. The cold remainder — 996.68 GiB of unchosen experts
(D1.3) plus the Engram tables (D3) — never sits in vRAM except
as fetched rows. The fetch cost at cache size $C$ (experts per
layer) is

$$F(C) = (1 - h(C)) \times \text{routed bytes per token},$$

where $h(C)$ is the LRU hit rate and routed bytes per token is
16,986,931,200 B BF16-native (D1.1). $h(C)$ is the only
unmeasured input; everything else in the formula is counting.
The reuse protocol that measures $h(C)$ on the small model (§7)
is: run a fixed traffic sample (recorded token sequences)
through the demo router and log the expert-choice trace — the
chosen expert ids per layer per token — then (a) per-layer
entropy $H_l = -\sum_e p_e \log_2 p_e$ over the trace, with
effective experts $2^{H_l}$; (b) top-$k$ coverage at 50/80/90/99%
(the smallest expert set covering that share of choices);
(c) LRU hit rate $h(C)$ by replaying the trace through a
per-layer LRU of $C$ experts, for $C \in \{6, 12, 24, 48, 96,
192, 384\}$; (d) reuse distance, median and p90 (tokens between
consecutive choices of the same expert); (e) cold-start bytes
for prefill lengths $P \in \{128, 1024, 4096\}$ — bytes fetched
to serve the first $P$ tokens from an empty cache, bounded above
by the whole cold pool; (f) steady-state $F(C)$ from the formula
above, evaluated at measured $h(C)$. The protocol is defined
here; no run exists yet (§10).

**The speculative framework.** Theorem S1 (RESEARCH.md §7.1)
is the framework D5 maps DSpark onto: a draft proposes $K$
tokens, one verification forward of $K + 1$ rows accepts the
longest matching prefix plus one correction/bonus token,
exactness inherits S1a (greedy) / S1b (sampled), the draft cost
$\delta$ is measured in units of a single-row target forward,
and the speedup is $E[T] / (1 + K\beta + \delta)$ with $\beta$
the row-cost parameter. D5's mapping needs nothing else.

**The placement-threshold basis.** Theorem P1 (RESEARCH.md
§3.1) bounds the traffic of splitting one matmul across $n$
donors: it grows linearly in $n$ while the local read cost falls
only as $1/n$, so there is a finite optimal donor count for any
split — and for a $[2{,}304, 5{,}120]$ expert gate the split
traffic is never worth it against a 70.78 MB weight one donor
reads whole. Hence whole experts per donor, whole caches with
their source layers, row-sharded Engram tables (D6). The
threshold formula itself, with $k = 6$, is proved in §6
(Theorem D6); P1 is the reason the proof's granularity is whole
experts rather than split matrices.

### 0.8 Fetching the checkpoint: bring-up on a 112 GB host

**(a) Why whole-shard download cannot isolate the hot set.**
The repo is 1,509.4 GB across 83 shards (index `total_size`
1,509,356,449,248 B, §0.3). The always-hot tensors — 678 by the
index count, the main-path hot set (embedding, `lm_head`,
attention, MoE fixed parts, norms, compressor, indexer; the 240
hyper-connection mixing weights and 6 Engram-small weights are
hot too and ride with their layers, and the 2 Engram
`weight_scale_inv` tensors ride with the tables) — span 41
shards: the odd shards 3–83. Every hot-containing shard also
contains a giant cold tensor (one expert `down_proj`, 9.06 GB,
or shard 3's 12.29 GB of `weight_scale_inv`), so a whole-shard
download buys ~9 GB of cold bytes for every hot tensor it
contains. The 41 hot shards total 364.48 GiB (391.4 GB) — 3.5×
this host's 112 GB free disk — so the hot set cannot be
assembled by whole-shard download at all, let alone all at once.
The two Engram-table shards (1–2) are ~197 GB each (196.6 GB)
and contain nothing but one table each; they are never
downloaded whole.

**(b) Two viable fetch strategies.** *Per-tensor range fetch:*
fetch each shard's safetensors header first (a few KB — it
carries the byte offset of every tensor), then fetch exactly the
byte ranges needed, one range request per tensor: 924 requests
for the full D1 hot set (678 for the main-path set above),
totalling 15.53 GiB (16.68 GB) — no staging beyond the fetched
weights themselves, but hundreds of requests, each a separate
HTTP round-trip, and it depends on HF serving Range requests
(§11 item 1). *Shard fetch with hot-tensor extraction:* download
one shard whole (~9–13 GB, fits in 112 GB), extract its hot
tensors, delete the shard, repeat — 41 downloads totalling
391.4 GB of transfer for 15.53 GiB of hot weights, with peak
staging of one shard plus the extracted set. The tradeoff is
requests against bytes: range fetch is ~23× less transfer and
needs no staging, at the cost of ~924 requests and a Range
dependency; shard fetch needs only 41 requests but ~23× the
bytes and a download–extract–delete loop per shard. The §8
spot-check uses range fetch; shard fetch is the fallback if
Range is unavailable, and then only for the shards the protocol
needs (shard 5 whole is the documented fallback, 8.75 GiB).

**(c) Bring-up order on this host.** The order is the §8
spot-check protocol, which is the first runnable subset: (1)
fetch all 83 shard headers (KB each) — the map of every
tensor's byte range; (2) shard 3 ranges: `embed_tokens` rows
for the test tokens + layer-0 attention smalls (~0.33 GB);
(3) shard 5 ranges: layer-0 `down_proj` rows for experts 0–2
+ layer-0/1 smalls (~0.10 GB), and shard 4 ranges: layer-0
`gate_up_proj` rows for experts 0–2 (~0.14 GB); (4) shard 7
ranges: layer-1 Engram `wkv` + `q_weight`/`k_weight` + layer-2
compressor/indexer smalls (~0.33 GB); (5) shard 1 ranges:
Engram table-1 rows for a handful of hash ids (<1 MB), and
shard 83 ranges: `lm_head` rows (<1 MB). Total ~1.2 GB. First
runnable subset: embed → layer 0 → layer 1 (with Engram) →
`lm_head` — a 2-layer forward with experts 0–2, which is what
§8 checks. What stays remote: layers 2–39, the other 381
experts per layer, the Engram tables whole (366.22 GiB BF16),
and everything DSpark/vision (absent from this checkpoint in
any case). Extension path, layer by layer: each further layer
costs its smalls plus 6 chosen experts (~0.70 GB BF16 of ranges
per layer at 6 experts); the full 40-layer hot set is 15.53 GiB
of ranges, and a full-depth run with a fixed 6-experts-per-layer
set is 31.35 GiB — both fit in 112 GB as fetched weights, but a
fixed expert set is a bring-up artifact, not a serving
configuration: serving fetches the router's chosen experts per
token (§0.7).

**(d) Donor-storage requirement for the full checkpoint.** The
full checkpoint needs pooled storage of 1,509.36 GB (1,405.70
GiB) — vSSD, or HF behind vSSD — plus a hot-set residency floor
of 15.53 GiB BF16-native (7.00 GiB mixed-precision) in pooled
vRAM (D1.3), which must be vRAM, not disk: the hot set is read
every token. The 1,509.36 GB splits as 996.68 GiB cold experts
+ 366.22 GiB Engram tables + 11.44 GiB table scales + 15.53 GiB
hot set + 15.82 GiB for the six experts per layer that a token
actually touches (the routed slice of the working set, D1).
At $V = 64$ GiB/donor, full residency (hot set + all experts +
tables in vRAM) is 22 donors (D6.1, $C = 384$); storage-only
residency (weights in pooled vSSD, hot set + working expert
cache in vRAM) needs pooled vSSD ≥ 1,509.36 GB with headroom
for the extracted hot set and the per-layer expert caches — the
donor count for storage is set by capacity, not by the D6
compute count. For scale only — a labelled reference value from
the removed program, not a dependency: the GLM-5.3 repo was
755.7 GB across 141 shards with its hot tensors over 80 shards,
roughly half the bytes with nearly twice the shard spread, and
the same whole-shard problem.

---

## 1. Theorem D1 — The 40-layer stack as shipped: per-token work, and the CED correction

**Theorem D1 (per-token working set).** For one token at batch
size 1, in either phase (prefill row or decode step), the forward
pass through the backbone touches exactly

$$P_{\mathrm{tok}} = P_{\mathrm{hot}} + P_{\mathrm{routed}},$$

with $P_{\mathrm{hot}} = 8{,}299{,}036{,}784$ and $P_{\mathrm{routed}}
= 8{,}493{,}465{,}600$, hence $P_{\mathrm{tok}} =
16{,}792{,}502{,}384 \approx 16.79$B — 2.22% of the model's
754.64B parameters. The always-hot part is independent of the
token; the routed part is 6 experts in each of the 40 MoE layers,
chosen by the router at that layer for that token. The Engram
tables contribute lookups, not reads: 24 rows per Engram layer
(D3), not 196.61B params.

*Proof.* Count from the config dims (§0.3), splitting each layer
into the parts that run unconditionally and the parts the router
selects. Per backbone layer per token: attention 126,617,408 +
hyper-connections 983,094 + norms 10,240 + MoE fixed (router
1,966,080 + biases 768 + shared expert 35,389,440 =
37,356,288) + routed 6 × 35,389,440 = 212,336,640, for
377,303,670 per layer; ×40 = 15,092,146,800. Add `embed_tokens`
+ `lm_head` 1,323,827,200, Engram small (layers 1, 14)
314,654,720, compressor 18,352,128, indexer 43,516,416, final
norm 5,120 — the hot total above. The routed part is 6 experts
in each of 40 layers by `num_experts_per_tok: 6`. No other
parameter is touched: the remaining 378 experts per layer are
not read, not executed, and need not be resident; the Engram
tables are indexed by hash (D3), not scanned. ∎

**Corollary D1.1 (bytes per token, by precision).** In the
checkpoint's native BF16 (FP32 hyper-connections, sinks, and
router biases), the working set is **33,663,718,848 bytes =
31.35 GiB per token**: always-hot 16,676,787,648 B (15.53 GiB) +
routed 16,986,931,200 B (15.82 GiB). In the reference runtime's
mixed precision — attention and shared experts FP8 (32×32 block
scales), routed experts FP4 (per-32 E8M0 scales), `lm_head` /
embeddings / norms BF16, hyper-connections / sinks / biases /
ratio>1 compressor FP32 — it is **14,311,793,088 B (13.33 GiB)**.
The mixed-precision figure is a serving choice, not a storage
fact: the checkpoint stores BF16 (§0.3 item 2), and the FP8/FP4
forms are produced at load. The 2.35× gap between the two columns
is the load-time quantisation decision, and its quality cost on
real weights is unmeasured (§11).

**Corollary D1.2 (P2 restated for DeepSeek-V4.1).** Theorem P2
(RESEARCH.md §3.2) restated per architecture — for this model,
$P$ is replaced by $P_{\mathrm{tok}} = 16.79$B and the KV term
by the CSA2 term of D2. With aggregate usable read bandwidth
$B_{\mathrm{agg}}$,

$$\text{tokens/s} \;\le\; \frac{B_{\mathrm{agg}}}{\,W_{\mathrm{tok}} + K_{\mathrm{tok}}(S)\,},$$

where $W_{\mathrm{tok}}$ is the working-set bytes per token
(31.35 GiB BF16-native, 13.33 GiB mixed-precision, Corollary
D1.1) and $K_{\mathrm{tok}}(S)$ is the per-token KV + index-key
read (D2: 24.00 MiB BF16 at any $S \ge 1024$ — the CSA2 read is
independent of $S$ once the context is long enough to fill the
top-512). The proof is P2's proof with "every parameter"
replaced by "every parameter the router selects or the
architecture runs unconditionally". The bound is tight in the
same sense: a straightforward implementation reads each touched
weight exactly once per token.

**Corollary D1.3 (minimum hot pooled memory).** The pooled vRAM
must hold the always-hot set — **15.53 GiB BF16-native
(7.00 GiB mixed-precision, by the same counting)** — for the
machine to serve at all without re-fetching hot weights every
token. Everything beyond that floor is expert-cache capacity:
each additional GiB of pooled vRAM holds ~15 more experts' worth
of cache at BF16 (1 GiB / 67.50 MiB), ~30 at FP8, ~57 at FP4.
The cold remainder is 535,088,332,800 params =
**1,070,176,665,600 bytes (996.68 GiB BF16-native)** of unchosen
experts that must live in vSSD or behind it in HF (§0.7b), never in
vRAM — plus the Engram tables (D3), which are neither hot nor
cold in the router-first sense (§0.7a): they are looked up, 24 rows at a time, and
their residency is a latency decision, not a floor.

**The CED correction (what D1 does not prove, and what the brief
got wrong).** The brief describes a causal encoder-decoder: a
20-layer encoder processing the prompt (8B active per prompt
token) and a 20-layer decoder generating (16B active per
generated token), with KV projected from final encoder states.
**None of that is in the local files.** `model.py` contains no
encoder and no decoder — the words do not appear — and
`Transformer.forward` runs the same 40 `Block`s on every token,
prefill or decode, with no layer skipped and no cross-stack KV
projection. What the files do support:

- **20 layers + embedding = 8,207,987,000 ≈ 8.21B params.**
  That is the only reading under which "8B active per prompt
  token" is arithmetic: 20 layers' worth of the stack plus the
  embedding. It is not a pass the reference implements.
- **The full 40-layer stack = 16,792,502,384 ≈ 16.79B
  params per token, in both phases.** That is the only reading
  under which "16B active per generated token" is arithmetic.
- **No 20+20 assignment reproduces both numbers for the same
  token.** A 20-layer decoder-only token would cost ~8.9B
  (20 layers + embedding + `lm_head` + its share of Engram /
  compressor / indexer), not 16B. The two brief figures are
  therefore mutually inconsistent as descriptions of one
  model's two phases, and neither describes a pass the
  reference implements. The 8B/16B pair is recorded here as
  **unresolved**: the verified per-token figure for every token
  is 16.79B, and any CED claim about this checkpoint needs a
  source the local files do not contain (the model card or the
  V4.1 paper, neither read in this pass).
- **The counterfactual, labelled as such:** *if* layers 0–19
  were a prompt-only encoder and layers 20–39 a decoder, a
  prefill token would cost ≈ 8.21B params and a decode token
  ≈ 8.9B — and the decode would then need the encoder's KV,
  which in this architecture would be the compressed KV of
  D2 (the bands [2–7]←2, [8–13]←8, [14–19]←14, [20–39]←20
  are the closest thing the shipped model has to cross-half KV
  sharing: the second half of the stack reads compressed KV
  produced by layer 20, the first layer of that half). That
  counterfactual is a design alternative, not a description of
  the shipped model, and no speedup is claimed for it here.

**Prefill vs decode (what actually differs, in the shipped
model).** The per-query work is phase-independent: a prefill row
and a decode step each cost 32.26 GFLOP of matmuls + 3.22 GFLOP
of attention scores + the indexer term of D2. What differs is:

(a) **Weight-read amortisation ($\beta$).** A prefill forward
reads each weight once for $P$ rows; a decode step reads each
weight once for 1 row. The FLOP count per row is identical; the
bytes-per-row differ by the batching factor, which is exactly
the S1 $\beta$ (RESEARCH.md §7).
(b) **Expert-union fetch.** A prefill of $P$ prompt tokens
touches up to $\min(384, 6P)$ experts per layer — a long prefill
can in principle touch every expert in the model (the same
cold-start problem as §0.7b, with 384 experts/layer). A decode token touches exactly 6 per layer. Prefill is
where the expert cache is warmed; decode is where it pays.
(c) **Compressor/indexer bulk vs incremental.** In prefill the
compressor pools whole groups at once and the indexer scores
all queries against all compressed positions ($S_q \times T$);
in decode the compressor emits one latent every `ratio` steps
with `kv_state`/`score_state` carried across steps, and the
indexer scores one query. Same per-query arithmetic, different
scheduling — the decode path needs the carried state to be
correct across the prefill/decode split, which is a
spot-check item (§8).
(d) **DSpark is decode-only.** `DSparkBlock.forward` at
`start_pos == 0` only seeds its window KV cache from the main
model's hidden states and returns; drafting happens only for
`start_pos > 0` (D5).

**Design rules that follow.** (1) Hot and routed storage are
separate pools with separate eviction (§0.7b): hot is pinned,
routed is LRU per layer, fetch is per expert (67.50 MiB BF16),
never per layer. (2) The reuse protocol (§0.7b) applies
with $k = 6$, $n = 384$ — the measurement is defined there; the
DeepSeek-specific question is how skewed 384-expert top-6 routing
is, which is unmeasured.
(3) Prefill needs an admission rule (fetch budget / staged
prefill): an unbounded first prompt can demand the whole 996.68 GiB cold pool (§0.7b).

### Measured values (to be filled by the implementation workstream)

| Quantity | Value | Conditions |
|---|---|---|
| Per-layer entropy $H_l$ / effective experts $2^{H_l}$ | — | Small model, reuse protocol (§0.7b) |
| Top-$k$ coverage (50/80/90/99%) | — | Small model, reuse protocol (§0.7b) |
| LRU hit rate $h(C)$, $C \in \{6, 12, 24, 48, 96, 192, 384\}$ | — | Small model, reuse protocol (§0.7b) |
| Reuse distance (median / p90) | — | Small model, reuse protocol (§0.7b) |
| Cold-start bytes, $P \in \{128, 1024, 4096\}$ | — | Small model, reuse protocol (§0.7b) |
| Steady-state $F(C)$ | — | Small model, reuse protocol (§0.7b) |

*Nothing in this table has a value yet. Do not quote one.*

---

## 2. Theorem D2 — CSA2: three modes, shared KV, and the candidate pre-filter

**Theorem D2 (attention cost is O(640), not O(1M)).** For one
decode token at context length $S \ge 1024$, with the config dims
of §0.2:

(a) **Main attention is O(640).** Each layer attends to its
sliding window (128 positions of raw KV) plus, where
`compress_ratio > 0`, exactly `index_topk = 512` selected
compressed positions — 640 positions per layer for layers 2–39,
128 for layers 0–1. Per-token attention-score FLOPs are
**3.22 GFLOP over 40 layers**, independent of $S$ for all $S \ge
1024$. Without selection the same term at $S = 1{,}048{,}576$
would be **5,498 GFLOP/token** — the selection is a 1,707× cut
in the attention-score term.

(b) **KV lives in two stores, both small.** The window store is
a 128-slot ring per layer (512-dim latents): 5,242,880 B BF16
total, bounded in $S$. The compressed store is four caches
owned by the kv-source layers (2, 8, 14 at ratio 2; 20 at ratio
1): **2,684,354,560 B BF16 (2.50 GiB) at $S = 1$M** — against
40.00 GiB BF16 for uncompressed per-layer KV at the same dims.
The reference
stores both caches BF16 (quantisation is a rounding applied on
write — FP8 for window KV, FP4 for compressed KV — not a storage
format; see the remark below). Packed FP4 storage of the
compressed KV would be 754,974,720 B (0.70 GiB).

(c) **The indexer is the O(S) remainder, and it is small.**
Eight index-source layers score compressed positions with 32
index heads of 128 dims. At $S = 1$M the scoring costs **22.18
GFLOP/token** (full layers 2, 8, 14: 3 × 4.29; layer 20: 8.59;
reindex layers 24, 28, 32, 36: 4 × 0.13), plus 0.087 GFLOP of
indexer projections. At $S = 2048$ the scoring is 0.11 GFLOP.
The total per-token FLOPs are $\approx$ **58.48 GFLOP at $S =
1$M** (matmuls 32.26 + selected attention 3.22 + indexer
scoring 22.18 + projections/compressor/Engram/hc 0.83) and
$\approx$ **36.41 GFLOP at $S = 2048$**. The S-dependent term
is indexer-dominated at 1M context (22.18 vs 3.22 GFLOP). The
indexer stays cheap because only 8 layers score, and 4 of them
score inside a candidate pre-filter.

(d) **Index-key traffic is the second KV cost.** The index keys
(128-dim per compressed position, owned by the 4 kv-source
layers) must be cached and read to score: at $S = 1$M that is
**671,088,640 B BF16 (0.625 GiB)** of stored keys. But the
per-token *read* is bounded: a full layer reads all $S/\text
{ratio}$ keys (up to 1,048,576 × 128 elements = 256 MiB BF16
for layer 20 at $S = 1$M), while a reindex layer reads only its
16,384 candidate positions (4 MiB BF16). The candidate
pre-filter is what keeps the reindex layers' key traffic at
1/64 of the full layers'.

*Proof.* (a) By counting from `Attention.forward` and
`sparse_attn` (`kernel.py`): a query head scores a position
with one $q \cdot k$ dot over `head_dim = 512` and one $p
\cdot v$ accumulation over 512; CSA2 restricts the scored set
to the window (128) plus `index_topk = 512` compressed
positions per layer (config + `Indexer.forward`). (b) By the
cache shapes in `Attention.__init__`: `window_kv_cache` is
$[\text{batch}, 128, 512]$ per layer; `compress_kv_cache` is
$[\text{batch}, \text{max\_seq\_len}/\text{ratio}, 512]$ per
kv-source layer. (c) By counting the indexer shapes:
`wq_b [4096, 1280]` (32 heads × 128 dims), `wk [128, 512]`,
and the scoring einsum `bshd,btd->bsht` — 32 dots of 128 dims
per compressed position — restricted to candidate blocks for
the reindex layers (`index_score.masked_fill(~candidates)`).
(d) Same counting applied to the cached keys: 4 owns-k caches
× $S/\text{ratio}$ positions × 128 elements. ∎

**The mode encoding (resolved from the reference code).** The
brief's "three static modes (Full/Reindex/Reuse)" map onto the
code's branches as follows — `compress_ratios` is the
*compression factor* (0/1/2), and the *mode* is determined by
(`is_index_source`, `is_candidate_source`, `uses_candidates`)
in `Indexer.__init__` and `_compress_topk_idxs`:

| Mode | Which layers | What the layer does |
|---|---|---|
| **Window-only** | 0, 1 (`ratio` 0) | Sliding window only; no compressed KV, no indexer. `compress_ratio == 0` means the layer never reads `shared_attn.compress_kv`. |
| **Full** | 2, 8, 14, 20 (index sources at or before the candidate source) | Runs its own indexer over **all** compressed positions with its own `wq_b` / `weights_proj`; publishes `shared_attn.topk_idxs`. Layer 20 additionally runs `select_candidate_blocks` and publishes `shared_attn.candidates`. |
| **Reindex** | 24, 28, 32, 36 (index sources after the candidate source) | Runs its own indexer but scores **only inside layer 20's candidate blocks** (`masked_fill(~candidates, -inf)`), then takes its own top-512. |
| **Reuse** | 3–7, 9–13, 15–19, 21–23, 25–27, 29–31, 33–35, 37–39 (30 layers) | No indexer; reuses `shared_attn.topk_idxs` published by the nearest preceding index source. |

And `compress_ratios` 0/1/2 is orthogonal: **0** = no compressed
KV (window only); **1** = one latent per token (plain projection,
no pooling gate, BF16 in the reference); **2** = two tokens pooled
into one latent by a learned softmax gate (`Compressor`: `wkv` +
`wgate` in FP32, `score.softmax` over the pair). Layers sharing a
source's ratio read that source's cache: the sharing bands are
[2–7]←2, [8–13]←8, [14–19]←14, [20–39]←20 — each band reads the
most recent kv-source's `compress_kv_cache` and the most recent
index-source's `topk_idxs`, because layers run in order and each
source overwrites the shared slot (`SharedAttentionRuntime`).
A latent stands for the first token of its group (position $j
\times \text{ratio}$), and a group becomes visible to a query
only once the query has passed its last token.

**The candidate pre-filter (level one of two).** Layer 20's
indexer scores all $S$ compressed positions (ratio 1), groups
them into blocks of 8 (`candidate_block_size`), scores each block
by its best position, pins the block holding the newest position
(it is only partly filled and could otherwise be outscored), and
keeps the top `candidate_topk_blocks = 2048` blocks — 16,384
positions. The reindex layers then score only those 16,384
positions with their own indexer weights. The pre-filter costs
no matmul (it is a reduction + top-k over scores already
computed) and cuts the reindex layers' scoring 64× at $S = 1$M
(1,048,576 → 16,384 positions). The pinned-newest-block rule is
the detail that makes the pre-filter safe for recency: without
it, the most recent tokens could be filtered out by older,
higher-scoring blocks.

**Remark (storage precision is a design choice, not the
reference's).** In `model.py`, `_window_kv` calls `act_quant(…,
inplace=True)` and `_compress_kv` calls `fp4_act_quant(…,
inplace=True)` — both quantise-then-dequantise in place, so the
caches hold BF16 values rounded to the FP8/FP4 grid. The
quantisation is a *value* property (the stored numbers are
FP8/FP4-representable), not a *storage* property. A serving
implementation may store the caches packed (FP8 window KV:
2.62 MB rings; FP4 compressed KV: 0.70 GiB at 1M) and pay the
dequantisation at the tile, as the vNPU's `KV_QUANTIZE` +
`ATTN_PACKED_KV` path does — the byte counts for both forms are
in (b) and in the counts note. The quality cost of packed
storage is unmeasured (§11); the reference's BF16-rounded form
is the safe default for the spot-check (§8).

**The second-level selection risk.** The candidate pre-filter is
a second level of selection on top of the top-512: if layer 20's
filter drops a position the reindex layers need, no later layer
recovers it. Per decode token the model reads (2 × 128 + 38 ×
640) positions × 512 dims = 12.00 MiB FP8 of KV (24.00 MiB
BF16, D1.2); its compressed KV at 1M is 2.50 GiB BF16 (0.70 GiB
FP4-packed) against 40.00 GiB BF16 for uncompressed per-layer KV
at the same dims. Selection quality is unmeasured and is a
perplexity measurement, not a counting argument.

**Design rules that follow.** (1) The compressed KV and the
index keys are separate caches with separate precisions:
compressed KV defaults to the reference's BF16-rounded form,
index keys likewise; packed FP4/FP8 is an optimisation with a
quality measurement attached (§11). (2) The four kv-source
caches and four index-key caches are the units of placement
(D6): they are written by one layer each and read by a band of
layers, so they sit with their source layer's donor, not
sharded. (3) The candidate mask is a per-query, per-layer-20
artifact: it is computed once per decode step by layer 20 and
consumed by layers 24, 28, 32, 36 — the scheduler must order
layer 20 before those layers (it does; layers run in order) and
must not recompute it. (4) The compressor's cross-step state
(`kv_state` / `score_state`, one partial group per kv-source
layer) is part of the KV state that must survive donor failure
and the prefill/decode split — the reaper and healing design
(KV-DESIGN.md) covers it as KV state, not as weights.

**What D2 does not prove.** It does not prove the indexer
selects the *right* 512 positions, or that layer 20's candidate
filter keeps the positions the reindex layers need — selection
quality is a property of the trained indexer weights, measured
by perplexity. It does not bound the error of attending to 512
compressed positions instead of $S$; that bound would need the
indexer's score distribution. And it assumes the index keys are
cached: recomputing them per query would add $4 \times S \times
128 \times 512$ MACs, which at $S = 1$M is absurd — caching is
a requirement, not an optimisation.

---

## 3. Theorem D3 — Engram conditional memory: 196B params you almost never read

**Theorem D3 (lookup cost per token).** Engram adds, per token,
exactly 24 hash ids per Engram layer (layers 1, 14), each fetching
one 256-dim row, plus one `wkv` projection of 157,286,400 params
per Engram layer. The per-token Engram cost is therefore

- **Table bytes:** $2 \times 24 \times 256 \times 2\ \text{B} =
  24{,}576$ B BF16 (12,288 B FP8) — $7.3 \times 10^{-5}$ of the
  33.66 GB working set.
- **Projection bytes:** $2 \times 157{,}286{,}400 \times 2\ \text{B}
  = 629{,}145{,}600$ B BF16 (600.00 MiB) read, $629.1$ MFLOP —
  1.9% of the token's matmuls, 25,600× the table bytes.
- **Hashing:** $O(24)$ integer ops per layer (multiplies, XORs,
  mod-prime) — negligible against the projection.

The tables are 196,613,849,600 params (366.22 GiB BF16, 183.11
GiB FP8) of which a token touches 48 rows. Engram is the extreme
case of router-first execution (§0.7a): the touched fraction per
token is $48 / 768{,}022{,}850 = 6.2 \times 10^{-8}$ of the table
rows.

*Proof.* By `engram.py` and `Engram.forward` (`model.py`).
`NgramHashState` maps each position to the hash ids of the
n-grams ending there: `max_ngram_size − 1 = 3` sizes (2-, 3-,
4-gram) × `n_heads = 8` heads = 24 ids per layer. Each id
indexes one row of that layer's table (`ParallelEngramEmbedding`:
`F.embedding` over 256-dim rows). The 24 rows (24 × 256 = 6,144
elements) feed `wkv`, a Linear of $[25{,}600, 6{,}144]$ =
157,286,400 params, whose output splits into 4 × 5,120 keys
(one per hyper-connection copy) + one 5,120 value. The gate is a
normalised dot product of the stream against each key (per
hyper-connection copy, over `dim`, not jointly over copies),
passed through a signed square-root and a sigmoid, and the value
is added into the stream gated by it. The byte counts follow by
multiplying rows × dims × bytes/param. ∎

**The hash structure (why the tables are that size, and why
lookups are uniform).** Each (n-gram size, head) pair owns its
own prime-sized bucket range in the layer's table. The primes are
drawn in order from `engram_vocab_size − 1 = 15,999,999`,
never reused across layers, sizes, or heads
(`EngramLayout.from_args`); the layer's `num_embeddings` is the
*sum* of its 24 primes — verified exactly in the counts note
(layer 1: 384,006,168; layer 14: 384,016,682). The hash itself:
token ids are first mapped through a compressed token map (99,092
classes — tokens that normalise alike collapse, so " The", "the"
and "THE" hash the same way), then each position is hashed with
the tokens before it by XOR-rolling `compressed_id × multiplier`
(multipliers are odd, per-layer, seeded `10007 × layer_id`, and
derived from the compressed vocab size — a mismatch there would
silently rehash the whole table), modulo the pair's prime, plus
that pair's offset into the table. Look-back stops at the start
of the sequence and at any DEAD token (an image span), so an
n-gram never spans one; the hash state is cached across the
prefill/decode split in `NgramHashState.cache`.

Two consequences follow from the construction, and both are
theorems about the hash, not measurements:

(a) **Lookups are effectively uniform over the table.** The
multipliers are pseudo-random per (layer, lookback), the XOR roll
mixes all look-back positions, and the mod-prime maps into a
~16M-wide bucket range per (size, head). Consecutive positions'
n-grams overlap in tokens but hash to unrelated rows. There is
no locality to exploit: the set of rows touched by nearby tokens
is not clustered, and the set touched by a repeated phrase is
the same 24 rows only if the *entire* 4-gram ending at the
position repeats (the hash is over the full n-gram, not a
prefix).
(b) **A row cache is futile.** Under uniform hashing, a cache
holding $C$ rows of a 384M-row table has hit rate $\approx
C / 384{,}000{,}000$. A 1 GiB BF16 cache holds 2,097,152 rows —
a 0.55% hit rate. Even a 32 GiB cache (67M rows) reaches only
~17%. Engram must be served by fetch-per-lookup, not by caching
— the opposite of the expert-cache design (§0.7b), where reuse is
the whole game. What *is* cacheable is the hash computation
itself (the compressed map and multipliers are tiny) and the
`wkv` weights (hot, D1).

**Table sharding (the EP plan, made quantitative).** The config's
EP plan assigns `engram_tables.*` to `colwise_gather_output`,
and `ParallelEngramEmbedding` shards by rows: rank $r$ holds
rows $[r \cdot \lceil R/N \rceil, (r+1) \cdot \lceil R/N \rceil)$,
looks up its local shard (masking out-of-range ids to zero),
and all-reduces the 24 × 256 looked-up values. The per-token
all-reduce traffic is 24,576 B BF16 regardless of $N$ — the
sharding does not change the lookup traffic, only the residency:

| Donors $N$ | Rows/donor/table | Bytes/donor BF16 (both tables) | Bytes/donor FP8 |
|---|---|---|---|
| 8 | ~48.0M | 91.6 GiB | 45.8 GiB |
| 16 | ~24.0M | 45.8 GiB | 22.9 GiB |
| 32 | ~12.0M | 22.9 GiB | 11.4 GiB |

(Per-table bytes are half the both-tables column; the two tables
differ by 10,514 rows, negligible.) The sharding is row-wise
because a lookup touches one row: column-wise sharding would
make every lookup touch every donor's shard of the same row,
which is the same all-reduce with worse locality. The design
rule is: **shard tables by rows, co-locate each table's shards
with the donor(s) serving the layer that reads it** (table 1
with layer 1, table 14 with layer 14 — D6), and never put a
table on the prefill/decode critical path as a whole-table read.

**The latency term (the real Engram cost).** The byte cost is
negligible; the cost that matters is 48 random row fetches per
token, spread across the donors holding the shards. If each
fetch costs latency $\lambda$ (a remote vRAM read) and the 24
fetches per layer are issued in parallel, the Engram latency per
token is $\approx 2\lambda$ (two layers, sequential in the
stack) plus the all-reduce — not $48\lambda$, *provided* the
implementation issues the 24 lookups of a layer as one batched
gather. If it issues them serially, the cost is $48\lambda$ per
token, which at $\lambda = 100\ \mu$s is 4.8 ms/token — more
than the rest of the forward at any plausible bandwidth. The
theorem therefore carries a design rule, not just a count: the
24 hashes of a layer are one batched gather, the two layers'
gathers overlap with the attention of the intervening layers
where the schedule allows, and the `wkv` projection (the 629 MB
read) is the part that goes through the ordinary weight path.
Prefetching is possible and cheap: the hash ids for position
$t+1$ depend only on tokens up to $t+1$, so during decode the
next position's ids are known as soon as the current token is
sampled — one step of lookahead hides one $\lambda$.

**What D3 does not prove.** It does not prove Engram helps
quality — whether the gated n-gram value improves the model's
predictions is a property of the trained tables, measured by
perplexity with Engram on vs off, not by counting. It does not
bound the gate's effect on the stream (the gate is a sigmoid
of a normalised dot product; its distribution depends on the
trained `q_weight`/`k_weight`). And it assumes the hash
implementation matches `engram.py` exactly — the multipliers,
the compressed map (99,092 classes, asserted in
`NgramHashState.__init__`), and the prime layout are all load-
bearing: a wrong compressed-vocab size silently rehashes the
whole table, which is why the spot-check (§8) verifies the hash
ids from the local tokenizer before any table row is fetched.

---

## 4. Theorem D4 — Single-pass mHC: four streams, one Sinkhorn each

**Theorem D4 (hyper-connection cost per token).** With
`hc_mult = 4`, each block carries the residual stream as 4
parallel copies $[B, S, 4, 5120]$, and each of its two sublayers
(attention, FFN) computes its mixing coefficients once, from a
single linear projection of the flattened stream plus one
Sinkhorn normalisation. Per token:

- **Weights:** $2 \times 491{,}520$ params per sublayer
  (`hc_fn`), $2 \times 24$ (`hc_base`), $2 \times 3$
  (`hc_scale`) — 983,094 params per layer, **157,295,040 B
  FP32 per token over 40 layers (150.00 MiB)**, 0.47% of the
  working-set bytes.
- **FLOPs:** $2 \times 491{,}520 \times 2$ per sublayer per
  token for the mixes = **78.6 MFLOP/token over 40 layers**,
  0.24% of the matmuls — plus a negligible Sinkhorn term
  (~160 KFLOP/token total: 20 iterations × 16 elements × 2
  sublayers × 40 layers).
- **Latency:** $20\ \text{iterations} \times 2\ \text{sublayers}
  \times 40\ \text{layers} = \mathbf{1{,}600}$ sequential
  micro-steps per token. Each step is a $4 \times 4$ row/column
  normalisation (~100 FLOP). The cost is sequential depth, not
  arithmetic: 1,600 dependent steps per token, each too small
  to fill a kernel launch on its own.

*Proof.* By `Block.hc_mixes` and `hc_split_sinkhorn`
(`model.py`, `kernel.py`). `hc_mixes` flattens the stream to
$[B, S, 20{,}480]$, normalises it by its own RMS, and applies
one Linear to $[24]$ outputs (`mix_hc = (2 + 4) × 4 = 24`),
costing $24 \times 20{,}480$ MACs. `hc_split_sinkhorn` splits
the 24 outputs into `pre` [4] $= \sigma(\text{mix} \cdot
\text{scale}_0 + \text{base}) + \epsilon$, `post` [4] $= 2
\sigma(\text{mix} \cdot \text{scale}_1 + \text{base}) +
\epsilon$, and `comb` [4, 4] from the remaining 16 outputs,
then makes `comb` doubly stochastic: row-softmax + $\epsilon$,
column-normalise, then 19 more row/column normalisation rounds
(`sinkhorn_iters = 20` total passes over the $4 \times 4$).
`hc_pre` collapses the 4 copies to one sublayer input with
`pre_mix`; `hc_post` expands the sublayer output back to 4
copies as `post × output + comb × residual`. The weight, FLOP,
and step counts follow by multiplying the per-sublayer figures
by 2 sublayers × 40 layers. ∎

**What it changes in the residual stream.** Three things, all
visible in `hc_pre` / `hc_post`:

(a) **The stream is 4 copies, not 1.** Activation bytes per
token per layer boundary are $4 \times 5{,}120 \times 2\ \text{B}
= 40{,}960$ B BF16 (vs 10,240 B for a single stream). Over 40
layer boundaries that is 1.64 MB/token of activation movement
if layers are pipelined across donors — small against the
33.66 GB of weights, but 4× the single-stream figure, and it
is the reason the pipeline's activation traffic (D6) is stated
per boundary with the factor 4.
(b) **`pre` is not a convex combination.** Each `pre` entry is
$\sigma(\cdot) + \epsilon \in (\epsilon, 1 + \epsilon)$,
independently — the 4 entries do not sum to 1. The collapse to
one sublayer input is a learned weighted sum, not an average.
`post` is likewise $2\sigma(\cdot) + \epsilon \in (2\epsilon,
2 + 2\epsilon)$: the sublayer output is *amplified* into the
copies, not averaged in.
(c) **`comb` is (approximately) doubly stochastic.** After the
Sinkhorn passes, each row and each column of `comb` sums to
$\approx 1 + 4\epsilon$ (exactly 1 in exact arithmetic without
the $\epsilon$ additions; the kernel adds $\epsilon = 10^{-6}$
after each normalisation, so the sums are $1 + O(\epsilon)$).
The residual is therefore mixed across copies by a
near-doubly-stochastic matrix: each output copy receives total
residual weight $\approx 1$ spread across the input copies, and
each input copy contributes total weight $\approx 1$ spread
across the output copies. No copy's residual is amplified or
attenuated by the mixing itself — the amplification lives in
`post`.

**Why it is single-pass.** In this code, each sublayer computes
its mixes exactly once, from its own input stream, by one
projection + one Sinkhorn — and consumes them once. There is no
second mixing pass over the block, no iteration of the mixing
across sublayers, and no refinement of one sublayer's
coefficients using another's output. The only cross-sublayer
coupling is the one-step handoff: the coefficients a sublayer
computes are used by the *next* sublayer's `hc_pre` (the
attention sublayer uses the previous block's FFN `pre_mix`;
the FFN uses its own block's attention `pre`; `Block.forward`
returns `ffn_pre` for the next block). The `pre` a sublayer
collapses with is therefore always one sublayer stale — a
deliberate lag, stated in the code's own docstring ("The
coefficients a sublayer computes are used by the *next* one"),
not an implementation accident. **The comparison with V4's mHC
is unverified in this pass**: no V4 code is local, so whether
V4 iterated its mixing, used a different lag, or paid a second
pass is not established here — "single-pass" is defined by the
code in front of us (one projection + one Sinkhorn per sublayer,
consumed once), and the V4 side is an open question (§11).

**Design rules that follow.** (1) The 1,600 Sinkhorn steps must
be *fused*, not launched: one fused kernel (or one vNPU op)
per sublayer that runs the 20 iterations internally, so the
per-token launch count is 80 (2 sublayers × 40 layers), not
1,600. A launch-per-iteration implementation pays 1,600
launches per token for ~160 KFLOP of arithmetic — the latency
would dominate the forward. (2) The 4-copy stream is the
pipeline's activation format: donors pass $[4, 5120]$ per token
per boundary, and the collapse/expand happens on the donor that
owns the sublayer, not on the wire. (3) The `hc_fn` weights are
FP32 and hot (150 MiB/token) — they are part of the hot floor
(D1), and they must not be quantised without a quality
measurement: they are 0.47% of the bytes but they set every
mixing coefficient in the model.

**What D4 does not prove.** It does not prove the mixing helps
quality, or that 4 copies are better than 1 or 8 — that is a
training result, not a counting argument. It does not bound the
Sinkhorn's convergence (20 iterations on a $4 \times 4$ is
plenty in practice, but no contraction bound is proved here;
the kernel's $\epsilon$ additions keep every entry positive,
which is what the iteration needs). And it does not prove the
one-step `pre` lag is harmless — that is a property of the
trained weights, and the demo model (§7) reproduces the lag
exactly so the engine workstream can check it against the
reference.

---

## 5. Theorem D5 — DSpark as native speculative decoding

**Theorem D5 (the DSpark stages ARE the drafter).** DeepSeek-
V4.1's three DSpark stages are a speculative decoder in the
sense of Theorem S1 (RESEARCH.md §7.1), with draft length
$K = 5$ (`dspark_block_size`), a draft cost $\delta \approx
0.057$ target forwards per round, and the same exactness
guarantees as S1. The expected wall-clock speedup over plain
autoregressive decoding is

$$S_{\mathrm{DSpark}}(\alpha, \beta) = \frac{1 + \alpha + \alpha^2 + \alpha^3 + \alpha^4 + \alpha^5}{1 + 5\beta + \delta},$$

where $\alpha$ is the per-position draft acceptance rate and
$\beta$ is the S1 row-cost parameter. The breakeven condition is
$1 + \alpha + \cdots + \alpha^5 > 1 + 5\beta + \delta$.

*Proof.* Map the DSpark stages onto the S1 framework
(`src/engine/novel-decoding.ts`, `SpeculativeDecoder`), using
`forward_spec` (`model.py`) as the drafter. The main model
(layers 0–39) is the target; the three DSpark stages are the
drafter. Schedule (steady state): the main forward at step $i$
produces token $t_{i+1}$ and, in the same pass, records the
attention-*input* hidden states of layers 37, 38, 39 (mean over
the 4 hyper-connection copies, concatenated to $[B, 1, 15{,}360]$)
as `main_hidden`. `forward_embed` projects that through
`main_proj` ($[5{,}120, 15{,}360]$) to `main_x` and embeds a
5-token draft input — the real last token followed by 4 noise
tokens (id 128,799) — into the draft stream. The three DSpark
stages run (each a full Block: DSpark attention + MoE with 128
experts top-3 + hyper-connections). `forward_head` applies the
shared `lm_head` to all 5 draft positions, adds the Markov
bias per position (see below), and samples 5 draft tokens plus
the input token — 6 ids out. The next batched target forward
feeds the 5 draft tokens ($K + 1 = 6$ rows with the carry) and
verifies them against its own logits, keeping the longest
matching prefix plus one correction/bonus token. This is exactly
an S1 round with $K = 5$: one verification forward of $K + 1$
rows, yielding $E[T] = 1 + \alpha + \cdots + \alpha^5$ tokens
in expectation under the independence model (Theorem S1c with
$K = 5$). Exactness inherits S1a (greedy) and S1b (sampled): an
accepted draft is the target's token by verification, a rejected
draft is replaced by the target's correction token. The draft
cost $\delta$: the three stages read 809,472,354 params plus
`main_proj` 78,643,200, Markov embed+head 66,355,200, and the
confidence head 5,376 — 954,322,530 params total — against the
target's 16,792,502,384 per-token params, hence $\delta =
0.0568$ in units of a single-row target forward (by weight
traffic; by FLOPs 1.91 GFLOP against the target's 32.26 GFLOP
of matmuls, $\delta \approx 0.059$ — the two agree to the
precision this analysis needs). The breakeven follows by
$S > 1$. ∎

**Corollary D5.1 (the numbers).**

| $\alpha$ | $E[T]$ (tokens/round) | $S$ at $\beta = 0$ | $S$ at $\beta = 0.5$ | $S$ at $\beta = 0.98$ |
|---|---|---|---|---|
| 0.5 | 1.969 | 1.86× | 0.55× | 0.33× |
| 0.6 | 2.383 | 2.26× | 0.67× | 0.40× |
| 0.7 | 2.941 | 2.78× | 0.83× | 0.49× |
| 0.8 | 3.689 | 3.49× | 1.04× | 0.62× |
| 0.9 | 4.686 | 4.43× | 1.32× | 0.79× |
| 1.0 | 6.000 | 5.68× | 1.69× | 1.01× |

At $\beta = 0$ (bandwidth-bound fabric) the breakeven is
$\alpha \gtrsim 0.06$ — any drafter right more than once in 17
tries wins — and the maximum speedup is $6 / 1.057 \approx
5.68\times$ at $\alpha = 1$. At $\beta = 0.5$ the breakeven is
$\alpha \gtrsim 0.79$. At the measured CPU-backend $\beta
\approx 0.98$ (RESEARCH.md §7.3), the breakeven is
unreachable in practice: even $\alpha = 1$ gives $S = 1.01\times$,
and $\alpha = 0.9$ loses at $0.79\times$. DSpark, like every
speculative scheme, is entirely a $\beta < 1$ phenomenon (S1c
corollary) — and with $K = 5$ it is steeply $\beta$-sensitive,
because the verification forward carries 5 extra rows instead of 1.

**The three heads (what the code actually builds).** The draft
is not one mechanism but three, and D5's mapping depends on all
of them:

(a) **The stages.** Each DSpark stage is a full Block with
`DSparkAttention` — window-only (`assert compress_ratio == 0`),
attending to the *main model's* window KV (128 slots, built
from `main_x`) plus its own 5 draft positions' KV
(`get_dspark_topk_idxs`). The draft therefore reuses the
target's KV rather than maintaining its own long KV, and —
critically for exactness — **drafting never writes the main
model's KV**: `DSparkAttention` writes `main_kv` into the
*stage's own* window cache. There is no KV repair
problem: the draft's KV is disposable per round.
(b) **The Markov head.** `DSparkMarkovHead` is a rank-256
embedding of the previous token plus a head over the vocab:
for draft position $i$ it adds logits from the *previous
output token's* Markov embedding as a bias to the stage's
logits. It is a learned bigram corrector — a 256-dim n-gram
model (compare Engram, D3, which is a lookup table; the Markov
head is its parametric cousin) that sharpens the draft's
distribution using the token just sampled. Its weights
(66,355,200 params) are part of $\delta$.
(c) **The confidence head.** `DSparkConfidenceHead` is a
Linear from $[5{,}120 + 256]$ (draft hidden state + Markov
embedding) to a scalar per draft position, stored FP32. It
predicts per-position acceptance. It is the input to the
verification schedule — see below.

**The verification schedule (designed here, not verified from
code).** The reference implements only the forward pass:
"`Only the forward pass is implemented here — nothing calls
`forward_spec`, so these are read but the speculative-decoding
loop itself is out of scope for this repo" (`ModelArgs`
docstring). No acceptance loop, no confidence threshold, and no
caller of `forward_spec` exist in the local files. The schedule
below is therefore a **design specification** for the engine
workstream, analysed under S1 — not a verified description of
DeepSeek's serving:

1. Each round, the drafter produces 5 draft tokens with
   confidences $c_1, \dots, c_5$ (the confidence head's outputs,
   in draft order).
2. The verifier runs one batched target forward over the 5 draft
   tokens (+ carry row) and compares target logits against draft
   tokens greedily (S1a) or by speculative sampling (S1b).
3. **Confidence scheduling:** the number of draft tokens
   *submitted* to a round is $K' = \max\{j : c_1, \dots, c_j
   \text{ all exceed } \tau\}$ for a threshold $\tau$ set by the
   scheduler (default: submit all 5; the engine workstream
   measures the acceptance-vs-confidence calibration on the demo
   model and sets $\tau$ so that submitted drafts have measured
   acceptance $\ge 0.5$). A round that stops early at position
   $j < 5$ still yields its $j$ accepted tokens plus the
   correction token; the unsubmitted tail is never drafted.
4. The confidence head's calibration — $P(\text{accept} \mid c)$
   — is itself a measurement (§8 follow-up on the demo model),
   not an assumption. If the head is uncalibrated, the schedule
   degrades to submit-all-5 and the S1 analysis with a single
   $\alpha$ applies.

**When DSpark wins.** DSpark's upside is entirely in the
$\beta \to 0$ column: maximum speedup $6 / 1.057 \approx 5.68\times$
at $\alpha = 1$, $\beta = 0$ (Corollary D5.1). At $\beta = 0.5$ the
breakeven is already $\alpha \gtrsim 0.79$, and at $\beta = 0.98$
even $\alpha = 1$ gives $1.01\times$. The practical regime is
$\beta \lesssim 0.4$, where the breakeven acceptance is $\alpha
\gtrsim 0.72$; on a compute-bound fabric DSpark loses, and the
longer the draft the more it loses, because each extra
verification row costs $\beta$ in the denominator. The design
rule is: **DSpark is the right drafter only on a
bandwidth-bound fabric ($\beta \lesssim 0.4$); on a
compute-bound fabric no drafter wins.**

**Proven vs conjectured.** **Proven:** the mapping onto S1
(the draft mechanism, the $K = 5$ round structure, the exactness
inheritance, the cost formula with $\delta = 0.0568$, the
breakeven condition). **Conjectured /
unmeasured:** the value of $\alpha$ for DSpark on real text
(no DSpark weights are local — §0.4 item 7 — so $\alpha$ cannot
be measured from this repo at all); the confidence head's
calibration; the verification schedule above (designed, not
verified); and whether the Markov head's bias helps or hurts
acceptance (it is part of the draft distribution, so S1's
exactness does not depend on it, but $\alpha$ does).

**Design rules that follow.** (1) No separate draft model is
ever built for DeepSeek-V4.1: the drafter is the three DSpark
stages, loaded with the model — when they exist. Since this
checkpoint does not contain them (§0.4 item 7), the engine
workstream builds the demo's DSpark stage from §7 and the
spot-check cannot cover real DSpark weights. (2) The scheduler's
`SpeculativeDecoder` takes the DSpark stages as its
`AsyncDrafter` with $K = 5$ and the confidence-scheduled
submission rule above. (3) The draft's window KV cache is
per-round scratch: it is seeded from `main_x` at prefill and
rebuilt each round, never healed, never persisted. (4) Greedy
exactness (S1a) is the acceptance test: DSpark on/off must
produce identical tokens on the demo model.

---

## 6. Theorem D6 — Placement physics for this stack

**Setup.** Extend RESEARCH.md §3 (P1–P3) to this stack.
A MoE layer's routed work is 6 independent expert matmul
triples (gate + up + down), each 35,389,440 params, 70.78 MB
BF16-native (35.39 MB FP8, 18.80 MB FP4 with scales), 70.78
MFLOP/token. The router's input broadcast per layer is the
hidden state, 5,120 elements = 10,240 B (BF16); the output
reduction is the same size. The Engram tables are row-sharded
(D3). The compressed-KV and index-key caches are owned by their
source layers (D2). Let $t_e$ be the per-expert time on one donor
(weight-read-bound: $70.78\ \mathrm{MB} / B$ for donor bandwidth
$B$), $t_f$ the per-expert cold-fetch time ($70.78\ \mathrm{MB} /
L + \lambda$ for link bandwidth $L$ and latency $\lambda$), and
$t_{\mathrm{comm}}$ the per-layer broadcast + reduction time
($\approx 20$ KB $/ L + 2\lambda$).

**Theorem D6 (expert-parallel threshold, $k = 6$, $n = 384$).**
For one MoE layer with $n$ donors ($1 \le n \le 6$) holding its
chosen experts, the layer's routed time is

$$T(n) = \lceil 6/n \rceil \cdot (t_e + t_f^{\mathrm{miss}}) + t_{\mathrm{comm}},$$

where $t_f^{\mathrm{miss}} = (1 - h(C)) \cdot t_f$ is the expected
cold-fetch time per expert at cache hit rate $h(C)$ (§0.7b, with
$k = 6$, $n = 384$). Expert-parallel execution beats layer-serial
($n = 1$) iff $n \ge 2$ and $t_{\mathrm{comm}} < (6 - \lceil 6/n
\rceil) \cdot (t_e + t_f^{\mathrm{miss}})$. The useful donor count
per layer saturates at $n = 6$ (one donor per chosen expert);
beyond 6, donors add residency (cache capacity), not compute
parallelism, for that layer.

*Proof.* The 6 experts are
independent matmuls on the same input: no P1 split-traffic term
— each expert's weights are read whole by exactly one donor,
and the only cross-donor traffic is the input broadcast (one
10,240 B copy per donor, or one multicast) and the output
reduction (one 10,240 B partial sum per donor). With $n$ donors
the 6 experts distribute as evenly as possible, so the slowest
donor runs $\lceil 6/n \rceil$ experts. Comparing $T(n)$ with
$T(1) = 6(t_e + t_f^{\mathrm{miss}}) + t_{\mathrm{comm}}$ gives
the condition directly. At $n = 6$, $T = t_e + t_f^{\mathrm{miss}}
+ t_{\mathrm{comm}}$, and $n > 6$ cannot reduce $\lceil 6/n
\rceil$ below 1. ∎

**Corollary D6.1 (donor-count formula).** Two counts, for two
different resources. *Compute:* per layer, $n^* = 6$ whenever
$t_{\mathrm{comm}}$ is small against $t_e$ (it is: ~20 KB vs
70.78 MB, a factor of ~3,500). *Residency:* for the whole model,
with per-donor vRAM $V$ bytes,

$$N_{\mathrm{res}}(C) = \left\lceil \frac{15.53\ \mathrm{GiB} + C \times 40 \times 70.78\ \mathrm{MB} + 366.22\ \mathrm{GiB}}{V} \right\rceil,$$

for a per-layer expert cache of $C$ experts (§0.7b), where the
three terms are the always-hot set (D1), the expert cache, and
the Engram tables (D3, BF16; 183.11 GiB at FP8). Evaluated at
$V = 64$ GiB: $C = 8 \to 7$ donors; $C = 32 \to 8$; $C = 64
\to 9$; $C = 128 \to 12$; $C = 384$ (the whole model resident)
$\to 22$ donors. The Engram term dominates the count at small
$C$ (366.22 GiB is 24× the hot set) — the tables, not the
experts, set the floor for a small pool. The pool needs
$\max(N_{\mathrm{res}}(C), \text{pipeline width})$ donors; the
compute count (6/layer) is a per-layer cap, not a pool total,
because donors are reused across the 40 sequential layers.

**Corollary D6.2 (Amdahl cap on expert parallelism).** Expert
parallelism divides only the routed MoE slice of a forward.
Matmul FLOPs per token are 32.26 GFLOP, of which the routed
slice is $40 \times 6 \times 70.78$ MFLOP $= 16.99$ GFLOP
(52.7%) and the serial remainder is 15.27 GFLOP (attention
projections 10.13 + `lm_head` 1.32 + shared experts 2.83 +
router 0.16 + Engram `wkv` 0.63 + hyper-connections 0.08 +
compressor/indexer 0.12). At $n = 6$ with zero communication,
the matmul time falls to $15.27 + 16.99/6 = 18.11$
GFLOP-equivalents — a **1.78×** ceiling on step-time speedup
from expert parallelism alone (the ceiling is set by $k = 6$:
the routed share 16.99/32.26 is what caps it). With
communication, imbalance ($\lceil 6/n\rceil$ steps), and the
attention-score/indexer terms (D2), the achieved number is
lower. Expert parallelism is a throughput multiplier on the MoE
slice, not a latency cure for the 40-layer chain.

**Lemma D6.3 (what must be co-located, and what must not).**
Three placement facts, by counting:

(a) **Expert co-location buys almost nothing in traffic:**
co-locating $j$ experts chosen together
saves $(j-1) \times 10{,}240$ B of input broadcast per token —
0.014% of one expert's 70.78 MB per co-located expert. Traffic
does not drive expert co-location; cache behaviour does — see
Lemma D6.4.
(b) **Engram tables must be co-located with their layers.**
Table 1 is read only by layer 1 and table 14 only by layer 14.
If a table's shards sit on donors other than the layer's donor,
every token pays a remote gather (24 rows) plus an all-reduce
across the table's donors — on the critical path of that layer,
twice per token. The tables are the only weights in the model
whose placement is dictated by a single layer.
(c) **Compressed-KV and index-key caches must sit with their
source layers.** Each of the four kv-source caches is written by
one layer and read by a band of up to 20 layers (D2); sharding
a cache across donors would put a remote read on every layer in
the band, every token. The caches are small (2.50 GiB total at
1M context) and stay whole on the source layer's donor.

**Lemma D6.4 (correlation placement — conjecture).** Experts
that are chosen together on real traffic should share a donor, so
that a hot expert's neighbours are already resident when the
router picks them. The measurement is defined by the reuse
protocol (§0.7b): the expert-choice trace gives a per-layer
co-occurrence matrix, and placement by co-occurrence is compared
against random placement by the resulting $h(C)$ at fixed $C$.
No data exists yet (§10); until it does, co-location is decided
by cache behaviour, not by traffic.

**The config's EP plan, mapped onto donors.** The plan in
`base_model_ep_plan` is the intended parallelism, and D6 reads
it as: experts distributed across EP ranks with grouped GEMMs
(`moe_tp_experts`, `grouped_gemm`) — whole experts per rank,
per Theorem D6 (splitting one expert re-introduces the P1
traffic term and is never better when $t_{\mathrm{comm}}$ is
this small); the gate as `ep_router` — the router runs
where the hidden state is, and its top-6 decision is the
all-to-all dispatch (6 expert indices + weights per token per
layer, ~100 B — negligible traffic, but it is the control plane
the whole schedule hangs on); Engram tables
`colwise_gather_output` — row-sharded tables with a gather of
the looked-up rows (D3). The exact EP semantics (all-to-all vs
gather for expert dispatch) is a design decision for the engine
workstream; the theorem only fixes the granularity (whole
experts, whole caches, row-sharded tables).

**What D6 does not prove.** The exact optimum under
communication/computation overlap is a gap (same caveat as
Corollary P3). Non-uniform donors ($B_i$, $L_{ij}$) are not
modelled — the formulas use uniform $B$, $L$ and must be
re-derived per donor class before they are predictions. And D6
assumes experts are placed whole: why splitting one expert is
never better follows from P1 (RESEARCH.md §3.1) applied to a
$[2{,}304, 5{,}120]$ gate matrix — a traffic floor linear
in the split count, against a 70.78 MB weight one donor reads
whole — stated here as a remark, not a theorem.

---

## 7. Small DeepSeek-V4.1-shaped demo model (exact spec)

The engine workstream builds exactly this model. The spec below
is shared with that workstream and must not be changed unilaterally
— any change is a joint decision recorded here. It mirrors the real
model's structure at a scale where every theorem's counting can be
checked by hand: all four CSA2 modes (D2), an Engram layer with a
prime-derived table (D3), hyper-connections with the one-step
`pre` lag (D4), and a DSpark stage with Markov + confidence heads
(D5).

| Field | Value |
|---|---|
| `hidden_size` | 256 |
| Backbone layers | 6 (layers 0–5) |
| `num_attention_heads` | 4 |
| `head_dim` | 64 |
| `qk_rope_head_dim` | 8 |
| `q_lora_rank` | 32 |
| `o_groups` | 2 |
| `o_lora_rank` | 32 |
| `sliding_window` | 16 |
| `compress_ratios` | [0, 2, 2, 1, 1, 1, 0] (backbone 0–5 + DSpark stage 6) |
| `kv_source_layer_ids` | [1, 3] |
| `index_source_layer_ids` | [1, 3, 4] |
| `candidate_source_layer_id` | 3 |
| `candidate_topk_blocks` | 4 |
| `candidate_block_size` | 2 |
| `index_n_heads` | 4 |
| `index_head_dim` | 16 |
| `index_topk` | 8 |
| Routed experts per MoE layer | 8 (top-2) + 1 shared expert |
| `moe_intermediate_size` | 64 |
| `scoring_func` | sqrtsoftplus |
| `routed_scaling_factor` | 1.5 |
| `norm_topk_prob` | true |
| `swiglu_limit` | 10.0 |
| `hc_mult` | 4 |
| `hc_sinkhorn_iters` | 20 |
| `hc_eps` | 1e-6 |
| `engram_layer_ids` | [1] |
| `engram_max_ngram_size` | 3 |
| `engram_n_heads` | 2 |
| `engram_head_dim` | 32 |
| `engram_vocab_size` | 1000 |
| `engram_num_embeddings` | [4062] (sum of primes [1009, 1013, 1019, 1021]) |
| `engram_compressed_vocab_size` | 1024 (identity map: each token its own class) |
| `engram_pad_id` | 2 |
| DSpark stages | 1 (stage 6, `num_nextn_predict_layers: 1`) |
| `dspark_block_size` | 3 |
| `dspark_markov_rank` | 32 |
| `dspark_n_routed_experts` | 8 |
| `dspark_num_experts_per_tok` | 2 |
| `dspark_target_layer_ids` | [4, 5] |
| `dspark_noise_token_id` | 1023 |
| `vocab_size` | 1024 |
| `rope_theta` | 10,000 |
| `compress_rope_theta` | 160,000 |
| `rms_norm_eps` | 1e-20 |
| `tie_word_embeddings` | false |

Mode coverage (D2): layer 0 is window-only; layer 1 is Full
(index source at/below the candidate source); layer 2 is Reuse;
layer 3 is Full and the candidate source; layer 4 is Reindex
(index source after the candidate source); layer 5 is Reuse.
Bands: [1–2]←1, [3–5]←3.

Counts (audit trail in `docs/research/deepseek41-counts.md`):
**total 4,943,620 params** (backbone 3,309,564 + compressor
49,280 + indexer 11,296 + Engram small 165,888 + Engram table
+ scale 134,046 + embed/`lm_head` 524,288 + final norm 256 +
DSpark stage 551,594 + DSpark extras 197,408). Working set per
token (main path, no DSpark): **hot 1,701,276 + routed 589,824
= 2,291,100 params (4,582,200 B BF16)**. DSpark draft: 749,002
params, $\delta_{\mathrm{demo}} = 0.3269$ — **not** representative
of the real $\delta = 0.0568$: the demo's draft is 1 stage
against 6 backbone layers where the real model's is 3 stages
against 40, so the demo's draft fraction is ~6× the real one.
The demo proves the DSpark *mechanism* (draft, verify, identical
tokens, confidence head wiring); it does not measure the real
$\delta$ or the real speedup, and no demo speedup number may be
quoted as a real-model projection without the $\delta$
correction in §9. KV read per decode token: 17,408 B BF16.
Compressed KV at $S = 1024$: 196,608 B. Index keys at $S =
1024$: 49,152 B. Engram lookup: 256 B/token. Matmuls: 4.58
MFLOP/token.

Assumptions the spec leaves open, fixed here so the counts are
checkable: the DSpark stage mirrors a real stage — full
attention (window-only) + full MoE (8 experts + shared +
router) + hyper-connections + `main_proj [256, 512]` (2 target
layers × 256 → 256) + Markov head + confidence head; the
compressed token map is the identity (each of the 1024 tokens
is its own class, so `engram_compressed_vocab_size` = 1024 and
the `NgramHashState` assertion passes trivially); the Engram
table rows are the prime sums, as in the real model.

The demo's purpose is to prove the *mechanisms* — all 40 layers
run on every token with no CED split (D1); only chosen experts
execute and page from a backing store (D1/D6, §0.7b); window +
top-8 selection with candidate pre-filtering (D2); Engram
hash → 4-row lookup → gated write (D3); 4-copy stream with
fused Sinkhorn and the one-step `pre` lag (D4); DSpark drafts
3 tokens and the main model verifies with identical tokens
(D5); experts placed across donors with row-sharded tables
(D6) — at a scale where every theorem's counting can be checked
by hand. It proves nothing about DeepSeek-V4.1's quality
(perplexity, acceptance $\alpha$, expert skew, indexer
selection quality): those need real weights (§8) or the reuse
protocol (§0.7b).

**Divergence note (engine demo vs this spec).** The engine
workstream built its demo as a 2+2 CED arrangement (2 encoder
layers + 2 decoder layers, with the decoder reading the
encoder's compressed-KV cache) — see `src/engine/deepseek41.ts`.
That arrangement proves the modules (CSA2 modes, Engram lookup,
hyper-connections, DSpark drafting) but it is not the §7 spec
above, which is a 6-backbone-layer decoder-only stack + DSpark
stage, and it is not the shipped model either: the shipped model
is a single 40-layer stack with no encoder/decoder split (D1,
§0.4 item 6). The demo as built is therefore a mechanism proof,
not a structural miniature of the shipped stack. Re-framing the
demo to the §7 spec — 6 decoder-only layers, no CED boundary —
is a follow-up, recorded here rather than silently rewriting
either side. §7's spec is unchanged.

**Serving schedule (Program B, 2026-11-29).** The §7 *schedule*
— all backbone layers on every token, incremental compression
in decode, DSpark stage drafting — is now implemented as
`prefillStack` / `decodeStepStack` / `generateStack` /
`generateStackWithDspark` in `src/engine/deepseek41.ts` and
served through the OpenAI-compatible API by
`src/server/deepseek41-serve.ts` (`Deepseek41Scheduler` +
`Deepseek41ServingFactory`; weights from staged vRAM, manifest
and tokenizer from the staged copies, never the model
directory). It runs over the existing 4-layer CED demo weights,
not the 6-layer §7 spec model — the schedule is §7, the weights
are the CED demo's. The CED engine (`generate` /
`generateWithDspark`) and the 2+2 demo remain as the standalone
mechanism proof and the trace mirror for the virtual-bandwidth
program; the two schedules produce different tokens on the same
weights by construction (§0.6(c) in the engine file), so served
tokens are compared against `generateStack`, never against the
CED `generate`. Measured (demo, "Hello", 8 tokens, greedy):
served tokens byte-identical to the standalone stack engine
(`test/deepseek41-serve.test.ts` 9/9); TTFT 70–127 ms;
63–114 tok/s over 0.07–0.13 s (loadavg ~0.5, single reps, this
host only — a 3.6M-param demo on a shared VM, not a real-model
speed claim). DSpark stack acceptance on the demo's random
weights is 0 (drafted 8, accepted 0) — exactness holds, speed
does not follow. Gaps: the CLI does not yet wire the DeepSeek
factory (`src/cli.ts` `buildFactory`); the scheduler is serial
(one batch-1 engine state); temperature > 0 samples without
drafting (S1b not implemented); the production worker path for
vRAM-backed DeepSeek weights is untested (in-test staging is a
stub copying staged vSSD bytes into fake vRAM).

**Working-set figure discrepancy (recorded, not silently
fixed).** §7's working set per token (hot 1,701,276 + routed
589,824 = 2,291,100) did not reproduce under any counting
convention tried during Program B. The 4-layer demo's measured
stack working set is `stackDecodePerTokenBase` 1,441,096
params/token (`src/engine/deepseek41-demo.ts`,
`countDemoParams` — per-layer per-token: [273,090, 354,050,
278,210, 273,090], indexer query part only, compressor key
charged once per completed group). The doc's 4,943,620
total-params figure DOES reconcile exactly (verified against
`docs/research/deepseek41-counts.md`): q_lora_rank 32 + two
router biases per layer + the layer-4 indexer without
k_proj/k_norm. The 1,701,276 / 2,291,100 pair needs a fresh
audit against the 6-layer spec before it is quoted; until
then it stays as written here with this caveat.

---

## 8. Real-weights spot-check protocol

**What is downloaded.** **No whole shard.** The protocol is
Range-request based: fetch the safetensors header of each shard
first (a few KB — it carries the byte offset of every tensor),
then fetch only the byte ranges the checks need. If the host
does not support Range requests, the fallback is to download
shard 5 whole (9,391,598,552 B, 8.75 GiB) and Range-fetch the
rest — still under the 15 GB budget. Base-protocol ranges total
~1.2 GB:

| Range source | What is fetched | Bytes |
|---|---|---|
| Shard 3 header + ranges | `embed_tokens` rows for the test tokens, layer-0 attention smalls (`q_a`/`q_b`/`o_a`/`o_b`/`kv`, gate, shared experts, norms, sinks) | ~1.58 GB total file, ~0.33 GB of ranges (embed rows are per-token; the smalls are whole) |
| Shard 5 ranges | Layer-0 `down_proj` rows for experts 0–2 (3 × 23,592,960 B) + layer-0/1 smalls already covered above | ~0.10 GB |
| Shard 4 ranges | Layer-0 `gate_up_proj` rows for experts 0–2 (3 × 47,185,920 B) | ~0.14 GB |
| Shard 7 ranges | Layer-1 Engram `wkv` (314,572,800 B) + `q_weight`/`k_weight` + layer-2 compressor/indexer smalls | ~0.33 GB |
| Shard 1 ranges | Engram table-1 rows for a handful of hash ids (e.g. 64 rows × 512 B) + the matching `weight_scale_inv` rows (shard 3) | < 1 MB |
| Shard 83 ranges | `lm_head` rows for the test tokens | < 1 MB |

**What is checked.** The engine's math against the reference
math in `models/deepseek41/reference/model.py` (the
implementation the config's architecture names), on real
tensors:

1. **Hash ids (no weights needed).** Compute
   `NgramHashState` hash ids for a fixed token sequence from
   the local `tokenizer.json` and compare against the
   reference's `engram.py` (same code, run independently —
   the check is that the engine's reimplementation reproduces
   the reference's ids exactly, including the compressed map's
   99,092 classes, the per-layer multipliers, the prime moduli,
   and the DEAD-token / start-of-sequence blocking). Exact
   integer equality required; a mismatch here invalidates every
   Engram check downstream.
2. **Embed + layer 0 forward.** Feed a fixed token sequence
   (record the ids) through embedding + layer 0 (window
   attention, MoE with router + shared expert + experts 0–2,
   hyper-connections with the one-step `pre` lag, RMSNorms)
   using the real BF16 weights and compare hidden states
   against the reference run on the same tensors. Report max
   abs diff and mean abs diff per sub-block (attention out, MLP
   out, layer out).
3. **Layer 1 forward + Engram.** Same, chained after layer 0,
   including the Engram write at layer 1 (hash ids from check
   1, table rows fetched by range from shard 1, `wkv` from
   shard 7). This is the only check that touches an Engram
   table, and it touches 24 rows, not the table.
4. **MoE routing on real weights.** Run layer 0's router
   (`mlp.gate`, BF16 weights, FP32 scores, `sqrtsoftplus`)
   on the layer-0 input hidden states and compare top-6 expert
   ids + weights against the reference. Then run experts 0–2
   on real inputs (gate_up rows from shard 4, down rows from
   shard 5) and compare outputs per expert (max abs diff).
   The other 381 experts per layer are out of scope — their
   absence is a coverage limit, recorded as such, not worked
   around by synthesising weights.
5. **Indexer selection + compressor.** On a fixed context,
   compare layer 2's compressor latents (ratio-2 pooling gate)
   and layer 2's indexer top-512 selections (positions +
   scores) against the reference, and compare layer 20's
   candidate-block mask against the reference's
   `select_candidate_blocks` (including the pinned-newest-block
   rule). This resolves the Full/Reindex/ candidate semantics
   against real weights, not just code.
6. **DSpark / vision coverage: none possible.** There are no
   `mtp.*` or vision tensors in this checkpoint (§0.4 item 7).
   The spot-check records that as a coverage limit. DSpark is
   checked only on the demo model (§7).

**Setup the spot-check workstream must do first.** The reference
`model.py` imports `image_processor` and `vision` (not present
in `models/deepseek41/reference/`) and `kernel.py` imports
`tilelang`. Running the reference as-is needs those modules or
stubs for them (the text path never calls them — stubbing the
imports is enough, but the stubbing must be recorded). And
`ModelArgs`' defaults describe a small model, not the released
shapes: the spot-check must construct `ModelArgs` from
`config.json` (mapping `dim = hidden_size`,
`n_layers = num_hidden_layers`, `moe_inter_dim =
moe_intermediate_size`, `n_activated_experts =
num_experts_per_tok`, `window_size = sliding_window`, and so
on) and record the mapping. The HF checkpoint's Engram layout
(BF16 rows + 2-byte `weight_scale_inv`, §0.3) differs from the
reference's (`ParallelEngramEmbedding`: FP8 rows + E8M0 scales)
— the spot-check must resolve that mapping (row layout and
scale semantics) before comparing any Engram *value*; check 1
(hash ids) does not depend on it, check 3 does.

**Reporting.** For each check: max abs diff, mean abs diff, the
tensor shapes involved, the token sequence used, and PASS/FAIL
against a threshold set *before* the run (suggested: max abs
diff < 1e-2 for BF16 paths, < 1e-4 for FP32-only paths — the
threshold is the spot-check workstream's call, recorded with the
result, not adjusted after seeing the numbers). A FAIL is a
finding, not a reason to re-run until it passes.

**What the spot-check does not do.** It does not load the full
model (impossible on this host, §0.5), does not measure
perplexity (2 layers + 3 experts is not a model), does not
measure $\alpha$ (no DSpark weights are local), and does not
measure expert skew (that needs the reuse protocol (§0.7b) on traffic, not
a spot-check). Those need a pooled run, not a spot-check.

---

## 9. Projection methodology (how full-scale tok/s is projected)

Every full-scale projection is arithmetic from small-scale
measurements plus stated assumptions. The formula is Corollary
D1.2's bound, evaluated with measured inputs:

$$\text{tokens/s (projected)} = \frac{B_{\mathrm{agg}}}{W_{\mathrm{tok}} + K_{\mathrm{tok}}(S) + F(C)} \times S_{\mathrm{DSpark}}(\alpha, \beta),$$

where $W_{\mathrm{tok}} = 31.35$ GiB (BF16-native, D1) or 13.33
GiB (mixed-precision, D1), $K_{\mathrm{tok}}(S)$ is the D2 KV +
index-key term at context $S$ (24.00 MiB BF16 per token, $S$-
independent once $S \ge 1024$), $F(C)$ is the §0.7b cold-fetch
term at cache size $C$ (with $k = 6$, $n = 384$), and
$S_{\mathrm{DSpark}}$ is the D5 factor. The inputs and their
sources:

| Input | Source | Assumption (stated, not hidden) |
|---|---|---|
| $B_{\mathrm{agg}}$ (aggregate pool bandwidth) | Measured per-donor bandwidth × donor count | Donor bandwidths as measured on the small model (§7); linear pooling assumed — cross-donor contention is **not** modelled |
| Donor count $N$ | Chosen per projection | Stated per projection; must satisfy $N \ge N_{\mathrm{res}}(C)$ (D6) |
| Per-donor bandwidth | Measured on the small-model run | Single-donor number, same host class |
| Cache hit rate $h(C)$ | Reuse protocol (§0.7b) on the small model | Small-model skew transfers to DeepSeek-V4.1 — **the largest assumption**; flagged in every projection that uses it |
| $\alpha$ (DSpark acceptance) | Unmeasured; no literature anchor is asserted here | Any projection using an $\alpha$ is labelled with the assumed value; $\alpha$ has no measured or literature value in this document |
| $\beta$ (row cost) | Measured on the small model | $\beta$ as measured on the CPU backend ($\approx 1$) unless the projection explicitly assumes a bandwidth-bound fabric ($\beta \approx 0$) |
| $S$ (context) | Chosen per projection | KV term from D2 at that $S$; indexer term from D2 (22.18 GFLOP/token at $S = 1$M) enters through the FLOP accounting, not the byte bound |
| $\delta$ (DSpark draft cost) | 0.0568, from code + config (D5) | The demo's $\delta_{\mathrm{demo}} = 0.3269$ must **not** be substituted: any projection from demo measurements corrects $\delta$ to 0.0568 explicitly |

**Rules.** (1) A projection is labelled "projection" in every
place it appears — never "measured", never "tok/s" bare.
(2) Every projection lists its $N$, $B_{\mathrm{agg}}$,
$h(C)$, $\alpha$, $\beta$, and $S$ alongside the number.
(3) The small-model measurement it projects from is cited by
file and run. (4) No projection may use an $h(C)$ or $\alpha$
that has not been measured or explicitly assumed in the same
paragraph. (5) The bound is a ceiling: a projection above the
Corollary D1.2 ceiling is an arithmetic error, not optimism.
(6) No projection may quote DSpark speedups from demo
measurements without the $\delta$ correction — the demo's draft
is ~6× too expensive relative to the real model (§7).

---

## 10. Status: proven, conjectured, unmeasured

| Item | Status |
|---|---|
| D1 working-set bound (16.79B params/token) | **Proven** by counting from config.json + index + reference code; byte total cross-checked exactly (§0.3) |
| D1 hot floor (15.53 GiB BF16-native) | **Proven** (same counting) |
| D1 "no CED split in the shipped reference" | **Proven** by reading `model.py` (no encoder/decoder; all 40 layers run on every token) |
| D1 8B/16B brief figures | **Unresolved** — 8.21B ≈ 20 layers + embed; 16.79B ≈ full stack; no 20+20 assignment reproduces both |
| Fetch formula $F(C) = (1-h(C)) \times$ routed bytes (§0.7b) | **Proven** conditional on $h(C)$; $h(C)$ itself **unmeasured** |
| Expert reuse / skew (384 experts, top-6) | **Unmeasured** — reuse protocol (§0.7b) defined, no run yet |
| D2 attention O(640) + KV bytes | **Proven** by counting from config dims + reference cache shapes |
| D2 indexer O(S) remainder (22.18 GFLOP/token @ 1M) | **Proven** by counting (shapes from reference code) |
| D2 mode encoding (Full/Reindex/Reuse/window-only) | **Proven** from the reference code's branches; the *names* are the brief's terms mapped onto those branches |
| Indexer selection quality (right 512? right candidates?) | **Unmeasured** — needs real weights + perplexity |
| D3 lookup cost (24 rows/layer/token) + prime-sum validation | **Proven** by counting + exact prime-sum match (§0.3, counts note) |
| D3 row-cache futility (uniform hashing) | **Proven** from the hash construction; the 0.55%/GiB figure is arithmetic, not a measurement |
| D3 Engram quality contribution | **Unmeasured** — needs perplexity with Engram on vs off |
| D4 mHC cost (150 MiB/token, 1,600 sequential steps) | **Proven** by counting from the reference code |
| D4 "single-pass" (one projection + one Sinkhorn per sublayer) | **Proven** from the code; the V4 comparison is **unverified** (no V4 code local) |
| D5 DSpark↔S1 mapping, $S = E[T]/(1+5\beta+\delta)$ | **Proven** (mechanism + exactness inherit S1) |
| D5 $\delta \approx 0.057$ | **Proven** by counting (stage + head params) |
| D5 $\alpha$ for DSpark | **Unmeasured** — and unmeasurable from this repo (no DSpark weights local) |
| D5 confidence-head calibration; verification schedule | **Designed** in this doc, not verified from code (no loop exists in the reference) |
| D6 expert-parallel threshold + donor formula | **Proven** under uniform $B$, $L$ and no overlap (same caveat as P3) |
| D6.4 correlation placement | **Conjecture** — measurement defined, no data |
| Mixed-precision working set (13.33 GiB/token) | **Proven** arithmetic from D1; quality cost of FP8/FP4 vs BF16 **unmeasured** on real weights |
| Metadata `total_parameters` vs inventory (30,720 gap) | **Recorded** (§0.3) — metadata omits both router-bias sets; byte total matches the full inventory exactly |
| Served through the OpenAI-compatible API (Program B, 2026-11-29) | **Proven** on the demo — `test/deepseek41-serve.test.ts` 9/9: registry load + activation, SSE streaming + non-streaming, chat completions, serial scheduler + cancel, factory refusal of non-DeepSeek models |
| §7 single-stack schedule served (`prefillStack` / `decodeStepStack`) | **Proven** on the 4-layer demo weights — prefill 4×T rows, decode 4×N rows, compressed KV grows in decode (3→7 groups), accounting exact to the param |
| Stack DSpark exactness (S1a) | **Proven** on the demo — `generateStackWithDspark` tokens == `generateStack` tokens; acceptance 0 on random weights (drafted 8, accepted 0) |
| Served TTFT / tok/s (demo, "Hello", 8 tokens) | **Measured** — TTFT 70–127 ms, 63–114 tok/s, loadavg ~0.5, single reps, this host only; a 3.6M-param demo, not a real-model speed claim |
| CLI wiring of the DeepSeek factory | **Not built** — `src/cli.ts` `buildFactory` has no DeepSeek branch; serving today is via `Deepseek41ServingFactory` constructed in-process |
| vRAM-backed DeepSeek weights on the production worker path | **Untested** — in-test staging is a stub (staged vSSD bytes copied into fake vRAM); the hypervisor/donor path has not carried DeepSeek |
| Temperature > 0 serving | **Partial** — samples via `sampleLogits`, no drafting (S1b not implemented); greedy + DSpark is the served path |
| 6-layer §7 demo re-frame | **Not built** — needs coordination with the virtual-bandwidth program (trace bench + `test/expert-cache.test.ts` pin the CED demo) |
| §7 working-set figures (hot 1,701,276 / total 2,291,100) | **Unresolved** — did not reproduce under any counting convention tried in Program B; measured 4-layer stack working set is 1,441,096 params/token; see §7 note |

## 11. Open questions for the implementation workstreams

1. **HF download path + Range requests.** The §8 protocol
   assumes HF serves Range requests and that safetensors headers
   can be fetched first. That is untested from this host. Whoever
   wires it owns the first end-to-end range fetch and the failure
   modes (no Range support → shard-5 fallback; partial range;
   retry; checksum).
2. **Reference import stubs.** `model.py` imports
   `image_processor` and `vision`, which are not in
   `models/deepseek41/reference/`; `kernel.py` imports
   `tilelang`. The spot-check workstream owns stubbing them (or
   vendoring the missing files) and records how.
3. **HF→reference Engram mapping.** The checkpoint stores BF16
   rows + 2-byte `weight_scale_inv`; the reference stores FP8
   rows + E8M0 scales. Resolve the mapping before any Engram
   *value* is compared (§8, setup).
4. **Packed KV quality.** FP4-packed compressed KV (0.70 GiB
   at 1M vs 2.50 GiB BF16) and FP8 window KV are design options
   with unmeasured quality cost. Measure perplexity impact on
   the demo model with real compressor/indexer weights before
   choosing.
5. **Prefill expert union.** A long prefill can touch all 384
   experts in a layer (D1). The scheduler needs a prefill
   admission rule (fetch budget / staged prefill) or the first
   long prompt pays a 996.68 GiB cold fetch. This is the largest
   unexamined cost in the design.
6. **The 8B/16B figures and the CED story.** If the model card
   or the V4.1 paper is ever read, reconcile the 8B/16B pair and
   the 20+20 CED claim against D1's correction — until then they
   stay unresolved and must not be quoted as facts about this
   checkpoint.
7. **V4 mHC comparison.** D4 defines "single-pass" from the
   V4.1 code alone. If V4's hyper-connection code is ever read,
   record what differs (iteration? lag? second pass?).
8. **Demo DSpark training.** The demo's DSpark stage needs
   weights that make its acceptance measurable. Options: random
   weights (acceptance ~0, proves exactness only), distilled
   from the demo main model, or real DSpark weights (none
   local). The choice decides what D5's $\alpha$ measurement on
   the demo can ever show — record it before training anything.
9. **Mixed-precision quality.** FP8 attention/shared and FP4
   routed experts are load-time choices with unmeasured quality
   cost on real weights. The spot-check (§8) measures
   forward-pass agreement; a perplexity comparison (BF16 vs
   mixed, on real weights) is a follow-up, not part of the
   spot-check.
10. **Engram table residency vs latency.** D3 proves a row cache
    is futile and D6 places tables with their layers, but the
    fetch latency $\lambda$ for a remote row gather is
    unmeasured. Measure it on the small model before deciding
    whether tables can sit on remote donors or must be local to
    layers 1 and 14.

## References

- `models/deepseek41/config.json` (read in full, 2026-11-23) —
  all dims in §0.2.
- `models/deepseek41/model.safetensors.index.json` — 1,008
  tensors, 83 shards, `total_size` 1,509,356,449,248.
- `models/deepseek41/reference/model.py`, `engram.py`,
  `kernel.py`, `generate.py` — the reference implementation §8
  checks against. Read in full in this pass.
- `docs/research/deepseek41-counts.md` — the audit trail for
  every number in this document.
- `docs/RESEARCH.md` — Theorems P1–P3 (§3), S1–S2 (§7), and the
  proof bar this document follows.
- `docs/VNPU.md` — FP8/INT8 execution, dequant cache.
- `docs/VRAM-WEIGHTS.md` — vSSD → vRAM → worker weight flow;
  `docs/KV-DESIGN.md` — pooled KV design.
- `src/engine/novel-decoding.ts` — S1 framework
  (`SpeculativeDecoder`, `speculativeSpeedup`,
  `breakevenAcceptance`).
- No V4.1 paper or model card was read in this pass; the CED and 8B/16B
  questions in §11 item 6 depend on reading one.
