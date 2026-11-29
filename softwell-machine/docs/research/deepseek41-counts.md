# DeepSeek-V4.1 counts — audit trail for docs/DEEPSEEK-V41.md

Date: 2026-11-23. Purpose: every parameter/byte/FLOP number in
`docs/DEEPSEEK-V41.md` is arithmetic from the three local sources
below. This note records the inputs and the arithmetic so any number
can be re-derived and checked. Nothing here is measured.

## Sources

- `models/deepseek41/config.json` — dims (see §0.2 of DEEPSEEK-V41.md).
- `models/deepseek41/model.safetensors.index.json` — 1,008 tensors,
  83 shards, `metadata.total_parameters = 754,638,836,864`,
  `metadata.total_size = 1,509,356,449,248`.
- `models/deepseek41/reference/model.py`, `engram.py`, `kernel.py` —
  DeepSeek's own reference implementation (shapes, dtypes, and the
  semantics of every mechanism). No weight values were read, and no
  shard was downloaded — every shape below is derived from the config
  dims + the reference code, then checked against the index.

## Per-tensor shapes (from config dims + reference code)

| Tensor | Shape | Params |
|---|---|---|
| `model.embed_tokens.weight`, `lm_head.weight` | [129280, 5120] | 661,913,600 each |
| `model.engram_tables.{1,14}.weight` | [384006168 / 384016682, 256] | 98,305,579,008 / 98,308,270,592 |
| `model.engram_tables.{1,14}.weight_scale_inv` | [rows, 8] | 3,072,049,344 / 3,072,133,456 |
| `self_attn.q_a_proj` | [1280, 5120] | 6,553,600 |
| `self_attn.q_a_norm` | [1280] | 1,280 |
| `self_attn.q_b_proj` | [32768, 1280] | 41,943,040 |
| `self_attn.kv_proj` | [512, 5120] | 2,621,440 |
| `self_attn.kv_norm` | [512] | 512 |
| `self_attn.o_a_proj` | [8192, 4096] | 33,554,432 |
| `self_attn.o_b_proj` | [5120, 8192] | 41,943,040 |
| `self_attn.sinks` | [64] | 64 |
| `attn_hc.fn` / `ffn_hc.fn` | [24, 20480] | 491,520 each |
| `attn_hc.base` / `ffn_hc.base` | [24] | 24 each |
| `attn_hc.scale` / `ffn_hc.scale` | [3] | 3 each |
| `input_layernorm` / `post_attention_layernorm` | [5120] | 5,120 each |
| `mlp.gate.weight` | [384, 5120] | 1,966,080 |
| `mlp.gate.e_score_correction_bias[_vl]` | [384] | 384 each |
| `mlp.shared_experts.{gate,up}_proj` | [2304, 5120] | 11,796,480 each |
| `mlp.shared_experts.down_proj` | [5120, 2304] | 11,796,480 |
| `mlp.experts.gate_up_proj` | [384, 4608, 5120] | 9,059,696,640 |
| `mlp.experts.down_proj` | [384, 5120, 2304] | 4,529,848,320 |
| `compressor.kv_proj` / `gate_proj` | [512, 5120] | 2,621,440 each |
| `compressor.kv_norm` | [512] | 512 |
| `indexer.q_b_proj` | [4096, 1280] | 5,242,880 |
| `indexer.weights_proj` | [32, 5120] | 163,840 |
| `indexer.k_proj` | [128, 512] | 65,536 |
| `indexer.k_norm` | [128] | 128 |
| `engram.wkv` | [25600, 6144] | 157,286,400 |
| `engram.q_weight` / `k_weight` | [4, 5120] | 20,480 each |
| `model.norm` | [5120] | 5,120 |

Layer counts (counted from the index, not the config prose):
40 backbone layers (0–39); compressor tensors on layers 2, 8, 14,
20 (`kv_proj`/`kv_norm` ×4, `gate_proj` ×3 — layer 20 has ratio 1,
so no gate); indexer tensors on layers 2, 8, 14, 20, 24, 28, 32, 36
(`q_b_proj`/`weights_proj` ×8, `k_proj`/`k_norm` ×4 — only the
kv-source layers own k); engram small tensors on layers 1, 14.
No `mtp.*`, `dspark.*`, or vision tensors exist in the index.

## Totals (recompute)

- Embed + lm_head: 1,323,827,200.
- Engram tables + scales: 196,613,849,600 + 6,144,182,800
  = 202,758,032,400.
- Attention per layer: 126,617,408. ×40 = 5,064,696,320.
- Hyper-connections per layer: 983,094. ×40 = 39,323,760.
- Layer norms: 10,240 × 40 = 409,600.
- MoE per layer: gate 1,966,080 + biases 768 + shared 35,389,440
  + routed 384 × 35,389,440 = 13,589,544,960 → 13,626,900,248.
  ×40 = 545,076,049,920.
- Compressor: 18,352,128. Indexer: 43,516,416.
- Engram small (layers 1, 14): 314,654,720. Final norm: 5,120.
- **Inventory total: 754,638,867,584 params.**
- Metadata `total_parameters`: 754,638,836,864 — exactly **30,720
  less** than the inventory, i.e. both per-layer 384-bias sets
  (2 × 384 × 40). The metadata undercounts by those biases; the
  tensor inventory (the index's own weight map) is authoritative.
- Backbone (non-Engram): 754,638,867,584 − 202,758,032,400
  = **551,880,835,184 ≈ 551.88B**.

## Byte total (recompute — exact match)

Dtype assignment (forced by the byte total; see §0.3 of the main
doc): everything BF16 **except** FP32 {`sinks`, `attn_hc`/`ffn_hc`
`fn`/`base`/`scale`, both gate biases} = 39,357,040 params.
All-BF16 bytes: 754,638,867,584 × 2 = 1,509,277,735,168.
FP32 excess: 39,357,040 × 2 = 78,714,080.
**Total: 1,509,356,449,248 bytes = metadata `total_size` exactly
(diff 0).** That match validates the inventory and the dtype
assignment simultaneously. It forces three conclusions: the
compressor weights are BF16 in the checkpoint (not FP32 as the
reference's runtime comment suggests); `engram weight_scale_inv`
is stored at 2 bytes/param (not E8M0); the experts are BF16
(not FP4 — FP4 is a load-time runtime dtype).

## Engram prime check (independent validation)

Primes drawn in order from `engram_vocab_size − 1 = 15,999,999`,
24 per layer (3 n-gram sizes × 8 heads), never reused, per
`EngramLayout.from_args` in `engram.py`. Recomputed:
layer 1 prime sum = **384,006,168** = config `num_embeddings[0]`;
layer 14 prime sum = **384,016,682** = config `num_embeddings[1]`.
Both match exactly — `num_embeddings` is derived from the prime
layout, not a free parameter. Demo model (vocab 1000, 2 sizes ×
2 heads): primes [1009, 1013, 1019, 1021], sum **4,062**.

## Working set (D1)

- Per layer per token: attention 126,617,408 + hc 983,094 + norms
  10,240 + MoE fixed 37,356,288 + routed 6 × 35,389,440 =
  212,336,640 → **377,303,670**. ×40 = 15,092,146,800.
- Hot: 8,299,036,784 params; bytes BF16-native 16,676,787,648
  (15.53 GiB). Routed: 8,493,465,600 params; bytes BF16
  16,986,931,200 (15.82 GiB).
- **Working set/token: 16,792,502,384 params, 33,663,718,848 B
  BF16-native (31.35 GiB).** Mixed runtime (FP8 attention/shared,
  FP4 routed, FP32 hc/sinks/biases/compressor-ratio>1, BF16
  embed/lm_head/norms): **14,311,793,088 B (13.33 GiB)**.
- 20 layers + embed: 8,207,987,000 ≈ 8.21B. Full stack:
  16,792,502,384 ≈ 16.79B.
- Cold (unchosen experts): 378 × 40 × 35,389,440 params =
  535,088,332,800 → 1,070,176,665,600 B BF16 (996.68 GiB).
- Per expert: 35,389,440 params; BF16 70,778,880 B (67.50 MiB);
  FP8 35,389,440 B; FP4 17,694,720 B + 1,105,920 B scales
  = 18,800,640 B (17.93 MiB).

## FLOPs/token (D1/D2/D4)

- Matmuls (embed excluded — it is a lookup, no matmul):
  attention projections 10.13 GFLOP; MLP 19.98 (routed 16.99,
  shared 2.83, gate 0.16); `lm_head` 1.32; engram `wkv` 0.63;
  hc mixes 0.08; compressor+indexer projections 0.12.
  **Total matmul 32.26 GFLOP.**
- Attention scores: layers 0–1: 2 × 64 × 128 × 2 × 2 × 512
  = 33.55 MFLOP; layers 2–39: 38 × 64 × 640 × 2 × 2 × 512
  = 3,187.67 MFLOP. **Total 3.22 GFLOP.** Dense at S = 1M:
  40 × 64 × 1,048,576 × 2 × 2 × 512 = 5,498 GFLOP.
- Indexer scoring: full layers 2, 8, 14: 3 × (2 × 32 × 524,288
  × 128 + 2 × 32 × 524,288) = 12.98 GFLOP; layer 20:
  8.66 GFLOP; reindex layers 24, 28, 32, 36: 4 × (2 × 32 ×
  16,384 × 128 + 2 × 32 × 16,384) = 0.54 GFLOP.
  **Total at S = 1M: 22.18 GFLOP; at S = 2048: 0.11 GFLOP.**
- Indexer projections 0.087 GFLOP; compressor 0.021 GFLOP.
- **Total: 58.48 GFLOP/token at S = 1M; 36.41 GFLOP/token at
  S = 2048.**

## KV / attention (D2)

- Compressed KV at S = 1M: sources 2, 8, 14: 3 × 524,288 × 512
  elements; source 20: 1,048,576 × 512. Total 1,342,177,280
  elements = **2,684,354,560 B BF16 (2.50 GiB)**; FP4-packed
  (0.5 B/elem + 1 B scale per 16) = 754,974,720 B (0.70 GiB).
- Window rings: 40 × 128 × 512 × 2 B = 5,242,880 B (5.00 MiB).
- Index keys at S = 1M: (3 × 524,288 + 1,048,576) × 128
  = 335,544,320 elements = 671,088,640 B BF16 (0.625 GiB).
- KV read per decode token: (2 × 128 × 512 + 38 × 640 × 512)
  × 2 B = **25,165,824 B BF16 (24.00 MiB)**; FP8 12,582,912 B
  (12.00 MiB). Dense at S = 1M: 40 × 1,048,576 × 512 × 2 B
  = 42,949,672,960 B (40.00 GiB) — a 1,707× cut.
- Modes: window-only [0, 1]; full [2, 8, 14, 20]; reindex
  [24, 28, 32, 36]; reuse [30 layers]. Ratios: 0: [0, 1];
  2: [2–19]; 1: [20–39]; MTP 40–42: 0.

## Engram (D3)

- Lookup bytes/token: 2 layers × 24 rows × 256 × 2 B
  = 24,576 B BF16. `wkv` read/token: 2 × 157,286,400 × 2 B
  = 629,145,600 B (600.00 MiB).
- Tables BF16: 393,227,699,200 B (366.22 GiB); FP8:
  196,613,849,600 B (183.11 GiB). Scale_inv: 12,288,365,600 B
  (11.44 GiB).
- Sharding (both tables): N = 8 → 45.8 GiB/donor BF16;
  N = 16 → 22.9; N = 32 → 11.4 (FP8 halves each).

## DSpark (D5)

- Per stage: attention 126,617,408 + hc 983,094 + norms 10,240
  + MoE (gate 655,360 + biases 256 + shared 35,389,440 + 3
  routed × 35,389,440 = 106,168,320) = 269,824,118. ×3
  = 809,472,354.
- Extras: `main_proj` [5120, 15360] 78,643,200; `main_norm`
  5,120; last-stage norm 5,120; Markov embed+head
  2 × 129,280 × 256 = 66,355,200; confidence proj 5,376.
- **Draft total: 954,322,530 params. δ = 954,322,530 /
  16,792,502,384 = 0.0568.**
- E[T] (K = 5): α = 0.8 → 3.689; α = 0.9 → 4.686; α = 1 → 6.
  S = E[T] / (1 + 5β + 0.0568): α = 0.8 → 3.49× (β = 0),
  1.04× (β = 0.5), 0.62× (β = 0.98).

## Placement (D6)

- Routed matmul share: 16.99 of 32.26 GFLOP (52.7%); serial
  15.27 GFLOP; ceiling at n = 6, zero comm: 32.26 / (15.27 +
  16.99/6) = **1.78×**.
- N_res(C) at V = 64 GiB/donor (hot + C × 40 experts + engram
  tables): C = 8 → 7; C = 32 → 8; C = 64 → 9; C = 128 → 12;
  C = 384 → 22 donors.

## Shards (spot-check input, §8)

- Shard 1: `model.engram_tables.1.weight` only,
  196,611,158,016 B (183.11 GiB). Shard 2: table 14 weight only,
  196,616,541,184 B (183.11 GiB).
- Shard 3 (13,869,362,976 B, 12.92 GiB): `embed_tokens` +
  both `weight_scale_inv` tensors (6,144,098,688 +
  6,144,266,912 B) + layer-0 attention smalls.
- Shard 4 (18,119,393,280 B): layer-0 `experts.gate_up_proj`
  only. Shard 5 (9,391,598,552 B, 8.75 GiB): layer-0
  `experts.down_proj` (9,059,696,640 B) + layer-0/1 smalls.
- Shard 7 (9,727,684,824 B, 9.06 GiB): layer-1
  `experts.down_proj` + layer-1 engram `wkv`/`q_weight`/
  `k_weight` (314,572,800 + 40,960 + 40,960 B) + layer-2
  compressor/indexer smalls.
- Shard 83 (10,458,265,816 B, 9.74 GiB): `lm_head` +
  layer-39 `down_proj` + smalls + `model.norm`.
- One expert's rows: `gate_up` 47,185,920 B; `down`
  23,592,960 B (BF16).

## Demo model counts (§7 of DEEPSEEK-V41.md)

- Per backbone layer: attention 57,444 + hc 49,206 + norms 512
  + MoE (fixed 51,216 + 8 experts × 49,152 = 393,216)
  = 551,594. ×6 = 3,309,564.
- Compressor (L1 ratio 2: 32,832; L3 ratio 1: 16,448):
  49,280. Indexer (L1, L3, L4): 11,296. Engram small (L1):
  165,888. Engram table + scale: 129,984 + 4,062 = 134,046.
  Embed + lm_head: 524,288. Final norm: 256.
- DSpark stage: 551,594. DSpark extras: `main_proj` 131,072 +
  norms 512 + Markov 65,536 + confidence 288 = 197,408.
- **Demo total: 4,943,620 params.**
- Working set/token (main path): hot 1,701,276 + routed
  589,824 = **2,291,100 params (4,582,200 B BF16)**.
- DSpark draft: 749,002 params; δ_demo = 0.3269.
- KV read/decode token: 17,408 B BF16. Compressed KV at
  S = 1024: 196,608 B. Index keys at S = 1024: 49,152 B.
  Engram lookup: 256 B/token. Matmul: 4.58 MFLOP/token.

## Fetch arithmetic (§0.8 of DEEPSEEK-V41.md)

Method: per-tensor byte sizes (shapes above × the §0.3 dtype
assignment) summed per shard from the index weight map. The
sum over all 1,008 tensors reproduces the index `total_size`
exactly (diff 0), so the per-shard totals below are checked,
not estimated.

- Hot-containing shards: the 41 odd shards 3–83. Their total:
  **364.48 GiB (391.4 GB)**. Every one also holds a giant cold
  tensor (one expert `down_proj`, 9,059,696,640 B, or shard 3's
  12,288,365,600 B of `weight_scale_inv`).
- Always-hot tensors: 924 in the D1 hot set (15.53 GiB
  BF16-native, 16.68 GB); 678 in the main-path set (excluding
  the 240 hyper-connection mixing weights and 6 Engram-small
  weights, which ride with their layers); the 2
  `weight_scale_inv` tensors (12,288,365,600 B, 11.44 GiB) ride
  with the tables and are in neither count.
- Range fetch of the full D1 hot set: 41 headers + 924 range
  requests, 15.53 GiB (16.68 GB). Shard fetch of the same: 41
  downloads, 391.4 GB of transfer (~23× the bytes).
- Engram-table shards 1–2: 196,611,158,016 B and
  196,616,541,184 B (183.11 GiB each, ~196.6 GB each).
- Donor storage for the full checkpoint:
  1,509,356,449,248 B = 1,405.70 GiB (1,509.36 GB), splitting as
  cold experts 996.68 GiB + Engram tables 366.22 GiB + table
  scales 11.44 GiB + hot set 15.53 GiB + six-experts-per-layer
  routed slice 15.82 GiB (sums to 1,405.69 GiB; 0.01 GiB is
  rounding).
