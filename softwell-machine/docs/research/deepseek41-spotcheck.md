# DeepSeek-V4.1 real-weights spot-check (workstream 3)

**Date:** 2026-11-23. **Status:** complete — all checks run, 5 engine
divergences found (all root-caused), everything else passes at
~1e-6–1e-7. **Nothing was pushed or merged.** The test file is
`test/deepseek41-spotcheck.test.ts`; the reference driver it embeds
runs DeepSeek's own `models/deepseek41/reference/model.py`,
`engram.py` (with `kernel.py` stubbed in pure torch, quantization
disabled — see §1). The engine (`src/engine/deepseek41.ts`) was
**never edited**; every divergence below is a finding about it, not
something fixed in place.

**Bottom line.** The engine reproduces the reference math essentially
exactly on every path that does not touch (a) Engram hashing,
(b) the indexer scale, (c) the `hcPost` comb orientation, or
(d) the RoPE frequencies of ratio>0 layers. Those four are real,
measured divergences with identified mechanisms (§5). Everything
else — router, experts, compressor, Engram values, mHC mixes, YaRN
frequencies, lm_head, ratio-0 attention — matches at 1e-6 or better.

## 1. Approach

**Per-tensor HTTP Range fetch; no whole shard downloaded.** The
target repo's always-hot tensors (678 of them) span 41 of the 83
shards, so whole-shard download cannot isolate the hot set — and no
full checkpoint fits this host anyway (112 GB free; the repo is
1,509 GB; the two Engram shards are ~197 GB each). Every tensor was
fetched as a byte range against the shard header (fetched first, a
few KB), and assembled into mini-safetensors files under
`models/deepseek41/spotcheck/` (same tensor names; fused expert
tensors keep only experts 0–2 as `[3, 4608, 5120]` /
`[3, 5120, 2304]`; `embed_tokens` / `lm_head` keep only the 7
test-token rows as `[7, 5120]` in prompt order), plus a
`spotcheck/config.json` (copy of the real config) and a
`spotcheck/manifest.json` (tensor → file, source shard, source byte
range, shape, dtype, bytes). The repo's own loader
(`src/model/loader.ts`) loads the mini files.

**Downloaded: 2,034,019,296 bytes (2.034 GB), 110 tensors** — under
the ~20 GB program budget and the design doc §8 15 GB budget (the
§8 base protocol was ~1.2 GB; this run fetched more: full attention
smalls for layers 0/1/2/20, full gate_up/down rows for experts 0–2
in layers 0/1, and the layer-2/20 extras). Phases: phase 1
1,715,117,744 B (layers 0/1/2/20 attention + MoE smalls, embed,
lm_head); phase 1b 244,078,040 B (layer-20 attention smalls, norms,
mHC); phase 1c 74,731,736 B (layer-2 norms, mHC, shared experts);
phase 1d 3,072 B (layer-20 router biases); phase 2 88,704 B (168
Engram table-1 rows + matching scale rows). By source shard:
1: 86,016 B; 3: 257,244,544 B; 4: 141,557,760 B; 5: 402,680,792 B;
6: 141,557,760 B; 7: 738,767,064 B; 9: 74,731,736 B; 43: 273,358,848 B;
45: 3,952,856 B; 83: 81,920 B. (Manifest quirk, data unaffected:
`model.norm.weight`'s `file` field is null; the tensor is present in
`head.safetensors`.)

**Bring-up order implied by the shard choice.** Shard 3 first
(embed rows, layer-0 attention smalls, Engram scale rows); then
shards 4/5 (layer-0 experts 0–2 rows + layer-0/1 smalls); then
shards 6/7 (layer-1 experts 0–2 rows, layer-1 Engram `wkv`, layer-2
compressor/indexer smalls); then shard 9 (layer-2 norms/mHC/shared);
then shard 43 (layer-20 attention + gate) and shard 45 (layer-20
norms/mHC); then shard 83 (lm_head rows, final norm); Engram table-1
rows from shard 1 on demand, a few hundred bytes at a time. No step
in this order needs a whole shard.

**Reference run.** The test embeds a Python driver that runs the
REAL reference modules (`Attention`, `Compressor`, `Indexer`,
`Gate`, `Expert`, `RMSNorm`, `Block.hc_mixes/hc_pre/hc_post`,
`Engram`, `precompute_freqs_cis`, `select_candidate_blocks`) in
torch on CPU, with quantization disabled: the reference runtime
quantizes (FP8 weights, FP4 experts, tilelang kernels) while the
engine is an FP32 path by design (engine §0.4.1), so the comparison
target is the reference math. The `kernel.py` stub transcribes
`sparse_attn` / `hc_split_sinkhorn` in pure torch and makes
`act_quant` / `fp4_act_quant` identity; `fp8_gemm` / `fp4_gemm`
raise if reached (never reached — all weights assigned FP32). The
full `Block` / `MoE` / `Engram` modules are not instantiated (Block
would allocate all 384 experts; Engram the full 384M-row table);
the driver composes the real submodules following `Block.forward`
line by line, and the MoE sum mirrors `MoE.forward` using the real
`Gate` / `Expert` modules. Comparisons use reference intermediates
as inputs per sub-block (fault isolation); the chained layer-out is
a secondary integration check that feeds the engine's own outputs
forward.

**Fixed inputs.** Prompt `"The capital of France is Paris."` →
token ids `[671, 6102, 294, 8760, 344, 11111, 16]` (7 tokens, S=7;
compressor ratio 2 → 3 complete groups + 1 remainder token, which
exercises the partial-group path; a decode-step compressor check
replays position 6's normed vector at position 7). Compressed ids
(reference map): `[237, 5095, 251, 7208, 242, 9055, 16]`; compressed
pad id 2. Layer 20 runs on a fixed synthetic input
(`torch.manual_seed(1234)`, randn × 0.1, `[1,20,5120]`) since no
chained state reaches layer 20 with only layers 0–2 local.
Engine config: real dims (hidden 5120, 40 layers, 64 heads,
head_dim 512, rope 64, q_lora 1280, o_groups 8, o_lora 1024,
384 experts top-6, `originalSeqLen` 65536 — see §6c), framed
against the shipped **single 40-layer decoder-only stack** (each
Block = attention + MoE + mHC, all 40 every token); nothing is
presented as CED prefill/decode accounting.

**Thresholds (set before the run, never adjusted after seeing
numbers).** Max abs diff < 1e-2 for BF16-weight paths, < 1e-4 for
FP32-only paths; hash ids / top-k ids / candidate masks require
exact equality. A FAIL is a finding, not a reason to re-run.

**Runs.** The test file evolved as test bugs were found (never the
engine): run 1 (full, 32m24s) surfaced them; run 2 (full, 34m32s,
7 pass / 6 fail) fixed the chain init and the layer-20 router load;
run 3 (targeted: mHC, hcPost, indexer, attention, chain, 21m54s)
added the hcPost check and per-layer failure collection; run 4
(mHC only, 21.7s) fixed the layer-1 mix input. Numbers below cite
their run. The reference driver itself takes ~12–34 s per run.

## 2. Results

| Check | Layers / rows | Threshold | Worst max (mean) | Verdict |
|---|---|---|---|---|
| Tokenizer ids + index semantics (§0.2a/b) + DSpark hunt | — | exact | ids exact; compressor on [2,8,14,20], indexer on [2,8,14,20,24,28,32,36]; 0 mtp/dspark/markov/confidence/vision tensors | **PASS** |
| Engram hash ids vs `engram.py` | 7 pos × 2 layers × 24 | exact | **0/336 match** | **FAIL** (§5.1) |
| YaRN freqs vs `precompute_freqs_cis` | pos 0–7, dim 64 | 1e-4 | 2.98e-7 (1.7e-8) | **PASS** |
| mHC mixes vs `Block.hc_mixes` | 0,1,2 (7 rows), 20 (20 rows); attn pre/post/comb + ffn pre/post/comb | 1e-4 | 5.96e-7 (1.4e-7) | **PASS** (run 4) |
| hcPost vs `Block.hc_post` | 0,1,2 (7 rows), 20 (20 rows) | 1e-4 | L0 3.62e-2, L1 9.26e-1, L2 1.05e-1, L20 2.05e-2 | **FAIL** (§5.3) |
| MoE routing (indices exact; weights, scores) | 0,1,2 (7 rows), 20 (20 rows) | 1e-2 | weights 7.45e-8, scores 3.58e-7 | **PASS** |
| Per-expert outputs (experts 0–2) + shared | 0,1 (7 rows), shared L2 | 1e-2 | 4.77e-7 (3.1e-8) | **PASS** |
| Compressor latents | L2 prefill (3 groups) + decode step; L20 ratio 1 (20 latents) | 1e-2 | 9.98e-7 (1.8e-7) | **PASS** |
| Indexer scores | L2 (7 rows × 3 groups), L20 (20 rows × 20 groups) | 1e-2 | L2 7.85e-1, L20 5.16e-1 | **FAIL** (§5.2) |
| Indexer top-k (visible groups only) | L2 (7 rows), L20 (20 rows) | exact | identical | **PASS** |
| Candidate blocks | L20 row 19, config topk 2048 + unit topk 1, 2 | exact | identical (incl. the dropping masks) | **PASS** |
| CSA2 attention rows | L0, L1 (7 rows) | 1e-2 | L0 1.19e-6, L1 1.43e-6 | **PASS** |
| CSA2 attention rows | L2 (7 rows) | 1e-2 | **6.42 (5.62e-1)** | **FAIL** (§5.4) |
| CSA2 attention rows | L20 (20 rows) | 1e-2 | **3.83e-1 (8.10e-2)** | **FAIL** (§5.4) |
| Engram forward (layer 1, reference hash ids) | 7 rows | 1e-2 | 2.38e-7 (5.3e-9) | **PASS** |
| lm_head logit rows (7×7 sub-matrix) | 7 rows | 1e-2 | 3.34e-6 (1.5e-6) | **PASS** |
| Restricted chained layer-out | L0, L1 full; L2 attention half | 1e-2 | L0 5.80e-2, L1 8.57e-2, L2 1.13 | **FAIL** (§5.3/§5.4) |

Per-check detail (worst max over rows; all means are ≤ the
corresponding max and are at most ~1/3 of it except where noted):

- **YaRN:** yarn cos worst 2.98e-7, yarn sin 2.38e-7, plain cos
  1.19e-7, plain sin 1.64e-7 (positions 0–7, dim 64).
- **mHC mixes:** L0 attn pre 1.04e-7 / post 3.73e-8 / comb
  1.19e-7, ffn pre 8.94e-8 / post 1.04e-7 / comb 5.96e-7; L1 attn
  pre 1.19e-7 / post 7.45e-8 / comb 1.19e-7, ffn pre 1.79e-7 /
  post 1.19e-7 / comb 4.17e-7; L2 attn pre 1.79e-7 / post 5.96e-8 /
  comb 1.79e-7, ffn pre 1.19e-7 (ffn post/comb not dumped for L2);
  L20 attn pre 2.98e-7 / post 3.58e-7 / comb 3.58e-7, ffn pre
  5.96e-8.
- **Routing:** indices exact on every row of every layer; weights
  worst 7.45e-8 (L20), scores worst 3.58e-7 (L20).
- **Experts:** L0 e0 8.94e-8, e1 1.04e-7, e2 1.19e-7, shared
  4.77e-7; L1 e0 1.12e-7, e1 6.80e-8, e2 5.59e-8, shared 1.71e-7;
  L2 shared 1.49e-7. No prompt token routes to experts 0–2 in any
  layer, so the per-expert outputs were checked in isolation on the
  real FFN input rows (weight 1), and the full MoE sum only as the
  restricted sum (shared + experts 0–2) on both sides.
- **Compressor:** L2 prefill latents 3.58e-7 (state correctly
  buffers the 1 remainder token, `filled` = 1); L2 decode latent
  4.17e-7 (`filled` returns to 0); L20 ratio-1 latents 9.98e-7.
- **Indexer scores:** L2 worst 7.85e-1 (mean 3.80e-1), L20 worst
  5.16e-1 (mean 1.28e-1). See §5.2 — the engine's scores are a
  uniform 1/√128 ≈ 0.0884× the reference.
- **Indexer top-k:** exact on all 7 (L2) + 20 (L20) rows over the
  visible groups (a group is visible once the query has passed its
  last token). Reference top-k values are cache positions
  (group + 7 for L2, + 20 for L20); `-1` = not yet visible.
- **Candidates:** L20 row 19, config topk 2048: all 20 kept
  (exact). Unit check with the real `select_candidate_blocks` at
  small topk on the same scores: topk 1 keeps only the pinned
  newest block (positions 16–19); topk 2 keeps blocks 0 and 2
  (0–7, 16–19) and drops block 1 (8–15) — exact in both cases.
  (At small S the config-faithful mask is trivially all-true; the
  dropping logic is only observable at small topk, which is what
  the unit check exercises.)
- **Attention L2, per row** (engine selection vs reference):
  row 0 `[0]` vs `[]` (diff 6.42); row 1 `[0]` vs `[0]` (0.071);
  row 2 `[0,1]` vs `[0]` (2.58); row 3 `[0,1]` vs `[0,1]` (0.253);
  row 4 `[0,1,2]` vs `[0,1]` (1.72); row 5 `[0,1,2]` vs `[0,1,2]`
  (0.568); row 6 `[0,1,2]` vs `[0,1,2]` (0.778). See §5.4.
- **Attention L20, per row:** selection identical on all 20 rows;
  diff grows with position — row 0: 2.38e-6, row 1: 3.95e-2,
  row 2: 8.58e-2, row 5: 1.66e-1, row 10: 2.15e-1, row 18:
  3.83e-1 (worst), row 19: 3.21e-1. See §5.4.
- **Engram forward:** worst 2.38e-7 over the 7 rows (reference
  hash ids fed to both sides; see §4).
- **lm_head:** worst 3.34e-6 (row 6); rows 0–5 are 1.19e-6–2.27e-6.
  This is the 7×7 sub-matrix (7 test-token lm_head rows × the
  layer-2 post-attention, hc-meaned, final-normed state), not a
  next-token prediction.

## 3. DSpark weights hunt

**DSpark weights do not exist in this BF16 repo, and DSpark
acceptance on real weights is unmeasurable from weights alone.**
The obliterated index (1008 tensors, layers 0–39 only) contains
zero tensors matching `mtp.*`, `dspark*`, `markov*`,
`confidence*`, or `vision*`. The base repo
(`deepseek-ai/DeepSeek-V4.1-Flash-1017`, 96,085 tensors, 48 shards,
listed via the HF API — no weights downloaded) has `mtp.*` =
2,401 tensors (stages `mtp.0/1/2`), `markov` = 2
(`mtp.2.markov_head.embed.weight`,
`mtp.2.markov_head.head.weight`), `confidence` = 1
(`mtp.2.confidence_head.proj.weight`), `vision.*` = 259; zero
tensors literally named `*dspark*` anywhere (DSpark is the code
name; the checkpoint namespace is `mtp.*`). So DSpark weights live
only in the base checkpoint (FP8/FP4, a different artifact), not in
this BF16 repo.

## 4. Engram range-fetch result

**Works.** Shard 1 (196,611,158,160 B, the single tensor
`model.engram_tables.1.weight` BF16 `[384006168, 256]`) was never
downloaded whole. The header (8-byte length + JSON) was fetched by
Range, then 168 distinct layer-1 table rows were fetched as
512 B ranges (168 × 512 = 86,016 B) plus the matching
`weight_scale_inv` rows from shard 3 (168 × 16 B = 2,688 B) —
88,704 B total for the Engram check. The 168 rows are exactly the
rows the reference's hash ids touch for the 7 prompt tokens
(2 layers × 24 cols × 7 positions, deduplicated). The lookup math
(gate, wkv, q/k weights) matches at 2.38e-7 **when the reference's
hash ids are fed to both sides** — because the hash ids themselves
diverge (§5.1), so the value check isolates the wkv/gate math from
the hashing.

Two format facts the engine does not natively represent (both
worked around in the check, both worth knowing for the design):
- The checkpoint's `weight_scale_inv` is `[N, 8]` — one scale per
  32-element block of each 256-wide row — while the engine's
  `Deepseek41EngramTable` holds one scalar scale per row (demo
  form). The check pre-dequantizes outside the engine
  (row.reshape(8,32) × scale_inv, FP32) and passes scale = 1.
  The reference dequantizes by multiplying by the stored scale
  (`convert.py` passes `weight_scale_inv` through as `.scale`
  unchanged); the reference's `.to(bfloat16)` rounding after
  dequant is skipped on both sides (FP32 path).
- The engine has no compressed-token-map implementation; the test
  supplies the reference map's output (compressed ids) as history.
  The map itself was built by running the real `engram.py`
  (`build_compressed_token_map`, 99,092 classes) over the repo
  tokenizer — `transformers` is not installed here, so a
  `tokenizers`-library shim stood in for the HF tokenizer object.

## 5. Findings (engine divergences)

All five are measured, root-caused, and reproduced by the test
file. None is a test artifact: each was isolated with reference
intermediates as inputs, and each has a discrete signature (exact
ids, a constant factor, a transpose, a per-row selection pattern)
that a numeric tolerance issue cannot produce.

### 5.1 Engram hash ids: 0/336 match (multipliers)

The primes match exactly (engine `buildEngramLayout` prime search
= reference; first primes `[16000057, 16000079, 16000081, …]`).
The multipliers differ completely: reference (numpy
`default_rng(10007*layer_id)`, bound
~(2^63−1//99092)//2) layer 1
`[76632096046245, 4839876093313, 35959672319349, 73987337458391]`;
engine (mulberry32, bound 2^30) layer 1
`['1166097809', '992833989', '1101310387', '853321641']`.
The engine's Engram lookup therefore reads different table rows
than the reference for the same tokens (documented engine
divergence §0.4.2). Consequence: the Engram *value* check feeds
the reference's hash ids to both sides (§4); an end-to-end Engram
check with engine-computed ids would read the wrong rows.

### 5.2 Indexer scores are 11.31× too small (extra scale)

The engine's `indexerTopk` multiplies each dot product by
`1/√indexHeadDim` before the ReLU, and the caller (row function)
*also* folds `1/√indexHeadDim` into `headWeights` — so the scale
is applied twice. The reference applies it once (in the weights
only; the einsum has no scale). Measured: engine scores are a
uniform `1/√128 ≈ 0.0884×` the reference (L2 row 0:
`[-0.0298, -0.0469, -0.0596]` vs `[-0.3375, -0.5309, -0.6738]`;
ratio 11.32 on every group; qIdx/headWeights/keys themselves match
at ≤5.5e-6). Worst: L2 7.85e-1, L20 5.16e-1. Because the scaling
is uniform and positive, ReLU is homogeneous and **the top-k
ordering — and therefore the selection — is preserved**: top-k is
exact on all 27 rows, and the candidate masks are exact. Only the
magnitudes are wrong. The engine's own docstring for `indexerTopk`
says "relu(q.k), weighted by weights_proj …" with no dot scale —
the code contradicts its docstring.

### 5.3 `hcPost` applies the comb matrix transposed

The reference's `hc_post` sums over the comb's first index:
output copy `j` takes `Σ_k comb[k,j] * residual[k]`. The
engine's `hcPost` sums over the second: output copy `c` takes
`Σ_r comb[c,r] * residual[r]`. Verified with a minimal
non-symmetric comb (`[[1,2],[3,4]]`): the reference gives copy 0
`[10, 60]`, copy 1 `[20, 80]` (column semantics); the engine's
form would give `[10, 40]`, `[30, 80]` (row semantics). The comb
tensor itself matches exactly (mHC mixes pass at ≤5.96e-7); only
its consumption in `hcPost` differs. Measured on real data:
L0 3.62e-2, L1 9.26e-1, L2 1.05e-1, L20 2.05e-2 (tol 1e-4).
Downstream: the next sub-block's ffn pre-mix diverges by 4.3e-3
on L0 row 0, and the chained layer-out by 5.80e-2 (L0),
8.57e-2 (L1), 1.13 (L2 attention half).

### 5.4 Ratio>0 attention: RoPE theta + prefill visibility

Two independent divergences, separated by the per-row data:

**(a) RoPE theta.** `csa2AttentionRowForward` (and
`csa2AttentionRow`) rotate the main q, the window KV, and the
output with `cfg.ropeTheta` (10000) and `originalSeqLen`
hardcoded 0, for *all* layers. The reference uses the layer's
own frequencies for everything: ratio>0 layers use theta 160000
+ YaRN (original_seq_len 65536); ratio-0 layers use 10000 plain.
The engine *does* use compress theta + YaRN for compressed
latents and index keys. Isolated by layer 20 (ratio 1, where
visibility agrees — see (b)): selection identical on all 20
rows, yet the output diff grows with position from 2.38e-6 at
row 0 (RoPE is the identity at position 0 for both thetas) to
3.83e-1 at row 18 — the phase error accumulating with position.
Ratio-0 layers are unaffected (L0 1.19e-6, L1 1.43e-6).

**(b) Prefill visibility, off by one group.** The reference makes
a compressed group visible once the query has passed its *last*
token (`(pos+1)//ratio` groups). The engine makes it visible at
its *first* token (`groupPos <= position`). So in prefill the
engine attends each group one row early: L2 row 0 selects `[0]`
vs the reference's `[]`, row 2 selects `[0,1]` vs `[0]`, row 4
selects `[0,1,2]` vs `[0,1]`; rows 1, 3, 5, 6 agree. The
early rows carry the largest diffs (row 0: 6.42 — the extra
group dominates a row that otherwise has almost nothing to
attend). In decode both agree (a group becomes visible when it
completes). At ratio 1 the two rules coincide, which is why L20
shows only the theta effect.

Combined L2 effect: worst 6.42, mean 0.562. The theta-only rows
(1, 3, 5, 6) still differ by 0.071–0.778.

### 5.5 Chained layer-out inherits (a) and (b) — and hcPost

With the chain's own outputs fed forward, L0 diverges by 5.80e-2
(hcPost transpose only — L0 has no theta/visibility issue),
L1 by 8.57e-2 (hcPost + the Engram-fed stream), and the L2
attention half by 1.13 (hcPost + theta + visibility compounding).
The chain is an integration check; the isolated checks above
attribute each contribution.

## 6. Semantic resolutions (engine §0.2)

Verified against the files; the engine's claims are checked
where the spot-check touches them.

**(a) `compress_ratios` — AGREES, with a correction to the
numbers.** Programmatic index check (all 40 layers): compressor
tensors exist exactly on `kv_source` layers `[2, 8, 14, 20]`;
indexer tensors exactly on `index_source` layers
`[2, 8, 14, 20, 24, 28, 32, 36]`; ratio>0 non-source layers own
neither; ratio-0 layers own neither. So 0 = sliding only,
1 = plain projection, 2 = softmax-gated pooling, and only
kv_source layers own a Compressor — as claimed. **Correction:**
the real `compress_ratios` are `[0, 0, 2×18 (layers 2–19),
1×20 (layers 20–39), 0×3 (DSpark stages 40–42)]` — ratio 1 spans
layers 20–39, not 20–37. The design doc's "1×18" is short by two
(layers 38, 39 are ratio 1, not 0); the files win. The test's
config initially had the same short count and was corrected.

**(b) Encoder→decoder KV sharing — AGREES (as a no-split).**
There is no encoder/decoder split in the shipped model:
"encoder"/"decoder" appear nowhere in `reference/model.py`,
`Transformer.forward` runs all 40 `Block` layers on every token,
and the index contains zero `*decoder*` / `*encoder*` /
`*cross*` tensors. KV sharing is a single 40-layer stack: the
kv_source layers write the shared compressed-KV cache and later
ratio>0 layers read it, with no separate projection. The
8B/16B active-param pair from the brief does not reproduce under
any 20+20 assignment; the results here are framed against the
single-stack schedule, not CED prefill/decode accounting.

**(c) YaRN — DISAGREES with §0.2(d) as stated.** The engine
claims YaRN is not applied by the reference (originalSeqLen
defaults to 0). But the reference's shipped inference config
(`deepseek-ai/DeepSeek-V4.1-Flash-1017`, `inference/config.json`,
the config `generate.py` actually runs with) sets
`original_seq_len: 65536` (with `rope_factor: 16`), so
`precompute_freqs_cis` **does** apply YaRN for compressed-KV
positions (layers with compress_ratio > 0 use theta 160000 +
YaRN). The engine's code supports YaRN when `originalSeqLen >
0` — and the YaRN check passes at 2.98e-7 — so the fix is the
config value, not code. The obliterated repo has no `inference/`
dir; its HF `config.json` has no top-level `original_seq_len`,
but `rope_parameters.compress.original_max_position_embeddings`
= 65536 with factor 16 — consistent.

**Fused `gate_up_proj` split (assumption, not a finding).**
The engine/harness split the fused `gate_up_proj` as first 2304
rows = gate (w1), next 2304 = up (w3) — the standard HF
convention. The engine-vs-reference comparison uses the same
split on both sides, so it cannot detect a swapped split.

**Design-doc §0.3 arithmetic (observed).** The doc's printed
BF16 param count (754,599,509,824) is 720 off the value that
reproduces `total_size` exactly (754,599,510,544); and its
"tables FP8" byte accounting conflicts with the measured BF16
table dtype — both resolved in favor of the file headers
(Engram tables are BF16 `[N, 256]`, not FP8; experts are stored
BF16, not FP4 — FP8/FP4 are load-time runtime precisions).

## 7. What could not be checked, and why

- **Full MoE sum / full layer-out.** Only experts 0–2 per layer
  were fetched (their gate_up rows from shards 4/6, down rows
  from shards 5/7). No prompt token routes to experts 0–2 in
  layers 0/1/2, so the MoE sum is only comparable as the
  restricted sum (shared + experts 0–2) on both sides; per-expert
  outputs are checked in isolation. Experts 3–383 per layer were
  not synthesized.
- **Layer 2 routed experts.** Not fetched (gate_up lives in the
  18.1 GB shard 8; only the shared expert was fetched for L2).
- **Layer 20 MoE.** No routed/shared experts fetched for layer
  20 (attention / compressor / indexer / routing / candidates /
  mHC only).
- **Layers 3–19, 21–39.** No weights fetched; nothing is known
  about them from this run beyond the index-level facts in §6a.
- **Layer-14 Engram table.** Only table 1 (layer 1) rows were
  fetched; table 14 (shard 2, ~197 GB) was touched only via its
  header.
- **DSpark.** No weights in this repo (§3); acceptance on real
  weights is unmeasurable from weights alone.
- **Perplexity / acceptance / skew / tok/s.** Not measured; the
  coordinator synthesizes projections from this report, the
  design doc, and `deepseek41-bench.json`. No projections are
  invented here.
- **Decode-step attention.** The attention checks are prefill
  rows; the decode path (single-row, ring window) was exercised
  only through the compressor decode step, not through a full
  decode attention row.

## 8. Test-file notes

- The test skips cleanly when the spotcheck weights are absent
  (`t.skip("DeepSeek-V4.1 spot-check weights not present —
  skipping")`); the tokenizer/index/hash checks that need no
  weights run always. It never runs the full suite (only this
  file, plus the targeted subsets above).
- Test bugs found and fixed during the runs (engine untouched):
  the chain initialized only hc copy 0 instead of repeating the
  embedding in all 4 copies (run 1 chain diff 0.537 → run 2/3
  0.058); layer-20 routing loaded shared experts that were never
  fetched; the mHC ffn mixes initially used an engine-rebuilt
  post-attention stream (which conflated hcMixes with the hcPost
  divergence) and the layer-1 attn mixes initially used the
  pre-Engram stream — both now use the reference's dumped streams;
  the `compressRatios` literal was short by two (layers 38, 39).
- Runtime: full suite 32–35 min (reference driver ~12–34 s; the
  rest is the engine's scalar-JS matmuls on 7.7 GB RAM, shared
  with other agents). Targeted subsets: mHC 22 s, hcPost <1 s.
- The embedded reference driver + stubs + hash data live inside
  the test file, so the check is self-contained; the scratch
  copies are under `~/workspace/deepseek41-spotcheck-scratch/`
  (driver, stubs, hash ids, base inference config, last
  reference output) and the run logs under
  `~/workspace/deepseek41-spotcheck-run{2,3,4}.log`.

## 9. Appendix: tensor inventory

110 tensors in `models/deepseek41/spotcheck/` (2,034,019,296 B):
layers 0/1/2/20 hold 24 / 27 / 29 / 25 tensors; non-layer
tensors are `lm_head.weight`, `model.embed_tokens.weight`,
`model.engram_tables.1.weight`,
`model.engram_tables.1.weight_scale_inv`, `model.norm.weight`.
Per mini file: `embed` 71,680 B; `head` 71,680 B (+
`model.norm.weight` 10,240 B); `engram` 88,704 B;
`layer0-attn` 257,170,176 B; `layer0-gateup` 141,557,760 B;
`layer0-rest` 145,510,616 B; `layer1-attn` 257,170,176 B;
`layer1-gateup` 141,557,760 B; `layer1-rest` 460,165,336 B;
`layer2-csa2` 278,601,728 B; `layer2-rest` 74,731,736 B;
`layer20-attn` 244,078,040 B; `layer20-csa2` 33,230,592 B;
`layer20-gate` 3,072 B. Full per-tensor provenance (source shard
+ byte range) is in `models/deepseek41/spotcheck/manifest.json`.
