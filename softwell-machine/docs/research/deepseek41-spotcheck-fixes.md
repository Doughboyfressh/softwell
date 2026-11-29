# DeepSeek-V4.1 spot-check fixes (workstream 4)

**Date:** 2026-11-23. **Status:** COMPLETE — all four engine
divergences fixed, full spot-check re-run **14/14 pass, 0 fail**
(37m22s), unit tests 22/22, `tsc` clean. **Nothing was pushed or
merged.** Thresholds were never adjusted
(<1e-2 BF16 paths, <1e-4 FP32-only paths, exact for ids/top-k/masks).

This workstream fixes the four real engine divergences found by the
real-weights spot-check
(`docs/research/deepseek41-spotcheck.md`, `test/deepseek41-spotcheck.test.ts`),
plus one test bug the fixes exposed (§4.5). Files touched, and only
these:

- `src/engine/deepseek41.ts` — the four fixes + header-comment
  corrections (§0.1, §0.2(d), §0.3, §0.4.2, `originalSeqLen` field
  doc).
- `src/engine/deepseek41-demo.ts` — demo config `originalSeqLen`
  0 → 65536 (§3 note).
- `test/deepseek41.test.ts` — the `refTopk` serial reference encoded
  the same double-scale bug as the engine (§2).
- `test/deepseek41-spotcheck.test.ts` — stale bug descriptions, the
  hash-ids log line, and the L1 hcPost residual (§4.5).
- `docs/DEEPSEEK-V41.md` §0 only — four small factual corrections (§6).
- This file.

Not touched: `docs/research/deepseek41-spotcheck.md` (the spot-check
workstream's file), any shared file, any other test. No weights
downloaded (the 1.9 GB spot-check weights were already local).
No thresholds changed. Full suite never run — only
`test/deepseek41*.test.ts`.

## 1. hcPost applied the comb matrix transposed

**File + function:** `src/engine/deepseek41.ts`, `hcPost`
(one index swap) + a docstring note recording the reference
semantics.

**Root cause (from the spot-check):** reference `Block.hc_post`
is `post*x + sum(comb.unsqueeze(-1) * residual.unsqueeze(-2),
dim=2)`, i.e. output copy `j` takes `Σ_k comb[k,j] *
residual[k]` (the comb's first index is summed over). The engine
summed over the second index: output copy `c` took `Σ_r
comb[c,r] * residual[r]`.

**Fix:** `comb[c * hc + r]` → `comb[r * hc + c]` in the residual
loop.

**Before → after (max abs diff, tol 1e-4):**

| Layer | Before | After |
|---|---|---|
| L0 | 3.62e-2 | 5.96e-8 |
| L1 | 9.26e-1 | 1.57e-7 |
| L2 | 1.05e-1 | 1.19e-7 |
| L20 | 2.05e-2 | 4.77e-7 |

## 2. Indexer scores uniformly 1/√128 ≈ 0.0884× the reference

**File + function:** `src/engine/deepseek41.ts`, `indexerTopk`
(the extra `1/√indexHeadDim` factor removed from the dot product)
+ docstring correction. The caller (`csa2AttentionRowForward`)
still folds the scale into `headWeights`, exactly once, as the
reference does (`weights_proj(x) * softmax_scale *
n_heads^-0.5`); the reference einsum has no scale.

**Root cause:** the scale was applied twice — once in
`headWeights`, once inside `indexerTopk` (`dot * scale`).
qIdx/keys/headWeights themselves matched at ≤5.5e-6 and top-k
ordering was preserved (uniform positive scale, ReLU homogeneous),
so only magnitudes were wrong.

**Fix:** `Math.max(0, dot * scale)` → `Math.max(0, dot)`; the
now-unused `scale` local is gone.

**Test-side fix:** the unit test's independent serial reference
`refTopk` in `test/deepseek41.test.ts` encoded the same bug
(`dot / Math.sqrt(headDim)` with `headWeights` already scaled).
Fixed the same way, with a comment recording why. The test would
have passed either way (ordering is scale-invariant); the
reference now matches the reference math, not just the engine.

**Before → after (max abs diff, tol 1e-2):** L2 7.85e-1 → 5.36e-7,
L20 5.16e-1 → 1.27e-7. Top-k exact on all 27 rows (unchanged);
candidates exact (unchanged).

## 3. CSA2 attention on ratio>0 layers: RoPE theta + prefill visibility

Two independent causes, two fixes, both in
`src/engine/deepseek41.ts`.

### 3a. RoPE theta

**Functions:** `csa2AttentionRow` (new optional `theta` /
`originalSeqLen` parameters, defaulting to the old ratio-0
behaviour) and `csa2AttentionRowForward` (computes the layer's
frequencies and passes them through).

**Root cause:** the engine rotated the main q, the window KV, and
the output un-rotation with `ropeTheta` (10000) and
`originalSeqLen` 0 for *all* layers. The reference builds one
`freqs_cis` per layer in `Attention.__init__`: ratio>0 layers use
`compress_rope_theta` (160000) + YaRN (`original_seq_len`), ratio-0
layers use plain 10000. The engine already used the compress
frequencies for compressed latents and index keys; only q / window
KV / output were wrong.

**Fix:** in `csa2AttentionRowForward`,
`layerTheta = ratio > 0 ? compressRopeTheta : ropeTheta` and
`layerOrigSeqLen = ratio > 0 ? originalSeqLen : 0`, used for the q
rotation, the window-KV rotation, and the `csa2AttentionRow`
output un-rotation. The DSpark caller (`dsparkForwardSpec`) keeps
the defaults (its attention is ratio 0, plain theta) and the unit
test's direct `csa2AttentionRow` call keeps the defaults, so
neither needed changes.

### 3b. Prefill visibility, off by one group

**Function:** `csa2AttentionRowForward` (indexer-selection block).

**Root cause:** the reference makes a compressed group visible
once the query has passed its *last* token (`(pos+1)//ratio`
groups — `Indexer.forward`'s `compress_lens`). The engine made
it visible at its *first* token (`groupPos <= position`), so in
prefill it attended each group one row early (L2 row 0 `[0]` vs
`[]`, row 2 `[0,1]` vs `[0]`, row 4 `[0,1,2]` vs `[0,1]`).

**Fix:** visible iff `groupPos + ratio - 1 <= position` (both the
`indexKeys` filter and the `visibleIdx` loop). In decode the rule
coincides with the reference's `end_pos // ratio`, and at ratio 1
the two rules coincide, which is why L20 showed only the theta
effect.

### 3c. YaRN config

**Finding:** the shipped inference config
(`deepseek-ai/DeepSeek-V4.1-Flash-1017`, `inference/config.json`,
the config `generate.py` actually runs with) sets
`original_seq_len: 65536` (`rope_factor: 16`), so the reference
DOES apply YaRN for compressed-KV positions. The engine already
supported YaRN (spot-check YaRN check passes at 2.98e-7); the gap
was the config value, not code.

**Fix:** `DEEPSEEK41_DEMO_CONFIG.originalSeqLen` 0 → 65536 in
`src/engine/deepseek41-demo.ts` (its `DEMO_DEEPSEEK41_CONFIG_JSON`
already carried `original_max_position_embeddings: 65536` in
`rope_parameters.compress` and `rope_scaling`; only the
engine-side value was 0). The engine's §0.2(d) and §0.3 comments
were corrected to match (the old claim that the shipped reference
uses plain theta was wrong). The YaRN path is now exercised
end-to-end: the L2/L20 attention checks run ratio>0 layers with
YaRN frequencies on real weights, and the demo tests run the
compress path with YaRN on.

**Before → after (attention rows, max abs diff, tol 1e-2):** L2
6.42 → 1.91e-6 (selections now exact on every row: row 0 `[]` vs
`[]`, row 2 `[0]` vs `[0]`, row 4 `[0,1]` vs `[0,1]`), L20 3.83e-1
→ 2.62e-6 (row 18 was the worst; selections were already identical).
L0 1.19e-6 and L1 1.43e-6 unchanged, as expected (ratio 0).

## 4. Engram hash ids: 0/336 → PCG64, exact

**Files + functions:** `src/engine/deepseek41.ts` — new
`numpySeedSequenceState64`, `NumpyPcg64`,
`numpyHashMultipliers`; `buildEngramLayout` now draws multipliers
from those instead of `mulberry32Local` (deleted — it had no other
users).

**Root cause:** the reference draws multipliers with numpy
`default_rng(10007 * layer_id)` (`engram.py`
`compute_hash_multipliers`): bound `((2^63-1) //
engram_compressed_vocab_size) // 2`, values `* 2 + 1` (odd). The
engine used mulberry32 with a 2^30 bound — a different stream
entirely. Primes already matched exactly.

**Fix — bit-exact transcription of numpy's generator.** Sources:
`numpy/random/bit_generator.pyx` (SeedSequence constants
`INIT_A/MULT_A/INIT_B/MULT_B/MIX_MULT_L/R`, `hashmix`/`mix`,
`mix_entropy`, `generate_state`) and numpy's PCG64
(`pcg_setseq_128_srandom_r` seeding — `state=0; step;
state+=initstate; step` — and the output, which advances the state
and returns XSH-RR of the NEW state: `rotr64(hi^lo, state>>122)`).
`Generator.integers` uses Lemire's method with rejection
(threshold `(-rng) % rng`); `rng <= 2^32` draws buffered uint32s
(low half of each uint64 first, high half cached), larger `rng`
draws uint64s. There is no masked path: powers of two go through
Lemire too (threshold 0, so the rejection loop never fires).

Two transcription traps, both caught by verification against local
numpy 1.26.4 (not by reasoning): (1) PCG64's seeding is the
two-step `setseq` form, not `state=initstate` directly — the naive
form gives the right `inc` but the wrong state trajectory; (2) the
output is XSH-RR of the state *after* the step, not XSL-RR of the
old state.

**Verification of the transcription (scratch, `/tmp/pcg64-check.mjs`,
against local numpy 1.26.4 — all OK):** raw uint64 streams for
seeds 0/7/42/10007/12345/140098; bounded ints across 13
seed/bound combinations (bounds 2, 3, 8, 10, 16, 100, 10^6,
2^31, 2^32, 2^33, 2^62, and the two real/demo multiplier bounds);
final PCG64 `state`/`inc` after 4 draws. Multiplier values
reproduced exactly:

| Layer | Multipliers (×2+1) |
|---|---|
| 1 (real) | 76632096046245, 4839876093313, 35959672319349, 73987337458391 |
| 14 (real) | 67716810739261, 51510806800915, 30921347202721, 82619226485591 |
| 1 (demo) | 1853913003275055, 117088135214507 |

Layer 1 matches the reference ids embedded in the spot-check test
exactly.

**Scale handling / compressed-token map (from the task note):**
neither blocks the hash check. The checkpoint `weight_scale_inv`
is `[N, 8]` (per-32-block) vs the engine's one-scalar-per-row
table — the spot-check's Engram *value* check pre-dequantizes
outside the engine and passes scale 1, which is unchanged by this
fix. The engine still has no compressed-token-map implementation
(documented gap; the test supplies the reference map's output as
history). Neither was changed.

**Before → after (hash ids, exact):** 0/336 → **336/336 match**.
Engine multipliers layer 1 now print identical to the reference
(`[76632096046245, 4839876093313, 35959672319349, 73987337458391]`).

### 4.5 Test bug exposed by the fixes: L1 hcPost residual

While the first full re-run was in flight, L0/L2/L20 hcPost passed
at ~1e-7 but L1 still failed at 9.253e-1 — the *same* value as
before the fix, while the other layers dropped 5–6 orders of
magnitude. That pins the remaining error to something the transpose
fix cannot touch: the test fed the pre-Engram `stream_in` as the
hcPost residual for layer 1, while the reference's
`post_attn_stream` is computed from the post-Engram stream
(`engram_out`) — the same distinction the mHC test already makes
for layer 1 (fixed there in spot-check run 4). Fixed in
`test/deepseek41-spotcheck.test.ts` (residual is `engram_out` for
L1); targeted re-run of the hcPost test then passed all four
layers (L1 1.565e-7). The first full run was killed at that point
(it was ~6 min in and its L1 hcPost outcome was already known)
and the full run restarted — see §5.

## 5. Re-run results

Full spot-check re-run: **14/14 tests pass, 0 fail**, 37m22s
(1795463403 → 1795465645 epoch; reference driver 30.7s; log
`~/workspace/spotcheck-fix-run4.log`). 407 `[spotcheck] PASS`
lines, zero `FAIL` lines. Per-check before → after (max abs diff
unless noted):

| Check | Before | After |
|---|---|---|
| Engram hash ids | 0/336 | **336/336** |
| hcPost L0 / L1 / L2 / L20 | 3.62e-2 / 9.26e-1 / 1.05e-1 / 2.05e-2 | 5.96e-8 / 1.57e-7 / 1.19e-7 / 4.77e-7 |
| Indexer scores L2 / L20 | 7.85e-1 / 5.16e-1 | 5.36e-7 / 1.27e-7 |
| CSA2 attention L0 / L1 / L2 / L20 | 1.19e-6 / 1.43e-6 / 6.42 / 3.83e-1 | 1.19e-6 / 1.43e-6 / 1.91e-6 / 2.62e-6 |
| Chained layer-out L0 / L1 / L2 attn-half | 5.80e-2 / 8.57e-2 / 1.13 | 3.58e-7 / 5.96e-7 / 6.26e-7 |
| YaRN freqs (worst) | 2.98e-7 PASS | 2.76e-7 PASS (pos 7 cos) |
| mHC mixes (worst) | 5.96e-7 PASS | PASS (L20 ffn pre row 19: 1.49e-8) |
| MoE routing | indices exact, ≤3.58e-7 PASS | indices exact, weights/scores PASS (all layers) |
| Per-expert + shared | ≤4.77e-7 PASS | PASS (L2 shared row 6: 1.49e-7) |
| Compressor latents | ≤9.98e-7 PASS | PASS (prefill 3.58e-7, decode 4.17e-7) |
| Indexer top-k / candidates | exact PASS | exact PASS |
| Engram forward (L1) | 2.38e-7 PASS | PASS (row 6: 4.47e-8) |
| lm_head logits | 3.34e-6 PASS | 3.34e-6 PASS (row 6) |

Unit tests: `test/deepseek41.test.ts` + `test/deepseek41-demo.test.ts`
**22/22 pass** (2.8 s, after all fixes). `npx tsc --noEmit` clean.

Two environment notes on the re-runs (both recorded, neither a
code issue): (1) the first full re-run was killed ~6 min in when
the L1 hcPost test bug (§4.5) was diagnosed from its partial log,
and restarted after the fix; (2) a runtime restart then wiped
`/tmp` and killed the second full run ~4 min in, and the restarted
shell had `PYTHONNOUSERSITE=1` set, so the reference driver could
not import torch (torch 2.15.0+cpu lives in the user
site-packages) — the final run used `env -u PYTHONNOUSERSITE`,
restoring the environment the spot-check workstream ran in. The
final run above is a single clean full run from start to finish.

## 6. Design-doc corrections (DEEPSEEK-V41.md §0 only)

Each verified against the files before writing:

- **compress_ratios:** no edit needed in the doc — §0.2 already
  states "1 at layers 20–39". Verified against
  `models/deepseek41/config.json` (ratio 1 at layers 20–39,
  twenty entries). The "1×18" error lived in the engine's §0.1
  comment (`src/engine/deepseek41.ts`), fixed to "1x20" there.
- **YaRN (§0.2 CSA2 bullet):** added that YaRN applies — the
  shipped inference config sets `original_seq_len: 65536`
  (`rope_factor: 16`), so `precompute_freqs_cis` applies YaRN for
  compressed-KV positions; the obliterated repo's `config.json`
  carries the same 65536 as
  `rope_parameters.compress.original_max_position_embeddings`.
- **§0.3 BF16 count:** `754,599,509,824` → `754,599,510,544`
  (both the split line and the byte equation). Verified:
  `(1,509,356,449,248 − 39,357,040 × 4) / 2 = 754,599,510,544`,
  and `754,599,510,544 + 39,357,040 = 754,638,867,584` (the
  §0.3 table total, unchanged) — the old value was 720 short and
  the byte equation was 1,440 bytes short of the index's
  `metadata.total_size`, despite the "exactly, to the byte" claim.
- **Engram tables BF16, not FP8 (§0.3 item 2):** added that the
  tables themselves are BF16 `[N, 256]`, verified from the
  checkpoint headers (mini-file `engram.safetensors`:
  `model.engram_tables.1.weight` BF16 `[168, 256]`,
  `weight_scale_inv` BF16 `[168, 8]`), while the reference's
  in-memory `ParallelEngramEmbedding` assumes FP8 rows + E8M0
  scales. The rest of item 2 (compressor BF16, scales 2-byte,
  experts BF16) was already correct.

## 7. What could not be fixed / remains

- Nothing among the four bugs remains unfixed: all six
  previously-FAILING checks pass, and every previously-passing
  check still passes. The compressed-token map is still a documented
  gap (identity in the engine; the spot-check feeds the reference
  map's output) — out of scope for this workstream by design.
- The per-row Engram scale (`weight_scale_inv` `[N, 8]`) is still
  represented in the engine as one scalar per row (demo form);
  the spot-check pre-dequantizes outside the engine. Not changed:
  it does not block any check.
