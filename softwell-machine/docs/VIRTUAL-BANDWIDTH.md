# softwell Virtual Bandwidth: Doing Less Fetching per Token

**Status:** design, 2026-11-23. Theorems V1–V11 are stated and proved
to the same bar as `docs/RESEARCH.md` (statement, assumptions
labelled, proof, measured check where one exists) and
`docs/DEEPSEEK-V41.md` (D1–D6). **Most of this document is
unmeasured** — the reuse protocol that would measure the router's
skew (§0.7b of DEEPSEEK-V41.md) has not run on real weights, no
real expert-choice trace exists, and every number below is either
arithmetic from D1, a labelled projection, or a labelled conjecture —
**except the rank-1 mechanism (V4+V7)**, whose demo-model
measurement now exists: first in the CED trace bench
(`scripts/bench-expert-cache.ts`, 2026-11-23), then in the served
path (Program C, §15, 2026-11-29). **Nothing else is built here** —
this document is the deliverable; no source file is touched.

**Scope.** The virtual-bandwidth program for DeepSeek-V4.1
(OBLITERATUS/DeepSeek-V4.1-Flash-1017-obliterated, decoder-only
40-layer stack, D1). The question is not how to add physical
bandwidth — the machine stays 100% virtual, no physical GPU
backend — but how to move fewer bytes per token across the slow
boundary, so that the *effective* bandwidth exceeds the physical
bandwidth. The governing principle is RESEARCH.md §1: the machine
wins only by doing less work per token. This document is the
bytes-per-token half of that principle.

**How to read the numbers.** Every byte count is arithmetic from
D1 (Corollary D1.1, D1.3) and D2/D3/D6, or is derived from those
counts with the derivation shown. Where a number depends on
something unmeasured (router skew, weight-byte entropy, predictor
accuracy), it is stated parametrically and evaluated only at the
worst case (which is arithmetic) or as a labelled CONJECTURE. No
number in this document is a measurement except where it cites one
by file.

**Notation.** As in RESEARCH.md and DEEPSEEK-V41.md: $P$ =
parameter count, $b$ = bits per parameter, $S$ = context length,
$L$ = layers, $B$ = batch size (number of concurrent sequences).
Additionally: $E = 384$ (routed experts per MoE layer), $k = 6$
(experts per token per layer), $L_m = 40$ (backbone layers).
"Bytes per token" means bytes that must cross a memory boundary
per generated token — and this document is careful about *which*
boundary, because that distinction is the whole subject.

---

## 0. Setup: two boundaries, one fraction

### 0.1 The two levels

A decode step touches weights in two different places, and the
two places have different bandwidths. Conflating them is the
error this document exists to prevent.

- **Level 0 (fast): the compute donor's local memory.** The
  weights the donor reads to execute the forward: the always-hot
  set (pinned), the resident expert cache, the KV. Every touched
  byte is read here once per token. Bandwidth $B_0$ (aggregate
  across the pool's compute donors). This is the boundary
  Theorem P2 / Corollary D1.2 is about.
- **Level 1 (slow): everything else.** Remote donors, pooled
  vSSD, Hugging Face behind it. Bytes cross this boundary only
  when the compute donor does *not* already hold what the token
  needs. Bandwidth $B_1$ (aggregate). This is the boundary
  virtual bandwidth operates on.

The per-token working set $W_{\mathrm{tok}}$ (D1) is a Level-0
quantity: it is what the forward *reads*. The fetched fraction
$f$ is a Level-1 quantity: it is the share of the working set
that must be *fetched*. The two are related by one definition,
which is the foundation of everything below.

**Definition (fetched fraction).** Let $M_{\mathrm{tok}}$ be the
bytes that cross the slow boundary per generated token in steady
state (decode, batch 1, unless stated otherwise). Then

$$f \;=\; \frac{M_{\mathrm{tok}}}{\,W_{\mathrm{tok}} + K_{\mathrm{tok}}(S)\,}.$$

$W_{\mathrm{tok}}$ and $K_{\mathrm{tok}}(S)$ are the D1/D2
quantities (Corollary D1.1, D1.2). $f = 1$ means every touched
byte is fetched per token; $f = 0$ means nothing is fetched per
token (everything the token needs is already resident at Level 0).

### 0.2 Anchors (all from the docs this document builds on)

| Quantity | Value | Source |
|---|---|---|
| $W_{\mathrm{tok}}$ BF16 | 31.35 GiB (33,663,718,848 B) | D1, Cor. D1.1 |
| $W_{\mathrm{tok}}$ mixed-precision | 13.33 GiB (14,311,793,088 B) | D1, Cor. D1.1 |
| Always-hot set, BF16 | 15.53 GiB (16,676,787,648 B) | D1, Cor. D1.3 |
| Always-hot set, mixed | 7.00 GiB | D1, Cor. D1.3 |
| Routed set, BF16 | 15.82 GiB (16,986,931,200 B) | D1, Cor. D1.1 |
| Routed set, mixed | 6.33 GiB (by subtraction from D1.1) | D1, Cor. D1.1 |
| $K_{\mathrm{tok}}(S)$, $S \ge 1024$ | 24.00 MiB BF16 | D2, Cor. D1.2 |
| One routed expert, BF16 | 67.50 MiB (70,778,880 B) | D1 §0.3 |
| One routed expert, FP4 + scales | 18.80 MB | D6 |
| Per-donor slow-boundary bandwidth | ~2.27 GiB/s (a floor on this shared host) | Program anchor |
| 50 tok/s needs, $f = 1$, mixed | ≥ 668 GiB/s aggregate | D1.2 (derived §0.3) |
| Hot-set residency floor | 15.53 GiB BF16 in pooled vRAM | D1, Cor. D1.3 |
| Full-residency donor count, $V = 64$ GiB | 22 donors ($C = 384$) | D6, Cor. D6.1 |
| vRAM page size | 4 MiB | `src/hw/vram.ts` |

Two derived checks, shown so the anchors compose. First, the
668 GiB/s figure: $50 \times (13.33\ \mathrm{GiB} + 24.00\ \mathrm{MiB})
= 50 \times 13.353\ \mathrm{GiB} = 667.6\ \mathrm{GiB/s} \approx 668$.
Second, the 2.27 GiB/s figure reproduces the known 22-donor
ceiling: $22 \times 2.27 = 49.9\ \mathrm{GiB/s}$ aggregate, and
$49.9 / 13.35 = 3.74$ tok/s at $f = 1$ — the ~3.7 tok/s ceiling
already recorded for the 22-donor pool. The anchors are mutually
consistent.

**Unreconciled arithmetic note (recorded, not smoothed over).**
D6's FP4 expert size (18.80 MB) implies a routed total of
$240 \times 18.80\ \mathrm{MB} = 4.41$ GiB, but D1.1's mixed
column implies a routed total of 6.33 GiB by subtraction. The
1.92 GiB difference is not reconciled in the source docs
(possibly scale accounting). Consequence for this document: the
composition in §9 is done **in the BF16 column**, where every
factor is exact, and slow-boundary bytes / donor counts are
translated **in the mixed column** (the column the 668 GiB/s
anchor lives in), where the quantisation factor is already baked
in and no second factor is applied. No slow-bytes number below
mixes the two columns.

### 0.3 What exists today (the baseline $f$ starts from)

Hot-set caching in pooled vRAM already exists, and the baseline
below is measured against it — the mechanisms in §2–§8 go beyond
it, they do not re-derive it.

- **The hot set is pinned** (D1, Cor. D1.3; `docs/VRAM-WEIGHTS.md`):
  15.53 GiB BF16 staged once in pooled vRAM, never re-fetched
  per token. In steady state its slow-boundary traffic is zero.
  That alone removes 49.54% of $W_{\mathrm{tok}}$ from the fetch
  (16,676,787,648 / 33,663,718,848 = 0.4954). **The baseline
  fetched fraction with no expert cache at all is therefore
  already $f = 0.5046$, not $f = 1$.** Any mechanism that claims
  a reduction must be measured against 0.5046, and any claim
  that starts from $f = 1$ is double-counting the hot set.
- **The loader fetches per tensor, once** (`src/model/vram-loader.ts`):
  `VramWeightLoader` resolves each tensor to its vRAM address,
  fetches its raw bytes once, decodes to float32, and caches the
  decoded array in worker memory; a second load of the same
  tensor is a cache hit and is not counted in `bytesFetched`.
  Two observations that matter for §6–§7: (a) the cache is
  **worker-local decoded float32** — residency costs 4 bytes per
  parameter, 2× the BF16 bytes, so a BF16-native resident cache
  would halve the residency cost of everything the loader holds;
  (b) the cache is **unbounded per stage load** (everything
  loaded stays until `close()`), not a per-layer LRU across
  tokens — the expert cache of §4 is new work, not a
  re-labelling of this cache.
- **vRAM pages are LRU at 4 MiB granularity** (`src/hw/vram.ts`):
  `RamNode` evicts least-recently-used pages, spills to disk
  when configured, and serves batched binary fetches
  (`fetch-many`, ≤ 8 pages per request). A 67.50 MiB expert spans
  ~17 pages, so page-LRU can evict *half* an expert — the expert
  cache of §4 must be managed at expert granularity, above the
  page layer, not left to page eviction.
- **The reuse protocol is defined but unrun** (DEEPSEEK-V41.md
  §0.7b): per-layer entropy $H_l$, effective experts $2^{H_l}$,
  top-$k$ coverage, LRU hit rate $h(C)$ for
  $C \in \{6, 12, 24, 48, 96, 192, 384\}$, reuse distance, and
  cold-start bytes. Every theorem below that depends on $h(C)$
  is stated with $h(C)$ as a parameter and evaluated at the
  worst case; the protocol is the measurement that replaces the
  worst case with a value.

---

## 1. Theorem V1 — Effective bandwidth

**Theorem V1 (effective bandwidth).** Let $B_1$ be the aggregate
slow-boundary bandwidth and $f$ the fetched fraction of §0.1.
Then the token rate is bounded on the slow boundary by

$$\text{tokens/s} \;\le\; \frac{B_1}{\,f \cdot (W_{\mathrm{tok}} + K_{\mathrm{tok}}(S))\,},$$

and the *effective bandwidth* — working-set bytes served per
second of slow-boundary bandwidth — is

$$B_{\mathrm{eff}} \;=\; \frac{B_1}{f}.$$

*Proof.* Per token, $f \cdot (W_{\mathrm{tok}} + K_{\mathrm{tok}})$
bytes cross the slow boundary (Definition, §0.1). The boundary
carries at most $B_1$ bytes per second, so the token rate is at
most $B_1$ divided by the per-token bytes — the first inequality.
Multiplying the token rate by the working set per token
$(W_{\mathrm{tok}} + K_{\mathrm{tok}})$ gives working-set bytes
served per second: $B_1 / f$. ∎

**What this proves.** Effective bandwidth exceeds physical
bandwidth exactly when $f < 1$, and by exactly the factor $1/f$.
At the baseline $f = 0.5046$ (hot set pinned, no expert cache),
$B_{\mathrm{eff}} = 1.98 \times B_1$ — the machine already serves
~2× its physical slow bandwidth in working-set terms, because
half the working set never crosses the slow boundary. Every
mechanism in this document is an attack on $f$, and its value is
exactly the factor by which it divides $f$.

**What V1 does not prove.** It does not say the token rate
*achieves* the bound — the bound is a ceiling on the slow
boundary only. The fast boundary caps it too (V2). And $f$ is a
steady-state quantity: cold start, prefill, and cache warm-up
pay $f = 1$ transiently (see §4 and §10).

---

## 2. Theorem V2 — The two-level ceiling (what virtual bandwidth cannot do)

**Theorem V2 (two-level ceiling).** Under the §0.1 setup, with
fast-boundary aggregate bandwidth $B_0$ and slow-boundary
aggregate bandwidth $B_1$,

$$\text{tokens/s} \;\le\; \frac{\min(B_0,\; B_1 / f)}{\,W_{\mathrm{tok}} + K_{\mathrm{tok}}(S)\,}.$$

In particular, as $f \to 0$ the token rate saturates at
$B_0 / (W_{\mathrm{tok}} + K_{\mathrm{tok}})$ — the local-read
bound — and no reduction in $f$ can raise it further.

*Proof.* The fast boundary reads every touched byte once per
token (P2's argument applied at Level 0: each weight
participates in at least one multiply-add against the single
activation vector, and the weights cannot all reside in
registers/SRAM between steps), so tokens/s $\le B_0 /
(W_{\mathrm{tok}} + K_{\mathrm{tok}})$. The slow boundary gives
V1's bound. Both must hold, so the minimum binds. As
$f \to 0$, $B_1 / f \to \infty$ and the minimum is $B_0$. ∎

**What this proves.** Virtual bandwidth is a *slow-boundary*
invention. It removes the slow boundary as the binding
constraint; it does not and cannot remove the fast boundary.
There are therefore two regimes: while $B_1 / f < B_0$ the
machine is fetch-bound and every division of $f$ buys token
rate linearly; once $B_1 / f > B_0$ the machine is read-bound
and further reductions in $f$ buy nothing. The program's job is
to push $f$ down to the crossover, not to zero — past the
crossover the work moves to raising $B_0$ (faster local reads,
better kernels), which is a different program.

**Measured check.** $B_0$ is unmeasured for this stack: no
local-read benchmark of the staged weights exists (the
0.189 GB/s vRAM-read figure in RESEARCH.md §3.2 is a
single-donor measurement from 2026-11-22 on a different path
and is not used here). The crossover $f^* = B_1 / B_0$ is
therefore stated parametrically. **Do not quote a crossover
$f$ until $B_0$ is measured.** The one thing that can be said
without it: at the 22-donor pool ($B_1 = 49.9$ GiB/s), the
fetch-bound regime extends at least to the $f$ values in §9
($f = 0.28$ mixed-column needs $B_0 > 177$ GiB/s aggregate to
stay fetch-bound — a statement about $B_0$, not a claim about
it).

**What V2 does not prove.** It does not bound latency (only
throughput), it does not apply if the fast boundary itself is
split across donors with a network hop in the middle (then
there are three levels, and the theorem re-applies per level),
and it assumes the hot set and the resident cache are read from
Level 0 — if the "resident" cache actually sits across a slow
link, its bytes count in $f$, not in $B_0$.

---

## 3. Theorem V3 — Predictive expert fetching (router-ahead): overlap, not reduction

**Theorem V3 (router-ahead changes latency, not $f$).**
(a) *Without prediction, router-ahead is impossible.* The router
at layer $l$ for token $t+1$ takes as input the hidden state
after layer $l-1$ of token $t+1$, which does not exist until
token $t+1$ is sampled and layers $0, \dots, l-1$ have run. So
the per-layer chain router$(l) \to$ fetch$(l) \to$
compute$(l) \to$ router$(l+1)$ is strictly serial, and no
fetch can start before its router runs.
(b) *With prediction, $f$ does not fall — it rises.* Let
$\hat{S}$ be the predicted 6-set for a layer and $S$ the true
set, with per-expert prediction accuracy $p$ (fraction of
prefetched experts actually used). Then the bytes moved for
that layer are $|\hat{S} \setminus R| + |S \setminus (R \cup
\hat{S})|$ expert-loads, against $|S \setminus R|$ for
demand fetch — the difference is the mispredict waste
$|\hat{S} \setminus S|$ (experts fetched and not used), which is
$\ge 0$ with equality iff $\hat{S} = S$.
(c) *What it buys is latency.* If the prediction is issued
$\Delta$ seconds before the demand, the serial fetch latency on
the critical path falls from $t_f$ to $\max(0, t_f - \Delta)$,
where $t_f$ is the D6 cold-fetch time per expert. The token
rate bound of V1 is unchanged.

*Proof.* (a) By the data dependency: router$(l)$ is a function
of the layer-$(l-1)$ output, which is a function of the token
embedding, which requires the sampled token. No earlier
information determines it. (b) By counting: demand fetch moves
exactly the missed experts; prefetch additionally moves every
prefetched expert outside the true set, and saves nothing on
the experts inside it (they would have been fetched on demand
anyway — earlier, not fewer). (c) The fetch still moves the
same bytes; only its position in time changes, so the
bandwidth bound is untouched while the serial latency term in
the D6 layer time $T(n)$ is reduced by the overlap. ∎

**The one prediction-free exception (Engram).** Engram's fetch
key is the token id, not a hidden state (D3): the hash ids for
token $t+1$ are known as soon as token $t+1$ is sampled — a
full layer before layer 1's Engram read, and before any router
runs. The 24-row gather can therefore be issued prediction-free
and hidden behind layer 0's compute. This is the only fetch in
the model whose key is available early, and it is worth 24,576 B
per token of latency hiding (D3 already states the rule; V3
states why it is the *only* such case).

**What V3 does not prove.** It does not bound prediction
accuracy — $p$ is a property of the predictor and the traffic,
unmeasured. It does not say router-ahead is useless: on a
latency-bound serving path (time to next token, not tokens per
second) hiding $t_f$ is the whole game. It says only that
router-ahead must never be quoted as an $f$ reduction or a
throughput mechanism, because the counting goes the other way.

---

## 4. Theorem V4 — Cross-token weight reuse: set-difference fetching

**Theorem V4 (set-difference fetching).** Let $S_t$ be the
router's chosen 6-set at one layer for token $t$, and $R_{t-1}$
the set of experts resident in that layer's cache before token
$t$ is served. Then the bytes fetched for that layer for token
$t$ are exactly

$$|S_t \setminus R_{t-1}| \times 67.50\ \mathrm{MiB}\ \text{(BF16)},$$

and the expected fetched fraction over the routed set is

$$f_{\mathrm{routed}} \;=\; 1 - h(C), \qquad h(C) \;=\; \frac{\mathbb{E}|S_t \cap R_{t-1}|}{6},$$

where $C = |R|$ is the per-layer cache size in experts and
$h(C)$ is the LRU hit rate at that size. Hence, with the hot
set pinned,

$$f(C) \;=\; 0.5046 \cdot (1 - h(C)) \;+\; \varepsilon,$$

with $\varepsilon \approx 7.3 \times 10^{-7}$ (the Engram term,
24,576 B / 33.66 GB — see V10) and the 0.5046 the routed share
of $W_{\mathrm{tok}}$ (16,986,931,200 / 33,663,718,848).

*Proof.* The weights themselves are fixed (inference does not
change them), so the only thing that changes across tokens is
the *set* $S_t$. A resident expert's bytes are already at
Level 0 and move 0 bytes across the slow boundary; a
non-resident chosen expert must be fetched once. The fetched
set is therefore the set difference $S_t \setminus R_{t-1}$ —
not the set $S_t$, and not any delta of the weight values. The
expectation is the definition of $h(C)$. The 0.5046 factor is
the routed share from D1. ∎

**Corollary V4.1 (worst case: uniform routing).** If the router
chooses uniformly at random among the $\binom{384}{6}$ sets,
independently across tokens, then $h(C) = C/384$ and

$$f(C) \;=\; 0.5046 \cdot (1 - C/384),$$

evaluated: $C=0 \to 0.5046$; $C=48 \to 0.4415$; $C=96 \to
0.3785$; $C=192 \to 0.2523$; $C=288 \to 0.1262$; $C=384 \to
0$ (plus $\varepsilon$). The cache cost is $C \times 40 \times
67.50$ MiB $= C \times 2.637$ GiB BF16 ($C=96 \to 253$ GiB;
$C=384 \to 1,013$ GiB — the D6.1 residency counts).

**Corollary V4.2 (the skew bound — i.i.d. case).** If routing
is i.i.d. across tokens with per-expert marginal probabilities
$p_e$, the optimal cache is the static top-$C$ set and
$h(C) \le \kappa(C) := \sum_{\text{top } C} p_e$ (top-$C$
coverage), with equality for that static cache. **With temporal
correlation the bound does not hold** — a bursty router lets
LRU beat the static top-$C$ cache, up to $h(C) \to 1$ — so
$\kappa(C)$ is a bound for the i.i.d. case only, and the reuse
protocol (§0.3) must measure both the marginal ($\kappa$) and
the temporal structure (reuse distance, persistence
$\pi = \mathbb{E}|S_t \cap S_{t-1}| / 6$). The uniform case is
the worst case of the i.i.d. family ($\kappa(C) = C/384$); any
measured skew improves on it, and the improvement is exactly
$\kappa(C) - C/384$.

**What V4 does not prove.** It does not give $h(C)$ — that is
the reuse protocol's measurement, and until it runs, the
uniform column above is the only evaluable one. It does not
say LRU is the optimal policy (Belady's OPT is; see V7). And
it does not cover prefill: a prefill of $P$ rows touches up to
$\min(384, 6P)$ experts per layer, so the prefill fetch is the
*union* over rows, amortised over $P$ tokens — a separate
admission problem (DEEPSEEK-V41.md §11 item 5), not a decode
$f$ reduction.

**Design rule that follows.** Fetch is per expert, never per
layer (D1's rule, restated with the reason): the fetched unit
is the set difference, and the set difference is computed per
expert. A layer-granular fetch would move $384 \times 67.50$
MiB for a 6-expert difference — a 64× over-fetch. The vRAM
loader's per-tensor fetch (`src/model/vram-loader.ts`) already
has the right granularity; the new work is the per-layer
residency set $R$ and its eviction policy (V7).

---

## 5. Theorem V5 — Delta / entropy-coded weight streams: the refutation, and what remains

**Theorem V5 (there is no inter-token weight delta).** Let
$W_e$ be the weight bytes of expert $e$. Inference does not
modify $W_e$. Therefore for any two tokens $t, t'$ the delta
$W_e(t') - W_e(t)$ is identically zero, and no
delta-across-tokens encoding can reduce the bytes moved for an
expert that must be fetched. The only "delta" in the system is
the set difference of V4. Any design document that claims a
per-token weight delta is counting a quantity that is zero.

*Proof.* The weights are constants of the checkpoint (D1 §0.3);
the forward pass reads them and writes activations, KV, and
router decisions — never weights. A delta encoding of a
constant is empty. ∎

**What remains (a): entropy coding of the weight bytes
themselves.** A cold fetch of expert $e$ moves $|W_e|$ bytes at
most, and at least $H(W_e)$ bytes, where $H$ is the empirical
entropy of the byte stream under an optimal lossless code.
Hence the lossless multiplier on the cold-fetch term is
$\gamma_e = H(W_e) / |W_e| \in [0, 1]$, and it multiplies the
$(1 - h(C))$ term of V4, not the whole working set:

$$f(C) \;=\; 0.5046 \cdot (1 - h(C)) \cdot \gamma_e \;+\; \varepsilon.$$

**CONJECTURE V5.1 (the exponent-redundancy bound).** A BF16
value is 1 sign bit + 8 exponent bits + 7 mantissa bits. If
(i) $|w| \in [2^{-8}, 2^{1}]$ for the weights in question, so
the exponent field takes at most 10 distinct values ($\le
\log_2 10 \approx 3.32$ bits), and (ii) the mantissa bits are
uniform ($\approx 7$ bits) and the sign is unbiased (1 bit),
then $H \approx 11.32$ bits per 16-bit value and
$\gamma_e \gtrsim 0.71$ — a lossless saving of at most ~29%.
Both (i) and (ii) are **CONJECTURE** (no weight-byte entropy
has been measured; the spot-check holds real weights for
layers 0–1, so the measurement is available, not yet done).
The unconditional bound is vacuous ($\gamma_e \ge 0$); the
0.71 figure is conditional on the stated assumptions and must
be quoted with them.

**What remains (b): lossy coding is the only route past
$\gamma_e \approx 0.71$.** Quantisation is a lossy code with a
measured quality cost, and it is the only mechanism that takes
$\gamma$ far below the lossless floor: FP8 $\gamma = 0.50$,
FP4 $\gamma = 18.80/70.78 = 0.2656$ (D6). The measured quality
anchors are from other models and are cited as anchors only:
FP8 perplexity +5.4% and INT8 +29.6% on SmolLM-135M (VNPU
phase, docs/VNPU.md); SW-code sw4 3.60× vs BF16 at +35%
perplexity on SmolLM-135M (RESEARCH.md §5.4). **FP4/FP8
quality on DeepSeek-V4.1 weights is unmeasured** — the
reference runtime *specifies* FP8/FP4 as load-time precisions
(D1 §0.3 item 2), but no perplexity comparison exists. A
$\gamma$ below 0.71 without a quality measurement is a
projection, not a result.

**What V5 does not prove.** It does not prove the mantissa is
uniform (that is the conjecture); it does not prove entropy
coding is worth implementing (a ~1.4× on the cold term only,
against the cost of a streaming entropy decoder on the fetch
path — the implementer must weigh it against V4's cache, which
multiplies the same term by $(1-h(C))$ and has no such floor).
And it refutes only the *inter-token* delta: a delta against a
*resident quantised copy* (e.g. holding FP4 resident and
fetching the BF16−FP4 residual on demand) is a real encoding —
but it is just quantisation plus a residual fetch, i.e. V4 with
a two-tier cache, not a new mechanism; its value is bounded by
the residual's entropy and it is left as an implementation
option under V7.

---

## 6. Theorem V6 — Speculative prefetch with cheap cancellation: the cost model

**Theorem V6 (prefetch trades throughput for latency).** Let
$X$ be the prefetched bytes per layer per token (miss bytes,
i.e. the V4 set difference for the predicted set), $p$ the
fraction of prefetched experts actually used, $B_1$ the
slow-boundary bandwidth, $\Delta$ the overlap window (compute
time available between the prefetch issue and the demand), and
$\lambda$ the fetch latency. Then prefetching changes the
per-token slow-boundary bytes by $+(1-p) \cdot X$ (waste) and
changes the serial fetch latency on the critical path from
$X/B_1 + \lambda$ to $\max(0, X/B_1 + \lambda - \Delta)$. In
the bandwidth-bound regime (the regime V1 governs, where the
slow link is saturated) prefetch is throughput-neutral iff
$p = 1$ and a throughput loss otherwise, of factor
$1 + (1-p) \cdot X / M_{\mathrm{tok}}$; in the compute-bound
regime ($\beta \approx 1$, the measured CPU-backend regime,
RESEARCH.md §7.3) the link has idle capacity during compute,
the waste is nearly free, and prefetch is a latency win.

*Proof.* Waste bytes are bytes that cross the slow boundary and
are never used: they add directly to $M_{\mathrm{tok}}$ (V1's
numerator), hence to $f$. Latency: a fetch issued $\Delta$
early completes $\Delta$ sooner on the critical path, down to
zero residual. In the bandwidth-bound regime the link is the
binding constraint, so added bytes lower the token rate by
exactly their share (V1); in the compute-bound regime the
binding constraint is the forward's arithmetic, and the link
is idle while the compute runs, so the waste consumes no
scarce resource. ∎

**Lemma V6.1 (cancellation granularity).** Cancellation is
checked per vRAM page (4 MiB, `src/hw/vram.ts`). A cancelled
expert wastes at most the pages already transferred: minimum
0 (cancel before the first page), maximum $X$ (cancel after
the last). "Cheap cancellation" therefore means *early*
cancellation — the prediction must resolve while the transfer
is still in flight — and its value is bounded by the page
count: a 67.50 MiB expert is ~17 pages, so per-page
cancellation can at best save the tail pages. If the
prediction resolves only after the transfer completes,
cancellation saves nothing and V6's waste term applies in
full.

**What V6 does not prove.** It does not give $p$ — the
accuracy of whatever predicts the next set (V3's persistence
predictor, V8's lookahead, or the DSpark drafts) is unmeasured.
It does not say prefetch is never worth it: on the current
compute-bound host it is nearly free, and for latency (time
to next token) it wins in both regimes. It says only that a
prefetch design must state its regime and its $p$, and that
quoting a prefetch as a throughput mechanism in the
bandwidth-bound regime is an arithmetic error — the waste term
is in the numerator of V1.

---

## 7. Theorem V7 — Per-tensor fetch scheduling by reuse distance

**Theorem V7 (pin by reuse distance; allocate by marginal gain).**
(a) *Pinning rule.* A tensor with reuse distance 1 token (read
every token: the hot set, the shared expert, the router, the
hot KV) must be pinned at Level 0; any eviction of it costs a
re-fetch per token, i.e. adds its full size to $M_{\mathrm{tok}}$
every token. A routed expert with reuse distance $r$ tokens
should be cached iff $r$ is below the cache's effective horizon
at its layer; under LRU with per-layer capacity $C$, an expert
is resident at its next use iff fewer than $C$ distinct experts
were chosen at that layer in between.
(b) *Optimal cross-layer allocation.* Let $h_l(C_l)$ be layer
$l$'s hit rate at per-layer cache size $C_l$, with
$\sum_l C_l = C_{\mathrm{tot}}$ fixed. Then the allocation
minimising total fetched bytes equalises the marginal hit-rate
gains: $dh_l/dC_l$ equal across all layers with $C_l > 0$
(water-filling). A uniform $C_l$ is optimal only if all layers
have the same $h_l$ curve — i.e. only if router entropy is the
same at every layer, which is unmeasured and not to be assumed.
(c) *LRU vs OPT.* Belady's OPT (evict the expert whose next use
is furthest away) is the optimal dynamic policy; LRU is its
online approximation and is optimal among online policies only
under the standard paging assumptions. The gap between LRU and
OPT on the real trace is a measurement (reuse protocol), not a
theorem.

*Proof.* (a) By counting: a reuse-distance-1 tensor re-fetched
per token contributes its size to every token's $M_{\mathrm{tok}}$;
an expert with reuse distance $r$ contributes only when evicted
before its next use, which under LRU is exactly the stated
condition. (b) By an exchange argument: moving one cache slot
from layer $i$ to layer $j$ changes fetched bytes by
$6 \times 67.50\ \mathrm{MiB} \times (dh_j/dC_j - dh_i/dC_i)$ per
token; the allocation is optimal iff no such move helps, i.e.
iff the marginal gains are equal. (This is a Lagrange-multiplier
argument with the constraint $\sum C_l = C_{\mathrm{tot}}$.)
(c) Standard paging theory; Belady's optimality is cited, not
re-proved. ∎

**Corollary V7.1 (the cache must be expert-granular).** The
page-LRU in `src/hw/vram.ts` evicts 4 MiB pages and can evict
half an expert (§0.3). The V4 cache must therefore be managed
at expert granularity above the page layer: residency is a
per-expert boolean, eviction removes whole experts, and the
page layer is told which pages belong to evicted experts so it
can drop them together. A page-granular cache is not a
counterexample to V4 — it is a strictly worse implementation
of it.

**What V7 does not prove.** It does not give the $h_l$ curves
(they come from the reuse protocol), so the optimal allocation
is a *rule*, not a set of numbers — no $C_l$ values are quoted
here. It does not cover prefill scheduling (union fetch, §4)
or the Engram tables (no cache, D3 — reuse distance is
effectively infinite under uniform hashing, so the pinning rule
does not apply to them).

---

## 8. Theorem V8 — The router's choice carries only $\log_2 \binom{384}{6}$ bits

**Theorem V8 (router information).** The per-token, per-layer
routing decision — which 6 of 384 experts run — carries at
most

$$\log_2 \binom{384}{6} \;=\; \log_2(4{,}281{,}625{,}192{,}384) \;\approx\; 41.96\ \text{bits}$$

of information, i.e. $\approx 210$ bytes per token over 40
layers. The weights the decision selects are $6 \times
35{,}389{,}440$ params $= 405$ MiB BF16 per layer. The decision
is therefore ~$10^7$× smaller than the data it selects.

*Proof.* There are $\binom{384}{6} = 4{,}281{,}625{,}192{,}384$
possible 6-sets; a choice among $N$ possibilities carries at
most $\log_2 N$ bits (Shannon, uniform case = maximum entropy).
The weight count is D1's per-expert count × 6. ∎

**Corollary V8.1 (predictor budget).** Any predictor of the
next routing decision whose cost is $X$ bytes of slow-boundary
traffic per layer per token is free if it converts at least
$X / 67.50\ \mathrm{MiB}$ expected misses into hits (or avoids
that many wasted prefetches). In particular, shipping a hidden
state (5,120 elements = 10,240 B BF16) to a predictor anywhere
in the pool costs 10,240 B to potentially save 67.50 MiB — a
6,600× leverage per converted miss. The control plane is
essentially free; the data plane is everything. Fetch
*decisions* can therefore be made anywhere, broadcast cheaply,
and computed a full token ahead — the only question is whether
the decision is *predictable*, which is a property of the
traffic, not of the bandwidth.

**Corollary V8.2 (residual-stream router lookahead — the derived
predictor).** The router at layer $l+1$ runs on the hidden state
$h_{l+1} = h_l + \Delta_l$, where $\Delta_l$ is layer $l$'s
update to the residual stream. Running router$_{l+1}$ on the
*stale* state $h_l$ — before layer $l$'s experts have run —
predicts layer $l+1$'s 6-set. Its marginal byte cost is **zero**:
router$_{l+1}$ is hot (resident, D1) and $h_l$ is already in
hand. Its accuracy is governed by $\lVert \Delta_l \rVert /
\lVert h_l \rVert$ and the router's margin (how close the 6th-
and 7th-ranked experts' scores are): if the update is small
relative to the margin, the top-6 is stable. **Accuracy is
CONJECTURE / unmeasured** — it is a property of the trained
router weights and the traffic, measurable on the demo model
(§7 of DEEPSEEK-V41.md) as top-6 overlap between
router$_{l+1}(h_l)$ and router$_{l+1}(h_{l+1})$, and on real
weights by the spot-check's router comparison (§8). If the
overlap is high, lookahead converts V3's serial fetch into an
overlapped fetch with *no* waste for the correctly predicted
experts (the waste is only on the mispredicted tail, V6) — it
is the only predictor in this document whose cost is provably
zero bytes.

**What V8 does not prove.** It does not prove the router's
choice is predictable — 42 bits of information can still be
maximally unpredictable (a uniform random choice carries the
full 42 bits and is unpredictable by definition). The theorem
bounds the *cost* of the decision, not its *predictability*.
It does not prove the residual update is small — that is a
property of the trained weights, and the lookahead's accuracy
must be measured before any $f$ or latency claim is attached
to it. And it does not reduce $f$ by itself: lookahead is a
latency mechanism (V3/V6 family) that makes *prefetch* cheap
and accurate; $f$ still falls only through V4's cache.

---

## 9. Theorem V9 — Cross-sequence expert sharing (batching)

**Theorem V9 (batching divides the routed fetch per token).**
Let $B$ concurrent sequences be served together, with
independent router choices per sequence, and let $U(B)$ be the
expected number of *distinct* experts chosen at one layer
across the $B$ sequences. Then the per-token routed fetch is
multiplied by $U(B) / (6B)$, where under independence

$$U(B) \;=\; 384 \left(1 - \left(1 - \frac{6}{384}\right)^B\right) \;\le\; \min(384, 6B).$$

Evaluated (worst case, independence): $B=1 \to 1.000$;
$B=8 \to 0.947$; $B=32 \to 0.792$; $B=128 \to 0.433$;
$B=384 \to 0.166$. The bound $\min(384, 6B)$ is the
pigeonhole ceiling on the union; independence is the worst
case for sharing — correlated sequences (shared prompts,
similar traffic) share more and do better.

*Proof.* Each sequence chooses 6 of 384 experts; under
independence each expert is missed by one sequence with
probability $1 - 6/384$, missed by all $B$ with probability
$(1 - 6/384)^B$, and chosen by at least one with probability
$1 - (1 - 6/384)^B$. Linearity of expectation over 384 experts
gives $U(B)$. The fetched bytes for the batch are
$U(B) \times 67.50$ MiB per layer (each distinct expert fetched
once, then shared across the sequences that chose it — the
weight read is amortised, exactly the batching term of P2
applied to the routed set); dividing by $B$ sequences gives the
per-token factor. ∎

**Corollary V9.1 (batching composes with caching).** With a
per-layer cache, the batch's fetch is $|\bigcup_i S_i
\setminus R|$ per layer — the union of the batch's choices
minus the resident set — so the cache hit rate applies to the
*union*, and the two factors multiply (V11). Batching does not
help the Engram term: rows are uniformly hashed (D3), so
different sequences' rows essentially never coincide, and the
24,576 B/token floor is per sequence.

**What V9 does not prove.** It does not say batching is free:
batching raises $\beta$ (the S1 row-cost parameter — a batched
forward costs $1 + (R-1)\beta$ per row, and $\beta \approx 0.98$
was measured on the CPU backend, RESEARCH.md §7.3), it raises
the KV term (per-sequence KV is not shared), and it needs
concurrent sequences to exist (continuous batching is already
in the scheduler, `src/scheduler/batch.ts`). The theorem is
about *bytes per token*, and the scheduler must weigh it
against the $\beta$ cost — the two pull in opposite directions
on wall-clock, and only a measurement of both decides the
operating point.

---

## 10. Theorem V10 — The information-theoretic lower bound

**Theorem V10 (minimum bytes that must move per token).**
Let $C$ be the per-layer expert-cache size (experts, $0 \le C
\le 384$), $\kappa(C)$ the top-$C$ router coverage of §4
($\kappa(C) = C/384$ in the uniform worst case), and assume
the hot set and the KV are resident at Level 0 (D1.3, D2).
Then the slow-boundary bytes per token satisfy:

(a) **Worst case** (no cache, adversarial routing, cold):
$$M_{\mathrm{tok}} \;\ge\; W_{\mathrm{tok}} + K_{\mathrm{tok}}(S)
\;=\; 31.35\ \mathrm{GiB} + 24.00\ \mathrm{MiB} \approx 31.37\ \mathrm{GiB\ BF16}$$
($13.35$ GiB mixed). This is Corollary D1.2 restated as the
$f = 1$ case: every touched byte moves once.

(b) **As a function of cache size** (uniform worst case,
i.i.d. routing):
$$M_{\mathrm{tok}}(C) \;\ge\; 15.82\ \mathrm{GiB} \times (1 - C/384) \;+\; 24{,}789\ \mathrm{B},$$
where the 24,789 B is the floor term of (c). At $C = 0$:
15.82 GiB; at $C = 96$: 11.87 GiB; at $C = 288$: 3.96 GiB;
at $C = 384$: 24,789 B.

(c) **Steady state with reuse** (skewed routing, top-$C$
coverage $\kappa(C)$):
$$M_{\mathrm{tok}}(C) \;\ge\; 15.82\ \mathrm{GiB} \times (1 - \kappa(C)) \;+\; 24{,}789\ \mathrm{B},$$
with $\kappa(C)$ unmeasured (reuse protocol, §0.3) and the
uniform case $\kappa(C) = C/384$ its worst case.

(d) **Absolute floor** (unbounded cache, perfect prediction,
resident hot set and KV):
$$M_{\mathrm{tok}} \;\ge\; 24{,}576\ \mathrm{B}\ \text{(Engram rows)} \;+\; 210\ \mathrm{B}\ \text{(router choices, if remote)} \;+\; 3\ \mathrm{B}\ \text{(token id)} \;\approx\; 24.8\ \mathrm{KiB/token},$$
i.e. $f_{\mathrm{floor}} \approx 24{,}789 / 33{,}663{,}718{,}848
\approx 7.4 \times 10^{-7}$.

*Proof.* (a) P2/D1.2: every touched byte must cross a boundary
at least once when nothing is resident. (b) V4 with $h(C) =
C/384$ (uniform worst case, Cor. V4.1) plus the floor term.
(c) V4 with $h(C) = \kappa(C)$ (Cor. V4.2, i.i.d. case); the
floor term is independent of $C$. (d) Term by term: the Engram
rows *cannot* be cached — uniform hashing over 384M-row tables
gives a $C/384{,}000{,}000$ hit rate (D3), so the 24 rows per
Engram layer ($2 \times 24 \times 256 \times 2$ B $= 24{,}576$ B)
must be fetched per token whenever the tables are remote; the
router choices (V8: 41.96 bits/layer × 40 = 209.8 B) must cross
the boundary only if the router runs remotely from the experts
(0 B if the router is co-located with the hidden state, D6);
the token id ($\log_2 129{,}280 \approx 16.98$ bits $\approx
2.1$ B, rounded to 3 B) is the one piece of genuinely new
information per token and must reach the compute donor. No
other term survives: the hot set is resident by assumption,
the KV is resident by assumption, and every routed expert is
resident when $C = 384$. ∎

**Remark (what the floor means).** The floor is a statement
about *residency*, not about information. Per token, the only
*new* information is the token id itself — ~17 bits. Everything
else the token needs is either already resident or a
deterministic function of resident weights plus the token. The
entire virtual-bandwidth program is therefore residency
management: bytes move per token only insofar as the working
set does not fit in fast memory. The floor $f \approx 7.4
\times 10^{-7}$ would imply $B_{\mathrm{eff}} \approx 1.4
\times 10^6 \times B_1$ — but V2 caps the token rate at the
fast-boundary bound long before that, so the floor is a bytes
statement, not a tok/s promise. **No tok/s number may be
derived from the floor alone.**

**What V10 does not prove.** It does not prove the floor is
*achievable* — it requires $C = 384$ (1,013 GiB of BF16 expert
cache, D6.1: 22 donors at 64 GiB for full residency) and
perfect prediction, neither of which exists. It does not
include cold start, prefill, or donor failure (all pay $f = 1$
transiently). And the Engram term assumes remote tables: if a
layer's donor held the whole table (366 GiB — impossible on
one donor, D6.1), the term would fall toward the token-id
floor; row-sharding co-located with the layer (D6.3b) saves at
most the local fraction $1/N$ of it.

---

## 11. Corollary V11 — Composition (the mechanisms multiply)

**Corollary V11 (composition).** The mechanisms of §4, §5, §9
act on the same routed term and multiply (in the BF16 column,
where every factor is exact):

$$f \;=\; 0.5046 \cdot \underbrace{(1 - h(C))}_{\text{V4 cache}} \cdot \underbrace{\gamma_q}_{\text{V5 quantisation}} \cdot \underbrace{\gamma_e}_{\text{V5 entropy}} \cdot \underbrace{\frac{U(B)}{6B}}_{\text{V9 batching}} \;+\; \varepsilon,$$

with $\gamma_q = 0.2656$ (FP4), $\gamma_e \gtrsim 0.71$
(CONJECTURE V5.1, lossless), $U(B)/(6B)$ from V9, and
$\varepsilon \approx 7.4 \times 10^{-7}$ (V10 floor). The
latency mechanisms (V3, V6, V8) do not appear: they change the
latency term, not $f$. In the mixed column the quantisation
factor is already baked in, so
$f_{\mathrm{mixed}} = 0.4748 \cdot (1 - h(C)) \cdot U(B)/(6B)
+ \varepsilon$.

*Worked evaluation (arithmetic, not a measurement).* At
$C = 96$ (uniform worst case, $h = 0.25$), FP4, $B = 32$,
entropy off: $f_{\mathrm{BF16}} = 0.5046 \times 0.75 \times
0.2656 \times 0.792 = 0.0797$ — a 6.3× reduction from the
0.5046 baseline, $B_{\mathrm{eff}} = 12.5 \times B_1$. In the
mixed column at the same operating point:
$f_{\mathrm{mixed}} = 0.4748 \times 0.75 \times 0.792 = 0.2821$,
so 50 tok/s needs $50 \times 0.2821 \times 13.35\ \mathrm{GiB/s}
= 188\ \mathrm{GiB/s}$ of slow-boundary bandwidth — **83 donors
at 2.27 GiB/s, against 294 at $f = 1$** — and the 22-donor pool
($B_1 = 49.9$ GiB/s) rises from 3.7 tok/s to
$49.9 / (0.2821 \times 13.33 + 0.023) \approx 13.2$ tok/s on
the slow boundary. At $C = 384$ the slow-boundary requirement
at 50 tok/s falls to the V10 floor and the binding constraint
becomes residency (22 donors, D6.1) and the fast boundary
(V2) — bandwidth no longer sets the donor count at all.

---

## 12. Ranked table and recommendation

Ranked by predicted fetched fraction $f$ at the stated
operating point (steady-state decode, batch 1 unless stated,
BF16 column; mixed-column $f$ in parentheses where it differs).
"Worst case" means uniform routing — any measured skew improves
the cache rows and only the cache rows.

| Rank | Mechanism | Predicted $f$ (operating point) | $B_{\mathrm{eff}}/B_1$ | Ceiling | Cost / risk |
|---|---|---|---|---|---|
| 1 | **Set-difference fetching + per-layer LRU expert cache** (V4, V7) | 0.379 at $C=96$ uniform; 0.126 at $C=288$ uniform; $\to 7.4\times10^{-7}$ as $C \to 384$ | 2.6× at $C=96$; $\to 10^6$× at $C=384$ (V2-capped) | The V10 floor — the only mechanism whose limit is the floor | vRAM capacity: $C \times 2.64$ GiB BF16 ($C=96 \to 253$ GiB); needs the reuse protocol run first to replace uniform $h(C)$ with measured $h(C)$ |
| 2 | **FP4 routed experts** (V5b) | 0.134 alone ($0.5046 \times 0.2656$); 0.101 with $C=96$ uniform | 7.5× alone | $\gamma_q = 0.2656$ — a one-time 3.76×, no further scaling | Quality cost on DeepSeek-V4.1 weights **unmeasured** (FP8 +5.4% / INT8 +29.6% PPL are SmolLM anchors only); load-time quantisation path exists in the reference |
| 3 | **Cross-sequence expert sharing / batching** (V9) | 0.400 at $B=32$ alone; 0.218 at $B=128$ alone | 2.5× at $B=32$; 4.6× at $B=128$ | $U(B)/(6B) \to 1/6$ as $B \to 384$ (worst case) | Raises $\beta$ (measured 0.98 on CPU backend); needs concurrent sequences; KV per sequence not shared |
| 4 | **Entropy-coded cold fetch** (V5a) | 0.359 alone ($0.5046 \times 0.71$, CONJECTURE V5.1) | 1.4× | $\gamma_e \gtrsim 0.71$ lossless — no route past it without lossy coding | Streaming entropy decoder on the fetch path; saving applies to the cold term only; exponent/mantissa assumptions unmeasured |
| 5 | **Residual-stream router lookahead** (V8.2) | 0.505 — **no $f$ change** (latency only) | 1× | Hides $t_f$ per layer if top-6 overlap is high | Accuracy unmeasured; measurable on the demo model before any build |
| 6 | **Predictive expert fetching / router-ahead** (V3) | 0.505 with perfect prediction; **$> 0.505$ otherwise** (waste) | ≤ 1× | Hides $t_f$ per layer; never reduces $f$ | Needs a predictor; mispredict waste is in V1's numerator |
| 7 | **Speculative prefetch with cancellation** (V6) | **$> 0.505$** by $(1-p) \cdot X / W_{\mathrm{tok}}$ (waste) | < 1× in the bandwidth-bound regime | Latency win only; throughput loss unless $p = 1$ or the fabric is compute-bound | $p$ unmeasured; cancellation granularity 4 MiB/page; justified for latency, not throughput |
| — | **Delta-across-tokens** (V5) | **Refuted.** No such delta exists; $f$ reduction 0 | — | — | Do not build |

**Recommendation: implement first the set-difference LRU
expert cache (rank 1).** Three reasons, in order. (1) It is the
only mechanism whose limit is the V10 floor: every other
$f$-reducing mechanism is a one-time constant (FP4 3.76×,
batching ≤ 6× worst case, entropy ~1.4×), while the cache
divides $f$ by $(1 - h(C))$ with $C$ as the knob, all the way
to $f \approx 10^{-6}$ at full residency — and it multiplies
with all of them (V11), so building it first does not foreclose
any of them. (2) It is the cheapest to build correctly: the
machinery it needs already exists in outline — per-tensor
fetch and per-tensor caching in `src/model/vram-loader.ts`,
page-LRU and batched binary fetch in `src/hw/vram.ts` — and
the new work is narrow: a per-layer residency set with
expert-granular eviction (V7.1), the reuse protocol run to
measure $h(C)$ (defined, §0.3), and the fetch path changed
from "fetch the chosen set" to "fetch the set difference".
(3) It is the only mechanism whose key unknown is *measurable
before building*: the reuse protocol returns $h(C)$,
$\kappa(C)$, and reuse distances from a recorded token trace,
so the first implementation step is a measurement, not a
commitment — if the router turns out uniform, the table above
already gives the honest worst-case $f(C)$, and the cache is
still worth building; if it is skewed, the same build is worth
strictly more. FP4 (rank 2) is the second build: it is the
largest one-time factor, but its quality cost on this model's
weights is unmeasured, so it must be gated on a perplexity
measurement (BF16 vs FP4 on real weights) before it serves
traffic — the cache has no quality cost at all, which is why
it goes first.

**What not to build.** The inter-token weight delta (refuted,
V5). Speculative prefetch as a throughput mechanism (V6 — it
is a latency tool for a compute-bound fabric, and this program's
objective is throughput in the bandwidth-bound regime). And no
mechanism in this document should be built before the reuse
protocol runs: $h(C)$ is the input to every $f$ prediction
above, and building a cache sized on the uniform worst case
without measuring the skew would either over-provision vRAM
by up to 4× or under-provision it by the same factor.

---

## 13. Status: proven, conjectured, unmeasured

| Item | Status |
|---|---|
| V1 effective bandwidth $B_{\mathrm{eff}} = B_1/f$ | **Proven** by counting from the definition of $f$ |
| V2 two-level ceiling; $f \to 0$ saturates at $B_0$ | **Proven** (P2's argument at Level 0 + V1); crossover $f^* = B_1/B_0$ **unmeasured** ($B_0$ unknown) |
| V3 router-ahead: latency, not $f$; prediction-free version impossible | **Proven** by the router data dependency; Engram exception **proven** from D3 |
| V4 set-difference fetching; $f(C) = 0.5046(1-h(C))$ | **Proven** conditional on $h(C)$; $h(C)$ **measured on the demo model only** (CED trace bench + served path, §15) and **unmeasured on real weights/traffic** (reuse protocol defined, no real run) |
| V4.1 uniform worst case $h(C) = C/384$ | **Proven** arithmetic |
| V4.2 skew bound $h(C) \le \kappa(C)$ (i.i.d. case) | **Proven** for i.i.d.; $\kappa(C)$ **unmeasured** |
| V5 no inter-token weight delta | **Proven** (weights are constants) |
| V5.1 entropy multiplier $\gamma_e \gtrsim 0.71$ | **Conjecture** — exponent-range + mantissa-uniformity assumptions stated, unmeasured |
| V5b FP4 $\gamma_q = 0.2656$ | **Proven** arithmetic from D6; quality on DeepSeek-V4.1 **unmeasured** |
| V6 speculative prefetch cost model; regime-dependent verdict | **Proven** conditional on $p$; $p$ **unmeasured** |
| V6.1 cancellation granularity 4 MiB/page | **Proven** from `src/hw/vram.ts` page size |
| V7 pinning rule; water-filling allocation; LRU vs OPT | **Proven** (exchange argument; Belady cited); $h_l$ curves **unmeasured** |
| V7.1 cache must be expert-granular | **Proven** from the page size + expert size |
| V8 router information 41.96 bits/layer; predictor budget | **Proven** (Shannon + D1 counts) |
| V8.2 residual-stream router lookahead, zero marginal byte cost | **Proven** cost (router is hot); accuracy **conjectured / unmeasured** |
| V9 batching $U(B)/(6B)$ | **Proven** under independence; independence is the worst case; correlated-traffic gain **unmeasured** |
| V10 lower bound: worst case 31.37 GiB; $M(C)$; steady state; floor 24.8 KiB/token, $f \approx 7.4\times10^{-7}$ | **Proven** conditional on residency assumptions + D3's uniform hashing; $\kappa(C)$ in (c) **unmeasured** |
| V11 composition; worked evaluation ($f = 0.0797$ BF16 / 0.2821 mixed at $C=96$, FP4, $B=32$) | **Proven** arithmetic from V4/V5/V9; the operating point's $h(C)$ is the uniform worst case, not a measurement |
| D1.1 mixed routed total (6.33 GiB) vs D6 FP4 routed total (4.41 GiB) | **Unreconciled** (§0.2) — composition done in the BF16 column; slow-bytes translation in the mixed column only |

## 14. Open questions for the implementation workstreams

1. **Run the reuse protocol** (DEEPSEEK-V41.md §0.7b) on the
   demo model first, then on real traffic: $h(C)$,
   $\kappa(C)$, reuse distance (median/p90), persistence $\pi$,
   and per-layer $h_l$ curves. This is the single measurement
   every $f$ prediction in this document waits on.
2. **Measure $B_0$** (aggregate fast-boundary read bandwidth
   for staged weights on the donor pool) so the V2 crossover
   $f^* = B_1/B_0$ can be evaluated and the program knows when
   to stop pushing $f$ down.
3. **Measure weight-byte entropy** on the real weights the
   spot-check already holds (layers 0–1): per-byte entropy,
   exponent histogram, mantissa uniformity — to confirm or
   refute CONJECTURE V5.1 before any entropy coder is built.
4. **Measure FP4/FP8 quality on DeepSeek-V4.1 weights**
   (perplexity BF16 vs mixed on real weights) before rank 2
   serves traffic; the SmolLM anchors do not transfer.
5. **Measure router-lookahead accuracy** on the demo model
   (top-6 overlap, V8.2) before building any prefetch on it.
6. **Reconcile the 6.33 GiB vs 4.41 GiB mixed-routed
   discrepancy** (§0.2) from the D1.1 counting — it is a 1.5×
   uncertainty on every mixed-column slow-bytes number.
7. **Prefill admission** (DEEPSEEK-V41.md §11 item 5): the
   union fetch for a long prefill is a separate problem from
   decode $f$ and needs its own fetch budget / staged-prefill
   rule before the first long prompt pays a 996.68 GiB cold
   fetch.
8. **BF16-native resident cache**: the loader's worker-local
   cache is decoded float32 (2× BF16 bytes, §0.3) — a
   BF16-native (or packed) resident cache halves the residency
   cost of the V4 cache and the hot set alike, and should be
   evaluated with the rank-1 build.
9. **Engram floor vs co-location**: the 24,576 B/token floor
   assumes remote tables; measure the remote row-gather latency
   $\lambda$ on the small model before deciding table placement
   (DEEPSEEK-V41.md §11 item 10).

## References

- `docs/DEEPSEEK-V41.md` — D1 (working set, hot floor), D2
  (CSA2, $K_{\mathrm{tok}}$), D3 (Engram, uniform hashing, row-cache
  futility), D5 (DSpark, $\beta$), D6 (expert-parallel threshold,
  donor formula, FP4 expert size), §0.7b (reuse protocol), §7
  (demo model), §11 (open questions).
- `docs/RESEARCH.md` — §1 (governing principle), §3 (P1–P3,
  placement physics, the 0.189 GB/s figure), §5 (N1/N2, SW-code,
  sw4 +35% perplexity on SmolLM-135M), §7 (S1, $\beta \approx
  0.98$ measured, speculative cost model).
- `docs/VNPU.md` — FP8 +5.4% / INT8 +29.6% perplexity on
  SmolLM-135M (quality anchors only).
- `docs/VRAM-WEIGHTS.md` — vSSD → vRAM → worker weight flow.
- `src/hw/vram.ts` — 4 MiB pages, page-LRU + spill, batched
  binary fetch (`fetch-many`), replica-aware reads.
- `src/model/vram-loader.ts` — per-tensor fetch-once,
  worker-local decoded-float32 cache, `bytesFetched` counters.
- `src/scheduler/batch.ts` — continuous batching (V9's
  prerequisite, already in the scheduler).

---

## 15. Program C: the rank-1 mechanism in the serving fetch path (measured 2026-11-29)

The set-difference LRU expert cache (V4+V7) is now integrated into
the DeepSeek serving weight-fetch path — not just the CED trace
mirror — and measured through the scheduler that the API steps.

**What was built.** The engine's MoE step has a fetch seam:
`Deepseek41Model.expertCache` (optional; unset = the plain path,
byte-for-byte unchanged) is consulted by `forwardBlockRow` in all
four model methods (CED prefill/decode, stack prefill/decode) and
by the DSpark draft stage (layer id = numBackboneLayers), so the
served §7 schedule's per-token expert reads — backbone, DSpark
verify feeds, and the draft block's own MoE — all go through one
cache. `Deepseek41Scheduler` takes `expertCacheCapacity` (per
layer, in experts; 0 = attached but holds nothing, the C=0
accounting baseline; a per-layer function is the V7 water-filling
allocation; undefined = no cache, the pre-Program-C behaviour) and
exposes the accounting via `expertCacheStats()`; the factory takes
the same option and passes it to every context it builds. The
cache is visible on the scheduler, never a hidden global. The
miss byte size comes from the loaded weights
(`expertBytesForModel`: gate+up+down, FP32 in the demo =
196,608 B/expert).

**Measured** (scripts/bench-expert-cache-serve.ts, JSON in
`expert-cache-serve-bench-2026-11-29.json`; prompt "The capital of
France is Paris.", 32 prompt ids, 64 decode tokens, §7 stack
schedule + DSpark via `Deepseek41Scheduler`; byte counts
bit-identical across two runs — deterministic routing on random
weights; tok/s median of 3 reps per capacity):

| Capacity (per layer) | Decode bytes/token | Total bytes/token (prefill+decode) | f vs one backbone decode step (5,766,464 B) | tok/s (median) |
|---|---|---|---|---|
| 0 | 1,953,792 | 2,740,224 | 0.3388 | 243.50 |
| 1 | 1,803,264 | 2,534,400 | 0.3127 | 244.52 |
| 2 | 1,139,712 | 1,717,248 | 0.1976 | 245.67 |
| 4 | 549,888 | 841,728 | 0.0954 | 242.70 |
| 8 (full) | 24,576 | 122,880 | 0.0043 | 243.30 |

Token identity held at every capacity (same 64 tokens as the plain
`generateStack` reference). Decode fetch falls 79.5× from C=0 to
C=8 (1,953,792 → 24,576 B/token); total fetch falls 22.3×
(2,740,224 → 122,880). At C=8 the run fetches 40 experts in total
— the 32 backbone experts once each in prefill, the 8 DSpark-stage
experts once each on the first draft — then 852 hits, 0 evictions,
40 experts resident. **tok/s shows no cache effect** (240–246
across capacities in run 1; 194–246 in run 2 — the spread is shared-
host noise): the host is compute-bound (V2), so the win is bytes
moved, exactly as the CED bench found; speed follows only on a
bandwidth-bound fabric. Say so plainly when quoting this.

**Why the served C=0 baseline is higher than the CED bench's.**
The CED bench's decode baseline was 786,432 B/token (2 decoder
layers × 2 experts). The served path runs all 4 backbone layers
per token AND DSpark verify feeds (full backbone steps on
already-emitted tokens) plus the draft block's own MoE — so its
C=0 decode fetch is 1,953,792 B/token, and its f vs one backbone
step is 0.3388 rather than the routed share 0.2728: the extra
0.066 is the verify+draft overhead per token. The cache serves
all three read kinds, which is why the served C=8 decode number
(24,576 B/token) ends up equal to the CED bench's — at full
capacity the only decode misses left are the draft stage's 8
experts, fetched once each across 64 tokens.

**Where the bytes are measured (read before quoting).** At the
ExpertCache seam inside the engine's MoE step, driven by the
scheduler — the same seam the API steps; the HTTP transport adds
no fetch of its own, and the API-level test
(`test/expert-cache-serve.test.ts`) proves the same tokens come
back through the live API with the cache on, with hits visible on
the active scheduler. The counted bytes are FP32 expert bytes
that WOULD cross the slow boundary in a distributed deployment:
on this host the weights sit in RAM after the one-time activation
load, so no bytes cross a real link during generation, and the
loader's `bytesFetched` counts only that one-time load. The demo
model has random weights and only 8 experts per layer, so h(C)
here is a mechanism measurement, not a real-model prediction.

**Caveat that must travel with the C=8 number.** The 32-token
prefill warms ALL 8 experts of every backbone layer, so at C=8
decode backbone reads never miss — the 24,576 B/token is purely
the draft stage's cold experts. On the real model (384 experts
per layer) a prefill warms a small fraction of the routed set and
decode misses dominate; the served-path h(C) on real weights is
still unmeasured, and the 79.5× cut must not be quoted as a
real-model figure.

**Still unmeasured / follow-ups.** Real-model h(C) (the reuse
protocol on real weights / real traffic); the LRU-vs-OPT gap on
the real trace; water-filling across the 40 real layers (the
per-layer capacity function exists, the $h_l$ curves do not);
per-expert range fetch from vRAM (today's miss is served from the
in-memory backing store — the fused gate_up/down tensors block
per-expert reads through `VramWeightLoader.loadTensor`, which is
per-tensor and cached; a live byte-traffic miss needs the range
fetcher); server/mesh integration beyond the single-context
scheduler (one cache per serving context today — no cross-context
or cross-donor sharing, so V9 batching across contexts is not
served by this cache); FP4 gated on perplexity (unchanged).
