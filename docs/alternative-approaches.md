# Alternative Approaches — Reassessment, Ranked Survey, and CPU Prototype Results

Date: 2027-01-02 · Branch: `Nicola17/alternative-approaches` (from `origin/main` @ aecebea) · Status: CPU investigation complete; GPU work blocked pending coordinator clearance

## 0. Scope and constraints (from tasking)

- Reassess the current cross-view embedding + kNN read-out strategy and the
  investigation in **draft PR #7** (read via the GitHub API, branch
  `openevolve-integration`, **not merged**).
- Survey solution families suitable for the actual lunar-x-view data and ESA
  scoring, grounded in this repository's data, labels, map metadata, challenge
  rules, and experimental evidence — not generic claims.
- Rank by expected impact, evidence, compute cost, implementation risk.
- Propose small discriminating experiments with baselines and official metrics;
  implement lightweight **CPU** prototypes where the data allows.
- **No GPU jobs or heavy training** until the coordinator reports the GPU free.
- Read-only access to `C:\Users\nicol\lunar-x-view\solution` and its data; no
  writes there, no writes to its MLFlow database. All generated artifacts live
  in this workspace's gitignored `cache/`.
- No LLM credentials: OpenEvolve (PR #7) cannot run; a **credential-free NumPy
  optimizer** is implemented here instead (§7).

---

## 1. Reassessment of the current strategy

**Current strategy:** two-tower encoders (panorama + 64×64 map patch) → shared
128-d embedding (InfoNCE) → kNN over a stride-32 px (160 m) map-patch gallery →
soft top-k centroid read-out, scored with the official penalty
(`src/localization.py`, `src/scoring.py`; notes §12–§13).

### 1.1 What the existing evidence says

| Evidence | Source | Finding |
|---|---|---|
| Full-01 triplet baseline | notes §14–§15 | official mean penalty 0.9999/pano ≈ leaderboard bottom cluster (~9,999/10,000) |
| exp1 InfoNCE (conv) | notes §15–§16 | strongly better than triplet (Wilcoxon p<0.0001) but loc soft median still 2,590 m, official 0.9990 |
| exp2 hybrid VAE | notes §15–§16 | mixed; pair retrieval significantly worse than exp1; not adopted |
| exp4 pretrained ResNet-18 | notes §18 | pair metrics significantly better (p≈1e-6), gallery metrics mixed/worse |
| PR #7 phase-1 baseline | PR #7 §12 (read via GitHub) | frozen exp1 embeddings: official mean penalty **0.99976792** val / 0.99930643 confirmation — near chance |
| Grid ceiling analysis | notes §16 | 160 m gallery stride: perfect-argmax ceiling mean penalty 0.805; grid blocks the 5 m free radius (0.3% of positions) |
| Scale-vs-fundamentals review | notes §17 | public evidence points to scale/representation; **geometry exploitation (known center=North orientation) untested by us and undisclosed by others** |

### 1.2 New evidence from this investigation (CPU prototypes, §6)

1. **The embedding, not the read-out, is the bottleneck.** Oracle-rank
   diagnostic on frozen embeddings: the gallery position nearest to the true
   (x, y) sits at median similarity-rank **≥ 128** (outside the precomputed
   top-128 for ≥ 50% of queries); only **9.5% (exp1) / 8.7% (exp4)** of queries
   have it in the top-10. A read-out can only re-weight neighbors the embedding
   already surfaced.
2. **Read-out tuning gains are marginal and do not generalize.** A seeded
   search over 7 read-out families × 600 candidates improved the val split
   0.9998 → 0.9943, but on the held-out confirmation split the best searched
   read-out (0.9862) was **worse than plain top-1 argmax (0.9804)** — the search
   overfits the val split, and at near-chance embedding quality the current
   default (soft centroid k=10, τ=0.05) is itself **worse than argmax** on both
   splits (val 0.9998 vs 0.9953; conf 0.9993 vs 0.9804). Averaging ~10
   near-random positions rarely lands within the 100 m penalty knee, while
   argmax occasionally does.
3. **Pretraining pair-gains do not transfer to real localization.** Under an
   identical read-out and identical splits/gallery, exp4 (ImageNet-pretrained
   ResNet-18) is **not better** than exp1 (scratch conv) on the official
   metric: confirmation top-1 0.9947 vs 0.9804 (exp1 better), oracle
   frac_top10 8.7% vs 9.5%. This confirms notes §18's mixed gallery results
   with a controlled, independent comparison.
4. **Even a perfect matcher is grid-capped.** Ceilings computed on the frozen
   gallery: perfect argmax → mean penalty 0.808 (median 65 m); perfect top-10
   set + centroid → 0.371 (median 20 m). The 160 m grid must be refined for the
   endgame (5 m = 1 px), but at current km-scale errors it is secondary.

### 1.3 Verdict

The embedding + retrieval paradigm remains the right **coarse** stage, but the
current instantiation is **matcher-limited**: the encoders do not yet surface
the correct map neighborhood for ~90% of queries. Read-out engineering
(PR #7's evolution target) is real but second-order — worth keeping as polish,
not as the main line. The largest untested levers, in order:

1. **Geometry exploitation** — known orientation (center column = North) and
   known camera height (2.5 m) are given by the challenge and unused
   (notes §17; algorithm-assessment §5 Tier 2). Bearing-aligned (polar)
   representations make the horizontal axis exact and height-robust
   (algorithm-assessment §2.4b).
2. **Negative mining re-calibrated to the scoring** — current hard negatives at
   400–1000 m never practice the 5–100 m discrimination the penalty rewards
   (algorithm-assessment ISSUE-1; Sample4Geo ring mining).
3. **Input resolution** — the 200×81 cache destroys near-field detail
   (algorithm-assessment §2.5, ISSUE-4); the verified 800×81 cache and
   `configs/exp5_resnet18_infonce_800x81.yaml` are ready for the GPU machine.

---

## 2. Survey of solution families (grounded in this repo)

Data facts that constrain every family (notes §2–§4, algorithm-assessment §2):
10,808 labeled panos (6965×706 grayscale, 2.5 m camera height, center=North,
varying sun); train map 1594×3942 px @ 5 m/px (~8.0×19.7 km), fixed sun
(az 90°, el 20°, from image-right); labels in meters, median NN spacing
~82–131 m; **test region is a different map** (ROI4, 2.7× larger); scoring:
0 ≤ 5 m, 1 ≥ 100 m, exponential between; no GPS/DEM/time — pixels only.

| # | Family | Repo-grounded evidence | Compute | Risk | Verdict |
|---|---|---|---|---|---|
| A | **Geometry-aware alignment** (polar/bearing-aligned patch representation; BEV; skyline) | Orientation + camera height known [official]; bearing axis exact & height-robust (alg-assess §2.4b); skyline signal measured but unused (§2.4); SAFA/EP-BEV/BEVLoc literature (lit-review §3–§4); **untested by us** (notes §17) | GPU training (moderate) | Medium: flat-earth vertical errors near elevated terrain (§2.4b–c); polar transform mitigates | **Rank 1** — biggest untested lever |
| B | **Metric-learning variants on current architecture**: ring hard-negative mining (10–200 m), higher pano resolution (800×81), larger embed dim, longer training | ISSUE-1 (negatives mis-calibrated); §2.5/ISSUE-4 (resolution); exp5 config + cache ready; exp1 proved loss choice matters (InfoNCE ≫ triplet) | GPU (exp5-sized runs) | Low | **Rank 2** — cheapest high-evidence wins |
| C | **Multi-scale / hybrid retrieval with re-ranking** (coarse 160 m → fine 40 m → sub-pixel; second-stage matcher) | §16 grid ceilings; this PR §1.2(4): perfect-matcher ceiling 0.37 on current grid; standard modern pipeline (lit-review §11) | Gallery rebuild (CPU-feasible for conv; GPU for ResNet) + optional trained re-ranker | Medium | **Rank 3** — necessary for endgame, secondary now |
| D | **Self-supervised / foundation backbones** (DINOv2-S/14 etc.) | 10.8k samples, cross-region shift favor transferable features (lit-review §2, §11); implementation-plan Phase 1 | GPU | Low-medium | **Rank 4** — combine with A/B |
| E | **Read-out optimization** (NumPy optimizer now; OpenEvolve if credentials appear) | This PR §1.2(2): marginal, val-overfitting; PR #7 contract validated | CPU, seconds/eval | Low | **Rank 5** — polish, not main line |
| F | **Classical template / skyline matching** (NCC on bearing-aligned polar patches; illumination-invariant skyline profiles) | Map sun fixed vs pano sun varies → photometric normalization needed; skyline invariant to pano sun (alg-assess §2.4); Censible proves registration-style localization on planetary surfaces | **CPU-cheap** | Medium (illumination, repetitive terrain) | **Rank 6** — worth one CPU discriminating experiment as a non-learned reference |
| G | **Local/keypoint matching** (LoFTR/SuperGlue-style; crater landmark catalogs) | Moon is crater-dominated (alg-assess §4.2, Matthies et al.); refinement-stage role (lit-review paradigm C, 5.8/10) | Heavy (GPU) | High | Deferred — refinement stage after A–C |
| H | **Direct map-cell classification / coordinate regression** | Lit-review scored 3.4/10: cross-area generalization poor, 5 m = 1 px over ~6M cells infeasible as flat classification; regression ignores the map at inference | GPU | High | Low as standalone; coarse-cell classification only as stage 1 of C |
| I | **Temporal / sequence modeling** | **Ruled out by the data**: `labels.csv` is `panorama_id,x,y` — no timestamps, no trajectories; panos are independent renders with independently varying local time [official] | — | — | Not applicable |
| J | **Generative (VAE) latents** | exp2 mixed, significantly worse pair retrieval (notes §16); exp3 canceled; ISSUE-6 | GPU | Medium | Evidence against; drop |

---

## 3. Ranked summary

| Rank | Approach | Expected impact | Evidence strength | Compute cost | Implementation risk |
|---|---|---|---|---|---|
| 1 | Geometry-aware bearing-aligned representation (polar) + InfoNCE | Very high (untested fundamental lever) | Strong (official geometry + literature + measured signals) | GPU training | Medium |
| 2 | Ring negative mining (10–200 m) + 800×81 panos on current arch | High | Direct (ISSUE-1, §2.5, exp5 ready) | GPU (config ready) | Low |
| 3 | Coarse-to-fine gallery + re-ranking | High (endgame) | Strong (§16 + this PR ceilings) | CPU gallery / GPU re-ranker | Medium |
| 4 | Foundation-model backbone (DINOv2) | Medium-high | Literature + data-efficiency argument | GPU | Low-medium |
| 5 | Read-out optimization (NumPy / OpenEvolve) | Low now (proven marginal) | This PR §1.2(2) | CPU seconds | Low |
| 6 | Classical template/skyline matching baseline | Unknown (reference point) | Measured signals, untested | CPU-cheap | Medium |
| 7 | Keypoint/crater matching (refinement) | Medium (late stage) | Literature | Heavy | High |
| 8 | Direct regression / cell classification | Low standalone | Evidence against | GPU | High |
| — | Temporal modeling | n/a | Ruled out by data | — | — |
| — | VAE latents | Low | Evidence against (exp2) | GPU | Medium |

---

## 4. Discriminating experiments

Official metric everywhere: **mean official penalty** (`src/scoring.py`) on the
spatially-blocked val split (seed 42) and the held-out confirmation split
(seed 123, 0 overlap), plus `loc/*` metrics via `scripts/evaluate.py` for
trained models. Baselines are the current defaults.

### Executed in this investigation (CPU prototypes, §6)

- **E1 — Read-out search + oracle diagnostics** (frozen exp1 & exp4 embeddings).
  Baseline: current default soft centroid (k=10, τ=0.05). 600 seeded candidates
  over 7 families. *Result:* val 0.9998→0.9943 (exp1) but confirmation best
  0.9862 < top-1 argmax 0.9804; oracle rank median ≥128 ⇒ embedding-limited.
- **E2 — Backbone A/B under identical read-out** (exp1 conv vs exp4 pretrained
  ResNet-18, best checkpoints, same splits/gallery/read-outs). *Result:* no
  transfer of pair-metric gains; exp1 ≥ exp4 on official metric on both splits.
- **E3 — Gallery grid sensitivity** (exp1 embeddings, 160 m vs 80 m stride,
  identical read-outs). *Result:* see §6.4 — confirms the grid is secondary at
  current matcher quality (analytic ceilings already predicted this).

### Proposed next (small, discriminating)

- **E4 — Geometry A/B (needs GPU):** polar/bearing-aligned map-patch
  representation vs raw patch, everything else fixed to the exp1 protocol.
  Baseline: exp1 (conv InfoNCE, 200×81, 400–1000 m negatives). Leading
  indicators: oracle frac_top10 (frozen-embedding diagnostic, CPU-cheap to
  compute after each run), val/median_error_m; decision metric: loc official
  mean penalty on val + confirmation.
- **E5 — Negative-mining A/B (needs GPU):** hard negatives at 400–1000 m
  (current) vs geographic rings at 10–50 / 50–200 / 200–1000 m (Sample4Geo-style),
  patch overlap guarded. Same protocol otherwise. Decision metric: loc official
  mean penalty; watch in-batch neighbor contradictions (ISSUE-2).
- **E6 — Classical reference (CPU-cheap, can run before GPU):** skyline-profile
  and/or photometric-normalized polar-template matching on a val subset.
  Establishes a non-learned reference point and tests whether illumination-
  invariant signals carry localization information at all. Baseline: chance
  (map-center prior) and the exp1 frozen top-1 numbers from E1.

---

## 5. OpenEvolve vs the credential-free NumPy optimizer

- **OpenEvolve (PR #7):** design validated (evaluator contract, regression
  guards, frozen-embedding phase 1 complete, 31/31 checks). **Blocked**: not
  installed in the project venv and no LLM provider credentials exist in the
  environment. Keep the phase-1 contract ready; revisit if the owner provides
  an API key, a local LLM endpoint, or installs the package.
- **Credential-free NumPy optimizer (this PR, `prototypes/readout_optimizer.py`):**
  deterministic seeded random search + local refinement over read-out families,
  scoring candidates directly with the official penalty against frozen
  embeddings (top-K lists precomputed once → milliseconds per candidate). No
  LLM, no network, no credentials. Used for E1–E3 above. It searches
  strategies/hyperparameters, not arbitrary code — that is OpenEvolve's niche
  if credentials ever appear. Recommended division of labor: NumPy optimizer
  now for read-out + gallery-config search; OpenEvolve later for code-logic
  evolution of the read-out block under PR #7's guards.

---

## 6. CPU prototype results (this branch)

All artifacts in gitignored `cache/`; code in `prototypes/` (committed).
Environment: project venv Python 3.12, torch 2.14.1, **CPU only**
(`CUDA_VISIBLE_DEVICES` cleared; device hardcoded `cpu`; batch ≤ 64,
num_workers=0, float32). Live checkout used strictly read-only; its MLFlow DB
never touched (no logger constructed).

### 6.1 Frozen-embedding extraction (`prototypes/extract_frozen.py`)

Generalized from PR #7's script (any checkpoint + config). Validated by
**bitwise reproduction** of PR #7's exp1 frozen artifacts (all arrays
`bitwise_equal=True`), then used to freeze:

| Prefix | Checkpoint | Queries (val/conf) | Gallery | Notes |
|---|---|---|---|---|
| `exp1` | exp1-infonce `best-epoch=12.ckpt` (sha f8ef7bcd…) | 1589 / 1187 | 5856 @ 160 m | bitwise-identical to PR #7 |
| `exp4` | exp4-resnet18-infonce `best-epoch=06.ckpt` (sha fa303118…) | 1589 / 1187 | 5856 @ 160 m | `model.pretrained=false` override (state_dict overwrites init; avoids weight download) |
| `exp1s16` | exp1-infonce `best-epoch=12.ckpt` | 1589 / 1187 | 23,328 @ 80 m | grid-sensitivity run (E3) |

Determinism checks passed on every extraction (bitwise-identical re-encoding).
Note: notes §18 mentions `best-epoch=15.ckpt` for exp4; the on-disk checkpoint
directory contains `best-epoch=06.ckpt` as the monitored best
(`val/median_error_m`), which is what was extracted.

### 6.2 Read-out optimizer (`prototypes/readout_optimizer.py`) + tests

- 11/11 unit tests pass (`prototypes/test_readout_optimizer.py`): penalty
  equivalence vs `src/scoring.py` (max diff 0.0); soft-centroid equivalence vs
  `src/localization.py: knn_localize` (float32/64 tolerance); metrics
  equivalence vs `localization_metrics`; all 8 read-out families finite;
  top-1 == argmax; PR #7 baseline reproduction (0.99976792); search determinism
  under fixed seed; ceiling sanity.
- Search: 400 random + 200 refinement candidates, seed 0, over 7 families
  (soft centroid, uniform top-k, power, trimmed, geometric median, consensus,
  distance-decay) + top-1.

### 6.3 E1/E2 results — official mean penalty (lower better)

| Read-out | exp1 val | exp1 conf | exp4 val | exp4 conf |
|---|---|---|---|---|
| **Current default** soft centroid (k=10, τ=0.05) | 0.999768 | 0.999306 | 0.999375 | 0.999561 |
| Top-1 argmax | **0.995329** | **0.980432** | 0.997453 | **0.994666** |
| Best searched (600 candidates) | 0.994306 (trimmed k=11) | 0.986222 | 0.995632 (consensus k=41) | 0.996083 |
| Oracle rank of true-nearest gallery pos: median / frac in top-10 | ≥128 / 9.5% | — | ≥128 / 8.7% | — |
| Ceiling: perfect argmax (grid floor) | 0.808 | — | 0.808 | — |
| Ceiling: perfect top-10 set + centroid | 0.371 | — | 0.371 | — |

Reading: (a) the default read-out is beatable by argmax at this embedding
quality; (b) searched read-outs overfit val (conf worse than argmax);
(c) exp4 ≈ exp1 on the honest metric — pretraining pair-gains do not transfer;
(d) oracle ranks prove the embedding is the bottleneck; (e) ceilings prove the
160 m grid caps even a perfect matcher at 0.37–0.81.

### 6.4 E3 results — gallery grid sensitivity (exp1 embeddings, 160 m vs 80 m stride)

Same checkpoint, same query embeddings, same read-outs; only the gallery grid
changed (stride 32 px → 16 px, 5,856 → 23,328 positions):
| Read-out | 160 m val | 160 m conf | 80 m val | 80 m conf |
|---|---|---|---|---|
| Current default soft centroid (k=10, τ=0.05) | 0.999768 | 0.999306 | 0.999593 | 0.998180 |
| Top-1 argmax | 0.995329 | 0.980432 | 0.996325 | **0.958040** (frac≤100 m: 5.7% → 10.7%) |
| Best searched | 0.994306 | 0.986222 | 0.993158 | 0.961517 (frac≤100 m: 13.0%) |
| Ceiling: perfect argmax (grid floor) | 0.808 | — | **0.528** | — |
| Ceiling: perfect top-10 set + centroid | 0.371 | — | **0.159** | — |

Reading: the finer grid helps on the confirmation split (top-1 0.9804 → 0.9580,
frac≤100 m doubles) but is flat on val — mixed signals again indicate split
noise at near-chance quality, and the gain is small relative to the gap to the
leaders (0.0). This confirms notes §16 prediction (3): at km-scale matcher
errors the grid is secondary; it becomes binding only near the 100 m scale.
(Caveat: oracle-rank fractions are not comparable across gallery sizes — 4×
more positions mechanically lowers them; 80 m frac_top10 = 5.3% vs 9.5% at
160 m says nothing about matcher quality.)

### 6.5 Checks run

- Extraction: bitwise reproduction of PR #7 artifacts; determinism checks on
  all three extractions; checkpoint sha256 + config identity recorded in
  `cache/*_extraction_metadata.json`.
- Optimizer: 11/11 unit tests (above); baseline reproduction of PR #7's
  measured 0.99976792 / 2496.34 m within tolerance.
- No GPU use: `CUDA_VISIBLE_DEVICES=""` on every run; device hardcoded `cpu`.
- No writes to the live checkout or its MLFlow DB (verified: extraction writes
  only to this workspace's `cache/`; no MLFlow logger constructed).
- Secret scan: no credentials in any committed file (optimizer is pure
  NumPy + stdlib).

---

## 7. Files changed

| File | Content |
|---|---|
| `docs/alternative-approaches.md` | This document: reassessment, ranked survey, experiments, prototype results, OpenEvolve/NumPy options |
| `prototypes/extract_frozen.py` | CPU-only frozen-embedding extraction, generalized from PR #7 (any checkpoint/config); read-only live checkout; outputs to `cache/` |
| `prototypes/readout_optimizer.py` | Credential-free NumPy read-out optimizer: 8 read-out families, oracle-rank diagnostics, ceilings, seeded random + local search, official penalty scoring |
| `prototypes/test_readout_optimizer.py` | 11 unit tests: equivalence vs `src/scoring.py` / `src/localization.py`, PR #7 baseline reproduction, determinism, ceiling sanity |

Generated artifacts (gitignored `cache/`, not committed): frozen `.npz` sets
(`exp1`, `exp4`, `exp1s16`), extraction metadata JSONs, search result JSONs
(`readout_search_exp1.json`, `readout_search_exp4.json`, …), copies of PR #7's
frozen artifacts for bitwise validation.

---

## 8. Resource needs and blockers

- **GPU (blocked by tasking):** E4/E5 need training runs. `configs/exp5_resnet18_infonce_800x81.yaml` and the verified 800×81 cache are ready; notes §18 estimate ~11 min per 20-epoch run on the laptop MPS, faster on the GPU machine. **No GPU job was launched** — waiting for the coordinator's explicit clearance.
- **LLM credentials (blocked):** OpenEvolve evolution runs need an API key or local LLM endpoint; none available. The NumPy optimizer covers read-out/gallery search meanwhile.
- **CPU (available now):** E6 classical reference; gallery rebuilds for conv checkpoints (~minutes); read-out searches (seconds); frozen-embedding extraction (~1–5 min per checkpoint).
- **Unverified:** `test.zip` download/extraction state and test-map illumination (notes §11) — matters for any future submission pipeline, not for this investigation.
- **Admin [official rules]:** AI-agent use must be disclosed on the Kelvins Discussion board before any submission; agents may not submit (notes §5).

## 9. Recommended next steps

1. Coordinator clears the GPU → run E4 (polar A/B) and E5 (ring negatives),
   optionally combined with the ready exp5 800×81 config; evaluate with
   `scripts/evaluate.py` on val + confirmation and compute the oracle-rank
   diagnostic on the resulting frozen embeddings (CPU-cheap) to verify the
   matcher actually improved.
2. Meanwhile on CPU: E6 classical reference; adopt a better default read-out
   only after re-validation through `scripts/evaluate.py` (this PR's evidence
   says argmax > current soft-centroid default at near-chance quality, but the
   read-out should be re-tuned once the matcher improves — do not bake in
   near-chance-optimal hyperparameters).
3. Keep PR #7's OpenEvolve contract ready; if credentials appear, phase-1
   read-out evolution can start from the frozen sets produced here.
4. For any serious eval, rebuild the gallery at 80 m or 40 m stride (E3
   numbers in §6.4 quantify the expected gain) and report grid ceilings
   alongside results (notes §16 practice).
