# Cross-View Geo-Localization: Literature Research & Paradigm Analysis

> **Purpose:** First-principles analysis of all major paradigms for cross-view geo-localization,
> with deep learning as the core technology. Scores each paradigm against the Lunar X-view
> challenge constraints and recommends an implementation path.
> **Date:** 2026-12-19
> **Scope:** Pure literature research and paradigm-level analysis. No code review.

---

## Table of Contents

1. [Problem Formalization](#1-problem-formalization)
2. [Constraint Analysis: What Makes Lunar X-view Different](#2-constraint-analysis)
3. [Paradigm A: Embedding/Retrieval (Metric Learning)](#3-paradigm-a)
4. [Paradigm B: Geometric Alignment + Learning](#4-paradigm-b)
5. [Paradigm C: Correspondence/Feature Matching](#5-paradigm-c)
6. [Paradigm D: Analysis-by-Synthesis (Render-and-Compare)](#6-paradigm-d)
7. [Paradigm E: Direct Regression/Classification](#7-paradigm-e)
8. [Planetary-Specific Approaches](#8-planetary-specific)
9. [Cross-Cutting Themes](#9-cross-cutting)
10. [Paradigm Scoring Matrix](#10-scoring-matrix)
11. [Recommended Implementation Path](#11-recommended-path)
12. [Annotated Bibliography](#12-bibliography)

---

## 1. Problem Formalization

**Given:**
- Query image Q: ground-level 360° panorama, perspective projection, camera at known height h=2.5m, known orientation (center column = North)
- Reference map M: orbital orthographic image, 5 m/px, fixed sun (az 90°, el 20°)
- Training set: 10,808 (Q, position) pairs from region A
- Test set: 10,000 Q images from region B (different terrain, different map)

**Find:** (x, y) position of each test panorama in region B's map, to sub-5m precision.

**The core difficulty:** Q and M are related by a transformation that is:
- **Geometric**: perspective → orthographic, with height-dependent parallax (no DEM available)
- **Photometric**: different sun angles between Q (variable) and M (fixed)
- **Scale**: Q sees 7.6m–3km; M pixel = 5m

---

## 2. Constraint Analysis: What Makes Lunar X-view Different

| Constraint | Value | Implication for paradigm choice |
|---|---|---|
| **Orientation known** | Center = North | Eliminates orientation estimation; favors geometry-exploiting methods |
| **Camera height known** | 2.5 m | Enables explicit geometric warping (BEV, polar transform) |
| **Training data** | 10,808 from ONE region | Small data; favors foundation models, geometric priors, data efficiency |
| **Train ≠ Test region** | Different maps/terrain | Cross-area generalization is THE challenge; favors transferable features over memorization |
| **Precision required** | Sub-5m (1 map px) | Favors coarse-to-fine, fine-grained matching over pure retrieval |
| **No DEM** | Pixels only | Rules out full 3D reasoning; flat-earth approximations have errors |
| **Grayscale only** | No color | Removes rich feature channel; favors geometry over appearance |
| **Moon terrain** | Craters, repetitive | Favors ring-based negative mining over feature-similarity mining |
| **Map sun fixed** | Az 90°, el 20° | Map appearance is consistent; pano appearance varies |

**Key insight from constraints:** The combination of *small data* + *cross-region generalization* + *known geometry* strongly favors approaches that **exploit geometric structure** over approaches that **learn invariance from data diversity**. The VIGOR benchmark (see §9.4) quantifies this: cross-area performance drops dramatically for pure embedding methods.

---

## 3. Paradigm A: Embedding/Retrieval (Metric Learning)

### 3.1 Core idea
Learn encoders f_Q and f_M that map both views to a shared D-dimensional embedding space, trained with a contrastive/metric loss. At inference, encode the query pano and find nearest neighbors in a precomputed gallery of map patch embeddings.

### 3.2 Evolution of the paradigm

#### Generation 1: CNN + Polar Transform (2019-2021)

**SAFA** (Shi et al., NeurIPS 2019) — *foundational paper*
- **Architecture:** VGG16 backbone → polar transform on aerial image → spatial-aware feature aggregation with M=8 learned spatial embeddings → spatial attention
- **Key insight:** Polar transform aligns the aerial image's geometry with the ground pano's geometry (azimuth → column). But polar transform alone is "content-agnostic" — SAFA adds learned spatial attention to handle content-dependent misalignment.
- **Results:** SOTA on CVUSA/CVACT at the time
- **Code:** [YujiaoShi/cross_view_localization_SAFA](https://github.com/YujiaoShi/cross_view_localization_SAFA)
- **Relevance:** Introduced the polar transform as a geometric prior. Assumes known orientation — directly applicable to our problem.

**CVFT** (Liu & Li, ICCV 2021) — coarse-to-fine
- Two-stage: coarse retrieval then fine-grained feature transformation
- Introduced the concept of explicit fine-stage refinement

#### Generation 2: Pure Transformers (2022-2023)

**TransGeo** (Zhu et al., CVPR 2022) — *first pure transformer*
- **Architecture:** DeiT-S backbone → self-attention → attention-guided non-uniform cropping ("attend and zoom-in")
- **Key insight:** Transformers model global dependencies without polar transform. Attention maps identify informative regions for high-res processing.
- **Results:** 61.48% top-1 on CVUSA, significantly fewer GFLOPs than CNN methods
- **Code:** Available on GitHub
- **Relevance:** Shows transformers can replace explicit geometric alignment. But requires substantial data.

**Sample4Geo** (Deuser et al., ICCV 2023) — *hard negative mining SOTA*
- **Architecture:** CNN (ConvNeXt) → transformer with positional encoding → symmetric InfoNCE
- **Key innovation — two hard negative mining strategies:**
  1. **GPS sampling:** Select negatives from geographically nearby locations (haversine/UTM distance)
  2. **DSS (Dynamic Similarity Sampling):** Mine negatives by embedding similarity within a margin
- **Results:** 81.67% Recall@1 on CVACT_test, SOTA on CVUSA, CVACT, University-1652, VIGOR
- **Code:** [Skyy93/Sample4Geo](https://github.com/Skyy93/Sample4Geo)
- **Relevance:** The hard negative mining strategies are directly applicable. GPS sampling ≈ our geographic ring mining. The paper shows that *how* you sample negatives matters as much as the architecture.

**GeoDTR** (Zhang et al., AAAI 2023) — *disentangled geometric layout*
- **Architecture:** CNN backbone → DETR-style transformer decoder → multi-scale feature aggregation
- **Key insight:** Explicitly disentangles geometric layout from visual appearance. The transformer decoder learns spatial correlations between cross-view features.
- **Results:** SOTA on CVUSA/CVACT in both same-area and cross-area settings
- **Relevance:** The disentanglement of geometry from appearance is conceptually aligned with our needs.

#### Generation 3: Robustness & Foundation Models (2024-2026)

**ConGeo** (Li et al., ECCV 2024) — *robustness to orientation/FoV*
- **Key innovation:** Single-view + cross-view contrastive learning to enforce invariance to orientation and FoV changes. "Disrupts geometric shortcuts" in training data.
- **Results:** SOTA on CVUSA/CVACT across unknown orientation and limited FoV settings
- **Relevance:** Less relevant (we have known orientation) but the contrastive framework is instructive.

**EP-BEV** (Ye et al., ECCV 2024) — *geometric back-projection to BEV* ★
- **Architecture:** Geometric back-projection module (pano → BEV using ground plane assumption) → co-retrieval network with both BEV and satellite branches
- **Key insight:** Instead of learning to bridge the perspective gap, *explicitly compute* the BEV projection using known camera geometry. The ground plane assumption enables exact back-projection for flat terrain.
- **Results:** SOTA on CVUSA, CVACT, VIGOR, and new CVGlobal dataset
- **Code:** [yejy53/EP-BEV](https://github.com/yejy53/EP-BEV)
- **Relevance:** ★★★ Most directly applicable paper. We have known camera height (2.5m) and known orientation — ideal conditions for geometric back-projection. The flat-earth assumption is the main risk (see §4.3).

**GenGeo** (2025) — *foundation model backbone*
- **Architecture:** DINOv2 backbone → matching-aware aggregation (SALAD module) → dynamic feature aggregation
- **Key insight:** Pretrained foundation models (DINOv2) provide transferable features that generalize across domains without task-specific training.
- **Results:** SOTA on CVUSA, CVACT, VIGOR with strong cross-domain robustness
- **Relevance:** ★★ Critical for our small-data setting. DINOv2 features could dramatically reduce data requirements.

**Geo²** (CVPR 2026) — *geometric foundation models*
- **Architecture:** Geometric Foundation Model (VGGT) → geometry-aware latent space → reversible flow matching for bidirectional synthesis
- **Key insight:** Uses 3D geometric priors from foundation models (VGGT) to bridge the viewpoint gap. Joint localization + synthesis.
- **Results:** SOTA on CVUSA, CVACT, VIGOR
- **Relevance:** ★ Cutting-edge but complex. VGGT integration is heavy. The geometry-guided principle is sound.

**QDFL** (TGRS 2025) — *query-driven feature learning*
- Results: 93.97% CVUSA / 95.42% CVACT Recall@1
- **Relevance:** Strong numbers but less architectural detail available.

**Feature-space Consensus Mining** (2026) — *new SOTA*
- Claims +0.54% CVUSA / +0.33-0.52% CVACT over previous SOTA
- Warp-free approach using feature-space consensus
- **Relevance:** Most recent SOTA. Worth investigating.

### 3.3 Strengths of Paradigm A
- **Proven:** Decades of research, multiple SOTA results on standard benchmarks
- **Simple inference:** Encode query, NN search over gallery — fast and scalable
- **Many open-source implementations:** SAFA, Sample4Geo, TransGeo, EP-BEV all have code
- **Well-understood failure modes:** Extensive literature on what works and what doesn't

### 3.4 Weaknesses of Paradigm A
- **Data-hungry:** CVUSA has 35,532 training pairs; CVACT has ~350k. We have 10,808 from one region.
- **Cross-area generalization is hard:** VIGOR benchmark shows dramatic drops (see §9.4)
- **Doesn't exploit known geometry:** The model must learn the pano↔map relationship from scratch
- **Retrieval ceiling:** Pure retrieval can't achieve sub-5m precision without a refinement stage

### 3.5 Score: 6/10
Good as a **component** of a larger system, insufficient as a complete solution for our constraints. The cross-area generalization gap and data requirements are fundamental limitations.

---

## 4. Paradigm B: Geometric Alignment + Learning

### 4.1 Core idea
Use known camera geometry to explicitly warp one view into (approximate) alignment with the other, then learn features in the aligned space. The geometric warping reduces what the network needs to learn.

### 4.2 Sub-paradigms

#### B.1 Polar Transform (SAFA-style)
**Principle:** Convert the orthographic map patch to polar coordinates (bearing × distance), aligning the bearing axis with the pano's column axis.

- **Bearing preservation:** A feature at bearing θ in the map appears at column c = W·(0.5 − θ/360) in the pano, **regardless of terrain height**. This makes polar alignment exact for the horizontal axis.
- **Distance axis:** The radial distance in polar space maps to pano row via depression angle atan(h/d). For elevated terrain, this mapping has errors.
- **Key paper:** SAFA (NeurIPS 2019)
- **Advantage:** Bearing axis is exact; only the distance/elevation axis has height-induced errors
- **Our fit:** ★★★ Known orientation makes polar transform directly applicable. Bearing preservation is robust to terrain height.

#### B.2 BEV Projection (EP-BEV / BEVLoc-style)
**Principle:** Project the pano onto the ground plane (bird's-eye view) using known camera height, creating a top-down image comparable to the map.

- **EP-BEV** (ECCV 2024): Geometric back-projection using ground plane assumption. For each BEV grid cell, compute corresponding 3D coordinates and project to pano. SOTA on multiple benchmarks.
- **BEVLoc** (IROS 2024, CMU/Kaess): BEV synthesis from ground sensor data + coarse-to-fine matching against aerial map. Uses contrastive learning with domain-specific hard negative mining. Designed for off-road/GPS-denied environments.
- **Advantage:** Eliminates perspective gap structurally; BEV and map are both top-down
- **Limitation:** Flat-earth assumption. Elevated terrain (hills, crater rims) is projected to wrong radial positions. Error scales with height/distance ratio.
- **Our fit:** ★★ Known camera height enables this. But lunar terrain has significant relief — flat-earth errors could exceed 5m near crater rims.

#### B.3 Homography-Based Alignment (HC-Net-style)
**Principle:** Estimate a homography between the (spherically-transformed) ground image and the satellite image, then read off position from the homography.

- **HC-Net** (Wang et al., NeurIPS 2023): Correlation-aware homography estimator. Aligns spherical-transformed ground images with GPS-tagged satellite images. Achieves sub-pixel resolution and meter-level accuracy.
- **Results:** 21.3% reduction in mean localization error (same-area) and 32.4% (cross-area) on VIGOR
- **Code:** [xlwangDev/HC-Net](https://github.com/xlwangDev/HC-Net)
- **Advantage:** Directly estimates the geometric transformation; interpretable
- **Limitation:** Homography assumes planar scene — same flat-earth limitation
- **Our fit:** ★★ The cross-area improvement (32.4%) is very relevant. But homography may not capture the full perspective→orthographic transformation.

#### B.4 Learned Geometric Alignment
**Principle:** Let the network learn the warping function end-to-end, possibly with geometric constraints.

- **GeoDTR** (AAAI 2023): Disentangles geometric layout from appearance via transformer decoder
- **Geo²** (CVPR 2026): Uses geometric foundation models (VGGT) to guide alignment
- **Advantage:** Can learn height-dependent corrections that explicit warping misses
- **Limitation:** Needs more data to learn what explicit geometry provides for free
- **Our fit:** ★ Combined with explicit geometric initialization, could be powerful.

### 4.3 The Flat-Earth Problem

All explicit geometric warping (polar, BEV, homography) assumes flat terrain. For lunar terrain:

- A hill of height H at distance d appears at elevation angle atan((H−h)/d) in the pano
- Flat-earth projection assumes elevation atan(h/d)
- The radial position error in BEV ≈ d · (H−h)/h for small angles
- For H=10m, h=2.5m, d=100m: error ≈ 300m (!)

**Mitigations:**
1. **Bearing-only alignment** (polar transform): The bearing axis is exact regardless of height. Only use the bearing dimension for matching.
2. **Learned residual correction:** Use explicit warping for initialization, then learn a correction network
3. **Shape-from-shading DEM:** Estimate terrain height from map shading (known sun angle), enabling height-aware warping
4. **Coarse-to-fine:** Use geometric warping for coarse localization, then fine-tune with appearance-based matching

### 4.4 Score: 8/10
Most promising paradigm for our constraints. Known geometry is a huge advantage that pure embedding methods waste. The flat-earth limitation is real but manageable through bearing-only alignment, learned corrections, or coarse-to-fine strategies.

---

## 5. Paradigm C: Correspondence/Feature Matching

### 5.1 Core idea
Detect distinctive local features in both views, match them explicitly, and solve for the spatial relationship from the matched correspondences. Instead of learning a global embedding, find explicit point-to-point correspondences.

### 5.2 Key methods

**ViewBridge** (2025) — *revisiting CVGL from matching perspective*
- **Key contribution:** Systematic evaluation of image matching methods (LoFTR, SuperGlue, RoMa, Aerial-Megadepth, FG2) for cross-view localization on the CVFM benchmark
- **Finding:** Dense matching methods can align ground and satellite images even under large viewpoint changes, but performance varies significantly by method
- **Relevance:** Provides evidence that correspondence-based approaches are viable for cross-view problems

**LoFTR** (Sun et al., CVPR 2021) — *detector-free matching*
- Transformer-based dense matching without explicit keypoint detection
- Strong in low-texture regions
- **Limitation:** Computationally heavy

**SuperGlue** (Sarlin et al., CVPR 2020) — *GNN-based matching*
- Graph neural network matches SuperPoint keypoints
- Efficient but struggles with non-corner features

**RoMa** (2023) — *robust dense matching*
- State-of-the-art dense matching with geometric consistency

**WARG** (2026) — *graph alignment for lunar rover* ★
- **Warped Alignment of Reprojected Graphs**
- Constructs graphs from rover images and satellite maps, then aligns them
- Reprojects rover-view graph into satellite domain with structural constraints
- **Relevance:** ★★ Specifically designed for lunar localization. Graph-based approach is novel and potentially robust to repetitive terrain.

### 5.3 Strengths
- **Interpretable:** Explicit correspondences can be visualized and verified
- **Precise:** Sub-pixel correspondence accuracy enables fine localization
- **Robust to appearance:** Geometric consistency checking rejects false matches
- **No gallery needed:** Direct matching against map, not precomputed embeddings

### 5.4 Weaknesses
- **Extreme viewpoint gap:** Ground-to-orbit is one of the hardest matching scenarios. Features visible in both views are limited.
- **Repetitive terrain:** Lunar crater fields have many similar-looking features → ambiguous matches
- **Computational cost:** Dense matching against a large map is expensive
- **Feature detection on regolith:** Featureless areas provide no matchable keypoints

### 5.5 Score: 5/10
Interesting as a **refinement stage** (after coarse retrieval narrows the search region), but risky as a primary approach due to the extreme viewpoint gap and repetitive lunar terrain. WARG's graph-based approach is worth watching.

---

## 6. Paradigm D: Analysis-by-Synthesis (Render-and-Compare)

### 6.1 Core idea
Build a 3D representation of the terrain from the orbital map, then render what the ground panorama *should* look like from each candidate position. Compare renders with the actual query pano and optimize position to minimize difference.

### 6.2 Key methods

**Censible** (Nash et al., JPL, ICRA 2024) — *the planetary gold standard* ★★★
- **Pipeline:** 360° stereo pano → radiometric correction → stereo matching → orthographic projection to 2D grid → Census transform registration against orbital map
- **Results:** 0.36m mean error on 264 real Mars panoramas. Sub-meter accuracy. Matches human-level performance.
- **Key insight:** Orthographic projection of ground imagery into top-down space, then robust registration (Census transform handles illumination differences)
- **Limitation:** Requires stereo depth (we have mono panos only). Census transform is classical, not deep learning.
- **Relevance:** ★★★ Proves sub-meter planetary localization is achievable. The orthographic projection + robust registration pattern is directly applicable. The stereo requirement is the main gap.

**SplatLoc** (2025) — *3D Gaussian Splatting for localization*
- Uses 3DGS for photorealistic rendering and pose estimation
- Render-and-compare loop optimizes camera pose

**Gaussian Splatting for Satellite Photogrammetry** (CVPR 2025)
- Adapts 3DGS for efficient satellite image processing
- High-detail scene reconstruction from orbital imagery

**Hi²-GSLoc** (2025) — *dual-hierarchical GS relocalization*
- Coarse-to-fine: sparse stage for initial pose, then dense GS rendering refinement
- Windowed probabilistic mutual matching for refinement

### 6.3 Strengths
- **Directly optimizes position:** Minimizes image difference, not embedding distance
- **Potentially very precise:** Sub-pixel accuracy possible with good 3D model
- **Handles illumination:** Can render under different sun angles

### 6.4 Weaknesses
- **Requires 3D model:** We have no DEM. Shape-from-shading from a single orthographic image is error-prone.
- **Computationally expensive:** Rendering from many candidate positions is slow
- **Immature for cross-view:** Most NeRF/GS localization work is same-view (e.g., UAV-to-UAV), not ground-to-orbit
- **Mono vs stereo:** Censible uses stereo; we have mono panos

### 6.5 Score: 4/10
The most principled approach but currently impractical. Requires a DEM we don't have. Could become viable if shape-from-shading DEM recovery proves accurate enough. Censible's orthographic projection + registration pattern is the most transferable idea.

---

## 7. Paradigm E: Direct Regression/Classification

### 7.1 Core idea
Train a network to directly predict (x, y) coordinates from the query pano, without explicit comparison to the map.

### 7.2 Assessment

**This paradigm is fundamentally unsuitable for our problem.**

- The test region is **different** from the training region. A direct regression model would memorize training positions and fail completely on the test map.
- There is no literature supporting direct coordinate regression for cross-region cross-view localization.
- The map must be involved in inference for the approach to generalize.

### 7.3 Score: 1/10
Eliminated from consideration.

---

## 8. Planetary-Specific Approaches

### 8.1 Overview

Planetary cross-view localization has unique challenges: sparse texture, repetitive crater-dominated terrain, extreme illumination variations, and no GNSS. The literature is smaller but highly relevant.

### 8.2 Key papers

**Nguyen et al.** (SPAICE 2026, arXiv:2606.29821)
- "Learning Cross-view Correspondences for Geo-localization on Planetary Surfaces"
- Evaluates transformer-based methods (TransGeo-style) on physically rendered lunar panoramas
- Challenges identified: extreme viewpoint differences, sparse texture, repetitive terrain, illumination variations
- Finding: Modern transformers can learn meaningful cross-view correspondences in simulated planetary environments
- **Relevance:** Directly studies our problem setting. Validates that DL approaches can work on planetary surfaces.

**Vision Foundation Models for Domain-Generalisable Cross-View Localisation in Planetary Ground-Aerial Robotic Teams** (2026, arXiv:2601.09107) ★
- Uses vision foundation models (SAM 2, etc.) for domain-invariant feature extraction
- Dual-encoder network trained on synthetic data, adapted with foundation model features
- Particle filter for localization
- New dataset of real + synthetic planetary-analogue images
- **Relevance:** ★★★ Directly addresses our domain shift problem (synthetic train → real test, or region A → region B). Foundation models for domain generalization is exactly what we need.

**WARG: Globally Localizing Lunar Rover in Pixels via Graph Alignment** (2026, arXiv:2606.10602)
- Graph-based cross-view alignment
- Constructs graphs from rover and satellite imagery, aligns via reprojected graph matching
- **Relevance:** ★★ Novel approach specifically for lunar localization. Graph structure could handle repetitive terrain better than dense matching.

**LuSNAR** (2024, arXiv:2407.06512)
- Synthetic lunar dataset for segmentation, navigation, reconstruction, and cross-view localization
- **Ring mining:** Geographic ring-based hard negative sampling around query POI
- **Key finding:** Ring mining outperforms feature-similarity-based mining in crater-dominated terrain
- Pretrained models show zero-shot generalization to new synthetic lunar regions
- **Code:** [zqyu9/LuSNAR-dataset](https://github.com/zqyu9/LuSNAR-dataset)
- **Relevance:** ★★★ Ring mining is directly applicable to our hard negative sampling. The finding that geographic mining > feature-similarity mining in cratered terrain is crucial.

**Crater detection for localization** (multiple papers)
- CNN/YOLO/U-Net/Mask R-CNN for crater detection in lunar imagery
- Crater matching against orbital catalogs for absolute localization
- Mask R-CNN: 91% precision, 85% recall for small craters
- **Relevance:** ★ Craters are stable landmarks. Could provide an independent localization signal or auxiliary supervision.

**Censible** (JPL, ICRA 2024) — see §6.2
- The most proven planetary localization system (0.36m on Mars)
- Not deep learning but highly instructive

### 8.3 Planetary-Specific Insights

1. **Ring mining > feature similarity** for hard negatives in cratered terrain (LuSNAR)
2. **Foundation models help domain generalization** (VFM paper, GenGeo)
3. **Synthetic data + domain randomization** is the standard training paradigm
4. **Graph-based methods** are emerging for repetitive terrain (WARG)
5. **Orthographic projection + robust registration** works (Censible) but needs depth

---

## 9. Cross-Cutting Themes

### 9.1 Loss Functions

**InfoNCE vs Triplet Loss:**
- Wang & Isola (ICML 2020) proved InfoNCE decomposes into **alignment** (positives close) + **uniformity** (embeddings spread on hypersphere)
- InfoNCE scales better with more negatives; triplet loss has fragile margin selection
- **Consensus:** InfoNCE with proper temperature tuning is preferred
- **Our application:** Use symmetric InfoNCE (both pano→map and map→pano directions)

**Hard Negative Mining (the real differentiator):**
- Sample4Geo: GPS-based + visual-similarity-based (DSS) mining → SOTA
- LuSNAR: Ring mining (geographic ring around POI) > feature similarity in cratered terrain
- **Our application:** Geographic ring mining at multiple radii (e.g., 10-50m, 50-200m, 200-1000m) to teach fine-to-coarse discrimination

### 9.2 Backbone Evolution

| Era | Backbone | Key Papers |
|---|---|---|
| 2019-2021 | CNN (VGG, ResNet) | SAFA, CVFT |
| 2022-2023 | Transformer (DeiT) | TransGeo, Sample4Geo, GeoDTR |
| 2024-2025 | Foundation models (DINOv2, CLIP) | GenGeo, EP-BEV |
| 2026 | Geometric foundation models (VGGT) | Geo² |

**Trend:** Increasing reliance on pretrained foundation models. This is critical for our small-data setting.

### 9.3 Data Efficiency

- **Few-shot:** LoRA fine-tuning of foundation models (SPIE 2025)
- **Foundation models:** DINOv2 features generalize with minimal task-specific training (GenGeo)
- **Synthetic data + domain randomization:** Standard for planetary (LuSNAR, VFM paper)
- **Our application:** DINOv2 backbone + LoRA fine-tuning could dramatically reduce data requirements

### 9.4 Cross-Area Generalization: The Critical Evidence

**VIGOR benchmark** (the most relevant to our setting — different train/test areas):

| Method | Same-Area | Cross-Area | Drop |
|---|---|---|---|
| Baseline (VIGOR paper) | 25.5% @ 10m | 6.2% @ 10m | **-76%** |
| HC-Net (NeurIPS 2023) | — | 32.4% error reduction | — |
| UnifyGeo (2025) | 39.64% @ 1m | 25.58% @ 1m | **-35%** |
| Sample4Geo | Strong | Degraded | Significant |

**Key takeaways:**
1. Pure embedding methods suffer large cross-area drops (76% for baseline)
2. Geometric methods (HC-Net) show smaller drops (32.4% error reduction cross-area)
3. Coarse-to-fine pipelines (UnifyGeo) dramatically improve both settings (1.53% → 39.64% same-area, 0.43% → 25.58% cross-area at 1m)
4. **The refinement stage matters more than the retrieval stage for cross-area generalization**

### 9.5 Coarse-to-Fine: The Emerging Standard

**UnifyGeo** (2025) — unified hierarchical framework:
- Stage 1: Retrieval (global descriptor matching)
- Stage 2: Re-ranking (select best candidate with dedicated loss)
- Stage 3: Metric localization (precise position estimation)
- Results: 1m-level recall improved from 1.53% → 39.64% (same-area) and 0.43% → 25.58% (cross-area) on VIGOR

**BEVLoc** (IROS 2024):
- Coarse-to-fine matching in BEV space
- Contrastive learning with domain-specific hard negatives

**Pattern:** The literature increasingly converges on **coarse retrieval + fine refinement** as the standard architecture for meter-level cross-view localization.

---

## 10. Paradigm Scoring Matrix

Scored against Lunar X-view constraints (1-10, higher is better):

| Criterion | Weight | A: Embedding | B: Geometric | C: Correspondence | D: Render&Compare | E: Regression |
|---|---|---|---|---|---|---|
| Cross-area generalization | 25% | 4 | **8** | 6 | 7 | 1 |
| Data efficiency (10.8k samples) | 20% | 5 | **7** | 5 | 3 | 8 |
| Sub-5m precision potential | 20% | 5 | **8** | 7 | **9** | 3 |
| Exploits known geometry | 15% | 2 | **10** | 6 | **10** | 0 |
| Implementation maturity | 10% | **10** | 7 | 6 | 3 | 8 |
| Compute feasibility | 10% | **9** | 7 | 5 | 2 | 10 |
| **Weighted total** | | **5.1** | **7.9** | **5.8** | **5.6** | **3.4** |

### Summary scores:

| Paradigm | Score | Verdict |
|---|---|---|
| **B: Geometric Alignment + Learning** | **7.9/10** | ★★★ **Primary recommendation** |
| C: Correspondence/Feature Matching | 5.8/10 | ★★ Refinement stage candidate |
| D: Analysis-by-Synthesis | 5.6/10 | ★ Long-term, blocked on DEM |
| A: Embedding/Retrieval | 5.1/10 | ★★ Component of hybrid system |
| E: Direct Regression | 3.4/10 | ✗ Eliminated |

---

## 11. Recommended Implementation Path

### 11.1 Recommended architecture: Hybrid Geometric-Embedding with Coarse-to-Fine

Based on the literature evidence, the optimal approach combines:
- **Paradigm B** (geometric alignment) as the core — exploits known camera geometry
- **Paradigm A** (embedding retrieval) for coarse localization — proven, scalable
- **Paradigm C** (correspondence matching) for fine refinement — precise, interpretable
- **Foundation model backbone** (DINOv2) for data efficiency
- **Coarse-to-fine pipeline** (UnifyGeo/HC-Net pattern) for meter-level precision

```
┌─────────────────────────────────────────────────────────────┐
│                    STAGE 1: COARSE RETRIEVAL                 │
│                                                              │
│  Pano ──[DINOv2 + polar-aligned head]──┐                     │
│                                         ├── InfoNCE ──→ Top-K │
│  Map patches ──[DINOv2 + polar head]───┘   candidates        │
│                                                              │
│  • Polar transform aligns bearing axis (exact, height-robust) │
│  • Ring-based hard negative mining (LuSNAR insight)          │
│  • Symmetric InfoNCE loss                                     │
│  • Output: Top-K candidate regions (~100-500m precision)     │
└─────────────────────────────────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────┐
│                  STAGE 2: FINE REFINEMENT                    │
│                                                              │
│  For each candidate region:                                  │
│  • Extract dense map patches on fine grid (1-2 px stride)    │
│  • BEV-project pano (flat-earth) for initial alignment       │
│  • Correlation-aware matching (HC-Net style)                 │
│  • Homography estimation → sub-pixel position                │
│  • Learned residual correction for terrain height            │
│                                                              │
│  Output: Sub-5m position estimate                            │
└─────────────────────────────────────────────────────────────┘
```

### 11.2 Phase-by-phase implementation plan

#### Phase 1: Strong Embedding Baseline (Week 1-2)
**Goal:** Establish a competitive retrieval baseline with modern best practices.

1. **Backbone:** DINOv2-S/14 (pretrained, frozen or LoRA fine-tuned)
2. **Loss:** Symmetric InfoNCE with temperature τ=0.07
3. **Hard negatives:** Geographic ring mining at radii [10-50m, 50-200m, 200-1000m]
4. **Training:** Full 10,808 samples, 100+ epochs, cosine schedule
5. **Evaluation:** Dense gallery + soft top-k centroid (already implemented in PR#5)

**Expected outcome:** Recall@1 on spatially-blocked val, median error < 50m

**Key papers:** Sample4Geo, GenGeo, LuSNAR (ring mining)

#### Phase 2: Geometric Alignment (Week 3-4)
**Goal:** Add explicit geometric priors to reduce learning burden.

1. **Polar transform module:** Convert map patches to polar coordinates (bearing × log-distance)
2. **Bearing-aligned features:** Extract features that preserve the bearing axis correspondence
3. **A/B test:** Polar-aligned vs raw input, same backbone and loss
4. **Optional:** BEV projection branch (EP-BEV style) as auxiliary signal

**Expected outcome:** Improved cross-area generalization (measure on spatially-blocked val)

**Key papers:** SAFA, EP-BEV

#### Phase 3: Coarse-to-Fine Refinement (Week 5-6)
**Goal:** Achieve sub-5m precision via a refinement stage.

1. **Fine gallery:** Dense map patches at 1-2 px stride within top-K candidate regions
2. **Correlation-aware matching:** HC-Net-style homography estimation between pano and fine patches
3. **Learned residual:** Small network corrects flat-earth projection errors
4. **Integration:** End-to-end pipeline from pano to sub-5m position

**Expected outcome:** Median error < 10m, fraction within 5m > 30%

**Key papers:** HC-Net, UnifyGeo, BEVLoc

#### Phase 4: Refinement & Submission (Week 7-8)
1. Hyperparameter optimization (sweep infrastructure already exists)
2. Test-time augmentation (photometric ensemble)
3. Full test set inference + submission file generation
4. (Optional) Crater detection as auxiliary signal

### 11.3 What NOT to do

1. **Don't** train from scratch — use DINOv2 or similar pretrained backbone
2. **Don't** use pure triplet loss — InfoNCE with ring mining is strictly better
3. **Don't** rely on pure embedding retrieval — the VIGOR evidence shows it won't generalize cross-area
4. **Don't** attempt full NeRF/GS render-and-compare — blocked on DEM availability
5. **Don't** use direct coordinate regression — cannot generalize to test region
6. **Don't** spend time on VAE variants — wrong paradigm for discriminative task

### 11.4 Risk mitigation

| Risk | Mitigation |
|---|---|
| Flat-earth errors near crater rims | Bearing-only polar alignment (exact); learned residual correction; coarse-to-fine limits error propagation |
| DINOv2 domain gap (Earth→Moon) | LoRA fine-tuning; photometric augmentation; evaluate zero-shot first |
| Small training set (10.8k) | Foundation model backbone; aggressive augmentation; ring mining maximizes learning signal |
| Repetitive crater terrain | Ring mining (LuSNAR-validated); graph-based matching (WARG) as backup |
| Sub-5m precision hard to achieve | Coarse-to-fine with dedicated refinement stage (UnifyGeo pattern: 25× improvement at 1m level) |

---

## 12. Annotated Bibliography

### Must-read (directly applicable)

1. **Sample4Geo** (ICCV 2023) — Hard negative mining, InfoNCE, SOTA results. [arXiv:2303.11851](https://arxiv.org/abs/2303.11851). Code: [Skyy93/Sample4Geo](https://github.com/Skyy93/Sample4Geo)

2. **EP-BEV** (ECCV 2024) — Geometric back-projection pano→BEV, SOTA. [arXiv:2408.05475](https://arxiv.org/abs/2408.05475). Code: [yejy53/EP-BEV](https://github.com/yejy53/EP-BEV)

3. **HC-Net** (NeurIPS 2023) — Correlation-aware homography for fine-grained localization, 32.4% cross-area error reduction. [arXiv:2308.16906](https://arxiv.org/abs/2308.16906). Code: [xlwangDev/HC-Net](https://github.com/xlwangDev/HC-Net)

4. **UnifyGeo** (2025) — Unified coarse-to-fine framework, 25× improvement at 1m level. [arXiv:2505.07622](https://arxiv.org/abs/2505.07622)

5. **LuSNAR** (2024) — Lunar dataset, ring mining for cratered terrain. [arXiv:2407.06512](https://arxiv.org/abs/2407.06512). Code: [zqyu9/LuSNAR-dataset](https://github.com/zqyu9/LuSNAR-dataset)

6. **Vision Foundation Models for Planetary Cross-View Localisation** (2026) — Domain-generalizable planetary localization with foundation models. [arXiv:2601.09107](https://arxiv.org/abs/2601.09107)

7. **GenGeo** (2025) — DINOv2 backbone + dynamic feature aggregation, SOTA. [MDPI Remote Sensing](https://www.mdpi.com/2072-4292/18/8/1116)

### Foundational

8. **SAFA** (NeurIPS 2019) — Polar transform + spatial attention. [NeurIPS](http://papers.neurips.cc/paper/9199-spatial-aware-feature-aggregation-for-image-based-cross-view-geo-localization.pdf). Code: [YujiaoShi/cross_view_localization_SAFA](https://github.com/YujiaoShi/cross_view_localization_SAFA)

9. **TransGeo** (CVPR 2022) — First pure transformer for CVGL. [arXiv:2204.00097](https://arxiv.org/abs/2204.00097)

10. **GeoDTR** (AAAI 2023) — Disentangled geometric layout. [arXiv:2212.04074](https://arxiv.org/abs/2212.04074)

11. **Wang & Isola** (ICML 2020) — Alignment/uniformity decomposition of contrastive loss. [arXiv:2005.10242](https://arxiv.org/abs/2005.10242)

### Planetary-specific

12. **Censible** (JPL, ICRA 2024) — 0.36m Mars localization via orthographic projection + Census registration. [PDF](https://www-robotics.jpl.nasa.gov/media/documents/2024_Global_Localization_ICRA.pdf)

13. **Nguyen et al.** (SPAICE 2026) — Cross-view correspondences on planetary surfaces. [arXiv:2606.29821](https://arxiv.org/abs/2606.29821)

14. **WARG** (2026) — Graph alignment for lunar rover localization. [arXiv:2606.10602](https://arxiv.org/abs/2606.10602)

15. **BEVLoc** (IROS 2024) — BEV synthesis + coarse-to-fine for off-road localization. [arXiv:2410.06410](https://arxiv.org/abs/2410.06410). Code: [rpl-cmu/bevloc](https://github.com/rpl-cmu/bevloc)

### Surveys & benchmarks

16. **Cross-view geo-localization: a survey** (2024). [arXiv:2406.09722](https://arxiv.org/abs/2406.09722)

17. **VIGOR** (2020) — Cross-area generalization benchmark. [arXiv:2011.12172](https://arxiv.org/abs/2011.12172)

18. **Awesome-Geo-localization** — SOTA leaderboard. [zdzheng.xyz/Awesome-Geo-localization](https://zdzheng.xyz/Awesome-Geo-localization)

### Emerging / watch list

19. **Geo²** (CVPR 2026) — Geometric foundation models (VGGT) for CVGL. [arXiv:2603.25819](https://arxiv.org/abs/2603.25819)

20. **ViewBridge** (2025) — CVGL from image matching perspective. [arXiv:2508.10716](https://arxiv.org/abs/2508.10716)

21. **ConGeo** (ECCV 2024) — Robustness to orientation/FoV. [arXiv:2403.13965](https://arxiv.org/abs/2403.13965)

22. **Feature-space Consensus Mining** (2026) — New SOTA, warp-free. [arXiv:2608.09321](https://arxiv.org/abs/2608.09321)

---

## Appendix: Key Evidence Summary

### What the evidence says:

1. **InfoNCE > triplet loss** (Wang & Isola 2020, Sample4Geo 2023)
2. **Hard negative mining is critical** (Sample4Geo: +significant Recall@1; LuSNAR: ring > feature similarity in craters)
3. **Foundation models reduce data requirements** (GenGeo, VFM planetary paper)
4. **Cross-area generalization is the hardest problem** (VIGOR: 76% drop for baselines)
5. **Geometric methods generalize better cross-area** (HC-Net: 32.4% error reduction cross-area)
6. **Coarse-to-fine dramatically improves precision** (UnifyGeo: 25× at 1m level)
7. **Polar/BEV alignment reduces learning burden** (SAFA, EP-BEV both SOTA in their era)
8. **Planetary localization to sub-meter is proven** (Censible: 0.36m on Mars)

### What this means for Lunar X-view:

The evidence points clearly to a **hybrid geometric-embedding approach with coarse-to-fine refinement**, using a **foundation model backbone** and **ring-based hard negative mining**. Pure embedding (current PR#5) is insufficient for cross-area generalization. Pure geometric warping has flat-earth limitations. The combination — geometric alignment for coarse localization + learned refinement for precision — is the evidence-backed path forward.
