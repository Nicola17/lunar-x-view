# ResNet newmodel — Full Test Cache & Inference Results

**Date:** 2027-01-02
**Branch:** `dinov3-test-adapter` @ `d833b27` (draft PR #16, stacked on PR #15)
**Status:** Full 10,000-pano inference completed on CPU. Official submission JSON built and validated. **NOT submitted** — human-only action.

---

## 1. Checkpoint & Config Identity

| Item | Value |
|------|-------|
| Checkpoint | `C:/Users/nicol/orca/workspaces/solution/alternative-approaches/checkpoints/newmodel-resnet18-infonce-800x81-lr5e4/best-epoch=11.ckpt` (read-only) |
| Checkpoint epoch | 11 (best by `val/median_error_m`) |
| Config | `C:/Users/nicol/orca/workspaces/solution/alternative-approaches/configs/newmodel_resnet18_infonce_800x81_lr5e4.yaml` (read-only) |
| Architecture | ResNet-18 towers, InfoNCE loss, embed_dim=128, BN neck, ImageNet norm |
| Training differences vs exp5 | lr 1e-3 → 5e-4, max_epochs 20 → 30 (cosine schedule stretched) |
| Test map | `C:/Users/nicol/Synology/SynologyDrive/development/lunar-x-view/test_extracted/test/map` (read-only) |
| Test panoramas (source) | `C:/Users/nicol/Synology/SynologyDrive/development/lunar-x-view/test_extracted/test/panoramas` (read-only, 10,000 PNGs) |

---

## 2. Preflight Verification

- Git branch `dinov3-test-adapter` clean at `d833b27`, up to date with origin.
- Project venv: `C:/Users/nicol/lunar-x-view/solution/.venv` (Python 3.12.16, torch 2.14.1+cu130, pytorch_lightning 2.6.6).
- Checkpoint loads: epoch 11, global_step 3456, 252 state_dict keys, ResNet-18 architecture confirmed (first conv 64×3×7×7, BN neck 128-d).
- Config/checkpoint paths verified to exist (read-only).
- Test map: 2136×10794 px, bounds x=[−5310, 5370], y=[−26990, 26980] m.
- Test panoramas source: exactly 10,000 PNGs (00001.png … 10000.png).
- Resource check at start: 5.4 GB RAM free / 17.1 GB total, 136 GB disk free, RTX 4070 idle.

---

## 3. Smoke Test (8 panos, CPU, batch 8, capped gallery 500)

**Command:**
```bash
python scripts/test_inference.py \
    --checkpoint "C:/Users/nicol/orca/workspaces/solution/alternative-approaches/checkpoints/newmodel-resnet18-infonce-800x81-lr5e4/best-epoch=11.ckpt" \
    --config "C:/Users/nicol/orca/workspaces/solution/alternative-approaches/configs/newmodel_resnet18_infonce_800x81_lr5e4.yaml" \
    --config configs/test_inference.yaml \
    --test-map-dir "C:/Users/nicol/Synology/SynologyDrive/development/lunar-x-view/test_extracted/test/map" \
    --pano-cache-dir cache/test_panoramas_800x81 \
    --output-dir cache/resnet_newmodel_smoke \
    --max-panoramas 8 --device cpu --batch-size 8 \
    --gallery-stride-px 32 --gallery-patch-size 64 --gallery-max-positions 500
```

**Result: PASS**

| Metric | Value |
|--------|-------|
| Checkpoint epoch | 11 (loads correctly) |
| Panoramas encoded | 8/8 |
| Gallery positions | 500 (capped) |
| Within map bounds | 8/8 |
| Top-1 similarity | mean=0.6766, min=0.5658, max=0.8346 |
| Elapsed | 5.4 s |

ResNet behavior confirmed intact after DINOv3 adapter integration (PR #16). No regression.

---

## 4. Full Test Cache Build (10,000 images, 800×81)

**Command (docs/test-inference-pipeline.md §9.2 command A):**
```bash
python scripts/build_test_cache.py \
    --input "C:/Users/nicol/Synology/SynologyDrive/development/lunar-x-view/test_extracted/test/panoramas" \
    --output cache/test_panoramas_800x81 \
    --max-dim 800 --aniso 1 --resample box --limit 10000 --allow-full
```

**Result: PASS**

| Check | Result |
|-------|--------|
| File count | exactly 10,000 (00001.png … 10000.png) |
| Dimensions | all (81, 800) mode L — verified on samples + full build-in verification |
| Size on disk | 243 MB (expected ~247 MB) |
| Determinism | re-convert 00001.png → identical SHA-256 |
| ID set match | OK (matches input selection) |
| Build-in per-file verification | all dims=OK, sha256 recorded, spot_px recorded |
| Source Synology dir | untouched (read-only) |

Representative SHA-256 checksums (first 16 hex chars):
| File | SHA-256 |
|------|---------|
| 00001.png | `9481937f550caebc…` |
| 02501.png | `2a5b07490b6dfa7f…` |
| 05001.png | `b4f5f1a97084d137…` |
| 07501.png | `365a630176c1f8a9…` |
| 10000.png | `bf4a8a2ab7f814dc…` |

---

## 5. Full Inference (10,000 panos, CPU, batch 64, stride-32 gallery)

**Command (PR #15 pattern with newmodel checkpoint/config):**
```bash
python scripts/test_inference.py \
    --checkpoint "C:/Users/nicol/orca/workspaces/solution/alternative-approaches/checkpoints/newmodel-resnet18-infonce-800x81-lr5e4/best-epoch=11.ckpt" \
    --config "C:/Users/nicol/orca/workspaces/solution/alternative-approaches/configs/newmodel_resnet18_infonce_800x81_lr5e4.yaml" \
    --config configs/test_inference.yaml \
    --test-map-dir "C:/Users/nicol/Synology/SynologyDrive/development/lunar-x-view/test_extracted/test/map" \
    --pano-cache-dir cache/test_panoramas_800x81 \
    --output-dir cache/resnet_newmodel_test_inference \
    --max-panoramas 10000 --allow-full --device cpu --batch-size 64 \
    --gallery-stride-px 32 --gallery-patch-size 64 --top-k 10
```

**Result: PASS**

| Metric | Value |
|--------|-------|
| Panoramas encoded | 10,000/10,000 |
| Gallery positions | 21,840 (stride 32 px, patch 64 px) |
| Gallery build time | 27.4 s |
| Pano encoding time | 179.0 s (batch 64, num_workers=0) |
| Total elapsed | 213.2 s (~3.6 min) |
| Within map bounds | **10000/10000** |
| x range | [−5077.7, 4012.9] m (map x: [−5310, 5370]) |
| y range | [−24832.4, 18897.6] m (map y: [−26990, 26980]) |

### Top-1 Similarity Distribution (n=10,000)

| Statistic | Value |
|-----------|-------|
| mean | 0.7521 |
| min | 0.4963 |
| p25 | 0.7152 |
| p50 (median) | 0.7556 |
| p75 | 0.7916 |
| max | 0.9001 |
| >0.99 (collapse risk) | 0 (0.00%) |
| <0.10 (near-zero) | 0 (0.00%) |

**Interpretation:** Healthy distribution — no embedding collapse (0% near 1.0), no dead predictions (0% near 0). Mean 0.75 with good spread (0.50–0.90) indicates discriminative embeddings. Compare to smoke run (mean 0.68 on 8 panos with capped 500-position gallery); the full 21,840-position gallery yields higher similarities as expected.

### Resource Usage During Run

| Resource | Start | During encoding | End |
|----------|-------|----------------|-----|
| RAM free | 5.5 GB | 4.1 GB (min observed) | 5.4 GB |
| RAM threshold | — | never below 2.5 GB | — |
| Disk free | 136 GB | — | 136 GB |

---

## 6. Official Submission JSON

**Command:**
```bash
python scripts/make_submission.py \
    --predictions cache/resnet_newmodel_test_inference/test_predictions_raw.json \
    --test-pano-dir "C:/Users/nicol/Synology/SynologyDrive/development/lunar-x-view/test_extracted/test/panoramas" \
    --test-map-dir "C:/Users/nicol/Synology/SynologyDrive/development/lunar-x-view/test_extracted/test/map" \
    --output cache/resnet_newmodel_submission_official.json
```

**Result: VALID**

| Check | Result |
|-------|--------|
| Entries found | 10,000 |
| Entries expected | 10,000 |
| Issues | 0 |
| All coordinates finite | yes (0 non-finite) |
| All in ROI4 bounds | yes (0 out-of-bounds) |
| Deterministic output | yes — identical SHA-256 on re-run |
| File size | 796,737 bytes (~778 KB) |
| SHA-256 | `a0a29f693891767f123239a75eb3c4529f4e60e216eebe67c49133cb494aa317` |

Sample entries:
```json
"00001.png": {"x": -1279.783935546875, "y": -2824.759521484375}
"05000.png": {"x": 98.5613784790039, "y": -10546.068359375}
"10000.png": {"x": 1556.29931640625, "y": -12715.1787109375}
```

---

## 7. Artifact Paths (all in gitignored `cache/`)

| Artifact | Path |
|----------|------|
| Full test cache (10,000 PNGs, 243 MB) | `cache/test_panoramas_800x81/` |
| Smoke inference output | `cache/resnet_newmodel_smoke/` |
| Smoke report | `cache/resnet_newmodel_smoke/test_inference_report.txt` |
| Full inference raw predictions | `cache/resnet_newmodel_test_inference/test_predictions_raw.json` (1.85 MB) |
| Full inference report | `cache/resnet_newmodel_test_inference/test_inference_report.txt` |
| Official submission JSON | `cache/resnet_newmodel_submission_official.json` (778 KB) |
| Submission validation report | `cache/resnet_newmodel_submission_official.validation_report.txt` |

---

## 8. Limitations & Notes

1. **No accuracy claims.** Test panoramas have no labels. All numbers above are prediction statistics only (bounds compliance, similarity distributions). No error, penalty, or leaderboard metric can be computed on the test region.
2. **Train/val proxy metrics do not measure test performance.** The test region (ROI4) is a different geographic area with a different map. Any median-error numbers from `scripts/evaluate.py` measure train-region generalization only.
3. **CPU-only run.** All inference was done on CPU (batch 64, num_workers=0). GPU would reduce times by ~10–50× but was not authorized for this run.
4. **Stride-32 gallery.** The 21,840-position gallery at stride 32 px (160 m spacing) is the coarsest standard grid. Finer strides (16 px = 87,230 pos, 8 px = 348,920 pos) are available for ablation once justified.
5. **Submission is human-only.** The official JSON at `cache/resnet_newmodel_submission_official.json` is validated and ready for human review. AI agents may not submit to Kelvins or post to discussions. Mandatory AI disclosure on Discussion #121 is required for final ranking eligibility.
6. **No external writes.** All generated files stayed in this workspace's gitignored `cache/`. Synology source, live checkout, and alternative-approaches workspace were treated as read-only throughout.

---

## 9. Reproduction

All commands are documented in sections 3–6 above. The full pipeline (cache → inference → submission) takes ~10 minutes on CPU from scratch. The cache build is incremental (skips existing files), so re-running is fast.
