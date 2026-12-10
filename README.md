# Endoscopic GI Pathology Classification: Forensic Audit, Multimodal Fusion, Conformal Uncertainty, and Clinical Triage

[![CI](https://github.com/LuppusMint/endoscopic-image-classification/actions/workflows/ci.yml/badge.svg)](https://github.com/LuppusMint/endoscopic-image-classification/actions/workflows/ci.yml)

**Clinical Scope:** Automated four-class classification across upper and lower gastrointestinal tract endoscopy (`Gerd`, `Gerd Normal`, `Polyp`, `Polyp Normal`; $N = 4{,}006$ RGB frames: $2{,}804$ train / $601$ labeled validation / $601$ unlabeled test), reformulated into a leak-free, calibrated, uncertainty-aware clinical triage benchmark reproducible on standard CPU hardware.

---

## Executive Clinical & Methodological Findings

1. **Acquisition Resolution & Peripheral Bezel Shortcut Confounding:**
   Forensic metadata analysis establishes a statistically significant dependence between native image geometry and clinical class ($\chi^2(9) = 385.72,\, p = 1.52 \times 10^{-77}$, Cramér's $V = 0.2141$ on train; $V = 0.2277$ on validation). Exactly **$100.0\%$ ($972/972$)** of `Polyp Normal` frames arrive at `549x510` resolution with negligible black corners ($0.106\%$ train / $0.101\%$ valid), whereas `Gerd`, `Gerd Normal`, and `Polyp` span multiple endoscope processor formats (`557x523`, `576x498`, `720x576`) averaging $2.79\%$–$3.87\%$ dark perimeter bezels. A pixel-blind metadata-only classifier (`Shortcut_RawMetadata`) reaches **0.2850 Macro-F1** ($40.60\%$ accuracy; `0.5457` F1 on `Polyp Normal`) purely from geometry; automated Field-of-View (FOV) lumen cropping reduces post-crop bezel borders by $\ge 93.9\%$ across all classes and collapses the metadata shortcut to **0.1549 Macro-F1**.
2. **Perceptual Near-Duplicate Cross-Fold Leakage:**
   Exact SHA-256 and $64$-bit perceptual dHash ($\text{Hamming} \le 4$) clustering across all $4{,}006$ frames exposes **$74$ near-duplicate clusters within `train`**—of which **$62/74$ ($13$ exact dHash clusters) leaked across folds** under naive `StratifiedKFold(5, seed=42)`—plus $49$ near-duplicate clusters spanning `train` $\leftrightarrow$ `valid` ($96/601$ validation frames) and $2$ exact SHA-256 + $32$ near-duplicate clusters spanning `train` $\leftrightarrow$ `test`. Track B enforces **`StratifiedGroupKFold`** over dHash connected components ($0$ leaked groups) and reports validation metrics on both the full split ($n = 601$) and strictly deduplicated clean frames ($n = 505$).
3. **Counterfactual Border-Crop & Cohort-Level Grad-CAM Spatial Audit:**
   Evaluating the legacy $5$-fold fine-tuned `EfficientNet-B0` checkpoints directly on FOV-cropped frames (`Legacy_EffNetB0_Cropped_TTA`) preserves Macro-F1 (**0.8575** vs **0.8600** raw prob-avg; **0.8534** vs **0.8502** on deduplicated clean validation) while reducing intra-site errors (`52` vs `55`) and increasing pathology specificity (`92.00%` vs `91.14%`). Cohort-averaged `conv_head` Grad-CAM maps confirm $>75\%$ central lumen attention (Border Attribution Ratio `BAR` $= 22.9\% \pm 7.3\%$ raw vs $36.0\%$ uniform perimeter baseline), with statistically significant higher peripheral spread in `Polyp Normal` ($24.7\% \pm 5.5\%$, Kruskal–Wallis $p = 7.65 \times 10^{-6}$, Mann–Whitney $p = 1.52 \times 10^{-4}$).
4. **Refactored Classical Features, Frozen Foundation Fusion, & Calibration:**
   Fixing a legacy BGR-to-RGB color-space inversion bug in CIE $L^*a^*b^*$ and HSV extraction lifts refactored `Classical_LAB_Texton_RBF_SVM` (`filterbank.mat` textons + color pyramid) to **0.7334 Macro-F1**, outperforming frozen `EfficientNet-B0` (`0.7268`). Fusing three frozen foundation probes (`ConvNeXt-Tiny`, `DINOv2 ViT-S/14`, `EfficientNet-B0`) with classical SVM and LightGBM via `StratifiedGroupKFold` achieves **0.8080 Macro-F1** (`Clean_MultiBackbone_Fusion`) with zero fine-tuning; balanced two-branch meta-stacking with FOV-cropped CNN TTA (`Full_Multimodal_Ensemble`) achieves **0.8463 Macro-F1**, best overall **ECE-15 = 0.0272**, highest **Pathology ROC-AUC = 0.9396**, and lowest selective **AURC = 0.0457**.
5. **Distribution-Free Conformal Prediction & Bayes Cost-Sensitive Triage:**
   Out-of-fold Temperature Scaling cuts uncalibrated legacy CNN ECE-15 by $47.4\%$ ($0.0570 \to 0.0300$, $T^* = 1.4595$). **Randomized APS Split Conformal Prediction** satisfies finite-sample coverage at $\alpha = 0.10$ (**92.35%** coverage at mean set size **1.439** for `Clean_MultiBackbone_Fusion`; **94.01%** at **1.384** for `Full_Multimodal_Ensemble`). Under an asymmetric clinical penalty matrix ($C_{\text{FN, Polyp}} = 8.0,\, C_{\text{FN, GERD}} = 4.0,\, C_{\text{FP}} = 1.0$), **Bayes Minimum-Risk** decision rules cut mean clinical cost by **$-45.3\%$** ($0.5674 \to 0.3103$/patient) and elevate **`Polyp` recall to $95.76\%$** ($97.21\%$ overall pathology sensitivity).

---

## Visual Overview

| Forensic Integrity Audit | Multi-Paradigm Benchmark |
| :---: | :---: |
| ![Forensic Audit](reports/figures/01_forensic_shortcut_and_duplicates.png) | ![Multi-Paradigm Benchmark](reports/figures/02_multiparadigm_benchmark_and_ablation.png) |

| Clinical Error Hierarchy | Calibration & Split Conformal Sets |
| :---: | :---: |
| ![Error Hierarchy](reports/figures/03_confusion_hierarchy_and_roc_pr.png) | ![Calibration & Conformal](reports/figures/04_calibration_reliability_and_conformal.png) |

| Risk–Coverage & Bayes Cost Triage | Cohort-Averaged Grad-CAM Spatial Attention |
| :---: | :---: |
| ![Clinical Triage](reports/figures/05_clinical_triage_risk_coverage_and_cost.png) | ![Cohort Grad-CAM](reports/figures/06_gradcam_aggregate_spatial_attention.png) |

*(All six figures present strictly aggregate statistical measurements across cohort partitions; zero clinical patient images or frame filenames are embedded.)*

---

## Empirical Benchmark & Uncertainty Summary

### Multi-Paradigm Validation Comparison ($n = 601$ Full / $n = 505$ Clean Deduplicated)

| Configuration | Track | Valid Macro-F1 [95% CI] | Clean Dedup F1 | Valid Acc | NLL | ECE-15 | Site Acc | Errors (Intra / Cross) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Legacy_EffNetB0_Raw_TTA_ProbAvg` | Track A Legacy | **0.8600** [0.8314, 0.8860] | 0.8502 | **0.8602** | **0.4189** | 0.0424 | **95.17%** | 55 / 29 |
| `Legacy_EffNetB0_Cropped_TTA` | Track A Counterfactual | 0.8575 [0.8270, 0.8838] | **0.8534** | 0.8569 | 0.4432 | 0.0508 | 94.34% | **52** / 34 |
| `Legacy_EffNetB0_Raw_TTA_LogitAvg` | Track A Legacy | 0.8549 [0.8260, 0.8814] | 0.8439 | 0.8552 | 0.4423 | 0.0481 | 95.17% | 58 / 29 |
| **`Full_Multimodal_Ensemble`** | **Track B Hybrid** | **0.8463** [0.8172, 0.8735] | 0.8337 | 0.8453 | 0.4193 | **0.0272** | 94.34% | 59 / 34 |
| `Legacy_EffNetB0_Raw_NoTTA` | Track A Legacy | 0.8420 [0.8108, 0.8688] | 0.8305 | 0.8419 | 0.4727 | 0.0570 | 94.84% | 64 / 31 |
| `Legacy_EffNetB0_Cropped_NoTTA` | Track A Counterfactual | 0.8397 [0.8089, 0.8668] | 0.8298 | 0.8403 | 0.4792 | 0.0539 | 93.84% | 59 / 37 |
| **`Clean_MultiBackbone_Fusion`** | **Track B Clean** | **0.8080** [0.7769, 0.8383] | 0.7923 | 0.8070 | 0.4993 | 0.0326 | 93.01% | 74 / 42 |
| `Frozen_ConvNeXtTiny_Probe` | Track B Clean | 0.7670 [0.7307, 0.8001] | 0.7524 | 0.7704 | 0.6411 | 0.0737 | 92.18% | 91 / 47 |
| `Frozen_DINOv2_Probe` | Track B Clean | 0.7478 [0.7088, 0.7807] | 0.7398 | 0.7504 | 0.6326 | 0.0531 | 91.18% | 97 / 53 |
| `Classical_LAB_Texton_RBF_SVM` | Track B Clean | 0.7334 [0.6971, 0.7659] | 0.7348 | 0.7388 | 0.6653 | 0.0560 | 92.18% | 110 / 47 |
| `Frozen_EfficientNetB0_Probe` | Track B Clean | 0.7268 [0.6891, 0.7614] | 0.7111 | 0.7304 | 0.7850 | 0.1116 | 91.68% | 112 / 50 |
| `Classical_Full_LightGBM` | Track B Clean | 0.6094 [0.5680, 0.6497] | 0.6078 | 0.6306 | 0.9138 | 0.0330 | 87.52% | 147 / 75 |
| `Shortcut_RawMetadata` | Shortcut Audit | 0.2850 [0.2521, 0.3180] | 0.2940 | 0.4060 | 1.2649 | 0.0148 | 58.90% | 110 / 247 |
| `Shortcut_PostCropMetadata` | Shortcut Audit | 0.1549 [0.1315, 0.1808] | 0.1711 | 0.3012 | 1.3562 | 0.0108 | 47.25% | 103 / 317 |

### Clinical Safety, Conformal Guarantee ($\alpha = 0.10$), and Selective Abstention (`AURC`)

| Model | Conformal APS Coverage / Set Size | MAP Cost / Patient | Bayes Min-Risk Cost / Patient | Bayes `Polyp` Recall | Selective AURC |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Clean_MultiBackbone_Fusion` | 92.35% / 1.439 | 0.7230 | 0.4185 (-42.1%) | 92.37% | 0.0640 |
| `Legacy_EffNetB0_Raw_NoTTA` | 93.84% / 1.389 | 0.5982 | 0.4027 (-32.7%) | 94.07% | 0.0558 |
| `Legacy_EffNetB0_Cropped_TTA` | 93.84% / 1.453 | 0.5416 | 0.4085 (-24.6%) | 95.76% | 0.0531 |
| **`Full_Multimodal_Ensemble`** | **94.01% / 1.384** | 0.5674 | **0.3103 (-45.3%)** | **95.76%** | **0.0457** |

---

## Documentation & Executed Notebooks

- **Technical Reports (`docs/`):**
  1. [Mathematical Formulation: Leak-Free Validation, Calibration, Conformal Prediction, and Clinical Cost Triage](docs/01_MATHEMATICAL_FORMULATION_CALIBRATION_AND_CONFORMAL.md)
  2. [Forensic Dataset Integrity Audit: Acquisition Shortcuts, Near-Duplicate Leakage, and Spatial Attribution](docs/02_FORENSIC_AUDIT_SHORTCUTS_AND_LEAKAGE.md)
  3. [Empirical Benchmark, Paired Significance Testing, Calibration, Conformal Sets, and Clinical Triage](docs/03_EMPIRICAL_BENCHMARK_AND_CLINICAL_TRIAGE.md)
- **Executed Analytical Notebooks (`notebooks/`):**
  1. [01 — Forensic Audit & Shortcut Confounding](notebooks/01_forensic_audit_and_shortcut_confounding.ipynb)
  2. [02 — Multi-Paradigm Benchmark & Fusion](notebooks/02_multiparadigm_benchmark_and_fusion.ipynb)
  3. [03 — Calibration, Conformal Sets, Grad-CAM & Triage](notebooks/03_calibration_conformal_gradcam_and_triage.ipynb)

---

## Data Governance, Medical Privacy & Reproducibility

This repository handles restricted clinical endoscopy data originating from an academic curriculum at **Universidad de los Andes (Colombia)**, drawing on curated gastrointestinal endoscopy frames associated with the **GastroEndoNet** clinical collection (`CC BY-NC-ND 4.0` upstream terms). To uphold patient confidentiality, Colombian statutory health-data protections (**Ley 1581 de 2012** / *Habeas Data* for sensitive health-related imagery), and non-redistribution constraints:

1. **Strict Exclusion of Raw Clinical Imagery & Pretrained Checkpoints:** Zero endoscopic photographs (`.jpg`/`.jpeg`), zero model weights (`.pth`), and zero image-level test prediction files (`TestPredictions.csv`) are tracked in Git or published in public artifacts.
2. **Publicly Verifiable Aggregate Science Only:** Every artifact under [`reports/metrics/`](reports/metrics/) and [`reports/figures/`](reports/figures/) undergoes automated CI privacy checks ([`tests/test_artifacts_and_privacy.py`](tests/test_artifacts_and_privacy.py)) verifying zero clinical frame identifiers (`20-char.jpg`), zero EXIF/PII leakage, and zero raw image rendering (`imshow`). Even Grad-CAM diagnostics export only $32 \times 32$ cohort-averaged activation matrices across `118–180` frames per class.
3. **Git History Sanitization:** Legacy repository history containing clinical thumbnail outputs embedded inside exploratory `.ipynb` cells has been purged and replaced with clean code, unit tests, and aggregate numerical evidence.
4. **Authorized Local Reproduction:** Researchers with authorized local copies of `dataset/` (`train/`, `valid/`, `test/`) and `checkpoints/fold_{0..4}_best.pth` can reproduce the full CPU pipeline end-to-end:
   ```bash
   uv venv .venv && source .venv/bin/activate
   uv pip install -r requirements-dev.txt
   python scripts/run_clinical_pipeline.py
   python scripts/build_figures.py
   pytest -q
   ```

---

## Repository Structure

```text
├── .github/workflows/ci.yml      # CPU Ruff + Pytest + privacy gate CI
├── docs/                         # Mathematical derivations, forensic audit & empirical results
├── notebooks/                    # Executed aggregate analysis notebooks (zero raw imagery)
├── reports/
│   ├── figures/                  # 6 publication-grade 300-DPI statistical charts
│   └── metrics/                  # Strict-JSON & CSV verified experimental outputs
├── scripts/
│   ├── run_clinical_pipeline.py  # Reproducible 100% CPU end-to-end Track A + B pipeline
│   └── build_figures.py          # Deterministic figure generator from verified CSV/JSON metrics
├── src/
│   ├── core/                     # Canonical constants, asymmetric clinical cost matrix, strict JSON I/O
│   ├── data/                     # RGB loader, FOV lumen border cropping, dHash graph audit
│   ├── features/                 # Refactored CIE LAB/HSV + filterbank.mat textons + dense HOG
│   ├── models/                   # Frozen timm extractors, legacy B0 audit, StratifiedGroupKFold probes
│   ├── calibration/              # OOF Temperature/Vector Scaling, LAC & Randomized APS, Bayes triage, AURC
│   ├── explainability/           # Cohort Grad-CAM extractor & Border Attribution Ratio (BAR) tests
│   └── reporting/                # Matplotlib statistical visualization suite
├── tests/                        # Synthetic mathematical invariants + privacy/artifact unit tests
├── pyproject.toml
├── requirements.txt / requirements-dev.txt / requirements-ci.txt
└── README.md
```
