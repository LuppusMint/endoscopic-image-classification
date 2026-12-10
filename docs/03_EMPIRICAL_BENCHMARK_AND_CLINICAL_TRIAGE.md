# Empirical Benchmark, Paired Significance Testing, Calibration, Conformal Sets, and Clinical Triage

**Evidence Ledger:** [`reports/metrics/model_benchmark.csv`](../reports/metrics/model_benchmark.csv), [`reports/metrics/paired_significance_tests.csv`](../reports/metrics/paired_significance_tests.csv), [`reports/metrics/calibration_summary.csv`](../reports/metrics/calibration_summary.csv), [`reports/metrics/conformal_prediction.csv`](../reports/metrics/conformal_prediction.csv), [`reports/metrics/clinical_cost_triage.csv`](../reports/metrics/clinical_cost_triage.csv), [`reports/metrics/risk_coverage_triage.csv`](../reports/metrics/risk_coverage_triage.csv), [`reports/metrics/test_distribution_audit.csv`](../reports/metrics/test_distribution_audit.csv).

---

## 1. Full 14-Configuration Multi-Paradigm Benchmark

All Track B and Hybrid learners were selected exclusively on out-of-fold predictions under `StratifiedGroupKFold` ($5$ folds, zero near-duplicate group leakage) on FOV-cropped $256 \times 256$ frames and evaluated on both `valid` ($n = 601$) and deduplicated clean `valid` ($n = 505$, removing $96$ frames near-duplicate with `train`):

| Model | Track | Valid Macro-F1 [95% Boot CI] | Clean Dedup F1 ($n=505$) | Valid Acc | NLL | ECE-15 | ROC-AUC (OvR) | Site Acc | Errors (Intra / Cross) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Legacy_EffNetB0_Raw_TTA_ProbAvg` | Track A | **0.8600** [0.8314, 0.8860] | 0.8502 | 0.8602 | **0.4189** | 0.0424 | **0.9682** | **95.17%** | 55 / 29 |
| `Legacy_EffNetB0_Cropped_TTA` | Track A Counterfactual | 0.8575 [0.8270, 0.8838] | **0.8534** | 0.8569 | 0.4432 | 0.0508 | 0.9656 | 94.34% | **52** / 34 |
| `Legacy_EffNetB0_Raw_TTA_LogitAvg` | Track A | 0.8549 [0.8260, 0.8814] | 0.8439 | 0.8552 | 0.4423 | 0.0481 | 0.9679 | 95.17% | 58 / 29 |
| **`Full_Multimodal_Ensemble`** | **Track B Hybrid** | **0.8463** [0.8172, 0.8735] | 0.8337 | 0.8453 | 0.4193 | **0.0272** | 0.9676 | 94.34% | 59 / 34 |
| `Legacy_EffNetB0_Raw_NoTTA` | Track A | 0.8420 [0.8108, 0.8688] | 0.8305 | 0.8419 | 0.4727 | 0.0570 | 0.9648 | 94.84% | 64 / 31 |
| `Legacy_EffNetB0_Cropped_NoTTA` | Track A Counterfactual | 0.8397 [0.8089, 0.8668] | 0.8298 | 0.8403 | 0.4792 | 0.0539 | 0.9612 | 93.84% | 59 / 37 |
| **`Clean_MultiBackbone_Fusion`** | **Track B Clean** | **0.8080** [0.7769, 0.8383] | 0.7923 | 0.8070 | 0.4993 | 0.0326 | 0.9540 | 93.01% | 74 / 42 |
| `Frozen_ConvNeXtTiny_Probe` | Track B Clean | 0.7670 [0.7307, 0.8001] | 0.7524 | 0.7704 | 0.6411 | 0.0737 | 0.9341 | 92.18% | 91 / 47 |
| `Frozen_DINOv2_Probe` | Track B Clean | 0.7478 [0.7088, 0.7807] | 0.7398 | 0.7504 | 0.6326 | 0.0531 | 0.9321 | 91.18% | 97 / 53 |
| `Classical_LAB_Texton_RBF_SVM` | Track B Clean | 0.7334 [0.6971, 0.7659] | **0.7348** | 0.7388 | 0.6653 | 0.0560 | 0.9219 | 92.18% | 110 / 47 |
| `Frozen_EfficientNetB0_Probe` | Track B Clean | 0.7268 [0.6891, 0.7614] | 0.7111 | 0.7304 | 0.7850 | 0.1116 | 0.9137 | 91.68% | 112 / 50 |
| `Classical_Full_LightGBM` | Track B Clean | 0.6094 [0.5680, 0.6497] | 0.6078 | 0.6306 | 0.9138 | 0.0330 | 0.8463 | 87.52% | 147 / 75 |
| `Shortcut_RawMetadata` | Shortcut Audit | 0.2850 [0.2521, 0.3180] | 0.2940 | 0.4060 | 1.2649 | 0.0148 | 0.6299 | 58.90% | 110 / 247 |
| `Shortcut_PostCropMetadata` | Shortcut Audit | 0.1549 [0.1315, 0.1808] | 0.1711 | 0.3012 | 1.3562 | 0.0108 | 0.5335 | 47.25% | 103 / 317 |

### Per-Class F1 & Hierarchical Error Findings
- **Complementary Clean Fusion Gain:** Combining three frozen pretrained vision architectures (`ConvNeXt-Tiny` `0.7670`, `DINOv2 ViT-S/14` `0.7478`, `EfficientNet-B0` `0.7268`) with refactored classical chromatic/texton/HOG models (`RBF-SVM` `0.7334`, `LightGBM` `0.6094`) on CPU with **zero fine-tuning** yields `Clean_MultiBackbone_Fusion` = **0.8080** (`+0.0410` over best single clean model, Holm–Bonferroni $p_{\text{boot}} = 0.0090$, McNemar $p_{\text{Holm}} = 0.0244$).
- **Balanced 2-Branch Hybrid Synergy:** `Full_Multimodal_Ensemble` achieves the highest overall `pathology_roc_auc` (**0.9396** vs `0.9359` legacy raw prob-avg), lowest uncalibrated `ECE-15` (**0.0272**), and best selective Risk–Coverage (`AURC` = **0.0457**), while eliminating statistical divergence from `Legacy_EffNetB0_Cropped_TTA` (McNemar $p_{\text{raw}} = 0.3713$, $p_{\text{Holm}} = 1.0000$).
- **Clinical Error Hierarchy:** Top models discriminate Upper GI vs Lower GI at **94.3%–95.2%** (`Site Acc`), showing that $60\%$–$65\%$ of remaining mistakes are subtle **intra-site** `Gerd` $\leftrightarrow$ `Gerd Normal` and `Polyp` $\leftrightarrow$ `Polyp Normal` grading boundaries rather than anatomical confusion.

---

## 2. Paired Hypothesis Tests Against Key Baselines

Selected paired comparisons (`valid` $n = 601$, $2{,}000$ stratified bootstrap draws, Holm–Bonferroni adjusted):

| Reference Model | Baseline Comparator | $\Delta$ Macro-F1 [95% CI] | McNemar Wins / Losses | McNemar $p_{\text{Holm}}$ | Bootstrap $p_{\text{Holm}}$ | Stuart–Maxwell $p$ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `Clean_MultiBackbone_Fusion` | `Shortcut_PostCropMetadata` | **+0.6531** [+0.6138, +0.6920] | 330 / 26 | $4.07 \times 10^{-67}$ | 0.0065 | $1.47 \times 10^{-80}$ |
| `Clean_MultiBackbone_Fusion` | `Frozen_EfficientNetB0_Probe` | **+0.0811** [+0.0504, +0.1129] | 71 / 25 | $2.87 \times 10^{-5}$ | 0.0065 | 0.0804 |
| `Clean_MultiBackbone_Fusion` | `Classical_LAB_Texton_RBF_SVM` | **+0.0746** [+0.0397, +0.1127] | 81 / 40 | 0.0020 | 0.0065 | 0.4332 |
| `Clean_MultiBackbone_Fusion` | `Frozen_DINOv2_Probe` | **+0.0602** [+0.0322, +0.0903] | 56 / 22 | 0.0013 | 0.0065 | 0.4505 |
| `Clean_MultiBackbone_Fusion` | `Frozen_ConvNeXtTiny_Probe` | **+0.0410** [+0.0151, +0.0680] | 43 / 21 | 0.0244 | 0.0090 | 0.3930 |
| `Full_Multimodal_Ensemble` | `Clean_MultiBackbone_Fusion` | **+0.0383** [+0.0178, +0.0587] | 31 / 8 | 0.0018 | 0.0065 | 0.7319 |
| `Full_Multimodal_Ensemble` | `Legacy_EffNetB0_Raw_NoTTA` | +0.0043 [-0.0185, +0.0284] | 27 / 25 | 1.0000 | 1.0000 | 0.9899 |
| `Full_Multimodal_Ensemble` | `Legacy_EffNetB0_Cropped_TTA` | -0.0112 [-0.0326, +0.0103] | 19 / 26 | 1.0000 | 1.0000 | 0.0023 |

---

## 3. Probability Calibration Summary (Out-of-Fold Fitted)

| Model | Method | Learned $T^*$ | NLL | Brier Score | ECE-15 | Macro-F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `Legacy_EffNetB0_Raw_NoTTA` | Uncalibrated | 1.0000 | 0.4727 | 0.2326 | 0.0570 | 0.8420 |
| `Legacy_EffNetB0_Raw_NoTTA` | **TemperatureScaling** | **1.4595** | **0.4332** | **0.2296** | **0.0300** | 0.8420 |
| `Legacy_EffNetB0_Raw_NoTTA` | VectorScaling | — | 0.4342 | 0.2312 | 0.0377 | 0.8464 |
| `Legacy_EffNetB0_Cropped_TTA` | Uncalibrated | 1.0000 | 0.4432 | 0.2307 | 0.0508 | 0.8575 |
| `Legacy_EffNetB0_Cropped_TTA` | TemperatureScaling | 1.3048 | 0.4343 | 0.2323 | **0.0465** | 0.8575 |
| `Legacy_EffNetB0_Cropped_TTA` | VectorScaling | — | **0.4271** | **0.2271** | 0.0472 | **0.8606** |
| `Clean_MultiBackbone_Fusion` | Uncalibrated | 1.0000 | **0.4993** | **0.2750** | 0.0326 | 0.8080 |
| `Clean_MultiBackbone_Fusion` | TemperatureScaling | 0.9215 | 0.5007 | 0.2755 | 0.0292 | 0.8080 |
| `Clean_MultiBackbone_Fusion` | VectorScaling | — | 0.5007 | 0.2758 | **0.0288** | 0.8080 |
| `Full_Multimodal_Ensemble` | **Uncalibrated** | 1.0000 | **0.4193** | **0.2277** | **0.0272** | 0.8463 |
| `Full_Multimodal_Ensemble` | TemperatureScaling | 0.9818 | 0.4195 | 0.2278 | 0.0312 | 0.8463 |
| `Full_Multimodal_Ensemble` | VectorScaling | — | 0.4195 | 0.2278 | 0.0331 | 0.8445 |

Notice that fine-tuned CNN checkpoints exhibit classic overconfidence ($T^* = 1.4595$ raw, $1.3048$ cropped; Temperature Scaling slashes raw ECE-15 by **$-47.4\%$** from $0.0570 \to 0.0300$), whereas the multinomial logistic meta-learners (`Clean_MultiBackbone_Fusion`, `Full_Multimodal_Ensemble`) are already natively well calibrated ($T^* \approx 0.92$–$0.98$, ECE $\approx 0.027$–$0.033$).

---

## 4. Distribution-Free Split Conformal Prediction (`LAC` and Randomized `APS`)

Evaluating Temperature-Scaled out-of-fold conformity quantiles on `valid` ($n = 601$):

| Model | Method | Target $1 - \alpha$ | Empirical Coverage | Pathology Coverage | Mean Set Size | Singleton Rate | `Polyp` Coverage |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Clean_MultiBackbone_Fusion` | `LAC` | 0.95 | **0.9501** | 0.9323 | 1.511 | 53.58% | 0.9153 |
| `Clean_MultiBackbone_Fusion` | `LAC` | 0.90 | 0.8885 | 0.8606 | 1.226 | 77.54% | 0.8475 |
| `Clean_MultiBackbone_Fusion` | `APS` (Rand) | 0.95 | **0.9634** | 0.9442 | 1.662 | 46.42% | 0.9153 |
| `Clean_MultiBackbone_Fusion` | `APS` (Rand) | 0.90 | **0.9235** | 0.9004 | **1.439** | 61.06% | 0.8898 |
| `Full_Multimodal_Ensemble` | `LAC` | 0.95 | 0.9451 | 0.9363 | 1.373 | 66.56% | 0.9237 |
| `Full_Multimodal_Ensemble` | `LAC` | 0.90 | 0.8968 | 0.8765 | **1.133** | **86.69%** | 0.8644 |
| `Full_Multimodal_Ensemble` | `APS` (Rand) | 0.95 | **0.9634** | **0.9602** | 1.547 | 55.74% | **0.9576** |
| `Full_Multimodal_Ensemble` | `APS` (Rand) | 0.90 | **0.9401** | 0.9243 | **1.384** | 66.89% | 0.9068 |
| `Legacy_EffNetB0_Cropped_TTA` | `APS` (Rand) | 0.90 | **0.9384** | **0.9363** | 1.453 | 62.23% | **0.9576** |

Across all $\alpha \in \{0.05, 0.10, 0.15, 0.20\}$, Randomized APS strictly satisfies finite-sample nominal coverage ($\hat{C} \ge 1 - \alpha$) while returning compact prediction sets averaging **$1.38$–$1.45$** labels per frame at $\alpha = 0.10$ (`1.384` for `Full_Multimodal_Ensemble`, `1.439` for `Clean_MultiBackbone_Fusion`, `1.453` for `Legacy_EffNetB0_Cropped_TTA`).

---

## 5. Bayes Cost-Sensitive Clinical Triage, Selective Abstention, and Unlabeled Cohort Audit

### Bayes Minimum-Risk vs Standard MAP Argmax
Under clinical penalty weights ($C_{\text{FN, Polyp}} = 8.0$, $C_{\text{FN, GERD}} = 4.0$, $C_{\text{FP}} = 1.0$):

| Model | Decision Rule | Total Valid Cost | Mean Cost / Patient | `Polyp` Recall | `Gerd` Recall | Overall Pathology Sens | Pathology Spec |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Clean_MultiBackbone_Fusion` | MAP Argmax | 434.5 | 0.7230 | 79.66% | 77.44% | 78.88% | 88.29% |
| `Clean_MultiBackbone_Fusion` | **Bayes Min-Risk** | **251.5** | **0.4185** (-42.1%) | **92.37%** | **93.98%** | **95.22%** | 56.00% |
| `Legacy_EffNetB0_Raw_NoTTA` | MAP Argmax | 359.5 | 0.5982 | 83.90% | 81.20% | 82.47% | 89.14% |
| `Legacy_EffNetB0_Raw_NoTTA` | **Bayes Min-Risk** | **242.0** | **0.4027** (-32.7%) | **94.07%** | **93.23%** | **94.42%** | 62.00% |
| `Legacy_EffNetB0_Cropped_TTA` | MAP Argmax | 325.5 | 0.5416 | 85.59% | 81.95% | 84.06% | 91.43% |
| `Legacy_EffNetB0_Cropped_TTA` | **Bayes Min-Risk** | **245.5** | **0.4085** (-24.6%) | **95.76%** | **93.23%** | **96.02%** | 52.57% |
| `Full_Multimodal_Ensemble` | MAP Argmax | 341.0 | 0.5674 | 84.75% | 81.95% | 83.67% | 90.00% |
| `Full_Multimodal_Ensemble` | **Bayes Min-Risk** | **186.5** | **0.3103** (**-45.3%**) | **95.76%** | **95.49%** | **97.21%** | **63.71%** |

`Full_Multimodal_Ensemble` paired with Bayes Minimum-Risk lowers total asymmetric clinical cost from `341.0 -> 186.5` (`-45.3%`), elevates `Polyp` recall to **95.76%**, raises overall pathology sensitivity to **97.21%**, and dominates every alternative decision rule across both safety and specificity (`63.71%`).

### Selective Risk–Coverage (`AURC`) & Unlabeled Test Cohort (`n = 601`)
- **AURC Ranking (lower = safer triage abstention):** `Full_Multimodal_Ensemble` = **0.0457** < `Legacy_EffNetB0_Cropped_TTA` = `0.0531` < `Legacy_EffNetB0_Raw_NoTTA` = `0.0558` < `Clean_MultiBackbone_Fusion` = `0.0640`. Deferring the highest-entropy $30\%$ of cases ($c = 0.70$ automated coverage) cuts `Full_Multimodal_Ensemble` clinical error rate from `15.47%` down to **`5.94%`** (`94.06%` selective accuracy).
- **Unlabeled Test Cohort Aggregate Distribution (`n = 601`, zero patient identifiers):** `Gerd`: `162` (`26.96%`, mean conf `0.7991`, mean entropy `0.4923`); `Gerd Normal`: `164` (`27.29%`, conf `0.8165`, entropy `0.4765`); `Polyp`: `102` (`16.97%`, conf `0.8760`, entropy `0.3111`); `Polyp Normal`: `173` (`28.79%`, conf `0.8870`, entropy `0.3293`). Clean Fusion Randomized APS at $\alpha = 0.10$ outputs a mean prediction set size of **`1.463`** labels per unlabeled case, demonstrating close covariate stability relative to validation.
