# Forensic Dataset Integrity Audit: Acquisition Shortcuts, Near-Duplicate Leakage, and Spatial Attribution

**Evidence Ledger:** [`reports/metrics/forensic_audit.json`](../reports/metrics/forensic_audit.json), [`reports/metrics/resolution_class_crosstab.csv`](../reports/metrics/resolution_class_crosstab.csv), [`reports/metrics/border_crop_audit.csv`](../reports/metrics/border_crop_audit.csv), [`reports/metrics/gradcam_aggregate_stats.json`](../reports/metrics/gradcam_aggregate_stats.json), [`reports/figures/01_forensic_shortcut_and_duplicates.png`](../reports/figures/01_forensic_shortcut_and_duplicates.png), [`reports/figures/06_gradcam_aggregate_spatial_attention.png`](../reports/figures/06_gradcam_aggregate_spatial_attention.png).

---

## 1. Corpus Composition and Metadata Privacy Audit

The clinical endoscopy corpus comprises **$N = 4{,}006$ RGB JPEG frames** distributed across three predefined partitions:

| Partition | Total Frames | `Gerd` | `Gerd Normal` | `Polyp` | `Polyp Normal` | EXIF / PII Tags |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `train` | 2,804 | 691 | 752 | 559 | 802 | 0 clinical EXIF fields (JFIF only) |
| `valid` | 601 | 133 | 180 | 118 | 170 | 0 clinical EXIF fields (JFIF only) |
| `test` (unlabeled) | 601 | — | — | — | — | 0 clinical EXIF fields (JFIF only) |

All raw imagery and legacy checkpoints remain strictly excluded from version control and public artifacts. Image-level forensic statistics reported below are 100% aggregate cohort metrics containing zero patient identifiers or per-image filenames.

---

## 2. Finding 1 — Acquisition Resolution & Peripheral Bezel Shortcut Confounding

Cross-tabulating native JPEG pixel geometry against clinical class reveals severe **capture-device / acquisition-pipeline confounding**:

| Clinical Class | `549x510` (Train / Valid) | `557x523` (Train / Valid) | `576x498` (Train / Valid) | `720x576` (Train / Valid) | `549x510` Share |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Gerd` | 471 / 92 | 143 / 30 | 75 / 10 | 2 / 1 | 68.3% |
| `Gerd Normal` | 475 / 118 | 177 / 43 | 100 / 19 | 0 / 0 | 63.6% |
| `Polyp` | 363 / 73 | 110 / 22 | 86 / 23 | 0 / 0 | 64.4% |
| **`Polyp Normal`** | **802 / 170** | **0 / 0** | **0 / 0** | **0 / 0** | **100.0%** |

- **Statistical association:** Pearson $\chi^2(9) = 385.72$, $p = 1.52 \times 10^{-77}$, Cramér's $V = 0.2141$ on `train`; $\chi^2 = 93.46$, $p = 3.28 \times 10^{-16}$, Cramér's $V = 0.2277$ on `valid`.
- Every single `Polyp Normal` frame ($802/802$ in `train` and $170/170$ in `valid`, $972/972$ combined) originates exclusively from `549x510` acquisition with almost zero black bezel framing, whereas the other three classes span multiple endoscope processor formats (`557x523`, `576x498`, `720x576`) containing heavy dark corners and peripheral bezels.

Quantifying the outer-$10\%$ peripheral black border fraction ($L \le 15$) confirms this asymmetric shortcut before and after automated FOV border cropping:

| Split | Class | Raw Black Border (Mean ± SD) | Post-Crop FOV Border (Mean ± SD) | Relative Reduction |
| --- | --- | ---: | ---: | ---: |
| `train` | `Gerd` | 2.919% ± 4.225% | 0.058% ± 0.408% | -98.0% |
| `train` | `Gerd Normal` | 3.370% ± 4.355% | 0.022% ± 0.135% | -99.3% |
| `train` | `Polyp` | 3.631% ± 5.027% | 0.212% ± 1.132% | -94.2% |
| `train` | `Polyp Normal` | **0.106% ± 0.043%** | **0.001% ± 0.003%** | -99.3% |
| `valid` | `Gerd` | 2.789% ± 4.162% | 0.060% ± 0.390% | -97.9% |
| `valid` | `Gerd Normal` | 3.068% ± 4.197% | 0.022% ± 0.128% | -99.3% |
| `valid` | `Polyp` | 3.871% ± 5.040% | 0.236% ± 1.521% | -93.9% |
| `valid` | `Polyp Normal` | **0.101% ± 0.041%** | **0.001% ± 0.005%** | -99.1% |

### Metadata-Only Shortcut Baseline Proof
A multinomial logistic classifier given **zero pixel content**—trained solely on the $4$-dimensional vector $[W, H, W/H, b_{\text{border}}]$—achieves:
- **`Shortcut_RawMetadata`**: Validation Macro-F1 = **0.2850** [0.2521, 0.3180], Accuracy = **40.60%**, and `Polyp Normal` class F1 = **0.5457** purely by exploiting native dimensions and bezel black area.
- **`Shortcut_PostCropMetadata`** (after automated FOV cropping and $256 \times 256$ standardization): Macro-F1 drops to **0.1549** [0.1315, 0.1808] and Accuracy to **30.12%** ($\Delta F_1 = -0.1301$), neutralizing acquisition metadata confounding.

---

## 3. Finding 2 — Exact & Perceptual Near-Duplicate Cross-Fold Leakage

Hashing all $4{,}006$ images with SHA-256 and $64$-bit horizontal difference dHash ($\text{Hamming} \le 4$) uncovered multi-split and cross-fold duplication:

| Audit Metric | Count | Impact on Evaluation |
| --- | ---: | --- |
| Unique SHA-256 digests (out of 4,006) | 4,004 | 2 exact byte-for-byte duplicate pairs |
| Exact SHA-256 cross `train` $\leftrightarrow$ `test` | 2 | Zero cross `train` $\leftrightarrow$ `valid` byte duplicates |
| Near-duplicate clusters within `train` ($\text{dHash} \le 4$) | 74 | Multi-frame bursts from identical mucosal views |
| Clusters leaked across folds in legacy `StratifiedKFold(5, seed=42)` | **62 / 74 (13 exact dHash)** | Inflated legacy OOF Macro-F1 (`0.8507` vs `0.8130` grouped) |
| Clusters leaked across folds in clean `StratifiedGroupKFold` | **0** | Strict out-of-fold video-cluster independence |
| Cross `train` $\leftrightarrow$ `valid` near-duplicate clusters | 49 (96 of 601 valid frames) | Leaves **$n = 505$ clean deduplicated validation frames** |
| Cross `train` $\leftrightarrow$ `test` near-duplicate clusters | 32 | Quantified cohort overlap |

Accordingly, every Track B benchmark table reports metrics on **both** the standard `valid` benchmark ($n = 601$) and the strictly deduplicated holdout subset ($n = 505$). Across nearly all clean models, deduplication shifts Macro-F1 downward by $\sim 0.008$–$0.016$ (`0.8080 -> 0.7923` for `Clean_MultiBackbone_Fusion`; `0.8600 -> 0.8502` for `Legacy_EffNetB0_Raw_TTA_ProbAvg`), directly measuring residual near-duplicate optimism in the predefined split.

---

## 4. Finding 3 — Legacy Color-Space Inversion Bug (`utils/color.py`)

Forensic inspection of the original feature extraction code revealed that legacy `cv2.imread(...)` returned **BGR** arrays that were passed directly into `cv2.cvtColor(img, cv2.COLOR_RGB2LAB)` and `cv2.COLOR_RGB2HSV`, transposing the red/blue chromatic axes (`R <-> B`), inverting hue angles, and flipping $b^*$ polarity, alongside histogram truncation at $[0, 255]$ and missing $L_2$ normalization. Our refactored module (`src/features/classical.py`) decodes strict RGB arrays cleanly, achieving **0.7334 Macro-F1** with a lightweight `Classical_LAB_Texton_RBF_SVM` on $506$-D color + `filterbank.mat` texton features alone—outperforming `Frozen_EfficientNetB0_Probe` (`0.7268`).

---

## 5. Finding 4 — Counterfactual Border-Crop & Cohort Grad-CAM Spatial Audit

To determine whether the fine-tuned legacy 5-fold `EfficientNet-B0` relied predominantly on mucosal morphology or on peripheral black bezels, we ran two counterfactual diagnostics across all $601$ validation frames:

1. **Counterfactual Input Intervention:** Passing FOV-cropped frames (`Legacy_EffNetB0_Cropped_TTA`) through the exact untouched raw-trained checkpoints yields Macro-F1 = **0.8575** [0.8270, 0.8838] versus **0.8600** [0.8314, 0.8860] on raw frames (`Legacy_EffNetB0_Raw_TTA_ProbAvg`)—a negligible difference of **$-0.0025$** (`clean` deduplicated subset even edges slightly *higher*: **0.8534** vs **0.8502**), while reducing intra-site diagnostic errors from `55` to `52` and raising pathology specificity from `0.9114` to `0.9200`.
2. **Cohort-Averaged Spatial Grad-CAM & Border Attribution Ratio (BAR):** Averaging positive `conv_head` Grad-CAM maps over all $5$ folds per class (without retaining any raw images) shows statistically significant inter-class variation in peripheral outer-$10\%$ attention (`Kruskal-Wallis` $H = 26.46,\, p = 7.65 \times 10^{-6}$; `Polyp Normal` vs others Mann–Whitney $U = 43{,}899.0,\, p = 1.52 \times 10^{-4}$):
   - **Raw frames BAR (uniform ring baseline = 36.0%):** `Gerd` $23.5\% \pm 7.8\%$, `Gerd Normal` $20.7\% \pm 7.7\%$, `Polyp` $23.3\% \pm 7.7\%$, **`Polyp Normal` $24.7\% \pm 5.5\%$** (overall $22.9\% \pm 7.3\%$).
   - **FOV-cropped frames BAR:** `Gerd` $26.8\% \pm 9.0\%$, `Gerd Normal` $24.2\% \pm 8.1\%$, `Polyp` $26.2\% \pm 8.4\%$, **`Polyp Normal` $27.6\% \pm 5.5\%$** (overall $26.1\% \pm 7.8\%$, KW $p = 8.79 \times 10^{-5}$).

**Scientific Synthesis:** The cohort Grad-CAM heatmaps explain both phenomena coherently: legacy `EfficientNet-B0` focuses the majority ($>75\%$) of saliency on the central mucosal lumen (`BAR` $\approx 20.7\%$–$24.7\%$, well below the $36.0\%$ uniform spatial null), confirming genuine visual learning rather than pure border cheating. However, `Polyp Normal` exhibits significantly broader spatial attention extending toward peripheral normal mucosa (`BAR` = $24.7\%$ raw, $27.6\%$ cropped) paired with the smallest standard deviation ($5.5\%$), reflecting wide-field colonoscopic lumen imaging versus localized lesions. Enforcing FOV cropping removes capture-hardware black bezels cleanly without sacrificing diagnostic discrimination.
