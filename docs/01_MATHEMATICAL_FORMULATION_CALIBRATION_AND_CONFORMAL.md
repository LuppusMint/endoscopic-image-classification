# Mathematical Formulation: Leak-Free Validation, Multimodal Fusion, Probability Calibration, Conformal Prediction, and Clinical Cost Triage

## 1. Problem Formulation and Anatomical Risk Hierarchy

Let $\mathcal{X} \subset \{0,\dots,255\}^{H \times W \times 3}$ denote RGB endoscopic frames partitioned into four clinical classes indexed by $\mathcal{Y} = \{0, 1, 2, 3\}$:

$$
\mathcal{Y} = \big\{(0: \text{Gerd}),\; (1: \text{Gerd Normal}),\; (2: \text{Polyp}),\; (3: \text{Polyp Normal})\big\}.
$$

These four classes induce a **two-level anatomical and diagnostic hierarchy**:

1. **Anatomical Site Partition** $\mathcal{S} = \{\text{Upper GI}, \text{Lower GI}\}$:
   - $\mathcal{S}_{\text{Upper}} = \{0, 1\}$ (esophageal mucosa / gastroesophageal junction),
   - $\mathcal{S}_{\text{Lower}} = \{2, 3\}$ (colorectal lumen).
2. **Pathological Status Partition** $\mathcal{P} = \{\text{Pathology}, \text{Normal}\}$:
   - $\mathcal{P}_{+} = \{0, 2\}$ (active pathology: esophagitis/GERD or colorectal polyp),
   - $\mathcal{P}_{-} = \{1, 3\}$ (normal mucosa at the corresponding site).

For any predictor yielding predicted label $\hat{y}_i = \arg\max_k \hat{p}_{ik}$ against true label $y_i$, overall validation errors decompose strictly into **intra-site errors** ($s(\hat{y}_i) = s(y_i),\, \hat{y}_i \neq y_i$) and **cross-site errors** ($s(\hat{y}_i) \neq s(y_i)$), exposing whether misclassifications reflect clinically subtle mucosal grading or gross anatomical confusion.

---

## 2. Automated Field-of-View (FOV) Border Cropping and Colorimetry

Clinical video-endoscopy captures circular/octagonal processor masks surrounded by dark acquisition bezels whose dimensions vary across capture hardware. Given an RGB image $I \in \mathbb{R}^{H \times W \times 3}$, per-pixel luminance is computed as $L(u, v) = \max_{c \in \{R,G,B\}} I_c(u, v)$. The foreground endoscopic lumen mask is defined by

$$
\Omega_{\text{FOV}} = \big\{(u, v) : L(u, v) > \tau\big\}, \qquad \tau = 15,
$$

yielding axis-aligned bounding coordinates $(u_{\min}, v_{\min}, u_{\max}, v_{\max})$ whenever $|\Omega_{\text{FOV}}| / (HW) \ge 0.05$, padded to square aspect ratio and resized to $256 \times 256$ via bicubic interpolation. Peripheral border energy prior to and after cropping is measured via the **border black fraction**:

$$
b_{\text{border}}(I) = \frac{1}{|\mathcal{R}_{0.10}|} \sum_{(u,v) \in \mathcal{R}_{0.10}} \mathbb{I}\!\left[\max_c I_c(u,v) \le \tau\right],
$$

where $\mathcal{R}_{0.10}$ is the outer $10\%$ perimeter ring of pixels.

For classical descriptors (`src/features/classical.py`), all images are strictly decoded into RGB first before CIE $L^*a^*b^*$ (`cv2.COLOR_RGB2LAB`) and HSV (`cv2.COLOR_RGB2HSV`) conversion, eliminating the BGR/RGB channel-inversion bug identified in the legacy codebase, with spatial $1 \times 1$ and $2 \times 2$ pyramid pooling ($360$-D color descriptors) plus $L_2$-normalized multi-scale Leung-Malik/Gabor filterbank texton histograms ($K=64$ clusters over $18$ filters from `filterbank.mat`, yielding $146$-D features) and $512$-D dense HOG descriptors.

---

## 3. Perceptual dHash Graph Clustering and Leak-Free Group Cross-Validation

Near-identical endoscopic frames extracted from contiguous video sequences violate the i.i.d. assumption of random stratified folds. For every image, an $8 \times 9$ grayscale downsample yields a $64$-bit horizontal difference perceptual hash $h_i \in \{0,1\}^{64}$:

$$
h_{i, (8r + c)} = \mathbb{I}\!\big[G_i(r, c) > G_i(r, c+1)\big], \qquad r \in \{0,\dots,7\},\; c \in \{0,\dots,7\}.
$$

We construct the undirected near-duplicate graph $\mathcal{G} = (V, E)$ with $(i, j) \in E \iff d_{\text{Hamming}}(h_i, h_j) \le 4$. Connected components via union-find partition the combined corpus ($N = 4{,}006$) into group identifiers $g_i$. Training probes and meta-learners are strictly fit under $5$-fold **StratifiedGroupKFold** over $\{g_i : i \in \text{Train}\}$, ensuring zero perceptual cluster leakage between any training and out-of-fold validation partition:

$$
\{g_i : i \in \mathcal{I}_{\text{train}}^{(k)}\} \cap \{g_j : j \in \mathcal{I}_{\text{val}}^{(k)}\} = \emptyset \qquad \forall k \in \{1,\dots,5\}.
$$

---

## 4. Multi-Paradigm Representation Fusion and Balanced Stacking

Under Track B, five base learners are trained purely inside each StratifiedGroupKFold training fold on FOV-cropped frames:
1. Refactored CIE LAB/HSV + `filterbank.mat` Textons with $L_2$-standardized RBF-SVM (`Classical_LAB_Texton_RBF_SVM`).
2. Full classical descriptor suite (`1,018` dims, PCA $128$-D inside each fold) with LightGBM (`Classical_Full_LightGBM`).
3. $L_2$-regularized multinomial logistic linear probes on frozen horizontal-flip TTA embeddings from `efficientnet_b0`, `convnext_tiny.fb_in22k_ft_in1k`, and `vit_small_patch14_dinov2.lvd142m`.

Base models export out-of-fold log-probabilities (centered logits $z_{i, m} \in \mathbb{R}^4$).
- **`Clean_MultiBackbone_Fusion`** learns a cross-validated multinomial logistic meta-stacker over the $5 \times 4 = 20$ clean out-of-fold logits $[z_{\text{DINOv2}}, z_{\text{ConvNeXt}}, z_{\text{EffNetB0}}, z_{\text{SVM}}, z_{\text{LGBM}}]$.
- **`Full_Multimodal_Ensemble`** uses **balanced two-branch meta-stacking** over the $4 + 4 = 8$ logits $[z_{\text{CleanFusion}}, z_{\text{CroppedEffNetTTA}}]$ rather than unnormalized $20$-vs-$4$ concatenation, preventing high-dimensional base branch dilution while uniting complementary frozen foundation geometry with FOV-cropped fine-tuned CNN representations.

---

## 5. Out-of-Fold Probability Calibration

Neural ensembles often emit miscalibrated log-odds $z_i \in \mathbb{R}^K$. Fitting calibration strictly on out-of-fold logits $(z_{\text{OOF}}, y_{\text{train}})$ prevents overfitting to in-sample validation loss:

- **Temperature Scaling** (Guo et al., 2017) optimizes a single positive scalar $T > 0$ via L-BFGS minimizing Negative Log-Likelihood (NLL):
  $$
  \hat{p}_i^{(T)} = \text{softmax}\!\left(\frac{z_i}{T}\right), \qquad T^* = \arg\min_{T > 0} -\frac{1}{N_{\text{OOF}}} \sum_{i=1}^{N_{\text{OOF}}} \log \hat{p}_{i, y_i}^{(T)}.
  $$
- **Vector Scaling** fits per-class slopes $w \in \mathbb{R}^K$ and intercepts $b \in \mathbb{R}^K$ under $L_2$ shrinkage $\lambda \|w - \mathbf{1}\|_2^2$:
  $$
  \hat{p}_i^{(\text{VS})} = \text{softmax}(w \odot z_i + b).
  $$

Calibration quality is evaluated out-of-sample using NLL, multiclass Brier Score $\frac{1}{N}\sum_i \sum_k (\hat{p}_{ik} - \mathbb{I}[y_i=k])^2$, and $15$-bin Expected Calibration Error ($\text{ECE}_{15}$).

---

## 6. Distribution-Free Split Conformal Prediction

Given calibrated OOF score-target pairs $\{(x_i, y_i)\}_{i=1}^{n}$ ($n = 2{,}804$), Split Conformal Prediction constructs finite-sample prediction sets $\mathcal{C}_\alpha(x) \subseteq \mathcal{Y}$ satisfying the marginal distribution-free coverage guarantee under exchangeability:

$$
1 - \alpha \;\le\; \mathbb{P}\!\big(Y_{\text{new}} \in \mathcal{C}_\alpha(X_{\text{new}})\big) \;\le\; 1 - \alpha + \frac{1}{n + 1}.
$$

We evaluate two complementary non-conformity score families:

1. **Least Ambiguous Set-Valued Classifier (LAC / Sadinle et al., 2019)**:
   $$
   s_{\text{LAC}}(x, y) = 1 - \hat{p}_y(x), \qquad \mathcal{C}_\alpha^{\text{LAC}}(x) = \big\{k \in \mathcal{Y} : \hat{p}_k(x) \ge 1 - \hat{q}_{1-\alpha}\big\},
   $$
   where $\hat{q}_{1-\alpha}$ is the $\lceil (n+1)(1-\alpha) \rceil / n$ empirical finite-sample quantile.
2. **Randomized Adaptive Prediction Sets (APS / Romano et al., 2020)**:
   Let $\pi(x)$ sort class probabilities descending $\hat{p}_{\pi_1}(x) \ge \dots \ge \hat{p}_{\pi_K}(x)$ and let $u_i \stackrel{\text{i.i.d.}}{\sim} \text{Uniform}(0, 1)$. The randomized conformity score is
   $$
   s_{\text{APS}}(x, y, u) = \sum_{j=1}^{r(x,y)} \hat{p}_{\pi_j}(x) - u \cdot \hat{p}_y(x),
   $$
   where $r(x, y)$ is the rank of true label $y$ in $\pi(x)$. Randomized tie-breaking avoids discrete cumulative-mass overshooting, tightening empirical coverage closely to $1 - \alpha$ while maintaining adaptive class-conditional coverage across borderline pathology cases.

---

## 7. Bayesian Minimum-Risk Asymmetric Clinical Triage and Risk–Coverage

Clinical misdiagnosis incurs strongly asymmetric morbidity costs. Define cost matrix $C \in \mathbb{R}_{\ge 0}^{4 \times 4}$ where $C_{k, y}$ is the penalty of predicting $\hat{y} = k$ when true status is $y$:
- Missing a colorectal **Polyp** ($y = 2$): $C_{k, 2} = 8.0$ when predicting normal ($k \in \{1, 3\}$), $C_{0, 2} = 6.0$ when misassigning to Gerd.
- Missing **Gerd** ($y = 0$): $C_{k, 0} = 4.0$ when predicting normal ($k \in \{1, 3\}$), $C_{2, 0} = 3.0$ when misassigning to Polyp.
- False-positive pathology alarm ($k \in \{0, 2\},\, y \in \{1, 3\}$): $C_{k, y} = 1.0$.
- Cross-site normal confusion: $C_{1, 3} = C_{3, 1} = 0.5$, and $C_{y, y} = 0.0$.

Instead of standard MAP argmax ($\hat{y}_{\text{MAP}} = \arg\max_k \hat{p}_k(x)$), **Bayes Minimum-Risk (BMR)** selects the action minimizing posterior expected clinical cost:

$$
\hat{y}_{\text{BMR}}(x) = \arg\min_{k \in \mathcal{Y}} \sum_{y \in \mathcal{Y}} C_{k, y}\, \hat{p}_y(x).
$$

Complementarily, for human-in-the-loop abstention, frames are ranked by Shannon predictive entropy $H(\hat{p}(x)) = -\sum_{k=1}^{4} \hat{p}_k(x)\log \hat{p}_k(x)$. For coverage fractions $c \in \{0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 1.00\}$, the selective risk $R(c)$ equals the error rate on the lowest-entropy $c$-fraction, integrated via trapezoidal rule into the **Area Under the Risk–Coverage Curve (AURC)**.

---

## 8. Cohort Grad-CAM Saliency and Paired Statistical Testing

For fold checkpoint $f$ applied to image $x$ with predicted class $\hat{y}$, positive Grad-CAM saliency maps $M_f(x)$ are extracted from EfficientNet-B0 `conv_head`, averaged across folds, and summarized via the **Border Attribution Ratio (BAR)**:

$$
\text{BAR}(M) = \frac{\sum_{(u,v) \in \mathcal{R}_{0.10}} M(u,v)}{\sum_{\text{all }(u,v)} M(u,v) + \epsilon},
$$

where a spatially uniform attribution baseline covers $1 - 0.80^2 = 36.0\%$ of frame area. Because `BAR` is bounded on $[0,1]$ and skewed, inter-class differences are evaluated with non-parametric Kruskal–Wallis tests and one-vs-rest Mann–Whitney $U$ tests (`Polyp Normal` vs remaining classes). Paired classifier comparisons on `valid` ($n=601$) report exact two-sided McNemar $p$-values, Stuart–Maxwell marginal homogeneity tests across all $4$ classes, and $2{,}000$-iteration stratified bootstrap Macro-F1 difference confidence intervals with Holm–Bonferroni family-wise error correction across hypotheses.
