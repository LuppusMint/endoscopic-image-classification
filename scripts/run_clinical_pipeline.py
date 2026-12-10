"""End-to-end audited clinical endoscopy classification pipeline (100% CPU reproducible)."""

from __future__ import annotations

import gc
import resource
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.calibration.conformal import SplitConformalClassifier  # noqa: E402
from src.calibration.metrics import (  # noqa: E402
    bootstrap_f1_ci,
    compute_reliability_bins,
    evaluate_multiclass_predictions,
    paired_model_comparison,
)
from src.calibration.scaling import TemperatureScaler, VectorScaler  # noqa: E402
from src.calibration.triage import (  # noqa: E402
    compute_predictive_entropy,
    compute_risk_coverage_curve,
    evaluate_clinical_cost_decision,
)
from src.core.config import (  # noqa: E402
    CANONICAL_IMG_SIZE,
    CHECKPOINTS_DIR,
    CLASSES,
    CLINICAL_COST_MATRIX,
    DATASET_DIR,
    METRICS_DIR,
    N_FOLDS,
    RANDOM_SEED,
    get_scratch_dir,
)
from src.core.provenance import read_strict_json, write_strict_json  # noqa: E402
from src.data.audit import run_forensic_dataset_audit  # noqa: E402
from src.data.preprocessing import crop_endoscopic_fov, load_rgb_image  # noqa: E402
from src.explainability.gradcam import compute_cohort_gradcam_statistics  # noqa: E402
from src.features.classical import extract_classical_feature_suite  # noqa: E402
from src.models.backbones import (  # noqa: E402
    extract_frozen_timm_embeddings,
    run_legacy_checkpoint_inference,
)
from src.models.classifiers import (  # noqa: E402
    make_lgbm_classifier,
    make_logreg_pipeline,
    make_rbf_svm_pipeline,
    run_group_cv_probe,
)


def _rss_mb() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')} | maxRSS={_rss_mb():.0f}MB] {msg}", flush=True)


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits.astype(np.float64) - np.max(logits.astype(np.float64), axis=1, keepdims=True)
    e = np.exp(z)
    return (e / np.sum(e, axis=1, keepdims=True)).astype(np.float32)


def _load_image_sets(paths: list[Path], out_size: int = CANONICAL_IMG_SIZE) -> tuple[list[np.ndarray], list[np.ndarray]]:
    raw_imgs: list[np.ndarray] = []
    crop_imgs: list[np.ndarray] = []
    for p in paths:
        im = load_rgb_image(p)
        raw_imgs.append(cv2.resize(im, (out_size, out_size), interpolation=cv2.INTER_CUBIC))
        crop_imgs.append(crop_endoscopic_fov(im, out_size=out_size))
    return raw_imgs, crop_imgs


def _record_benchmark_row(
    name: str,
    track: str,
    family: str,
    y_valid: np.ndarray,
    probs_valid: np.ndarray,
    clean_mask: np.ndarray,
    oof_f1: float | None = None,
) -> dict[str, Any]:
    m_full = evaluate_multiclass_predictions(y_valid, probs_valid)
    m_clean = evaluate_multiclass_predictions(y_valid[clean_mask], probs_valid[clean_mask])
    f1_pt, f1_lo, f1_hi = bootstrap_f1_ci(y_valid, probs_valid, n_boot=2000, seed=RANDOM_SEED)
    _, f1_cl_lo, f1_cl_hi = bootstrap_f1_ci(y_valid[clean_mask], probs_valid[clean_mask], n_boot=2000, seed=RANDOM_SEED)

    return {
        "model": name,
        "track": track,
        "family": family,
        "oof_f1_macro": oof_f1,
        "valid_f1_macro": f1_pt,
        "valid_f1_ci95_low": f1_lo,
        "valid_f1_ci95_high": f1_hi,
        "valid_accuracy": m_full["accuracy"],
        "valid_balanced_acc": m_full["balanced_accuracy"],
        "valid_kappa": m_full["cohen_kappa"],
        "valid_mcc": m_full["mcc"],
        "valid_nll": m_full["nll"],
        "valid_brier": m_full["brier_score"],
        "valid_ece_15": m_full["ece_15"],
        "valid_roc_auc_ovr": m_full["roc_auc_ovr"],
        "valid_pr_auc_ovr": m_full["pr_auc_ovr"],
        "valid_site_accuracy": m_full["site_accuracy"],
        "valid_intra_site_errors": m_full["intra_site_errors"],
        "valid_cross_site_errors": m_full["cross_site_errors"],
        "pathology_sensitivity": m_full["pathology_sensitivity"],
        "pathology_specificity": m_full["pathology_specificity"],
        "pathology_roc_auc": m_full["pathology_roc_auc"],
        "clean_valid_f1_macro": m_clean["f1_macro"],
        "clean_valid_f1_ci95_low": f1_cl_lo,
        "clean_valid_f1_ci95_high": f1_cl_hi,
        "clean_valid_accuracy": m_clean["accuracy"],
        "f1_Gerd": m_full["per_class"]["Gerd"]["f1"],
        "f1_Gerd_Normal": m_full["per_class"]["Gerd Normal"]["f1"],
        "f1_Polyp": m_full["per_class"]["Polyp"]["f1"],
        "f1_Polyp_Normal": m_full["per_class"]["Polyp Normal"]["f1"],
        "confusion_matrix": m_full["confusion_matrix"],
    }


def main() -> None:
    t_start = time.perf_counter()
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    scratch_dir = get_scratch_dir()

    # =========================================================================
    # 1. Forensic Data Audit
    # =========================================================================
    _log("1/6 Running forensic image metadata, resolution shortcut, and dHash audit...")
    audit = run_forensic_dataset_audit(DATASET_DIR)
    audit.resolution_crosstab.to_csv(METRICS_DIR / "resolution_class_crosstab.csv", index=False)
    audit.border_stats_df.to_csv(METRICS_DIR / "border_crop_audit.csv", index=False)
    write_strict_json(METRICS_DIR / "forensic_audit.json", audit.summary)
    _log(
        f"Audit summary: train={len(audit.train_paths)} valid={len(audit.valid_paths)} "
        f"(clean={int(audit.valid_clean_mask.sum())}) test={len(audit.test_paths)} | "
        f"Cramer's V={audit.summary['resolution_shortcut_test']['train_cramers_v']:.3f}"
    )

    # Load raw resized and FOV-cropped RGB images into RAM (~4006 * 256^2 * 3 ~ 780 MB per list)
    _log("Loading raw-resized and FOV-cropped image arrays...")
    train_raw, train_crop = _load_image_sets(audit.train_paths, CANONICAL_IMG_SIZE)
    valid_raw, valid_crop = _load_image_sets(audit.valid_paths, CANONICAL_IMG_SIZE)
    test_raw, test_crop = _load_image_sets(audit.test_paths, CANONICAL_IMG_SIZE)

    ckpt_paths = [CHECKPOINTS_DIR / f"fold_{i}_best.pth" for i in range(N_FOLDS)]

    # =========================================================================
    # 2. Track A: Legacy 5-Fold EfficientNet-B0 Checkpoints & Counterfactual Crop Audit
    # =========================================================================
    legacy_cache = scratch_dir / "legacy_inference_cache.npz"
    if legacy_cache.exists():
        _log("2/6 Loading cached legacy 5-fold EfficientNet-B0 inference arrays...")
        lc = np.load(legacy_cache)
        legacy_valid_raw = {
            "logits_no_tta_mean": lc["vr_logits_notta"],
            "logits_tta_mean": lc["vr_logits_tta"],
            "probs_tta_mean": lc["vr_probs_tta"],
        }
        legacy_valid_crop = {
            "logits_no_tta_mean": lc["vc_logits_notta"],
            "logits_tta_mean": lc["vc_logits_tta"],
            "probs_tta_mean": lc["vc_probs_tta"],
        }
        legacy_test_crop = {
            "logits_no_tta_mean": lc["tc_logits_notta"],
            "logits_tta_mean": lc["tc_logits_tta"],
            "probs_tta_mean": lc["tc_probs_tta"],
        }
        legacy_oof_raw_logits = lc["oof_raw_logits"]
        legacy_oof_crop_logits = lc["oof_crop_logits"]
    else:
        _log("2/6 Auditing legacy 5-fold EfficientNet-B0 checkpoints (raw vs TTA vs border-cropped counterfactual)...")
        legacy_valid_raw = run_legacy_checkpoint_inference(valid_raw, ckpt_paths, batch_size=32, device="cpu")
        legacy_valid_crop = run_legacy_checkpoint_inference(valid_crop, ckpt_paths, batch_size=32, device="cpu")
        legacy_test_crop = run_legacy_checkpoint_inference(test_crop, ckpt_paths, batch_size=32, device="cpu")

        # Compute exact legacy OOF logits on train_raw and train_crop using original StratifiedKFold(5, seed=42)
        skf_legacy = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_SEED)
        legacy_oof_raw_logits = np.zeros((len(audit.train_paths), len(CLASSES)), dtype=np.float32)
        legacy_oof_crop_logits = np.zeros((len(audit.train_paths), len(CLASSES)), dtype=np.float32)
        for f_idx, (_, val_idx) in enumerate(skf_legacy.split(np.zeros(len(audit.train_paths)), audit.train_labels)):
            sub_raw = [train_raw[i] for i in val_idx]
            sub_crop = [train_crop[i] for i in val_idx]
            res_r = run_legacy_checkpoint_inference(
                sub_raw, [ckpt_paths[f_idx]], batch_size=32, device="cpu", use_tta=False
            )
            res_c = run_legacy_checkpoint_inference(
                sub_crop, [ckpt_paths[f_idx]], batch_size=32, device="cpu", use_tta=True
            )
            legacy_oof_raw_logits[val_idx] = res_r["logits_no_tta_mean"]
            legacy_oof_crop_logits[val_idx] = res_c["logits_tta_mean"]

        np.savez_compressed(
            legacy_cache,
            vr_logits_notta=legacy_valid_raw["logits_no_tta_mean"],
            vr_logits_tta=legacy_valid_raw["logits_tta_mean"],
            vr_probs_tta=legacy_valid_raw["probs_tta_mean"],
            vc_logits_notta=legacy_valid_crop["logits_no_tta_mean"],
            vc_logits_tta=legacy_valid_crop["logits_tta_mean"],
            vc_probs_tta=legacy_valid_crop["probs_tta_mean"],
            tc_logits_notta=legacy_test_crop["logits_no_tta_mean"],
            tc_logits_tta=legacy_test_crop["logits_tta_mean"],
            tc_probs_tta=legacy_test_crop["probs_tta_mean"],
            oof_raw_logits=legacy_oof_raw_logits,
            oof_crop_logits=legacy_oof_crop_logits,
        )

    del train_raw, test_raw
    gc.collect()

    gradcam_json_path = METRICS_DIR / "gradcam_aggregate_stats.json"
    if gradcam_json_path.exists():
        _log("Loading cached cohort-level Grad-CAM statistics...")
        gradcam_summary = read_strict_json(gradcam_json_path)
    else:
        _log("Computing cohort-level Grad-CAM statistics over 601 validation frames (raw vs cropped)...")
        gradcam_raw_stats = compute_cohort_gradcam_statistics(
            valid_raw, audit.valid_labels, ckpt_paths, batch_size=16, device="cpu"
        )
        gradcam_crop_stats = compute_cohort_gradcam_statistics(
            valid_crop, audit.valid_labels, ckpt_paths, batch_size=16, device="cpu"
        )
        gradcam_summary = {"raw_frames": gradcam_raw_stats, "fov_cropped_frames": gradcam_crop_stats}
        write_strict_json(gradcam_json_path, gradcam_summary)
    del valid_raw
    gc.collect()

    # =========================================================================
    # 3. Track B: Refactored Classical Features & Frozen Foundation Backbones
    # =========================================================================
    classical_cache = scratch_dir / "classical_features_cropped.npz"
    if classical_cache.exists():
        _log("3/6 Loading cached refactored classical LAB+HSV+Texton+HOG descriptors...")
        cf = np.load(classical_cache)
        classical_feats = {
            "train": {"color": cf["tr_color"], "texton": cf["tr_texton"], "hog": cf["tr_hog"], "all": cf["tr_all"]},
            "valid": {"color": cf["va_color"], "texton": cf["va_texton"], "hog": cf["va_hog"], "all": cf["va_all"]},
            "test": {"color": cf["te_color"], "texton": cf["te_texton"], "hog": cf["te_hog"], "all": cf["te_all"]},
        }
    else:
        _log("3/6 Extracting refactored classical LAB+HSV+Texton(filterbank.mat)+HOG descriptors on cropped frames...")
        classical_feats = extract_classical_feature_suite(
            train_crop, valid_crop, test_crop, audit.train_labels, texton_fit_per_class=50
        )
        np.savez_compressed(
            classical_cache,
            tr_color=classical_feats["train"]["color"],
            tr_texton=classical_feats["train"]["texton"],
            tr_hog=classical_feats["train"]["hog"],
            tr_all=classical_feats["train"]["all"],
            va_color=classical_feats["valid"]["color"],
            va_texton=classical_feats["valid"]["texton"],
            va_hog=classical_feats["valid"]["hog"],
            va_all=classical_feats["valid"]["all"],
            te_color=classical_feats["test"]["color"],
            te_texton=classical_feats["test"]["texton"],
            te_hog=classical_feats["test"]["hog"],
            te_all=classical_feats["test"]["all"],
        )

    backbones_spec = [
        ("Frozen_EfficientNetB0", "efficientnet_b0", 256),
        ("Frozen_ConvNeXtTiny", "convnext_tiny.fb_in22k_ft_in1k", 224),
        ("Frozen_DINOv2_ViTS14", "vit_small_patch14_dinov2.lvd142m", 224),
    ]
    backbone_embs: dict[str, dict[str, np.ndarray]] = {}
    for key, timm_id, sz in backbones_spec:
        cache_p = scratch_dir / f"{key}_cropped.npz"
        if cache_p.exists():
            _log(f"Loading cached {key} embeddings...")
            npz = np.load(cache_p)
            backbone_embs[key] = {"train": npz["train"], "valid": npz["valid"], "test": npz["test"]}
        else:
            _log(f"Extracting frozen {timm_id} ({sz}x{sz}, hflip TTA) embeddings on FOV-cropped frames...")
            tr_e = extract_frozen_timm_embeddings(timm_id, train_crop, img_size=sz, batch_size=32, device="cpu")
            va_e = extract_frozen_timm_embeddings(timm_id, valid_crop, img_size=sz, batch_size=32, device="cpu")
            te_e = extract_frozen_timm_embeddings(timm_id, test_crop, img_size=sz, batch_size=32, device="cpu")
            np.savez_compressed(cache_p, train=tr_e, valid=va_e, test=te_e)
            backbone_embs[key] = {"train": tr_e, "valid": va_e, "test": te_e}

    del train_crop, valid_crop, test_crop
    gc.collect()

    # =========================================================================
    # 4. Leak-Free StratifiedGroupKFold Probes & Multimodal Fusion
    # =========================================================================
    _log("4/6 Fitting and evaluating StratifiedGroupKFold probes & multimodal stackers...")
    y_tr = audit.train_labels
    y_va = audit.valid_labels
    folds = audit.train_group_folds
    dummy_test = np.zeros((len(audit.test_paths), 4), dtype=np.float32)

    # 4a. Shortcut baselines (metadata & border geometry only)
    p_short_raw = run_group_cv_probe(
        "Shortcut_RawMetadata", "ShortcutAudit",
        audit.raw_meta_train, y_tr, folds, audit.raw_meta_valid, dummy_test,
        [{"C": 0.1}, {"C": 1.0}, {"C": 10.0}],
        make_logreg_pipeline,
    )
    p_short_post = run_group_cv_probe(
        "Shortcut_PostCropMetadata", "ShortcutAudit",
        audit.post_meta_train, y_tr, folds, audit.post_meta_valid, dummy_test,
        [{"C": 0.1}, {"C": 1.0}],
        make_logreg_pipeline,
    )

    # 4b. Refactored Classical Descriptors
    tr_coltex = np.hstack([classical_feats["train"]["color"], classical_feats["train"]["texton"]])
    va_coltex = np.hstack([classical_feats["valid"]["color"], classical_feats["valid"]["texton"]])
    te_coltex = np.hstack([classical_feats["test"]["color"], classical_feats["test"]["texton"]])

    p_cls_svm = run_group_cv_probe(
        "Classical_LAB_Texton_RBF_SVM", "Classical",
        tr_coltex, y_tr, folds, va_coltex, te_coltex,
        [{"C": 1.0}, {"C": 3.0}, {"C": 10.0}],
        make_rbf_svm_pipeline,
    )
    p_cls_lgbm = run_group_cv_probe(
        "Classical_Full_LightGBM", "Classical",
        classical_feats["train"]["all"], y_tr, folds, classical_feats["valid"]["all"], classical_feats["test"]["all"],
        [{"n_estimators": 300, "learning_rate": 0.04, "num_leaves": 23, "pca_dim": 128}],
        make_lgbm_classifier,
    )

    # 4c. Frozen Backbone Linear Probes
    c_grid = [{"C": 0.03}, {"C": 0.1}, {"C": 0.3}, {"C": 1.0}, {"C": 3.0}]
    p_eff_frozen = run_group_cv_probe(
        "Frozen_EfficientNetB0_Probe", "FrozenVision",
        backbone_embs["Frozen_EfficientNetB0"]["train"], y_tr, folds,
        backbone_embs["Frozen_EfficientNetB0"]["valid"], backbone_embs["Frozen_EfficientNetB0"]["test"],
        c_grid, make_logreg_pipeline,
    )
    p_conv_frozen = run_group_cv_probe(
        "Frozen_ConvNeXtTiny_Probe", "FrozenVision",
        backbone_embs["Frozen_ConvNeXtTiny"]["train"], y_tr, folds,
        backbone_embs["Frozen_ConvNeXtTiny"]["valid"], backbone_embs["Frozen_ConvNeXtTiny"]["test"],
        c_grid, make_logreg_pipeline,
    )
    p_dino_frozen = run_group_cv_probe(
        "Frozen_DINOv2_Probe", "FrozenVision",
        backbone_embs["Frozen_DINOv2_ViTS14"]["train"], y_tr, folds,
        backbone_embs["Frozen_DINOv2_ViTS14"]["valid"], backbone_embs["Frozen_DINOv2_ViTS14"]["test"],
        c_grid, make_logreg_pipeline,
    )

    # 4d. Clean Leak-Free Multi-Backbone + Classical Fusion (100% independent of legacy checkpoints)
    stack_tr_clean = np.hstack([
        p_dino_frozen.oof_logits,
        p_conv_frozen.oof_logits,
        p_eff_frozen.oof_logits,
        p_cls_svm.oof_logits,
        p_cls_lgbm.oof_logits,
    ])
    stack_va_clean = np.hstack([
        p_dino_frozen.valid_logits,
        p_conv_frozen.valid_logits,
        p_eff_frozen.valid_logits,
        p_cls_svm.valid_logits,
        p_cls_lgbm.valid_logits,
    ])
    stack_te_clean = np.hstack([
        p_dino_frozen.test_logits,
        p_conv_frozen.test_logits,
        p_eff_frozen.test_logits,
        p_cls_svm.test_logits,
        p_cls_lgbm.test_logits,
    ])
    p_clean_fusion = run_group_cv_probe(
        "Clean_MultiBackbone_Fusion", "MultimodalClean",
        stack_tr_clean, y_tr, folds, stack_va_clean, stack_te_clean,
        [{"C": 0.05}, {"C": 0.1}, {"C": 0.3}, {"C": 1.0}],
        make_logreg_pipeline,
    )

    # 4e. Full Multimodal Clinical Ensemble (balanced 2-branch meta-stack: Clean Fusion + Cropped CNN TTA)
    stack_tr_full = np.hstack([p_clean_fusion.oof_logits, legacy_oof_crop_logits])
    stack_va_full = np.hstack([p_clean_fusion.valid_logits, legacy_valid_crop["logits_tta_mean"]])
    stack_te_full = np.hstack([p_clean_fusion.test_logits, legacy_test_crop["logits_tta_mean"]])
    p_full_fusion = run_group_cv_probe(
        "Full_Multimodal_Ensemble", "MultimodalHybrid",
        stack_tr_full, y_tr, folds, stack_va_full, stack_te_full,
        [{"C": 0.01}, {"C": 0.05}, {"C": 0.1}, {"C": 0.3}, {"C": 1.0}],
        make_logreg_pipeline,
    )

    # =========================================================================
    # 5. Consolidate Benchmark Table & Paired Statistical Significance
    # =========================================================================
    _log("5/6 Computing benchmark tables, paired McNemar/bootstrap tests, calibration, conformal, and triage...")
    clean_mask = audit.valid_clean_mask

    # Legacy Track A probability variants
    probs_leg_raw_notta = _softmax(legacy_valid_raw["logits_no_tta_mean"])
    probs_leg_raw_tta_prob = legacy_valid_raw["probs_tta_mean"]
    probs_leg_raw_tta_logit = _softmax(legacy_valid_raw["logits_tta_mean"])
    probs_leg_crop_notta = _softmax(legacy_valid_crop["logits_no_tta_mean"])
    probs_leg_crop_tta = _softmax(legacy_valid_crop["logits_tta_mean"])

    from sklearn.metrics import f1_score
    oof_f1_leg_raw = float(f1_score(y_tr, np.argmax(legacy_oof_raw_logits, axis=1), average="macro"))
    oof_f1_leg_crop = float(f1_score(y_tr, np.argmax(legacy_oof_crop_logits, axis=1), average="macro"))

    model_registry: list[tuple[str, str, str, np.ndarray, float | None]] = [
        ("Legacy_EffNetB0_Raw_NoTTA", "TrackA_Legacy", "FineTunedCNN", probs_leg_raw_notta, oof_f1_leg_raw),
        ("Legacy_EffNetB0_Raw_TTA_ProbAvg", "TrackA_Legacy", "FineTunedCNN", probs_leg_raw_tta_prob, None),
        ("Legacy_EffNetB0_Raw_TTA_LogitAvg", "TrackA_Legacy", "FineTunedCNN", probs_leg_raw_tta_logit, None),
        ("Legacy_EffNetB0_Cropped_NoTTA", "TrackA_Counterfactual", "FineTunedCNN", probs_leg_crop_notta, None),
        ("Legacy_EffNetB0_Cropped_TTA", "TrackA_Counterfactual", "FineTunedCNN", probs_leg_crop_tta, oof_f1_leg_crop),
    ]

    probe_list = [
        p_short_raw,
        p_short_post,
        p_cls_svm,
        p_cls_lgbm,
        p_eff_frozen,
        p_conv_frozen,
        p_dino_frozen,
        p_clean_fusion,
        p_full_fusion,
    ]
    for pr in probe_list:
        oof_f1_pr = float(f1_score(y_tr, np.argmax(pr.oof_probs, axis=1), average="macro"))
        track_lbl = "TrackB_Hybrid" if pr.name == "Full_Multimodal_Ensemble" else "TrackB_Clean"
        model_registry.append((pr.name, track_lbl, pr.family, pr.valid_probs, oof_f1_pr))

    bench_rows = []
    valid_probs_map: dict[str, np.ndarray] = {}
    for mname, track, fam, vprobs, oof_f1 in model_registry:
        valid_probs_map[mname] = vprobs
        bench_rows.append(_record_benchmark_row(mname, track, fam, y_va, vprobs, clean_mask, oof_f1=oof_f1))

    df_bench = pd.DataFrame(bench_rows).sort_values("valid_f1_macro", ascending=False).reset_index(drop=True)
    # Write scalar columns cleanly to CSV (keep confusion_matrix in verified_summary.json)
    df_bench.drop(columns=["confusion_matrix"]).to_csv(METRICS_DIR / "model_benchmark.csv", index=False)

    # Paired comparisons against top Clean_MultiBackbone_Fusion AND top Legacy_EffNetB0_Raw_NoTTA
    sig_clean_vs_others = paired_model_comparison(
        "Clean_MultiBackbone_Fusion",
        valid_probs_map["Clean_MultiBackbone_Fusion"],
        {k: v for k, v in valid_probs_map.items() if k != "Clean_MultiBackbone_Fusion"},
        y_va,
        n_boot=2000,
        seed=RANDOM_SEED,
    )
    sig_full_vs_others = paired_model_comparison(
        "Full_Multimodal_Ensemble",
        valid_probs_map["Full_Multimodal_Ensemble"],
        {k: v for k, v in valid_probs_map.items() if k != "Full_Multimodal_Ensemble"},
        y_va,
        n_boot=2000,
        seed=RANDOM_SEED,
    )
    pd.DataFrame(sig_clean_vs_others + sig_full_vs_others).to_csv(METRICS_DIR / "paired_significance_tests.csv", index=False)

    # =========================================================================
    # 6. Calibration, Split Conformal, Clinical Cost & Risk-Coverage Triage
    # =========================================================================
    calib_specs = [
        (
            "Clean_MultiBackbone_Fusion",
            p_clean_fusion.oof_logits,
            p_clean_fusion.valid_logits,
            p_clean_fusion.test_logits,
        ),
        (
            "Full_Multimodal_Ensemble",
            p_full_fusion.oof_logits,
            p_full_fusion.valid_logits,
            p_full_fusion.test_logits,
        ),
        (
            "Legacy_EffNetB0_Raw_NoTTA",
            legacy_oof_raw_logits,
            legacy_valid_raw["logits_no_tta_mean"],
            legacy_test_crop["logits_tta_mean"],
        ),
        (
            "Legacy_EffNetB0_Cropped_TTA",
            legacy_oof_crop_logits,
            legacy_valid_crop["logits_tta_mean"],
            legacy_test_crop["logits_tta_mean"],
        ),
    ]

    calib_rows = []
    rel_rows = []
    conformal_rows = []
    cost_rows = []
    rc_rows = []
    aurc_map = {}

    best_clean_cal_test_probs: np.ndarray | None = None
    conformal_clean_sets_10: list[list[int]] = []

    for cname, oof_lg, val_lg, te_lg in calib_specs:
        raw_val_p = _softmax(val_lg)
        temp_scaler = TemperatureScaler().fit(oof_lg, y_tr)
        ts_val_p = temp_scaler.predict_proba(val_lg)
        ts_oof_p = temp_scaler.predict_proba(oof_lg)
        vec_scaler = VectorScaler(l2_reg=1e-2).fit(oof_lg, y_tr)
        vs_val_p = vec_scaler.predict_proba(val_lg)

        for method_lbl, vp, extra in (
            ("Uncalibrated", raw_val_p, {"temperature": 1.0}),
            ("TemperatureScaling", ts_val_p, {"temperature": temp_scaler.temperature_}),
            ("VectorScaling", vs_val_p, {"temperature": None}),
        ):
            ev = evaluate_multiclass_predictions(y_va, vp)
            calib_rows.append(
                {
                    "model": cname,
                    "calibration": method_lbl,
                    "temperature": extra["temperature"],
                    "nll": ev["nll"],
                    "brier_score": ev["brier_score"],
                    "ece_15": ev["ece_15"],
                    "f1_macro": ev["f1_macro"],
                    "accuracy": ev["accuracy"],
                }
            )
            if method_lbl in ("Uncalibrated", "TemperatureScaling"):
                for b_row in compute_reliability_bins(y_va, vp, n_bins=10):
                    rel_rows.append({"model": cname, "calibration": method_lbl, **b_row})

        # Split Conformal Prediction on Temperature-Scaled OOF -> Valid (Randomized APS per Romano et al., 2020)
        for c_method in ("lac", "aps"):
            sc = SplitConformalClassifier(
                method=c_method,
                randomized=(c_method == "aps"),
                seed=RANDOM_SEED,
            ).fit(ts_oof_p, y_tr)
            for row_c in sc.evaluate_alphas(ts_val_p, y_va, alphas=(0.05, 0.10, 0.15, 0.20)):
                conformal_rows.append({"model": cname, **row_c})
                if cname == "Clean_MultiBackbone_Fusion" and c_method == "aps" and abs(row_c["alpha"] - 0.10) < 1e-6:
                    best_clean_cal_test_probs = temp_scaler.predict_proba(te_lg)
                    conformal_clean_sets_10, _ = sc.predict_sets(best_clean_cal_test_probs, alpha=0.10)

        # Bayes minimum-risk clinical cost vs MAP argmax
        for d_row in evaluate_clinical_cost_decision(y_va, ts_val_p, CLINICAL_COST_MATRIX):
            cost_rows.append({"model": cname, **d_row})

        # Selective Risk-Coverage curve
        rc = compute_risk_coverage_curve(y_va, ts_val_p)
        aurc_map[cname] = rc["aurc"]
        for r_row in rc["curve"]:
            rc_rows.append({"model": cname, "aurc": rc["aurc"], **r_row})

    pd.DataFrame(calib_rows).to_csv(METRICS_DIR / "calibration_summary.csv", index=False)
    pd.DataFrame(rel_rows).to_csv(METRICS_DIR / "reliability_bins.csv", index=False)
    pd.DataFrame(conformal_rows).to_csv(METRICS_DIR / "conformal_prediction.csv", index=False)
    pd.DataFrame(cost_rows).to_csv(METRICS_DIR / "clinical_cost_triage.csv", index=False)
    pd.DataFrame(rc_rows).to_csv(METRICS_DIR / "risk_coverage_triage.csv", index=False)

    # Select calibrated best overall model (Full_Multimodal_Ensemble or Clean_MultiBackbone_Fusion) for local TestPredictions.csv
    # Note: Use best clean calibrated model for public-safe distribution audit + Full Ensemble calibrated probs
    assert best_clean_cal_test_probs is not None
    ts_full = TemperatureScaler().fit(p_full_fusion.oof_logits, y_tr)
    test_probs_final = ts_full.predict_proba(p_full_fusion.test_logits)
    test_preds_idx = np.argmax(test_probs_final, axis=1)
    test_preds_labels = [CLASSES[i] for i in test_preds_idx]
    test_entropies = compute_predictive_entropy(test_probs_final)
    test_max_probs = np.max(test_probs_final, axis=1)

    # Save local gitignored TestPredictions.csv cleanly (filenames strictly stay local!)
    out_test_df = pd.DataFrame({"Images": [p.name for p in audit.test_paths], "Labels": test_preds_labels})
    out_test_df.to_csv(REPO_ROOT / "TestPredictions.csv", index=False)

    # Aggregate non-identifying test distribution summary
    test_dist_rows = []
    for c_idx, c_name in enumerate(CLASSES):
        mask = test_preds_idx == c_idx
        test_dist_rows.append(
            {
                "predicted_class": c_name,
                "count": int(mask.sum()),
                "share_pct": float(100.0 * mask.mean()),
                "mean_confidence": float(test_max_probs[mask].mean()) if mask.any() else 0.0,
                "mean_entropy": float(test_entropies[mask].mean()) if mask.any() else 0.0,
            }
        )
    pd.DataFrame(test_dist_rows).to_csv(METRICS_DIR / "test_distribution_audit.csv", index=False)

    # Master strict verified summary JSON (strictly zero filenames or PII)
    verified_summary = {
        "forensic_audit": audit.summary,
        "border_crop_stats": audit.border_stats_df.to_dict(orient="records"),
        "gradcam_summary": gradcam_summary,
        "selected_probe_hyperparameters": {pr.name: pr.best_param for pr in probe_list},
        "model_benchmark": bench_rows,
        "paired_significance_clean": sig_clean_vs_others,
        "paired_significance_full": sig_full_vs_others,
        "calibration_summary": calib_rows,
        "conformal_prediction": conformal_rows,
        "clinical_cost_triage": cost_rows,
        "aurc_scores": aurc_map,
        "test_prediction_distribution": {
            "n_test": len(audit.test_paths),
            "clean_aps_alpha10_mean_set_size": float(np.mean([len(s) for s in conformal_clean_sets_10]))
            if conformal_clean_sets_10
            else 0.0,
            "class_breakdown": test_dist_rows,
        },
        "pipeline_runtime_seconds": round(float(time.perf_counter() - t_start), 2),
        "peak_rss_mb": round(_rss_mb(), 1),
    }
    write_strict_json(METRICS_DIR / "verified_summary.json", verified_summary)
    _log(f"Pipeline completed cleanly in {time.perf_counter() - t_start:.1f}s.")


if __name__ == "__main__":
    main()
