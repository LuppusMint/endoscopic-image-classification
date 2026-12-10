"""Generate 6 aggregate 300-DPI statistical figures from verified metrics without any clinical photos."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.core.config import CLASSES, FIGURES_DIR, METRICS_DIR

mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.facecolor": "white",
        "axes.facecolor": "#fbfcfd",
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    }
)

PALETTE_TRACK = {
    "ShortcutAudit": "#7f8c8d",
    "Classical": "#2980b9",
    "FrozenVision": "#16a085",
    "TrackA_Legacy": "#c0392b",
    "TrackA_Counterfactual": "#e67e22",
    "TrackB_Clean": "#1f4e79",
    "TrackB_Hybrid": "#6c3483",
}


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def plot_forensic_shortcut_and_duplicates(metrics_dir: Path, figures_dir: Path) -> Path:
    """Figure 01: Acquisition resolution confounding, FOV black-border removal, and dHash leakage."""
    audit = _load_json(metrics_dir / "forensic_audit.json")
    df_res = pd.read_csv(metrics_dir / "resolution_class_crosstab.csv")
    df_border = pd.read_csv(metrics_dir / "border_crop_audit.csv")

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    fig.suptitle(
        "Forensic Data Integrity Audit: Acquisition Resolution Confounding, Frame Borders, and Duplicate Leakage",
        fontsize=12,
        fontweight="bold",
        y=1.03,
    )

    # Panel A: Resolution x Class share (%) on combined Train+Valid
    ax = axes[0]
    df_res["Total"] = df_res["Train_Count"] + df_res["Valid_Count"]
    piv = df_res.pivot(index="Class", columns="Resolution", values="Total").fillna(0.0)
    piv = piv.reindex(CLASSES)
    piv_pct = piv.div(piv.sum(axis=1), axis=0) * 100.0
    cols = sorted(piv_pct.columns.tolist())
    im = ax.imshow(piv_pct[cols].to_numpy(), cmap="YlGnBu", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(np.arange(len(cols)))
    ax.set_xticklabels(cols, rotation=25, ha="right", fontsize=8.5)
    ax.set_yticks(np.arange(len(CLASSES)))
    ax.set_yticklabels(CLASSES, fontsize=9)
    for i in range(len(CLASSES)):
        for j in range(len(cols)):
            val = float(piv_pct[cols].iloc[i, j])
            cnt = int(piv[cols].iloc[i, j])
            txt_c = "white" if val > 55 else "#1a252f"
            ax.text(j, i, f"{val:.1f}%\n(n={cnt})", ha="center", va="center", color=txt_c, fontsize=7.8)
    rs = audit["resolution_shortcut_test"]
    ax.set_title(f"A. Acquisition Resolution x Class\n(Train Cramér's V={rs['train_cramers_v']:.3f}, p={rs['train_p_value']:.1e})")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Class Share (%)")

    # Panel B: Raw vs Post-Crop border black fraction (clip lower error at 0 since fraction >= 0)
    ax = axes[1]
    b_tr = df_border[df_border["split"] == "train"].set_index("class").reindex(CLASSES)
    x = np.arange(len(CLASSES))
    w = 0.36
    raw_mean_pct = b_tr["raw_black_frac_mean"].to_numpy() * 100.0
    raw_std_pct = b_tr["raw_black_frac_std"].to_numpy() * 100.0
    post_mean_pct = b_tr["post_crop_black_frac_mean"].to_numpy() * 100.0
    post_std_pct = b_tr["post_crop_black_frac_std"].to_numpy() * 100.0
    ax.bar(
        x - w / 2,
        raw_mean_pct,
        width=w,
        yerr=[np.minimum(raw_mean_pct, raw_std_pct), raw_std_pct],
        capsize=3,
        color="#c0392b",
        alpha=0.85,
        label="Raw Frame Border (%)",
    )
    ax.bar(
        x + w / 2,
        post_mean_pct,
        width=w,
        yerr=[np.minimum(post_mean_pct, post_std_pct), post_std_pct],
        capsize=3,
        color="#1f618d",
        alpha=0.90,
        label="Post-Crop FOV Border (%)",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(CLASSES, rotation=18, ha="right")
    ax.set_ylim(0, float(np.max(raw_mean_pct + raw_std_pct)) * 1.18)
    ax.set_ylabel("Dark Frame Border Area (%)")
    ax.set_title("B. Peripheral Bezel Shortcut Removal\n(Mean + SD Black Border Fraction, Train n=2,804)")
    ax.legend(frameon=True, fontsize=8, loc="upper right")

    # Panel C: Perceptual & Exact Duplicate Leakage Audit
    ax = axes[2]
    da = audit["duplicate_audit"]
    labels_c = [
        "Train Near-Dup Clusters\n(dHash <= 4)",
        "Cross-Fold Leaked in\nLegacy StratifiedKFold",
        "Cross-Fold Leaked in\nStratifiedGroupKFold",
        "Train<->Valid Near-Dup\nClusters (dHash <= 4)",
        "Train<->Test Exact SHA\n/ Near-Dup Clusters",
    ]
    vals_c = [
        da["near_dup_groups_within_train"],
        da["legacy_skf_near_dup_cross_fold_groups"],
        da["clean_sgkf_near_dup_cross_fold_groups"],
        da["near_dup_groups_cross_train_valid"],
        da["near_dup_groups_cross_train_test"],
    ]
    colors_c = ["#34495e", "#c0392b", "#27ae60", "#d35400", "#8e44ad"]
    y_pos = np.arange(len(labels_c))
    bars = ax.barh(y_pos, vals_c, color=colors_c, alpha=0.88, height=0.58)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels_c, fontsize=8.3)
    ax.invert_yaxis()
    ax.set_xlabel("Cluster Count")
    ax.set_title("C. Near-Duplicate Clusters & Cross-Split Leakage")
    for bar, v in zip(bars, vals_c):
        ax.text(v + 0.4, bar.get_y() + bar.get_height() / 2, f"{v}", va="center", fontsize=8.8, fontweight="bold")
    ax.set_xlim(0, max(vals_c) + 5)

    plt.tight_layout()
    out = figures_dir / "01_forensic_shortcut_and_duplicates.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_multiparadigm_benchmark_and_ablation(metrics_dir: Path, figures_dir: Path) -> Path:
    """Figure 02: Forest plot of Macro-F1 (95% bootstrap CIs) + per-class F1 heatmap."""
    df = pd.read_csv(metrics_dir / "model_benchmark.csv").sort_values("valid_f1_macro", ascending=True).reset_index(drop=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6.8), gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.suptitle(
        "Multi-Paradigm Endoscopic Classification Benchmark (Validation n=601 vs Deduplicated n=505)",
        fontsize=12,
        fontweight="bold",
        y=1.01,
    )

    y_pos = np.arange(len(df))
    colors = [PALETTE_TRACK.get(t, "#2c3e50") for t in df["track"]]
    xerr_low = df["valid_f1_macro"] - df["valid_f1_ci95_low"]
    xerr_high = df["valid_f1_ci95_high"] - df["valid_f1_macro"]

    for idx, row in df.iterrows():
        c = colors[idx]
        ax1.errorbar(
            row["valid_f1_macro"],
            idx,
            xerr=[[xerr_low.iloc[idx]], [xerr_high.iloc[idx]]],
            fmt="o",
            color=c,
            ecolor=c,
            elinewidth=2.0,
            capsize=3.5,
            markersize=6.5,
        )
        ax1.scatter(
            row["clean_valid_f1_macro"],
            idx,
            marker="D",
            s=36,
            facecolor="white",
            edgecolor=c,
            linewidth=1.5,
            zorder=5,
        )
        ax1.text(
            row["valid_f1_ci95_high"] + 0.012,
            idx,
            f"{row['valid_f1_macro']:.3f} [{row['valid_f1_ci95_low']:.3f}, {row['valid_f1_ci95_high']:.3f}]",
            va="center",
            fontsize=8.0,
            color="#222222",
        )

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(df["model"], fontsize=8.6)
    ax1.set_xlim(0.05, 1.15)
    ax1.set_xlabel("Macro-F1 Score")
    ax1.set_title("A. Validation Macro-F1 with 95% Stratified Bootstrap CIs\n(Filled Circle: All Valid n=601 | Hollow Diamond: Clean Dedup n=505)")

    legend_handles = [
        mpl.lines.Line2D([0], [0], color=col, marker="o", linestyle="-", label=lbl, markersize=6)
        for lbl, col in PALETTE_TRACK.items()
    ]
    ax1.legend(handles=legend_handles, loc="lower right", fontsize=7.6, frameon=True, ncol=2)

    # Panel B: Per-Class F1 Heatmap (ordered top-to-bottom descending Macro-F1)
    df_desc = df.iloc[::-1].reset_index(drop=True)
    f1_cols = ["f1_Gerd", "f1_Gerd_Normal", "f1_Polyp", "f1_Polyp_Normal"]
    mat = df_desc[f1_cols].to_numpy()
    im = ax2.imshow(mat, cmap="RdYlGn", vmin=0.0, vmax=0.95, aspect="auto")
    ax2.set_xticks(np.arange(4))
    ax2.set_xticklabels(["Gerd", "Gerd Normal", "Polyp", "Polyp Normal"], rotation=20, ha="right", fontsize=9)
    ax2.set_yticks(np.arange(len(df_desc)))
    ax2.set_yticklabels(df_desc["model"], fontsize=8.2)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            txt_c = "black" if 0.25 <= v <= 0.85 else "white"
            ax2.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=7.8, color=txt_c)
    ax2.set_title("B. Per-Class F1 Decomposition\n(Sorted Descending by Macro-F1)")
    ax2.grid(False)
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04, label="Class F1")

    plt.tight_layout()
    out = figures_dir / "02_multiparadigm_benchmark_and_ablation.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_confusion_hierarchy_and_errors(metrics_dir: Path, figures_dir: Path) -> Path:
    """Figure 03: Normalized confusion matrices and Upper/Lower GI vs Pathology error hierarchy."""
    summary = _load_json(metrics_dir / "verified_summary.json")
    bench_map = {row["model"]: row for row in summary["model_benchmark"]}
    target_models = [
        ("Legacy_EffNetB0_Raw_NoTTA", "Legacy 5-Fold EffNet-B0\n(Raw Frames, No TTA)"),
        ("Clean_MultiBackbone_Fusion", "Clean Multi-Backbone Fusion\n(FOV-Cropped, Leak-Free)"),
        ("Full_Multimodal_Ensemble", "Full Multimodal Ensemble\n(Clean + Cropped Fine-Tuned CNN)"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15.8, 5.2))
    fig.suptitle(
        "Clinical Error Hierarchy: Near-Perfect Upper vs Lower GI Site Separation vs Intra-Site Pathology Grading",
        fontsize=12,
        fontweight="bold",
        y=1.03,
    )

    short_labels = ["Gerd", "Gerd\nNorm", "Polyp", "Polyp\nNorm"]
    for ax, (m_key, title) in zip(axes, target_models):
        row = bench_map[m_key]
        cm = np.array(row["confusion_matrix"], dtype=np.float64)
        cm_pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0) * 100.0
        im = ax.imshow(cm_pct, cmap="Blues", vmin=0, vmax=100)
        ax.set_xticks(np.arange(4))
        ax.set_xticklabels(short_labels, fontsize=8.8)
        ax.set_yticks(np.arange(4))
        ax.set_yticklabels(short_labels, fontsize=8.8)
        ax.set_xlabel("Predicted Class")
        if ax is axes[0]:
            ax.set_ylabel("True Clinical Label")

        for i in range(4):
            for j in range(4):
                cnt = int(cm[i, j])
                pct = cm_pct[i, j]
                txt_c = "white" if pct > 52 else "#1a252f"
                ax.text(j, i, f"{cnt}\n({pct:.1f}%)", ha="center", va="center", color=txt_c, fontsize=8.0)

        # Draw crisp anatomical site quadrant separator (Upper GI [0,1] vs Lower GI [2,3])
        ax.axhline(1.5, color="#c0392b", linestyle="--", linewidth=1.6)
        ax.axvline(1.5, color="#c0392b", linestyle="--", linewidth=1.6)
        ax.grid(False)
        ax.set_title(
            f"{title}\n"
            f"F1={row['valid_f1_macro']:.3f} | Site Acc={row['valid_site_accuracy'] * 100:.2f}%\n"
            f"Errors: {row['valid_intra_site_errors']} Intra-Site vs {row['valid_cross_site_errors']} Cross-Site",
            fontsize=9.5,
        )

    fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.018, pad=0.02, label="Row-Normalized Recall (%)")
    out = figures_dir / "03_confusion_hierarchy_and_roc_pr.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_calibration_and_conformal(metrics_dir: Path, figures_dir: Path) -> Path:
    """Figure 04: Reliability diagrams, calibration NLL/Brier/ECE comparison, and Split Conformal coverage."""
    df_cal = pd.read_csv(metrics_dir / "calibration_summary.csv")
    df_rel = pd.read_csv(metrics_dir / "reliability_bins.csv")
    df_conf = pd.read_csv(metrics_dir / "conformal_prediction.csv")

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.0))
    fig.suptitle(
        "Probability Calibration & Distribution-Free Split Conformal Prediction Guarantees (Validation n=601)",
        fontsize=12,
        fontweight="bold",
        y=1.03,
    )

    # Panel A: Reliability diagrams (Uncalibrated vs Temperature Scaled)
    ax = axes[0]
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.2, label="Perfect Calibration")
    plot_specs = [
        ("Legacy_EffNetB0_Raw_NoTTA", "Uncalibrated", "#c0392b", "--", "s"),
        ("Clean_MultiBackbone_Fusion", "Uncalibrated", "#16a085", ":", "^"),
        ("Clean_MultiBackbone_Fusion", "TemperatureScaling", "#1f4e79", "-", "o"),
        ("Full_Multimodal_Ensemble", "TemperatureScaling", "#6c3483", "-", "D"),
    ]
    for m_name, cal_lbl, col, ls, mk in plot_specs:
        sub = df_rel[(df_rel["model"] == m_name) & (df_rel["calibration"] == cal_lbl)].copy()
        sub = sub[sub["count"] > 0]
        ece_row = df_cal[(df_cal["model"] == m_name) & (df_cal["calibration"] == cal_lbl)].iloc[0]
        short_m = m_name.replace("_MultiBackbone", "").replace("_Raw_NoTTA", "")
        ax.plot(
            sub["mean_conf"],
            sub["empirical_acc"],
            linestyle=ls,
            marker=mk,
            markersize=4.8,
            color=col,
            linewidth=1.7,
            label=f"{short_m} ({cal_lbl[:4]} ECE={ece_row['ece_15']:.3f})",
        )
    ax.set_xlabel("Mean Predicted Confidence")
    ax.set_ylabel("Empirical Accuracy")
    ax.set_xlim(0.2, 1.02)
    ax.set_ylim(0.2, 1.02)
    ax.set_title("A. Reliability Diagrams (10 Equal-Width Bins)")
    ax.legend(fontsize=7.6, frameon=True, loc="lower right")

    # Panel B: ECE-15 and NLL across calibration methods
    ax = axes[1]
    models_c = ["Legacy_EffNetB0_Raw_NoTTA", "Clean_MultiBackbone_Fusion", "Full_Multimodal_Ensemble"]
    short_c = ["Legacy EffNet\n(Raw)", "Clean Multi-\nBackbone", "Full Multimodal\nEnsemble"]
    methods = ["Uncalibrated", "TemperatureScaling", "VectorScaling"]
    m_cols = ["#95a5a6", "#1f618d", "#6c3483"]
    x = np.arange(len(models_c))
    w = 0.25
    for k, (meth, col) in enumerate(zip(methods, m_cols)):
        vals = [
            float(df_cal[(df_cal["model"] == m) & (df_cal["calibration"] == meth)]["ece_15"].iloc[0])
            for m in models_c
        ]
        bars = ax.bar(x + (k - 1) * w, vals, width=w, color=col, alpha=0.9, label=meth)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.002, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(short_c, fontsize=8.8)
    ax.set_ylabel("Expected Calibration Error (ECE-15, Lower = Better)")
    ax.set_title("B. Out-of-Fold Calibration Error Reduction")
    ax.legend(fontsize=8.0, frameon=True)

    # Panel C: Split Conformal Coverage & Mean Set Size across alpha
    ax = axes[2]
    ax2 = ax.twinx()
    sub_lac = df_conf[(df_conf["model"] == "Clean_MultiBackbone_Fusion") & (df_conf["method"].str.lower() == "lac")]
    sub_aps = df_conf[(df_conf["model"] == "Clean_MultiBackbone_Fusion") & (df_conf["method"].str.lower() == "aps")]
    ax.plot(
        sub_lac["target_coverage"] * 100,
        sub_lac["target_coverage"] * 100,
        "k--",
        linewidth=1.1,
        label="Target (1 - alpha)",
    )
    ax.plot(
        sub_lac["target_coverage"] * 100,
        sub_lac["empirical_coverage"] * 100,
        "o-",
        color="#1f618d",
        linewidth=2.0,
        label="LAC Empirical Coverage (%)",
    )
    ax.plot(
        sub_aps["target_coverage"] * 100,
        sub_aps["empirical_coverage"] * 100,
        "s-",
        color="#16a085",
        linewidth=2.0,
        label="APS Empirical Coverage (%)",
    )
    ax2.plot(
        sub_lac["target_coverage"] * 100,
        sub_lac["mean_set_size"],
        "o:",
        color="#c0392b",
        linewidth=1.8,
        label="LAC Mean Set Size",
    )
    ax2.plot(
        sub_aps["target_coverage"] * 100,
        sub_aps["mean_set_size"],
        "s:",
        color="#d35400",
        linewidth=1.8,
        label="APS Mean Set Size",
    )
    ax.set_xlabel("Target Nominal Coverage 1 - alpha (%)")
    ax.set_ylabel("Empirical Validation Coverage (%)", color="#1f618d")
    ax2.set_ylabel("Mean Prediction Set Size (1 to 4 classes)", color="#c0392b")
    ax.set_ylim(75, 100)
    max_sz = max(float(sub_lac["mean_set_size"].max()), float(sub_aps["mean_set_size"].max()), 1.5)
    ax2.set_ylim(1.0, max(2.2, max_sz * 1.18))
    ax2.spines["top"].set_visible(False)
    ax.set_title("C. Split Conformal Guarantees (Clean Fusion)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.2, loc="upper left", frameon=True)

    plt.tight_layout()
    out = figures_dir / "04_calibration_reliability_and_conformal.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_clinical_triage_and_test_audit(metrics_dir: Path, figures_dir: Path) -> Path:
    """Figure 05: Selective Risk-Coverage AURC, Bayes Minimum-Risk cost triage, and Test aggregate audit."""
    df_rc = pd.read_csv(metrics_dir / "risk_coverage_triage.csv")
    df_cost = pd.read_csv(metrics_dir / "clinical_cost_triage.csv")
    df_test = pd.read_csv(metrics_dir / "test_distribution_audit.csv")

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.9))
    fig.suptitle(
        "Clinical Decision Triage: Selective Risk-Coverage Abstention, Bayes Minimum-Risk Cost, and Unlabeled Cohort Audit",
        fontsize=12,
        fontweight="bold",
        y=1.03,
    )

    # Panel A: Risk-Coverage Curve
    ax = axes[0]
    rc_styles = [
        ("Legacy_EffNetB0_Raw_NoTTA", "#c0392b", "--", "Legacy EffNet Raw"),
        ("Legacy_EffNetB0_Cropped_TTA", "#e67e22", "-.", "Legacy EffNet Cropped TTA"),
        ("Clean_MultiBackbone_Fusion", "#1f618d", "-", "Clean Multi-Backbone Fusion"),
        ("Full_Multimodal_Ensemble", "#6c3483", "-", "Full Multimodal Ensemble"),
    ]
    for m_name, col, ls, lbl in rc_styles:
        sub = df_rc[df_rc["model"] == m_name].sort_values("coverage")
        aurc = float(sub["aurc"].iloc[0])
        ax.plot(
            sub["coverage"] * 100,
            sub["selective_error"] * 100,
            color=col,
            linestyle=ls,
            marker="o",
            markersize=3.8,
            linewidth=2.0,
            label=f"{lbl} (AURC={aurc:.4f})",
        )
    ax.set_xlabel("Automated Coverage Retained (%)")
    ax.set_ylabel("Selective Error Rate on Retained Cases (%)")
    ax.set_xlim(48, 102)
    ax.set_ylim(0, 22)
    ax.set_title("A. Selective Abstention Risk-Coverage Tradeoff")
    ax.legend(fontsize=7.8, frameon=True, loc="upper left")

    # Panel B: Bayes Minimum-Risk vs MAP Argmax
    ax = axes[1]
    models_b = ["Legacy_EffNetB0_Raw_NoTTA", "Clean_MultiBackbone_Fusion", "Full_Multimodal_Ensemble"]
    short_b = ["Legacy\nEffNet Raw", "Clean\nFusion", "Full\nEnsemble"]
    x = np.arange(len(models_b))
    w = 0.35
    map_costs = [
        float(df_cost[(df_cost["model"] == m) & (df_cost["decision_rule"] == "MAP_Argmax")]["mean_clinical_cost"].iloc[0])
        for m in models_b
    ]
    bmr_costs = [
        float(df_cost[(df_cost["model"] == m) & (df_cost["decision_rule"] == "Bayes_MinRisk")]["mean_clinical_cost"].iloc[0])
        for m in models_b
    ]
    map_rec = [
        float(df_cost[(df_cost["model"] == m) & (df_cost["decision_rule"] == "MAP_Argmax")]["polyp_recall"].iloc[0])
        for m in models_b
    ]
    bmr_rec = [
        float(df_cost[(df_cost["model"] == m) & (df_cost["decision_rule"] == "Bayes_MinRisk")]["polyp_recall"].iloc[0])
        for m in models_b
    ]
    b1 = ax.bar(x - w / 2, map_costs, width=w, color="#95a5a6", label="Standard MAP Argmax Cost")
    b2 = ax.bar(x + w / 2, bmr_costs, width=w, color="#1f618d", label="Bayes Minimum-Risk Cost")
    for idx_b, (bar1, bar2) in enumerate(zip(b1, b2)):
        ax.text(
            bar1.get_x() + bar1.get_width() / 2,
            bar1.get_height() + 0.012,
            f"{map_costs[idx_b]:.3f}\n(PR={map_rec[idx_b] * 100:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=7.4,
        )
        ax.text(
            bar2.get_x() + bar2.get_width() / 2,
            bar2.get_height() + 0.012,
            f"{bmr_costs[idx_b]:.3f}\n(PR={bmr_rec[idx_b] * 100:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=7.4,
            color="#1f4e79",
            fontweight="bold",
        )
    ax.set_xticks(x)
    ax.set_xticklabels(short_b)
    ax.set_ylabel("Mean Asymmetric Clinical Cost / Patient (Lower = Safer)")
    ax.set_ylim(0, max(map_costs + bmr_costs) * 1.32)
    ax.set_title("B. Bayes Cost-Sensitive Triage & Polyp Recall (PR)")
    ax.legend(fontsize=7.8, frameon=True, loc="upper right")

    # Panel C: Unlabeled Test Distribution & Predictive Entropy (aggregate only)
    ax = axes[2]
    df_t = df_test.set_index("predicted_class").reindex(CLASSES).reset_index()
    ax2 = ax.twinx()
    x_t = np.arange(len(CLASSES))
    bars_t = ax.bar(x_t, df_t["share_pct"], width=0.52, color="#2980b9", alpha=0.82, label="Predicted Share (%)")
    ax2.plot(
        x_t,
        df_t["mean_entropy"],
        "o-",
        color="#c0392b",
        linewidth=2.0,
        markersize=6,
        label="Mean Entropy (nats)",
    )
    for b, cnt, pct in zip(bars_t, df_t["count"], df_t["share_pct"]):
        ax.text(b.get_x() + b.get_width() / 2, pct + 0.8, f"{pct:.1f}%\n(n={cnt})", ha="center", va="bottom", fontsize=7.8)
    ax.set_xticks(x_t)
    ax.set_xticklabels(CLASSES, rotation=18, ha="right")
    ax.set_ylabel("Predicted Share of Test Cohort (%)", color="#2980b9")
    ax2.set_ylabel("Mean Predictive Entropy (nats)", color="#c0392b")
    ax.set_ylim(0, max(df_t["share_pct"]) * 1.30)
    ax2.set_ylim(0, max(df_t["mean_entropy"]) * 1.45)
    ax2.spines["top"].set_visible(False)
    ax.set_title("C. Unlabeled Clinical Test Cohort Audit (n=601)\n(Aggregate Distribution Only; Zero Identifiers)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="upper right", frameon=True)

    plt.tight_layout()
    out = figures_dir / "05_clinical_triage_risk_coverage_and_cost.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_gradcam_aggregate_spatial_attention(metrics_dir: Path, figures_dir: Path) -> Path:
    """Figure 06: Cohort-averaged 32x32 Grad-CAM surfaces (NO raw clinical photos) + BAR tests."""
    gc_stats = _load_json(metrics_dir / "gradcam_aggregate_stats.json")
    raw_st = gc_stats["raw_frames"]
    crop_st = gc_stats["fov_cropped_frames"]

    fig = plt.figure(figsize=(16.5, 8.0))
    gs = fig.add_gridspec(2, 6, width_ratios=[1, 1, 1, 1, 0.28, 1.45], hspace=0.38, wspace=0.18)
    fig.suptitle(
        "Cohort-Level Grad-CAM Spatial Attention Audit Across 601 Validation Frames (Zero Patient Imagery Retained)",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )

    grid_n = int(raw_st["heatmap_grid"])
    b_pix = grid_n * 0.10

    for row_idx, (mode_lbl, st) in enumerate([("Raw Input Frames", raw_st), ("FOV-Cropped Frames", crop_st)]):
        for col_idx, c_name in enumerate(CLASSES):
            ax = fig.add_subplot(gs[row_idx, col_idx])
            hmap = np.array(st["per_class_mean_heatmaps"][c_name], dtype=np.float64)
            im = ax.imshow(hmap, cmap="inferno", vmin=0.0, vmax=max(0.55, float(hmap.max())))
            # Draw dashed box marking inner 80% lumen vs outer 10% peripheral frame zone
            rect = mpl.patches.Rectangle(
                (b_pix - 0.5, b_pix - 0.5),
                grid_n - 2 * b_pix,
                grid_n - 2 * b_pix,
                linewidth=1.3,
                edgecolor="#00e5ff",
                facecolor="none",
                linestyle="--",
            )
            ax.add_patch(rect)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            bar_info = st["per_class_bar"][c_name]
            ax.set_title(
                f"{c_name} (n={bar_info['n']})\nBAR = {bar_info['bar_mean'] * 100:.1f}% ± {bar_info['bar_std'] * 100:.1f}%",
                fontsize=8.6,
            )
            if col_idx == 0:
                ax.set_ylabel(mode_lbl, fontsize=9.5, fontweight="bold")

    # Right summary panel spanning both rows (column 5 after spacer column 4): Border Attribution Ratio
    ax_bar = fig.add_subplot(gs[:, 5])
    y_pos = np.arange(len(CLASSES))
    h = 0.34
    raw_means = [raw_st["per_class_bar"][c]["bar_mean"] * 100.0 for c in CLASSES]
    raw_stds = [raw_st["per_class_bar"][c]["bar_std"] * 100.0 for c in CLASSES]
    crop_means = [crop_st["per_class_bar"][c]["bar_mean"] * 100.0 for c in CLASSES]
    crop_stds = [crop_st["per_class_bar"][c]["bar_std"] * 100.0 for c in CLASSES]

    ax_bar.barh(
        y_pos - h / 2,
        raw_means,
        height=h,
        xerr=raw_stds,
        capsize=3,
        color="#c0392b",
        alpha=0.86,
        label=f"Raw Frames (overall={raw_st['overall_bar_mean'] * 100:.1f}%)",
    )
    ax_bar.barh(
        y_pos + h / 2,
        crop_means,
        height=h,
        xerr=crop_stds,
        capsize=3,
        color="#1f618d",
        alpha=0.90,
        label=f"FOV-Cropped (overall={crop_st['overall_bar_mean'] * 100:.1f}%)",
    )
    ax_bar.axvline(36.0, color="#7f8c8d", linestyle=":", linewidth=1.2, label="Uniform Baseline (36.0%)")
    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels(CLASSES, fontsize=9)
    ax_bar.invert_yaxis()
    ax_bar.set_xlim(0, 41)
    ax_bar.set_xlabel("Outer-10% Border Attribution Ratio (%)")
    ax_bar.set_title(
        "Border Saliency Energy\n"
        f"Raw KW p={raw_st['kruskal_p_value']:.2e}\n"
        f"Polyp Normal vs Others p={raw_st['polyp_normal_vs_others_p_value']:.2e}",
        fontsize=9.2,
    )
    ax_bar.legend(fontsize=7.6, frameon=True, loc="upper center", bbox_to_anchor=(0.5, -0.11))

    cax = fig.add_axes([0.12, 0.04, 0.48, 0.018])
    fig.colorbar(im, cax=cax, orientation="horizontal", label="Mean Cohort-Averaged Positive Grad-CAM Saliency Intensity")

    out = figures_dir / "06_gradcam_aggregate_spatial_attention.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def generate_all_figures(
    metrics_dir: Path = METRICS_DIR,
    figures_dir: Path = FIGURES_DIR,
) -> list[Path]:
    """Generate all 6 verified statistical figures into reports/figures/."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    return [
        plot_forensic_shortcut_and_duplicates(metrics_dir, figures_dir),
        plot_multiparadigm_benchmark_and_ablation(metrics_dir, figures_dir),
        plot_confusion_hierarchy_and_errors(metrics_dir, figures_dir),
        plot_calibration_and_conformal(metrics_dir, figures_dir),
        plot_clinical_triage_and_test_audit(metrics_dir, figures_dir),
        plot_gradcam_aggregate_spatial_attention(metrics_dir, figures_dir),
    ]
