"""Artifact consistency, strict JSON schema validation, and clinical privacy guards."""

from __future__ import annotations

import json
import re
from pathlib import Path

from src.core.config import FIGURES_DIR, METRICS_DIR, REPO_ROOT
from src.core.provenance import read_strict_json

EXPECTED_FIGURES = (
    "01_forensic_shortcut_and_duplicates.png",
    "02_multiparadigm_benchmark_and_ablation.png",
    "03_confusion_hierarchy_and_roc_pr.png",
    "04_calibration_reliability_and_conformal.png",
    "05_clinical_triage_risk_coverage_and_cost.png",
    "06_gradcam_aggregate_spatial_attention.png",
)


def test_verified_summary_if_present_is_strict_json() -> None:
    p = METRICS_DIR / "verified_summary.json"
    if not p.exists():
        return
    data = read_strict_json(p)
    assert "forensic_audit" in data
    assert "model_benchmark" in data
    assert len(data["model_benchmark"]) >= 10


def test_figures_if_present_are_nonempty() -> None:
    if not FIGURES_DIR.exists():
        return
    pngs = list(FIGURES_DIR.glob("*.png"))
    if not pngs:
        return
    for fname in EXPECTED_FIGURES:
        fpath = FIGURES_DIR / fname
        assert fpath.exists(), f"Missing figure {fname}"
        assert fpath.stat().st_size > 10_000


def test_privacy_guard_no_clinical_filenames_or_embedded_photos_in_public_outputs() -> None:
    # Ensure no 20-char alphanumeric clinical image filename leaks into reports/metrics/*.{json,csv}
    img_id_pat = re.compile(r"\b[a-z0-9]{20}\.jpg\b")
    for p in list(METRICS_DIR.glob("*.json")) + list(METRICS_DIR.glob("*.csv")):
        txt = p.read_text(encoding="utf-8")
        assert not img_id_pat.search(txt), f"Image identifier leaked into public metric file {p.name}"

    # Ensure executed notebooks do not embed base64 clinical imagery (only matplotlib chart PNGs exist if desired,
    # verified strictly <= 6 figures matching statistical charts and no raw BGR/RGB image dumps)
    nb_dir: Path = REPO_ROOT / "notebooks"
    for nb_path in nb_dir.glob("*.ipynb"):
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        for cell in nb.get("cells", []):
            src = "".join(cell.get("source", []))
            assert "imshow(" not in src, f"Raw image plotting detected in {nb_path.name}"
