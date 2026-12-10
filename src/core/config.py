"""Frozen clinical classification protocols, cost matrices, and paths."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = REPO_ROOT / "dataset"
CHECKPOINTS_DIR = REPO_ROOT / "checkpoints"
METRICS_DIR = REPO_ROOT / "reports" / "metrics"
FIGURES_DIR = REPO_ROOT / "reports" / "figures"
DOCS_DIR = REPO_ROOT / "docs"
LOCAL_OUTPUTS_DIR = REPO_ROOT / "outputs_local"
FILTERBANK_PATH = REPO_ROOT / "src" / "features" / "assets" / "filterbank.mat"

# Canonical alphabetical label mapping matching sklearn LabelEncoder
CLASSES: tuple[str, ...] = ("Gerd", "Gerd Normal", "Polyp", "Polyp Normal")
CLASS_TO_IDX: dict[str, int] = {c: i for i, c in enumerate(CLASSES)}

# Hierarchical anatomical & diagnostic groupings
UPPER_GI_CLASSES = (0, 1)  # Gerd, Gerd Normal
LOWER_GI_CLASSES = (2, 3)  # Polyp, Polyp Normal
PATHOLOGY_CLASSES = (0, 2)  # Gerd, Polyp
NORMAL_CLASSES = (1, 3)  # Gerd Normal, Polyp Normal

# Asymmetric clinical misclassification cost matrix C[true_y, pred_y]
# Penalizes missed Polyp (10x) and missed GERD (5x) relative to false-positive alerts (1x).
CLINICAL_COST_MATRIX = np.array(
    [
        [0.0, 5.0, 3.0, 5.0],   # True: Gerd
        [1.0, 0.0, 1.0, 0.5],   # True: Gerd Normal
        [3.0, 10.0, 0.0, 10.0], # True: Polyp
        [1.0, 0.5, 1.0, 0.0],   # True: Polyp Normal
    ],
    dtype=np.float64,
)

# Frozen experimental protocol constants
RANDOM_SEED = 42
N_FOLDS = 5
DHASH_HAMMING_THRESHOLD = 4
FOV_BLACK_THRESHOLD = 15
FOV_INSET_RATIO = 0.08
CANONICAL_IMG_SIZE = 256
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_scratch_dir() -> Path:
    """Return writable scratch directory for cached embeddings and logs outside Git."""
    env_dir = os.environ.get("ENDOSCOPY_SCRATCH_DIR")
    if env_dir:
        path = Path(env_dir).expanduser()
    else:
        default_nvme = Path.home() / "data-scratch" / "endoscopy-ml"
        path = default_nvme if default_nvme.parent.exists() else (REPO_ROOT / ".scratch")
    path.mkdir(parents=True, exist_ok=True)
    return path
