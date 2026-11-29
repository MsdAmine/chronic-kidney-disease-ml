"""Verified source schema and the exploration boundary from Issue #3."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SOURCE_SHA256 = (
    "0eeea8d17f5ad8792d854999d6ddf1602ec4e116616f6ccdfdaef0ba8109e694"
)
NUMERICAL = [
    "age", "bp", "bgr", "bu", "sc", "sod", "pot", "hemo", "pcv",
    "wbcc", "rbcc",
]
GRADES = ["al", "su"]
NOMINAL = [
    "rbc", "pc", "pcc", "ba", "htn", "dm", "cad", "appet", "pe", "ane",
]
FEATURES = [
    "age", "bp", "sg", "al", "su", "rbc", "pc", "pcc", "ba", "bgr",
    "bu", "sc", "sod", "pot", "hemo", "pcv", "wbcc", "rbcc", "htn",
    "dm", "cad", "appet", "pe", "ane",
]
LEVELS = {
    "al": [0, 1, 2, 3, 4, 5], "su": [0, 1, 2, 3, 4, 5],
    "sg": [1.005, 1.010, 1.015, 1.020, 1.025],
}


def load_exploration_data(project_root: Path):
    """Return exploration X, binary y and partition metadata only."""
    path = Path(project_root) / "data/raw/chronic_kidney_disease.csv"
    if not path.is_file():
        raise FileNotFoundError("Run src/download_data.py from the repo root.")
    checksum = hashlib.sha256(path.read_bytes()).hexdigest()
    if checksum != SOURCE_SHA256:
        raise ValueError("Raw CSV checksum differs from Issue #3.")
    data = pd.read_csv(path)
    if (data.shape != (400, 25)
            or data.columns.tolist() != FEATURES + ["class"]):
        raise ValueError("Unexpected source shape or schema.")
    labels = data["class"].str.strip()
    if labels.isna().any() or set(labels) != {"ckd", "notckd"}:
        raise ValueError("Missing or unexpected target labels.")
    exploration, holdout = train_test_split(
        np.arange(len(data)), test_size=0.20, random_state=42,
        shuffle=True, stratify=labels,
    )
    assert len(exploration) == 320 and len(holdout) == 80
    assert np.intersect1d(exploration, holdout).size == 0
    x = data.loc[exploration, FEATURES].copy()
    y = labels.loc[exploration].map({"ckd": 1, "notckd": 0}).copy()
    return x, y, {
        "exploration_indices": exploration, "holdout_indices": holdout,
        "source_sha256": checksum, "random_state": 42,
    }
