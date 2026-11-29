"""Limited development search and guarded, aggregate-only holdout evaluation."""

from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
import tempfile
import warnings

import numpy as np
import pandas as pd

from src.data import FEATURES, SOURCE_SHA256, load_exploration_data
from src.modeling import build_folds, build_models, evaluate_models, score_predictions

C_VALUES = (0.01, 0.1, 1.0, 10.0)
PREPROCESSING = dict(
    numerical_imputation="median", categorical_imputation="constant",
    add_indicators=False, encoding="ordinal", scaler="standard",
    transform="none", outliers="none",
)
RULE = "F1 improvement >=0.01, recall not reduced; otherwise baseline C=1"


def _now():
    return datetime.now(timezone.utc).isoformat()


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _exclusive_json(path, value):
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def build_final_pipeline(c):
    """Reuse the Issue #7 baseline; change only regularization strength."""
    if c not in C_VALUES:
        raise ValueError("C is outside the approved search space.")
    return build_models()["Logistic Regression"].set_params(classifier__C=c)


def select_regularization(results):
    """Keep baseline unless F1 improves >=0.01 without losing recall."""
    means = results.groupby("C")[["f1", "recall"]].mean()
    baseline = means.loc[1.0]
    eligible = [c for c in C_VALUES if c != 1.0
                and means.loc[c, "f1"] >= baseline["f1"] + 0.01
                and means.loc[c, "recall"] >= baseline["recall"]]
    if not eligible:
        return 1.0
    return float(min(eligible, key=lambda c: (
        -means.loc[c, "f1"], -means.loc[c, "recall"], c
    )))


def search_development(x, y, folds):
    """Four settings, same folds, fresh complete pipelines: 20 fits."""
    models = {f"C={c}": build_final_pipeline(c) for c in C_VALUES}
    results, _ = evaluate_models(x, y, models, folds)
    results.insert(1, "C", results["model"].map(
        {f"C={c}": c for c in C_VALUES}
    ))
    if results["warnings"].ne("").any():
        raise RuntimeError("Resolve development estimator warnings before freeze.")
    return results


def _provenance(root, boundary, folds):
    source_names = ["src/data.py", "src/preprocessing.py", "src/modeling.py",
                    "src/final_evaluation.py", "requirements.txt"]
    return dict(
        source_sha256=_file_hash(root / "data/raw/chronic_kidney_disease.csv"),
        source_files={name: _file_hash(root / name) for name in source_names},
        partitions={key: _digest(boundary[key].tolist())
                    for key in ["exploration_indices", "holdout_indices"]},
        folds_sha256=_digest([[t.tolist(), v.tolist()] for t, v in folds]),
        python=sys.version.split()[0],
        packages={name: version(name) for name in
                  ["numpy", "pandas", "scikit-learn", "scipy"]},
    )


def prepare_configuration(root):
    """Search and freeze once; later runs validate existing provenance only."""
    root = Path(root)
    x, y, boundary = load_exploration_data(root)
    folds = build_folds(x, y)
    provenance = _provenance(root, boundary, folds)
    config_path = root / "reports/final_model_config.json"
    report_path = root / "reports/optimization_results.csv"
    if config_path.exists():
        config = _read(config_path)
        if (config["provenance"] != provenance
                or config["optimization_sha256"] != _file_hash(report_path)
                or config["preprocessing"] != PREPROCESSING
                or config["search_C"] != list(C_VALUES)
                or config["threshold"] != 0.5 or config["selection_rule"] != RULE
                or config["classifier"] != build_final_pipeline(
                    config["selected_C"]
                )["classifier"].get_params()):
            raise RuntimeError("Frozen configuration/provenance mismatch; stop.")
        results = pd.read_csv(report_path, keep_default_na=False)
        if select_regularization(results) != config["selected_C"]:
            raise RuntimeError("Frozen selection differs from recorded CV.")
    else:
        if (root / "reports/final_evaluation.json").exists():
            raise RuntimeError("Evaluation exists without freeze; stop.")
        results = search_development(x, y, folds)
        selected = select_regularization(results)
        # Refuse to replace an orphaned report from an interrupted freeze.
        with report_path.open("x", encoding="utf-8", newline="") as stream:
            results.to_csv(stream, index=False)
        config = dict(
            frozen_at_utc=_now(), selected_C=selected, search_C=list(C_VALUES),
            preprocessing=PREPROCESSING, threshold=0.5,
            classifier=build_final_pipeline(selected)["classifier"].get_params(),
            labels={"notckd": 0, "ckd": 1}, split_seed=42, cv_seed=42,
            development_rows=320, holdout_rows=80, selection_rule=RULE,
            rationale="Baseline retained unless the predefined improvement rule is met.",
            provenance=provenance, optimization_sha256=_file_hash(report_path),
            development_means=results.groupby("C")[["f1", "recall"]].mean()
            .rename(index=str).to_dict(orient="index"),
        )
        _exclusive_json(config_path, config)
    return config, results, x, y, boundary


def _load_holdout(root, boundary):
    """Release reserved values only after the evaluation-start marker exists."""
    path = Path(root) / "data/raw/chronic_kidney_disease.csv"
    if _file_hash(path) != SOURCE_SHA256:
        raise ValueError("Raw dataset checksum changed.")
    data = pd.read_csv(path)
    rows = boundary["holdout_indices"]
    x = data.loc[rows, FEATURES].copy()
    y = data.loc[rows, "class"].str.strip().map({"ckd": 1, "notckd": 0})
    if x.shape != (80, 24) or y.isna().any() or set(y) != {0, 1}:
        raise ValueError("Invalid holdout schema or labels.")
    return x, y


def evaluate_once(root, config, x, y, boundary):
    """Evaluate once, or replay saved aggregates without fitting/loading holdout.

    This persisted state is a workflow safeguard, not proof of universal
    holdout non-access. Interrupted states require investigation, never retry.
    """
    root = Path(root)
    config_path = root / "reports/final_model_config.json"
    if _read(config_path) != config:
        raise RuntimeError("Configuration must be frozen on disk first.")
    state_path = root / "reports/final_evaluation.json"
    config_hash = _file_hash(config_path)
    if state_path.exists():
        saved = _read(state_path)
        if (saved.get("status") != "complete"
                or saved.get("config_sha256") != config_hash):
            raise RuntimeError("Interrupted or mismatched evaluation; no retry.")
        return saved
    if (x.shape != (320, 24) or x.columns.tolist() != FEATURES
            or not x.index.equals(y.index)
            or not np.array_equal(x.index, boundary["exploration_indices"])
            or len(boundary["holdout_indices"]) != 80
            or not set(x.index).isdisjoint(boundary["holdout_indices"])):
        raise ValueError("Final fitting requires the exact development partition.")
    pipeline = build_final_pipeline(config["selected_C"])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pipeline.fit(x, y)
    if caught:
        raise RuntimeError("Resolve final training warnings before holdout access.")
    started = dict(status="started", config_sha256=config_hash,
                   started_at_utc=_now())
    # Exclusive creation also prevents concurrent evaluators from proceeding.
    _exclusive_json(state_path, started)
    hx, hy = _load_holdout(root, boundary)
    if (not np.array_equal(hx.index, boundary["holdout_indices"])
            or not hx.index.equals(hy.index)):
        raise ValueError("Holdout row order or alignment changed.")
    positive = np.flatnonzero(pipeline.classes_ == 1)
    probability = pipeline.predict_proba(hx)[:, positive.item()]
    if (probability.shape != (80,) or not np.isfinite(probability).all()
            or np.any((probability < 0) | (probability > 1))):
        raise ValueError("Invalid final probabilities; do not retry.")
    scores = score_predictions(hy, (probability >= config["threshold"]).astype(int),
                               probability)
    complete = dict(
        **started, completed_at_utc=_now(), rows=80, metrics=scores,
        confusion_matrix=[[scores["tn"], scores["fp"]],
                          [scores["fn"], scores["tp"]]],
        confusion_label_order=["Not CKD", "CKD"],
        interpretation="Single internal holdout evaluation; not clinical validation.",
    )
    complete["status"] = "complete"
    # Only our exclusively claimed started record is replaced, never a complete record.
    if _read(state_path) != started:
        raise RuntimeError("Evaluation state changed; refusing to overwrite.")
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=state_path.parent,
                                         suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(complete, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, state_path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    return complete
