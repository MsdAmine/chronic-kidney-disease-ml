"""Validated, development-only reconstruction and educational inference."""

import hashlib
from importlib.metadata import version
import json
from numbers import Real
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.data import FEATURES, LEVELS, NUMERICAL, load_exploration_data
from src.preprocessing import build_preprocessor

# Labels/units and nominal domains: official UCI dataset 336 metadata.
LABELS = {
    'age': 'Age (years)', 'bp': 'Blood pressure (mm/Hg)',
    'sg': 'Specific gravity', 'al': 'Albumin grade', 'su': 'Sugar grade',
    'rbc': 'Red blood cells', 'pc': 'Pus cells', 'pcc': 'Pus cell clumps',
    'ba': 'Bacteria', 'bgr': 'Random blood glucose (mg/dL)',
    'bu': 'Blood urea (mg/dL)', 'sc': 'Serum creatinine (mg/dL)',
    'sod': 'Sodium (mEq/L)', 'pot': 'Potassium (mEq/L)',
    'hemo': 'Hemoglobin (UCI unit: gms)', 'pcv': 'Packed cell volume',
    'wbcc': 'White blood cell count (cells/cmm)',
    'rbcc': 'Red blood cell count (millions/cmm)',
    'htn': 'Hypertension', 'dm': 'Diabetes mellitus',
    'cad': 'Coronary artery disease', 'appet': 'Appetite',
    'pe': 'Pedal edema', 'ane': 'Anemia',
}
CATEGORIES = {
    'rbc': {'Normal': 'normal', 'Abnormal': 'abnormal'},
    'pc': {'Normal': 'normal', 'Abnormal': 'abnormal'},
    'pcc': {'Present': 'present', 'Not present': 'notpresent'},
    'ba': {'Present': 'present', 'Not present': 'notpresent'},
    'appet': {'Good': 'good', 'Poor': 'poor'},
    **{key: {'Yes': 'yes', 'No': 'no'}
       for key in ['htn', 'dm', 'cad', 'pe', 'ane']},
}


def _hash(path):
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except FileNotFoundError:
        raise FileNotFoundError(
            'Required project file missing. For the dataset, run '
            'the documented src/download_data.py command.'
        ) from None


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def inference_fingerprint(root):
    """Invalidate the resource cache when model inputs or code change."""
    names = ['data/raw/chronic_kidney_disease.csv',
             'reports/final_model_config.json', 'reports/final_evaluation.json',
             'src/data.py', 'src/preprocessing.py', 'src/inference.py']
    return tuple(_hash(Path(root) / name) for name in names)


def build_input_frame(values):
    """Accept UI display categories, produce the exact 24-feature source schema."""
    if set(values) != set(FEATURES):
        raise ValueError('Provide exactly the 24 required feature fields.')
    converted = {}
    for feature in FEATURES:
        value = values[feature]
        if value is None or (isinstance(value, Real)
                             and not isinstance(value, (bool, np.bool_))
                             and np.isnan(value)):
            converted[feature] = np.nan
        elif feature in NUMERICAL or feature in LEVELS:
            if (isinstance(value, (bool, np.bool_))
                    or not isinstance(value, Real) or not np.isfinite(value)
                    or value < 0):
                raise ValueError(f'{LABELS[feature]}: enter a finite nonnegative number.')
            if feature in LEVELS and value not in LEVELS[feature]:
                raise ValueError(f'{LABELS[feature]}: choose a listed category.')
            converted[feature] = float(value)
        else:
            if not isinstance(value, str) or value not in CATEGORIES[feature]:
                raise ValueError(f'{LABELS[feature]}: choose a listed category.')
            converted[feature] = CATEGORIES[feature][value]
    frame = pd.DataFrame([converted], columns=FEATURES)
    for feature in FEATURES:
        frame[feature] = frame[feature].astype(
            float if feature in NUMERICAL or feature in LEVELS else object
        )
    if frame.isna().all(axis=None):
        raise ValueError('Enter at least one measurement or category.')
    return frame


def load_inference_pipeline(root):
    """Read frozen settings and fit only the original 320 development rows.

    Intentionally independent of final-evaluation orchestration: the expanded
    app manifest is not the historical evaluation manifest. Its guards remain
    unchanged and are never invoked here.
    """
    root = Path(root)
    config_path = root / 'reports/final_model_config.json'
    _hash(config_path)
    config = json.loads(config_path.read_text(encoding='utf-8'))
    completed = json.loads((root / 'reports/final_evaluation.json').read_text())
    if (completed['status'] != 'complete'
            or completed['config_sha256'] not in {
                _hash(config_path), hashlib.sha256(
                    config_path.read_bytes().replace(b'\r\n', b'\n')
                ).hexdigest()}):
        raise ValueError('Frozen configuration does not match the completed evaluation.')
    provenance = config['provenance']
    if (sys.version.split()[0] != provenance['python']
            or any(version(name) != pinned
                   for name, pinned in provenance['packages'].items())):
        raise ValueError('Use the recorded Python and modeling-library versions.')
    for name in ['src/data.py', 'src/preprocessing.py']:
        if _hash(root / name) != provenance['source_files'][name]:
            raise ValueError('Inference source differs from frozen provenance.')
    x, y, boundary = load_exploration_data(root)
    if (boundary['source_sha256'] != provenance['source_sha256']
            or any(_digest(boundary[key].tolist()) != expected
                   for key, expected in provenance['partitions'].items())
            or config['selected_C'] != 1.0 or config['threshold'] != 0.5
            or config['classifier']['C'] != config['selected_C']
            or config['labels'] != {'notckd': 0, 'ckd': 1}):
        raise ValueError('Dataset partition or frozen inference settings mismatch.')
    pipeline = Pipeline([
        ('preprocess', build_preprocessor(**config['preprocessing'])),
        ('classifier', LogisticRegression(**config['classifier'])),
    ])
    pipeline.fit(x, y)
    return pipeline


def predict_class(pipeline, frame):
    """Return a class only; model probabilities are not clinical risk estimates."""
    if frame.shape != (1, 24) or frame.columns.tolist() != FEATURES:
        raise ValueError('Expected one validated input row in source order.')
    positive = np.flatnonzero(pipeline.classes_ == 1)
    probability = pipeline.predict_proba(frame)[:, positive.item()]
    if not np.isfinite(probability).all():
        raise ValueError('Unable to produce a finite model output.')
    return 'CKD' if probability.item() >= 0.5 else 'Not CKD'
