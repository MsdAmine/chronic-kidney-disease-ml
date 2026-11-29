"""Unfitted, fold-local preprocessing alternatives for Issue #5."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import KNNImputer, MissingIndicator, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer, OneHotEncoder, OrdinalEncoder, PowerTransformer,
    RobustScaler, StandardScaler,
)
from sklearn.utils.validation import check_is_fitted

from src.data import FEATURES, GRADES, LEVELS, NOMINAL, NUMERICAL


class NormalizeFeatures(TransformerMixin, BaseEstimator):
    """Copy features, trim whitespace and validate recorded grade codes."""

    def fit(self, x, y=None):
        normalized = self.transform(x)
        empty = normalized.columns[normalized.isna().all()].tolist()
        if empty:
            raise ValueError(f"Entirely missing training features: {empty}")
        self.feature_names_in_ = np.asarray(FEATURES, dtype=object)
        self.n_features_in_ = len(FEATURES)
        return self

    def transform(self, x):
        if not isinstance(x, pd.DataFrame) or x.columns.tolist() != FEATURES:
            raise ValueError("Expected 24 source features in source order.")
        result = x.copy(deep=True)
        for column in NOMINAL:
            result[column] = result[column].map(
                lambda v: v.strip() if isinstance(v, str) else v
            ).astype(object)
            result[column] = result[column].where(
                result[column].notna(), np.nan
            )
        for column, levels in LEVELS.items():
            values = result[column].dropna()
            if not values.isin(levels).all():
                raise ValueError(f"Invalid recorded category in {column}.")
        return result

    def get_feature_names_out(self, input_features=None):
        return np.asarray(FEATURES, dtype=object)


class NumericTransformer(TransformerMixin, BaseEstimator):
    """Shared validation and one-to-one naming for numerical transformers."""

    def _fit_array(self, x):
        array = np.asarray(x, dtype=float)
        if np.isnan(array).all(axis=0).any():
            raise ValueError("Entirely missing training numerical feature.")
        self.n_features_in_ = array.shape[1]
        return array

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self)
        if input_features is None:
            input_features = [f"x{i}" for i in range(self.n_features_in_)]
        return np.asarray(input_features, dtype=object)


class ScaledKNNImputer(NumericTransformer):
    """Fit distances in standardized space, then return original units."""

    def __init__(self, n_neighbors=5):
        self.n_neighbors = n_neighbors

    def fit(self, x, y=None):
        array = self._fit_array(x)
        self.distance_scaler_ = StandardScaler().fit(array)
        self.imputer_ = KNNImputer(
            n_neighbors=self.n_neighbors, weights="uniform",
            metric="nan_euclidean", keep_empty_features=True,
        ).fit(self.distance_scaler_.transform(array))
        return self

    def transform(self, x):
        check_is_fitted(self, "imputer_")
        array = np.asarray(x, dtype=float)
        values = self.imputer_.transform(
            self.distance_scaler_.transform(array)
        )
        return self.distance_scaler_.inverse_transform(values)


class IQRClipper(NumericTransformer):
    """Apply training-observed fences; preserve rows and missing values."""

    def fit(self, x, y=None):
        array = self._fit_array(x)
        q1, q3 = np.nanquantile(array, [0.25, 0.75], axis=0)
        width = q3 - q1
        self.lower_ = np.where(width > 0, q1 - 1.5 * width, -np.inf)
        self.upper_ = np.where(width > 0, q3 + 1.5 * width, np.inf)
        return self

    def transform(self, x):
        check_is_fitted(self, "lower_")
        return np.clip(np.asarray(x, dtype=float), self.lower_, self.upper_)


class SelectivePowerTransformer(NumericTransformer):
    """Yeo-Johnson for bgr/bu/sc only; constant columns remain unchanged."""

    def __init__(self, columns=(2, 3, 4)):
        self.columns = columns

    def fit(self, x, y=None):
        array = self._fit_array(x)
        self.transformers_ = {}
        for column in self.columns:
            values = array[:, [column]]
            if np.unique(values).size > 1:
                self.transformers_[column] = PowerTransformer(
                    method="yeo-johnson", standardize=False,
                ).fit(values)
        return self

    def transform(self, x):
        check_is_fitted(self, "transformers_")
        result = np.asarray(x, dtype=float).copy()
        for column, transformer in self.transformers_.items():
            result[:, [column]] = transformer.transform(result[:, [column]])
        return result


def _strings(x):
    """Give one-hot encoders uniform types after categorical imputation."""
    return np.asarray(x).astype(str)


def build_preprocessor(
    numerical_imputation="median", categorical_imputation="most_frequent",
    add_indicators=False, encoding="ordinal", scaler="standard",
    transform="none", outliers="none",
):
    """Return a fresh unfitted Pipeline; no statistics are computed here."""
    choices = {
        "numerical_imputation": (
            numerical_imputation, ["mean", "median", "knn"]
        ),
        "categorical_imputation": (
            categorical_imputation, ["most_frequent", "constant"]
        ),
        "encoding": (encoding, ["ordinal", "onehot"]),
        "scaler": (scaler, ["standard", "robust"]),
        "transform": (transform, ["none", "yeo-johnson"]),
        "outliers": (outliers, ["none", "iqr"]),
    }
    for name, (value, allowed) in choices.items():
        if value not in allowed:
            raise ValueError(f"Invalid {name}: {value}")
    imputer = (
        ScaledKNNImputer() if numerical_imputation == "knn" else
        SimpleImputer(strategy=numerical_imputation, keep_empty_features=True)
    )
    numerical = Pipeline([
        ("clip", IQRClipper() if outliers == "iqr" else "passthrough"),
        ("impute", imputer),
        ("power", SelectivePowerTransformer()
         if transform == "yeo-johnson" else "passthrough"),
        ("scale", StandardScaler()
         if scaler == "standard" else RobustScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(
            strategy=categorical_imputation, fill_value="__missing__",
            keep_empty_features=True,
        )),
        ("strings", FunctionTransformer(
            _strings, feature_names_out="one-to-one"
        )),
        ("encode", OneHotEncoder(
            handle_unknown="ignore", drop=None, sparse_output=False
        )),
    ])
    categorical_columns = NOMINAL + ["sg"]
    branches = [("numerical", numerical, NUMERICAL)]
    if encoding == "ordinal":
        ordinal = Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")
             if categorical_imputation == "most_frequent" else "passthrough"),
            ("encode", OrdinalEncoder(
                categories=[LEVELS[c] + [np.nan] for c in GRADES],
                encoded_missing_value=-1, handle_unknown="use_encoded_value",
                unknown_value=-2,
            )),
        ])
        branches.append(("ordinal", ordinal, GRADES))
    else:
        categorical_columns += GRADES
    branches.append(("categorical", categorical, categorical_columns))
    if add_indicators:
        branches.append(("missing", MissingIndicator(
            features="all", error_on_new=False, sparse=False
        ), FEATURES))
    return Pipeline([
        ("normalize", NormalizeFeatures()),
        ("columns", ColumnTransformer(
            branches, remainder="drop", sparse_threshold=0.0,
            verbose_feature_names_out=True,
        )),
    ])
